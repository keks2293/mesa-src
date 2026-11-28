/*
 * Copyright © 2026 Ruslan Mitkov
 * SPDX-License-Identifier: MIT
 *
 * VK_EXT_device_generated_commands for turnip: objects and the GPU-side
 * translator.
 *
 * The extension is always advertised. Unsupported token types are refused at
 * layout creation. Here:
 *  - indirect command layout create/destroy through the common mesa layer
 *    (vk_indirect_command_layout_create/destroy), plus a GPU-side layout
 *    descriptor (tu_dgc_gpu_layout) uploaded to a BO owned by the layout;
 *  - layouts are validated against what the translator can actually build,
 *    so an unsupported token fails at create instead of losing work later;
 *  - memory requirements report dwords_per_seq * maxSequenceCount, the exact
 *    PM4 size the translator generates;
 *  - execute dispatches an internal compute shader that translates the
 *    sequences into a PM4 stream, then submits it through an indirect buffer.
 *    Push constant, push data, sequence index, index buffer, draw, draw
 *    indexed and dispatch tokens are translated; everything else is refused
 *    at create;
 *  - indirect execution sets are refused. A sequence only reaches one through
 *    an EXECUTION_SET token, which is refused above, so the limits that gate
 *    execution sets are advertised as 0 and create says no; an object whose
 *    updates did nothing would let an application believe in pipelines this
 *    driver never binds.
 */

#include "util/macros.h"
#include "vk_device.h"
#include "vk_log.h"
#include "vk_object.h"

#include "tu_cmd_buffer.h"
#include "tu_dgc.h"
#include "tu_device.h"
#include "tu_knl.h"

/* PM4 size of one generated sequence, in dwords. */
static uint32_t
tu_dgc_token_dwords(uint32_t size_B)
{
   /* PC/SI: PKT4 header + data. */
   return 1 + size_B / 4;
}

static void
tu_dgc_build_gpu_layout(const VkIndirectCommandsLayoutCreateInfoEXT *ci,
                        struct tu_dgc_gpu_layout *desc,
                        uint32_t *unsupported_tokens)
{
   desc->stride = ci->indirectStride;
   desc->token_count = ci->tokenCount;

   for (uint32_t i = 0; i < ci->tokenCount; i++) {
      const VkIndirectCommandsLayoutTokenEXT *tok = &ci->pTokens[i];

      desc->tokens[i].type = (uint32_t)tok->type;
      desc->tokens[i].src_off = tok->offset;
      desc->tokens[i].dst_off = 0;
      desc->tokens[i].size = 0;

      switch (tok->type) {
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_CONSTANT_EXT:
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_DATA_EXT:
         desc->tokens[i].dst_off = tok->data.pPushConstant->updateRange.offset;
         desc->tokens[i].size = tok->data.pPushConstant->updateRange.size;
         if (desc->tokens[i].size == 0 ||
             desc->tokens[i].size % 4 != 0) {
            /* PKT4 with count == 0 is not valid PM4. */
            (*unsupported_tokens)++;
            break;
         }
         desc->dwords_per_seq += tu_dgc_token_dwords(desc->tokens[i].size);
         break;
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_SEQUENCE_INDEX_EXT:
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_PUSH_DATA_SEQUENCE_INDEX_EXT:
         desc->tokens[i].dst_off = tok->data.pPushConstant->updateRange.offset;
         desc->tokens[i].size = tok->data.pPushConstant->updateRange.size;
         if (desc->tokens[i].size != 4) {
            (*unsupported_tokens)++;
            break;
         }
         desc->dwords_per_seq += 1 + 1; /* header + the index itself */
         break;
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_EXT:
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_EXT: {
         /* CP_DRAW_INDIRECT_MULTI: header plus the payload the regular
          * tu_CmdDraw{Indexed}Indirect path emits, 6 dwords for DRAW and
          * 9 for DRAW_INDEXED (the index buffer address and max index are
          * part of it). */
         desc->dwords_per_seq +=
            tok->type == VK_INDIRECT_COMMANDS_TOKEN_TYPE_DRAW_INDEXED_EXT ?
               1 + 9 :
               1 + 6;
         break;
      }
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_DISPATCH_EXT:
         /* CP_EXEC_CS_INDIRECT (header, a reserved dword, the IOVA of the
          * sequence's group counts, the local size) and the CP_LOAD_STATE6
          * that reloads the driver params the shader wrote for this
          * sequence. The group counts themselves live outside the stream. */
         desc->dwords_per_seq += TU_DGC_DISPATCH_DWORDS;
         break;
      case VK_INDIRECT_COMMANDS_TOKEN_TYPE_INDEX_BUFFER_EXT: {
         /* The token costs no dwords of its own: the index buffer address,
          * the byte size and the index type are all fields of the
          * CP_DRAW_INDIRECT_MULTI that a DRAW_INDEXED token generates (see
          * the INDEXED stripe of that packet), so the token only patches what
          * that command would otherwise take from the bound state. Both input
          * modes describe the same four dwords of sequence data - address,
          * byte size, format - so the only thing that has to travel with the
          * token is which format encoding it is, and dst_off holds that bit. */
         const VkIndirectCommandsInputModeFlagBitsEXT mode =
            tok->data.pIndexBuffer->mode;
         const bool is_dx =
            mode == VK_INDIRECT_COMMANDS_INPUT_MODE_DXGI_INDEX_BUFFER_EXT;
         if (!is_dx &&
             mode != VK_INDIRECT_COMMANDS_INPUT_MODE_VULKAN_INDEX_BUFFER_EXT) {
            (*unsupported_tokens)++;
            break;
         }
         desc->tokens[i].dst_off = is_dx;
         break;
      }
      default:
         /* VERTEX_BUFFER, DRAW_COUNT, DRAW_INDEXED_COUNT, DRAW_MESH_TASKS,
          * TRACE_RAYS2: no translation yet. The layout fails at create, which
          * is the only place a partial token set can be refused - the
          * extension has no per-token support query, only the shader stages
          * and two feature bits. */
         (*unsupported_tokens)++;
         break;
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
tu_CreateIndirectCommandsLayoutEXT(VkDevice _device,
                                   const VkIndirectCommandsLayoutCreateInfoEXT *pCreateInfo,
                                   const VkAllocationCallbacks *pAllocator,
                                   VkIndirectCommandsLayoutEXT *pIndirectCommandsLayout)
{
   VK_FROM_HANDLE(tu_device, device, _device);
   struct tu_indirect_command_layout *layout;

   layout = (struct tu_indirect_command_layout *)
      vk_indirect_command_layout_create(&device->vk, pCreateInfo, pAllocator,
                                        sizeof(*layout));
   if (!layout)
      return vk_error(_device, VK_ERROR_OUT_OF_HOST_MEMORY);

   /* Parsing the tokens into the GPU descriptor also counts the ones the
    * translator cannot emit. Refusing them here rather than at Execute
    * matters: an error recorded on a command buffer poisons the whole
    * buffer, and vkd3d-proton turns that into a device loss, so the app
    * would lose the device instead of one command.
    */
   struct tu_dgc_gpu_layout desc = {};
   uint32_t unsupported_tokens = 0;
   tu_dgc_build_gpu_layout(pCreateInfo, &desc, &unsupported_tokens);
   if (unsupported_tokens != 0) {
      vk_errorf(_device, VK_ERROR_FEATURE_NOT_PRESENT,
                "DGC layout uses %u token(s) the translator does not implement "
                "(supported: push constants, sequence index, index buffer, "
                "draw, draw indexed, dispatch)",
                unsupported_tokens);
      vk_indirect_command_layout_destroy(&device->vk, pAllocator, &layout->vk);
      return VK_ERROR_FEATURE_NOT_PRESENT;
   }

   layout->dwords_per_seq = desc.dwords_per_seq;
   layout->unsupported_tokens = unsupported_tokens;

   /* The descriptor lives in a BO owned by the layout; the preprocess
    * shader reads it through a BDA. */
   VkResult result =
      tu_bo_init_new(device, NULL, &layout->bo, sizeof(desc), TU_BO_ALLOC_NO_FLAGS,
                     "dgc layout descriptor");
   if (result != VK_SUCCESS) {
      vk_indirect_command_layout_destroy(&device->vk, pAllocator, &layout->vk);
      return vk_error(_device, result);
   }
   if (tu_bo_map(device, layout->bo, NULL) != VK_SUCCESS) {
      tu_bo_finish(device, layout->bo);
      layout->bo = NULL;
      vk_indirect_command_layout_destroy(&device->vk, pAllocator, &layout->vk);
      return vk_error(_device, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   memcpy(layout->bo->map, &desc, sizeof(desc));
   (void)tu_bo_unmap(device, layout->bo, false);

   *pIndirectCommandsLayout = tu_indirect_command_layout_to_handle(layout);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
tu_DestroyIndirectCommandsLayoutEXT(VkDevice _device,
                                    VkIndirectCommandsLayoutEXT indirectCommandsLayout,
                                    const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(tu_device, device, _device);
   VK_FROM_HANDLE(tu_indirect_command_layout, layout, indirectCommandsLayout);

   if (!indirectCommandsLayout)
      return;

   if (layout->bo)
      tu_bo_finish(device, layout->bo);

   vk_indirect_command_layout_destroy(&device->vk, pAllocator, &layout->vk);
}

VKAPI_ATTR void VKAPI_CALL
tu_GetGeneratedCommandsMemoryRequirementsEXT(VkDevice _device,
                                             const VkGeneratedCommandsMemoryRequirementsInfoEXT *pInfo,
                                             VkMemoryRequirements2 *pMemoryRequirements)
{
   VK_FROM_HANDLE(tu_device, device, _device);
   VK_FROM_HANDLE(tu_indirect_command_layout, layout, pInfo->indirectCommandsLayout);
   const uint32_t alignment = 256;

   /* For explicit preprocess layouts the buffer holds the generated PM4
    * stream; otherwise keep the historical sequence-sized requirement. */
   uint64_t size;
   if (layout->vk.usage & VK_INDIRECT_COMMANDS_LAYOUT_USAGE_EXPLICIT_PREPROCESS_BIT_EXT) {
      size = (uint64_t)layout->dwords_per_seq * pInfo->maxSequenceCount * 4;
   } else {
      size = (uint64_t)layout->vk.stride * pInfo->maxSequenceCount;
   }
   pMemoryRequirements->memoryRequirements.size = align(size, alignment);
   pMemoryRequirements->memoryRequirements.alignment = alignment;
   pMemoryRequirements->memoryRequirements.memoryTypeBits =
      (1u << device->physical_device->memory.non_lazy_type_count) - 1;
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdPreprocessGeneratedCommandsEXT(VkCommandBuffer commandBuffer,
                                     const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo,
                                     VkCommandBuffer stateCommandBuffer)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(tu_cmd_buffer, state_cmd, stateCommandBuffer);
   tu_dgc_preprocess_generated_commands(cmd, state_cmd, pGeneratedCommandsInfo);
}

VKAPI_ATTR void VKAPI_CALL
tu_CmdExecuteGeneratedCommandsEXT(VkCommandBuffer commandBuffer,
                                  VkBool32 isPreprocessed,
                                  const VkGeneratedCommandsInfoEXT *pGeneratedCommandsInfo)
{
   VK_FROM_HANDLE(tu_cmd_buffer, cmd, commandBuffer);
   tu_dgc_execute_generated_commands(cmd, isPreprocessed, pGeneratedCommandsInfo);
}

/* An execution set is a table of pipelines or shader objects that a sequence
 * switches to through an EXECUTION_SET token. The driver refuses that token at
 * layout create and has no VK_EXT_shader_object to put in such a table, so the
 * two limits that gate execution sets - maxIndirectPipelineCount and
 * maxIndirectShaderObjectCount - are advertised as 0, which is the channel the
 * spec offers for this: maxPipelineCount has to be between 1 and
 * maxIndirectPipelineCount (VUID-VkIndirectExecutionSetPipelineInfoEXT-
 * maxPipelineCount-11018) and likewise for shader objects, so with a limit of
 * 0 no create call is valid and a refusal is an application error the driver is
 * allowed to report. Refusing is also the only answer that cannot be wrong: a
 * dummy object whose Update entry points did nothing would leave an
 * application holding pipelines that are never bound. */
VKAPI_ATTR VkResult VKAPI_CALL
tu_CreateIndirectExecutionSetEXT(VkDevice _device,
                                 const VkIndirectExecutionSetCreateInfoEXT *pCreateInfo,
                                 const VkAllocationCallbacks *pAllocator,
                                 VkIndirectExecutionSetEXT *pIndirectExecutionSet)
{
   VK_FROM_HANDLE(tu_device, device, _device);

   return vk_errorf(device, VK_ERROR_FEATURE_NOT_PRESENT,
                    "CreateIndirectExecutionSetEXT: indirect execution sets "
                    "are not supported (maxIndirectPipelineCount is 0)");
}

VKAPI_ATTR void VKAPI_CALL
tu_DestroyIndirectExecutionSetEXT(VkDevice _device,
                                  VkIndirectExecutionSetEXT indirectExecutionSet,
                                  const VkAllocationCallbacks *pAllocator)
{
   /* Creation always fails, so the only handle an application can hand back is
    * VK_NULL_HANDLE, which this has to accept. */
}

VKAPI_ATTR void VKAPI_CALL
tu_UpdateIndirectExecutionSetPipelineEXT(VkDevice _device,
                                         VkIndirectExecutionSetEXT indirectExecutionSet,
                                         uint32_t executionSetWriteCount,
                                         const VkWriteIndirectExecutionSetPipelineEXT *pExecutionSetWrites)
{
   /* Unreachable: writes name an object no application can have created. */
}

VKAPI_ATTR void VKAPI_CALL
tu_UpdateIndirectExecutionSetShaderEXT(VkDevice _device,
                                       VkIndirectExecutionSetEXT indirectExecutionSet,
                                       uint32_t executionSetWriteCount,
                                       const VkWriteIndirectExecutionSetShaderEXT *pExecutionSetWrites)
{
   /* Unreachable: writes name an object no application can have created. */
}
