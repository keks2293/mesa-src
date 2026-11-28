/*
 * Copyright © 2026 Ruslan Mitkov
 * SPDX-License-Identifier: MIT
 *
 * VK_EXT_device_generated_commands for turnip: object wrappers.
 *
 * Layout/execution-set object wrappers around the common mesa
 * vk_indirect_command_layout
 * (src/vulkan/runtime/vk_device_generated_commands.h).
 * The vk member must stay first: vk_indirect_command_layout_create()
 * relies on it (offsetof == 0).
 */

#ifndef TU_DGC_H
#define TU_DGC_H

#include <stdint.h>

#include "vk_object.h"

#ifdef __cplusplus
extern "C" {
#endif
#include "vk_device_generated_commands.h"
#ifdef __cplusplus
}
#endif

struct tu_bo;

/* Must match maxIndirectCommandsTokenCount reported in the properties. */
#define TU_DGC_MAX_TOKENS 128

/* Dwords per sequence of a DISPATCH token in the stream the preprocess shader
 * generates. The driver params load comes first, so that a dispatch reads the
 * group counts of its own sequence, and then the launch that fetches them from
 * memory. The load has two forms, depending on where the chip keeps the driver
 * params, and both take six dwords - the shorter form writes CP_NOP into the
 * two dwords its load leaves unused, so the sequence is one length either way:
 *
 *       +0 load header          +6 CP_EXEC_CS_INDIRECT header
 *       +1 load word 0          +7 zero
 *   +2/4 address (low)          +8 block address (low)
 *   +3/5 address (high)         +9 block address (high)
 *                               +10 local size
 */
enum tu_dgc_dispatch_dwords {
   /* Where the address of the driver params load goes: the descriptor of a
    * UBO, for a chip that loads the driver params through the preamble, or an
    * indirect pointer, for one that uploads them into the const state. */
   TU_DGC_DISPATCH_LOAD_ADDR_CONST = 2,
   TU_DGC_DISPATCH_LOAD_ADDR_UBO   = 4,
   TU_DGC_DISPATCH_EXEC_HDR        = 6,
   TU_DGC_DISPATCH_EXEC_ADDR       = 8,
   TU_DGC_DISPATCH_EXEC_LOCAL_SIZE = 10,
   TU_DGC_DISPATCH_DWORDS          = 11,
};

/*
 * GPU-side description of one layout token, as read by the internal
 * preprocess shader. Kept 4-byte-aligned and packed: the shader walks
 * tokens[] as dwords at a fixed 16-byte stride.
 */
struct tu_dgc_gpu_token {
   uint32_t type;    /* VkIndirectCommandsLayoutTokenTypeEXT */
   uint32_t src_off; /* bytes: token data offset within a sequence */
   /* bytes: PC/SI offset within the bound pipeline's PC range; for an
    * INDEX_BUFFER token it is the input mode instead, 1 for the DXGI layout
    * of the sequence data and 0 for the Vulkan one. */
   uint32_t dst_off;
   uint32_t size;    /* bytes: PC/SI data size */
};

/*
 * GPU-side layout descriptor. Built once at layout creation and
 * uploaded to a BO owned by the layout object; the preprocess shader reads
 * it via BDA. Mirrors the CPU-side vk_indirect_command_layout (which has no
 * per-token type list, so the descriptor is built from pTokens directly).
 */
struct tu_dgc_gpu_layout {
   uint32_t stride;
   uint32_t token_count;
   uint32_t dwords_per_seq;
   uint32_t pad;
   struct tu_dgc_gpu_token tokens[TU_DGC_MAX_TOKENS];
};

struct tu_indirect_command_layout {
   struct vk_indirect_command_layout vk;

   /* BO holding struct tu_dgc_gpu_layout (see above). */
   struct tu_bo *bo;
   /* PM4 dwords generated per sequence by the translator. */
   uint32_t dwords_per_seq;
   /* Tokens the translator cannot emit (VB, IES, RT, *_COUNT, MESH, RT).
    * Create refuses such a layout; Execute re-checks it as a guard. */
   uint32_t unsupported_tokens;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(tu_indirect_command_layout, vk.base,
                                VkIndirectCommandsLayoutEXT,
                                VK_OBJECT_TYPE_INDIRECT_COMMANDS_LAYOUT_EXT)

#endif /* TU_DGC_H */
