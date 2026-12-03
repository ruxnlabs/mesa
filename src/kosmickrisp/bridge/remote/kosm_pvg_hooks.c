/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom, guest side: what KosmicKrisp's Vulkan part calls of the PVG
 * bridge beyond the seam when KK_PVG is set (pvg/pvg_render.h, pvg/pvg_waits.h):
 * the resources each encoder names for PVG's submit lists, the placing of
 * texture ids ahead of a descriptor write, the query ranges a commit's
 * timestamps cover, and the wait counters of KK_PVG_STATS. Under Kosmodrom the
 * helper keeps residency itself, texture ids come from mtl_texture's own
 * call, timestamps are written by the guest at completion
 * (mtl_command_resolve_counter_heap), and there are no such counters: so
 * nothing here does anything, and these objects are never PVG's.
 */

#include "kosmickrisp/bridge/pvg/pvg_render.h"
#include "kosmickrisp/bridge/pvg/pvg_waits.h"

/* --- what an encoder names (pvg_render.h) -------------------------------- */

void
pvg_encoder_set_bound_tracking(void *encoder)
{
}

void
pvg_encoder_set_use_all(void *encoder)
{
}

void
pvg_encoder_use_resource_ids(void *encoder, const uint32_t *ids,
                             uint32_t count)
{
}

void
pvg_encoder_use_vs_resource_ids(void *encoder, const uint32_t *ids,
                                uint32_t count)
{
}

void
pvg_encoder_use_rw_resource_ids(void *encoder, const uint32_t *ids,
                                uint32_t count)
{
}

/* Every set counts as named already, so the Vulkan part does not gather the
 * ids of a set for an encoder at each draw. */
bool
pvg_encoder_has_cached_set(void *encoder, const void *set, uint32_t gen,
                           uint8_t stages)
{
   return true;
}

void
pvg_encoder_cache_set(void *encoder, const void *set, uint32_t gen,
                      uint8_t stages)
{
}

/* No PVG resource ids: a descriptor set records none. */
uint32_t
pvg_texture_resource_id(mtl_texture *tex, bool *is_surface)
{
   if (is_surface)
      *is_surface = false;
   return 0;
}

void
pvg_place_textures_batch(mtl_texture **textures, uint32_t count)
{
}

void
pvg_command_buffer_give_back(mtl_command_buffer *cmd_buf)
{
}

void
pvg_command_buffer_note_query_range(mtl_command_buffer *cmd_buf,
                                    const void *lo, const void *hi)
{
}

/* --- wait counters (pvg_waits.h) ----------------------------------------- */

bool pvg_waits_on;

uint64_t
pvg_wait_now(void)
{
   return 0;
}

void
pvg_wait_end(enum pvg_wait which, uint64_t start)
{
}

void
pvg_wait_value(enum pvg_wait which, uint64_t value)
{
}

void
pvg_waits_print(void *file)
{
}
