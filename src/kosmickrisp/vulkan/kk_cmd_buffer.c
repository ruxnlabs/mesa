/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include <stdio.h>
#include "kk_cmd_buffer.h"

#if KK_RAY_QUERY
#include "kk_acceleration.h"
#endif
#include "kk_buffer.h"
#include "kk_cmd_pool.h"
#include "kk_descriptor_set_layout.h"
#include "kk_entrypoints.h"
#include "kk_format.h"
#include "kk_image_view.h"
#include "kk_physical_device.h"
#include "kk_rt_split.h"
#include "kk_rt_table.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/mtl_command_buffer.h"
#include "kosmickrisp/bridge/mtl_device.h"
#include "kosmickrisp/bridge/mtl_encoder.h"
#include "kosmickrisp/bridge/vk_to_mtl_map.h"

#include "vk_alloc.h"
#include "vk_common_entrypoints.h"
#include "vk_device.h"
#include "vk_format.h"
#include "vk_pipeline_layout.h"
#include "vk_util.h"
#include "util/u_atomic.h"
#include "util/u_debug.h"

DEBUG_GET_ONCE_BOOL_OPTION(kk_cmd_reset_pool, "KK_CMD_RESET_POOL", true)

bool
kk_cmd_reset_pool_enabled(void)
{
   return debug_get_option_kk_cmd_reset_pool();
}

DEBUG_GET_ONCE_BOOL_OPTION(kosm_merge_passes, "KK_KOSM_MERGE_PASSES", true)
DEBUG_GET_ONCE_BOOL_OPTION(kosm_merge_stats, "KK_KOSM_MERGE_STATS", false)

#if KK_REMOTE && (defined(__linux__) || defined(_WIN32))
/* Auto supplies defaults only. Explicit disables and limits still apply. */
DEBUG_GET_ONCE_BOOL_OPTION(kosm_auto_draws, "KK_KOSM_AUTO_DRAWS", false)
DEBUG_GET_ONCE_BOOL_OPTION(kosm_small_draws, "KK_KOSM_SMALL_DRAWS",
                           debug_get_option_kosm_auto_draws())
DEBUG_GET_ONCE_BOOL_OPTION(kosm_multi_draws, "KK_KOSM_MULTI_DRAWS",
                           debug_get_option_kosm_auto_draws())
DEBUG_GET_ONCE_NUM_OPTION(kosm_draw_limit, "KK_KOSM_SMALL_DRAW_LIMIT",
                          debug_get_option_kosm_auto_draws() ? 256 : 16)
DEBUG_GET_ONCE_BOOL_OPTION(kosm_pass_profile, "KK_KOSM_PASS_PROFILE", false)
/* kk_queue_submit_now resubmits the remote stream directly. Secondary
 * buffers still need their queue for vkCmdExecuteCommands. */
DEBUG_GET_ONCE_BOOL_OPTION(kosm_primary_replay, "KK_KOSM_PRIMARY_REPLAY", false)
#else
DEBUG_GET_ONCE_BOOL_OPTION(kosm_primary_replay, "KK_KOSM_PRIMARY_REPLAY", true)
#endif

bool
kk_pass_profile_enabled(void)
{
#if KK_REMOTE && (defined(__linux__) || defined(_WIN32))
   return debug_get_option_kosm_pass_profile() || kk_gpu_time_enabled();
#else
   return false;
#endif
}

bool
kk_pass_merge_enabled(void)
{
   return debug_get_option_kosm_merge_passes();
}

#define KK_CMD_DYNARRAY_MAX_CAP (64u * 1024u)

static inline void
kk_dynarray_reset(struct util_dynarray *buf, bool release)
{
   if (release || !kk_cmd_reset_pool_enabled() ||
       buf->capacity > KK_CMD_DYNARRAY_MAX_CAP) {
      util_dynarray_fini(buf);
      *buf = UTIL_DYNARRAY_INIT;
   } else {
      util_dynarray_clear(buf);
   }
}

static void
kk_push_cache_release(struct kk_cmd_buffer *cmd, bool release_resources)
{
   struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);
   const bool keep = !release_resources && kk_cmd_reset_pool_enabled();

   for (unsigned bp = 0; bp < 3; bp++) {
      uint32_t mask = cmd->push_cache_mask[bp];
      if (!mask)
         continue;

      if (!keep) {
         u_foreach_bit(s, mask) {
            vk_free(&pool->vk.alloc, cmd->push_cache[bp][s]);
            cmd->push_cache[bp][s] = NULL;
         }
         cmd->push_cache_mask[bp] = 0u;
      } else {
         uint32_t kept = 0u;
         u_foreach_bit(s, mask) {
            if (kept < KK_PUSH_CACHE_MAX) {
               cmd->push_cache[bp][s]->layout = NULL;
#if KK_PVG_TRACKING
               cmd->push_cache[bp][s]->pvg_id_count = 0;
               cmd->push_cache[bp][s]->pvg_rw_id_count = 0;
               cmd->push_cache[bp][s]->pvg_use_all = false;
#endif
               kept++;
            } else {
               vk_free(&pool->vk.alloc, cmd->push_cache[bp][s]);
               cmd->push_cache[bp][s] = NULL;
               cmd->push_cache_mask[bp] &= ~BITFIELD_BIT(s);
            }
         }
      }
   }

   cmd->state.gfx.descriptors.push_dirty = 0u;
   cmd->state.cs.descriptors.push_dirty = 0u;
   cmd->state.rt.descriptors.push_dirty = 0u;
}

static bool
kk_cmd_pool_try_cache_gpu_bo(struct kk_device *dev, struct kk_cmd_pool *pool,
                             struct kk_bo *bo)
{
   if (!bo->pageless || bo->size_B != (2u << 20) ||
       util_dynarray_num_elements(&pool->free_gpu_bos, struct kk_bo *) >=
          KK_CMD_POOL_GPU_BO_MAX)
      return false;

   uint32_t cur = __atomic_load_n(&dev->cached_gpu_bos, __ATOMIC_RELAXED);
   while (cur < KK_DEV_GPU_BO_MAX) {
      if (__atomic_compare_exchange_n(&dev->cached_gpu_bos, &cur, cur + 1u,
                                      true, __ATOMIC_RELAXED,
                                      __ATOMIC_RELAXED)) {
         util_dynarray_append(&pool->free_gpu_bos, bo);
         return true;
      }
   }
   return false;
}

static void
kk_cmd_release_resources(struct kk_device *dev, struct kk_cmd_buffer *cmd,
                         bool release_resources)
{
   struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);
   const bool pool_reuse = !release_resources && kk_cmd_reset_pool_enabled();

   if (cmd->mesh_replay_event) {
      mtl_release(cmd->mesh_replay_event);
      cmd->mesh_replay_event = NULL;
      cmd->mesh_replay_value = 0;
   }

   kk_cmd_release_dynamic_ds_state(cmd);
   kk_gpu_time_release(dev, cmd);

#if KK_REMOTE
   if (cmd->state.gfx.render_pass_descriptor != NULL) {
      if (cmd->state.gfx.render_pass_descriptor == cmd->cached_rpd) {
         kosm_render_pass_descriptor_reset(cmd->cached_rpd);
      } else {
         mtl_release(cmd->state.gfx.render_pass_descriptor);
      }
      cmd->state.gfx.render_pass_descriptor = NULL;
   }
   if (!pool_reuse && cmd->cached_rpd != NULL) {
      mtl_release(cmd->cached_rpd);
      cmd->cached_rpd = NULL;
   }
#else
   if (cmd->state.gfx.render_pass_descriptor != NULL) {
      mtl_release(cmd->state.gfx.render_pass_descriptor);
      cmd->state.gfx.render_pass_descriptor = NULL;
   }
#endif

   kk_push_cache_release(cmd, release_resources);

   if (pool_reuse && !list_is_empty(&cmd->uploader.bos)) {
      struct kk_cmd_bo *first =
         list_first_entry(&cmd->uploader.bos, struct kk_cmd_bo, link);
      list_del(&first->link);
      kk_cmd_pool_free_bo_list(pool, &cmd->uploader.bos);
      list_add(&first->link, &cmd->uploader.bos);
      cmd->uploader.bo = first->bo;
      cmd->uploader.offset = 0u;
   } else {
      kk_cmd_pool_free_bo_list(pool, &cmd->uploader.bos);
      cmd->uploader.bo = NULL;
      cmd->uploader.offset = 0u;
   }

   if (cmd->gpu_bo != NULL) {
      if (!pool_reuse || !kk_cmd_pool_try_cache_gpu_bo(dev, pool, cmd->gpu_bo))
         kk_destroy_bo(dev, cmd->gpu_bo);
      cmd->gpu_bo = NULL;
   }
   cmd->gpu_offset = 0u;

   /* Return 2 MiB pageless scratch chunks to the pool cache; destroy others */
   util_dynarray_foreach(&cmd->large_bos, struct kk_bo *, bo) {
      if (!pool_reuse || !kk_cmd_pool_try_cache_gpu_bo(dev, pool, *bo))
         kk_destroy_bo(dev, *bo);
   }
   kk_dynarray_reset(&cmd->large_bos, release_resources);
   kk_dynarray_reset(&cmd->post_render_writes, release_resources);
   kk_dynarray_reset(&cmd->ts_resolves, release_resources);
   kk_dynarray_reset(&cmd->ts_stage_map, release_resources);

#if KK_REMOTE
   if (release_resources && cmd->metal.cmd_buf != NULL)
      kosm_cmdbuf_release_stream(cmd->metal.cmd_buf);
#endif
}

/* Ends Metal command buffer recording and returns allocator to pool for reuse */
static void
end_recording(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   if (cmd->vk.state != MESA_VK_COMMAND_BUFFER_STATE_RECORDING)
      return;

   /* Add a barrier for all dependency chain stages for which we haven't seen
    * actual work because we can only track within the command buffer. */
   enum mtl_stages chained_stages_after = 0u;
   for (unsigned i = 0u; i < ARRAY_SIZE(cmd->barrier.chained_stages); i++) {
      if (!cmd->barrier.chained_stages[i])
         continue;

      chained_stages_after |= cmd->barrier.chained_stages[i];
   }

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   chained_stages_after &= enabled_stages;
   if (chained_stages_after != 0u)
      kk_cmd_add_pending_barrier(cmd, chained_stages_after, enabled_stages);

   /* Collect any pending barriers that have not been consumed by a matching
    * encoder in this command buffer so they propagate across CB boundaries. */
   enum mtl_stages cross_after = 0u;
   enum mtl_stages cross_before = 0u;
   for (unsigned i = 0u; i < ARRAY_SIZE(cmd->barrier.pending_after); i++) {
      enum mtl_stages after = cmd->barrier.pending_after[i] & enabled_stages;
      if (after != 0u) {
         cross_after |= after;
         cross_before |= mtl_index_to_stage(i);
      }
   }
   cross_before &= enabled_stages;
   memset(cmd->barrier.pending_after, 0, sizeof(cmd->barrier.pending_after));

   if (cross_after != 0u && cross_before != 0u) {
      if (cmd->metal.compute != NULL || cmd->metal.render != NULL ||
          cmd->merge.pending != NULL) {
         /* Fold into the active or parked encoder's single trailing producer
          * barrier (emitted right before S_END_ENCODER in end_encoder()),
          * avoiding a spurious empty compute encoder and letting the host's
          * late_barrier() capture it cleanly. */
         kk_cmd_add_encoder_producer_barrier(cmd, cross_after, cross_before);
      } else {
         /* No open or parked encoder exists in this CB; open one compute
          * encoder and emit a single trailing producer barrier covering all
          * remaining stages (both compute and render consumers) so subsequent
          * CBs synchronize without double-emitting barriers. */
         cs_get_compute(cmd);
         kk_cmd_add_encoder_producer_barrier(cmd, cross_after, cross_before);
      }
   }

   cs_end(cmd);
   mtl_end_command_buffer(cmd->metal.cmd_buf);
   if (cmd->merge.starts && debug_get_option_kosm_merge_stats())
      fprintf(stderr, "kosm-merge starts=%u joined=%u\n",
              cmd->merge.starts, cmd->merge.joins);
   kk_cmd_pool_return_allocator(kk_cmd_buffer_pool(cmd), cmd->metal.allocator);
   cmd->metal.allocator = NULL;
}

mtl_command_buffer *
kk_cmd_buffer_cut(struct kk_cmd_buffer *cmd)
{
   mtl_command_buffer *next = kk_cmd_pool_get_cmd_buf(kk_cmd_buffer_pool(cmd));
   if (!next)
      return NULL;
   mtl_command_buffer *before = cmd->metal.cmd_buf;
   cs_end(cmd);
   mtl_end_command_buffer(before);
   cmd->metal.cmd_buf = next;
   if (cmd->vk.base.object_name)
      mtl_command_buffer_set_label(next, cmd->vk.base.object_name);
   mtl_begin_command_buffer(next, cmd->metal.allocator);
   kk_gpu_time_begin(cmd, false);

   /* The next encoder waits for all work on the queue. */
   const enum mtl_stages all = kk_enabled_stages(kk_cmd_buffer_device(cmd));
   kk_cmd_add_pending_barrier(cmd, all, all);
   return before;
}

static void
kk_destroy_cmd_buffer(struct vk_command_buffer *vk_cmd_buffer)
{
   struct kk_cmd_buffer *cmd =
      container_of(vk_cmd_buffer, struct kk_cmd_buffer, vk);
   struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);

   if (cmd->drawable)
      mtl_release(cmd->drawable);

   /* Ensure closed command buffer for safe returns to pool */
   end_recording(cmd);
   if (cmd->metal.cmd_buf)
      kk_cmd_pool_return_cmd_buf(pool, cmd->metal.cmd_buf);
   cmd->metal.cmd_buf = NULL;

   mtl_release(cmd->argument_table);

   vk_command_buffer_finish(&cmd->vk);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   kk_cmd_release_resources(dev, cmd, true);
   util_dynarray_fini(&cmd->large_bos);
#if KK_RAY_QUERY
#if KK_AIR
   kk_rt_cuts_forget(cmd, true);
   kk_rt_tables_forget_cmd(cmd, true);
#endif
   kk_as_cmd_forget(cmd);
   util_dynarray_fini(&cmd->as_ops);
   util_dynarray_fini(&cmd->as_roots);
   _mesa_hash_table_destroy(cmd->as_builds, NULL);
#endif
   util_dynarray_fini(&cmd->post_render_writes);
   util_dynarray_fini(&cmd->ts_resolves);
   util_dynarray_fini(&cmd->ts_stage_map);

   vk_free(&pool->vk.alloc, cmd);
}

static VkResult
kk_create_cmd_buffer(struct vk_command_pool *vk_pool,
                     VkCommandBufferLevel level,
                     struct vk_command_buffer **cmd_buffer_out)
{
   struct kk_cmd_pool *pool = container_of(vk_pool, struct kk_cmd_pool, vk);
   struct kk_device *dev = kk_cmd_pool_device(pool);
   struct kk_cmd_buffer *cmd;
   VkResult result;

   const bool profile = level == VK_COMMAND_BUFFER_LEVEL_PRIMARY &&
                        kk_pass_profile_enabled();
   const size_t size = sizeof(*cmd) + (profile ? sizeof(*cmd->profile) : 0);
   cmd = vk_zalloc(&pool->vk.alloc, size, 8,
                   VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (cmd == NULL)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   if (profile)
      cmd->profile = (struct kk_pass_profile *)(cmd + 1);

   result = vk_command_buffer_init_with_params(
      &cmd->vk, &(struct vk_command_buffer_init_params){
                   .pool = &pool->vk,
                   .ops = &kk_cmd_buffer_ops,
                   .level = level,
                   .needs_cmd_queue = level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
                                      debug_get_option_kosm_primary_replay(),
                });
   if (result != VK_SUCCESS)
      goto alloc_fail;

   cmd->ts_resolves = UTIL_DYNARRAY_INIT;
   cmd->ts_stage_map = UTIL_DYNARRAY_INIT;
   cmd->post_render_writes = UTIL_DYNARRAY_INIT;

   {
      mtl_argument_table_descriptor *desc = mtl_new_argument_table_descriptor();
      /* Root at 0, samplers at 1, per draw data at 2, and at 3 what fragments
       * of a pixel are ordered by: read only, so any buffer does. */
      mtl_set_max_buffer_binding_count(desc, 4u);
      cmd->argument_table = mtl_new_argument_table(dev->mtl_handle, desc);
      mtl_set_address(cmd->argument_table, dev->samplers.table.bo->gpu, 1u);
      mtl_set_address(cmd->argument_table, dev->samplers.table.bo->gpu, 3u);
      mtl_release(desc);
   }

   cmd->large_bos = UTIL_DYNARRAY_INIT;
#if KK_RAY_QUERY
   cmd->as_ops = UTIL_DYNARRAY_INIT;
   cmd->rt_copies = UTIL_DYNARRAY_INIT;
   cmd->rt_launches = UTIL_DYNARRAY_INIT;
   cmd->rt_cuts = UTIL_DYNARRAY_INIT;
   cmd->as_roots = UTIL_DYNARRAY_INIT;
#endif

   cmd->vk.dynamic_graphics_state.vi = &cmd->state.gfx._dynamic_vi;
   cmd->vk.dynamic_graphics_state.ms.sample_locations =
      &cmd->state.gfx._dynamic_sl;

   list_inithead(&cmd->uploader.bos);

   *cmd_buffer_out = &cmd->vk;

   return VK_SUCCESS;

alloc_fail:
   vk_free(&pool->vk.alloc, cmd);
   return result;
}

static void
kk_reset_cmd_buffer_internal(struct kk_cmd_buffer *cmd, bool release_resources)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   /* Discard pending timestamp resolves before closing an unsubmitted/reset
    * recording: the referenced VkQueryPool may already have been destroyed. */
   util_dynarray_clear(&cmd->ts_resolves);
#if KK_RAY_QUERY
   kk_as_cmd_forget(cmd);
#if KK_AIR
   kk_rt_cuts_forget(cmd, false);
   kk_rt_tables_forget_cmd(cmd, false);
#endif
#endif

   /* Ensure closed command buffer so we can start it again */
   end_recording(cmd);
   kk_cmd_release_resources(dev, cmd, release_resources);

   if (kk_cmd_reset_pool_enabled()) {
      /* _dynamic_vi and _dynamic_sl are unconditionally zeroed immediately
       * afterwards by vk_command_buffer_reset -> vk_dynamic_graphics_state_clear. */
      memset(&cmd->state.gfx, 0,
             offsetof(struct kk_graphics_state, _dynamic_vi));
      if (cmd->cs_used)
         memset(&cmd->state.cs, 0, sizeof(cmd->state.cs));
      if (cmd->rt_used)
         memset(&cmd->state.rt, 0, sizeof(cmd->state.rt));
      memset(&cmd->state.cond_render, 0, sizeof(cmd->state.cond_render));
      memset(cmd->state.shaders, 0, sizeof(cmd->state.shaders));
      cmd->state.root_addr = 0u;
      cmd->state.dirty_shaders = 0u;
   } else {
      memset(&cmd->state, 0, sizeof(cmd->state));
   }
   cmd->gfx_used = false;
   cmd->cs_used = false;
   cmd->rt_used = false;
   cmd->uses_heap = false;
   cmd->keeps_heap = false;
   cmd->in_meta = false;

   /* Always scrub KK_KOSM_AUTO_DRAWS small-draw cache (points into uploader BO). */
   cmd->small_draw_limit = 0u;
   cmd->multi_draws = false;
   cmd->auto_draws = false;
   memset(cmd->small_capacity, 0, sizeof(cmd->small_capacity));
   memset(cmd->small_indices, 0, sizeof(cmd->small_indices));

   cmd->merge.active = false;
   cmd->merge.joined = false;
   cmd->merge.pending = NULL;
   cmd->merge.starts = 0;
   cmd->merge.joins = 0;
   memset(&cmd->merge.sig, 0, sizeof(cmd->merge.sig));

   memset(cmd->barrier.pending_after, 0, sizeof(cmd->barrier.pending_after));
   cmd->barrier.encoder_producer.after = 0u;
   cmd->barrier.encoder_producer.before = 0u;
   memset(cmd->barrier.chained_stages, 0, sizeof(cmd->barrier.chained_stages));
   memset(cmd->barrier.needs_consumer_barrier, 0,
          sizeof(cmd->barrier.needs_consumer_barrier));
   memset(cmd->barrier.render_needs_consumer, 0,
          sizeof(cmd->barrier.render_needs_consumer));
}

static void
kk_reset_cmd_buffer(struct vk_command_buffer *vk_cmd_buffer,
                    VkCommandBufferResetFlags flags)
{
   struct kk_cmd_buffer *cmd =
      container_of(vk_cmd_buffer, struct kk_cmd_buffer, vk);
   const bool release_resources =
      (flags & VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT) != 0;

   kk_reset_cmd_buffer_internal(cmd, release_resources);
#if KK_PVG_TRACKING
   /* Also how the Vulkan pool takes back a freed command buffer. */
   if (release_resources)
      pvg_command_buffer_give_back(cmd->metal.cmd_buf);
#endif
   vk_command_buffer_reset(&cmd->vk);
   cmd->submitted = false;
   cmd->enqueue_for_replay = false;
   cmd->one_time_submit = false;
   cmd->simultaneous_use = false;
}

const struct vk_command_buffer_ops kk_cmd_buffer_ops = {
   .create = kk_create_cmd_buffer,
   .reset = kk_reset_cmd_buffer,
   .destroy = kk_destroy_cmd_buffer,
};

VKAPI_ATTR VkResult VKAPI_CALL
kk_BeginCommandBuffer(VkCommandBuffer commandBuffer,
                      const VkCommandBufferBeginInfo *pBeginInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);

   /* If this is the first time starting the command buffer allocate Metal
    * resources */
   if (cmd->metal.cmd_buf == NULL) {
      cmd->metal.cmd_buf = kk_cmd_pool_get_cmd_buf(pool);

      if (cmd->metal.cmd_buf == NULL)
         goto fail_cmd;

      if (cmd->vk.base.object_name)
         mtl_command_buffer_set_label(cmd->metal.cmd_buf,
                                      cmd->vk.base.object_name);
   }

   vk_command_buffer_begin(&cmd->vk, pBeginInfo);
   cmd->merge.enabled = cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY &&
                        kk_pass_merge_enabled();
   cmd->merge.active = false;
   cmd->merge.joined = false;
   cmd->merge.starts = cmd->merge.joins = 0;
#if KK_REMOTE && (defined(__linux__) || defined(_WIN32))
   if (cmd->profile)
      *cmd->profile = (struct kk_pass_profile){0};
   cmd->small_draw_limit = 0;
   if (cmd->vk.level == VK_COMMAND_BUFFER_LEVEL_PRIMARY &&
       debug_get_option_kosm_small_draws()) {
      cmd->small_draw_limit = CLAMP(debug_get_option_kosm_draw_limit(), 16, 256);
      cmd->multi_draws = debug_get_option_kosm_multi_draws();
      cmd->auto_draws = debug_get_option_kosm_auto_draws();
      memset(cmd->small_capacity, 0, sizeof(cmd->small_capacity));
   }
#endif
   cmd->enqueue_for_replay =
      cmd->vk.level != VK_COMMAND_BUFFER_LEVEL_PRIMARY ||
      (!(pBeginInfo->flags & VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT) &&
       debug_get_option_kosm_primary_replay());
   cmd->one_time_submit =
      pBeginInfo->flags & VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
   cmd->simultaneous_use =
      pBeginInfo->flags & VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;

   /* vk_command_buffer_begin will reset the command buffer meaning the
    * allocator may be returned to the pool. Request a new one. */
   if (cmd->metal.allocator == NULL) {
      cmd->metal.allocator = kk_cmd_pool_get_allocator(pool);

      if (cmd->metal.allocator == NULL)
         goto fail_allocator;
   }
   mtl_begin_command_buffer(cmd->metal.cmd_buf, cmd->metal.allocator);
   kk_gpu_time_begin(cmd, true);

   return VK_SUCCESS;

fail_allocator:
   kk_cmd_pool_return_cmd_buf(kk_cmd_buffer_pool(cmd), cmd->metal.cmd_buf);
   cmd->metal.cmd_buf = NULL;
fail_cmd:
   return VK_ERROR_OUT_OF_DEVICE_MEMORY;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_EndCommandBuffer(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   end_recording(cmd);

   return vk_command_buffer_end(&cmd->vk);
}

static void
kk_encoder_update_debug(struct kk_cmd_buffer *cmd, mtl_command_encoder *encoder)
{
   /* Since there are many Metal command buffers and encoders for each Vulkan
    * command buffer, we need to copy debug state from Vulkan to Metal when
    * new Metal objects are created. */
   if (cmd->vk.base.object_name)
      mtl_encoder_set_label(encoder, cmd->vk.base.object_name);

   util_dynarray_foreach(&cmd->vk.labels, VkDebugUtilsLabelEXT, label)
      mtl_encoder_push_debug_group(encoder, label->pLabelName);
}

void
kk_cmd_add_pending_barrier(struct kk_cmd_buffer *cmd,
                           enum mtl_stages after_stages,
                           enum mtl_stages before_stages)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   enum mtl_stages enabled_stages = kk_enabled_stages(dev);

   after_stages &= enabled_stages;
   before_stages &= enabled_stages;
   if (after_stages == 0u || before_stages == 0u)
      return;

   u_foreach_bit(i, (uint32_t)before_stages) {
      enum mtl_stages stage = (enum mtl_stages)(1u << i);
      cmd->barrier.pending_after[mtl_stage_to_index(stage)] |= after_stages;
   }
}

void
kk_cmd_add_encoder_producer_barrier(struct kk_cmd_buffer *cmd,
                                    enum mtl_stages after_stages,
                                    enum mtl_stages before_stages)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   enum mtl_stages enabled_stages = kk_enabled_stages(dev);

   after_stages &= enabled_stages;
   before_stages &= enabled_stages;
   if (after_stages == 0u || before_stages == 0u)
      return;

   cmd->barrier.encoder_producer.after |= after_stages;
   cmd->barrier.encoder_producer.before |= before_stages;
}

bool
kk_cmd_has_pending_barrier(const struct kk_cmd_buffer *cmd,
                           enum mtl_stages before_mask)
{
   u_foreach_bit(i, (uint32_t)before_mask) {
      enum mtl_stages stage = (enum mtl_stages)(1u << i);
      if (cmd->barrier.pending_after[mtl_stage_to_index(stage)] != 0u)
         return true;
   }
   return false;
}

static void
kk_cmd_flush_pending_barriers(struct kk_cmd_buffer *cmd,
                              mtl_command_encoder *encoder, bool is_render)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   enum mtl_stages mine =
      (is_render ? MTL_STAGES_ALL_RENDER_ENCODER
                 : MTL_STAGES_ALL_COMPUTE_ENCODER) &
      enabled_stages;
   enum mtl_stages *needs = is_render ? cmd->barrier.render_needs_consumer
                                      : cmd->barrier.needs_consumer_barrier;

   enum mtl_stages stage_need[10] = {0};
   enum mtl_stages pending_before = 0u;
   u_foreach_bit(i, (uint32_t)mine) {
      enum mtl_stages stage = (enum mtl_stages)(1u << i);
      unsigned idx = mtl_stage_to_index(stage);
      enum mtl_stages after = cmd->barrier.pending_after[idx] & enabled_stages;
      cmd->barrier.pending_after[idx] = 0u;
      enum mtl_stages need = after & needs[idx];
      if (need != 0u) {
         stage_need[idx] = need;
         pending_before |= stage;
         needs[idx] &= ~need;
      }
   }

   /* Group before-stages that share the exact same required after-stage mask
    * into a single barrierAfterQueueStages call without forming false
    * Cartesian products across unrelated stages. */
   while (pending_before != 0u) {
      unsigned first_bit = ffs((uint32_t)pending_before) - 1u;
      enum mtl_stages first_stage = (enum mtl_stages)(1u << first_bit);
      enum mtl_stages target_after =
         stage_need[mtl_stage_to_index(first_stage)];
      enum mtl_stages group_before = 0u;

      u_foreach_bit(i, (uint32_t)pending_before) {
         enum mtl_stages stage = (enum mtl_stages)(1u << i);
         if (stage_need[mtl_stage_to_index(stage)] == target_after)
            group_before |= stage;
      }

      mtl_barrier_after_queue_stages(encoder, target_after, group_before,
                                     MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      pending_before &= ~group_before;
   }
}

static bool
kk_merge_att_compatible(const struct kk_merge_att *prev,
                        const struct kk_merge_att *next,
                        const struct kk_attachment *next_att, bool whole_fb,
                        VkImageAspectFlags aspect, bool prev_waited_fragment)
{
   if (prev->present != next->present)
      return false;
   if (!prev->present)
      return true;
   if (prev->image != next->image || prev->mtl_tex != next->mtl_tex ||
       prev->vk_format != next->vk_format || prev->level != next->level ||
       prev->slice != next->slice || prev->read_only != next->read_only)
      return false;
   if (next_att->load_op == VK_ATTACHMENT_LOAD_OP_CLEAR)
      return false;
   if (kk_attachment_do_renderpass_resolve(next_att, whole_fb, aspect))
      return false;
   /* If Pass 1 did not write this attachment (read-only LOAD/NONE + NONE) and
    * Pass 2 writes it, an earlier encoder before Pass 1 could have been
    * reading the attachment concurrently with Pass 1. Require that Pass 1's
    * encoder already waited on prior FRAGMENT stages so joining cannot cause a
    * WAR hazard on tile store. */
   if (!prev->wrote && next->wrote && !prev_waited_fragment)
      return false;
   return true;
}

static bool
kk_merge_sig_compatible(const struct kk_cmd_buffer *cmd,
                        const struct kk_merge_sig *prev,
                        const struct kk_merge_sig *next,
                        const struct kk_rendering_state *render)
{
   if (!prev->has_any_attachment || !next->has_any_attachment)
      return false;
   if (prev->area.offset.x != next->area.offset.x ||
       prev->area.offset.y != next->area.offset.y ||
       prev->area.extent.width != next->area.extent.width ||
       prev->area.extent.height != next->area.extent.height ||
       prev->layer_count != next->layer_count ||
       prev->view_mask != next->view_mask || prev->samples != next->samples ||
       prev->color_mask != next->color_mask)
      return false;

   const bool prev_waited_fragment =
      (cmd->barrier.render_needs_consumer[mtl_stage_to_index(MTL_STAGE_FRAGMENT)] &
       MTL_STAGE_FRAGMENT) == 0u;
   const bool whole_fb = render->rendering_to_whole_framebuffer;

   u_foreach_bit(logical, next->color_mask) {
      const struct kk_attachment *next_att = NULL;
      for (uint32_t i = 0; i < render->color_att_count; i++) {
         if (render->color_att[i].iview && render->color_map[i] == logical) {
            next_att = &render->color_att[i];
            break;
         }
      }
      if (!next_att ||
          !kk_merge_att_compatible(&prev->color[logical], &next->color[logical],
                                   next_att, whole_fb,
                                   VK_IMAGE_ASPECT_COLOR_BIT,
                                   prev_waited_fragment))
         return false;
   }

   if (prev->depth.present || next->depth.present) {
      if (!render->depth_att.iview ||
          !kk_merge_att_compatible(&prev->depth, &next->depth,
                                   &render->depth_att, whole_fb,
                                   VK_IMAGE_ASPECT_DEPTH_BIT,
                                   prev_waited_fragment))
         return false;
   }

   if (prev->stencil.present || next->stencil.present) {
      if (!render->stencil_att.iview ||
          !kk_merge_att_compatible(&prev->stencil, &next->stencil,
                                   &render->stencil_att, whole_fb,
                                   VK_IMAGE_ASPECT_STENCIL_BIT,
                                   prev_waited_fragment))
         return false;
   }

   return true;
}

static void
kk_emit_parked_store_ops(mtl_render_encoder *encoder,
                         const struct kk_merge_sig *sig)
{
   u_foreach_bit(logical, sig->color_mask) {
      if (sig->color[logical].store_action != MTL_STORE_ACTION_UNKNOWN)
         mtl_render_set_color_store_action(
            encoder, sig->color[logical].store_action, logical);
   }
   if (sig->depth.present &&
       sig->depth.store_action != MTL_STORE_ACTION_UNKNOWN)
      mtl_render_set_depth_store_action(encoder, sig->depth.store_action);
   if (sig->stencil.present &&
       sig->stencil.store_action != MTL_STORE_ACTION_UNKNOWN)
      mtl_render_set_stencil_store_action(encoder, sig->stencil.store_action);
}

void
cs_start_render(struct kk_cmd_buffer *cmd)
{
   /* Internal restarts (barrier, query page, meta) always split. */
   cs_begin_render_pass(cmd, NULL);
}

void
cs_begin_render_pass(struct kk_cmd_buffer *cmd,
                     const struct kk_merge_sig *candidate)
{
   struct kk_graphics_state *state = &cmd->state.gfx;
   uint32_t view_mask = state->render.view_mask;
   assert(state->render_pass_descriptor);

   if (cmd->merge.enabled)
      cmd->merge.starts++;

   if (cmd->merge.pending && candidate &&
       kk_merge_sig_compatible(cmd, &cmd->merge.sig, candidate, &state->render)) {
      assert(!cmd->metal.render && !cmd->metal.compute);
      cmd->metal.render = cmd->merge.pending;
      cmd->merge.pending = NULL;
      cmd->merge.joins++;
      if (cmd->profile)
         cmd->profile->counts.joined++;
      cmd->merge.joined = true;
      /* All between-pass barriers permitted while parked are strictly
       * attachment-only (color/depth/stencil). Within a single Metal render
       * encoder over identical attachments, tile hardware strictly orders
       * attachment RAW/WAW/WAR in draw submission order, so neither an
       * intra-encoder barrier nor a queue FRAGMENT->FRAGMENT barrier is needed.
       * Clear only the attachment FRAGMENT->FRAGMENT bit; any other pending
       * pre-Pass-1 stage is still filtered via render_needs_consumer below. */
      cmd->barrier.pending_after[mtl_stage_to_index(MTL_STAGE_FRAGMENT)] &=
         ~MTL_STAGE_FRAGMENT;
   } else {
      cs_end(cmd);
      cmd->metal.render = mtl_new_render_command_encoder_with_descriptor(
         cmd->metal.cmd_buf, state->render_pass_descriptor);
      if (cmd->profile)
         cmd->profile->counts.render++;
      kk_encoder_update_debug(cmd, cmd->metal.render);
      for (unsigned i = 0u; i < ARRAY_SIZE(cmd->barrier.render_needs_consumer);
           i++) {
         cmd->barrier.render_needs_consumer[i] = MTL_STAGE_ALL;
      }
   }
   kk_cmd_flush_pending_barriers(cmd, cmd->metal.render, true);
   if (candidate) {
      struct kk_merge_sig merged = *candidate;
      if (cmd->merge.joined) {
         u_foreach_bit(l, merged.color_mask)
            merged.color[l].wrote |= cmd->merge.sig.color[l].wrote;
         merged.depth.wrote |= cmd->merge.sig.depth.wrote;
         merged.stencil.wrote |= cmd->merge.sig.stencil.wrote;
      }
      cmd->merge.sig = merged;
      cmd->merge.active = true;
   } else {
      cmd->merge.active = false;
   }
   /* Starting a new render pass means we already flushed and no barrier is
    * needed. */
   state->render.write_available = false;
   state->render.ds_write_available = false;
   state->render.storage_write_available = false;

   kk_set_view_mask(cmd->metal.render, view_mask);

   /* Argument table won't ever change */
   mtl_render_set_argument_table(
      cmd->metal.render, cmd->argument_table,
      MTL_RENDER_STAGE_VERTEX | MTL_RENDER_STAGE_FRAGMENT);

   kk_cmd_buffer_dirty_all_gfx(cmd);
}

void
kk_set_view_mask(mtl_render_encoder *encoder, uint32_t view_mask)
{
   uint32_t layer_ids[KK_MAX_MULTIVIEW_VIEW_COUNT] = {};
   uint32_t count = 0;
   u_foreach_bit(id, view_mask)
      layer_ids[count++] = id;
   mtl_set_vertex_amplification_count(encoder, layer_ids, MAX2(count, 1));
}

mtl_render_encoder *
cs_get_render(struct kk_cmd_buffer *cmd)
{
   struct kk_graphics_state *gfx = &cmd->state.gfx;

   if (gfx->need_to_start_render_pass) {
      gfx->render.samples = gfx->pipeline_sample_count;
      mtl_render_pass_descriptor_set_default_raster_sample_count(
         cmd->state.gfx.render_pass_descriptor, gfx->render.samples);
      gfx->need_to_start_render_pass = false;
      cs_start_render(cmd);
   }

   assert(!kk_cmd_has_pending_barrier(cmd, MTL_STAGES_ALL_RENDER_ENCODER));

   return cmd->metal.render;
}

/* A pass is cut in two. split_texels: how many texels of its attachments are
 * stored for that and loaded again, each at most once for every sample. */
static void
profile_split(struct kk_cmd_buffer *cmd)
{
   const struct kk_rendering_state *r = &cmd->state.gfx.render;
   struct kk_pass_counts *c = &cmd->profile->counts;
   uint64_t attachments = r->depth_att.iview || r->stencil_att.iview;
   for (uint32_t i = 0; i < r->color_att_count; i++)
      attachments += r->color_att[i].iview != NULL;
   const uint64_t layers =
      r->view_mask ? util_bitcount(r->view_mask) : MAX2(r->layer_count, 1u);
   c->split_compute++;
   c->split_texels += attachments * layers * MAX2(r->samples, 1u) *
                      r->area.extent.width * r->area.extent.height;
}

void
cs_suspend_render(struct kk_cmd_buffer *cmd)
{
   kk_pass_interrupt(cmd->profile, KK_PASS_cut_compute);
   if (cmd->merge.pending)
      cs_end(cmd);

   /* If we are inside render, we need to force a restart later */
   if (cmd->metal.render) {
      if (cmd->profile)
         profile_split(cmd);
      kk_apply_attachment_store_ops(cmd, true);
      kk_cmd_add_encoder_producer_barrier(cmd, MTL_STAGE_FRAGMENT,
                                          MTL_STAGE_FRAGMENT);
      cs_end(cmd);
      kk_cmd_buffer_dirty_all_gfx(cmd);
      cmd->state.gfx.need_to_start_render_pass = true;
   }
}

static struct {
   const char *who;
   int kernel;
   uint32_t cuts;
} kk_splits[48];

void
kk_split_report(FILE *out)
{
   fprintf(out, "kosm-split-v1");
   for (unsigned i = 0; i < ARRAY_SIZE(kk_splits) && kk_splits[i].who; i++) {
      uint32_t n = p_atomic_xchg(&kk_splits[i].cuts, 0);
      if (n)
         fprintf(out, " %s/%d=%u", kk_splits[i].who, kk_splits[i].kernel, n);
   }
   fprintf(out, "\n");
}

mtl_compute_encoder *
cs_get_compute_from(struct kk_cmd_buffer *cmd, const char *who, int kernel)
{
   if (cmd->profile && cmd->metal.render) {
      for (unsigned i = 0; i < ARRAY_SIZE(kk_splits); i++) {
         /* A diagnostic: two callers that claim a free row at the same
          * moment may count into one row. */
         if (!kk_splits[i].who) {
            kk_splits[i].kernel = kernel;
            kk_splits[i].who = who;
         }
         if (kk_splits[i].who == who && kk_splits[i].kernel == kernel) {
            p_atomic_inc(&kk_splits[i].cuts);
            break;
         }
      }
   }
   cs_suspend_render(cmd);
   if (cmd->metal.compute == NULL) {
      cmd->metal.compute = mtl_new_compute_command_encoder(cmd->metal.cmd_buf);
      cmd->ts_waited_for_render = false;
      if (cmd->profile)
         cmd->profile->counts.compute++;
      mtl_compute_set_argument_table(cmd->metal.compute, cmd->argument_table);
      kk_encoder_update_debug(cmd, cmd->metal.compute);

      for (unsigned i = 0u; i < ARRAY_SIZE(cmd->barrier.needs_consumer_barrier);
           i++) {
         cmd->barrier.needs_consumer_barrier[i] = MTL_STAGE_ALL;
      }

      kk_cmd_flush_pending_barriers(cmd, cmd->metal.compute, false);
   }

   assert(!kk_cmd_has_pending_barrier(cmd, MTL_STAGES_ALL_COMPUTE_ENCODER));

   return cmd->metal.compute;
}

static void
end_encoder(struct kk_cmd_buffer *cmd, mtl_command_encoder *encoder)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   enum mtl_stages enabled_stages = kk_enabled_stages(dev);

   enum mtl_stages after = cmd->barrier.encoder_producer.after & enabled_stages;
   enum mtl_stages before =
      cmd->barrier.encoder_producer.before & enabled_stages;

   /* Resolving the counter heap is part of MTL_STAGE_BLIT. Fold it into the
    * same trailing producer barrier so at most one S_BARRIER(STAGES) stands
    * immediately before S_END_ENCODER. */
   if (util_dynarray_num_elements(&cmd->ts_resolves, struct kk_ts_resolve) > 0u) {
      after |= enabled_stages;
      before |= MTL_STAGE_BLIT & enabled_stages;
   }

   cmd->barrier.encoder_producer.after = 0u;
   cmd->barrier.encoder_producer.before = 0u;

   if (after != 0u && before != 0u) {
      mtl_barrier_after_stages(encoder, after, before,
                               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      /* barrierAfterStages orders `after` from this and all prior encoders
       * before `before` of all subsequent encoders, satisfying any matching
       * pending consumer barrier bits already queued. */
      u_foreach_bit(i, (uint32_t)before) {
         enum mtl_stages stage = (enum mtl_stages)(1u << i);
         cmd->barrier.pending_after[mtl_stage_to_index(stage)] &= ~after;
      }
   }

   mtl_end_encoding(encoder);
   mtl_release(encoder);

   /* Fold the pending timestamp counter-heap resolves into `cmd_buf` */
   util_dynarray_foreach(&cmd->ts_resolves, struct kk_ts_resolve, r) {
      mtl_command_resolve_counter_heap(cmd->metal.cmd_buf, r->heap, r->index,
                                       1u, r->dst_addr);
   }

   util_dynarray_clear(&cmd->ts_resolves);
}

void
kk_cmd_barrier(struct kk_cmd_buffer *cmd, enum mtl_stages after_stages,
               enum mtl_stages before_stages)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   assert(cmd->metal.render == NULL);

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   after_stages &= enabled_stages;
   before_stages &= enabled_stages;

   if (after_stages == 0u || before_stages == 0u)
      return;

   if (cmd->metal.compute) {
      enum mtl_stages used_stages = mtl_compute_used_stages(cmd->metal.compute);
      enum mtl_stages compute_before =
         before_stages & MTL_STAGES_ALL_COMPUTE_ENCODER;
      enum mtl_stages non_compute_before =
         before_stages & ~MTL_STAGES_ALL_COMPUTE_ENCODER;

      if (compute_before != 0u) {
         enum mtl_stages consumer_after = 0u;
         enum mtl_stages consumer_before = 0u;
         u_foreach_bit(i, (uint32_t)compute_before) {
            /* Look for stage->stage combinations for which we haven't emitted a
             * consumer barrier in this encoder. */
            enum mtl_stages stage = (enum mtl_stages)(1u << i);
            unsigned index = mtl_stage_to_index(stage);
            enum mtl_stages need =
               after_stages & cmd->barrier.needs_consumer_barrier[index];
            if (need != 0u) {
               consumer_after |= need;
               consumer_before |= stage;
               cmd->barrier.needs_consumer_barrier[index] &= ~after_stages;
            }
         }
         if (consumer_after != 0u) {
            /* Make work from previous encoders available for commands in this
             * and subsequent encoders. */
            mtl_barrier_after_queue_stages(
               cmd->metal.compute, consumer_after, consumer_before,
               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
         }
      }

      if (used_stages & after_stages) {
         /* Make work from this and previous encoders available for subsequent
          * encoders via one coalesced trailing barrier at end_encoder(). */
         kk_cmd_add_encoder_producer_barrier(cmd, after_stages, before_stages);

         if (compute_before != 0u) {
            /* Make work from this encoder available for future commands in this
             * encoder. */
            mtl_barrier_after_encoder_stages(
               cmd->metal.compute, after_stages & used_stages, compute_before,
               MTL_VISIBILITY_OPTION_DEVICE);
         }
      } else if (non_compute_before != 0u) {
         /* Defer non-compute before-stages to the next matching encoder (or
          * end_recording()) instead of stalling unrelated stages here. */
         kk_cmd_add_pending_barrier(cmd, after_stages, non_compute_before);
      }
   } else {
      /* Don't start a compute encoder for the barrier, let the next matching
       * encoder flush it using a consumer barrier. */
      kk_cmd_add_pending_barrier(cmd, after_stages, before_stages);
   }
}

enum mtl_stages
kk_cmd_add_chained_barrier_stages(struct kk_cmd_buffer *cmd,
                                  enum mtl_stages after_stages,
                                  enum mtl_stages before_stages)
{
   /*
    * Vulkan execution dependency chains:
    * There's two pipeline barriers: STAGE A -> STAGE B + STAGE B -> STAGE C
    * STAGE C is guaranteed to wait for STAGE A even if there was never any work
    * that fits STAGE B.
    * Metal doesn't guarantee this and will just drop the barrier if there's no
    * work for a stage. So we need to work around that.
    */

   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   after_stages &= enabled_stages;
   before_stages &= enabled_stages;

   /* Collect all chained stages for the stages we need to wait for */
   enum mtl_stages chained_stages = 0u;
   u_foreach_bit(i, (uint32_t)after_stages) {
      enum mtl_stages stage = (enum mtl_stages)(1u << i);
      unsigned index = mtl_stage_to_index(stage);
      chained_stages |= cmd->barrier.chained_stages[index];
   }

   /* Add all chained stages to each of the stage we delay */
   u_foreach_bit(i, (uint32_t)before_stages) {
      enum mtl_stages stage = (enum mtl_stages)(1u << i);
      unsigned index = mtl_stage_to_index(stage);
      cmd->barrier.chained_stages[index] |=
         (after_stages | chained_stages) & ~stage;
   }
   return chained_stages;
}

static void
flush_post_render_writes(struct kk_cmd_buffer *cmd)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   assert(cmd->metal.render == NULL);

   if (!util_dynarray_num_elements(&cmd->post_render_writes,
                                   struct libkk_imm_write))
      return;

   kk_cmd_add_pending_barrier(
      cmd, MTL_STAGES_ALL_RENDER_ENCODER & kk_enabled_stages(dev),
      MTL_STAGE_DISPATCH);

   util_dynarray_foreach(&cmd->post_render_writes, struct libkk_imm_write, w) {
      libkk_write_u32(cmd, kk_grid_1d(1), true, (uint64_t)w->address, w->value);
   }

   util_dynarray_clear(&cmd->post_render_writes);
}

void
cs_end(struct kk_cmd_buffer *cmd)
{
   assert(cmd);

   kk_pass_interrupt(cmd->profile, KK_PASS_cut_other);
   cmd->merge.active = false;
   cmd->merge.joined = false;
   if (cmd->merge.pending) {
      assert(!cmd->metal.render && !cmd->metal.compute);
      kk_emit_parked_store_ops(cmd->merge.pending, &cmd->merge.sig);
      cmd->metal.render = cmd->merge.pending;
      cmd->merge.pending = NULL;
      kk_gpu_time_before_end(cmd, true);
      end_encoder(cmd, cmd->metal.render);
      cmd->metal.render = NULL;
      kk_gpu_time_after_end(cmd, true);
   }

   /* Render first as it may open a compute encoder for post render writes. */
   if (cmd->metal.render) {
      kk_gpu_time_before_end(cmd, true);
      end_encoder(cmd, cmd->metal.render);
      cmd->metal.render = NULL;
      kk_gpu_time_after_end(cmd, true);

      /* The stage map is only valid for the current render encoder */
      util_dynarray_clear(&cmd->ts_stage_map);
      flush_post_render_writes(cmd);
   }

   if (cmd->metal.compute) {
      kk_gpu_time_before_end(cmd, false);
      end_encoder(cmd, cmd->metal.compute);
      cmd->metal.compute = NULL;
      kk_gpu_time_after_end(cmd, false);
   }
}

void
kk_cmd_bind_root_to_argument_table(struct kk_cmd_buffer *cmd, uint64_t addr)
{
   if (cmd->state.root_addr == addr)
      return;
   mtl_set_address(cmd->argument_table, addr, 0u);
   cmd->state.root_addr = addr;
}

/* Returns true if a render pass split is required. The main cases are:
 * - Texture write -> barrier -> attachment read
 * - Attachment write -> barrier -> texture read
 * - Depth/stencil or MSAA write -> barrier -> input attachment read (lowered
 *   to texture reads by msl_nir_lower_input_attachments.c)
 *
 * For single-sample color attachment write -> barrier -> color attachment /
 * input attachment read, regular MSAA color/depth blending, execution-only
 * barriers, and pure pre-raster buffer barriers (VERTEX/OBJECTS/MESH ->
 * VERTEX/FRAGMENT/OBJECTS/MESH without indirect/input/memory reads), there is
 * no need to split the render pass.
 */
static bool
kk_barrier_requires_encoder_split(struct kk_cmd_buffer *cmd,
                                  const VkDependencyInfo *dep,
                                  enum mtl_stages after_stages)
{
   const VkAccessFlags2 texture_read_access =
      VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
      VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_MEMORY_READ_BIT;
   const VkAccessFlags2 any_write_access =
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT;
   const VkAccessFlags2 ds_write_access =
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT;
   const VkAccessFlags2 storage_write_access =
      VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT |
      VK_ACCESS_2_MEMORY_WRITE_BIT;
   const enum mtl_stages pre_raster =
      MTL_STAGE_VERTEX | MTL_STAGE_OBJECTS | MTL_STAGE_MESH;
   struct kk_rendering_state *render = &cmd->state.gfx.render;
   const bool has_ds =
      render->depth_att.iview != NULL || render->stencil_att.iview != NULL;
   const bool had_prior_write = render->write_available ||
                                render->ds_write_available ||
                                render->storage_write_available;

   VkAccessFlags2 src = 0, dst = 0;
   for (uint32_t i = 0; i < dep->memoryBarrierCount; i++) {
      src |= dep->pMemoryBarriers[i].srcAccessMask;
      dst |= dep->pMemoryBarriers[i].dstAccessMask;
   }
   for (uint32_t i = 0; i < dep->bufferMemoryBarrierCount; i++) {
      src |= dep->pBufferMemoryBarriers[i].srcAccessMask;
      dst |= dep->pBufferMemoryBarriers[i].dstAccessMask;
   }
   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; i++) {
      src |= dep->pImageMemoryBarriers[i].srcAccessMask;
      dst |= dep->pImageMemoryBarriers[i].dstAccessMask;
   }

   /* Pure pre-raster buffer barrier (e.g. VS/MS writes SSBO -> VS/FS reads
    * SSBO) with no prior unsplit writes in this pass: Metal's
    * barrierAfterEncoderStages(pre_raster, before, RESOURCE_ALIAS) orders
    * device-memory buffer accesses in-encoder without flushing tile memory. */
   const bool pure_preraster_buf =
      !had_prior_write && dep->memoryBarrierCount == 0u &&
      dep->imageMemoryBarrierCount == 0u &&
      dep->bufferMemoryBarrierCount > 0u &&
      (after_stages & pre_raster) != 0u &&
      (after_stages & ~pre_raster) == 0u &&
      !(src & (VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
               VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)) &&
      !(dst & (VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
               VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT |
               VK_ACCESS_2_MEMORY_READ_BIT));

   if (src & any_write_access)
      render->write_available = true;
   if (has_ds && (src & ds_write_access))
      render->ds_write_available = true;
   if (src & storage_write_access)
      render->storage_write_available = true;

   if (pure_preraster_buf)
      return false;

   if (render->write_available && (dst & texture_read_access))
      return true;

#if KK_REMOTE
   if (render->storage_write_available &&
       (dst & (VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
               VK_ACCESS_2_MEMORY_READ_BIT)))
      return true;
#endif

   return ((render->samples > 1 && render->write_available) ||
           render->ds_write_available || render->storage_write_available) &&
          (dst & VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT);
}

enum mtl_stages
kk_pipeline_stages_to_mtl_stages(VkPipelineStageFlagBits2 stages, bool is_src,
                                 bool cond_rendering_ext_enabled)
{
   if (stages & VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR) {
      stages &= ~VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR;
      stages |= VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT |
                VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT;
   }
   return vk_pipeline_stages_to_mtl_stages(stages, is_src,
                                           cond_rendering_ext_enabled);
}

void
kk_dependency_info_to_mtl(const VkDependencyInfo *pDependencyInfo,
                          enum mtl_stages *after_stages,
                          enum mtl_stages *before_stages,
                          bool cond_rendering_ext_enabled)
{
   VkPipelineStageFlags2 src_stages = 0;
   VkPipelineStageFlags2 dst_stages = 0;

   for (uint32_t i = 0; i < pDependencyInfo->memoryBarrierCount; i++) {
      src_stages |= pDependencyInfo->pMemoryBarriers[i].srcStageMask;
      dst_stages |= pDependencyInfo->pMemoryBarriers[i].dstStageMask;
   }
   for (uint32_t i = 0; i < pDependencyInfo->bufferMemoryBarrierCount; i++) {
      src_stages |= pDependencyInfo->pBufferMemoryBarriers[i].srcStageMask;
      dst_stages |= pDependencyInfo->pBufferMemoryBarriers[i].dstStageMask;
   }
   for (uint32_t i = 0; i < pDependencyInfo->imageMemoryBarrierCount; i++) {
      src_stages |= pDependencyInfo->pImageMemoryBarriers[i].srcStageMask;
      dst_stages |= pDependencyInfo->pImageMemoryBarriers[i].dstStageMask;
   }

   if (after_stages)
      *after_stages = kk_pipeline_stages_to_mtl_stages(
         src_stages, true, cond_rendering_ext_enabled);
   if (before_stages)
      *before_stages = kk_pipeline_stages_to_mtl_stages(
         dst_stages, false, cond_rendering_ext_enabled);
}

static bool
kk_merge_sig_lookup_image(const struct kk_merge_sig *sig,
                          const struct vk_image *image, bool *is_writable_out)
{
   bool found = false;
   bool writable = false;
   u_foreach_bit(l, sig->color_mask) {
      if (sig->color[l].image == image) {
         found = true;
         writable |= !sig->color[l].read_only;
      }
   }
   if (sig->depth.present && sig->depth.image == image) {
      found = true;
      writable |= !sig->depth.read_only;
   }
   if (sig->stencil.present && sig->stencil.image == image) {
      found = true;
      writable |= !sig->stencil.read_only;
   }
   if (is_writable_out)
      *is_writable_out = writable;
   return found;
}

static bool
kk_merge_layout_ok(VkImageLayout layout, bool is_writable,
                   bool runtime_rp_barrier, bool is_old)
{
   switch (layout) {
   case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL:
      return true;
   case VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_STENCIL_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL:
   case VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL:
   case VK_IMAGE_LAYOUT_READ_ONLY_OPTIMAL:
      return !is_writable;
   case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
   case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
      return runtime_rp_barrier;
   case VK_IMAGE_LAYOUT_UNDEFINED:
      return runtime_rp_barrier && is_old;
   default:
      return false;
   }
}

static bool
kk_barrier_compatible_with_merge(const struct kk_cmd_buffer *cmd,
                                 const VkDependencyInfo *dep)
{
   if (!cmd->merge.pending || dep->bufferMemoryBarrierCount != 0u)
      return false;

   const bool rt_rp = cmd->vk.runtime_rp_barrier;
   const VkPipelineStageFlags2 att_stages =
      VK_PIPELINE_STAGE_2_NONE | VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT |
      VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT |
      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT |
      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT;
   const VkAccessFlags2 att_access =
      VK_ACCESS_2_NONE | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
      VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

   const VkPipelineStageFlags2 allowed_stages =
      att_stages | (rt_rp ? VK_PIPELINE_STAGE_2_TRANSFER_BIT : 0ull);
   const VkAccessFlags2 allowed_access =
      att_access | (rt_rp ? VK_ACCESS_2_TRANSFER_READ_BIT : 0ull);

   for (uint32_t i = 0; i < dep->memoryBarrierCount; i++) {
      const VkMemoryBarrier2 *b = &dep->pMemoryBarriers[i];
      /* Implicit layout-transition subpass dependencies emitted by
       * vk_render_pass.c pair ALL_COMMANDS on one side with NONE on the
       * other and no shader access. */
      if (rt_rp && b->srcStageMask == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT &&
          b->dstStageMask == VK_PIPELINE_STAGE_2_NONE &&
          b->dstAccessMask == VK_ACCESS_2_NONE &&
          !(b->srcAccessMask & ~att_access))
         continue;
      if (rt_rp && b->srcStageMask == VK_PIPELINE_STAGE_2_NONE &&
          b->dstStageMask == VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT &&
          b->srcAccessMask == VK_ACCESS_2_NONE &&
          !(b->dstAccessMask &
            ~(att_access | VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT)))
         continue;
      if (((b->srcStageMask | b->dstStageMask) & ~allowed_stages) ||
          ((b->srcAccessMask | b->dstAccessMask) & ~allowed_access))
         return false;
   }

   for (uint32_t i = 0; i < dep->imageMemoryBarrierCount; i++) {
      const VkImageMemoryBarrier2 *bar = &dep->pImageMemoryBarriers[i];
      const struct vk_image *img = vk_image_from_handle(bar->image);
      bool is_writable = false;
      if (!kk_merge_sig_lookup_image(&cmd->merge.sig, img, &is_writable))
         return false;
      if (bar->srcQueueFamilyIndex != bar->dstQueueFamilyIndex &&
          bar->srcQueueFamilyIndex != VK_QUEUE_FAMILY_IGNORED &&
          bar->dstQueueFamilyIndex != VK_QUEUE_FAMILY_IGNORED)
         return false;
      if (((bar->srcStageMask | bar->dstStageMask) & ~allowed_stages) ||
          ((bar->srcAccessMask | bar->dstAccessMask) & ~allowed_access))
         return false;
      if (!kk_merge_layout_ok(bar->oldLayout, is_writable, rt_rp, true) ||
          !kk_merge_layout_ok(bar->newLayout, is_writable, rt_rp, false))
         return false;
   }

   return true;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdPipelineBarrier2(VkCommandBuffer commandBuffer,
                       const VkDependencyInfo *pDependencyInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);

   enum mtl_stages after_stages = 0u;
   enum mtl_stages before_stages = 0u;
   kk_dependency_info_to_mtl(pDependencyInfo, &after_stages, &before_stages,
                             dev->vk.enabled_features.conditionalRendering);

   enum mtl_stages enabled_stages = kk_enabled_stages(dev);
   after_stages &= enabled_stages;
   before_stages &= enabled_stages;

   after_stages |=
      kk_cmd_add_chained_barrier_stages(cmd, after_stages, before_stages);

   const struct kk_pass_profile *profile = cmd->profile;
   if (cmd->merge.active) {
      if (!kk_barrier_compatible_with_merge(cmd, pDependencyInfo)) {
         kk_pass_interrupt(cmd->profile, KK_PASS_cut_barrier);
         kk_break_render_chain(cmd);
      }
   } else if (profile && profile->watching) {
      const struct vk_image *image = profile->image;
      bool compatible = cmd->vk.runtime_rp_barrier && profile->between &&
                        !pDependencyInfo->bufferMemoryBarrierCount;
      for (uint32_t i = 0; i < pDependencyInfo->imageMemoryBarrierCount; i++) {
         const VkImageMemoryBarrier2 *bar =
            &pDependencyInfo->pImageMemoryBarriers[i];
         compatible &= vk_image_from_handle(bar->image) == image &&
                       bar->srcQueueFamilyIndex == VK_QUEUE_FAMILY_IGNORED &&
                       bar->dstQueueFamilyIndex == VK_QUEUE_FAMILY_IGNORED;
      }
      if (!compatible)
         kk_pass_interrupt(cmd->profile, KK_PASS_cut_barrier);
   }

   if (cmd->metal.render) {
      after_stages &= MTL_STAGES_ALL_RENDER_ENCODER;
      before_stages &= MTL_STAGES_ALL_RENDER_ENCODER;

      if (kk_barrier_requires_encoder_split(cmd, pDependencyInfo,
                                            after_stages)) {
         if (cmd->profile)
            cmd->profile->counts.split_barrier++;
         kk_apply_attachment_store_ops(cmd, true);
         kk_cmd_add_encoder_producer_barrier(
            cmd, after_stages | MTL_STAGE_FRAGMENT,
            before_stages | MTL_STAGE_FRAGMENT);
         cs_end(cmd);
         cs_start_render(cmd);
      } else {
         /* Metal doesn't require a barrier for framebuffer fetch or fixed-
          * function color/depth/stencil attachment access (including MSAA).
          * Metal allows only pre-raster stages for `afterStages` in an
          * intra-render-encoder barrier. */
         after_stages &= MTL_STAGE_VERTEX | MTL_STAGE_OBJECTS | MTL_STAGE_MESH;
         if (after_stages != 0u && before_stages != 0u) {
            /* Barriers in Vulkan render passes only support stages related to
             * render passes. So we can just use the intra-encoder barrier here.
             */
            mtl_barrier_after_encoder_stages(
               cmd->metal.render, after_stages, before_stages,
               MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
         }
      }
   } else {
      kk_cmd_barrier(cmd, after_stages, before_stages);
   }
}

static void
kk_bind_descriptor_sets(struct kk_descriptor_state *desc,
                        const VkBindDescriptorSetsInfoKHR *info)
{
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout, info->layout);

   /* From the Vulkan 1.3.275 spec:
    *
    *    "When binding a descriptor set (see Descriptor Set Binding) to
    *    set number N...
    *
    *    If, additionally, the previously bound descriptor set for set
    *    N was bound using a pipeline layout not compatible for set N,
    *    then all bindings in sets numbered greater than N are
    *    disturbed."
    *
    * This means that, if some earlier set gets bound in such a way that
    * it changes set_dynamic_buffer_start[s], this binding is implicitly
    * invalidated.
    */
   uint8_t dyn_buffer_start =
      pipeline_layout->dynamic_descriptor_offset[info->firstSet];

   uint32_t next_dyn_offset = 0;
   bool changed = false;
   for (uint32_t i = 0; i < info->descriptorSetCount; ++i) {
      unsigned s = i + info->firstSet;
      VK_FROM_HANDLE(kk_descriptor_set, set, info->pDescriptorSets[i]);

      if (desc->sets[s] != set) {
         if (set != NULL) {
            desc->root.sets[s] = set->addr;
            desc->set_sizes[s] = set->size;
         } else {
            desc->root.sets[s] = 0;
            desc->set_sizes[s] = 0;
         }
         desc->sets[s] = set;

         /* Binding descriptors invalidates push descriptors */
         desc->push_dirty &= ~BITFIELD_BIT(s);
         changed = true;
      }

      if (pipeline_layout->set_layouts[s] != NULL) {
         const struct kk_descriptor_set_layout *set_layout =
            vk_to_kk_descriptor_set_layout(pipeline_layout->set_layouts[s]);

         if (set != NULL && set_layout->vk.dynamic_descriptor_count > 0) {
            for (uint32_t j = 0; j < set_layout->vk.dynamic_descriptor_count;
                 j++) {
               struct kk_buffer_address addr = set->dynamic_buffers[j];
               addr.base_addr += info->pDynamicOffsets[next_dyn_offset + j];
               struct kk_buffer_address *dst =
                  &desc->root.dynamic_buffers[dyn_buffer_start + j];
               if (dst->base_addr != addr.base_addr || dst->size != addr.size) {
                  *dst = addr;
                  changed = true;
               }
            }
            next_dyn_offset += set->layout->vk.dynamic_descriptor_count;
         }

         dyn_buffer_start += set_layout->vk.dynamic_descriptor_count;
      } else {
         assert(set == NULL);
      }
   }
   assert(dyn_buffer_start <= KK_MAX_DYNAMIC_BUFFERS);
   assert(next_dyn_offset <= info->dynamicOffsetCount);

   if (changed)
      desc->root_dirty = true;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBindDescriptorSets2KHR(
   VkCommandBuffer commandBuffer,
   const VkBindDescriptorSetsInfoKHR *pBindDescriptorSetsInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (pBindDescriptorSetsInfo->stageFlags & vk_shader_stages_from_bind_point(VK_PIPELINE_BIND_POINT_GRAPHICS)) {
      cmd->gfx_used = true;
      kk_bind_descriptor_sets(&cmd->state.gfx.descriptors,
                              pBindDescriptorSetsInfo);
   }

   if (pBindDescriptorSetsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      cmd->cs_used = true;
      kk_bind_descriptor_sets(&cmd->state.cs.descriptors,
                              pBindDescriptorSetsInfo);
   }

   if (pBindDescriptorSetsInfo->stageFlags &
       vk_shader_stages_from_bind_point(VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR)) {
      cmd->rt_used = true;
      kk_bind_descriptor_sets(&cmd->state.rt.descriptors,
                              pBindDescriptorSetsInfo);
   }
}

static struct kk_push_descriptor_set *
kk_cmd_push_descriptors(struct kk_cmd_buffer *cmd,
                        struct kk_descriptor_state *desc,
                        struct kk_descriptor_set_layout *set_layout,
                        uint32_t set)
{
   assert(set < KK_MAX_SETS);
   unsigned bp;
   if (desc == &cmd->state.cs.descriptors) {
      bp = 1u;
      cmd->cs_used = true;
   } else if (desc == &cmd->state.rt.descriptors) {
      bp = 2u;
      cmd->rt_used = true;
   } else {
      bp = 0u;
      cmd->gfx_used = true;
   }

   if (unlikely(desc->push[set] == NULL)) {
      if (cmd->push_cache[bp][set] != NULL) {
         desc->push[set] = cmd->push_cache[bp][set];
         if (desc->push[set]->layout != set_layout)
            memset(desc->push[set]->data, 0, sizeof(desc->push[set]->data));
      } else {
         size_t size = sizeof(*desc->push[set]);
         desc->push[set] = vk_zalloc(&cmd->vk.pool->alloc, size, 8,
                                     VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
         if (unlikely(desc->push[set] == NULL)) {
            vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
            return NULL;
         }
         cmd->push_cache[bp][set] = desc->push[set];
         cmd->push_cache_mask[bp] |= BITFIELD_BIT(set);
      }
   } else if (desc->push[set]->layout != set_layout) {
      memset(desc->push[set]->data, 0, sizeof(desc->push[set]->data));
   }

   /* Pushing descriptors replaces whatever sets are bound */
#if KK_PVG_TRACKING
   if (desc->push[set]->layout != set_layout || desc->sets[set] != NULL) {
      desc->push[set]->pvg_id_count = 0;
      desc->push[set]->pvg_rw_id_count = 0;
      desc->push[set]->pvg_use_all = false;
   }
#endif
   desc->push[set]->layout = set_layout;
   desc->sets[set] = NULL;
   desc->push_dirty |= BITFIELD_BIT(set);

   return desc->push[set];
}

static void
kk_push_descriptor_set(struct kk_cmd_buffer *cmd,
                       struct kk_descriptor_state *desc,
                       const VkPushDescriptorSetInfoKHR *info)
{
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout, info->layout);

   struct kk_descriptor_set_layout *set_layout =
      vk_to_kk_descriptor_set_layout(pipeline_layout->set_layouts[info->set]);

   struct kk_push_descriptor_set *push_set =
      kk_cmd_push_descriptors(cmd, desc, set_layout, info->set);
   if (unlikely(push_set == NULL))
      return;

   kk_push_descriptor_set_update(push_set, info->descriptorWriteCount,
                                 info->pDescriptorWrites);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdPushDescriptorSet2KHR(
   VkCommandBuffer commandBuffer,
   const VkPushDescriptorSetInfoKHR *pPushDescriptorSetInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (pPushDescriptorSetInfo->stageFlags & vk_shader_stages_from_bind_point(VK_PIPELINE_BIND_POINT_GRAPHICS)) {
      kk_push_descriptor_set(cmd, &cmd->state.gfx.descriptors,
                             pPushDescriptorSetInfo);
   }

   if (pPushDescriptorSetInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      kk_push_descriptor_set(cmd, &cmd->state.cs.descriptors,
                             pPushDescriptorSetInfo);
   }

   if (pPushDescriptorSetInfo->stageFlags &
       vk_shader_stages_from_bind_point(VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR)) {
      kk_push_descriptor_set(cmd, &cmd->state.rt.descriptors,
                             pPushDescriptorSetInfo);
   }
}

static void
kk_push_constants(UNUSED struct kk_cmd_buffer *cmd,
                  struct kk_descriptor_state *desc,
                  const VkPushConstantsInfoKHR *info)
{
   if (info->size &&
       memcmp(desc->root.push + info->offset, info->pValues, info->size) != 0) {
      memcpy(desc->root.push + info->offset, info->pValues, info->size);
      desc->root_dirty = true;
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdPushConstants2KHR(VkCommandBuffer commandBuffer,
                        const VkPushConstantsInfoKHR *pPushConstantsInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (pPushConstantsInfo->stageFlags & vk_shader_stages_from_bind_point(VK_PIPELINE_BIND_POINT_GRAPHICS)) {
      cmd->gfx_used = true;
      kk_push_constants(cmd, &cmd->state.gfx.descriptors, pPushConstantsInfo);
   }

   if (pPushConstantsInfo->stageFlags & VK_SHADER_STAGE_COMPUTE_BIT) {
      cmd->cs_used = true;
      kk_push_constants(cmd, &cmd->state.cs.descriptors, pPushConstantsInfo);
   }

   if (pPushConstantsInfo->stageFlags &
       vk_shader_stages_from_bind_point(VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR)) {
      cmd->rt_used = true;
      kk_push_constants(cmd, &cmd->state.rt.descriptors, pPushConstantsInfo);
   }
}

void
kk_cmd_release_dynamic_ds_state(struct kk_cmd_buffer *cmd)
{
   if (cmd->state.gfx.is_depth_stencil_dynamic &&
       cmd->state.gfx.depth_stencil_state)
      mtl_release(cmd->state.gfx.depth_stencil_state);
   cmd->state.gfx.depth_stencil_state = NULL;
}

static VkResult
kk_cmd_buffer_alloc_bo(struct kk_cmd_buffer *cmd, struct kk_cmd_bo **bo_out)
{
   VkResult result = kk_cmd_pool_alloc_bo(kk_cmd_buffer_pool(cmd), bo_out);
   if (result != VK_SUCCESS)
      return result;

   list_addtail(&(*bo_out)->link, &cmd->uploader.bos);
   return VK_SUCCESS;
}

struct kk_ptr
kk_pool_alloc(struct kk_cmd_buffer *cmd, uint32_t size_B, uint32_t alignment_B)
{
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_uploader *uploader = &cmd->uploader;

   /* Specially handle large allocations owned by the command buffer, e.g. used
    * for statically allocated vertex output buffers with geometry shaders.
    */
   if (size_B > KK_CMD_BO_SIZE) {
      struct kk_bo *buffer = NULL;
      const VkResult result =
         kk_alloc_bo(dev, &cmd->vk.base, size_B, alignment_B, &buffer);
      if (result != VK_SUCCESS) {
         vk_command_buffer_set_error(&cmd->vk, result);
         return (struct kk_ptr){0};
      }
      util_dynarray_append(&cmd->large_bos, buffer);

      return (struct kk_ptr){
         .gpu = buffer->gpu,
         .cpu = buffer->cpu,

         .buffer = buffer->map,
         .offset = 0u,
      };
   }

   assert(size_B <= KK_CMD_BO_SIZE);
   assert(alignment_B > 0);

   const uint32_t offset = align(uploader->offset, alignment_B);

   assert(offset <= KK_CMD_BO_SIZE);
   if (uploader->bo != NULL && size_B <= KK_CMD_BO_SIZE - offset) {
      uploader->offset = offset + size_B;

      return (struct kk_ptr){
         .gpu = uploader->bo->gpu + offset,
         .cpu = uploader->bo->cpu + offset,

         .buffer = uploader->bo->map,
         .offset = offset,
      };
   }

   struct kk_cmd_bo *bo;
   const VkResult result = kk_cmd_buffer_alloc_bo(cmd, &bo);
   if (unlikely(result != VK_SUCCESS)) {
      vk_command_buffer_set_error(&cmd->vk, result);
      return (struct kk_ptr){0};
   }

   /* Pick whichever of the current upload BO and the new BO will have more
    * room left to be the BO for the next upload.  If our upload size is
    * bigger than the old offset, we're better off burning the whole new
    * upload BO on this one allocation and continuing on the current upload
    * BO.
    */
   if (uploader->bo == NULL || size_B < uploader->offset) {
      uploader->bo = bo->bo;
      uploader->offset = size_B;
   }

   return (struct kk_ptr){
      .gpu = bo->bo->gpu,
      .cpu = bo->bo->cpu,

      .buffer = bo->bo->map,
      .offset = 0u,
   };
}

struct kk_ptr
kk_pool_alloc_gpu(struct kk_cmd_buffer *cmd, uint32_t size_B,
                  uint32_t alignment_B)
{
#if KK_REMOTE
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   if (mtl_device_has_private_buffers(dev->mtl_handle)) {
      const uint32_t align_B = alignment_B ? alignment_B : 1u;
      if (cmd->gpu_bo != NULL) {
         const uint32_t off = align(cmd->gpu_offset, align_B);
         if (off <= cmd->gpu_bo->size_B && size_B <= cmd->gpu_bo->size_B - off) {
            cmd->gpu_offset = off + size_B;
            return (struct kk_ptr){
               .gpu = cmd->gpu_bo->gpu + off,
               .cpu = NULL,
               .buffer = cmd->gpu_bo->map,
               .offset = off,
            };
         }
      }
      const uint32_t chunk_B = 2u << 20;
      const uint32_t alloc_B = MAX2(chunk_B, size_B);
      struct kk_bo *buffer = NULL;
      if (size_B <= chunk_B && kk_cmd_reset_pool_enabled()) {
         struct kk_cmd_pool *pool = kk_cmd_buffer_pool(cmd);
         if (util_dynarray_num_elements(&pool->free_gpu_bos, struct kk_bo *) > 0) {
            buffer = util_dynarray_pop(&pool->free_gpu_bos, struct kk_bo *);
            __atomic_fetch_sub(&dev->cached_gpu_bos, 1u, __ATOMIC_RELAXED);
         }
      }
      if (buffer == NULL) {
         const VkResult result =
            kk_alloc_bo_private(dev, &cmd->vk.base, alloc_B, align_B, &buffer);
         if (result != VK_SUCCESS) {
            vk_command_buffer_set_error(&cmd->vk, result);
            return (struct kk_ptr){0};
         }
      }
      if (size_B <= chunk_B) {
         if (cmd->gpu_bo != NULL)
            util_dynarray_append(&cmd->large_bos, cmd->gpu_bo);
         cmd->gpu_bo = buffer;
         cmd->gpu_offset = size_B;
      } else {
         util_dynarray_append(&cmd->large_bos, buffer);
      }
      return (struct kk_ptr){
         .gpu = buffer->gpu,
         .cpu = NULL,
         .buffer = buffer->map,
         .offset = 0u,
      };
   }
#endif
   return kk_pool_alloc(cmd, size_B, alignment_B);
}

struct kk_ptr
kk_pool_upload(struct kk_cmd_buffer *cmd, const void *data, uint32_t size,
               uint32_t alignment)
{
   struct kk_ptr T = kk_pool_alloc(cmd, size, alignment);
   if (unlikely(T.cpu == NULL))
      return (struct kk_ptr){0};

   memcpy(T.cpu, data, size);
   return T;
}

bool
kk_root_needs_upload(struct kk_cmd_buffer *cmd,
                     const struct kk_descriptor_state *desc)
{
   if (desc->root_dirty)
      return true;
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   if (!desc->root.addr &&
       (dev->atomic_locks ||
        dev->vk.physical->supported_features.pipelineStatisticsQuery))
      return true;
#if KK_RAY_QUERY
   /* A later directory is put in when the commands are submitted. */
   if (!desc->root.addr && kk_as_query_sbt_addr(dev))
      return true;
#endif
   return false;
}

uint64_t
kk_upload_descriptor_root(struct kk_cmd_buffer *cmd,
                          VkPipelineBindPoint bind_point)
{
   struct kk_descriptor_state *desc = kk_get_descriptors_state(cmd, bind_point);
   struct kk_root_descriptor_table *root = &desc->root;
   if (desc->root_override) {
      root->addr = desc->root_override;
      desc->root_dirty = false;
      return root->addr;
   }

   const uint32_t bytes = kk_root_bytes(cmd, bind_point);
   /* 16-byte alignment keeps consecutive root uploads eligible for 1-word
    * KOSM_OP_S_ADDR_DELTA encoding on binding 0. */
   struct kk_ptr root_ptr = kk_pool_alloc(cmd, bytes, 16u);
   if (unlikely(!root_ptr.gpu))
      return 0u;

   root->addr = root_ptr.gpu;
   struct kk_bo *locks = kk_cmd_buffer_device(cmd)->atomic_locks;
   root->atomic_locks = locks ? locks->gpu : 0;
#if KK_RAY_QUERY
   root->query_sbt = kk_as_cmd_use_sbt_dir(cmd);
#else
   root->query_sbt = 0;
#endif

   memcpy(root_ptr.cpu, root, bytes);
#if KK_RAY_QUERY
   if (root->query_sbt) {
      struct kk_root_descriptor_table *copy = root_ptr.cpu;
      uint64_t *place = &copy->query_sbt;
      util_dynarray_append(&cmd->as_roots, place);
      if (!cmd->as_dir)
         cmd->as_dir = root->query_sbt;
      else if (cmd->as_dir != root->query_sbt)
         cmd->as_dir = UINT64_MAX;
   }
#endif
   if (cmd->in_meta) {
      struct kk_root_descriptor_table *copy = root_ptr.cpu;
      memset(copy->statistics, 0, sizeof(copy->statistics));
   }
   desc->root_dirty = false;

   return root_ptr.gpu;
}

void
kk_cmd_buffer_flush_push_descriptors(struct kk_cmd_buffer *cmd,
                                     struct kk_descriptor_state *desc)
{
   u_foreach_bit(set_idx, desc->push_dirty) {
      struct kk_push_descriptor_set *push_set = desc->push[set_idx];
      struct kk_ptr push_gpu = kk_pool_upload(
         cmd, push_set->data, sizeof(push_set->data), KK_MIN_UBO_ALIGNMENT);
      if (unlikely(!push_gpu.gpu))
         return;

      desc->root.sets[set_idx] = push_gpu.gpu;
      desc->set_sizes[set_idx] = sizeof(push_set->data);
   }

   desc->root_dirty = true;
   desc->push_dirty = 0;
}

void
kk_dispatch_precomp(struct kk_cmd_buffer *cmd, struct kk_grid grid,
                    bool pre_gfx, enum libkk_program idx, void *data,
                    size_t data_size)
{
   /* KK_WORKAROUND_19 */
   assert(grid.mode != KK_GRID_INDIRECT_LOCAL);

   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_precompiled_shader *prog = &dev->precompiled_cache.shaders[idx];
   cmd->precomp_args = NULL;
   mtl_compute_pipeline_state *pipeline = kk_device_lib_pipeline(dev, idx);

   /* A kernel the build could not compile (kk_clc --air), or whose pipeline
    * was not made: the command buffer can't do what it was asked. */
   if (unlikely(pipeline == NULL)) {
      mesa_loge("kk: libkk's kernel %u has no pipeline", idx);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

#if KK_REMOTE
   /* The predicate of an indirect-count draw reads the application's
    * indirect and count buffers, which nothing in the pass before the draw
    * can have written but a shader of the pass itself. Kosmodrom can run it
    * before the render encoder, which then is not ended for it. Only this
    * kernel: conditional rendering's two were not tried. With
    * KK_KOSM_MERGE_PASSES a joined pass shares its encoder with the pass
    * before it, and the predicate then runs before that one too. The
    * profile counts a hoisted predicate as joined. The block it runs in
    * carries its own barriers, toward what came before and toward the pass,
    * so the callers add none when the render encoder is still open. */
   struct kk_ptr hoisted = {0};
   if (cmd->metal.render && grid.mode == KK_GRID_DIRECT &&
       idx == LIBKK_PREDICATE_INDIRECT_GT_DRAW_ID) {
      hoisted = kk_pool_upload(cmd, data, data_size, 16u);
      if (unlikely(!hoisted.gpu))
         return;
      struct mtl_size local = {
         .x = prog->info.workgroup_size[0],
         .y = prog->info.workgroup_size[1],
         .z = prog->info.workgroup_size[2],
      };
      if (kosm_hoist_dispatch(cmd->metal.render, cmd->argument_table,
                              hoisted.gpu, pipeline, grid.size, local)) {
         if (cmd->profile)
            cmd->profile->counts.joined++;
         return;
      }
   }
#endif

   mtl_compute_encoder *encoder = cs_get_compute_from(cmd, "libkk", (int)idx);

#if KK_REMOTE
   /* Uploaded above for a hoist that was not taken. */
   struct kk_ptr data_gpu =
      hoisted.gpu ? hoisted : kk_pool_upload(cmd, data, data_size, 16u);
#else
   struct kk_ptr data_gpu = kk_pool_upload(cmd, data, data_size, 16u);
#endif
   if (unlikely(!data_gpu.gpu))
      return;
   cmd->precomp_args = data_gpu.cpu;

#if KK_PVG_TRACKING
   pvg_encoder_set_bound_tracking(encoder);
#endif

   mtl_set_address(cmd->argument_table, data_gpu.gpu, 0u);
   mtl_compute_set_pipeline_state(encoder, pipeline);

   struct mtl_size local_size = {
      .x = prog->info.workgroup_size[0],
      .y = prog->info.workgroup_size[1],
      .z = prog->info.workgroup_size[2],
   };

   if (grid.mode == KK_GRID_DIRECT)
      mtl_dispatch_threads(encoder, grid.size, local_size);
   else
      mtl_dispatch_threadgroups_with_indirect_buffer(encoder, grid.addr,
                                                     local_size);

   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_DISPATCH);

   /* Rebind the existing root when one was bound. */
   if (cmd->state.root_addr)
      mtl_set_address(cmd->argument_table, cmd->state.root_addr, 0u);
}

void
kk_cmd_write(struct kk_cmd_buffer *cmd, struct libkk_imm_write write)
{
   /* If we are mid render, queue the write for when we are done */
   if (cmd->metal.render)
      util_dynarray_append(&cmd->post_render_writes, write);
   else
      libkk_write_u32(cmd, kk_grid_1d(1), true, write.address, write.value);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdPushDescriptorSetWithTemplate2KHR(
   VkCommandBuffer commandBuffer, const VkPushDescriptorSetWithTemplateInfoKHR
                                     *pPushDescriptorSetWithTemplateInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   VK_FROM_HANDLE(vk_descriptor_update_template, template,
                  pPushDescriptorSetWithTemplateInfo->descriptorUpdateTemplate);
   VK_FROM_HANDLE(vk_pipeline_layout, pipeline_layout,
                  pPushDescriptorSetWithTemplateInfo->layout);

   struct kk_descriptor_state *desc =
      kk_get_descriptors_state(cmd, template->bind_point);
   struct kk_descriptor_set_layout *set_layout = vk_to_kk_descriptor_set_layout(
      pipeline_layout->set_layouts[pPushDescriptorSetWithTemplateInfo->set]);
   struct kk_push_descriptor_set *push_set = kk_cmd_push_descriptors(
      cmd, desc, set_layout, pPushDescriptorSetWithTemplateInfo->set);
   if (unlikely(push_set == NULL))
      return;

   kk_push_descriptor_set_update_template(
      push_set, set_layout, template,
      pPushDescriptorSetWithTemplateInfo->pData);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBeginConditionalRendering2EXT(
   VkCommandBuffer commandBuffer,
   const VkConditionalRenderingBeginInfo2EXT *pConditionalRenderingBegin)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   cmd->state.cond_render.address =
      pConditionalRenderingBegin->addressRange.address;
   cmd->state.cond_render.inverted = pConditionalRenderingBegin->flags &
                                     VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT;
   cmd->state.cond_render.enabled = true;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdEndConditionalRenderingEXT(VkCommandBuffer commandBuffer)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   cmd->state.cond_render.enabled = false;
}

static enum mtl_store_action
kk_get_attachment_store_op(const struct kk_attachment *attachment,
                           bool force_store,
                           bool rendering_to_whole_framebuffer,
                           VkImageAspectFlags aspect)
{
   bool renderpass_resolve = kk_attachment_do_renderpass_resolve(
      attachment, rendering_to_whole_framebuffer, aspect);
   force_store |=
      attachment->resolve_mode != VK_RESOLVE_MODE_NONE && !renderpass_resolve;

   force_store |= (attachment->load_op == VK_ATTACHMENT_LOAD_OP_LOAD ||
                   attachment->load_op == VK_ATTACHMENT_LOAD_OP_NONE) &&
                  attachment->store_op == VK_ATTACHMENT_STORE_OP_NONE;

   enum mtl_store_action store_action =
      force_store
         ? MTL_STORE_ACTION_STORE
         : vk_attachment_store_op_to_mtl_store_action(attachment->store_op);

   if (renderpass_resolve) {
      if (store_action == MTL_STORE_ACTION_STORE)
         store_action = MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE;
      else if (store_action == MTL_STORE_ACTION_DONT_CARE)
         store_action = MTL_STORE_ACTION_MULTISAMPLE_RESOLVE;
   }

   return store_action;
}

void
kk_compute_attachment_store_ops(const struct kk_rendering_state *render,
                                bool force_store,
                                enum mtl_store_action color_out[KK_MAX_RTS],
                                enum mtl_store_action *depth_out,
                                enum mtl_store_action *stencil_out)
{
   force_store |= render->force_attachment_store;

   for (uint32_t i = 0; i < KK_MAX_RTS; i++)
      color_out[i] = MTL_STORE_ACTION_UNKNOWN;

   for (uint32_t i = 0; i < render->color_att_count; i++) {
      uint32_t logical_index = render->color_map[i];

      if (render->color_att[i].iview &&
          logical_index != MESA_VK_ATTACHMENT_UNUSED) {
         color_out[logical_index] = kk_get_attachment_store_op(
            &render->color_att[i], force_store,
            render->rendering_to_whole_framebuffer, VK_IMAGE_ASPECT_COLOR_BIT);
      }
   }

   enum mtl_store_action depth_store_action = MTL_STORE_ACTION_UNKNOWN;
   enum mtl_store_action stencil_store_action = MTL_STORE_ACTION_UNKNOWN;
   if (render->depth_att.iview) {
      depth_store_action = kk_get_attachment_store_op(
         &render->depth_att, force_store,
         render->rendering_to_whole_framebuffer, VK_IMAGE_ASPECT_DEPTH_BIT);
   }
   if (render->stencil_att.iview) {
      stencil_store_action = kk_get_attachment_store_op(
         &render->stencil_att, force_store,
         render->rendering_to_whole_framebuffer, VK_IMAGE_ASPECT_STENCIL_BIT);
   }
   bool ds_resolve_dont_care =
      depth_store_action == MTL_STORE_ACTION_MULTISAMPLE_RESOLVE ||
      stencil_store_action == MTL_STORE_ACTION_MULTISAMPLE_RESOLVE;
   bool ds_store = depth_store_action == MTL_STORE_ACTION_STORE ||
                   stencil_store_action == MTL_STORE_ACTION_STORE;
   /* Metal does not allow combining MTL_STORE_ACTION_MULTISAMPLE_RESOLVE
    * (so resolve but don't care about the MS data) for depth/stencil with
    * MTL_STORE_ACTION_STORE for the other one of depth/stencil regardless of
    * whether it's the same texture or different ones. */
   bool ds_force_ms_store = ds_resolve_dont_care && ds_store;

   if (render->depth_att.iview &&
       depth_store_action == MTL_STORE_ACTION_MULTISAMPLE_RESOLVE &&
       ds_force_ms_store)
      depth_store_action = MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE;
   if (render->stencil_att.iview &&
       stencil_store_action == MTL_STORE_ACTION_MULTISAMPLE_RESOLVE &&
       ds_force_ms_store)
      stencil_store_action = MTL_STORE_ACTION_STORE_AND_MULTISAMPLE_RESOLVE;

   *depth_out = depth_store_action;
   *stencil_out = stencil_store_action;
}

void
kk_apply_attachment_store_ops(struct kk_cmd_buffer *cmd, bool force_store)
{
   if (!cmd->metal.render)
      return;

   struct kk_rendering_state *render = &cmd->state.gfx.render;
   mtl_render_encoder *encoder = cs_get_render(cmd);
   enum mtl_store_action color_actions[KK_MAX_RTS];
   enum mtl_store_action depth_store_action;
   enum mtl_store_action stencil_store_action;

   kk_compute_attachment_store_ops(render, force_store, color_actions,
                                   &depth_store_action, &stencil_store_action);

   for (uint32_t i = 0; i < render->color_att_count; i++) {
      uint32_t logical_index = render->color_map[i];
      if (render->color_att[i].iview &&
          logical_index != MESA_VK_ATTACHMENT_UNUSED) {
         mtl_render_set_color_store_action(encoder,
                                           color_actions[logical_index],
                                           logical_index);
      }
   }
   if (render->depth_att.iview)
      mtl_render_set_depth_store_action(encoder, depth_store_action);
   if (render->stencil_att.iview)
      mtl_render_set_stencil_store_action(encoder, stencil_store_action);
}

bool
kk_attachment_do_renderpass_resolve(const struct kk_attachment *attachment,
                                    bool rendering_to_whole_framebuffer,
                                    VkImageAspectFlags aspect)
{
   if (!rendering_to_whole_framebuffer)
      return false;

   if (attachment->resolve_mode == VK_RESOLVE_MODE_NONE ||
       !attachment->resolve_iview || !attachment->iview)
      return false;

   /* There appears to be a synchronization bug in Metal.
    * Producer barriers do not synchronize depth render pass resolves
    * properly, even when it's STAGE_ALL -> STAGE_ALL.
    * Force meta resolves for depth and stencil for now. */
   if (!(attachment->resolve_iview->vk.aspects & VK_IMAGE_ASPECT_COLOR_BIT))
      return false;

   /* Dynamic rendering doesn't allow different formats but the Mesa Vulkan
    * runtime does it anyway when emulating legacy render passes.
    * Just fall back to meta resolves instead of creating views on the fly. */
   if (attachment->vk_format != attachment->resolve_iview->vk.view_format)
      return false;

   if (attachment->flags &
       VK_RENDERING_ATTACHMENT_RESOLVE_SKIP_TRANSFER_FUNCTION_BIT_KHR)
      return false;

   enum pipe_format p_format = vk_format_to_pipe_format(attachment->vk_format);
   const struct kk_va_format *format_features = kk_get_va_format(p_format);

   if (!format_features->resolve)
      return false;

   /* From the spec:
    * The aspectMask of any image view specified for pDepthAttachment or
    * pStencilAttachment is ignored. Instead, depth attachments are
    * automatically treated as if VK_IMAGE_ASPECT_DEPTH_BIT was specified
    * for their aspect masks, and stencil attachments are automatically
    * treated as if VK_IMAGE_ASPECT_STENCIL_BIT was specified for their
    * aspect masks.
    *
    * That's why we have an extra parameter for what we use the attachment for.
    */

   if (aspect == VK_IMAGE_ASPECT_DEPTH_BIT) {
      return attachment->resolve_mode == VK_RESOLVE_MODE_SAMPLE_ZERO_BIT ||
             attachment->resolve_mode == VK_RESOLVE_MODE_MIN_BIT ||
             attachment->resolve_mode == VK_RESOLVE_MODE_MAX_BIT;

   } else if (aspect == VK_IMAGE_ASPECT_STENCIL_BIT) {
      return attachment->resolve_mode == VK_RESOLVE_MODE_SAMPLE_ZERO_BIT;
   } else {
      return attachment->resolve_mode == VK_RESOLVE_MODE_AVERAGE_BIT;
   }
}

/* VK_AMD_buffer_marker */
VKAPI_ATTR void VKAPI_CALL
kk_CmdWriteMarkerToMemoryAMD(VkCommandBuffer commandBuffer,
                             const VkMemoryMarkerInfoAMD *pInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct libkk_imm_write write;

   /* We accept breaking render passes here because this is a debugging tool.
    * Batching writes to execute them at the end of the render pass would defeat
    * the purpose. */
   struct mtl_compute_encoder *enc = cs_get_compute(cmd);

   enum mtl_stages marker_stages = kk_pipeline_stages_to_mtl_stages(
      pInfo->stage, true, dev->vk.enabled_features.conditionalRendering);
   marker_stages &= kk_enabled_stages(dev);
   marker_stages |= MTL_STAGE_DISPATCH; // The order between marker writes needs
                                        // to be preserved

   enum mtl_stages used_stages = mtl_compute_used_stages(enc);
   if (used_stages & marker_stages)
      mtl_barrier_after_encoder_stages(
         enc, marker_stages & used_stages,
         MTL_STAGE_DISPATCH, MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   mtl_barrier_after_queue_stages(enc, marker_stages, MTL_STAGE_DISPATCH,
                                  MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

   write.value = pInfo->marker;
   write.address = pInfo->dstRange.address;
   kk_cmd_write(cmd, write);
}

void
kk_cmd_buffer_set_label(struct kk_cmd_buffer *cmd, const char *label)
{
   if (cmd->metal.cmd_buf)
      mtl_command_buffer_set_label(cmd->metal.cmd_buf, label);

   if (cmd->metal.compute)
      mtl_encoder_set_label(cmd->metal.compute, label);

   if (cmd->metal.render)
      mtl_encoder_set_label(cmd->metal.render, label);

   if (cmd->merge.pending)
      mtl_encoder_set_label(cmd->merge.pending, label);
}

/* VK_EXT_debug_utils */
VKAPI_ATTR void VKAPI_CALL
kk_CmdBeginDebugUtilsLabelEXT(VkCommandBuffer _commandBuffer,
                              const VkDebugUtilsLabelEXT *pLabelInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, _commandBuffer);
   kk_break_render_chain(cmd);

   vk_common_CmdBeginDebugUtilsLabelEXT(_commandBuffer, pLabelInfo);

   if (cmd->metal.render)
      mtl_encoder_push_debug_group(cmd->metal.render, pLabelInfo->pLabelName);
   else if (cmd->metal.compute)
      mtl_encoder_push_debug_group(cmd->metal.compute, pLabelInfo->pLabelName);
   else
      mtl_command_buffer_push_debug_group(cmd->metal.cmd_buf,
                                          pLabelInfo->pLabelName);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdEndDebugUtilsLabelEXT(VkCommandBuffer _commandBuffer)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, _commandBuffer);
   kk_break_render_chain(cmd);
   vk_common_CmdEndDebugUtilsLabelEXT(_commandBuffer);

   if (cmd->metal.render)
      mtl_encoder_pop_debug_group(cmd->metal.render);
   else if (cmd->metal.compute)
      mtl_encoder_pop_debug_group(cmd->metal.compute);
   else
      mtl_command_buffer_pop_debug_group(cmd->metal.cmd_buf);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdInsertDebugUtilsLabelEXT(VkCommandBuffer _commandBuffer,
                               const VkDebugUtilsLabelEXT *pLabelInfo)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, _commandBuffer);
   kk_break_render_chain(cmd);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_physical_device *pdev = kk_device_physical(dev);

   if (pdev->settings.gpu_capture_enabled &&
       !pdev->settings.gpu_capture_immediately) {
      if (!dev->gpu_capture_active &&
          strcmp(pLabelInfo->pLabelName, "capture-marker,begin_capture") == 0) {
         dev->gpu_capture_active = true;
         mtl_start_gpu_capture(dev->mtl_handle, pdev->settings.gpu_capture_dir);
         return;
      }

      if (dev->gpu_capture_active &&
          strcmp(pLabelInfo->pLabelName, "capture-marker,end_capture") == 0) {
         mtl_stop_gpu_capture();
         dev->gpu_capture_active = false;
         return;
      }
   }

   /* We purposely don't call the common implementation here. It makes
    * debug regions that last until the next vkCmdInsertDebugUtilsLabelEXT()
    * or vkCmdBeginDebugUtilsLabelEXT() call.
    * The Metal debug signpost does not need this, and it interferes
    * with propagating the begin/end debug regions to all of the
    * Metal command buffers and encoders. */
   if (cmd->metal.render)
      mtl_encoder_insert_debug_signpost(cmd->metal.render,
                                        pLabelInfo->pLabelName);

   if (cmd->metal.compute)
      mtl_encoder_insert_debug_signpost(cmd->metal.compute,
                                        pLabelInfo->pLabelName);
}
