/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#include "kk_rt_pipeline.h"

#include "kk_cmd_buffer.h"
#include "kk_debug.h"
#include "kk_device.h"
#include "kk_entrypoints.h"
#include "kk_rt_split.h"
#include "kk_rt_table.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#if KK_REMOTE
#include "kosmickrisp/bridge/remote/kosm_queue.h"
#endif

#include "util/log.h"
#include "util/os_time.h"
#include "util/u_math.h"

#include "vk_command_buffer.h"

#include <stddef.h>

/* ------------------------------------------------------------------------
 * TraceRays Direct & Indirect Execution
 * ------------------------------------------------------------------------ */

static struct kk_rt_sbt_region
kk_rt_copy_sbt_region(const VkStridedDeviceAddressRegionKHR *src)
{
   if (!src || src->deviceAddress == 0 || src->size == 0)
      return (struct kk_rt_sbt_region){0};
   return (struct kk_rt_sbt_region){
      .addr = src->deviceAddress,
      .stride = src->stride,
      .size = src->size,
      .pad = 0,
   };
}

/* KK_KOSM_RT_STACK_MB=N: other than KK_RT_MAX_SCRATCH_BYTES, for measuring */
DEBUG_GET_ONCE_NUM_OPTION(rt_stack_mb, "KK_KOSM_RT_STACK_MB",
                          KK_RT_MAX_SCRATCH_BYTES >> 20)

static uint32_t
max_scratch_bytes(void)
{
   return (uint32_t)CLAMP(debug_get_option_rt_stack_mb(), 1, 256) << 20;
}

static bool
kk_rt_compute_worker_budget(struct kk_cmd_buffer *cmd,
                            const struct kk_rt_pipeline *pipeline,
                            uint32_t *stack_stride_out,
                            uint32_t *max_workers_out)
{
   uint64_t call_stack = pipeline->default_stack_size;
   if (cmd->state.rt.stack_size_set)
      call_stack = MAX2((uint64_t)cmd->state.rt.stack_size,
                        (uint64_t)pipeline->min_stack_size);

   call_stack = MAX2(call_stack, 256ull);

   const uint64_t stride64 =
      align64(KK_RT_WORKER_HEADER_SIZE + call_stack, 16ull);
   /* A program may ask for far more than its shaders can use. Only what the
    * pipeline itself says it needs has to fit. */
   const uint64_t need = MIN2(call_stack, (uint64_t)pipeline->default_stack_size);
   if (!pipeline->inline_calls &&
       KK_RT_WORKER_HEADER_SIZE + need > KK_RT_MAX_STACK_STRIDE) {
      mesa_loge("kk: a ray tracing stack of %" PRIu64 " bytes, more than %u",
                need, KK_RT_MAX_STACK_STRIDE);
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return false;
   }
   const uint32_t stack_stride =
      (uint32_t)MIN2(stride64, KK_RT_MAX_STACK_STRIDE);

   *stack_stride_out = stack_stride;
   *max_workers_out = kk_rt_max_workers(stack_stride, max_scratch_bytes());
   return true;
}

static uint64_t
kk_rt_ensure_scratch(struct kk_cmd_buffer *cmd, uint32_t needed_bytes)
{
   if (cmd->state.rt.scratch_gpu && cmd->state.rt.scratch_capacity >= needed_bytes) {
      cs_get_compute(cmd);
      kk_cmd_barrier(cmd, MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH);
      return cmd->state.rt.scratch_gpu;
   }

   struct kk_ptr ptr = kk_pool_alloc_gpu(cmd, needed_bytes, 256u);
   if (unlikely(!ptr.gpu))
      return 0;

   cmd->state.rt.scratch_gpu = ptr.gpu;
   cmd->state.rt.scratch_capacity = needed_bytes;
   return ptr.gpu;
}

static bool
kk_rt_flush_state(struct kk_cmd_buffer *cmd, struct kk_rt_pipeline *pipeline,
                  uint64_t params_gpu, mtl_compute_encoder *encoder)
{
   struct kk_descriptor_state *desc = &cmd->state.rt.descriptors;

   if (desc->push_dirty)
      kk_cmd_buffer_flush_push_descriptors(cmd, desc);

#if KK_PVG_TRACKING
   kk_pvg_flush_descriptor_uses(desc, encoder, 0u, pipeline->used_tex_sets_mask);
#endif

   desc->root.cs.rt_params = params_gpu;
   desc->root_dirty = true;

   uint64_t root_gpu =
      kk_upload_descriptor_root(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR);
   if (unlikely(!root_gpu))
      return false;

   kk_cmd_bind_root_to_argument_table(cmd, root_gpu);
   if (!pipeline->split) /* else the caller sets several */
      mtl_compute_set_pipeline_state(encoder, pipeline->uber_pso);
   return true;
}

static void kk_rt_trace_indirect(struct kk_cmd_buffer *cmd,
                                 const struct kk_rt_sbt_region tables[4],
                                 uint64_t tables_addr, uint64_t dims_addr,
                                 const uint32_t *size);

/* KK_KOSM_RT_SKIP: what a frame costs without its rays. 1: no launch does anything,
 * and what it would have written stays as it was, so the picture is wrong. N > 1:
 * N seconds so and N seconds as always. The structures are still built. */
DEBUG_GET_ONCE_NUM_OPTION(rt_skip, "KK_KOSM_RT_SKIP", 0)

static bool
skips_rays(struct kk_cmd_buffer *cmd)
{
   const int64_t mode = debug_get_option_rt_skip();
   if (likely(mode <= 0) ||
       (mode > 1 && os_time_get_nano() / (mode * 1000000000ll) % 2 == 0))
      return false;
   if (cmd->profile)
      cmd->profile->counts.rays_skipped++;
   return true;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdTraceRaysKHR(
   VkCommandBuffer commandBuffer,
   const VkStridedDeviceAddressRegionKHR *pRaygenShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pMissShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pHitShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pCallableShaderBindingTable,
   uint32_t width, uint32_t height, uint32_t depth)
{
   if (width == 0 || height == 0 || depth == 0)
      return;

   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_rt_pipeline *pipeline = cmd->state.rt.pipeline;
   if (unlikely(!pipeline || (!pipeline->uber_pso && !pipeline->split)))
      return;
   if (unlikely(skips_rays(cmd)))
      return;

   if (pipeline->split) {
      const uint32_t dims[3] = {width, height, depth};
      struct kk_ptr dims_ptr = kk_pool_upload(cmd, dims, sizeof(dims), 16u);
      if (unlikely(!dims_ptr.gpu))
         return;
      const struct kk_rt_sbt_region tables[4] = {
         kk_rt_copy_sbt_region(pRaygenShaderBindingTable),
         kk_rt_copy_sbt_region(pMissShaderBindingTable),
         kk_rt_copy_sbt_region(pHitShaderBindingTable),
         kk_rt_copy_sbt_region(pCallableShaderBindingTable),
      };
      kk_rt_trace_indirect(cmd, tables, 0, dims_ptr.gpu, dims);
      return;
   }

   cmd->rt_used = true;

   uint32_t stack_stride = 0;
   uint32_t max_workers = 0;
   if (!kk_rt_compute_worker_budget(cmd, pipeline, &stack_stride, &max_workers))
      return;

   /* Overflow-safe total invocation count clamped to max_workers. */
   const uint64_t wh = (uint64_t)width * (uint64_t)height;
   uint32_t active_workers = max_workers;
   if (wh <= UINT64_MAX / (uint64_t)depth) {
      const uint64_t total = wh * (uint64_t)depth;
      if (total < (uint64_t)max_workers)
         active_workers = (uint32_t)total;
   }
   if (pipeline->inline_calls)
      active_workers = kk_rt_launch_slots(width, height, depth);
   const uint32_t groups_x = DIV_ROUND_UP(active_workers, KK_RT_LOCAL_SIZE);
   const uint32_t dispatched_workers = groups_x * KK_RT_LOCAL_SIZE;

   uint64_t stack_base = 0;
   if (!pipeline->inline_calls) {
#if KK_REMOTE
      if (!kk_cmd_ensure_mesh_replay_event(cmd))
         return;
#endif
      stack_base = kk_rt_ensure_scratch(cmd, dispatched_workers * stack_stride);
      if (unlikely(!stack_base))
         return;
   }

   struct kk_rt_dispatch_params params = {
      .raygen = kk_rt_copy_sbt_region(pRaygenShaderBindingTable),
      .miss = kk_rt_copy_sbt_region(pMissShaderBindingTable),
      .hit = kk_rt_copy_sbt_region(pHitShaderBindingTable),
      .callable = kk_rt_copy_sbt_region(pCallableShaderBindingTable),
      .stack_base = stack_base,
      .stack_stride = stack_stride,
      .max_workers = dispatched_workers,
      .launch_width = width,
      .launch_height = height,
      .launch_depth = depth,
      .max_recursion_depth = pipeline->max_recursion_depth,
      .indirect_dims_addr = 0,
      .max_steps = kk_rt_max_steps(),
      .report_addr = kk_rt_report_address(dev),
      .found_addr = kk_rt_tables_note_launch(
         cmd, pipeline,
         pRaygenShaderBindingTable ? pRaygenShaderBindingTable->deviceAddress
                                   : 0),
   };
   struct kk_ptr params_ptr = kk_pool_upload(cmd, &params, sizeof(params), 16u);
   if (unlikely(!params_ptr.gpu))
      return;

   const struct mtl_size local_size = {KK_RT_LOCAL_SIZE, 1u, 1u};
   mtl_compute_encoder *encoder = cs_get_compute(cmd);

   if (cmd->state.cond_render.enabled) {
      VkDispatchIndirectCommand indirect = {groups_x, 1u, 1u};
      struct kk_ptr patched =
         kk_pool_upload(cmd, &indirect, sizeof(indirect), 16u);
      if (unlikely(!patched.gpu))
         return;

      struct kk_grid one = kk_grid_1d(1u);
      if (cmd->state.cond_render.inverted) {
         libkk_predicate_indirect_eq_zero(cmd, one, false, patched.gpu,
                                          patched.gpu,
                                          cmd->state.cond_render.address, 3u, 3u);
      } else {
         libkk_predicate_indirect_neq_zero(cmd, one, false, patched.gpu,
                                           patched.gpu,
                                           cmd->state.cond_render.address, 3u, 3u);
      }
      encoder = cs_get_compute(cmd);
      mtl_barrier_after_encoder_stages(encoder, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);

      if (!kk_rt_flush_state(cmd, pipeline, params_ptr.gpu, encoder))
         return;
      mtl_dispatch_threadgroups_with_indirect_buffer(encoder, patched.gpu,
                                                     local_size);
   } else {
      if (!kk_rt_flush_state(cmd, pipeline, params_ptr.gpu, encoder))
         return;
      const struct mtl_size grid_size = {dispatched_workers, 1u, 1u};
      mtl_dispatch_threads(encoder, grid_size, local_size);
   }

   if (cmd->profile)
      cmd->profile->counts.rays_launched++;
   const uint32_t size[3] = {width, height, depth};
   kk_gpu_time_rays(cmd, NULL, size, pipeline->stage_count, false);
   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_DISPATCH);
}

/* The launch size is at dims_addr, and in size if the driver knows it, else that
 * is NULL. The shader binding tables come from tables, or from a
 * VkTraceRaysIndirectCommand2KHR at tables_addr. */
static void
kk_rt_trace_indirect(struct kk_cmd_buffer *cmd,
                     const struct kk_rt_sbt_region tables[4],
                     uint64_t tables_addr, uint64_t dims_addr,
                     const uint32_t *size)
{
   if (unlikely(skips_rays(cmd)))
      return;
   struct kk_device *dev = kk_cmd_buffer_device(cmd);
   struct kk_rt_pipeline *pipeline = cmd->state.rt.pipeline;
   if (unlikely(!pipeline || (!pipeline->uber_pso && !pipeline->split)))
      return;

   mtl_compute_pipeline_state *prep_pso = kk_rt_get_indirect_prep_pso(dev);
   if (unlikely(!prep_pso)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
      return;
   }

   /* The kernels of a pipeline that is split, tries first */
   struct kk_rt_kernel_set set = {0};
   if (pipeline->split &&
       !kk_rt_split_kernels(pipeline->split, !cmd->simultaneous_use, &set)) {
      vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      return;
   }

   cmd->rt_used = true;
#if KK_REMOTE
   /* The size and the tables are put into the commands' own memory. */
   if (!kk_cmd_ensure_mesh_replay_event(cmd))
      return;
#endif

   uint32_t stack_stride = 0;
   uint32_t max_workers = 0;
   if (!kk_rt_compute_worker_budget(cmd, pipeline, &stack_stride, &max_workers))
      return;

   uint64_t stack_base = 0;
   if (pipeline->inline_calls) {
      max_workers = 1u << 31;
   } else {
      stack_base = kk_rt_ensure_scratch(cmd, max_workers * stack_stride);
      if (unlikely(!stack_base))
         return;
   }
   const uint32_t max_groups = max_workers / KK_RT_LOCAL_SIZE;

   /* The first is for the kernel of all shaders. */
   struct kk_ptr dispatch_out = kk_pool_alloc(
      cmd, (1u + KK_RT_TRIES) * sizeof(VkDispatchIndirectCommand), 16u);
   if (unlikely(!dispatch_out.gpu))
      return;

   struct kk_rt_dispatch_params params = {
      .raygen = tables ? tables[0] : (struct kk_rt_sbt_region){0},
      .miss = tables ? tables[1] : (struct kk_rt_sbt_region){0},
      .hit = tables ? tables[2] : (struct kk_rt_sbt_region){0},
      .callable = tables ? tables[3] : (struct kk_rt_sbt_region){0},
      .stack_base = stack_base,
      .stack_stride = stack_stride,
      .max_workers = max_workers,
      .launch_width = 0,
      .launch_height = 0,
      .launch_depth = 0,
      .max_recursion_depth = pipeline->max_recursion_depth,
      .indirect_dims_addr = dims_addr,
      .max_steps = kk_rt_max_steps(),
      .report_addr = kk_rt_report_address(dev),
      .found_addr = kk_rt_tables_note_launch(cmd, pipeline,
                                             tables ? tables[0].addr : 0),
   };
   struct kk_ptr params_ptr = kk_pool_upload(cmd, &params, sizeof(params), 16u);
   if (unlikely(!params_ptr.gpu))
      return;

   struct kk_rt_indirect_prep_args prep_args = {
      .indirect_dims_addr = dims_addr,
      .dispatch_out_addr = dispatch_out.gpu,
      .cond_addr = cmd->state.cond_render.address,
      .max_groups = max_groups,
      .local_size = KK_RT_LOCAL_SIZE,
      .cond_enabled = cmd->state.cond_render.enabled ? 1u : 0u,
      .cond_inverted = cmd->state.cond_render.inverted ? 1u : 0u,
      .tables_addr = tables_addr,
      .params_out_addr = tables_addr ? params_ptr.gpu : 0u,
      .thread_per_slot = pipeline->inline_calls ? 1u : 0u,
      .record_addr =
         tables && tables[0].size >= KK_RT_HANDLE_SIZE ? tables[0].addr : 0u,
      .seen_addr = set.seen_addr,
   };
   for (uint32_t i = 0; i < KK_RT_TRIES; i++) {
      if (!set.kernels[i])
         continue;
      prep_args.tries[i] = set.tries[i];
      prep_args.try_groups[i] =
         set.forms[i].inlined
            ? 0u
            : kk_rt_try_groups(set.forms[i].own_stack_size, stack_stride,
                               max_workers);
   }
   /* The kernel of all shaders is not there yet: the commands are cut behind
    * the step, which says whose kernel the launch needs. */
   const bool open = pipeline->split && !set.whole;
   /* An open one's is taken over in commit_cuts. */
   uint64_t shader_addr = 0;
   uint32_t *shader =
      pipeline->split ? kk_gpu_time_shader(cmd, &shader_addr) : NULL;
   prep_args.found_addr = shader_addr;
   struct kk_ptr found = {0};
   if (open) {
      found = kk_pool_alloc(cmd, sizeof(uint32_t), 16u);
      if (unlikely(!found.gpu))
         return;
      prep_args.found_addr = found.gpu;
   }
   struct kk_ptr prep_ptr =
      kk_pool_upload(cmd, &prep_args, sizeof(prep_args), 16u);
   if (unlikely(!prep_ptr.gpu))
      return;

   mtl_compute_encoder *encoder = cs_get_compute(cmd);

   /* 1-thread prep kernel computes clamped indirect threadgroups. */
   const struct mtl_size one = {1u, 1u, 1u};
#if KK_PVG_TRACKING
   pvg_encoder_set_bound_tracking(encoder);
#endif
   kk_cmd_bind_root_to_argument_table(cmd, prep_ptr.gpu);
   mtl_compute_set_pipeline_state(encoder, prep_pso);
   mtl_dispatch_threads(encoder, one, one);
   struct kk_rt_cut *cut = NULL;
   if (open) {
      cut = kk_rt_cut_add(cmd, pipeline->split, found.cpu, prep_pso);
      if (!cut) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_OUT_OF_HOST_MEMORY);
         return;
      }
      cut->shader = shader;
      encoder = cs_get_compute(cmd);
   } else {
      mtl_barrier_after_encoder_stages(encoder, MTL_STAGE_DISPATCH,
                                       MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
   }

   if (!kk_rt_flush_state(cmd, pipeline, params_ptr.gpu, encoder))
      return;

   const struct mtl_size local_size = {KK_RT_LOCAL_SIZE, 1u, 1u};
   /* One of these at most is not empty, so they may share the stack. */
   for (uint32_t i = 0; i < KK_RT_TRIES; i++) {
      if (!set.kernels[i])
         continue;
      mtl_compute_set_pipeline_state(encoder, set.kernels[i]);
      mtl_dispatch_threadgroups_with_indirect_buffer(
         encoder,
         dispatch_out.gpu + (1u + i) * sizeof(VkDispatchIndirectCommand),
         local_size);
   }
#if KK_REMOTE
   if (cut)
      cut->place = kosm_compute_leave_pipeline(encoder);
#endif
   if (set.whole)
      mtl_compute_set_pipeline_state(encoder, set.whole);
   mtl_dispatch_threadgroups_with_indirect_buffer(encoder, dispatch_out.gpu,
                                                  local_size);

   if (cmd->profile)
      cmd->profile->counts.rays_launched++;
   kk_gpu_time_rays(cmd, shader, size, pipeline->stage_count, false);
   kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_DISPATCH);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdTraceRaysIndirectKHR(
   VkCommandBuffer commandBuffer,
   const VkStridedDeviceAddressRegionKHR *pRaygenShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pMissShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pHitShaderBindingTable,
   const VkStridedDeviceAddressRegionKHR *pCallableShaderBindingTable,
   VkDeviceAddress indirectDeviceAddress)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (indirectDeviceAddress == 0)
      return;

   const struct kk_rt_sbt_region tables[4] = {
      kk_rt_copy_sbt_region(pRaygenShaderBindingTable),
      kk_rt_copy_sbt_region(pMissShaderBindingTable),
      kk_rt_copy_sbt_region(pHitShaderBindingTable),
      kk_rt_copy_sbt_region(pCallableShaderBindingTable),
   };
   kk_rt_trace_indirect(cmd, tables, 0u, indirectDeviceAddress, NULL);
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdTraceRaysIndirect2KHR(VkCommandBuffer commandBuffer,
                            VkDeviceAddress indirectDeviceAddress)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   if (indirectDeviceAddress == 0)
      return;

   kk_rt_trace_indirect(
      cmd, NULL, indirectDeviceAddress,
      indirectDeviceAddress + offsetof(VkTraceRaysIndirectCommand2KHR, width),
      NULL);
}
