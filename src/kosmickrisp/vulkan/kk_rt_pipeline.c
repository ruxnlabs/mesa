/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#include "kk_rt_pipeline.h"

#include "kk_bo.h"
#include "kk_cmd_buffer.h"
#include "kk_debug.h"
#include "kk_device.h"
#include "kk_entrypoints.h"
#include "kk_physical_device.h"
#include "kk_rt_split.h"
#include "kk_rt_table.h"
#include "kk_shader.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#if KK_REMOTE
#include "kosmickrisp/bridge/remote/kosm_queue.h"
#endif
#include "kosmickrisp/compiler/nir_to_msl.h"

#include "compiler/nir/nir.h"
#include "compiler/nir/nir_serialize.h"
#include "util/hash_table.h"
#include "util/log.h"
#include "util/mesa-blake3.h"
#include "util/os_time.h"
#include "util/u_atomic.h"
#include "util/u_math.h"

#include "vk_alloc.h"
#include "vk_pipeline.h"
#include "vk_pipeline_layout.h"

#include <string.h>

void
kk_rt_device_init(struct kk_device *dev)
{
   simple_mtx_init(&dev->rt.lock, mtx_plain);
   dev->rt.indirect_prep = NULL;
   dev->rt.indirect_prep_tried = false;
   dev->rt.shader_ids = NULL;
   dev->rt.report = NULL;
   kk_rt_tables_init(dev);
   kk_rt_split_init(dev);
   dev->rt.shaders = NULL;
   dev->rt.next_pipeline_cookie = 0u;
}

void
kk_rt_device_finish(struct kk_device *dev)
{
   kk_rt_split_finish(dev);
   if (dev->rt.indirect_prep) {
      mtl_release(dev->rt.indirect_prep);
      dev->rt.indirect_prep = NULL;
   }
   dev->rt.indirect_prep_tried = false;
   _mesa_hash_table_destroy(dev->rt.shaders, NULL); /* and its contents */
   if (dev->rt.shader_ids)
      _mesa_hash_table_u64_destroy(dev->rt.shader_ids);
   if (dev->rt.report) {
      kk_rt_report_bound(dev);
      kk_destroy_bo(dev, dev->rt.report);
      dev->rt.report = NULL;
   }
   kk_rt_tables_finish(dev);
   simple_mtx_destroy(&dev->rt.lock);
}

static uint32_t
known_shader_hash(const void *key)
{
   return *(const uint32_t *)key;
}

static bool
known_shader_equal(const void *a, const void *b)
{
   return memcmp(a, b, sizeof(((struct kk_rt_known_shader *)0)->key)) == 0;
}

/* The word that a launch sets when it reaches its bound, made with the first
 * pipeline. Without memory there is none, and no report. */
void
kk_rt_make_report(struct kk_device *dev)
{
   simple_mtx_lock(&dev->rt.lock);
   struct kk_bo *bo = NULL;
   if (!dev->rt.report &&
       kk_alloc_bo(dev, &dev->vk.base, 256, 256, &bo) == VK_SUCCESS) {
      memset(bo->cpu, 0, 256);
      p_atomic_set(&dev->rt.report, bo);
   }
   simple_mtx_unlock(&dev->rt.lock);
}

/* Another thread may just be making it. */
uint64_t
kk_rt_report_address(struct kk_device *dev)
{
   const struct kk_bo *bo = p_atomic_read(&dev->rt.report);
   return bo ? bo->gpu : 0;
}

void
kk_rt_report_bound(struct kk_device *dev)
{
   struct kk_bo *bo = p_atomic_read(&dev->rt.report);
   if (likely(!bo))
      return;
   uint32_t *words = bo->cpu;
   if (p_atomic_read(&words[KK_RT_REPORT_BOUND]) == 0 ||
       p_atomic_read(&words[KK_RT_REPORT_LOGGED]) != 0)
      return;
   if (p_atomic_cmpxchg(&words[KK_RT_REPORT_LOGGED], 0u, 1u) == 0u)
      mesa_loge("kk: a ray tracing launch was cut off: an invocation took %u "
                "steps (shaders and traces) and did not end",
                kk_rt_max_steps());
}

/* A range that is free is found at the first look, but for one in thousands. */
#define KK_RT_SHADER_ID_LOOKS 4096u

/* Gives out `count` IDs in a row and returns the first, or 0 without memory or
 * when none are free. They come from the shader's key and not from a counter:
 * IDs are constants in the pipelines' code, and an engine that makes its
 * shaders in many threads makes them in another order each time. The host's
 * store of compiled pipelines would never know a pipeline again. That is still
 * so for two shaders that want the same ID, where the first one gets it. */
static uint32_t
take_shader_ids(struct kk_device *dev, uint32_t start, uint32_t count)
{
   simple_mtx_assert_locked(&dev->rt.lock);
   if (!count || count > KK_RT_SHADER_ID_END / 2)
      return 0;
   if (!dev->rt.shader_ids)
      dev->rt.shader_ids = _mesa_hash_table_u64_create(NULL);
   struct hash_table_u64 *ids = dev->rt.shader_ids;
   if (!ids)
      return 0;

   const uint32_t places =
      KK_RT_SHADER_ID_END - KK_RT_SHADER_ID_FIRST - count + 1u;
   for (uint32_t look = 0; look < KK_RT_SHADER_ID_LOOKS;
        look++, start = start * 0x9e3779b1u + 1u) {
      const uint32_t first = KK_RT_SHADER_ID_FIRST + start % places;
      uint32_t i = 0;
      while (i < count && !_mesa_hash_table_u64_search(ids, first + i))
         i++;
      if (i < count)
         continue;
      for (i = 0; i < count; i++) {
         _mesa_hash_table_u64_insert(ids, first + i, ids);
         /* It does not say when it has no memory. */
         if (!_mesa_hash_table_u64_search(ids, first + i))
            break;
      }
      if (i == count)
         return first;
      while (i-- > 0)
         _mesa_hash_table_u64_remove(ids, first + i);
      return 0;
   }
   return 0;
}

/* Finds the shader by what it does, or gives it an ID. */
static struct kk_rt_known_shader *
kk_rt_know_shader(struct kk_device *dev, const nir_shader *nir,
                  const struct vk_pipeline_robustness_state *rs)
{
   struct blob blob;
   blob_init(&blob);
   nir_serialize(&blob, nir, true);
   const size_t nir_size = blob.size;
   /* Its descriptors are lowered by these later. */
   const uint32_t robustness[] = {
      rs->storage_buffers, rs->uniform_buffers, rs->vertex_inputs, rs->images,
      rs->null_storage_buffer_descriptor, rs->null_uniform_buffer_descriptor};
   blob_write_bytes(&blob, robustness, sizeof(robustness));
   uint8_t key[32];
   const bool whole = !blob.out_of_memory;
   if (whole)
      _mesa_blake3_compute(blob.data, blob.size, key);
   /* The shader alone, without what was written behind it */
   void *own = NULL;
   if (whole && dev->rt.kernels) {
      own = malloc(nir_size);
      if (own)
         memcpy(own, blob.data, nir_size);
   }
   blob_finish(&blob);
   if (!whole)
      return NULL;

   struct kk_rt_known_shader *known = NULL;
   simple_mtx_lock(&dev->rt.lock);
   if (!dev->rt.shaders)
      dev->rt.shaders = _mesa_hash_table_create(NULL, known_shader_hash,
                                                known_shader_equal);
   if (dev->rt.shaders) {
      struct hash_entry *e = _mesa_hash_table_search(dev->rt.shaders, key);
      if (e) {
         known = e->data;
      } else if ((known = rzalloc(dev->rt.shaders, struct kk_rt_known_shader))) {
         uint32_t words[2];
         memcpy(known->key, key, sizeof(key));
         memcpy(words, key, sizeof(words));
         known->id = take_shader_ids(dev, words[1], 1);
         if (known->id) {
            _mesa_hash_table_insert(dev->rt.shaders, known->key, known);
         } else {
            ralloc_free(known);
            known = NULL;
         }
      }
   }
   if (known && own && !known->nir) {
      known->reach = kk_rt_reach(nir);
      known->nir_size = nir_size;
      known->nir = ralloc_memdup(known, own, nir_size);
   }
   simple_mtx_unlock(&dev->rt.lock);
   free(own);
   return known;
}

uint32_t
kk_rt_resume_ids(struct kk_device *dev, struct kk_rt_known_shader *known,
                 uint32_t count)
{
   simple_mtx_lock(&dev->rt.lock);
   if (known->resume_count != count) {
      uint32_t words[3];
      memcpy(words, known->key, sizeof(words));
      known->first_resume_id = take_shader_ids(dev, words[2] + count, count);
      known->resume_count = known->first_resume_id ? count : 0;
   }
   const uint32_t first = known->first_resume_id;
   simple_mtx_unlock(&dev->rt.lock);
   return first;
}

mtl_compute_pipeline_state *
kk_rt_get_indirect_prep_pso(struct kk_device *dev)
{
   simple_mtx_lock(&dev->rt.lock);
   if (!dev->rt.indirect_prep_tried) {
      nir_shader *nir = kk_rt_build_indirect_prep_nir(dev->rt.kernels != NULL);
      if (nir) {
         if (kk_compile_nir_compute_pso(dev, nir, false, false,
                                        &dev->rt.indirect_prep) != VK_SUCCESS)
            dev->rt.indirect_prep = NULL;
      }
      dev->rt.indirect_prep_tried = true;
   }
   mtl_compute_pipeline_state *pso = dev->rt.indirect_prep;
   simple_mtx_unlock(&dev->rt.lock);
   return pso;
}

static void
kk_rt_pipeline_destroy(struct vk_device *vk_dev,
                       struct vk_pipeline *vk_pipeline,
                       const VkAllocationCallbacks *pAllocator)
{
   struct kk_rt_pipeline *pipeline =
      container_of(vk_pipeline, struct kk_rt_pipeline, vk);

   kk_rt_split_unref(pipeline->split);
   pipeline->split = NULL;
   if (pipeline->uber_pso) {
      mtl_release(pipeline->uber_pso);
      pipeline->uber_pso = NULL;
   }

   if (pipeline->stages) {
      for (uint32_t i = 0; i < pipeline->stage_count; i++) {
         if (pipeline->stages[i].nir) {
            ralloc_free(pipeline->stages[i].nir);
            pipeline->stages[i].nir = NULL;
         }
      }
      vk_free2(&vk_dev->alloc, pAllocator, pipeline->stages);
      pipeline->stages = NULL;
   }

   if (pipeline->groups) {
      vk_free2(&vk_dev->alloc, pAllocator, pipeline->groups);
      pipeline->groups = NULL;
   }

   vk_pipeline_free(vk_dev, pAllocator, &pipeline->vk);
}

static void
kk_rt_pipeline_cmd_bind(struct vk_command_buffer *vk_cmd,
                        struct vk_pipeline *vk_pipeline)
{
   struct kk_cmd_buffer *cmd = container_of(vk_cmd, struct kk_cmd_buffer, vk);
   struct kk_rt_pipeline *pipeline =
      container_of(vk_pipeline, struct kk_rt_pipeline, vk);

   cmd->rt_used = true;
   cmd->state.rt.pipeline = pipeline;
   if (!pipeline->dynamic_stack_size)
      cmd->state.rt.stack_size_set = false;
}

static VkResult
kk_rt_pipeline_get_executable_properties(
   struct vk_device *device, struct vk_pipeline *pipeline,
   uint32_t *executable_count, VkPipelineExecutablePropertiesKHR *properties)
{
   (void)device;
   (void)pipeline;
   VK_OUTARRAY_MAKE_TYPED(VkPipelineExecutablePropertiesKHR, out, properties,
                          executable_count);
   return vk_outarray_status(&out);
}

static VkResult
kk_rt_pipeline_get_executable_statistics(
   struct vk_device *device, struct vk_pipeline *pipeline,
   uint32_t executable_index, uint32_t *statistic_count,
   VkPipelineExecutableStatisticKHR *statistics)
{
   (void)device;
   (void)pipeline;
   (void)executable_index;
   (void)statistic_count;
   (void)statistics;
   return VK_SUCCESS;
}

static VkResult
kk_rt_pipeline_get_internal_representations(
   struct vk_device *device, struct vk_pipeline *pipeline,
   uint32_t executable_index, uint32_t *internal_representation_count,
   VkPipelineExecutableInternalRepresentationKHR *internal_representations)
{
   (void)device;
   (void)pipeline;
   (void)executable_index;
   (void)internal_representation_count;
   (void)internal_representations;
   return VK_SUCCESS;
}

static const struct vk_pipeline_ops kk_rt_pipeline_ops = {
   .destroy = kk_rt_pipeline_destroy,
   .cmd_bind = kk_rt_pipeline_cmd_bind,
   .get_executable_properties = kk_rt_pipeline_get_executable_properties,
   .get_executable_statistics = kk_rt_pipeline_get_executable_statistics,
   .get_internal_representations = kk_rt_pipeline_get_internal_representations,
};

static VkResult
kk_rt_init_stages(struct kk_device *dev, struct kk_rt_pipeline *pipeline,
                  const VkRayTracingPipelineCreateInfoKHR *create_info,
                  VkPipelineCreateFlags2KHR flags)
{
   uint32_t idx = 0;

   for (uint32_t i = 0; i < create_info->stageCount; i++) {
      const VkPipelineShaderStageCreateInfo *sinfo = &create_info->pStages[i];
      struct kk_rt_stage *dst = &pipeline->stages[idx++];

      vk_pipeline_robustness_state_fill(&dev->vk.robustness_state,
                                        &dst->robustness, create_info->pNext,
                                        sinfo->pNext);
      if (KK_DEBUG(FORCE_ROBUSTNESS)) {
         dst->robustness.storage_buffers =
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2;
         dst->robustness.uniform_buffers =
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2;
         dst->robustness.vertex_inputs =
            VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_ROBUST_BUFFER_ACCESS_2;
         dst->robustness.images =
            VK_PIPELINE_ROBUSTNESS_IMAGE_BEHAVIOR_ROBUST_IMAGE_ACCESS_2;
      }
      struct spirv_to_nir_options spirv_opts =
         kk_rt_spirv_options(&dst->robustness);

      nir_shader *nir = NULL;
      VkResult result = vk_pipeline_shader_stage_to_nir(
         &dev->vk, flags, sinfo, &spirv_opts, &kk_nir_options, NULL, &nir);
      if (result != VK_SUCCESS)
         return result;

      kk_rt_preprocess_stage(dev, nir, &dst->robustness, &dst->stack_size);

      dst->nir = nir;
      dst->stage = nir->info.stage;
      dst->known = kk_rt_know_shader(dev, nir, &dst->robustness);
      if (!dst->known)
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      dst->shader_id = dst->known->id;
      if (dst->stage == MESA_SHADER_RAYGEN)
         kk_rt_tables_note_raygen(dev, dst->shader_id);

      if (pipeline->is_library &&
          dst->stage != MESA_SHADER_ANY_HIT &&
          dst->stage != MESA_SHADER_INTERSECTION) {
         dst->stack_size = kk_rt_measure_recursive_stage_stack(nir);
      }
   }

   if (create_info->pLibraryInfo) {
      for (uint32_t li = 0; li < create_info->pLibraryInfo->libraryCount; li++) {
         VK_FROM_HANDLE(kk_rt_pipeline, lib,
                        create_info->pLibraryInfo->pLibraries[li]);
         for (uint32_t si = 0; si < lib->stage_count; si++) {
            const struct kk_rt_stage *src = &lib->stages[si];
            struct kk_rt_stage *dst = &pipeline->stages[idx++];

            dst->stage = src->stage;
            dst->shader_id = src->shader_id;
            dst->known = src->known;
            dst->stack_size = src->stack_size;
            dst->robustness = src->robustness;
            if (src->nir) {
               dst->nir = nir_shader_clone(NULL, src->nir);
               if (!dst->nir)
                  return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
            }
         }
      }
   }

   return VK_SUCCESS;
}

static VkResult
kk_rt_init_groups(struct kk_device *dev, struct kk_rt_pipeline *pipeline,
                  const VkRayTracingPipelineCreateInfoKHR *create_info)
{
   uint32_t idx = 0;

   for (uint32_t i = 0; i < create_info->groupCount; i++) {
      const VkRayTracingShaderGroupCreateInfoKHR *ginfo =
         &create_info->pGroups[i];
      struct kk_rt_group *dst = &pipeline->groups[idx++];

      dst->type = ginfo->type;
      dst->general_or_chit = VK_SHADER_UNUSED_KHR;
      dst->anyhit = VK_SHADER_UNUSED_KHR;
      dst->isec = VK_SHADER_UNUSED_KHR;

      uint32_t main_id = 0u;
      uint32_t ahit_id = 0u;
      uint32_t isec_id = 0u;

      switch (ginfo->type) {
      case VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR:
         if (ginfo->generalShader != VK_SHADER_UNUSED_KHR) {
            if (ginfo->generalShader >= pipeline->stage_count)
               return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
            dst->general_or_chit = ginfo->generalShader;
            main_id = pipeline->stages[dst->general_or_chit].shader_id;
         }
         break;
      case VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR:
         if (ginfo->closestHitShader != VK_SHADER_UNUSED_KHR) {
            if (ginfo->closestHitShader >= pipeline->stage_count)
               return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
            dst->general_or_chit = ginfo->closestHitShader;
            main_id = pipeline->stages[dst->general_or_chit].shader_id;
         }
         if (ginfo->anyHitShader != VK_SHADER_UNUSED_KHR) {
            if (ginfo->anyHitShader >= pipeline->stage_count)
               return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
            dst->anyhit = ginfo->anyHitShader;
            ahit_id = pipeline->stages[dst->anyhit].shader_id;
         }
         break;
      case VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR:
         if (ginfo->closestHitShader != VK_SHADER_UNUSED_KHR) {
            if (ginfo->closestHitShader >= pipeline->stage_count)
               return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
            dst->general_or_chit = ginfo->closestHitShader;
            main_id = pipeline->stages[dst->general_or_chit].shader_id;
         }
         if (ginfo->anyHitShader != VK_SHADER_UNUSED_KHR) {
            if (ginfo->anyHitShader >= pipeline->stage_count)
               return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
            dst->anyhit = ginfo->anyHitShader;
            ahit_id = pipeline->stages[dst->anyhit].shader_id;
         }
         if (ginfo->intersectionShader != VK_SHADER_UNUSED_KHR) {
            if (ginfo->intersectionShader >= pipeline->stage_count)
               return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
            dst->isec = ginfo->intersectionShader;
            isec_id = pipeline->stages[dst->isec].shader_id;
         }
         break;
      default:
         return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
      }

      dst->handle = (struct kk_rt_group_handle){
         .magic = KK_RT_HANDLE_MAGIC,
         .general_or_chit_id = main_id,
         .anyhit_id = ahit_id,
         .isec_id = isec_id,
         .group_type = (uint32_t)ginfo->type,
         .pipeline_cookie = pipeline->pipeline_cookie,
         .pad = {0u, 0u},
      };
   }

   if (create_info->pLibraryInfo) {
      uint32_t stage_base = create_info->stageCount;
      for (uint32_t li = 0; li < create_info->pLibraryInfo->libraryCount; li++) {
         VK_FROM_HANDLE(kk_rt_pipeline, lib,
                        create_info->pLibraryInfo->pLibraries[li]);
         for (uint32_t gi = 0; gi < lib->group_count; gi++) {
            const struct kk_rt_group *src = &lib->groups[gi];
            struct kk_rt_group *dst = &pipeline->groups[idx++];

            dst->type = src->type;
            dst->general_or_chit =
               (src->general_or_chit != VK_SHADER_UNUSED_KHR)
                  ? (stage_base + src->general_or_chit)
                  : VK_SHADER_UNUSED_KHR;
            dst->anyhit = (src->anyhit != VK_SHADER_UNUSED_KHR)
                             ? (stage_base + src->anyhit)
                             : VK_SHADER_UNUSED_KHR;
            dst->isec = (src->isec != VK_SHADER_UNUSED_KHR)
                           ? (stage_base + src->isec)
                           : VK_SHADER_UNUSED_KHR;
            /* Preserve handle shader IDs from the library so handles queried
             * from either the library or the linked pipeline match. */
            dst->handle = src->handle;
         }
         stage_base += lib->stage_count;
      }
   }

   return VK_SUCCESS;
}

static VkResult
kk_create_rt_pipeline_one(struct kk_device *dev,
                          const VkRayTracingPipelineCreateInfoKHR *create_info,
                          const VkAllocationCallbacks *pAllocator,
                          VkPipeline *out_pipeline)
{
   const VkPipelineCreateFlags2KHR flags =
      vk_rt_pipeline_create_flags(create_info);
   const bool is_library =
      (flags & VK_PIPELINE_CREATE_2_LIBRARY_BIT_KHR) != 0;

   if (!is_library &&
       (flags & VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT_KHR)) {
      *out_pipeline = VK_NULL_HANDLE;
      return VK_PIPELINE_COMPILE_REQUIRED;
   }

   const int64_t began = os_time_get_nano();
   struct kk_rt_pipeline *pipeline = vk_pipeline_zalloc(
      &dev->vk, &kk_rt_pipeline_ops, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR,
      flags, pAllocator, sizeof(*pipeline));
   if (!pipeline)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   pipeline->is_library = is_library;
   pipeline->pipeline_cookie =
      p_atomic_inc_return(&dev->rt.next_pipeline_cookie);
   pipeline->max_recursion_depth =
      MIN2(create_info->maxPipelineRayRecursionDepth, KK_RT_MAX_RECURSION_DEPTH);

   if (create_info->pDynamicState) {
      for (uint32_t i = 0; i < create_info->pDynamicState->dynamicStateCount; i++) {
         if (create_info->pDynamicState->pDynamicStates[i] ==
             VK_DYNAMIC_STATE_RAY_TRACING_PIPELINE_STACK_SIZE_KHR) {
            pipeline->dynamic_stack_size = true;
            break;
         }
      }
   }

   uint32_t total_stages = create_info->stageCount;
   uint32_t total_groups = create_info->groupCount;
   if (create_info->pLibraryInfo) {
      for (uint32_t i = 0; i < create_info->pLibraryInfo->libraryCount; i++) {
         VK_FROM_HANDLE(kk_rt_pipeline, lib,
                        create_info->pLibraryInfo->pLibraries[i]);
         if (lib->stage_count > UINT32_MAX - total_stages ||
             lib->group_count > UINT32_MAX - total_groups) {
            kk_rt_pipeline_destroy(&dev->vk, &pipeline->vk, pAllocator);
            *out_pipeline = VK_NULL_HANDLE;
            return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
         total_stages += lib->stage_count;
         total_groups += lib->group_count;
      }
   }

   if ((size_t)total_stages > SIZE_MAX / sizeof(*pipeline->stages) ||
       (size_t)total_groups > SIZE_MAX / sizeof(*pipeline->groups)) {
      kk_rt_pipeline_destroy(&dev->vk, &pipeline->vk, pAllocator);
      *out_pipeline = VK_NULL_HANDLE;
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   pipeline->stage_count = total_stages;
   pipeline->group_count = total_groups;

   VkResult result = VK_SUCCESS;
   if (total_stages > 0) {
      pipeline->stages = vk_zalloc2(&dev->vk.alloc, pAllocator,
                                    (size_t)total_stages * sizeof(*pipeline->stages),
                                    8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!pipeline->stages) {
         result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto fail;
      }
   }

   if (total_groups > 0) {
      pipeline->groups = vk_zalloc2(&dev->vk.alloc, pAllocator,
                                    (size_t)total_groups * sizeof(*pipeline->groups),
                                    8, VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!pipeline->groups) {
         result = vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         goto fail;
      }
   }

   result = kk_rt_init_stages(dev, pipeline, create_info, flags);
   if (result != VK_SUCCESS)
      goto fail;

   result = kk_rt_init_groups(dev, pipeline, create_info);
   if (result != VK_SUCCESS)
      goto fail;

   if (!is_library) {
      VK_FROM_HANDLE(vk_pipeline_layout, layout, create_info->layout);
      if (kk_rt_split_wanted(dev, pipeline)) {
         result = kk_rt_measure_stacks(pipeline);
         kk_rt_make_report(dev);
         pipeline->used_tex_sets_mask = ~0u;
         if (result == VK_SUCCESS)
            result = kk_rt_split_create(dev, pipeline, layout, flags,
                                        &pipeline->split);
         if (result != VK_SUCCESS) {
            result = vk_error(dev, result);
            goto fail;
         }
         goto made;
      }
      nir_shader *uber = NULL;
      result = kk_rt_build_uber_shader(dev, pipeline, layout, flags, &uber);
      if (result != VK_SUCCESS)
         goto fail;

      kk_rt_make_report(dev);
      result = kk_compile_nir_compute_pso(dev, uber, true, false,
                                          &pipeline->uber_pso);
      if (result != VK_SUCCESS)
         goto fail;

made:
      /* Executable pipelines no longer need stage NIRs after PSO creation. */
      for (uint32_t i = 0; i < pipeline->stage_count; i++) {
         if (pipeline->stages[i].nir) {
            ralloc_free(pipeline->stages[i].nir);
            pipeline->stages[i].nir = NULL;
         }
      }
   }

   kk_rt_tables_note_pipeline(dev, pipeline, began);
   *out_pipeline = kk_rt_pipeline_to_handle(pipeline);
   return VK_SUCCESS;

fail:
   kk_rt_pipeline_destroy(&dev->vk, &pipeline->vk, pAllocator);
   *out_pipeline = VK_NULL_HANDLE;
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_CreateRayTracingPipelinesKHR(
   VkDevice _device, VkDeferredOperationKHR deferredOperation,
   VkPipelineCache pipelineCache, uint32_t createInfoCount,
   const VkRayTracingPipelineCreateInfoKHR *pCreateInfos,
   const VkAllocationCallbacks *pAllocator, VkPipeline *pPipelines)
{
   VK_FROM_HANDLE(kk_device, dev, _device);
   (void)deferredOperation;
   (void)pipelineCache;

   VkResult result = VK_SUCCESS;
   uint32_t i = 0;
   for (; i < createInfoCount; i++) {
      VkPipelineCreateFlags2KHR flags =
         vk_rt_pipeline_create_flags(&pCreateInfos[i]);
      VkResult r = kk_create_rt_pipeline_one(dev, &pCreateInfos[i], pAllocator,
                                             &pPipelines[i]);
      if (r != VK_SUCCESS) {
         pPipelines[i] = VK_NULL_HANDLE;
         if (result == VK_SUCCESS || r != VK_PIPELINE_COMPILE_REQUIRED)
            result = r;
         if (flags & VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT_KHR) {
            i++;
            break;
         }
      }
   }

   for (; i < createInfoCount; i++)
      pPipelines[i] = VK_NULL_HANDLE;

   if (result == VK_SUCCESS && deferredOperation != VK_NULL_HANDLE)
      return VK_OPERATION_NOT_DEFERRED_KHR;

   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_GetRayTracingShaderGroupHandlesKHR(VkDevice _device, VkPipeline _pipeline,
                                      uint32_t firstGroup, uint32_t groupCount,
                                      size_t dataSize, void *pData)
{
   VK_FROM_HANDLE(kk_device, dev, _device);
   VK_FROM_HANDLE(kk_rt_pipeline, pipeline, _pipeline);

   if (firstGroup > pipeline->group_count ||
       groupCount > pipeline->group_count - firstGroup)
      return vk_error(dev, VK_ERROR_UNKNOWN);

   if (groupCount > dataSize / KK_RT_HANDLE_SIZE)
      return vk_error(dev, VK_ERROR_UNKNOWN);

   uint8_t *dst = pData;
   for (uint32_t i = 0; i < groupCount; i++) {
      memcpy(dst + (size_t)i * KK_RT_HANDLE_SIZE,
             &pipeline->groups[firstGroup + i].handle, KK_RT_HANDLE_SIZE);
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_GetRayTracingCaptureReplayShaderGroupHandlesKHR(
   VkDevice _device, VkPipeline _pipeline, uint32_t firstGroup,
   uint32_t groupCount, size_t dataSize, void *pData)
{
   (void)_device;
   (void)_pipeline;
   (void)firstGroup;
   (void)groupCount;
   if (pData && dataSize > 0)
      memset(pData, 0, dataSize);
   return VK_SUCCESS;
}

VKAPI_ATTR VkDeviceSize VKAPI_CALL
kk_GetRayTracingShaderGroupStackSizeKHR(VkDevice _device, VkPipeline _pipeline,
                                        uint32_t group,
                                        VkShaderGroupShaderKHR groupShader)
{
   (void)_device;
   VK_FROM_HANDLE(kk_rt_pipeline, pipeline, _pipeline);

   if (group >= pipeline->group_count)
      return 0;

   const struct kk_rt_group *g = &pipeline->groups[group];
   uint32_t stage_idx = VK_SHADER_UNUSED_KHR;

   switch (groupShader) {
   case VK_SHADER_GROUP_SHADER_GENERAL_KHR:
      if (g->type == VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR)
         stage_idx = g->general_or_chit;
      break;
   case VK_SHADER_GROUP_SHADER_CLOSEST_HIT_KHR:
      if (g->type != VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR)
         stage_idx = g->general_or_chit;
      break;
   case VK_SHADER_GROUP_SHADER_ANY_HIT_KHR:
      stage_idx = g->anyhit;
      break;
   case VK_SHADER_GROUP_SHADER_INTERSECTION_KHR:
      stage_idx = g->isec;
      break;
   default:
      return 0;
   }

   if (stage_idx == VK_SHADER_UNUSED_KHR || stage_idx >= pipeline->stage_count)
      return 0;

   return pipeline->stages[stage_idx].stack_size;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdSetRayTracingPipelineStackSizeKHR(VkCommandBuffer commandBuffer,
                                        uint32_t pipelineStackSize)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);

   cmd->rt_used = true;
   cmd->state.rt.stack_size = pipelineStackSize;
   cmd->state.rt.stack_size_set = true;
}
