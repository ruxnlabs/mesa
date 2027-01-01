/* SPDX-License-Identifier: MIT */

#include "kk_shader_stats.h"
#include "vk_common_entrypoints.h"
#include "vk_dispatch_table.h"
#include "c11/threads.h"
#include "util/u_debug.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

struct kk_shader_stats kk_stats;
bool kk_shader_stats_enabled;

static void
print_stats(void)
{
#define STAT(x) " " #x "=%" PRIu64
#define READ(x) p_atomic_read(&kk_stats.x)
   fprintf(stderr, "kk-shader-v1 pid=%d"
           STAT(requested) STAT(graphics) STAT(compute)
           STAT(precomp_reused) STAT(linked_hits)
           STAT(preprocessed) STAT(linked_builds) STAT(linked_loads)
           STAT(compiled) STAT(memory_hits) STAT(disk_hits) STAT(waits) STAT(failed)
           STAT(fs_compiled) STAT(fs_memory_hits) STAT(fs_disk_hits)
           STAT(pipeline_ns) STAT(preprocess_ns) STAT(linked_build_ns)
           STAT(linked_load_ns) STAT(lower_ns) STAT(link_ns) STAT(stages_ns)
           STAT(pso_ns) STAT(key_ns) STAT(lookup_ns) STAT(disk_get_ns)
           STAT(disk_put_ns) STAT(air_lower_ns) STAT(nir_to_air_ns)
           STAT(optimize_ns) STAT(write_ns) STAT(metallib_ns) "\n",
           (int)getpid(), READ(requested), READ(graphics), READ(compute),
           READ(precomp_reused), READ(linked_hits),
           READ(preprocessed), READ(linked_builds), READ(linked_loads),
           READ(compiled), READ(memory_hits), READ(disk_hits), READ(waits), READ(failed),
           READ(fs_compiled), READ(fs_memory_hits), READ(fs_disk_hits),
           READ(pipeline_ns), READ(preprocess_ns), READ(linked_build_ns),
           READ(linked_load_ns), READ(lower_ns), READ(link_ns), READ(stages_ns),
           READ(pso_ns), READ(key_ns), READ(lookup_ns), READ(disk_get_ns),
           READ(disk_put_ns), READ(air_lower_ns), READ(nir_to_air_ns),
           READ(optimize_ns), READ(write_ns), READ(metallib_ns));
#undef READ
#undef STAT
}

static void
init_stats(void)
{
   kk_shader_stats_enabled = debug_get_bool_option("KK_SHADER_STATS", false);
   if (kk_shader_stats_enabled)
      atexit(print_stats);
}

void
kk_shader_stats_init(void)
{
   static once_flag once = ONCE_FLAG_INIT;
   call_once(&once, init_stats);
}

/* The common Vulkan runtime calls us synchronously. Count callbacks on
 * this thread only, even when different devices are building concurrently. */
struct batch {
   uint64_t preprocessed, linked;
};

static thread_local struct batch current;

void
kk_shader_stats_preprocess(void)
{
   current.preprocessed++;
   p_atomic_inc(&kk_stats.preprocessed);
}

void
kk_shader_stats_linked(void)
{
   current.linked++;
   p_atomic_inc(&kk_stats.linked_builds);
}

static void
finish_batch(struct batch before, uint32_t count, const VkPipeline *pipelines,
             const VkGraphicsPipelineCreateInfo *graphics, VkResult result)
{
   uint64_t created = 0, stages = 0;
   for (unsigned i = 0; i < count; i++) {
      if (pipelines[i] != VK_NULL_HANDLE) {
         created++;
         stages += graphics ? graphics[i].stageCount : 1;
      }
   }
   p_atomic_add(&kk_stats.requested, count);
   p_atomic_add(graphics ? &kk_stats.graphics : &kk_stats.compute, created);

   /* KK has one link per monolithic pipeline and no pipeline binaries.
    * A compile-required probe can fail before either callback. Only count
    * returned pipelines. A resident linked hit can skip precomp entirely. */
   if (result == VK_SUCCESS || result == VK_PIPELINE_COMPILE_REQUIRED) {
      if (created >= current.linked)
         p_atomic_add(&kk_stats.linked_hits, created - current.linked);
      if (stages >= current.preprocessed)
         p_atomic_add(&kk_stats.precomp_reused, stages - current.preprocessed);
   }
   current = before;
}

static VKAPI_ATTR VkResult VKAPI_CALL
graphics_pipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                   const VkGraphicsPipelineCreateInfo *infos,
                   const VkAllocationCallbacks *alloc, VkPipeline *pipelines)
{
   struct batch before = current;
   current = (struct batch){0};
   uint64_t start = os_time_get_nano();
   VkResult result = vk_common_CreateGraphicsPipelines(device, cache, count,
                                                       infos, alloc, pipelines);
   kk_shader_elapsed(&kk_stats.pipeline_ns, start);
   finish_batch(before, count, pipelines, infos, result);
   return result;
}

static VKAPI_ATTR VkResult VKAPI_CALL
compute_pipelines(VkDevice device, VkPipelineCache cache, uint32_t count,
                  const VkComputePipelineCreateInfo *infos,
                  const VkAllocationCallbacks *alloc, VkPipeline *pipelines)
{
   struct batch before = current;
   current = (struct batch){0};
   uint64_t start = os_time_get_nano();
   VkResult result = vk_common_CreateComputePipelines(device, cache, count,
                                                      infos, alloc, pipelines);
   kk_shader_elapsed(&kk_stats.pipeline_ns, start);
   finish_batch(before, count, pipelines, NULL, result);
   return result;
}

void
kk_shader_stats_install(struct vk_device_dispatch_table *table)
{
   kk_shader_stats_init();
   if (kk_shader_stats_enabled) {
      table->CreateGraphicsPipelines = graphics_pipelines;
      table->CreateComputePipelines = compute_pipelines;
   }
}
