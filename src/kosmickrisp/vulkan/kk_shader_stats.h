/* SPDX-License-Identifier: MIT */

#ifndef KK_SHADER_STATS_H
#define KK_SHADER_STATS_H

#include "util/macros.h"
#include "util/os_time.h"
#include "util/u_atomic.h"

struct vk_device_dispatch_table;

/* Durations are sums over callers. The pipeline, linked build, stage and
 * translation timers include their children, and threads can overlap. */
struct kk_shader_stats {
   uint64_t requested, graphics, compute, precomp_reused, linked_hits;
   uint64_t preprocessed, linked_builds, linked_loads;
   uint64_t compiled, memory_hits, disk_hits, waits, failed;
   uint64_t fs_compiled, fs_memory_hits, fs_disk_hits;
   uint64_t pipeline_ns, preprocess_ns, linked_build_ns, linked_load_ns;
   uint64_t lower_ns, link_ns, stages_ns, pso_ns;
   uint64_t key_ns, lookup_ns, disk_get_ns, disk_put_ns;
   uint64_t air_lower_ns, nir_to_air_ns, optimize_ns, write_ns, metallib_ns;
};

extern struct kk_shader_stats kk_stats;
extern bool kk_shader_stats_enabled;

void kk_shader_stats_init(void);
void kk_shader_stats_install(struct vk_device_dispatch_table *table);
void kk_shader_stats_preprocess(void);
void kk_shader_stats_linked(void);

static inline uint64_t
kk_shader_time(void)
{
   return unlikely(kk_shader_stats_enabled) ? os_time_get_nano() : 0;
}

static inline void
kk_shader_elapsed(uint64_t *total, uint64_t start)
{
   if (unlikely(kk_shader_stats_enabled))
      p_atomic_add(total, os_time_get_nano() - start);
}

#endif
