/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_MTL_ARCHIVE_H
#define KK_MTL_ARCHIVE_H 1

#include "kosmickrisp/bridge/mtl_types.h"

#include <stdint.h>

struct kk_mtl_archive;

struct kk_mtl_archive_stats {
   uint32_t archives_loaded;
   uint64_t archive_bytes;
   uint64_t library_hits;
   uint64_t library_misses;
   uint64_t archive_hits;
   uint64_t archive_misses;
   uint64_t archived;
   uint64_t saves;
   uint64_t pipeline_build_ns;
   uint64_t archive_dropped;
   uint64_t library_evictions;
   uint64_t library_purges;
};

struct kk_mtl_archive *kk_mtl_archive_open(mtl_device *dev);
void kk_mtl_archive_close(struct kk_mtl_archive *store);

mtl_library *
kk_mtl_archive_new_library(struct kk_mtl_archive *store, const char *src,
                           enum mtl_language_version msl_version,
                           enum mtl_math_mode math_mode,
                           enum mtl_math_floating_point_functions math_fp_fns);

mtl_compute_pipeline_state *
kk_mtl_archive_new_compute_pipeline(struct kk_mtl_archive *store,
                                    mtl_function_descriptor *function,
                                    uint64_t max_total_threads_per_threadgroup);

mtl_render_pipeline_state *
kk_mtl_archive_new_render_pipeline(struct kk_mtl_archive *store,
                                   mtl_render_pipeline_descriptor *descriptor);

void kk_mtl_archive_stats(const struct kk_mtl_archive *store,
                          struct kk_mtl_archive_stats *out);

#endif /* KK_MTL_ARCHIVE_H */
