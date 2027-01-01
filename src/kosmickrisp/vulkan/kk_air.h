/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_AIR_H
#define KK_AIR_H 1

#include "kk_shader.h"

#include "nir.h"

struct air_options;
struct disk_cache;
struct kk_air_cache;

struct kk_air_cache *kk_air_cache_create(struct disk_cache *disk, size_t max_bytes);
void kk_air_cache_destroy(struct kk_air_cache *cache);

enum kk_air_result {
   KK_AIR_FAILED,
   KK_AIR_COMPILED,
   KK_AIR_MEMORY_HIT,
   KK_AIR_DISK_HIT,
};

/* A miss changes nir in place. The caller owns nir and both allocations
 * in data on a hit as well as a miss. */
enum kk_air_result kk_compile_air(struct kk_air_cache *cache, nir_shader *nir,
                                  struct msl_compile_data *data,
                                  uint32_t max_mesh_workgroups, bool ray_query);

/* Returns a malloc'ed Metal library or NULL. */
void *kk_air_build_library(nir_shader *nir, const struct air_options *options,
                           size_t *size);

/* Whether a load of constant data at a place the shader computes reads an
 * array in the module (true), or is a choice among immediates as before
 * (KK_AIR_CONSTANTS=0). The code written depends on it, so the pipeline
 * cache's key has it. */
bool kk_air_constants_as_array(void);

/* Zero unless experimental compute buffer atomics are requested. */
uint32_t kk_air_atomic64_lock_bytes(void);

bool kk_air_r64_images(void);
bool kk_air_sparse_r64_images(void);
bool kk_air_sparse_r64_residency(void);
bool kk_air_rate_probe(void);

#endif /* KK_AIR_H */
