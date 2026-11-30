/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_QUERY_POOL_H
#define KK_QUERY_POOL_H 1

#include "kk_private.h"

#include "vulkan/runtime/vk_query_pool.h"

struct kk_ts_state {
   /* Metal 4 counter heap backing VK_QUERY_TYPE_TIMESTAMP pools. Timestamps are
    * sampled into this heap and later resolved into `bo` (see kk_query_pool.c).
    * NULL for non-timestamp pools. */
   mtl_counter_heap *heap;
};

struct kk_oq_state {
   unsigned queries;
};

struct kk_query_pool {
   struct vk_query_pool vk;

   struct kk_bo *bo;

   uint32_t index_start;
   /* An occlusion pool's queries' addresses in the device's table, 64 bits
    * each, for the kernels that reset and copy. */
   uint32_t addr_start;
   uint32_t query_start;
   uint32_t query_stride;

   /* The pool's number in the order the process made its pools, from 1: what
    * the scope of the Linux guest's bridge names a pool by. */
   uint32_t number;

   union {
      struct kk_ts_state ts;
      struct kk_oq_state oq;
   };
};

VK_DEFINE_NONDISP_HANDLE_CASTS(kk_query_pool, vk.base, VkQueryPool,
                               VK_OBJECT_TYPE_QUERY_POOL)

/* An occlusion pool's places in the device's table, one of 32 bits for
 * each query: the table may hold more than 65536. */
uint32_t *kk_pool_index_ptr(const struct kk_query_pool *pool);

#endif /* KK_QUERY_POOL_H */
