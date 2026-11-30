/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_QUERY_TABLE_H
#define KK_QUERY_TABLE_H 1

#include "kk_private.h"

#include "kk_bo.h"

#include "util/bitset.h"
#include "util/simple_mtx.h"

struct kk_device;

struct kk_query_table {
   simple_mtx_t mutex;

   uint32_t max_alloc;  /**< Maximum possible number of queries */
   uint32_t next_query; /**< Next unallocated query */
   uint32_t free_count; /**< Size of free_table */
   uint32_t used;       /**< Queries in use, as in_use has them */

   /* Memory where queries are stored: pages of page_queries each, made as
    * the table fills, never let go before the table. A query's index is its
    * page's times page_queries plus its place in the page. `bo` is the first
    * page, which there always is. With `alone` a page is a heap of its own,
    * as the bridge of the Linux guest needs it for the host to write a
    * pass's visibility results: they are counted from the heap's start. */
   struct kk_bo *bo;
   struct kk_bo *pages[KK_MAX_OCCLUSION_PAGES];
   uint32_t page_queries;
   bool alone;

   /* Bitset of all queries currently in use.  This is the single source
    * of truth for what is and isn't free.  The free_table and next_query are
    * simply hints to make finding a free descrptor fast.  Every free
    * query will either be above next_query or in free_table but not
    * everything which satisfies those two criteria is actually free.
    */
   BITSET_WORD *in_use;

   /* Stack for free query elements */
   uint32_t *free_table;
};

VkResult kk_query_table_init(struct kk_device *dev,
                             struct kk_query_table *table,
                             uint32_t page_queries, uint32_t page_count,
                             bool alone);

/* The page a query in use lies in, and its place there. */
static inline struct kk_bo *
kk_query_table_page(const struct kk_query_table *table, uint32_t index)
{
   return table->pages[index / table->page_queries];
}

static inline uint32_t
kk_query_table_place(const struct kk_query_table *table, uint32_t index)
{
   return index % table->page_queries;
}

static inline uint64_t *
kk_query_table_map(const struct kk_query_table *table, uint32_t index)
{
   return (uint64_t *)kk_query_table_page(table, index)->cpu +
          kk_query_table_place(table, index);
}

void kk_query_table_finish(struct kk_device *dev, struct kk_query_table *table);

VkResult kk_query_table_add(struct kk_device *dev, struct kk_query_table *table,
                            uint64_t value, uint32_t *index_out);

/* `count` queries with the value 0, all of them or none: where the table
 * has not that many free it says VK_ERROR_OUT_OF_DEVICE_MEMORY and takes
 * none. */
VkResult kk_query_table_add_many(struct kk_device *dev,
                                 struct kk_query_table *table, uint32_t count,
                                 uint32_t *indices_out);

void kk_query_table_remove_many(struct kk_device *dev,
                                struct kk_query_table *table, uint32_t count,
                                const uint32_t *indices);

VkResult kk_query_table_insert(struct kk_device *dev,
                               struct kk_query_table *table, uint32_t index,
                               uint64_t value);

void kk_query_table_remove(struct kk_device *dev, struct kk_query_table *table,
                           uint32_t index);

#endif /* KK_QUERY_TABLE_H */
