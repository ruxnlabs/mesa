/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_query_table.h"

#include "kk_device.h"
#include "kk_physical_device.h"

static uint32_t query_size = sizeof(uint64_t);

/* A page's memory, made the first time a query in it is taken. */
static VkResult
kk_query_table_page_locked(struct kk_device *dev, struct kk_query_table *table,
                           uint32_t page)
{
   if (table->pages[page] != NULL)
      return VK_SUCCESS;

   const uint64_t size = (uint64_t)table->page_queries * query_size;
#if KK_PVG && !KK_REMOTE
   if (table->alone)
      return kk_alloc_bo_alone(dev, &dev->vk.base, size, 256,
                               &table->pages[page]);
#endif
   return kk_alloc_bo(dev, &dev->vk.base, size, 256, &table->pages[page]);
}

VkResult
kk_query_table_init(struct kk_device *dev, struct kk_query_table *table,
                    uint32_t page_queries, uint32_t page_count, bool alone)
{
   memset(table, 0, sizeof(*table));
   VkResult result;

   simple_mtx_init(&table->mutex, mtx_plain);

   assert(util_is_power_of_two_nonzero(page_queries));
   assert((page_queries % BITSET_WORDBITS) == 0);
   assert(page_count >= 1 && page_count <= KK_MAX_OCCLUSION_PAGES);

   table->page_queries = page_queries;
   table->alone = alone;
   table->max_alloc = page_queries * page_count;
   table->next_query = 0;
   table->free_count = 0;

   table->in_use = vk_zalloc(&dev->vk.alloc, BITSET_BYTES(table->max_alloc),
                             sizeof(BITSET_WORD),
                             VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   table->free_table =
      vk_alloc(&dev->vk.alloc, (size_t)table->max_alloc * sizeof(uint32_t), 4,
               VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
   if (table->in_use == NULL || table->free_table == NULL) {
      kk_query_table_finish(dev, table);
      return vk_errorf(dev, VK_ERROR_OUT_OF_HOST_MEMORY,
                       "Failed to allocate the query table's free sets");
   }

   result = kk_query_table_page_locked(dev, table, 0);
   if (result != VK_SUCCESS) {
      kk_query_table_finish(dev, table);
      return result;
   }
   table->bo = table->pages[0];

   return VK_SUCCESS;
}

void
kk_query_table_finish(struct kk_device *dev, struct kk_query_table *table)
{
   for (unsigned i = 0; i < ARRAY_SIZE(table->pages); i++) {
      if (table->pages[i] != NULL)
         kk_destroy_bo(dev, table->pages[i]);
   }
   vk_free(&dev->vk.alloc, table->in_use);
   vk_free(&dev->vk.alloc, table->free_table);
   simple_mtx_destroy(&table->mutex);
}

static VkResult
kk_query_table_alloc_locked(struct kk_device *dev, struct kk_query_table *table,
                            uint32_t *index_out)
{
   while (1) {
      uint32_t index;
      if (table->free_count > 0) {
         index = table->free_table[--table->free_count];
      } else if (table->next_query < table->max_alloc) {
         VkResult result = kk_query_table_page_locked(
            dev, table, table->next_query / table->page_queries);
         if (result != VK_SUCCESS)
            return result;
         index = table->next_query++;
      } else {
         return vk_errorf(dev, VK_ERROR_OUT_OF_HOST_MEMORY,
                          "Query table not large enough");
      }

      if (!BITSET_TEST(table->in_use, index)) {
         BITSET_SET(table->in_use, index);
         *index_out = index;
         return VK_SUCCESS;
      }
   }
}

static VkResult
kk_query_table_take_locked(struct kk_device *dev, struct kk_query_table *table,
                           uint32_t index)
{
   if (index >= table->max_alloc) {
      return vk_errorf(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS,
                       "Query %u does not exist", index);
   }

   VkResult result =
      kk_query_table_page_locked(dev, table, index / table->page_queries);
   if (result != VK_SUCCESS)
      return result;

   if (BITSET_TEST(table->in_use, index)) {
      return vk_errorf(dev, VK_ERROR_INVALID_OPAQUE_CAPTURE_ADDRESS,
                       "Query %u is already in use", index);
   } else {
      BITSET_SET(table->in_use, index);
      return VK_SUCCESS;
   }
}

static VkResult
kk_query_table_add_locked(struct kk_device *dev, struct kk_query_table *table,
                          uint64_t value, uint32_t *index_out)
{
   VkResult result = kk_query_table_alloc_locked(dev, table, index_out);
   if (result != VK_SUCCESS)
      return result;

   uint64_t *map = kk_query_table_map(table, *index_out);
   *map = value;

   return VK_SUCCESS;
}

VkResult
kk_query_table_add(struct kk_device *dev, struct kk_query_table *table,
                   uint64_t value, uint32_t *index_out)
{
   simple_mtx_lock(&table->mutex);
   VkResult result = kk_query_table_add_locked(dev, table, value, index_out);
   simple_mtx_unlock(&table->mutex);

   return result;
}

static VkResult
kk_query_table_insert_locked(struct kk_device *dev,
                             struct kk_query_table *table, uint32_t index,
                             uint64_t value)
{
   VkResult result = kk_query_table_take_locked(dev, table, index);
   if (result != VK_SUCCESS)
      return result;

   uint64_t *map = kk_query_table_map(table, index);
   *map = value;

   return result;
}

VkResult
kk_query_table_insert(struct kk_device *dev, struct kk_query_table *table,
                      uint32_t index, uint64_t value)
{
   simple_mtx_lock(&table->mutex);
   VkResult result = kk_query_table_insert_locked(dev, table, index, value);
   simple_mtx_unlock(&table->mutex);

   return result;
}

static int
compar_u32(const void *_a, const void *_b)
{
   const uint32_t *a = _a, *b = _b;
   return *a - *b;
}

static void
kk_query_table_compact_free_table(struct kk_query_table *table)
{
   if (table->free_count <= 1)
      return;

   qsort(table->free_table, table->free_count, sizeof(*table->free_table),
         compar_u32);

   uint32_t j = 1;
   for (uint32_t i = 1; i < table->free_count; i++) {
      if (table->free_table[i] == table->free_table[j - 1])
         continue;

      assert(table->free_table[i] > table->free_table[j - 1]);
      table->free_table[j++] = table->free_table[i];
   }

   table->free_count = j;
}

void
kk_query_table_remove(struct kk_device *dev, struct kk_query_table *table,
                      uint32_t index)
{
   simple_mtx_lock(&table->mutex);

   uint64_t *map = kk_query_table_map(table, index);
   *map = 0u;

   assert(BITSET_TEST(table->in_use, index));

   /* There may be duplicate entries in the free table.  For most operations,
    * this is fine as we always consult kk_query_table::in_use when
    * allocating.  However, it does mean that there's nothing preventing our
    * free table from growing larger than the memory we allocated for it.  In
    * the unlikely event that we end up with more entries than we can fit in
    * the allocated space, compact the table to ensure that the new entry
    * we're about to add fits.
    */
   if (table->free_count >= table->max_alloc)
      kk_query_table_compact_free_table(table);
   assert(table->free_count < table->max_alloc);

   BITSET_CLEAR(table->in_use, index);
   table->free_table[table->free_count++] = index;

   simple_mtx_unlock(&table->mutex);
}
