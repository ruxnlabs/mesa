/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_DESCRIPTOR_SET
#define KK_DESCRIPTOR_SET 1

#include "kk_private.h"

#include "kk_descriptor_types.h"
#include "kk_device.h"

#include "vk_descriptor_update_template.h"
#include "vk_object.h"

#include "util/list.h"
#include "util/simple_mtx.h"
#include "util/u_dynarray.h"
#include "util/vma.h"

#if KK_PVG && !KK_REMOTE
#define KK_PVG_TRACKING 1
#else
#define KK_PVG_TRACKING 0
#endif

#define KK_DESC_SET_SLAB_SIZE (64u * 1024u)
#define KK_DESC_SET_FREE_MAX  1024u

enum kk_desc_set_alloc_kind {
   KK_DESC_SET_ALLOC_HEAP = 0,
   KK_DESC_SET_ALLOC_SLAB = 1,
   KK_DESC_SET_ALLOC_FREELIST = 2,
};

struct kk_desc_set_slab {
   struct list_head link;
   uint32_t capacity;
   uint32_t used;
   /* 8-byte aligned payload follows */
};

struct kk_descriptor_set_layout;
struct kk_bo;

struct kk_descriptor_pool {
   struct vk_object_base base;

   struct list_head sets;

   struct kk_bo *bo;
   struct util_vma_heap heap;

   bool can_free;
   bool use_bump;
   uint32_t max_sets;
   uint64_t bump_offset;
   struct list_head set_slabs;
   struct kk_desc_set_slab *cur_slab;
   uint64_t slab_bytes;
   struct list_head free_set_objs;
   uint32_t free_set_obj_count;
};

VK_DEFINE_NONDISP_HANDLE_CASTS(kk_descriptor_pool, base, VkDescriptorPool,
                               VK_OBJECT_TYPE_DESCRIPTOR_POOL)

void kk_descriptor_pool_set_label(struct kk_descriptor_pool *pool,
                                  const char *label);

struct kk_descriptor_set {
   struct vk_object_base base;

   /* Link in kk_descriptor_pool::sets */
   struct list_head link;

   struct kk_descriptor_set_layout *layout;
   void *mapped_ptr;
   uint64_t addr;
   uint32_t size;
   uint8_t alloc_kind;

#if KK_PVG_TRACKING
   simple_mtx_t pvg_lock;
   bool pvg_use_all;
   bool pvg_tex_dirty;
   uint32_t pvg_gen;
   uint32_t pvg_tex_slot_count;
   uint32_t pvg_tex_max_used;
   uint32_t *pvg_tex_slots;
   struct util_dynarray pvg_unique_ids; /* deduplicated uint32_t PVG ids */
   struct util_dynarray pvg_rw_unique_ids; /* deduplicated writable PVG ids */
#endif

   struct kk_buffer_address dynamic_buffers[];
};

VK_DEFINE_NONDISP_HANDLE_CASTS(kk_descriptor_set, base, VkDescriptorSet,
                               VK_OBJECT_TYPE_DESCRIPTOR_SET)

static inline struct kk_buffer_address
kk_descriptor_set_addr(const struct kk_descriptor_set *set)
{
   return (struct kk_buffer_address){
      .base_addr = set->addr,
      .size = set->size,
   };
}

#define KK_PUSH_MAX_PVG_IDS 64u

struct kk_push_descriptor_set {
   uint8_t data[KK_PUSH_DESCRIPTOR_SET_SIZE];
   struct kk_descriptor_set_layout *layout;
#if KK_PVG_TRACKING
   uint32_t pvg_ids[KK_PUSH_MAX_PVG_IDS];
   uint32_t pvg_id_count;
   uint32_t pvg_rw_ids[KK_PUSH_MAX_PVG_IDS];
   uint32_t pvg_rw_id_count;
   bool pvg_use_all;
#endif
};

#if KK_PVG_TRACKING
void kk_descriptor_set_emit_pvg_uses(struct kk_descriptor_set *set,
                                     void *encoder, uint8_t stages);
#endif

void kk_push_descriptor_set_update(struct kk_push_descriptor_set *push_set,
                                   uint32_t write_count,
                                   const VkWriteDescriptorSet *writes);

void kk_push_descriptor_set_update_template(
   struct kk_push_descriptor_set *push_set,
   struct kk_descriptor_set_layout *layout,
   const struct vk_descriptor_update_template *template, const void *data);

#endif
