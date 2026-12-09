/*
 * Copyright © 2025 LunarG, Inc
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_BO_H
#define KK_BO_H 1

#include "kosmickrisp/bridge/mtl_types.h"

#include "vulkan/vulkan_core.h"

#include <inttypes.h>
#include <stdbool.h>

struct kk_device;
struct vk_object_base;

struct kk_bo {
   mtl_heap *mtl_handle;
   mtl_buffer *map;
   uint64_t size_B;
   uint64_t gpu; // GPU address
   void *cpu;    // CPU address
   /* Memory without pages (kk_alloc_bo_pageless): a size alone. */
   bool pageless;
};

struct kk_ptr {
   void *cpu;
   uint64_t gpu;

   /* Pointer in terms of a Metal buffer and offset */
   mtl_buffer *buffer;
   uint32_t offset;
};

VkResult kk_alloc_bo(struct kk_device *dev, struct vk_object_base *log_obj,
                     uint64_t size_B, uint64_t align_B, struct kk_bo **bo_out);

/* Memory that is a heap of its own, at the start of its buffer object and
 * not a piece of a larger one (mtl_new_heap_alone). Only with the guest's
 * bridges. */
VkResult kk_alloc_bo_alone(struct kk_device *dev,
                           struct vk_object_base *log_obj, uint64_t size_B,
                           uint64_t align_B, struct kk_bo **bo_out);

/* Memory without pages (mtl_new_heap_pageless): no address, no contents.
 * Textures are made in it; a buffer bound to it has pages of its own
 * (kk_buffer.c). Only with the bridge of the Linux guest. */
VkResult kk_alloc_bo_pageless(struct kk_device *dev,
                              struct vk_object_base *log_obj, uint64_t size_B,
                              struct kk_bo **bo_out);

#if KK_REMOTE
/* Pageless private GPU memory with a device address and zero guest VA. */
VkResult kk_alloc_bo_private(struct kk_device *dev,
                             struct vk_object_base *log_obj, uint64_t size_B,
                             uint64_t align_B, struct kk_bo **bo_out);
#endif

/* What counts against the task when memory without pages is asked for,
 * every byte once. Only with the guest's bridges. */
uint64_t kk_device_memory_held(mtl_device *dev);

void kk_destroy_bo(struct kk_device *dev, struct kk_bo *bo);

VkResult kk_bo_map_placed(struct kk_device *dev, struct kk_bo *bo, void **addr);
VkResult kk_bo_unmap(struct kk_device *dev, struct kk_bo *bo, void *addr,
                     bool reserved);

void kk_bo_set_label(struct kk_bo *bo, const char *label);

#endif /* KK_BO_H */
