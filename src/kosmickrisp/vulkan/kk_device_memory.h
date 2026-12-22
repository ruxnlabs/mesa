/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_MEMORY_H
#define KK_MEMORY_H 1

#include "kk_private.h"

#include "kk_bo.h"

#include "vk_device_memory.h"

#include "util/list.h"

struct kk_device_memory {
   struct vk_device_memory vk;
   struct kk_bo *bo;
   void *map;
   uint64_t sparse_token; /* nonzero for a placement heap allocation */
};

VK_DEFINE_NONDISP_HANDLE_CASTS(kk_device_memory, vk.base, VkDeviceMemory,
                               VK_OBJECT_TYPE_DEVICE_MEMORY)

extern const VkExternalMemoryProperties kk_mtlheap_mem_props;
extern const VkExternalMemoryProperties kk_host_mem_props;
/* With the bridge for the Linux guest: memory goes out as a dma-buf. */
extern const VkExternalMemoryProperties kk_dma_buf_mem_props;
extern const VkExternalMemoryProperties kk_dma_buf_plane_mem_props;
extern const VkExternalMemoryProperties kk_surface_mem_props;

void kk_device_memory_set_label(struct kk_device_memory *dev_mem,
                                const char *label);

#if KK_PVG && defined(_WIN32)
struct kk_image;
VkResult kk_device_memory_import_surface_token(
   struct kk_device *dev, uint64_t token, struct kk_image *image,
   const VkAllocationCallbacks *alloc, VkDeviceMemory *memory_out);
#endif

#endif // KK_MEMORY_H
