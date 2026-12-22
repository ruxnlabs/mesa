/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_device_memory.h"

#include "kk_device.h"
#include "kk_entrypoints.h"
#include "kk_image.h"
#include "kk_physical_device.h"

#include "kosmickrisp/bridge/mtl_bridge.h"
#if KK_REMOTE && !defined(_WIN32)
#include "kosmickrisp/bridge/remote/kosm_sparse.h"
#endif

#include "vulkan/vulkan_metal.h"

#include "util/os_misc.h"
#include "util/u_atomic.h"
#include "util/u_memory.h"

#include <inttypes.h>
#ifndef _WIN32
#include <sys/mman.h>
#include <unistd.h>
#endif

extern void kk_host_take_next_host_mem_dealloc(void (**dealloc_out)(void *user),
                                               void **user_out);

/* Supports mtlheap only */
const VkExternalMemoryProperties kk_mtlheap_mem_props = {
   .externalMemoryFeatures = VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                             VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
   .exportFromImportedHandleTypes =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLHEAP_BIT_EXT,
   .compatibleHandleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLHEAP_BIT_EXT,
};

/* Memory goes out as a dma-buf of the kernel driver's buffer object, and
 * one comes in from it (version 3 of the interface, BO_INFO). */
const VkExternalMemoryProperties kk_dma_buf_mem_props = {
   .externalMemoryFeatures = VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                             VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
   .exportFromImportedHandleTypes =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT |
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
   .compatibleHandleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT |
                            VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
};

/* The same for an image on Kosmodrom, where it goes out only as a surface,
 * and an image is a surface only with memory of its own. */
const VkExternalMemoryProperties kk_surface_mem_props = {
   .externalMemoryFeatures = VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT |
                             VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
                             VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
   .exportFromImportedHandleTypes =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT |
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
   .compatibleHandleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT |
                            VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
};

/* A plane of a video frame: it comes in and does not go out. */
const VkExternalMemoryProperties kk_dma_buf_plane_mem_props = {
   .externalMemoryFeatures = VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT |
                             VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
   .exportFromImportedHandleTypes = 0,
   .compatibleHandleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
};

const VkExternalMemoryProperties kk_host_mem_props = {
   .externalMemoryFeatures = VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
   .exportFromImportedHandleTypes = 0,
   .compatibleHandleTypes =
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT |
      VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT,
};

#ifdef VK_USE_PLATFORM_METAL_EXT
VKAPI_ATTR VkResult VKAPI_CALL
kk_GetMemoryMetalHandlePropertiesEXT(
   VkDevice device, VkExternalMemoryHandleTypeFlagBits handleType,
   const void *pHandle,
   VkMemoryMetalHandlePropertiesEXT *pMemoryMetalHandleProperties)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   struct kk_physical_device *pdev = kk_device_physical(dev);

   switch (handleType) {
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLHEAP_BIT_EXT:
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT:
      break;
   default:
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   }
   pMemoryMetalHandleProperties->memoryTypeBits =
      BITFIELD_MASK(pdev->mem_type_count) & ~(pdev->pageless_types | pdev->sparse_types);

   return VK_SUCCESS;
}
#endif /* VK_USE_PLATFORM_METAL_EXT */

VKAPI_ATTR VkResult VKAPI_CALL
kk_GetMemoryHostPointerPropertiesEXT(
   VkDevice device, VkExternalMemoryHandleTypeFlagBits handleType,
   UNUSED const void *pHandle,
   VkMemoryHostPointerPropertiesEXT *pMemoryHostPointerProperties)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   struct kk_physical_device *pdev = kk_device_physical(dev);

   switch (handleType) {
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT:
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_MAPPED_FOREIGN_MEMORY_BIT_EXT:
      break;
   default:
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   }
   pMemoryHostPointerProperties->memoryTypeBits =
      BITFIELD_MASK(pdev->mem_type_count) & ~(pdev->pageless_types | pdev->sparse_types);

   return VK_SUCCESS;
}

#if KK_PVG
static VkResult
kk_bo_from_surface_heap(struct kk_device *dev, mtl_heap *heap,
                        struct kk_image *image, uint32_t pitch_B,
                        bool gpu_mapped, struct kk_bo **bo_out)
{
   uint64_t size_B = mtl_heap_get_size(heap);
   mtl_buffer *map = mtl_new_buffer_with_length(heap, size_B, 0u);
   struct kk_bo *bo = CALLOC_STRUCT(kk_bo);
   if (map == NULL || bo == NULL) {
      if (map)
         mtl_release(map);
      FREE(bo);
      mtl_release(heap);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   bo->mtl_handle = heap;
   bo->size_B = size_B;
   bo->map = map;
   bo->gpu = gpu_mapped ? mtl_buffer_get_gpu_address(map) : 0;
#if !KK_REMOTE
   bo->cpu = mtl_get_contents(map);
#endif
   kk_device_add_heap_to_residency_set(dev, heap);
   if (image) {
      image->scanout_pitch_B = pitch_B;
      image->planes[0].layout.linear_stride_B = pitch_B;
      image->planes[0].layout.layer_stride_B =
         (uint64_t)pitch_B * image->vk.extent.height;
      image->planes[0].layout.size_B = image->planes[0].layout.layer_stride_B;
   }
   *bo_out = bo;
   return VK_SUCCESS;
}

#ifndef _WIN32
/* Memory taken in from a dma-buf: a surface of the kernel driver, which a
 * dedicated image of a surface's form lies over, or a plain buffer object.
 * The file descriptor is the driver's on success. */
static VkResult
kk_import_dma_buf(struct kk_device *dev, int fd, struct kk_image *image,
                  struct kk_bo **bo_out)
{
#if KK_REMOTE
   if (image && image->dma_buf_plane) {
      mtl_heap *memory = mtl_new_heap_from_dma_buf_memory(dev->mtl_handle, fd);
      if (memory == NULL)
         return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                          "the dma-buf is not one of this device");
      VkResult result =
         kk_bo_from_surface_heap(dev, memory, NULL, 0, true, bo_out);
      if (result != VK_SUCCESS)
         return result;
      if (!(*bo_out)->gpu) {
         kk_destroy_bo(dev, *bo_out);
         *bo_out = NULL;
         return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                          "the host refused the dma-buf's memory");
      }
      close(fd);
      return VK_SUCCESS;
   }
#endif

   bool surface = false;
   uint32_t width = 0, height = 0;
   mtl_heap *heap =
      mtl_new_heap_from_dma_buf(dev->mtl_handle, fd, &surface, &width, &height);
   if (heap == NULL)
      return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "the dma-buf is not one of this device");
   /* The surface may be wider than the image, to the pitch the image says. */
   if (surface && image && (!image->scanout ||
                            image->vk.extent.width > width ||
                            kk_surface_pitch(image->vk.extent.width) !=
                               width * 4 ||
                            image->vk.extent.height != height)) {
      mtl_release(heap);
      return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "a surface of %ux%u for an image of %ux%u, or not of "
                       "a surface's form",
                       width, height, image->vk.extent.width,
                       image->vk.extent.height);
   }

   VkResult result = kk_bo_from_surface_heap(
      dev, heap, surface ? image : NULL, width * 4, !surface, bo_out);
   if (result != VK_SUCCESS)
      return result;
   close(fd);
   return VK_SUCCESS;
}
#else
VkResult
kk_device_memory_import_surface_token(struct kk_device *dev, uint64_t token,
                                      struct kk_image *image,
                                      const VkAllocationCallbacks *alloc,
                                      VkDeviceMemory *memory_out)
{
   uint32_t width = 0, height = 0, pitch_B = 0;
   mtl_heap *heap = mtl_new_heap_from_surface_token(dev->mtl_handle, token,
                                                    &width, &height, &pitch_B);
   if (heap == NULL)
      return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "surface token %#llx import failed",
                       (unsigned long long)token);
   if (image && (!image->scanout || image->vk.extent.width > width ||
                 pitch_B < image->vk.extent.width * 4 ||
                 image->vk.extent.height != height)) {
      mtl_release(heap);
      return vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                       "surface %ux%u (pitch %u) incompatible with image %ux%u",
                       width, height, pitch_B, image->vk.extent.width,
                       image->vk.extent.height);
   }

   VkMemoryDedicatedAllocateInfo dedicated = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
      .image = kk_image_to_handle(image),
   };
   VkMemoryAllocateInfo alloc_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = &dedicated,
      .allocationSize = mtl_heap_get_size(heap),
      .memoryTypeIndex = 0,
   };
   struct kk_device_memory *mem =
      vk_device_memory_create(&dev->vk, &alloc_info, alloc, sizeof(*mem));
   if (!mem) {
      mtl_release(heap);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   VkResult result =
      kk_bo_from_surface_heap(dev, heap, image, pitch_B, false, &mem->bo);
   if (result != VK_SUCCESS) {
      vk_device_memory_destroy(&dev->vk, alloc, &mem->vk);
      return result;
   }
   *memory_out = kk_device_memory_to_handle(mem);
   return VK_SUCCESS;
}
#endif

/* A swapchain image the display shows: its memory is a surface of the kernel
 * driver, which the window system exports and the display flips to. */
static VkResult
kk_alloc_surface_bo(struct kk_device *dev, struct kk_image *image,
                    struct kk_bo **bo_out)
{
   uint32_t width = image->vk.extent.width, height = image->vk.extent.height;
   uint32_t pitch_B = 0;

   if (image->plane_count != 1 || image->vk.mip_levels != 1 ||
       image->vk.array_layers != 1 || image->vk.samples != 1)
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "a scanout image is one plane, level and layer");

   /* As wide as kk_surface_pitch says; the texture over it is the whole
    * surface, and the image uses its left part. */
   mtl_heap *heap = mtl_new_heap_surface(dev->mtl_handle,
                                         kk_surface_pitch(width) / 4, height,
                                         &pitch_B);
   if (heap == NULL)
      return vk_errorf(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY,
                       "no surface of %ux%u", width, height);

   return kk_bo_from_surface_heap(dev, heap, image, pitch_B, false, bo_out);
}
#endif

VKAPI_ATTR VkResult VKAPI_CALL
kk_AllocateMemory(VkDevice device, const VkMemoryAllocateInfo *pAllocateInfo,
                  const VkAllocationCallbacks *pAllocator, VkDeviceMemory *pMem)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   struct kk_device_memory *mem;
   VkResult result = VK_SUCCESS;
   const VkImportMemoryMetalHandleInfoEXT *metal_info = vk_find_struct_const(
      pAllocateInfo->pNext, IMPORT_MEMORY_METAL_HANDLE_INFO_EXT);
   const VkImportMemoryHostPointerInfoEXT *host_info = vk_find_struct_const(
      pAllocateInfo->pNext, IMPORT_MEMORY_HOST_POINTER_INFO_EXT);

   void (*host_dealloc)(void *user) = NULL;
   void *host_dealloc_user = NULL;
   kk_host_take_next_host_mem_dealloc(&host_dealloc, &host_dealloc_user);

   uint64_t alignment = 4096;
   os_get_page_size(&alignment);

   const uint64_t aligned_size =
      align64(pAllocateInfo->allocationSize, alignment);

   mem = vk_device_memory_create(&dev->vk, pAllocateInfo, pAllocator,
                                 sizeof(*mem));
   if (!mem)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

#if KK_REMOTE && !defined(_WIN32)
   if (kk_device_physical(dev)->sparse_types &
       BITFIELD_BIT(pAllocateInfo->memoryTypeIndex)) {
      if (mem->vk.import_handle_type || mem->vk.export_handle_types ||
          (metal_info && metal_info->handleType)) {
         result = vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
         goto fail_alloc;
      }
      mem->sparse_token = kosm_sparse_alloc(dev->mtl_handle, mem->vk.size);
      if (!mem->sparse_token) {
         result = vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
         goto fail_alloc;
      }
      *pMem = kk_device_memory_to_handle(mem);
      return VK_SUCCESS;
   }
#endif

   bool import_metal = metal_info && metal_info->handleType;
   bool import_host = host_info && host_info->handleType;

#if KK_PVG
   const VkMemoryDedicatedAllocateInfo *dedicated = vk_find_struct_const(
      pAllocateInfo->pNext, MEMORY_DEDICATED_ALLOCATE_INFO);
#ifndef _WIN32
   const VkImportMemoryFdInfoKHR *fd_info =
      vk_find_struct_const(pAllocateInfo->pNext, IMPORT_MEMORY_FD_INFO_KHR);
   if (fd_info && fd_info->handleType) {
      struct kk_image *image = NULL;
      if (dedicated && dedicated->image != VK_NULL_HANDLE)
         image = kk_image_from_handle(dedicated->image);
      result = kk_import_dma_buf(dev, fd_info->fd, image, &mem->bo);
      if (result != VK_SUCCESS)
         goto fail_alloc;
      *pMem = kk_device_memory_to_handle(mem);
      return VK_SUCCESS;
   }
#endif
   if (dedicated && dedicated->image != VK_NULL_HANDLE) {
      VK_FROM_HANDLE(kk_image, image, dedicated->image);
      if (image->scanout) {
         result = kk_alloc_surface_bo(dev, image, &mem->bo);
         if (result != VK_SUCCESS)
            goto fail_alloc;
         *pMem = kk_device_memory_to_handle(mem);
         return VK_SUCCESS;
      }
      /* It would be ordinary memory, which has no dma-buf: said here, not
       * when the file is asked for (kk_dma_buf_plane_mem_props). */
      if (image->dma_buf_plane && mem->vk.export_handle_types) {
         result = vk_errorf(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE,
                            "a plane of a video frame does not go out");
         goto fail_alloc;
      }
   }
#endif

   if (import_metal || import_host) {
      mem->bo = CALLOC_STRUCT(kk_bo);
      if (!mem->bo) {
         result = vk_errorf(&dev->vk.base, VK_ERROR_OUT_OF_DEVICE_MEMORY, "%m");
         goto fail_alloc;
      }

      if (import_metal) {
         if (metal_info->handleType ==
             VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLHEAP_BIT_EXT) {
            mem->bo->mtl_handle = mtl_retain(metal_info->handle);
            mem->bo->map =
               mtl_new_buffer_with_length(mem->bo->mtl_handle, mem->vk.size, 0u);
            mem->bo->size_B = mtl_heap_get_size(mem->bo->mtl_handle);
            kk_device_add_heap_to_residency_set(dev, mem->bo->mtl_handle);
         } else if (metal_info->handleType ==
                    VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT) {
            if (!metal_info->handle) {
               FREE(mem->bo);
               mem->bo = NULL;
               result = vk_errorf(&dev->vk.base,
                                  VK_ERROR_INVALID_EXTERNAL_HANDLE,
                                  "null MTLBuffer handle");
               goto fail_alloc;
            }
            mem->bo->map = mtl_retain(metal_info->handle);
            mem->bo->size_B = mtl_buffer_get_length(mem->bo->map);
            kk_device_add_buffer_to_residency_set(dev, mem->bo->map);
         } else {
            FREE(mem->bo);
            mem->bo = NULL;
            result = vk_error(&dev->vk.base, VK_ERROR_INVALID_EXTERNAL_HANDLE);
            goto fail_alloc;
         }
      } else if (import_host) {
         /* We can't create a heap from a host pointer. The imported memory will
          * only be usable for buffers and linear images */
#if KK_METAL
         mem->bo->map = mtl_new_buffer_with_bytes_no_copy_dealloc(
            dev->mtl_handle, host_info->pHostPointer, mem->vk.size,
            host_dealloc, host_dealloc_user);
#else
         (void)host_dealloc;
         (void)host_dealloc_user;
         mem->bo->map = mtl_new_buffer_with_bytes_no_copy(
            dev->mtl_handle, host_info->pHostPointer, mem->vk.size);
#endif
         if (!mem->bo->map) {
            /* The PVG bridge makes none: an error, not a read of no
             * buffer. */
            FREE(mem->bo);
            mem->bo = NULL;
            result = vk_errorf(&dev->vk.base,
                               VK_ERROR_INVALID_EXTERNAL_HANDLE,
                               "no buffer over a host pointer");
            goto fail_alloc;
         }
         mem->bo->size_B = mtl_buffer_get_length(mem->bo->map);
         kk_device_add_buffer_to_residency_set(dev, mem->bo->map);
      }

      mem->bo->gpu = mtl_buffer_get_gpu_address(mem->bo->map);
      mem->bo->cpu = mtl_get_contents(mem->bo->map);
   } else {
#if KK_PVG
      /* Of the type without pages: a size for textures to be made in. With
       * the PVG bridge, memory that is to leave as a dma-buf has pages
       * whatever its type: Mesa's window system code asks for 4 KiB of the
       * first type, to be exported, to learn whether dma-bufs take sync
       * files, and the first type is the one without pages. */
      if ((kk_device_physical(dev)->pageless_types &
           BITFIELD_BIT(pAllocateInfo->memoryTypeIndex))
#if !KK_REMOTE
          && mem->vk.export_handle_types == 0
#endif
      )
         result = kk_alloc_bo_pageless(dev, &dev->vk.base, aligned_size,
                                       &mem->bo);
      else
#endif
      result =
         kk_alloc_bo(dev, &dev->vk.base, aligned_size, alignment, &mem->bo);
      if (result != VK_SUCCESS)
         goto fail_alloc;
   }

   *pMem = kk_device_memory_to_handle(mem);

   return VK_SUCCESS;

fail_alloc:
   vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
   return result;
}

VKAPI_ATTR void VKAPI_CALL
kk_FreeMemory(VkDevice device, VkDeviceMemory _mem,
              const VkAllocationCallbacks *pAllocator)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VK_FROM_HANDLE(kk_device_memory, mem, _mem);

   if (!mem)
      return;

   /* According to spec, memory is implicitly unmapped upon free */
   if (mem->map)
      kk_bo_unmap(dev, mem->bo, mem->map, false);

#if KK_REMOTE && !defined(_WIN32)
   if (mem->sparse_token)
      kosm_sparse_free(dev->mtl_handle, mem->sparse_token, mem->vk.size);
   else
#endif
      kk_destroy_bo(dev, mem->bo);

   vk_device_memory_destroy(&dev->vk, pAllocator, &mem->vk);
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_MapMemory2KHR(VkDevice device, const VkMemoryMapInfoKHR *pMemoryMapInfo,
                 void **ppData)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VK_FROM_HANDLE(kk_device_memory, mem, pMemoryMapInfo->memory);
   VkResult result = VK_SUCCESS;

   if (mem == NULL) {
      *ppData = NULL;
      return VK_SUCCESS;
   }

#if KK_PVG
   /* Memory without pages is of a type that is not host-visible. */
   if (mem->sparse_token || (kk_device_physical(dev)->pageless_types &
                             BITFIELD_BIT(mem->vk.memory_type_index)))
      return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED,
                       "memory of a type that cannot be mapped");
#endif

   const VkDeviceSize offset = pMemoryMapInfo->offset;
   const VkDeviceSize size = vk_device_memory_range(
      &mem->vk, pMemoryMapInfo->offset, pMemoryMapInfo->size);

   void *fixed_addr = NULL;
   if (pMemoryMapInfo->flags & VK_MEMORY_MAP_PLACED_BIT_EXT) {
      const VkMemoryMapPlacedInfoEXT *placed_info = vk_find_struct_const(
         pMemoryMapInfo->pNext, MEMORY_MAP_PLACED_INFO_EXT);
      fixed_addr = placed_info->pPlacedAddress;
   }

   /* From the Vulkan spec version 1.0.32 docs for MapMemory:
    *
    *  * If size is not equal to VK_WHOLE_SIZE, size must be greater than 0
    *    assert(size != 0);
    *  * If size is not equal to VK_WHOLE_SIZE, size must be less than or
    *    equal to the size of the memory minus offset
    */
   assert(size > 0);
   assert(offset + size <= mem->bo->size_B);

   if (size != (size_t)size) {
      return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED,
                       "requested size 0x%" PRIx64 " does not fit in %u bits",
                       size, (unsigned)(sizeof(size_t) * 8));
   }

   /* From the Vulkan 1.2.194 spec:
    *
    *    "memory must not be currently host mapped"
    */
   if (mem->map != NULL) {
      return vk_errorf(dev, VK_ERROR_MEMORY_MAP_FAILED,
                       "Memory object already mapped.");
   }

   void *mapped_addr = fixed_addr;
   result = kk_bo_map_placed(dev, mem->bo, &mapped_addr);
   if (result != VK_SUCCESS)
      return result;

   assert(!fixed_addr || mapped_addr == fixed_addr);
   mem->map = mapped_addr;
   *ppData = mem->map + offset;

   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_UnmapMemory2KHR(VkDevice device,
                   const VkMemoryUnmapInfoKHR *pMemoryUnmapInfo)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VK_FROM_HANDLE(kk_device_memory, mem, pMemoryUnmapInfo->memory);
   VkResult result = VK_SUCCESS;

   if (mem == NULL)
      return result;

   bool reserved = pMemoryUnmapInfo->flags & VK_MEMORY_UNMAP_RESERVE_BIT_EXT;

   result = kk_bo_unmap(dev, mem->bo, mem->map, reserved);
   if (result != VK_SUCCESS)
      return result;

   /* According to spec, memory is not unmapped on failure, so we only clear to
    * NULL on success */
   mem->map = NULL;

   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_FlushMappedMemoryRanges(VkDevice device, uint32_t memoryRangeCount,
                           const VkMappedMemoryRange *pMemoryRanges)
{
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_InvalidateMappedMemoryRanges(VkDevice device, uint32_t memoryRangeCount,
                                const VkMappedMemoryRange *pMemoryRanges)
{
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
kk_GetDeviceMemoryCommitment(VkDevice device, VkDeviceMemory _mem,
                             VkDeviceSize *pCommittedMemoryInBytes)
{
   VK_FROM_HANDLE(kk_device_memory, mem, _mem);

   *pCommittedMemoryInBytes = mem->bo ? mem->bo->size_B : mem->vk.size;
}

#ifdef VK_USE_PLATFORM_METAL_EXT
VKAPI_ATTR VkResult VKAPI_CALL
kk_GetMemoryMetalHandleEXT(
   VkDevice device, const VkMemoryGetMetalHandleInfoEXT *pGetMetalHandleInfo,
   void **pHandle)
{
   VK_FROM_HANDLE(kk_device_memory, mem, pGetMetalHandleInfo->memory);

   /* From the Vulkan spec of vkGetMemoryMetalHandleEXT:
    *
    *    "Unless the app retains the handle object returned by the call,
    *     the lifespan will be the same as the associated VkDeviceMemory"
    */
   switch (pGetMetalHandleInfo->handleType) {
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLHEAP_BIT_EXT:
      /* In some cases, such as host pointer imports, we don't have a MTLHeap */
      if (!mem->bo || !mem->bo->mtl_handle)
         return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
      *pHandle = mem->bo->mtl_handle;
      return VK_SUCCESS;
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT:
      if (!mem->bo || !mem->bo->map)
         return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
      *pHandle = mem->bo->map;
      return VK_SUCCESS;
   default:
      return vk_error(device, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   }
}
#endif /* VK_USE_PLATFORM_METAL_EXT */

#if KK_PVG && !defined(_WIN32)
VKAPI_ATTR VkResult VKAPI_CALL
kk_GetMemoryFdKHR(VkDevice device, const VkMemoryGetFdInfoKHR *pGetFdInfo,
                  int *pFD)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VK_FROM_HANDLE(kk_device_memory, mem, pGetFdInfo->memory);

   switch (pGetFdInfo->handleType) {
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT:
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT:
      break;
   default:
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   }

   /* Memory taken in from a host pointer has no heap. */
   if (!mem->bo || !mem->bo->mtl_handle)
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   int fd = mtl_heap_export_dma_buf(mem->bo->mtl_handle);
   if (fd < 0)
      return vk_errorf(dev, VK_ERROR_TOO_MANY_OBJECTS, "no dma-buf: %m");

   *pFD = fd;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_GetMemoryFdPropertiesKHR(VkDevice device,
                            VkExternalMemoryHandleTypeFlagBits handleType,
                            int fd,
                            VkMemoryFdPropertiesKHR *pMemoryFdProperties)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   struct kk_physical_device *pdev = kk_device_physical(dev);

   switch (handleType) {
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT:
   case VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT:
      break;
   default:
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
   }
   /* The memory type with pages is host-visible device memory, as every
    * buffer object of the kernel driver is. */
   pMemoryFdProperties->memoryTypeBits =
      BITFIELD_MASK(pdev->mem_type_count) & ~(pdev->pageless_types | pdev->sparse_types);
   return VK_SUCCESS;
}
#endif

VKAPI_ATTR uint64_t VKAPI_CALL
kk_GetDeviceMemoryOpaqueCaptureAddress(
   UNUSED VkDevice device, const VkDeviceMemoryOpaqueCaptureAddressInfo *pInfo)
{
   VK_FROM_HANDLE(kk_device_memory, mem, pInfo->memory);

   return mem->bo ? mem->bo->gpu : 0;
}

void
kk_device_memory_set_label(struct kk_device_memory *dev_mem, const char *label)
{
   if (dev_mem->bo)
      kk_bo_set_label(dev_mem->bo, label);
}
