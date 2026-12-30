/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#include "ks_private.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

#include "drm-uapi/drm.h"
#include "pvg_drm.h"

#ifndef DRM_IOCTL_PVG_BO_INFO
#define DRM_PVG_BO_INFO          0x09
#define PVG_BO_INFO_OTHER_DEVICE (1u << 31)
struct drm_pvg_bo_info {
   __u32 handle;
   __u32 flags;
   __u32 width;
   __u32 height;
   __u32 pitch;
   __u32 pad;
   __u64 size;
   __u64 offset;
   __u64 address;
};
#define DRM_IOCTL_PVG_BO_INFO \
   DRM_IOWR(DRM_COMMAND_BASE + DRM_PVG_BO_INFO, struct drm_pvg_bo_info)
#endif

static void
ks_gem_close(int fd, uint32_t handle)
{
   if (fd < 0 || !handle)
      return;
   struct drm_gem_close close_bo = { .handle = handle };
   ks_drm_ioctl(fd, DRM_IOCTL_GEM_CLOSE, &close_bo);
}

static uint64_t
ks_send_mem_import(struct ks_ctx *ctx, uint32_t dev_id, uint32_t mem_id,
                   uint32_t region, uint32_t offset, uint32_t size,
                   uint32_t flags)
{
   struct kosm_vk_mem_import rec = {
      .hdr = KOSM_HDR(KOSM_OP_VK_MEM_IMPORT, KOSM_WORDS(struct kosm_vk_mem_import), 0),
      .dev_id = dev_id,
      .mem_id = mem_id,
      .region = region,
      .region_offset = offset,
      .size = size,
      .flags = flags,
      .pad = 0,
   };
   return ks_ring_write(ctx, &rec, sizeof(rec), true);
}

static uint64_t
ks_send_mem_release(struct ks_ctx *ctx, uint32_t dev_id, uint32_t mem_id)
{
   struct kosm_vk_mem_release rec = {
      .hdr = KOSM_HDR(KOSM_OP_VK_MEM_RELEASE, KOSM_WORDS(struct kosm_vk_mem_release), 0),
      .dev_id = dev_id,
      .mem_id = mem_id,
   };
   return ks_ring_write(ctx, &rec, sizeof(rec), false);
}

static struct ks_mem_slab *
ks_mem_slab_create_locked(struct ks_device *dev)
{
   struct ks_mem_slab *slab = calloc(1, sizeof(*slab));
   if (!slab)
      return NULL;

   void *cpu = NULL;
   uint64_t aligned = 0;
   if (ks_region_alloc(dev->ctx, KS_MEM_SLAB_SIZE, 0,
                       &slab->region_id, &slab->region_serial,
                       &cpu, &aligned) != 0) {
      free(slab);
      return NULL;
   }

   slab->mem_id = ks_alloc_id(dev->ctx);
   if (slab->mem_id == KVK_ID_NONE) {
      ks_region_free(dev->ctx, slab->region_id, slab->region_serial, cpu, aligned);
      free(slab);
      return NULL;
   }

   slab->cpu = cpu;
   slab->size = aligned;
   util_vma_heap_init(&slab->vma, KS_MEM_SLAB_VMA_BASE, slab->size);

   ks_send_mem_import(dev->ctx, dev->id, slab->mem_id, slab->region_id,
                      0, (uint32_t)slab->size, 0);

   list_addtail(&slab->link, &dev->mem_slabs);
   return slab;
}

static void
ks_mem_slab_destroy_locked(struct ks_device *dev, struct ks_mem_slab *slab)
{
   list_del(&slab->link);
   uint64_t pos = ks_send_mem_release(dev->ctx, dev->id, slab->mem_id);
   ks_wait_consumed(dev->ctx, pos);
   ks_region_free(dev->ctx, slab->region_id, slab->region_serial,
                  slab->cpu, slab->size);
   ks_free_id(dev->ctx, slab->mem_id);
   util_vma_heap_finish(&slab->vma);
   free(slab);
}

void
ks_device_memory_fini(struct ks_device *dev)
{
   mtx_lock(&dev->slab_lock);
   list_for_each_entry_safe(struct ks_mem_slab, slab, &dev->mem_slabs, link)
      ks_mem_slab_destroy_locked(dev, slab);
   mtx_unlock(&dev->slab_lock);
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_AllocateMemory(VkDevice _device,
                  const VkMemoryAllocateInfo *pAllocateInfo,
                  const VkAllocationCallbacks *pAllocator,
                  VkDeviceMemory *pMemory)
{
   KS_FROM_HANDLE(ks_device, dev, _device);

   struct ks_device_memory *mem =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*mem),
                       VK_OBJECT_TYPE_DEVICE_MEMORY);
   if (!mem)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   mem->memory_type_index = pAllocateInfo->memoryTypeIndex;
   mem->size = pAllocateInfo->allocationSize;

   uint32_t alloc_flags = 0;
   struct ks_image *dedicated_img = NULL;
   uint32_t dedicated_image = KVK_ID_NONE;
   uint32_t dedicated_buffer = KVK_ID_NONE;
   bool is_dedicated = false;
   VkExternalMemoryHandleTypeFlags export_handle_types = 0;
   const VkImportMemoryFdInfoKHR *import_fd_info = NULL;

   vk_foreach_struct_const(sType, ext, pAllocateInfo->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO: {
         const VkMemoryAllocateFlagsInfo *fi = ext;
         alloc_flags = fi->flags;
         break;
      }
      case VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO: {
         const VkMemoryDedicatedAllocateInfo *di = ext;
         if (di->image != VK_NULL_HANDLE) {
            KS_FROM_HANDLE(ks_image, img, di->image);
            dedicated_img = img;
            dedicated_image = img->id;
            is_dedicated = true;
         }
         if (di->buffer != VK_NULL_HANDLE) {
            KS_FROM_HANDLE(ks_buffer, buf, di->buffer);
            dedicated_buffer = buf->id;
            is_dedicated = true;
         }
         break;
      }
      case VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO: {
         const VkExportMemoryAllocateInfo *ei = ext;
         export_handle_types = ei->handleTypes;
         break;
      }
      case VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR: {
         const VkImportMemoryFdInfoKHR *ii = ext;
         if (ii->handleType != 0)
            import_fd_info = ii;
         break;
      }
      default:
         break;
      }
   }

   /* DMA-BUF / OPAQUE_FD import -> pvg surface BO + KOSM_REGION_SURFACE */
   if (import_fd_info) {
      if (!(import_fd_info->handleType &
            (VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT |
             VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT))) {
         vk_object_free(&dev->vk, pAllocator, mem);
         return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
      }

      struct drm_prime_handle prime = { .fd = import_fd_info->fd };
      if (ks_drm_ioctl(dev->ctx->drm_fd, DRM_IOCTL_PRIME_FD_TO_HANDLE, &prime) != 0) {
         vk_object_free(&dev->vk, pAllocator, mem);
         return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
      }

      struct drm_pvg_bo_info info = { .handle = prime.handle };
      int ret = ks_drm_ioctl(dev->ctx->drm_fd, DRM_IOCTL_PVG_BO_INFO, &info);
      if (ret != 0 || (info.flags & PVG_BO_INFO_OTHER_DEVICE) ||
          !(info.flags & PVG_BO_SURFACE)) {
         ks_gem_close(dev->ctx->drm_fd, prime.handle);
         vk_object_free(&dev->vk, pAllocator, mem);
         return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);
      }

      struct drm_pvg_bypass_region r = {
         .size = 0,
         .kind = KOSM_REGION_SURFACE,
         .flags = KOSM_REGION_IMPORTED,
         .handle = prime.handle,
      };
      if (ks_drm_ioctl(dev->ctx->drm_fd, DRM_IOCTL_PVG_BYPASS_REGION, &r) != 0 ||
          r.region == 0) {
         ks_gem_close(dev->ctx->drm_fd, prime.handle);
         vk_object_free(&dev->vk, pAllocator, mem);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }

      mem->id = ks_alloc_id(dev->ctx);
      if (mem->id == KVK_ID_NONE) {
         ks_region_free(dev->ctx, r.region, r.serial, NULL, 0);
         ks_gem_close(dev->ctx->drm_fd, prime.handle);
         vk_object_free(&dev->vk, pAllocator, mem);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }

      uint64_t surf_size = align64(r.size ? r.size : info.size, KOSM_HOST_PAGE);
      mem->is_surface = true;
      mem->gem_handle = prime.handle;
      mem->region_id = r.region;
      mem->region_serial = r.serial;
      mem->surface_map_offset = info.offset;
      mem->region_size = surf_size;
      mem->cpu = NULL;

      ks_send_mem_import(dev->ctx, dev->id, mem->id, mem->region_id,
                         0, (uint32_t)surf_size, KVK_MEM_IMPORT_SURFACE);
      p_atomic_add(&dev->pdev->heap_usage[1], surf_size);

      /* Per Vulkan spec, successful fd import transfers ownership of fd. */
      if (import_fd_info->fd >= 0)
         close(import_fd_info->fd);

      *pMemory = ks_device_memory_to_handle(mem);
      return VK_SUCCESS;
   }

   /* DMA-BUF / OPAQUE_FD export -> allocate pvg surface BO + KOSM_REGION_SURFACE */
   if (export_handle_types &
       (VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT |
        VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT)) {
      uint32_t surf_w, surf_h;
      if (dedicated_img) {
         uint32_t pitch = dedicated_img->wsi_pitch_B
                             ? dedicated_img->wsi_pitch_B
                             : ks_surface_pitch(dedicated_img->extent.width);
         surf_w = pitch / 4u;
         surf_h = dedicated_img->extent.height ? dedicated_img->extent.height : 1u;
      } else {
         surf_w = 64u;
         uint64_t rows = DIV_ROUND_UP(mem->size ? mem->size : 256ull, 256ull);
         surf_h = rows ? (uint32_t)rows : 1u;
      }

      struct drm_pvg_bo_create bo = {
         .flags = PVG_BO_SURFACE,
         .width = surf_w,
         .height = surf_h,
      };
      if (ks_drm_ioctl(dev->ctx->drm_fd, DRM_IOCTL_PVG_BO_CREATE, &bo) != 0) {
         vk_object_free(&dev->vk, pAllocator, mem);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }
      if (dedicated_img && bo.pitch && dedicated_img->wsi_pitch_B &&
          bo.pitch != dedicated_img->wsi_pitch_B) {
         fprintf(stderr, "kosm-split: WARNING WSI surface bo.pitch=%u != image pitch=%u (%ux%u)\n",
                 bo.pitch, dedicated_img->wsi_pitch_B,
                 dedicated_img->extent.width, dedicated_img->extent.height);
      }

      struct drm_pvg_bypass_region r = {
         .size = 0,
         .kind = KOSM_REGION_SURFACE,
         .flags = 0,
         .handle = bo.handle,
      };
      if (ks_drm_ioctl(dev->ctx->drm_fd, DRM_IOCTL_PVG_BYPASS_REGION, &r) != 0 ||
          r.region == 0) {
         ks_gem_close(dev->ctx->drm_fd, bo.handle);
         vk_object_free(&dev->vk, pAllocator, mem);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }

      mem->id = ks_alloc_id(dev->ctx);
      if (mem->id == KVK_ID_NONE) {
         ks_region_free(dev->ctx, r.region, r.serial, NULL, 0);
         ks_gem_close(dev->ctx->drm_fd, bo.handle);
         vk_object_free(&dev->vk, pAllocator, mem);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }

      uint64_t surf_size = align64(r.size ? r.size : bo.size, KOSM_HOST_PAGE);
      mem->is_surface = true;
      mem->gem_handle = bo.handle;
      mem->region_id = r.region;
      mem->region_serial = r.serial;
      mem->surface_map_offset = bo.offset;
      mem->region_size = surf_size;
      mem->cpu = NULL;

      ks_send_mem_import(dev->ctx, dev->id, mem->id, mem->region_id,
                         0, (uint32_t)surf_size, KVK_MEM_IMPORT_SURFACE);
      p_atomic_add(&dev->pdev->heap_usage[1], surf_size);

      *pMemory = ks_device_memory_to_handle(mem);
      return VK_SUCCESS;
   }

   if (mem->memory_type_index == 0) {
      /* Type 0: DEVICE_LOCAL host-allocated MTLHeap */
      mem->id = ks_alloc_id(dev->ctx);
      if (mem->id == KVK_ID_NONE) {
         vk_object_free(&dev->vk, pAllocator, mem);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }

      struct kvk_op_alloc_device_mem op = {
         .hdr = { .op = KVK_OP_ALLOC_DEVICE_MEM, .flags = 0, .size = sizeof(op) },
         .dev_id = dev->id,
         .mem_id = mem->id,
         .size = kosm_u64_make(mem->size),
         .memory_type_index = 0,
         .flags = alloc_flags,
         .dedicated_image = dedicated_image,
         .dedicated_buffer = dedicated_buffer,
      };
      ks_call_async(dev->ctx, &op, sizeof(op), false);
      p_atomic_add(&dev->pdev->heap_usage[0], mem->size);
      *pMemory = ks_device_memory_to_handle(mem);
      return VK_SUCCESS;
   }

   /* Type 1: HOST_VISIBLE | HOST_COHERENT | HOST_CACHED */
   uint64_t alloc_size = align64(mem->size ? mem->size : KS_MEM_SLAB_ALIGN,
                                 KS_MEM_SLAB_ALIGN);

   if (!is_dedicated && alloc_size < KS_MEM_SLAB_SIZE) {
      mtx_lock(&dev->slab_lock);

      struct ks_mem_slab *chosen = NULL;
      uint64_t addr = 0;

      list_for_each_entry(struct ks_mem_slab, slab, &dev->mem_slabs, link) {
         addr = util_vma_heap_alloc(&slab->vma, alloc_size, KS_MEM_SLAB_ALIGN);
         if (addr != 0) {
            chosen = slab;
            break;
         }
      }

      if (!chosen) {
         chosen = ks_mem_slab_create_locked(dev);
         if (chosen)
            addr = util_vma_heap_alloc(&chosen->vma, alloc_size, KS_MEM_SLAB_ALIGN);
      }

      if (!chosen || addr == 0) {
         mtx_unlock(&dev->slab_lock);
         vk_object_free(&dev->vk, pAllocator, mem);
         return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
      }

      chosen->alloc_count++;
      mtx_unlock(&dev->slab_lock);

      mem->is_slab = true;
      mem->slab = chosen;
      mem->id = chosen->mem_id;
      mem->slab_offset = addr - KS_MEM_SLAB_VMA_BASE;
      mem->cpu = chosen->cpu + mem->slab_offset;
      mem->region_size = alloc_size;
      p_atomic_add(&dev->pdev->heap_usage[1], alloc_size);

      *pMemory = ks_device_memory_to_handle(mem);
      return VK_SUCCESS;
   }

   /* Dedicated or >= 16 MiB Type 1 region */
   void *cpu = NULL;
   uint64_t aligned = 0;
   if (ks_region_alloc(dev->ctx, mem->size, 0,
                       &mem->region_id, &mem->region_serial,
                       &cpu, &aligned) != 0) {
      vk_object_free(&dev->vk, pAllocator, mem);
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }

   mem->id = ks_alloc_id(dev->ctx);
   if (mem->id == KVK_ID_NONE) {
      ks_region_free(dev->ctx, mem->region_id, mem->region_serial, cpu, aligned);
      vk_object_free(&dev->vk, pAllocator, mem);
      return vk_error(dev, VK_ERROR_OUT_OF_DEVICE_MEMORY);
   }

   mem->cpu = cpu;
   mem->region_size = aligned;

   ks_send_mem_import(dev->ctx, dev->id, mem->id, mem->region_id,
                      0, (uint32_t)aligned, 0);
   p_atomic_add(&dev->pdev->heap_usage[1], aligned);

   *pMemory = ks_device_memory_to_handle(mem);
   return VK_SUCCESS;
}

static inline void
ks_heap_usage_sub(uint64_t *slot, uint64_t delta)
{
   if (!delta)
      return;
   uint64_t cur = __atomic_load_n(slot, __ATOMIC_RELAXED);
   while (cur > 0) {
      uint64_t next = (cur > delta) ? (cur - delta) : 0;
      if (__atomic_compare_exchange_n(slot, &cur, next, true,
                                      __ATOMIC_RELAXED, __ATOMIC_RELAXED))
         return;
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_FreeMemory(VkDevice _device,
              VkDeviceMemory _memory,
              const VkAllocationCallbacks *pAllocator)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_device_memory, mem, _memory);
   if (!mem)
      return;

   if (mem->is_surface) {
      uint64_t pos = ks_send_mem_release(dev->ctx, dev->id, mem->id);
      ks_wait_consumed(dev->ctx, pos);
      if (mem->cpu && mem->region_size)
         munmap(mem->cpu, (size_t)mem->region_size);
      ks_region_free(dev->ctx, mem->region_id, mem->region_serial, NULL, 0);
      ks_gem_close(dev->ctx->drm_fd, mem->gem_handle);
      ks_free_id(dev->ctx, mem->id);
      ks_heap_usage_sub(&dev->pdev->heap_usage[1], mem->region_size);
   } else if (mem->memory_type_index == 0) {
      ks_send_destroy(dev->ctx, KVK_OP_FREE_DEVICE_MEM, dev->id, mem->id);
      ks_free_id(dev->ctx, mem->id);
      ks_heap_usage_sub(&dev->pdev->heap_usage[0], mem->size);
   } else if (mem->is_slab) {
      mtx_lock(&dev->slab_lock);
      struct ks_mem_slab *slab = mem->slab;
      util_vma_heap_free(&slab->vma, mem->slab_offset + KS_MEM_SLAB_VMA_BASE,
                         mem->region_size);
      slab->alloc_count--;
      /* Keep up to 2 empty slabs cached to avoid churn; release excess */
      if (slab->alloc_count == 0) {
         uint32_t empty_count = 0;
         list_for_each_entry(struct ks_mem_slab, s, &dev->mem_slabs, link) {
            if (s->alloc_count == 0)
               empty_count++;
         }
         if (empty_count > 2)
            ks_mem_slab_destroy_locked(dev, slab);
      }
      mtx_unlock(&dev->slab_lock);
      ks_heap_usage_sub(&dev->pdev->heap_usage[1], mem->region_size);
   } else {
      uint64_t pos = ks_send_mem_release(dev->ctx, dev->id, mem->id);
      ks_wait_consumed(dev->ctx, pos);
      ks_region_free(dev->ctx, mem->region_id, mem->region_serial,
                     mem->cpu, mem->region_size);
      ks_free_id(dev->ctx, mem->id);
      ks_heap_usage_sub(&dev->pdev->heap_usage[1], mem->region_size);
   }

   vk_object_free(&dev->vk, pAllocator, mem);
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_MapMemory(VkDevice _device,
             VkDeviceMemory _memory,
             VkDeviceSize offset,
             VkDeviceSize size,
             VkMemoryMapFlags flags,
             void **ppData)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_device_memory, mem, _memory);
   if (!mem)
      return VK_ERROR_MEMORY_MAP_FAILED;

   if (mem->is_surface && !mem->cpu && mem->region_size) {
      void *p = mmap(NULL, (size_t)mem->region_size, PROT_READ | PROT_WRITE,
                     MAP_SHARED, dev->ctx->drm_fd,
                     (off_t)mem->surface_map_offset);
      if (p == MAP_FAILED)
         return VK_ERROR_MEMORY_MAP_FAILED;
      mem->cpu = p;
   }

   if (!mem->cpu)
      return VK_ERROR_MEMORY_MAP_FAILED;

   *ppData = mem->cpu + offset;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_MapMemory2(VkDevice _device,
              const VkMemoryMapInfo *pMemoryMapInfo,
              void **ppData)
{
   return ks_MapMemory(_device, pMemoryMapInfo->memory,
                       pMemoryMapInfo->offset, pMemoryMapInfo->size,
                       pMemoryMapInfo->flags, ppData);
}

VKAPI_ATTR void VKAPI_CALL
ks_UnmapMemory(VkDevice _device, VkDeviceMemory _memory)
{
   /* Guest-local no-op: slab and dedicated regions stay mapped. */
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_UnmapMemory2(VkDevice _device, const VkMemoryUnmapInfo *pMemoryUnmapInfo)
{
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_FlushMappedMemoryRanges(VkDevice _device,
                           uint32_t memoryRangeCount,
                           const VkMappedMemoryRange *pMemoryRanges)
{
   /* Apple Silicon UMA + HOST_COHERENT: guest-local no-op. */
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_InvalidateMappedMemoryRanges(VkDevice _device,
                                uint32_t memoryRangeCount,
                                const VkMappedMemoryRange *pMemoryRanges)
{
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ks_GetDeviceMemoryCommitment(VkDevice _device,
                             VkDeviceMemory _memory,
                             VkDeviceSize *pCommittedMemoryInBytes)
{
   KS_FROM_HANDLE(ks_device_memory, mem, _memory);
   *pCommittedMemoryInBytes = mem ? mem->size : 0;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_GetMemoryFdKHR(VkDevice _device,
                  const VkMemoryGetFdInfoKHR *pGetFdInfo,
                  int *pFd)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_device_memory, mem, pGetFdInfo->memory);

   if (!mem || !mem->is_surface || !mem->gem_handle)
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   if (pGetFdInfo->handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT &&
       pGetFdInfo->handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT)
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   struct drm_prime_handle prime = {
      .handle = mem->gem_handle,
      .flags = DRM_CLOEXEC | DRM_RDWR,
      .fd = -1,
   };
   int ret = ks_drm_ioctl(dev->ctx->drm_fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime);
   if (ret != 0 || prime.fd < 0)
      return vk_error(dev, ret == -EMFILE ? VK_ERROR_TOO_MANY_OBJECTS
                                          : VK_ERROR_OUT_OF_HOST_MEMORY);

   *pFd = prime.fd;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_GetMemoryFdPropertiesKHR(VkDevice _device,
                            VkExternalMemoryHandleTypeFlagBits handleType,
                            int fd,
                            VkMemoryFdPropertiesKHR *pMemoryFdProperties)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   if (handleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT)
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   pMemoryFdProperties->memoryTypeBits = 0x2u; /* Type 1 */
   return VK_SUCCESS;
}
