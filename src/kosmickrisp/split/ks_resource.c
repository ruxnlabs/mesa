/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#include "ks_private.h"

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* ------------------------------------------------------------------------
 * Buffers & Buffer Views
 * ------------------------------------------------------------------------ */

VKAPI_ATTR VkResult VKAPI_CALL
ks_CreateBuffer(VkDevice _device,
                const VkBufferCreateInfo *pCreateInfo,
                const VkAllocationCallbacks *pAllocator,
                VkBuffer *pBuffer)
{
   KS_FROM_HANDLE(ks_device, dev, _device);

   struct ks_buffer *buf =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*buf), VK_OBJECT_TYPE_BUFFER);
   if (!buf)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   buf->id = ks_alloc_id(dev->ctx);
   if (buf->id == KVK_ID_NONE) {
      vk_object_free(&dev->vk, pAllocator, buf);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   VkBufferUsageFlags usage = pCreateInfo->usage;
   vk_foreach_struct_const(sType, ext, pCreateInfo->pNext) {
      if (sType == VK_STRUCTURE_TYPE_BUFFER_USAGE_FLAGS_2_CREATE_INFO) {
         const VkBufferUsageFlags2CreateInfo *u2 = ext;
         usage |= (VkBufferUsageFlags)(u2->usage & 0xffffffffu);
      }
   }

   buf->size = pCreateInfo->size;
   buf->usage = usage;
   buf->flags = pCreateInfo->flags;

   struct kvk_op_create_buffer op = {
      .hdr = { .op = KVK_OP_CREATE_BUFFER, .flags = 0, .size = sizeof(op) },
      .dev_id = dev->id,
      .buf_id = buf->id,
      .flags = pCreateInfo->flags,
      .usage = usage,
      .size = kosm_u64_make(pCreateInfo->size),
      .sharing_mode = pCreateInfo->sharingMode,
      .pad = 0,
   };
   ks_call_async(dev->ctx, &op, sizeof(op), false);

   *pBuffer = ks_buffer_to_handle(buf);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ks_DestroyBuffer(VkDevice _device,
                 VkBuffer _buffer,
                 const VkAllocationCallbacks *pAllocator)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_buffer, buf, _buffer);
   if (!buf)
      return;

   ks_send_destroy(dev->ctx, KVK_OP_DESTROY_BUFFER, dev->id, buf->id);
   ks_free_id(dev->ctx, buf->id);
   vk_object_free(&dev->vk, pAllocator, buf);
}

static void
ks_fill_buffer_mem_reqs(struct ks_device *dev, uint64_t size,
                        VkBufferCreateFlags flags,
                        VkMemoryRequirements *reqs)
{
   uint64_t align_val = (flags & VK_BUFFER_CREATE_SPARSE_BINDING_BIT)
                           ? 65536ull
                           : (uint64_t)dev->pdev->buffer_align;
   reqs->size = align64(size ? size : 1, align_val);
   reqs->alignment = align_val;
   reqs->memoryTypeBits = 0x3u; /* Type 0 (DEVICE_LOCAL) and Type 1 (HOST_VISIBLE) */
}

VKAPI_ATTR void VKAPI_CALL
ks_GetBufferMemoryRequirements(VkDevice _device,
                               VkBuffer _buffer,
                               VkMemoryRequirements *pMemoryRequirements)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_buffer, buf, _buffer);
   ks_fill_buffer_mem_reqs(dev, buf->size, buf->flags, pMemoryRequirements);
}

VKAPI_ATTR void VKAPI_CALL
ks_GetBufferMemoryRequirements2(VkDevice _device,
                                const VkBufferMemoryRequirementsInfo2 *pInfo,
                                VkMemoryRequirements2 *pMemoryRequirements)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_buffer, buf, pInfo->buffer);
   ks_fill_buffer_mem_reqs(dev, buf->size, buf->flags,
                           &pMemoryRequirements->memoryRequirements);

   vk_foreach_struct(sType, ext, pMemoryRequirements->pNext) {
      if (sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS) {
         VkMemoryDedicatedRequirements *dr = ext;
         dr->prefersDedicatedAllocation = VK_FALSE;
         dr->requiresDedicatedAllocation = VK_FALSE;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_GetDeviceBufferMemoryRequirements(VkDevice _device,
                                     const VkDeviceBufferMemoryRequirements *pInfo,
                                     VkMemoryRequirements2 *pMemoryRequirements)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   ks_fill_buffer_mem_reqs(dev, pInfo->pCreateInfo->size,
                           pInfo->pCreateInfo->flags,
                           &pMemoryRequirements->memoryRequirements);

   vk_foreach_struct(sType, ext, pMemoryRequirements->pNext) {
      if (sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS) {
         VkMemoryDedicatedRequirements *dr = ext;
         dr->prefersDedicatedAllocation = VK_FALSE;
         dr->requiresDedicatedAllocation = VK_FALSE;
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_BindBufferMemory(VkDevice _device,
                    VkBuffer _buffer,
                    VkDeviceMemory _memory,
                    VkDeviceSize memoryOffset)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_buffer, buf, _buffer);
   KS_FROM_HANDLE(ks_device_memory, mem, _memory);

   KS_STORE_REL(&buf->bda, 0);
   uint64_t wire_offset = mem->slab_offset + memoryOffset;
   struct kvk_op_bind_mem op = {
      .hdr = { .op = KVK_OP_BIND_BUFFER_MEM, .flags = 0, .size = sizeof(op) },
      .dev_id = dev->id,
      .obj_id = buf->id,
      .mem_id = mem->id,
      .pad = 0,
      .offset = kosm_u64_make(wire_offset),
   };
   ks_call_async(dev->ctx, &op, sizeof(op), false);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_BindBufferMemory2(VkDevice _device,
                     uint32_t bindInfoCount,
                     const VkBindBufferMemoryInfo *pBindInfos)
{
   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VkResult res = ks_BindBufferMemory(_device, pBindInfos[i].buffer,
                                         pBindInfos[i].memory,
                                         pBindInfos[i].memoryOffset);
      if (res != VK_SUCCESS)
         return res;
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkDeviceAddress VKAPI_CALL
ks_GetBufferDeviceAddress(VkDevice _device,
                          const VkBufferDeviceAddressInfo *pInfo)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_buffer, buf, pInfo->buffer);

   uint64_t cached = KS_LOAD_ACQ(&buf->bda);
   if (cached != 0)
      return cached;

   struct kvk_op_get_bda op = {
      .hdr = { .op = KVK_OP_GET_BUFFER_DEVICE_ADDR, .flags = 0, .size = sizeof(op) },
      .dev_id = dev->id,
      .buf_id = buf->id,
   };
   struct kvk_reply_u64 reply = {0};
   VkResult res = ks_call_sync(dev->ctx, &op, sizeof(op),
                               &reply, sizeof(reply), NULL);
   if (res != VK_SUCCESS)
      return 0;
   uint64_t bda = kosm_u64_get(reply.value);
   if (bda != 0)
      KS_STORE_REL(&buf->bda, bda);
   return bda;
}

VKAPI_ATTR uint64_t VKAPI_CALL
ks_GetBufferOpaqueCaptureAddress(VkDevice _device,
                                 const VkBufferDeviceAddressInfo *pInfo)
{
   return ks_GetBufferDeviceAddress(_device, pInfo);
}

VKAPI_ATTR uint64_t VKAPI_CALL
ks_GetDeviceMemoryOpaqueCaptureAddress(
   VkDevice _device,
   const VkDeviceMemoryOpaqueCaptureAddressInfo *pInfo)
{
   return 0;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_CreateBufferView(VkDevice _device,
                    const VkBufferViewCreateInfo *pCreateInfo,
                    const VkAllocationCallbacks *pAllocator,
                    VkBufferView *pView)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_buffer, buf, pCreateInfo->buffer);

   struct ks_buffer_view *view =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*view),
                       VK_OBJECT_TYPE_BUFFER_VIEW);
   if (!view)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   view->id = ks_alloc_id(dev->ctx);
   if (view->id == KVK_ID_NONE) {
      vk_object_free(&dev->vk, pAllocator, view);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   struct kvk_op_create_buffer_view op = {
      .hdr = { .op = KVK_OP_CREATE_BUFFER_VIEW, .flags = 0, .size = sizeof(op) },
      .dev_id = dev->id,
      .view_id = view->id,
      .buf_id = buf->id,
      .flags = pCreateInfo->flags,
      .format = pCreateInfo->format,
      .pad = 0,
      .offset = kosm_u64_make(pCreateInfo->offset),
      .range = kosm_u64_make(pCreateInfo->range),
   };
   ks_call_async(dev->ctx, &op, sizeof(op), false);

   *pView = ks_buffer_view_to_handle(view);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ks_DestroyBufferView(VkDevice _device,
                     VkBufferView _view,
                     const VkAllocationCallbacks *pAllocator)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_buffer_view, view, _view);
   if (!view)
      return;

   ks_send_destroy(dev->ctx, KVK_OP_DESTROY_BUFFER_VIEW, dev->id, view->id);
   ks_free_id(dev->ctx, view->id);
   vk_object_free(&dev->vk, pAllocator, view);
}

/* ------------------------------------------------------------------------
 * Images & Image Views
 * ------------------------------------------------------------------------ */

VKAPI_ATTR VkResult VKAPI_CALL
ks_CreateImage(VkDevice _device,
               const VkImageCreateInfo *pCreateInfo,
               const VkAllocationCallbacks *pAllocator,
               VkImage *pImage)
{
   KS_FROM_HANDLE(ks_device, dev, _device);

   struct ks_image *img =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*img), VK_OBJECT_TYPE_IMAGE);
   if (!img)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   img->id = ks_alloc_id(dev->ctx);
   if (img->id == KVK_ID_NONE) {
      vk_object_free(&dev->vk, pAllocator, img);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   bool is_wsi_surface =
      (pCreateInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT);
   uint32_t explicit_pitch = 0;
   VkImageUsageFlags usage = pCreateInfo->usage;
   uint32_t ext_flags = 0;
   uint32_t stencil_usage = 0;
   const VkImageFormatListCreateInfo *fmt_list = NULL;

   vk_foreach_struct_const(sType, ext, pCreateInfo->pNext) {
      switch ((uint32_t)sType) {
      case VK_STRUCTURE_TYPE_IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR: {
         const VkImageUsageFlags2CreateInfoKHR *u2 = ext;
         usage = (VkImageUsageFlags)(u2->usage & 0xffffffffu);
         break;
      }
      case VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO: {
         const VkImageStencilUsageCreateInfo *su = ext;
         ext_flags |= KVK_IMG_FLAG_HAS_STENCIL_USAGE;
         stencil_usage = su->stencilUsage;
         break;
      }
      case VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO: {
         const VkImageFormatListCreateInfo *fl = ext;
         if (fl->viewFormatCount > 0 && fl->pViewFormats) {
            ext_flags |= KVK_IMG_FLAG_HAS_FORMAT_LIST;
            fmt_list = fl;
         }
         break;
      }
      case VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT:
         is_wsi_surface = true;
         break;
      case VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT: {
         const VkImageDrmFormatModifierExplicitCreateInfoEXT *me = ext;
         is_wsi_surface = true;
         if (me->drmFormatModifierPlaneCount > 0 && me->pPlaneLayouts &&
             me->pPlaneLayouts[0].rowPitch > 0)
            explicit_pitch = (uint32_t)me->pPlaneLayouts[0].rowPitch;
         break;
      }
      case VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO: {
         const VkExternalMemoryImageCreateInfo *em = ext;
         if (em->handleTypes & (VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT |
                                VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT))
            is_wsi_surface = true;
         break;
      }
      case VK_STRUCTURE_TYPE_IMAGE_SWAPCHAIN_CREATE_INFO_KHR: {
         const VkImageSwapchainCreateInfoKHR *sc = ext;
         if (sc->swapchain != VK_NULL_HANDLE)
            is_wsi_surface = true;
         break;
      }
      case VK_STRUCTURE_TYPE_WSI_IMAGE_CREATE_INFO_MESA: {
         const struct wsi_image_create_info *wi = ext;
         if (wi->scanout)
            is_wsi_surface = true;
         break;
      }
      default:
         break;
      }
   }

   img->format = pCreateInfo->format;
   img->image_type = pCreateInfo->imageType;
   img->extent = pCreateInfo->extent;
   img->mip_levels = pCreateInfo->mipLevels;
   img->array_layers = pCreateInfo->arrayLayers;
   img->samples = pCreateInfo->samples;
   img->tiling = is_wsi_surface ? VK_IMAGE_TILING_LINEAR : pCreateInfo->tiling;
   img->usage = usage;
   img->is_wsi_surface = is_wsi_surface;

   if (is_wsi_surface) {
      ext_flags |= KVK_IMG_FLAG_WSI_SURFACE;
      img->wsi_pitch_B = explicit_pitch
                            ? explicit_pitch
                            : ks_surface_pitch_aligned(pCreateInfo->extent.width,
                                                       dev->pdev->wsi_linear_align_B);
      img->mem_reqs = (VkMemoryRequirements){
         .size = align64((uint64_t)img->wsi_pitch_B * img->extent.height,
                         KOSM_HOST_PAGE),
         .alignment = KOSM_HOST_PAGE,
         .memoryTypeBits = 0x2u, /* Type 1 */
      };
      img->has_mem_reqs = true;
   }

   uint32_t vf_count = fmt_list ? fmt_list->viewFormatCount : 0u;
   uint8_t inline_buf[256];
   struct ks_buf_builder bb;
   ks_bb_init(&bb, inline_buf, sizeof(inline_buf));

   struct kvk_op_create_image op = {
      .hdr = { .op = KVK_OP_CREATE_IMAGE, .flags = 0, .size = 0 },
      .dev_id = dev->id,
      .img_id = img->id,
      .flags = pCreateInfo->flags,
      .image_type = pCreateInfo->imageType,
      .format = pCreateInfo->format,
      .width = pCreateInfo->extent.width,
      .height = pCreateInfo->extent.height,
      .depth = pCreateInfo->extent.depth,
      .mip_levels = pCreateInfo->mipLevels,
      .array_layers = pCreateInfo->arrayLayers,
      .samples = pCreateInfo->samples,
      .tiling = img->tiling,
      .usage = usage,
      .sharing_mode = pCreateInfo->sharingMode,
      .initial_layout = pCreateInfo->initialLayout,
      .wsi_pitch_B = img->wsi_pitch_B,
      .wsi_region_id = 0u,
      .ext_flags = ext_flags,
      .stencil_usage = stencil_usage,
      .view_format_count = vf_count,
   };
   ks_bb_append(&bb, &op, sizeof(op), inline_buf);
   if (vf_count > 0) {
      for (uint32_t i = 0; i < vf_count; i++) {
         uint32_t vf = (uint32_t)fmt_list->pViewFormats[i];
         ks_bb_append(&bb, &vf, sizeof(vf), inline_buf);
      }
   }
   if (bb.oom) {
      ks_bb_fini(&bb, inline_buf);
      ks_free_id(dev->ctx, img->id);
      vk_object_free(&dev->vk, pAllocator, img);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }
   ((struct kvk_rec_hdr *)bb.data)->size = bb.size;
   ks_call_async(dev->ctx, bb.data, bb.size, false);
   ks_bb_fini(&bb, inline_buf);

   *pImage = ks_image_to_handle(img);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ks_DestroyImage(VkDevice _device,
                VkImage _image,
                const VkAllocationCallbacks *pAllocator)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_image, img, _image);
   if (!img)
      return;

   ks_send_destroy(dev->ctx, KVK_OP_DESTROY_IMAGE, dev->id, img->id);
   ks_free_id(dev->ctx, img->id);
   vk_object_free(&dev->vk, pAllocator, img);
}

VKAPI_ATTR void VKAPI_CALL
ks_GetImageMemoryRequirements(VkDevice _device,
                              VkImage _image,
                              VkMemoryRequirements *pMemoryRequirements)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_image, img, _image);

   if (!img->has_mem_reqs) {
      struct kvk_op_get_image_mem_reqs op = {
         .hdr = { .op = KVK_OP_GET_IMAGE_MEM_REQS, .flags = 0, .size = sizeof(op) },
         .dev_id = dev->id,
         .img_id = img->id,
      };
      struct kvk_reply_mem_reqs reply = {0};
      VkResult res = ks_call_sync(dev->ctx, &op, sizeof(op),
                                  &reply, sizeof(reply), NULL);
      if (res == VK_SUCCESS) {
         img->mem_reqs.size = kosm_u64_get(reply.size);
         img->mem_reqs.alignment = kosm_u64_get(reply.alignment);
         img->mem_reqs.memoryTypeBits = reply.memory_type_bits;
         img->has_mem_reqs = true;
      } else {
         img->mem_reqs.size = 65536;
         img->mem_reqs.alignment = 4096;
         img->mem_reqs.memoryTypeBits =
            (img->tiling == VK_IMAGE_TILING_LINEAR) ? 0x2u : 0x1u;
      }
   }

   *pMemoryRequirements = img->mem_reqs;
}

VKAPI_ATTR void VKAPI_CALL
ks_GetImageMemoryRequirements2(VkDevice _device,
                               const VkImageMemoryRequirementsInfo2 *pInfo,
                               VkMemoryRequirements2 *pMemoryRequirements)
{
   KS_FROM_HANDLE(ks_image, img, pInfo->image);
   ks_GetImageMemoryRequirements(_device, pInfo->image,
                                 &pMemoryRequirements->memoryRequirements);

   vk_foreach_struct(sType, ext, pMemoryRequirements->pNext) {
      if (sType == VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS) {
         VkMemoryDedicatedRequirements *dr = ext;
         dr->prefersDedicatedAllocation = img->is_wsi_surface ? VK_TRUE : VK_FALSE;
         dr->requiresDedicatedAllocation = img->is_wsi_surface ? VK_TRUE : VK_FALSE;
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_GetImageSparseMemoryRequirements(VkDevice _device,
                                    VkImage _image,
                                    uint32_t *pSparseMemoryRequirementCount,
                                    VkSparseImageMemoryRequirements *pSparseMemoryRequirements)
{
   *pSparseMemoryRequirementCount = 0;
}

VKAPI_ATTR void VKAPI_CALL
ks_GetImageSparseMemoryRequirements2(VkDevice _device,
                                     const VkImageSparseMemoryRequirementsInfo2 *pInfo,
                                     uint32_t *pSparseMemoryRequirementCount,
                                     VkSparseImageMemoryRequirements2 *pSparseMemoryRequirements)
{
   *pSparseMemoryRequirementCount = 0;
}

VKAPI_ATTR void VKAPI_CALL
ks_GetDeviceImageMemoryRequirements(VkDevice _device,
                                    const VkDeviceImageMemoryRequirements *pInfo,
                                    VkMemoryRequirements2 *pMemoryRequirements)
{
   VkImage tmp = VK_NULL_HANDLE;
   if (ks_CreateImage(_device, pInfo->pCreateInfo, NULL, &tmp) == VK_SUCCESS) {
      VkImageMemoryRequirementsInfo2 req_info = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2,
         .image = tmp,
      };
      ks_GetImageMemoryRequirements2(_device, &req_info, pMemoryRequirements);
      ks_DestroyImage(_device, tmp, NULL);
   } else {
      memset(&pMemoryRequirements->memoryRequirements, 0,
             sizeof(pMemoryRequirements->memoryRequirements));
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_GetDeviceImageSparseMemoryRequirements(
   VkDevice _device,
   const VkDeviceImageMemoryRequirements *pInfo,
   uint32_t *pSparseMemoryRequirementCount,
   VkSparseImageMemoryRequirements2 *pSparseMemoryRequirements)
{
   *pSparseMemoryRequirementCount = 0;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_BindImageMemory(VkDevice _device,
                   VkImage _image,
                   VkDeviceMemory _memory,
                   VkDeviceSize memoryOffset)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_image, img, _image);
   KS_FROM_HANDLE(ks_device_memory, mem, _memory);

   uint64_t wire_offset = mem->slab_offset + memoryOffset;
   struct kvk_op_bind_mem op = {
      .hdr = { .op = KVK_OP_BIND_IMAGE_MEM, .flags = 0, .size = sizeof(op) },
      .dev_id = dev->id,
      .obj_id = img->id,
      .mem_id = mem->id,
      .pad = 0,
      .offset = kosm_u64_make(wire_offset),
   };
   ks_call_async(dev->ctx, &op, sizeof(op), false);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_BindImageMemory2(VkDevice _device,
                    uint32_t bindInfoCount,
                    const VkBindImageMemoryInfo *pBindInfos)
{
   for (uint32_t i = 0; i < bindInfoCount; i++) {
      VkDeviceMemory memory = pBindInfos[i].memory;
      VkDeviceSize offset = pBindInfos[i].memoryOffset;

      vk_foreach_struct_const(sType, ext, pBindInfos[i].pNext) {
         if (sType == VK_STRUCTURE_TYPE_BIND_IMAGE_MEMORY_SWAPCHAIN_INFO_KHR) {
            const VkBindImageMemorySwapchainInfoKHR *sw = ext;
            if (sw->swapchain != VK_NULL_HANDLE) {
               memory = wsi_common_get_memory(sw->swapchain, sw->imageIndex);
               offset = 0;
            }
            break;
         }
      }

      VkResult res = ks_BindImageMemory(_device, pBindInfos[i].image,
                                        memory, offset);
      if (res != VK_SUCCESS)
         return res;
   }
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ks_GetImageSubresourceLayout(VkDevice _device,
                             VkImage _image,
                             const VkImageSubresource *pSubresource,
                             VkSubresourceLayout *pLayout)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_image, img, _image);

   if (img->is_wsi_surface) {
      pLayout->offset = 0;
      pLayout->size = (VkDeviceSize)img->wsi_pitch_B * img->extent.height;
      pLayout->rowPitch = img->wsi_pitch_B;
      pLayout->arrayPitch = 0;
      pLayout->depthPitch = 0;
      return;
   }

   struct kvk_op_get_image_subres_layout op = {
      .hdr = { .op = KVK_OP_GET_IMAGE_SUBRES_LAYOUT, .flags = 0, .size = sizeof(op) },
      .dev_id = dev->id,
      .img_id = img->id,
      .aspect_mask = pSubresource->aspectMask,
      .mip_level = pSubresource->mipLevel,
      .array_layer = pSubresource->arrayLayer,
      .pad = 0,
   };
   struct kvk_reply_subres_layout reply = {0};
   VkResult res = ks_call_sync(dev->ctx, &op, sizeof(op),
                               &reply, sizeof(reply), NULL);
   if (res == VK_SUCCESS) {
      pLayout->offset = kosm_u64_get(reply.offset);
      pLayout->size = kosm_u64_get(reply.size);
      pLayout->rowPitch = kosm_u64_get(reply.row_pitch);
      pLayout->arrayPitch = kosm_u64_get(reply.array_pitch);
      pLayout->depthPitch = kosm_u64_get(reply.depth_pitch);
   } else {
      memset(pLayout, 0, sizeof(*pLayout));
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_GetImageSubresourceLayout2(VkDevice _device,
                              VkImage _image,
                              const VkImageSubresource2 *pSubresource,
                              VkSubresourceLayout2 *pLayout)
{
   ks_GetImageSubresourceLayout(_device, _image, &pSubresource->imageSubresource,
                                &pLayout->subresourceLayout);
}

VKAPI_ATTR void VKAPI_CALL
ks_GetDeviceImageSubresourceLayout(VkDevice _device,
                                   const VkDeviceImageSubresourceInfo *pInfo,
                                   VkSubresourceLayout2 *pLayout)
{
   VkImage tmp = VK_NULL_HANDLE;
   if (ks_CreateImage(_device, pInfo->pCreateInfo, NULL, &tmp) == VK_SUCCESS) {
      ks_GetImageSubresourceLayout(_device, tmp,
                                   &pInfo->pSubresource->imageSubresource,
                                   &pLayout->subresourceLayout);
      ks_DestroyImage(_device, tmp, NULL);
   } else {
      memset(&pLayout->subresourceLayout, 0, sizeof(pLayout->subresourceLayout));
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_GetImageDrmFormatModifierPropertiesEXT(
   VkDevice _device,
   VkImage _image,
   VkImageDrmFormatModifierPropertiesEXT *pProperties)
{
   pProperties->drmFormatModifier = DRM_FORMAT_MOD_LINEAR;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_CreateImageView(VkDevice _device,
                   const VkImageViewCreateInfo *pCreateInfo,
                   const VkAllocationCallbacks *pAllocator,
                   VkImageView *pView)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_image, img, pCreateInfo->image);

   struct ks_image_view *view =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*view),
                       VK_OBJECT_TYPE_IMAGE_VIEW);
   if (!view)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   view->id = ks_alloc_id(dev->ctx);
   if (view->id == KVK_ID_NONE) {
      vk_object_free(&dev->vk, pAllocator, view);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   struct kvk_op_create_image_view op = {
      .hdr = { .op = KVK_OP_CREATE_IMAGE_VIEW, .flags = 0, .size = sizeof(op) },
      .dev_id = dev->id,
      .view_id = view->id,
      .img_id = img->id,
      .flags = pCreateInfo->flags,
      .view_type = pCreateInfo->viewType,
      .format = pCreateInfo->format,
      .comp_r = pCreateInfo->components.r,
      .comp_g = pCreateInfo->components.g,
      .comp_b = pCreateInfo->components.b,
      .comp_a = pCreateInfo->components.a,
      .aspect_mask = pCreateInfo->subresourceRange.aspectMask,
      .base_mip_level = pCreateInfo->subresourceRange.baseMipLevel,
      .level_count = pCreateInfo->subresourceRange.levelCount,
      .base_array_layer = pCreateInfo->subresourceRange.baseArrayLayer,
      .layer_count = pCreateInfo->subresourceRange.layerCount,
   };
   vk_foreach_struct_const(sType, ext, pCreateInfo->pNext) {
      switch ((uint32_t)sType) {
      case VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO: {
         const VkImageViewUsageCreateInfo *vu = ext;
         op.ext_flags |= KVK_IV_FLAG_USAGE_OVERRIDE;
         op.usage_override = vu->usage;
         break;
      }
      case VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT: {
         const VkImageViewMinLodCreateInfoEXT *ml = ext;
         op.ext_flags |= KVK_IV_FLAG_MIN_LOD;
         op.min_lod = ml->minLod;
         break;
      }
      case VK_STRUCTURE_TYPE_IMAGE_VIEW_SLICED_CREATE_INFO_EXT: {
         const VkImageViewSlicedCreateInfoEXT *sl = ext;
         op.ext_flags |= KVK_IV_FLAG_SLICED_3D;
         op.slice_offset = sl->sliceOffset;
         op.slice_count = sl->sliceCount;
         break;
      }
      default:
         break;
      }
   }
   ks_call_async(dev->ctx, &op, sizeof(op), false);

   *pView = ks_image_view_to_handle(view);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ks_DestroyImageView(VkDevice _device,
                    VkImageView _view,
                    const VkAllocationCallbacks *pAllocator)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_image_view, view, _view);
   if (!view)
      return;

   ks_send_destroy(dev->ctx, KVK_OP_DESTROY_IMAGE_VIEW, dev->id, view->id);
   ks_free_id(dev->ctx, view->id);
   vk_object_free(&dev->vk, pAllocator, view);
}

/* ------------------------------------------------------------------------
 * Samplers
 * ------------------------------------------------------------------------ */

VKAPI_ATTR VkResult VKAPI_CALL
ks_CreateSampler(VkDevice _device,
                 const VkSamplerCreateInfo *pCreateInfo,
                 const VkAllocationCallbacks *pAllocator,
                 VkSampler *pSampler)
{
   KS_FROM_HANDLE(ks_device, dev, _device);

   struct ks_sampler *sampler =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*sampler),
                       VK_OBJECT_TYPE_SAMPLER);
   if (!sampler)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   sampler->id = ks_alloc_id(dev->ctx);
   if (sampler->id == KVK_ID_NONE) {
      vk_object_free(&dev->vk, pAllocator, sampler);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   struct kvk_op_create_sampler op = {
      .hdr = { .op = KVK_OP_CREATE_SAMPLER, .flags = 0, .size = sizeof(op) },
      .dev_id = dev->id,
      .sampler_id = sampler->id,
      .flags = pCreateInfo->flags,
      .mag_filter = pCreateInfo->magFilter,
      .min_filter = pCreateInfo->minFilter,
      .mipmap_mode = pCreateInfo->mipmapMode,
      .addr_u = pCreateInfo->addressModeU,
      .addr_v = pCreateInfo->addressModeV,
      .addr_w = pCreateInfo->addressModeW,
      .mip_lod_bias = pCreateInfo->mipLodBias,
      .anisotropy_enable = pCreateInfo->anisotropyEnable,
      .max_anisotropy = pCreateInfo->maxAnisotropy,
      .compare_enable = pCreateInfo->compareEnable,
      .compare_op = pCreateInfo->compareOp,
      .min_lod = pCreateInfo->minLod,
      .max_lod = pCreateInfo->maxLod,
      .border_color = pCreateInfo->borderColor,
      .unnormalized_coords = pCreateInfo->unnormalizedCoordinates,
   };

   vk_foreach_struct_const(sType, ext, pCreateInfo->pNext) {
      switch ((uint32_t)sType) {
      case VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT: {
         const VkSamplerCustomBorderColorCreateInfoEXT *cb = ext;
         op.has_custom_border = 1u;
         op.custom_border_format = (uint32_t)cb->format;
         memcpy(op.custom_border_color, &cb->customBorderColor,
                sizeof(op.custom_border_color));
         break;
      }
      case VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO: {
         const VkSamplerReductionModeCreateInfo *rm = ext;
         op.ext_flags |= KVK_SAMP_FLAG_REDUCTION_MODE;
         op.reduction_mode = (uint32_t)rm->reductionMode;
         break;
      }
      case VK_STRUCTURE_TYPE_SAMPLER_BORDER_COLOR_COMPONENT_MAPPING_CREATE_INFO_EXT: {
         const VkSamplerBorderColorComponentMappingCreateInfoEXT *bm = ext;
         op.ext_flags |= KVK_SAMP_FLAG_BORDER_SWIZZLE;
         op.border_swizzle_rgba[0] = (uint32_t)bm->components.r;
         op.border_swizzle_rgba[1] = (uint32_t)bm->components.g;
         op.border_swizzle_rgba[2] = (uint32_t)bm->components.b;
         op.border_swizzle_rgba[3] = (uint32_t)bm->components.a;
         op.border_srgb = bm->srgb ? 1u : 0u;
         break;
      }
      default:
         break;
      }
   }

   ks_call_async(dev->ctx, &op, sizeof(op), false);

   *pSampler = ks_sampler_to_handle(sampler);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ks_DestroySampler(VkDevice _device,
                  VkSampler _sampler,
                  const VkAllocationCallbacks *pAllocator)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_sampler, sampler, _sampler);
   if (!sampler)
      return;

   ks_send_destroy(dev->ctx, KVK_OP_DESTROY_SAMPLER, dev->id, sampler->id);
   ks_free_id(dev->ctx, sampler->id);
   vk_object_free(&dev->vk, pAllocator, sampler);
}

/* ------------------------------------------------------------------------
 * Render Passes & Framebuffers
 * ------------------------------------------------------------------------ */

VKAPI_ATTR VkResult VKAPI_CALL
ks_CreateRenderPass(VkDevice _device,
                    const VkRenderPassCreateInfo *pCreateInfo,
                    const VkAllocationCallbacks *pAllocator,
                    VkRenderPass *pRenderPass)
{
   KS_FROM_HANDLE(ks_device, dev, _device);

   const VkRenderPassMultiviewCreateInfo *mv_info = NULL;
   const VkRenderPassInputAttachmentAspectCreateInfo *ia_info = NULL;
   vk_foreach_struct_const(sType, ext, pCreateInfo->pNext) {
      if (sType == VK_STRUCTURE_TYPE_RENDER_PASS_MULTIVIEW_CREATE_INFO)
         mv_info = ext;
      else if (sType == VK_STRUCTURE_TYPE_RENDER_PASS_INPUT_ATTACHMENT_ASPECT_CREATE_INFO)
         ia_info = ext;
   }

   struct ks_render_pass *rp =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*rp),
                       VK_OBJECT_TYPE_RENDER_PASS);
   if (!rp)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   rp->id = ks_alloc_id(dev->ctx);
   if (rp->id == KVK_ID_NONE) {
      vk_object_free(&dev->vk, pAllocator, rp);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   uint8_t inline_buf[1024];
   struct ks_buf_builder bb;
   ks_bb_init(&bb, inline_buf, sizeof(inline_buf));

   if (mv_info || ia_info) {
      struct kvk_op_create_render_pass2 op2 = {
         .hdr = { .op = KVK_OP_CREATE_RENDER_PASS2, .flags = 0, .size = 0 },
         .dev_id = dev->id,
         .rp_id = rp->id,
         .flags = pCreateInfo->flags,
         .attachment_count = pCreateInfo->attachmentCount,
         .subpass_count = pCreateInfo->subpassCount,
         .dependency_count = pCreateInfo->dependencyCount,
         .correlated_view_mask_count =
            (mv_info && mv_info->pCorrelationMasks) ? mv_info->correlationMaskCount : 0u,
      };
      ks_bb_append(&bb, &op2, sizeof(op2), inline_buf);

      for (uint32_t i = 0; i < pCreateInfo->attachmentCount; i++) {
         const VkAttachmentDescription *a = &pCreateInfo->pAttachments[i];
         struct kvk_att_desc2 d = {
            .flags = a->flags,
            .format = a->format,
            .samples = a->samples,
            .load_op = a->loadOp,
            .store_op = a->storeOp,
            .stencil_load_op = a->stencilLoadOp,
            .stencil_store_op = a->stencilStoreOp,
            .initial_layout = a->initialLayout,
            .final_layout = a->finalLayout,
         };
         ks_bb_append(&bb, &d, sizeof(d), inline_buf);
      }
      for (uint32_t i = 0; i < pCreateInfo->subpassCount; i++) {
         const VkSubpassDescription *s = &pCreateInfo->pSubpasses[i];
         uint32_t view_mask =
            (mv_info && i < mv_info->subpassCount && mv_info->pViewMasks)
               ? mv_info->pViewMasks[i] : 0u;
         struct kvk_subpass_desc2 sd = {
            .flags = s->flags,
            .pipeline_bind_point = s->pipelineBindPoint,
            .view_mask = view_mask,
            .input_count = s->inputAttachmentCount,
            .color_count = s->colorAttachmentCount,
            .has_resolve = (s->pResolveAttachments != NULL && s->colorAttachmentCount > 0) ? 1u : 0u,
            .has_depth_stencil = (s->pDepthStencilAttachment != NULL) ? 1u : 0u,
            .preserve_count = s->preserveAttachmentCount,
         };
         ks_bb_append(&bb, &sd, sizeof(sd), inline_buf);
         for (uint32_t j = 0; j < s->inputAttachmentCount; j++) {
            uint32_t amask = 0;
            if (ia_info && ia_info->pAspectReferences) {
               for (uint32_t k = 0; k < ia_info->aspectReferenceCount; k++) {
                  if (ia_info->pAspectReferences[k].subpass == i &&
                      ia_info->pAspectReferences[k].inputAttachmentIndex == j) {
                     amask = ia_info->pAspectReferences[k].aspectMask;
                     break;
                  }
               }
            }
            struct kvk_att_ref2 r = {
               .attachment = s->pInputAttachments[j].attachment,
               .layout = s->pInputAttachments[j].layout,
               .aspect_mask = amask,
            };
            ks_bb_append(&bb, &r, sizeof(r), inline_buf);
         }
         for (uint32_t j = 0; j < s->colorAttachmentCount; j++) {
            struct kvk_att_ref2 r = {
               .attachment = s->pColorAttachments[j].attachment,
               .layout = s->pColorAttachments[j].layout,
            };
            ks_bb_append(&bb, &r, sizeof(r), inline_buf);
         }
         if (sd.has_resolve) {
            for (uint32_t j = 0; j < s->colorAttachmentCount; j++) {
               struct kvk_att_ref2 r = {
                  .attachment = s->pResolveAttachments[j].attachment,
                  .layout = s->pResolveAttachments[j].layout,
               };
               ks_bb_append(&bb, &r, sizeof(r), inline_buf);
            }
         }
         if (sd.has_depth_stencil) {
            struct kvk_att_ref2 r = {
               .attachment = s->pDepthStencilAttachment->attachment,
               .layout = s->pDepthStencilAttachment->layout,
            };
            ks_bb_append(&bb, &r, sizeof(r), inline_buf);
         }
         if (s->preserveAttachmentCount) {
            ks_bb_append(&bb, s->pPreserveAttachments,
                         s->preserveAttachmentCount * sizeof(uint32_t), inline_buf);
         }
      }
      for (uint32_t i = 0; i < pCreateInfo->dependencyCount; i++) {
         const VkSubpassDependency *dep = &pCreateInfo->pDependencies[i];
         int32_t voff =
            (mv_info && i < mv_info->dependencyCount && mv_info->pViewOffsets)
               ? mv_info->pViewOffsets[i] : 0;
         struct kvk_subpass_dep2 d = {
            .src_subpass = dep->srcSubpass,
            .dst_subpass = dep->dstSubpass,
            .src_stage_mask = dep->srcStageMask,
            .dst_stage_mask = dep->dstStageMask,
            .src_access_mask = dep->srcAccessMask,
            .dst_access_mask = dep->dstAccessMask,
            .dependency_flags = dep->dependencyFlags,
            .view_offset = voff,
         };
         ks_bb_append(&bb, &d, sizeof(d), inline_buf);
      }
      if (op2.correlated_view_mask_count) {
         ks_bb_append(&bb, mv_info->pCorrelationMasks,
                      op2.correlated_view_mask_count * sizeof(uint32_t), inline_buf);
      }
      if (bb.oom) {
         ks_bb_fini(&bb, inline_buf);
         ks_free_id(dev->ctx, rp->id);
         vk_object_free(&dev->vk, pAllocator, rp);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      ((struct kvk_rec_hdr *)bb.data)->size = bb.size;
      ks_call_async(dev->ctx, bb.data, bb.size, false);
      ks_bb_fini(&bb, inline_buf);
      *pRenderPass = ks_render_pass_to_handle(rp);
      return VK_SUCCESS;
   }

   struct kvk_op_create_render_pass op = {
      .hdr = { .op = KVK_OP_CREATE_RENDER_PASS, .flags = 0, .size = 0 },
      .dev_id = dev->id,
      .rp_id = rp->id,
      .flags = pCreateInfo->flags,
      .attachment_count = pCreateInfo->attachmentCount,
      .subpass_count = pCreateInfo->subpassCount,
      .dependency_count = pCreateInfo->dependencyCount,
   };
   ks_bb_append(&bb, &op, sizeof(op), inline_buf);

   for (uint32_t i = 0; i < pCreateInfo->attachmentCount; i++) {
      const VkAttachmentDescription *a = &pCreateInfo->pAttachments[i];
      struct kvk_att_desc d = {
         .flags = a->flags,
         .format = a->format,
         .samples = a->samples,
         .load_op = a->loadOp,
         .store_op = a->storeOp,
         .stencil_load_op = a->stencilLoadOp,
         .stencil_store_op = a->stencilStoreOp,
         .initial_layout = a->initialLayout,
         .final_layout = a->finalLayout,
      };
      ks_bb_append(&bb, &d, sizeof(d), inline_buf);
   }

   for (uint32_t i = 0; i < pCreateInfo->subpassCount; i++) {
      const VkSubpassDescription *s = &pCreateInfo->pSubpasses[i];
      struct kvk_subpass_desc sd = {
         .flags = s->flags,
         .pipeline_bind_point = s->pipelineBindPoint,
         .input_count = s->inputAttachmentCount,
         .color_count = s->colorAttachmentCount,
         .has_resolve = (s->pResolveAttachments != NULL && s->colorAttachmentCount > 0) ? 1u : 0u,
         .has_depth_stencil = (s->pDepthStencilAttachment != NULL) ? 1u : 0u,
         .preserve_count = s->preserveAttachmentCount,
         .pad = 0,
      };
      ks_bb_append(&bb, &sd, sizeof(sd), inline_buf);

      for (uint32_t j = 0; j < s->inputAttachmentCount; j++) {
         struct kvk_att_ref r = {
            .attachment = s->pInputAttachments[j].attachment,
            .layout = s->pInputAttachments[j].layout,
         };
         ks_bb_append(&bb, &r, sizeof(r), inline_buf);
      }
      for (uint32_t j = 0; j < s->colorAttachmentCount; j++) {
         struct kvk_att_ref r = {
            .attachment = s->pColorAttachments[j].attachment,
            .layout = s->pColorAttachments[j].layout,
         };
         ks_bb_append(&bb, &r, sizeof(r), inline_buf);
      }
      if (sd.has_resolve) {
         for (uint32_t j = 0; j < s->colorAttachmentCount; j++) {
            struct kvk_att_ref r = {
               .attachment = s->pResolveAttachments[j].attachment,
               .layout = s->pResolveAttachments[j].layout,
            };
            ks_bb_append(&bb, &r, sizeof(r), inline_buf);
         }
      }
      if (sd.has_depth_stencil) {
         struct kvk_att_ref r = {
            .attachment = s->pDepthStencilAttachment->attachment,
            .layout = s->pDepthStencilAttachment->layout,
         };
         ks_bb_append(&bb, &r, sizeof(r), inline_buf);
      }
      if (s->preserveAttachmentCount) {
         ks_bb_append(&bb, s->pPreserveAttachments,
                      s->preserveAttachmentCount * sizeof(uint32_t), inline_buf);
      }
   }

   for (uint32_t i = 0; i < pCreateInfo->dependencyCount; i++) {
      const VkSubpassDependency *dep = &pCreateInfo->pDependencies[i];
      struct kvk_subpass_dep d = {
         .src_subpass = dep->srcSubpass,
         .dst_subpass = dep->dstSubpass,
         .src_stage_mask = dep->srcStageMask,
         .dst_stage_mask = dep->dstStageMask,
         .src_access_mask = dep->srcAccessMask,
         .dst_access_mask = dep->dstAccessMask,
         .dependency_flags = dep->dependencyFlags,
      };
      ks_bb_append(&bb, &d, sizeof(d), inline_buf);
   }

   if (bb.oom) {
      ks_bb_fini(&bb, inline_buf);
      ks_free_id(dev->ctx, rp->id);
      vk_object_free(&dev->vk, pAllocator, rp);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   ((struct kvk_rec_hdr *)bb.data)->size = bb.size;
   ks_call_async(dev->ctx, bb.data, bb.size, false);
   ks_bb_fini(&bb, inline_buf);

   *pRenderPass = ks_render_pass_to_handle(rp);
   return VK_SUCCESS;
}

static void
ks_pack_att_ref2(struct ks_buf_builder *bb, uint8_t *inline_buf,
                 const VkAttachmentReference2 *ref)
{
   struct kvk_att_ref2 kr = {
      .attachment = ref->attachment,
      .layout = ref->layout,
      .aspect_mask = ref->aspectMask,
   };
   vk_foreach_struct_const(sType, ext, ref->pNext) {
      if (sType == VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_STENCIL_LAYOUT) {
         const VkAttachmentReferenceStencilLayout *sl = ext;
         kr.has_stencil_layout = 1u;
         kr.stencil_layout = sl->stencilLayout;
         break;
      }
   }
   ks_bb_append(bb, &kr, sizeof(kr), inline_buf);
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_CreateRenderPass2(VkDevice _device,
                     const VkRenderPassCreateInfo2 *pCreateInfo,
                     const VkAllocationCallbacks *pAllocator,
                     VkRenderPass *pRenderPass)
{
   KS_FROM_HANDLE(ks_device, dev, _device);

   struct ks_render_pass *rp =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*rp),
                       VK_OBJECT_TYPE_RENDER_PASS);
   if (!rp)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   rp->id = ks_alloc_id(dev->ctx);
   if (rp->id == KVK_ID_NONE) {
      vk_object_free(&dev->vk, pAllocator, rp);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   uint8_t inline_buf[1024];
   struct ks_buf_builder bb;
   ks_bb_init(&bb, inline_buf, sizeof(inline_buf));

   struct kvk_op_create_render_pass2 op = {
      .hdr = { .op = KVK_OP_CREATE_RENDER_PASS2, .flags = 0, .size = 0 },
      .dev_id = dev->id,
      .rp_id = rp->id,
      .flags = pCreateInfo->flags,
      .attachment_count = pCreateInfo->attachmentCount,
      .subpass_count = pCreateInfo->subpassCount,
      .dependency_count = pCreateInfo->dependencyCount,
      .correlated_view_mask_count = pCreateInfo->correlatedViewMaskCount,
   };
   ks_bb_append(&bb, &op, sizeof(op), inline_buf);

   for (uint32_t i = 0; i < pCreateInfo->attachmentCount; i++) {
      const VkAttachmentDescription2 *a = &pCreateInfo->pAttachments[i];
      struct kvk_att_desc2 d = {
         .flags = a->flags,
         .format = a->format,
         .samples = a->samples,
         .load_op = a->loadOp,
         .store_op = a->storeOp,
         .stencil_load_op = a->stencilLoadOp,
         .stencil_store_op = a->stencilStoreOp,
         .initial_layout = a->initialLayout,
         .final_layout = a->finalLayout,
      };
      vk_foreach_struct_const(sType, ext, a->pNext) {
         if (sType == VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_STENCIL_LAYOUT) {
            const VkAttachmentDescriptionStencilLayout *sl = ext;
            d.has_stencil_layout = 1u;
            d.stencil_initial_layout = sl->stencilInitialLayout;
            d.stencil_final_layout = sl->stencilFinalLayout;
            break;
         }
      }
      ks_bb_append(&bb, &d, sizeof(d), inline_buf);
   }

   for (uint32_t i = 0; i < pCreateInfo->subpassCount; i++) {
      const VkSubpassDescription2 *s = &pCreateInfo->pSubpasses[i];
      const VkSubpassDescriptionDepthStencilResolve *dsr = NULL;
      vk_foreach_struct_const(sType, ext, s->pNext) {
         if (sType == VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE) {
            dsr = ext;
            break;
         }
      }
      bool has_dsr = (dsr != NULL && dsr->pDepthStencilResolveAttachment != NULL);
      struct kvk_subpass_desc2 sd = {
         .flags = s->flags,
         .pipeline_bind_point = s->pipelineBindPoint,
         .view_mask = s->viewMask,
         .input_count = s->inputAttachmentCount,
         .color_count = s->colorAttachmentCount,
         .has_resolve = (s->pResolveAttachments != NULL && s->colorAttachmentCount > 0) ? 1u : 0u,
         .has_depth_stencil = (s->pDepthStencilAttachment != NULL) ? 1u : 0u,
         .has_ds_resolve = has_dsr ? 1u : 0u,
         .depth_resolve_mode = has_dsr ? (uint32_t)dsr->depthResolveMode : 0u,
         .stencil_resolve_mode = has_dsr ? (uint32_t)dsr->stencilResolveMode : 0u,
         .preserve_count = s->preserveAttachmentCount,
      };
      ks_bb_append(&bb, &sd, sizeof(sd), inline_buf);

      for (uint32_t j = 0; j < s->inputAttachmentCount; j++)
         ks_pack_att_ref2(&bb, inline_buf, &s->pInputAttachments[j]);
      for (uint32_t j = 0; j < s->colorAttachmentCount; j++)
         ks_pack_att_ref2(&bb, inline_buf, &s->pColorAttachments[j]);
      if (sd.has_resolve) {
         for (uint32_t j = 0; j < s->colorAttachmentCount; j++)
            ks_pack_att_ref2(&bb, inline_buf, &s->pResolveAttachments[j]);
      }
      if (sd.has_depth_stencil)
         ks_pack_att_ref2(&bb, inline_buf, s->pDepthStencilAttachment);
      if (sd.has_ds_resolve)
         ks_pack_att_ref2(&bb, inline_buf, dsr->pDepthStencilResolveAttachment);
      if (s->preserveAttachmentCount) {
         ks_bb_append(&bb, s->pPreserveAttachments,
                      s->preserveAttachmentCount * sizeof(uint32_t), inline_buf);
      }
   }

   for (uint32_t i = 0; i < pCreateInfo->dependencyCount; i++) {
      const VkSubpassDependency2 *dep = &pCreateInfo->pDependencies[i];
      struct kvk_subpass_dep2 d = {
         .src_subpass = dep->srcSubpass,
         .dst_subpass = dep->dstSubpass,
         .src_stage_mask = dep->srcStageMask,
         .dst_stage_mask = dep->dstStageMask,
         .src_access_mask = dep->srcAccessMask,
         .dst_access_mask = dep->dstAccessMask,
         .dependency_flags = dep->dependencyFlags,
         .view_offset = dep->viewOffset,
      };
      vk_foreach_struct_const(sType, ext, dep->pNext) {
         if (sType == VK_STRUCTURE_TYPE_MEMORY_BARRIER_2) {
            const VkMemoryBarrier2 *mb = ext;
            d.has_mem_barrier2 = 1u;
            d.src_stage2 = kosm_u64_make(mb->srcStageMask);
            d.src_access2 = kosm_u64_make(mb->srcAccessMask);
            d.dst_stage2 = kosm_u64_make(mb->dstStageMask);
            d.dst_access2 = kosm_u64_make(mb->dstAccessMask);
            break;
         }
      }
      ks_bb_append(&bb, &d, sizeof(d), inline_buf);
   }

   if (pCreateInfo->correlatedViewMaskCount && pCreateInfo->pCorrelatedViewMasks) {
      ks_bb_append(&bb, pCreateInfo->pCorrelatedViewMasks,
                   pCreateInfo->correlatedViewMaskCount * sizeof(uint32_t), inline_buf);
   }

   if (bb.oom) {
      ks_bb_fini(&bb, inline_buf);
      ks_free_id(dev->ctx, rp->id);
      vk_object_free(&dev->vk, pAllocator, rp);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   ((struct kvk_rec_hdr *)bb.data)->size = bb.size;
   ks_call_async(dev->ctx, bb.data, bb.size, false);
   ks_bb_fini(&bb, inline_buf);

   *pRenderPass = ks_render_pass_to_handle(rp);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ks_DestroyRenderPass(VkDevice _device,
                     VkRenderPass _renderPass,
                     const VkAllocationCallbacks *pAllocator)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_render_pass, rp, _renderPass);
   if (!rp)
      return;

   ks_send_destroy(dev->ctx, KVK_OP_DESTROY_RENDER_PASS, dev->id, rp->id);
   ks_free_id(dev->ctx, rp->id);
   vk_object_free(&dev->vk, pAllocator, rp);
}

VKAPI_ATTR void VKAPI_CALL
ks_GetRenderAreaGranularity(VkDevice _device,
                            VkRenderPass _renderPass,
                            VkExtent2D *pGranularity)
{
   *pGranularity = (VkExtent2D){ 1, 1 };
}

VKAPI_ATTR void VKAPI_CALL
ks_GetRenderingAreaGranularity(VkDevice _device,
                               const VkRenderingAreaInfo *pRenderingAreaInfo,
                               VkExtent2D *pGranularity)
{
   *pGranularity = (VkExtent2D){ 1, 1 };
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_CreateFramebuffer(VkDevice _device,
                     const VkFramebufferCreateInfo *pCreateInfo,
                     const VkAllocationCallbacks *pAllocator,
                     VkFramebuffer *pFramebuffer)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_render_pass, rp, pCreateInfo->renderPass);

   struct ks_framebuffer *fb =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*fb),
                       VK_OBJECT_TYPE_FRAMEBUFFER);
   if (!fb)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   fb->id = ks_alloc_id(dev->ctx);
   if (fb->id == KVK_ID_NONE) {
      vk_object_free(&dev->vk, pAllocator, fb);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   const bool imageless =
      (pCreateInfo->flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT) != 0;
   const VkFramebufferAttachmentsCreateInfo *faci = NULL;
   if (imageless) {
      vk_foreach_struct_const(sType, ext, pCreateInfo->pNext) {
         if (sType == VK_STRUCTURE_TYPE_FRAMEBUFFER_ATTACHMENTS_CREATE_INFO) {
            faci = ext;
            break;
         }
      }
   }

   uint32_t att_count = imageless
                           ? (faci ? faci->attachmentImageInfoCount : 0u)
                           : pCreateInfo->attachmentCount;

   uint8_t inline_buf[256];
   struct ks_buf_builder bb;
   ks_bb_init(&bb, inline_buf, sizeof(inline_buf));

   struct kvk_op_create_framebuffer op = {
      .hdr = { .op = KVK_OP_CREATE_FRAMEBUFFER, .flags = 0, .size = 0 },
      .dev_id = dev->id,
      .fb_id = fb->id,
      .flags = pCreateInfo->flags,
      .rp_id = rp ? rp->id : KVK_ID_NONE,
      .attachment_count = att_count,
      .width = pCreateInfo->width,
      .height = pCreateInfo->height,
      .layers = pCreateInfo->layers,
   };
   ks_bb_append(&bb, &op, sizeof(op), inline_buf);

   if (imageless) {
      for (uint32_t i = 0; i < att_count; i++) {
         const VkFramebufferAttachmentImageInfo *ai = &faci->pAttachmentImageInfos[i];
         struct kvk_fb_att_img_info kai = {
            .flags = ai->flags,
            .usage = ai->usage,
            .width = ai->width,
            .height = ai->height,
            .layer_count = ai->layerCount,
            .view_format_count = ai->viewFormatCount,
         };
         ks_bb_append(&bb, &kai, sizeof(kai), inline_buf);
         for (uint32_t k = 0; k < ai->viewFormatCount; k++) {
            uint32_t vf = (uint32_t)ai->pViewFormats[k];
            ks_bb_append(&bb, &vf, sizeof(vf), inline_buf);
         }
      }
   } else {
      for (uint32_t i = 0; i < att_count; i++) {
         KS_FROM_HANDLE(ks_image_view, iv, pCreateInfo->pAttachments[i]);
         uint32_t iv_id = iv ? iv->id : KVK_ID_NONE;
         ks_bb_append(&bb, &iv_id, sizeof(iv_id), inline_buf);
      }
   }

   if (bb.oom) {
      ks_bb_fini(&bb, inline_buf);
      ks_free_id(dev->ctx, fb->id);
      vk_object_free(&dev->vk, pAllocator, fb);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   ((struct kvk_rec_hdr *)bb.data)->size = bb.size;
   ks_call_async(dev->ctx, bb.data, bb.size, false);
   ks_bb_fini(&bb, inline_buf);

   *pFramebuffer = ks_framebuffer_to_handle(fb);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ks_DestroyFramebuffer(VkDevice _device,
                      VkFramebuffer _framebuffer,
                      const VkAllocationCallbacks *pAllocator)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_framebuffer, fb, _framebuffer);
   if (!fb)
      return;

   ks_send_destroy(dev->ctx, KVK_OP_DESTROY_FRAMEBUFFER, dev->id, fb->id);
   ks_free_id(dev->ctx, fb->id);
   vk_object_free(&dev->vk, pAllocator, fb);
}

/* ------------------------------------------------------------------------
 * Query Pools
 * ------------------------------------------------------------------------ */

/* Aggregate once per API call, after dropping both pool and transport locks.
 * The diagnostic has a fixed memory bound, even for many distinct pool sizes. */
struct ks_query_sample {
   const char *reason;
   uint64_t ready, pending, unwritten;
   uint64_t messages, msg_not_ready, rpc_ns;
   uint64_t host_ready, host_unavailable, host_unknown;
   struct ks_wait_stats queue, reply;
};

struct ks_query_group {
   VkQueryType type;
   VkQueryResultFlags flags;
   uint32_t pool_size;
   uint64_t calls, queries, not_ready, errors, split_calls;
   uint64_t api_ns, max_ns, max_start_ns;
   struct ks_query_sample sum;
};

struct ks_query_stats {
   struct ks_query_group groups[128];
   struct ks_query_group overflow;
};

void
ks_query_stats_init(struct ks_ctx *ctx)
{
   const char *opt = getenv("KOSM_SPLIT_QUERY_STATS");
   if (opt && strcmp(opt, "1") == 0)
      ctx->query_stats = calloc(1, sizeof(*ctx->query_stats));
}

static void
ks_query_add_wait(struct ks_wait_stats *sum, const struct ks_wait_stats *sample)
{
   sum->waits += sample->waits;
   sum->wait_ns += sample->wait_ns;
   sum->ioctls += sample->ioctls;
   sum->ioctl_ns += sample->ioctl_ns;
}

static void
ks_query_record(struct ks_ctx *ctx, const struct ks_query_pool *qp,
                VkQueryResultFlags flags, uint32_t count, VkResult result,
                const struct ks_query_sample *s, uint64_t start)
{
   const uint64_t ns = ks_now_ns() - start;
   struct ks_query_stats *stats = ctx->query_stats;
   struct ks_query_group *g = &stats->overflow;
   mtx_lock(&ctx->query_shadow_lock);
   for (unsigned i = 0; i < ARRAY_SIZE(stats->groups); i++) {
      struct ks_query_group *row = &stats->groups[i];
      if (!row->calls) {
         row->type = qp->query_type;
         row->flags = flags;
         row->pool_size = qp->query_count;
         row->sum.reason = s->reason;
         g = row;
         break;
      }
      if (row->type == qp->query_type && row->flags == flags &&
          row->pool_size == qp->query_count && !strcmp(row->sum.reason, s->reason)) {
         g = row;
         break;
      }
   }
   g->calls++;
   g->queries += count;
   g->not_ready += result == VK_NOT_READY;
   g->errors += result < 0;
   g->split_calls += s->messages > 1;
   g->api_ns += ns;
   if (ns > g->max_ns) {
      g->max_ns = ns;
      g->max_start_ns = start;
   }
   g->sum.ready += s->ready;
   g->sum.pending += s->pending;
   g->sum.unwritten += s->unwritten;
   g->sum.messages += s->messages;
   g->sum.msg_not_ready += s->msg_not_ready;
   g->sum.rpc_ns += s->rpc_ns;
   g->sum.host_ready += s->host_ready;
   g->sum.host_unavailable += s->host_unavailable;
   g->sum.host_unknown += s->host_unknown;
   ks_query_add_wait(&g->sum.queue, &s->queue);
   ks_query_add_wait(&g->sum.reply, &s->reply);
   mtx_unlock(&ctx->query_shadow_lock);
}

void
ks_query_stats_finish(struct ks_ctx *ctx)
{
   struct ks_query_stats *stats = ctx->query_stats;
   if (!stats)
      return;

   for (unsigned i = 0; i <= ARRAY_SIZE(stats->groups); i++) {
      const struct ks_query_group *g = i < ARRAY_SIZE(stats->groups) ?
         &stats->groups[i] : &stats->overflow;
      if (!g->calls)
         continue;
      const struct ks_query_sample *s = &g->sum;
      fprintf(stderr,
              "kosm-split: query pid=%d ctx=%u type=%u flags=0x%x pool=%u reason=%s"
              " calls=%" PRIu64 " queries=%" PRIu64 " not_ready=%" PRIu64
              " errors=%" PRIu64 " ready=%" PRIu64 " pending=%" PRIu64
              " unwritten=%" PRIu64 " messages=%" PRIu64 " split_calls=%" PRIu64
              " msg_not_ready=%" PRIu64 " host_ready=%" PRIu64
              " host_unavailable=%" PRIu64 " host_unknown=%" PRIu64
              " api_ns=%" PRIu64 " max_ns=%" PRIu64
              " max_start_ns=%" PRIu64 " queue_waits=%" PRIu64 " queue_ns=%" PRIu64
              " queue_ioctls=%" PRIu64 " queue_ioctl_ns=%" PRIu64 " rpc_ns=%" PRIu64
              " reply_waits=%" PRIu64 " reply_ns=%" PRIu64 " reply_ioctls=%" PRIu64
              " reply_ioctl_ns=%" PRIu64 "\n",
              (int)getpid(), ctx->hdr->ctx_index, (unsigned)g->type, g->flags,
              g->pool_size, s->reason ? s->reason : "overflow",
              g->calls, g->queries, g->not_ready, g->errors, s->ready, s->pending,
              s->unwritten, s->messages, g->split_calls, s->msg_not_ready,
              s->host_ready, s->host_unavailable, s->host_unknown, g->api_ns, g->max_ns,
              g->max_start_ns, s->queue.waits, s->queue.wait_ns,
              s->queue.ioctls, s->queue.ioctl_ns, s->rpc_ns,
              s->reply.waits, s->reply.wait_ns, s->reply.ioctls, s->reply.ioctl_ns);
   }
   free(stats);
   ctx->query_stats = NULL;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_CreateQueryPool(VkDevice _device,
                   const VkQueryPoolCreateInfo *pCreateInfo,
                   const VkAllocationCallbacks *pAllocator,
                   VkQueryPool *pQueryPool)
{
   KS_FROM_HANDLE(ks_device, dev, _device);

   struct ks_query_pool *qp =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*qp),
                       VK_OBJECT_TYPE_QUERY_POOL);
   if (!qp)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   qp->id = ks_alloc_id(dev->ctx);
   if (qp->id == KVK_ID_NONE) {
      vk_object_free(&dev->vk, pAllocator, qp);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   qp->query_type = pCreateInfo->queryType;
   qp->query_count = pCreateInfo->queryCount;
   /* Same layout as kk_reports_per_query on the native side. */
   qp->values_per_query = 1;
   if (qp->query_type == VK_QUERY_TYPE_PIPELINE_STATISTICS)
      qp->values_per_query = util_bitcount(pCreateInfo->pipelineStatistics);
   else if (qp->query_type == VK_QUERY_TYPE_TRANSFORM_FEEDBACK_STREAM_EXT)
      qp->values_per_query = 2;
   mtx_init(&qp->lock, mtx_plain);

   uint32_t shadow_region = 0, shadow_offset = 0;
   if (qp->query_type != VK_QUERY_TYPE_OCCLUSION &&
       qp->query_type != VK_QUERY_TYPE_TIMESTAMP) {
      qp->shadow_miss = "type";
   } else if (!(dev->pdev->ext_feature_bits3 & KVK_EXT_FEAT3_QUERY_SHADOW)) {
      qp->shadow_miss = "feature";
   } else if (!qp->query_count || qp->query_count > KS_QUERY_SHADOW_MAX) {
      qp->shadow_miss = "pool_size";
   } else {
      uint32_t sbytes = pCreateInfo->queryCount * (uint32_t)sizeof(struct kvk_query_shadow_entry);
      struct kvk_query_shadow_entry *scpu = NULL;
      if (ks_query_shadow_alloc(dev->ctx, sbytes, &shadow_region, &shadow_offset, &scpu)) {
         qp->written_commit = calloc(pCreateInfo->queryCount, sizeof(uint64_t));
         qp->written_queue = calloc(pCreateInfo->queryCount, sizeof(uint8_t));
         qp->query_state = calloc(pCreateInfo->queryCount, sizeof(uint8_t));
         if (qp->written_commit && qp->written_queue && qp->query_state) {
            qp->shadow = scpu;
            qp->shadow_offset = shadow_offset;
            qp->shadow_bytes = sbytes;
         } else {
            free(qp->written_commit);
            free(qp->written_queue);
            free(qp->query_state);
            qp->written_commit = NULL;
            qp->written_queue = NULL;
            qp->query_state = NULL;
            ks_query_shadow_free(dev->ctx, shadow_offset, sbytes);
            qp->shadow_miss = "metadata_alloc";
         }
      } else {
         qp->shadow_miss = "shadow_alloc";
      }
   }

   if (qp->shadow) {
      struct kvk_op_create_query_pool_shadow op = {
         .base = {
            .hdr = { .op = KVK_OP_CREATE_QUERY_POOL,
                     .flags = KVK_QP_FLAG_SHADOW,
                     .size = sizeof(op) },
            .dev_id = dev->id,
            .pool_id = qp->id,
            .flags = pCreateInfo->flags,
            .query_type = pCreateInfo->queryType,
            .query_count = pCreateInfo->queryCount,
            .pipeline_stats = pCreateInfo->pipelineStatistics,
         },
         .shadow_region = shadow_region,
         .shadow_offset = shadow_offset,
      };
      ks_call_async(dev->ctx, &op, sizeof(op), false);
   } else {
      struct kvk_op_create_query_pool op = {
         .hdr = { .op = KVK_OP_CREATE_QUERY_POOL, .flags = 0, .size = sizeof(op) },
         .dev_id = dev->id,
         .pool_id = qp->id,
         .flags = pCreateInfo->flags,
         .query_type = pCreateInfo->queryType,
         .query_count = pCreateInfo->queryCount,
         .pipeline_stats = pCreateInfo->pipelineStatistics,
      };
      ks_call_async(dev->ctx, &op, sizeof(op), false);
   }

   *pQueryPool = ks_query_pool_to_handle(qp);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ks_DestroyQueryPool(VkDevice _device,
                    VkQueryPool _queryPool,
                    const VkAllocationCallbacks *pAllocator)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_query_pool, qp, _queryPool);
   if (!qp)
      return;

   ks_send_destroy(dev->ctx, KVK_OP_DESTROY_QUERY_POOL, dev->id, qp->id);
   ks_free_id(dev->ctx, qp->id);
   if (qp->shadow) {
      ks_query_shadow_free(dev->ctx, qp->shadow_offset, qp->shadow_bytes);
      qp->shadow = NULL;
   }
   free(qp->written_commit);
   free(qp->written_queue);
   free(qp->query_state);
   mtx_destroy(&qp->lock);
   vk_object_free(&dev->vk, pAllocator, qp);
}

static inline void
ks_write_query_val(void *dst, uint32_t idx, bool is64, uint64_t val)
{
   if (is64) {
      uint64_t *d64 = dst;
      d64[idx] = val;
   } else {
      uint32_t *d32 = dst;
      d32[idx] = (uint32_t)val;
   }
}

/* The host publishes the value before done_commit, and can publish a later
 * commit for a group of submissions. An old value survives a pool reset. */
static inline bool
ks_query_ready(const struct ks_query_pool *qp, uint32_t q)
{
   return qp->query_state[q] == KS_QUERY_STATE_WRITTEN &&
          qp->written_commit[q] != 0 &&
          KS_LOAD_ACQ(&qp->shadow[q].done_commit) >= qp->written_commit[q];
}

/* VK_INCOMPLETE here means that the entire range needs the native driver.
 * In particular, never combine a partial host reply with a local prefix. */
static VkResult
ks_query_local(struct ks_ctx *ctx, struct ks_query_pool *qp, uint32_t first,
               uint32_t count, uint8_t *data, size_t stride,
               VkQueryResultFlags flags, struct ks_query_sample *s)
{
   const bool is64 = flags & VK_QUERY_RESULT_64_BIT;
   const bool avail = flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT;
   const bool wait = flags & VK_QUERY_RESULT_WAIT_BIT;
   const bool partial = flags & VK_QUERY_RESULT_PARTIAL_BIT;
   const bool poll = !wait && !partial;
   uint64_t commits[KOSM_MAX_QUEUES];
   if (wait && !partial)
      memset(commits, 0, sizeof(commits));

   bool missing = false, no_writer = false, bad_queue = false;
   mtx_lock(&qp->lock);
   for (uint32_t i = 0; i < count; i++) {
      const uint32_t q = first + i;
      const bool ready = ks_query_ready(qp, q);
      if (ready) {
         if (s)
            s->ready++;
      } else {
         missing = true;
         if (qp->query_state[q] != KS_QUERY_STATE_WRITTEN || !qp->written_commit[q]) {
            no_writer = true;
            if (s)
               s->unwritten++;
         } else {
            if (s)
               s->pending++;
            if (wait && !partial) {
               uint32_t qi = qp->written_queue[q];
               if (qi >= KOSM_MAX_QUEUES || qi >= ctx->hdr->queues)
                  bad_queue = true;
               else
                  commits[qi] = MAX2(commits[qi], qp->written_commit[q]);
            }
         }
         if (!s && !poll && (partial || no_writer || bad_queue))
            break;
      }
      if (poll) {
         void *dst = data + i * stride;
         if (ready)
            ks_write_query_val(dst, 0, is64, qp->shadow[q].value);
         if (avail)
            ks_write_query_val(dst, 1, is64, ready);
      }
   }

   if (poll) {
      mtx_unlock(&qp->lock);
      if (s)
         s->reason = missing ? "local_not_ready" : "local";
      if (missing && !ks_ctx_ok(ctx))
         return VK_ERROR_DEVICE_LOST;
      return missing ? VK_NOT_READY : VK_SUCCESS;
   }

   /* PARTIAL permits the native value while in flight. Only an entirely
    * available range has exactly the same results in the shadow. */
   if (missing) {
      mtx_unlock(&qp->lock);
      if (partial || no_writer || bad_queue) {
         if (s)
            s->reason = partial ? (no_writer ? "partial_unwritten" : "partial_pending") :
                        no_writer ? "wait_unwritten" : "wait_queue";
         return VK_INCOMPLETE;
      }
      for (uint32_t qi = 0; qi < KOSM_MAX_QUEUES; qi++) {
         if (!commits[qi])
            continue;
         int ret = ks_wait_timed(ctx, KOSM_WAIT_QUEUE, qi, commits[qi],
                                 5000000000ll, s ? &s->queue : NULL);
         if (ret != 0) {
            if (s)
               s->reason = ret == -EIO ? "wait_lost" : "wait_timeout";
            return ret == -EIO ? VK_ERROR_DEVICE_LOST : VK_INCOMPLETE;
         }
      }

      /* The pool can have been reset or reused while the lock was dropped.
       * completed[] alone does not guarantee a shadow entry was published. */
      mtx_lock(&qp->lock);
      for (uint32_t i = 0; i < count; i++) {
         if (!ks_query_ready(qp, first + i)) {
            mtx_unlock(&qp->lock);
            if (s)
               s->reason = "wait_unavailable";
            return VK_INCOMPLETE;
         }
      }
   }

   if (s)
      s->reason = missing ? "local_recheck" : "local";
   if (partial && !ks_ctx_ok(ctx)) {
      mtx_unlock(&qp->lock);
      return VK_ERROR_DEVICE_LOST;
   }
   for (uint32_t i = 0; i < count; i++) {
      void *dst = data + i * stride;
      ks_write_query_val(dst, 0, is64, qp->shadow[first + i].value);
      if (avail)
         ks_write_query_val(dst, 1, is64, 1);
   }
   mtx_unlock(&qp->lock);
   return VK_SUCCESS;
}

/* The shared reply region is reused across calls. On VK_NOT_READY its
 * untouched bytes are not the application's previous values. Ask for
 * availability on multi-query polls, then scatter only defined fields. */
static VkResult
ks_query_host(struct ks_device *dev, const struct ks_query_pool *qp,
              uint32_t first, uint32_t count, uint8_t *data, size_t stride,
              VkQueryResultFlags flags, struct ks_query_sample *s)
{
   const uint32_t width = flags & VK_QUERY_RESULT_64_BIT ? 8u : 4u;
   const uint32_t values = qp->values_per_query * width;
   const bool partial = flags & VK_QUERY_RESULT_PARTIAL_BIT;
   const bool with_avail = flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT;
   const bool poll = !(flags & (VK_QUERY_RESULT_WAIT_BIT | VK_QUERY_RESULT_PARTIAL_BIT));
   const bool wire_avail = with_avail || (poll && count > 1);
   const bool unknown = partial && !wire_avail && !(flags & VK_QUERY_RESULT_WAIT_BIT);
   const uint32_t packed = values + (wire_avail ? width : 0);
   const uint32_t per_batch = 16384u / packed;
   const uint32_t header = sizeof(struct kvk_reply_hdr);
   const uint32_t capacity = header + MIN2(count, per_batch) * packed;
   uint8_t stack_reply[512];
   uint8_t *buf = capacity <= sizeof(stack_reply) ? stack_reply : malloc(capacity);
   if (!buf)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   VkResult result = VK_SUCCESS;
   for (uint32_t done = 0; done < count; ) {
      const uint32_t batch = MIN2(per_batch, count - done);
      struct kvk_op_get_query_results op = {
         .hdr = { .op = KVK_OP_GET_QUERY_POOL_RESULTS, .size = sizeof(op) },
         .dev_id = dev->id,
         .pool_id = qp->id,
         .first_query = first + done,
         .query_count = batch,
         .data_size = batch * packed,
         .stride = packed,
         .flags = flags | (wire_avail ? VK_QUERY_RESULT_WITH_AVAILABILITY_BIT : 0),
      };
      uint32_t written = 0;
      const uint64_t start = s ? ks_now_ns() : 0;
      VkResult res = ks_call_sync_timed(dev->ctx, &op, sizeof(op), buf,
                                         header + op.data_size, &written,
                                         s ? &s->reply : NULL);
      if (s) {
         s->rpc_ns += ks_now_ns() - start;
         s->messages++;
         s->msg_not_ready += res == VK_NOT_READY;
      }
      if (res != VK_SUCCESS && res != VK_NOT_READY) {
         result = res;
         break;
      }
      if (written != header + op.data_size) {
         result = VK_ERROR_DEVICE_LOST;
         break;
      }
      if (res == VK_NOT_READY)
         result = VK_NOT_READY;

      const bool inspect_avail = s && wire_avail && (partial || res == VK_NOT_READY);
      if (s && !inspect_avail) {
         if (unknown)
            s->host_unknown += batch;
         else if (res == VK_SUCCESS)
            s->host_ready += batch;
         else
            s->host_unavailable += batch;
      }

      /* Keep the single copy for densely packed, fully defined replies.
       * Only PARTIAL with availability needs per-entry stats on success. */
      if (res == VK_SUCCESS && !inspect_avail && with_avail == wire_avail &&
          (batch == 1 || stride == packed)) {
         memcpy(data + done * stride, buf + header, op.data_size);
         done += batch;
         continue;
      }

      for (uint32_t i = 0; i < batch; i++) {
         const uint8_t *src = buf + header + i * packed;
         uint8_t *dst = data + (done + i) * stride;
         uint64_t ready = res == VK_SUCCESS;
         if (wire_avail && (inspect_avail || res == VK_NOT_READY)) {
            ready = 0;
            memcpy(&ready, src + values, width);
         }
         if (inspect_avail) {
            s->host_ready += ready != 0;
            s->host_unavailable += ready == 0;
         }
         if (ready || partial)
            memcpy(dst, src, values);
         if (with_avail)
            memcpy(dst + values, src + values, width);
      }
      done += batch;
   }
   if (buf != stack_reply)
      free(buf);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_GetQueryPoolResults(VkDevice _device,
                       VkQueryPool _queryPool,
                       uint32_t firstQuery,
                       uint32_t queryCount,
                       size_t dataSize,
                       void *pData,
                       VkDeviceSize stride,
                       VkQueryResultFlags flags)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_query_pool, qp, _queryPool);

   struct ks_query_sample sample, *s = dev->ctx->query_stats ? &sample : NULL;
   const uint64_t start = s ? ks_now_ns() : 0;
   if (s)
      *s = (struct ks_query_sample){0};

   VkResult result = VK_SUCCESS;
   const size_t width = flags & VK_QUERY_RESULT_64_BIT ? 8u : 4u;
   const size_t row = width * (qp->values_per_query +
                               !!(flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT));
   if (!queryCount || !dataSize) {
      if (s)
         s->reason = "empty";
   } else if (!pData || firstQuery >= qp->query_count ||
              queryCount > qp->query_count - firstQuery || !row ||
              row > dataSize ||
              (queryCount > 1 && stride > (dataSize - row) / (queryCount - 1))) {
      if (s)
         s->reason = "invalid_range";
      result = VK_ERROR_UNKNOWN;
   } else {
      result = VK_INCOMPLETE;
      if (!qp->shadow) {
         if (s)
            s->reason = qp->shadow_miss ? qp->shadow_miss : "no_shadow";
      } else if ((flags & VK_QUERY_RESULT_PARTIAL_BIT) &&
                 qp->query_type != VK_QUERY_TYPE_OCCLUSION) {
         if (s)
            s->reason = "partial_type";
      } else {
         result = ks_query_local(dev->ctx, qp, firstQuery, queryCount, pData,
                                 stride, flags, s);
      }
      if (result == VK_INCOMPLETE)
         result = ks_query_host(dev, qp, firstQuery, queryCount, pData, stride, flags, s);
   }

   if (s)
      ks_query_record(dev->ctx, qp, flags, queryCount, result, s, start);
   return result;
}

VKAPI_ATTR void VKAPI_CALL
ks_ResetQueryPool(VkDevice _device,
                  VkQueryPool _queryPool,
                  uint32_t firstQuery,
                  uint32_t queryCount)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_query_pool, qp, _queryPool);
   if (!qp || queryCount == 0)
      return;

   if (qp->shadow && firstQuery < qp->query_count) {
      uint32_t end = MIN2(qp->query_count, firstQuery + queryCount);
      mtx_lock(&qp->lock);
      for (uint32_t q = firstQuery; q < end; q++) {
         qp->query_state[q] = KS_QUERY_STATE_RESET;
         qp->written_commit[q] = 0;
      }
      mtx_unlock(&qp->lock);
   }

   struct kvk_op_reset_query_pool op = {
      .hdr = { .op = KVK_OP_RESET_QUERY_POOL, .flags = 0, .size = sizeof(op) },
      .dev_id = dev->id,
      .pool_id = qp->id,
      .first_query = firstQuery,
      .query_count = queryCount,
   };
   ks_call_async(dev->ctx, &op, sizeof(op), false);
}
