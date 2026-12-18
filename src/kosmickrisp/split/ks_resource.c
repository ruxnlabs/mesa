/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#include "ks_private.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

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

   buf->bda = 0;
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
   mtx_init(&qp->lock, mtx_plain);

   uint32_t shadow_region = 0, shadow_offset = 0;
   bool use_shadow =
      (dev->pdev->ext_feature_bits3 & KVK_EXT_FEAT3_QUERY_SHADOW) != 0 &&
      (pCreateInfo->queryType == VK_QUERY_TYPE_OCCLUSION ||
       pCreateInfo->queryType == VK_QUERY_TYPE_TIMESTAMP) &&
      pCreateInfo->queryCount > 0 && pCreateInfo->queryCount <= 16384u;

   if (use_shadow) {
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
            use_shadow = false;
         }
      } else {
         use_shadow = false;
      }
   }

   if (use_shadow) {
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

   if (queryCount == 0 || dataSize == 0)
      return VK_SUCCESS;

   /* Zero-sync fast path via host-populated shared-memory query shadow. */
   if (qp->shadow && pData &&
       !(flags & VK_QUERY_RESULT_PARTIAL_BIT) &&
       firstQuery < qp->query_count &&
       queryCount <= qp->query_count - firstQuery) {
      const bool is64 = (flags & VK_QUERY_RESULT_64_BIT) != 0;
      const bool with_avail = (flags & VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != 0;
      const bool wait = (flags & VK_QUERY_RESULT_WAIT_BIT) != 0;
      const size_t elem_sz = (is64 ? 8u : 4u) * (with_avail ? 2u : 1u);
      const size_t need_sz =
         (queryCount == 1u) ? elem_sz : ((size_t)(queryCount - 1u) * (size_t)stride + elem_sz);

      if (need_sz <= dataSize) {
         if (!wait) {
            bool any_not_ready = false;
            mtx_lock(&qp->lock);
            for (uint32_t i = 0; i < queryCount; i++) {
               uint32_t q = firstQuery + i;
               void *dst = (uint8_t *)pData + (size_t)i * (size_t)stride;
               bool ready = false;
               uint64_t val = 0;
               if (qp->query_state[q] == KS_QUERY_STATE_WRITTEN) {
                  uint64_t need_c = qp->written_commit[q];
                  uint64_t got_c = KS_LOAD_ACQ(&qp->shadow[q].done_commit);
                  if (got_c >= need_c) {
                     val = qp->shadow[q].value;
                     ready = true;
                  }
               }
               if (ready) {
                  ks_write_query_val(dst, 0, is64, val);
                  if (with_avail)
                     ks_write_query_val(dst, 1, is64, 1u);
               } else {
                  any_not_ready = true;
                  if (with_avail)
                     ks_write_query_val(dst, 1, is64, 0u);
               }
            }
            mtx_unlock(&qp->lock);
            if (!any_not_ready)
               return VK_SUCCESS;
            if (!ks_ctx_ok(dev->ctx))
               return VK_ERROR_DEVICE_LOST;
            return VK_NOT_READY;
         }

         /* VK_QUERY_RESULT_WAIT_BIT path: check if all queries are written & ready,
          * or wait on the owning queue's completed[] commit without a sync RPC. */
         bool can_shadow_wait = true;
         bool all_ready = true;
         uint64_t wait_commits[KOSM_MAX_QUEUES] = {0};

         mtx_lock(&qp->lock);
         for (uint32_t i = 0; i < queryCount; i++) {
            uint32_t q = firstQuery + i;
            if (qp->query_state[q] != KS_QUERY_STATE_WRITTEN) {
               can_shadow_wait = false;
               break;
            }
            uint64_t need_c = qp->written_commit[q];
            uint64_t got_c = KS_LOAD_ACQ(&qp->shadow[q].done_commit);
            if (got_c < need_c) {
               all_ready = false;
               uint32_t qi = qp->written_queue[q];
               if (qi < KOSM_MAX_QUEUES && need_c > wait_commits[qi])
                  wait_commits[qi] = need_c;
            }
         }
         if (can_shadow_wait && all_ready) {
            for (uint32_t i = 0; i < queryCount; i++) {
               uint32_t q = firstQuery + i;
               void *dst = (uint8_t *)pData + (size_t)i * (size_t)stride;
               ks_write_query_val(dst, 0, is64, qp->shadow[q].value);
               if (with_avail)
                  ks_write_query_val(dst, 1, is64, 1u);
            }
            mtx_unlock(&qp->lock);
            return VK_SUCCESS;
         }
         mtx_unlock(&qp->lock);

         if (can_shadow_wait) {
            bool wait_ok = true;
            for (uint32_t qi = 0; qi < KOSM_MAX_QUEUES; qi++) {
               if (wait_commits[qi] > 0) {
                  int ret = ks_wait(dev->ctx, KOSM_WAIT_QUEUE, qi,
                                    wait_commits[qi], 5000000000ll);
                  if (ret == -EIO)
                     return VK_ERROR_DEVICE_LOST;
                  if (ret != 0)
                     wait_ok = false;
               }
            }
            if (wait_ok) {
               mtx_lock(&qp->lock);
               bool now_ready = true;
               for (uint32_t i = 0; i < queryCount; i++) {
                  uint32_t q = firstQuery + i;
                  if (qp->query_state[q] != KS_QUERY_STATE_WRITTEN ||
                      KS_LOAD_ACQ(&qp->shadow[q].done_commit) < qp->written_commit[q]) {
                     now_ready = false;
                     break;
                  }
               }
               if (now_ready) {
                  for (uint32_t i = 0; i < queryCount; i++) {
                     uint32_t q = firstQuery + i;
                     void *dst = (uint8_t *)pData + (size_t)i * (size_t)stride;
                     ks_write_query_val(dst, 0, is64, qp->shadow[q].value);
                     if (with_avail)
                        ks_write_query_val(dst, 1, is64, 1u);
                  }
                  mtx_unlock(&qp->lock);
                  return VK_SUCCESS;
               }
               mtx_unlock(&qp->lock);
            }
         }
      }
   }

   /* Host caps a single KVK_OP_GET_QUERY_POOL_RESULTS RPC at 16384 bytes;
    * chunk larger reads transparently by stride. */
   const size_t max_chunk = 16384u;
   if (dataSize <= max_chunk || stride == 0 || queryCount <= 1) {
      struct kvk_op_get_query_results op = {
         .hdr = { .op = KVK_OP_GET_QUERY_POOL_RESULTS, .flags = 0, .size = sizeof(op) },
         .dev_id = dev->id,
         .pool_id = qp->id,
         .first_query = firstQuery,
         .query_count = queryCount,
         .data_size = (uint32_t)dataSize,
         .stride = (uint32_t)stride,
         .flags = flags,
         .pad = 0,
      };

      uint8_t stack_reply[512];
      uint32_t reply_cap = (uint32_t)sizeof(struct kvk_reply_hdr) + (uint32_t)dataSize;
      uint8_t *reply_buf = (reply_cap <= sizeof(stack_reply)) ? stack_reply : malloc(reply_cap);
      if (!reply_buf)
         return VK_ERROR_OUT_OF_HOST_MEMORY;

      uint32_t written = 0;
      VkResult res = ks_call_sync(dev->ctx, &op, sizeof(op),
                                  reply_buf, reply_cap, &written);
      if ((res == VK_SUCCESS || res == VK_NOT_READY) &&
          written > sizeof(struct kvk_reply_hdr) && pData) {
         uint32_t copy_bytes = MIN2((uint32_t)dataSize,
                                    written - (uint32_t)sizeof(struct kvk_reply_hdr));
         memcpy(pData, reply_buf + sizeof(struct kvk_reply_hdr), copy_bytes);
      }
      if (reply_buf != stack_reply)
         free(reply_buf);
      return res;
   }

   uint32_t per_batch = (uint32_t)(max_chunk / stride);
   if (per_batch == 0)
      per_batch = 1;
   uint32_t reply_cap = (uint32_t)sizeof(struct kvk_reply_hdr) + (uint32_t)max_chunk;
   uint8_t *reply_buf = malloc(reply_cap);
   if (!reply_buf)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   VkResult final_res = VK_SUCCESS;
   uint32_t done = 0;
   while (done < queryCount) {
      uint32_t batch = MIN2(per_batch, queryCount - done);
      size_t off = (size_t)done * (size_t)stride;
      size_t rem = off < dataSize ? dataSize - off : 0;
      size_t bsize = MIN2(rem, (size_t)batch * (size_t)stride);
      if (bsize == 0)
         break;
      struct kvk_op_get_query_results op = {
         .hdr = { .op = KVK_OP_GET_QUERY_POOL_RESULTS, .flags = 0, .size = sizeof(op) },
         .dev_id = dev->id,
         .pool_id = qp->id,
         .first_query = firstQuery + done,
         .query_count = batch,
         .data_size = (uint32_t)bsize,
         .stride = (uint32_t)stride,
         .flags = flags,
         .pad = 0,
      };
      uint32_t written = 0;
      VkResult res = ks_call_sync(dev->ctx, &op, sizeof(op),
                                  reply_buf,
                                  (uint32_t)sizeof(struct kvk_reply_hdr) + (uint32_t)bsize,
                                  &written);
      if ((res == VK_SUCCESS || res == VK_NOT_READY) &&
          written > sizeof(struct kvk_reply_hdr) && pData) {
         uint32_t copy_bytes = MIN2((uint32_t)bsize,
                                    written - (uint32_t)sizeof(struct kvk_reply_hdr));
         memcpy((uint8_t *)pData + off, reply_buf + sizeof(struct kvk_reply_hdr), copy_bytes);
      }
      if (res != VK_SUCCESS) {
         final_res = res;
         if (res != VK_NOT_READY)
            break;
      }
      done += batch;
   }
   free(reply_buf);
   return final_res;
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
