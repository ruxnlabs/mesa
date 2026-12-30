/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#include "ks_private.h"

#include <stdlib.h>
#include <string.h>

#include "vk_extensions.h"
#include "wsi_common_entrypoints.h"

static bool
ks_ext_supported_by_host(const struct ks_physical_device *pdev, const char *name)
{
   for (int j = 0; j < VK_DEVICE_EXTENSION_COUNT; j++) {
      if (strcmp(name, vk_device_extensions[j].extensionName) == 0)
         return pdev->host_extensions.extensions[j];
   }
   return false;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
ks_GetDeviceProcAddr(VkDevice _device, const char *pName)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   return vk_device_get_proc_addr(&dev->vk, pName);
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_CreateDevice(VkPhysicalDevice physicalDevice,
                const VkDeviceCreateInfo *pCreateInfo,
                const VkAllocationCallbacks *pAllocator,
                VkDevice *pDevice)
{
   KS_FROM_HANDLE(ks_physical_device, pdev, physicalDevice);
   const VkAllocationCallbacks *alloc =
      pAllocator ? pAllocator : &pdev->instance->vk.alloc;

   struct ks_device *dev =
      vk_zalloc(alloc, sizeof(*dev), 8, VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!dev)
      return vk_error(pdev, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct vk_device_dispatch_table dispatch_table;
   vk_device_dispatch_table_from_entrypoints(&dispatch_table,
                                             &ks_device_entrypoints, true);
   vk_device_dispatch_table_from_entrypoints(&dispatch_table,
                                             &wsi_device_entrypoints, false);

   VkResult result = vk_device_init(&dev->vk, &pdev->vk, &dispatch_table,
                                    pCreateInfo, alloc);
   if (result != VK_SUCCESS) {
      vk_free(alloc, dev);
      return result;
   }

   dev->pdev = pdev;
   dev->ctx = &pdev->ctx;
   mtx_init(&dev->slab_lock, mtx_plain);
   list_inithead(&dev->mem_slabs);

   uint32_t queue_family_index = 0;
   uint32_t queue_count = 1;
   VkDeviceQueueCreateInfo default_qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = 0,
      .queueCount = 1,
   };
   const VkDeviceQueueCreateInfo *qci = &default_qci;
   if (pCreateInfo->queueCreateInfoCount > 0 && pCreateInfo->pQueueCreateInfos) {
      qci = &pCreateInfo->pQueueCreateInfos[0];
      queue_family_index = qci->queueFamilyIndex;
      queue_count = qci->queueCount ? qci->queueCount : 1;
   }

   dev->id = ks_alloc_id(dev->ctx);
   if (dev->id == KVK_ID_NONE) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_device;
   }

   /* Reserve contiguous queue IDs (queue_id + i for i = 0..queue_count-1) */
   uint32_t base_queue_id = KVK_ID_NONE;
   if (queue_count == 1) {
      base_queue_id = ks_alloc_id(dev->ctx);
   } else {
      mtx_lock(&dev->ctx->id_lock);
      if (dev->ctx->next_id + queue_count - 1 <= KVK_ID_MAX) {
         base_queue_id = dev->ctx->next_id;
         dev->ctx->next_id += queue_count;
      }
      mtx_unlock(&dev->ctx->id_lock);
   }
   if (base_queue_id == KVK_ID_NONE) {
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_dev_id;
   }

   /* Extract enabled VkPhysicalDeviceFeatures (from pEnabledFeatures or Features2 in pNext) */
   const VkPhysicalDeviceFeatures *enabled_features = pCreateInfo->pEnabledFeatures;
   if (!enabled_features) {
      vk_foreach_struct_const(sType, ext, pCreateInfo->pNext) {
         if (sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2) {
            const VkPhysicalDeviceFeatures2 *f2 = ext;
            enabled_features = &f2->features;
            break;
         }
      }
   }

   /* Pack KVK_OP_CREATE_DEVICE record */
   uint8_t inline_buf[1024];
   struct ks_buf_builder bb;
   ks_bb_init(&bb, inline_buf, sizeof(inline_buf));

   uint32_t host_ext_count = 0;
   uint32_t ext_bytes = 0;
   for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; i++) {
      const char *name = pCreateInfo->ppEnabledExtensionNames[i];
      if (!ks_ext_supported_by_host(pdev, name))
         continue;
      host_ext_count++;
      ext_bytes += (uint32_t)strlen(name) + 1u;
   }
   uint32_t ext_padded = align(ext_bytes, 4);

   struct kvk_op_create_device op = {
      .hdr = { .op = KVK_OP_CREATE_DEVICE, .flags = 0, .size = 0 },
      .dev_id = dev->id,
      .queue_id = base_queue_id,
      .queue_family_index = queue_family_index,
      .queue_count = queue_count,
      .enabled_ext_count = host_ext_count,
      .enabled_ext_bytes = ext_padded,
      .has_features = enabled_features ? 1u : 0u,
      .features_bytes = enabled_features ? (uint32_t)sizeof(VkPhysicalDeviceFeatures) : 0u,
   };
   ks_bb_append(&bb, &op, sizeof(op), inline_buf);

   for (uint32_t i = 0; i < pCreateInfo->enabledExtensionCount; i++) {
      const char *name = pCreateInfo->ppEnabledExtensionNames[i];
      if (!ks_ext_supported_by_host(pdev, name))
         continue;
      ks_bb_append(&bb, name, (uint32_t)strlen(name) + 1u, inline_buf);
   }
   ks_bb_pad4(&bb, inline_buf);

   if (enabled_features) {
      ks_bb_append(&bb, enabled_features, sizeof(*enabled_features), inline_buf);
      ks_bb_pad4(&bb, inline_buf);
   }

   if (bb.oom) {
      ks_bb_fini(&bb, inline_buf);
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_queue_ids;
   }

   struct kvk_rec_hdr *rh = (struct kvk_rec_hdr *)bb.data;
   rh->size = bb.size;

   struct kvk_reply_hdr reply = {0};
   result = ks_call_sync(dev->ctx, bb.data, bb.size, &reply, sizeof(reply), NULL);
   ks_bb_fini(&bb, inline_buf);

   if (result != VK_SUCCESS)
      goto fail_queue_ids;

   dev->queues = vk_zalloc(alloc, sizeof(*dev->queues) * queue_count, 8,
                           VK_SYSTEM_ALLOCATION_SCOPE_DEVICE);
   if (!dev->queues) {
      ks_send_destroy(dev->ctx, KVK_OP_DESTROY_DEVICE, dev->id, dev->id);
      ks_ring_publish(dev->ctx);
      result = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto fail_queue_ids;
   }
   dev->queue_count = queue_count;

   for (uint32_t i = 0; i < queue_count; i++) {
      struct ks_queue *q = &dev->queues[i];
      result = vk_queue_init(&q->vk, &dev->vk, qci, i);
      if (result != VK_SUCCESS) {
         for (uint32_t j = 0; j < i; j++)
            vk_queue_finish(&dev->queues[j].vk);
         vk_free(alloc, dev->queues);
         ks_send_destroy(dev->ctx, KVK_OP_DESTROY_DEVICE, dev->id, dev->id);
         ks_ring_publish(dev->ctx);
         goto fail_queue_ids;
      }
      q->dev = dev;
      q->id = base_queue_id + i;
      q->queue_index = 0;
      q->commit_no = 0;
   }

   *pDevice = ks_device_to_handle(dev);
   return VK_SUCCESS;

fail_queue_ids:
   for (uint32_t i = 0; i < queue_count; i++)
      ks_free_id(dev->ctx, base_queue_id + i);
fail_dev_id:
   ks_free_id(dev->ctx, dev->id);
fail_device:
   mtx_destroy(&dev->slab_lock);
   vk_device_finish(&dev->vk);
   vk_free(alloc, dev);
   return result;
}

VKAPI_ATTR void VKAPI_CALL
ks_DestroyDevice(VkDevice _device, const VkAllocationCallbacks *pAllocator)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   if (!dev)
      return;

   const VkAllocationCallbacks *alloc =
      pAllocator ? pAllocator : &dev->vk.alloc;

   ks_DeviceWaitIdle(_device);
   ks_device_memory_fini(dev);

   uint64_t pos = ks_send_destroy(dev->ctx, KVK_OP_DESTROY_DEVICE, dev->id, dev->id);
   ks_ring_publish(dev->ctx);
   ks_wait_consumed(dev->ctx, pos);

   for (uint32_t i = 0; i < dev->queue_count; i++) {
      ks_free_id(dev->ctx, dev->queues[i].id);
      vk_queue_finish(&dev->queues[i].vk);
   }
   vk_free(alloc, dev->queues);

   ks_free_id(dev->ctx, dev->id);
   mtx_destroy(&dev->slab_lock);
   vk_device_finish(&dev->vk);
   vk_free(alloc, dev);
}

VKAPI_ATTR void VKAPI_CALL
ks_GetDeviceQueue(VkDevice _device,
                  uint32_t queueFamilyIndex,
                  uint32_t queueIndex,
                  VkQueue *pQueue)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   if (queueIndex < dev->queue_count)
      *pQueue = ks_queue_to_handle(&dev->queues[queueIndex]);
   else
      *pQueue = ks_queue_to_handle(&dev->queues[0]);
}

VKAPI_ATTR void VKAPI_CALL
ks_GetDeviceQueue2(VkDevice _device,
                   const VkDeviceQueueInfo2 *pQueueInfo,
                   VkQueue *pQueue)
{
   ks_GetDeviceQueue(_device, pQueueInfo->queueFamilyIndex,
                     pQueueInfo->queueIndex, pQueue);
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_QueueWaitIdle(VkQueue _queue)
{
   KS_FROM_HANDLE(ks_queue, q, _queue);
   struct ks_ctx *ctx = q->dev->ctx;

   ks_ring_publish(ctx);
   if (q->commit_no == 0)
      return ks_ctx_ok(ctx) ? VK_SUCCESS : VK_ERROR_DEVICE_LOST;

   int ret = ks_wait_nopub(ctx, KOSM_WAIT_QUEUE, q->queue_index, q->commit_no, -1);
   return ret == 0 ? VK_SUCCESS : VK_ERROR_DEVICE_LOST;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_DeviceWaitIdle(VkDevice _device)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   VkResult res = VK_SUCCESS;
   for (uint32_t i = 0; i < dev->queue_count; i++) {
      VkResult r = ks_QueueWaitIdle(ks_queue_to_handle(&dev->queues[i]));
      if (r != VK_SUCCESS)
         res = r;
   }
   return res;
}
