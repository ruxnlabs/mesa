/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#include "ks_private.h"

#include <errno.h>
#include <unistd.h>

#include "drm-uapi/dma-buf.h"
#include "util/os_file.h"
#include "wsi_common_drm.h"
#include "wsi_common_private.h"

static PFN_vkGetPhysicalDeviceFormatProperties ks_wsi_format_properties_next;

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
ks_wsi_proc_addr(VkPhysicalDevice physicalDevice, const char *pName)
{
   KS_FROM_HANDLE(ks_physical_device, pdev, physicalDevice);
   return vk_instance_get_proc_addr_unchecked(&pdev->instance->vk, pName);
}

/* Swapchains back onto pvg surfaces (4 bpp BGRA8 unorm or sRGB). Restricting
 * color attachment reporting in the WSI format query prevents Wayland from
 * selecting formats like RGBA16F that pvg surfaces cannot carry. */
static VKAPI_ATTR void VKAPI_CALL
ks_wsi_format_properties(VkPhysicalDevice physicalDevice,
                         VkFormat format,
                         VkFormatProperties *props)
{
   ks_wsi_format_properties_next(physicalDevice, format, props);
   if (format != VK_FORMAT_B8G8R8A8_UNORM && format != VK_FORMAT_B8G8R8A8_SRGB)
      props->optimalTilingFeatures &= ~VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
}

static bool
ks_wsi_can_present_on_device(VkPhysicalDevice physicalDevice, int fd)
{
   KS_FROM_HANDLE(ks_physical_device, pdev, physicalDevice);
   return pdev->ctx.drm_fd >= 0 &&
          wsi_common_drm_devices_equal(fd, pdev->ctx.drm_fd);
}

VkResult
ks_wsi_init(struct ks_physical_device *pdev)
{
   struct wsi_device_options wsi_options = {
      .sw_device = false,
      .extra_xwayland_image = true,
   };
   struct wsi_device *wsi = &pdev->wsi_device;

   VkResult result = wsi_device_init(wsi,
                                     ks_physical_device_to_handle(pdev),
                                     ks_wsi_proc_addr,
                                     &pdev->instance->vk.alloc,
                                     -1,
                                     NULL,
                                     &wsi_options);
   if (result != VK_SUCCESS)
      return result;

   ks_wsi_format_properties_next = wsi->GetPhysicalDeviceFormatProperties;
   wsi->GetPhysicalDeviceFormatProperties = ks_wsi_format_properties;

   wsi->supports_modifiers = true;
   wsi->force_bgra8_unorm_first = true;
   wsi->x11.extra_xwayland_image = true;
   wsi->can_present_on_device = ks_wsi_can_present_on_device;
   wsi->sw = false;
   wsi->wants_linear = true;

   /* Pre-seed the dma-buf sync_file probe cache (stored as result - 1) so
    * wsi_common uses SYNC_FD + DMA_BUF_IOCTL_{IMPORT,EXPORT}_SYNC_FILE on
    * surface swapchain images without running its 4 KiB non-image probe. */
   p_atomic_set(&wsi->cached_sync_file_import_export_result,
                (uint32_t)VK_SUCCESS - 1);

   pdev->vk.wsi_device = wsi;
   return VK_SUCCESS;
}

void
ks_wsi_finish(struct ks_physical_device *pdev)
{
   if (pdev->vk.wsi_device) {
      pdev->vk.wsi_device = NULL;
      wsi_device_finish(&pdev->wsi_device, &pdev->instance->vk.alloc);
   }
}

static int
ks_dmabuf_export_sync_file(int dmabuf_fd)
{
   if (dmabuf_fd < 0)
      return -1;
   struct dma_buf_export_sync_file exp = {
      .flags = DMA_BUF_SYNC_RW,
      .fd = -1,
   };
   if (ks_drm_ioctl(dmabuf_fd, DMA_BUF_IOCTL_EXPORT_SYNC_FILE, &exp) != 0)
      return -1;
   return exp.fd;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_AcquireNextImage2KHR(VkDevice _device,
                        const VkAcquireNextImageInfoKHR *pAcquireInfo,
                        uint32_t *pImageIndex)
{
   KS_FROM_HANDLE(ks_device, dev, _device);

   VkResult result = wsi_common_acquire_next_image2(
      &dev->pdev->wsi_device, _device, pAcquireInfo, pImageIndex);
   if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR)
      return result;

   if (pAcquireInfo->semaphore == VK_NULL_HANDLE &&
       pAcquireInfo->fence == VK_NULL_HANDLE)
      return result;

   VK_FROM_HANDLE(wsi_swapchain, chain, pAcquireInfo->swapchain);
   struct wsi_image *image = chain->get_wsi_image(chain, *pImageIndex);
   int sync_fd = image ? ks_dmabuf_export_sync_file(image->dma_buf_fd) : -1;

   int sem_fd = -1;
   int fence_fd = -1;
   if (sync_fd >= 0) {
      if (pAcquireInfo->semaphore != VK_NULL_HANDLE &&
          pAcquireInfo->fence != VK_NULL_HANDLE) {
         sem_fd = sync_fd;
         fence_fd = os_dupfd_cloexec(sync_fd);
         if (fence_fd < 0) {
            close(sync_fd);
            return (errno == EMFILE) ? VK_ERROR_TOO_MANY_OBJECTS
                                     : VK_ERROR_OUT_OF_HOST_MEMORY;
         }
      } else if (pAcquireInfo->semaphore != VK_NULL_HANDLE) {
         sem_fd = sync_fd;
      } else {
         fence_fd = sync_fd;
      }
   }

   if (pAcquireInfo->semaphore != VK_NULL_HANDLE) {
      const VkImportSemaphoreFdInfoKHR imp = {
         .sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
         .semaphore = pAcquireInfo->semaphore,
         .flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT,
         .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
         .fd = sem_fd,
      };
      VkResult r = ks_ImportSemaphoreFdKHR(_device, &imp);
      if (r == VK_SUCCESS) {
         sem_fd = -1;
      } else {
         result = r;
         goto out;
      }
   }

   if (pAcquireInfo->fence != VK_NULL_HANDLE) {
      const VkImportFenceFdInfoKHR imp = {
         .sType = VK_STRUCTURE_TYPE_IMPORT_FENCE_FD_INFO_KHR,
         .fence = pAcquireInfo->fence,
         .flags = VK_FENCE_IMPORT_TEMPORARY_BIT,
         .handleType = VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
         .fd = fence_fd,
      };
      VkResult r = ks_ImportFenceFdKHR(_device, &imp);
      if (r == VK_SUCCESS) {
         fence_fd = -1;
      } else {
         result = r;
         goto out;
      }
   }

out:
   if (sem_fd >= 0)
      close(sem_fd);
   if (fence_fd >= 0)
      close(fence_fd);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_QueuePresentKHR(VkQueue _queue, const VkPresentInfoKHR *pPresentInfo)
{
   KS_FROM_HANDLE(ks_queue, q, _queue);
   return wsi_common_queue_present(&q->dev->pdev->wsi_device, &q->vk, pPresentInfo);
}
