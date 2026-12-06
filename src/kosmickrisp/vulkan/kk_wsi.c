/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_wsi.h"
#include "kk_cmd_buffer.h"
#include "kk_device.h"
#include "kk_dispatch_trampolines.h"
#include "kk_entrypoints.h"
#include "kk_image.h"
#include "kk_instance.h"
#include "wsi_common.h"
#include "wsi_common_entrypoints.h"
#if KK_PVG
#include "wsi_common_drm.h"
#endif

#include "kosmickrisp/bridge/mtl_bridge.h"

#include "util/os_time.h"
#if KK_PVG
#include "util/simple_mtx.h"
#include "vk_util.h"
#endif

static PFN_vkVoidFunction
kk_instance_get_proc_addr_unchecked(const struct vk_instance *instance,
                                    const char *name)
{
   PFN_vkVoidFunction func;

   if (instance == NULL || name == NULL)
      return NULL;

   func = vk_instance_dispatch_table_get(&instance->dispatch_table, name);
   if (func != NULL)
      return func;

   func = vk_physical_device_dispatch_table_get(&kk_physical_device_trampolines,
                                                name);
   if (func != NULL)
      return func;

   func = vk_device_dispatch_table_get(&kk_device_trampolines, name);
   if (func != NULL)
      return func;

   return NULL;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
kk_wsi_proc_addr(VkPhysicalDevice physicalDevice, const char *pName)
{
   VK_FROM_HANDLE(kk_physical_device, pdev, physicalDevice);
   return kk_instance_get_proc_addr_unchecked(pdev->vk.instance, pName);
}

static VkResult
kk_bind_drawable_to_vkimage(VkImage vk_image, void *drawable)
{
   VK_FROM_HANDLE(kk_image, image, vk_image);
   mtl_texture *texture = mtl_drawable_get_texture(drawable);

   /* This should only be called for swapchain binding. */
   assert(image->plane_count == 1);
   struct kk_image_plane *plane = &image->planes[0];
   if (plane->mtl_handle)
      mtl_release(plane->mtl_handle);
   if (plane->mtl_handle_array)
      mtl_release(plane->mtl_handle_array);
   plane->mtl_handle = mtl_retain(texture);
   plane->mtl_handle_array = NULL;
   plane->addr = mtl_texture_get_gpu_resource_id(texture);

   return VK_SUCCESS;
}

static void
kk_wsi_cmd_blit_image(VkCommandBuffer vk_cmd, const VkBlitImageInfo2 *blit_info,
                      bool opaque_alpha)
{
   VK_FROM_HANDLE(kk_image, src, blit_info->srcImage);

   /* The blit samples the source through a view the meta path creates for
    * itself, and that view is where the alpha gets dropped. The value is a
    * property of the swapchain, so it never changes for a given image. */
   src->wsi_opaque_alpha = opaque_alpha;

   kk_CmdBlitImage2(vk_cmd, blit_info);
}

static void
kk_encode_drawable_present(VkCommandBuffer vk_cmd, void *drawable)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, vk_cmd);
   mtl_retain(drawable);
   cmd->drawable = drawable;
}

static void *
kk_get_mtl4_command_queue(VkDevice device)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   if (dev->has_queue) {
      return dev->queue.mtl_handle;
   }

   return NULL;
}

static struct vk_queue *
kk_get_blit_queue(VkDevice device)
{
   /* We only have one queue, so just return that one. */
   VK_FROM_HANDLE(kk_device, dev, device);
   if (!dev->has_queue)
      return NULL;

   return &dev->queue.vk;
}

#if KK_PVG
static PFN_vkGetPhysicalDeviceFormatProperties kk_wsi_format_properties_next;

/* What the window system may make a swapchain image of: a surface, which is
 * BGRA8 alone, as unorm or as sRGB. Wayland's lists every format the compositor takes that
 * can be rendered to, and vkcube took the first, RGBA16F, which the bridge
 * cannot give the compositor. */
static VKAPI_ATTR void VKAPI_CALL
kk_wsi_format_properties(VkPhysicalDevice physicalDevice, VkFormat format,
                         VkFormatProperties *props)
{
   kk_wsi_format_properties_next(physicalDevice, format, props);
   if (format != VK_FORMAT_B8G8R8A8_UNORM && format != VK_FORMAT_B8G8R8A8_SRGB)
      props->optimalTilingFeatures &= ~VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
}

/* Whether a DRM file of the window system's is the device the bridge draws
 * through. The common code's own answer compares the file's PCI address with
 * VK_EXT_pci_bus_info's, which this driver has not, so with zeros, and X11's
 * swapchain, which asks this of the server's DRI3 device, took every window
 * for one of another GPU: each frame copied into a buffer whose rows are
 * padded to 256 bytes, and a dma-buf of padded rows is no surface, so the
 * server could not take it in. */
static bool
kk_wsi_can_present_on_device(VkPhysicalDevice physicalDevice, int fd)
{
   VK_FROM_HANDLE(kk_physical_device, pdev, physicalDevice);
   int ours = mtl_device_get_drm_fd(pdev->mtl_dev_handle);

   return ours >= 0 && wsi_common_drm_devices_equal(fd, ours);
}

/* The window system's two calls a frame's story hangs on, taken here only to
 * tell the bridge's scope (bridge/pvg/pvg_scope.h): a swapchain made, and
 * each present with what the window system answered. The common code does
 * the work. */
VKAPI_ATTR VkResult VKAPI_CALL
kk_CreateSwapchainKHR(VkDevice device,
                      const VkSwapchainCreateInfoKHR *pCreateInfo,
                      const VkAllocationCallbacks *pAllocator,
                      VkSwapchainKHR *pSwapchain)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   mtl_device_note_swapchain_asked(dev->mtl_handle, pCreateInfo->imageFormat,
                                   pCreateInfo->imageColorSpace,
                                   pCreateInfo->imageUsage, pCreateInfo->flags,
                                   pCreateInfo->presentMode);
   VkResult result =
      wsi_CreateSwapchainKHR(device, pCreateInfo, pAllocator, pSwapchain);
   mtl_device_note_swapchain(dev->mtl_handle, pCreateInfo->imageExtent.width,
                             pCreateInfo->imageExtent.height,
                             pCreateInfo->minImageCount, result);
   return result;
}

/* The last presents that had an id, with when their call began: a wait that
 * finds its id there says how long that took, which is what a program that
 * waits for its presents (VK_KHR_present_wait) is held by. Only for the
 * scope; a present that falls out of the table is not timed. */
static struct {
   VkSwapchainKHR swapchain;
   uint64_t id;
   uint64_t ns;
} kk_presents_with_id[16];
static uint32_t kk_presents_with_id_next;
static simple_mtx_t kk_presents_with_id_lock = SIMPLE_MTX_INITIALIZER;

static uint32_t
kk_note_present_ids(const VkPresentInfoKHR *info, uint64_t ns)
{
   const VkPresentIdKHR *ids = vk_find_struct_const(info->pNext, PRESENT_ID_KHR);
   const VkPresentId2KHR *ids2 =
      vk_find_struct_const(info->pNext, PRESENT_ID_2_KHR);
   uint32_t with_id = 0;

   for (uint32_t i = 0; i < info->swapchainCount; i++) {
      uint64_t id = 0;
      if (ids && ids->pPresentIds && i < ids->swapchainCount)
         id = ids->pPresentIds[i];
      if (!id && ids2 && ids2->pPresentIds && i < ids2->swapchainCount)
         id = ids2->pPresentIds[i];
      if (!id)
         continue;
      with_id++;
      simple_mtx_lock(&kk_presents_with_id_lock);
      uint32_t at =
         kk_presents_with_id_next++ % ARRAY_SIZE(kk_presents_with_id);
      kk_presents_with_id[at].swapchain = info->pSwapchains[i];
      kk_presents_with_id[at].id = id;
      kk_presents_with_id[at].ns = ns;
      simple_mtx_unlock(&kk_presents_with_id_lock);
   }
   return with_id;
}

/* When the present of this id began, once: 0 if it is not in the table. */
static uint64_t
kk_take_present_id(VkSwapchainKHR swapchain, uint64_t id)
{
   uint64_t ns = 0;
   simple_mtx_lock(&kk_presents_with_id_lock);
   for (uint32_t i = 0; i < ARRAY_SIZE(kk_presents_with_id); i++) {
      if (kk_presents_with_id[i].swapchain == swapchain &&
          kk_presents_with_id[i].id == id) {
         ns = kk_presents_with_id[i].ns;
         kk_presents_with_id[i].swapchain = VK_NULL_HANDLE;
         break;
      }
   }
   simple_mtx_unlock(&kk_presents_with_id_lock);
   return ns;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_QueuePresentKHR(VkQueue _queue, const VkPresentInfoKHR *pPresentInfo)
{
   VK_FROM_HANDLE(vk_queue, queue, _queue);
   struct kk_device *dev =
      container_of(queue->base.device, struct kk_device, vk);
   uint64_t start = os_time_get_nano();
   uint32_t with_id = kk_note_present_ids(pPresentInfo, start);
   void *in = mtl_device_wait_begin(dev->mtl_handle, MTL_DEVICE_WAIT_PRESENT,
                                    pPresentInfo->swapchainCount);
   VkResult result = wsi_QueuePresentKHR(_queue, pPresentInfo);
   mtl_device_wait_end(dev->mtl_handle, in);
   mtl_device_note_call(dev->mtl_handle, MTL_DEVICE_WAIT_PRESENT,
                        os_time_get_nano() - start);
   mtl_device_note_present(dev->mtl_handle, pPresentInfo->swapchainCount,
                           result);
   mtl_device_note_present_time(dev->mtl_handle, os_time_get_nano() - start,
                                with_id);
   return result;
}

/* The wait for a present's id, said to the scope as a wait and counted: how
 * many, how long, how many ran out, and how long after its present's call
 * an id was found there. */
static VkResult
kk_wait_for_present(struct kk_device *dev, VkSwapchainKHR swapchain,
                    uint64_t id, uint64_t timeout,
                    VkResult (VKAPI_PTR *wait)(VkDevice, VkSwapchainKHR, uint64_t,
                                               uint64_t))
{
   uint64_t start = os_time_get_nano();
   void *in = timeout ? mtl_device_wait_begin(dev->mtl_handle,
                                              MTL_DEVICE_WAIT_PRESENT_ID, id)
                      : NULL;
   VkResult result = wait(kk_device_to_handle(dev), swapchain, id, timeout);
   mtl_device_wait_end(dev->mtl_handle, in);
   uint64_t end = os_time_get_nano();
   uint64_t began = result == VK_SUCCESS ? kk_take_present_id(swapchain, id) : 0;
   mtl_device_note_present_wait(dev->mtl_handle, end - start,
                                result == VK_TIMEOUT,
                                began && end > began ? end - began : 0);
   return result;
}

static VkResult
kk_wait_for_present2(VkDevice device, VkSwapchainKHR swapchain, uint64_t id,
                     uint64_t timeout)
{
   const VkPresentWait2InfoKHR info = {
      .sType = VK_STRUCTURE_TYPE_PRESENT_WAIT_2_INFO_KHR,
      .presentId = id,
      .timeout = timeout,
   };
   return wsi_WaitForPresent2KHR(device, swapchain, &info);
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_WaitForPresentKHR(VkDevice device, VkSwapchainKHR swapchain,
                     uint64_t presentId, uint64_t timeout)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   return kk_wait_for_present(dev, swapchain, presentId, timeout,
                              wsi_WaitForPresentKHR);
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_WaitForPresent2KHR(VkDevice device, VkSwapchainKHR swapchain,
                      const VkPresentWait2InfoKHR *pPresentWait2Info)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   return kk_wait_for_present(dev, swapchain, pPresentWait2Info->presentId,
                              pPresentWait2Info->timeout,
                              kk_wait_for_present2);
}

/* And the one a thread can sleep in for an image, said to the scope as a
 * wait (kk_sync.c has the others); vkAcquireNextImageKHR comes here through
 * the common code. */
VKAPI_ATTR VkResult VKAPI_CALL
kk_AcquireNextImage2KHR(VkDevice device,
                        const VkAcquireNextImageInfoKHR *pAcquireInfo,
                        uint32_t *pImageIndex)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   void *in = pAcquireInfo->timeout
                 ? mtl_device_wait_begin(dev->mtl_handle,
                                         MTL_DEVICE_WAIT_ACQUIRE, 0)
                 : NULL;
   VkResult result = wsi_AcquireNextImage2KHR(device, pAcquireInfo, pImageIndex);
   mtl_device_wait_end(dev->mtl_handle, in);
   return result;
}
#endif

VkResult
kk_init_wsi(struct kk_physical_device *pdev)
{
   struct wsi_device_options wsi_options = {.sw_device = false};
   struct wsi_device *wsi = &pdev->wsi_device;
   VkResult result =
      wsi_device_init(wsi, kk_physical_device_to_handle(pdev), kk_wsi_proc_addr,
                      &pdev->vk.instance->alloc,
#if DETECT_OS_APPLE
                      0u,   // Not relevant for metal wsi
#else
                      /* The card node, or -1: 0 would be read as a DRM file
                       * and VK_KHR_display's calls fail on it. */
                      pdev->master_fd,
#endif
                      NULL, // Not relevant for metal
                      &wsi_options);
   if (result != VK_SUCCESS)
      return result;

#if KK_PVG
   kk_wsi_format_properties_next = wsi->GetPhysicalDeviceFormatProperties;
   wsi->GetPhysicalDeviceFormatProperties = kk_wsi_format_properties;
   /* Swapchain images of the LINEAR modifier, which are surfaces, and which
    * a compositor takes in as LINEAR; with no modifier they went out as
    * DRM_FORMAT_MOD_INVALID, which Zink in weston takes in as linear tiling,
    * which there is none of. */
   wsi->supports_modifiers = true;
   wsi->can_present_on_device = kk_wsi_can_present_on_device;
#endif

   /* With the bridge of the Linux guest, a semaphore exported as SYNC_FD
    * is a sync_file of the kernel driver (kk_sync_file_type), so Mesa's
    * window system moves fences through the dma-buf. The kernel driver
    * also puts each queued submit's fence on the surfaces it writes. */

   wsi->metal.bind_drawable_to_vkimage = kk_bind_drawable_to_vkimage;
   wsi->metal.encode_drawable_present = kk_encode_drawable_present;
   wsi->metal.cmd_blit_image = kk_wsi_cmd_blit_image;
   wsi->metal.get_mtl4_command_queue = kk_get_mtl4_command_queue;
   wsi->get_blit_queue = kk_get_blit_queue;

   pdev->vk.wsi_device = wsi;

   return result;
}

void
kk_finish_wsi(struct kk_physical_device *pdev)
{
   pdev->vk.wsi_device = NULL;
   wsi_device_finish(&pdev->wsi_device, &pdev->vk.instance->alloc);
}
