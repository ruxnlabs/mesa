/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_sync.h"

#include "kk_device.h"

#include "kosmickrisp/bridge/mtl_bridge.h"

#if KK_PVG
#include "kk_entrypoints.h"
#include "vk_common_entrypoints.h"
#include "vk_queue.h"

#include "util/libsync.h"
#include "util/os_file.h"
#include "util/os_time.h"

#include <errno.h>
#include <poll.h>
#include <unistd.h>
#endif

static VkResult
kk_timeline_init(struct vk_device *device, struct vk_sync *sync,
                 uint64_t initial_value)
{
   struct kk_sync_timeline *timeline =
      container_of(sync, struct kk_sync_timeline, base);

   struct kk_device *dev = container_of(device, struct kk_device, vk);
   timeline->mtl_handle = mtl_new_shared_event(dev->mtl_handle);
   mtl_shared_event_set_signaled_value(timeline->mtl_handle, initial_value);

   return VK_SUCCESS;
}

static void
kk_timeline_finish(struct vk_device *device, struct vk_sync *sync)
{
   struct kk_sync_timeline *timeline =
      container_of(sync, struct kk_sync_timeline, base);
   mtl_release(timeline->mtl_handle);
}

static VkResult
kk_timeline_signal(struct vk_device *device, struct vk_sync *sync,
                   uint64_t value)
{
   struct kk_sync_timeline *timeline =
      container_of(sync, struct kk_sync_timeline, base);
   mtl_shared_event_set_signaled_value(timeline->mtl_handle, value);
   return VK_SUCCESS;
}

static VkResult
kk_timeline_get_value(struct vk_device *device, struct vk_sync *sync,
                      uint64_t *value)
{
   struct kk_sync_timeline *timeline =
      container_of(sync, struct kk_sync_timeline, base);
   *value = mtl_shared_event_get_signaled_value(timeline->mtl_handle);
#if KK_PVG
   struct kk_device *dev = container_of(device, struct kk_device, vk);
   mtl_device_note_timeline_value(dev->mtl_handle, *value);
#endif
   return VK_SUCCESS;
}

static VkResult
kk_timeline_wait(struct vk_device *device, struct vk_sync *sync,
                 uint64_t wait_value, enum vk_sync_wait_flags wait_flags,
                 uint64_t abs_timeout_ns)
{
   struct kk_sync_timeline *timeline =
      container_of(sync, struct kk_sync_timeline, base);

   /* abs_timeout_ns is the point in time when we should stop waiting, not the
    * absolute time in ns. Therefore, we need to compute the delta from now to
    * when we should stop waiting and convert to ms for Metal to be happy
    * (Similar to what dzn does).
    */
   uint64_t timeout_ms = 0u;
   if (abs_timeout_ns == OS_TIMEOUT_INFINITE) {
      timeout_ms = OS_TIMEOUT_INFINITE;
   } else {
      uint64_t cur_time = os_time_get_nano();
      uint64_t rel_timeout_ns =
         abs_timeout_ns > cur_time ? abs_timeout_ns - cur_time : 0;

      timeout_ms =
         (rel_timeout_ns / 1000000) + (rel_timeout_ns % 1000000 ? 1 : 0);
   }
   int completed = mtl_shared_event_wait_until_signaled_value(
      timeline->mtl_handle, wait_value, timeout_ms);

   return completed != 0 ? VK_SUCCESS : VK_TIMEOUT;
}

const struct vk_sync_type kk_sync_type = {
   .size = sizeof(struct kk_sync_timeline),
   .features = VK_SYNC_FEATURE_TIMELINE | VK_SYNC_FEATURE_GPU_WAIT |
               VK_SYNC_FEATURE_CPU_WAIT | VK_SYNC_FEATURE_CPU_SIGNAL |
               VK_SYNC_FEATURE_WAIT_PENDING |
               VK_SYNC_FEATURE_WAIT_BEFORE_SIGNAL,
   .init = kk_timeline_init,
   .finish = kk_timeline_finish,
   .signal = kk_timeline_signal,
   .get_value = kk_timeline_get_value,
   .reset = NULL,
   .move = NULL,
   .wait = kk_timeline_wait,
   .wait_many = NULL,
   .import_opaque_fd = NULL,
   .export_opaque_fd = NULL,
   .import_sync_file = NULL,
   .export_sync_file = NULL,
   .import_win32_handle = NULL,
   .export_win32_handle = NULL,
   .set_win32_export_params = NULL,
};

#if KK_PVG
static struct kk_sync_file *
to_sync_file(struct vk_sync *sync)
{
   assert(sync->type == &kk_sync_file_type);
   return container_of(sync, struct kk_sync_file, base);
}

static void
sync_file_set(struct kk_sync_file *s, int fd, bool signalled)
{
   if (s->fd >= 0)
      close(s->fd);
   s->fd = fd;
   s->signalled = signalled;
}

static VkResult
kk_sync_file_init(struct vk_device *device, struct vk_sync *sync,
                  uint64_t initial_value)
{
   struct kk_sync_file *s = to_sync_file(sync);
   s->fd = -1;
   s->signalled = initial_value != 0;
   return VK_SUCCESS;
}

static void
kk_sync_file_finish(struct vk_device *device, struct vk_sync *sync)
{
   sync_file_set(to_sync_file(sync), -1, false);
}

static VkResult
kk_sync_file_signal(struct vk_device *device, struct vk_sync *sync,
                    uint64_t value)
{
   sync_file_set(to_sync_file(sync), -1, true);
   return VK_SUCCESS;
}

static VkResult
kk_sync_file_reset(struct vk_device *device, struct vk_sync *sync)
{
   sync_file_set(to_sync_file(sync), -1, false);
   return VK_SUCCESS;
}

static VkResult
kk_sync_file_move(struct vk_device *device, struct vk_sync *dst,
                  struct vk_sync *src)
{
   struct kk_sync_file *d = to_sync_file(dst), *s = to_sync_file(src);
   sync_file_set(d, s->fd, s->signalled);
   s->fd = -1;
   s->signalled = false;
   return VK_SUCCESS;
}

static VkResult
kk_sync_file_wait(struct vk_device *device, struct vk_sync *sync,
                  uint64_t wait_value, enum vk_sync_wait_flags wait_flags,
                  uint64_t abs_timeout_ns)
{
   struct kk_sync_file *s = to_sync_file(sync);
   if (s->fd < 0)
      return s->signalled ? VK_SUCCESS : VK_TIMEOUT;
   if (wait_flags & VK_SYNC_WAIT_PENDING)
      return VK_SUCCESS;

   int timeout_ms;
   if (abs_timeout_ns == OS_TIMEOUT_INFINITE) {
      timeout_ms = -1;
   } else {
      uint64_t now = os_time_get_nano();
      uint64_t rel = abs_timeout_ns > now ? abs_timeout_ns - now : 0;
      timeout_ms = MIN2(rel / 1000000 + (rel % 1000000 ? 1 : 0), INT32_MAX);
   }
   struct kk_device *dev = container_of(device, struct kk_device, vk);
   void *in = timeout_ms ? mtl_device_wait_begin(dev->mtl_handle,
                                                 MTL_DEVICE_WAIT_SYNC_FILE, 0)
                         : NULL;
   int ret = sync_wait(s->fd, timeout_ms);
   int error = errno;
   mtl_device_wait_end(dev->mtl_handle, in);
   if (ret == 0)
      return VK_SUCCESS;
   return error == ETIME ? VK_TIMEOUT : VK_ERROR_DEVICE_LOST;
}

static VkResult
kk_sync_file_import(struct vk_device *device, struct vk_sync *sync, int fd)
{
   /* -1 is signalled; vk_sync_import_sync_file() takes that case. */
   int copy = os_dupfd_cloexec(fd);
   if (copy < 0)
      return VK_ERROR_INVALID_EXTERNAL_HANDLE;
   sync_file_set(to_sync_file(sync), copy, false);
   return VK_SUCCESS;
}

static VkResult
kk_sync_file_export(struct vk_device *device, struct vk_sync *sync,
                    int *pFd)
{
   struct kk_sync_file *s = to_sync_file(sync);
   if (s->fd < 0) {
      /* A signalled payload is -1. One with no signal submitted cannot be
       * exported, by the specification's rules. */
      *pFd = -1;
      return VK_SUCCESS;
   }
   *pFd = os_dupfd_cloexec(s->fd);
   return *pFd >= 0 ? VK_SUCCESS : VK_ERROR_TOO_MANY_OBJECTS;
}

const struct vk_sync_type kk_sync_file_type = {
   .size = sizeof(struct kk_sync_file),
   .features = VK_SYNC_FEATURE_BINARY | VK_SYNC_FEATURE_GPU_WAIT |
               VK_SYNC_FEATURE_CPU_WAIT | VK_SYNC_FEATURE_CPU_RESET |
               VK_SYNC_FEATURE_CPU_SIGNAL,
   .init = kk_sync_file_init,
   .finish = kk_sync_file_finish,
   .signal = kk_sync_file_signal,
   .reset = kk_sync_file_reset,
   .move = kk_sync_file_move,
   .wait = kk_sync_file_wait,
   .import_sync_file = kk_sync_file_import,
   .export_sync_file = kk_sync_file_export,
};

/* The calls a thread can sleep in, taken here only to tell the bridge's
 * scope that a thread is in one and since when (bridge/pvg/pvg_scope.h,
 * the waits): a program with every thread asleep is read from that. The
 * common code does the work. */
VKAPI_ATTR VkResult VKAPI_CALL
kk_WaitForFences(VkDevice device, uint32_t fenceCount, const VkFence *pFences,
                 VkBool32 waitAll, uint64_t timeout)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   void *in = timeout ? mtl_device_wait_begin(dev->mtl_handle,
                                              MTL_DEVICE_WAIT_FENCES,
                                              fenceCount)
                      : NULL;
   VkResult result =
      vk_common_WaitForFences(device, fenceCount, pFences, waitAll, timeout);
   mtl_device_wait_end(dev->mtl_handle, in);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_WaitSemaphores(VkDevice device, const VkSemaphoreWaitInfo *pWaitInfo,
                  uint64_t timeout)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   void *in = timeout ? mtl_device_wait_begin(dev->mtl_handle,
                                              MTL_DEVICE_WAIT_SEMAPHORES,
                                              pWaitInfo->semaphoreCount)
                      : NULL;
   VkResult result = vk_common_WaitSemaphores(device, pWaitInfo, timeout);
   mtl_device_wait_end(dev->mtl_handle, in);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_QueueSubmit2(VkQueue _queue, uint32_t submitCount,
                const VkSubmitInfo2 *pSubmits, VkFence fence)
{
   VK_FROM_HANDLE(vk_queue, queue, _queue);
   struct kk_device *dev =
      container_of(queue->base.device, struct kk_device, vk);
   /* The common code turns the submit away, and its fences and semaphores
    * are never signalled: a program that does not look at the result waits
    * for them for ever, and nothing else says why. */
   if (p_atomic_read(&dev->vk._lost.lost) > 0)
      mtl_device_note_vulkan_lost(dev->mtl_handle, 1, 0);
   void *in = mtl_device_wait_begin(dev->mtl_handle, MTL_DEVICE_WAIT_SUBMIT,
                                    submitCount);
   uint64_t start = os_time_get_nano();
   VkResult result =
      vk_common_QueueSubmit2(_queue, submitCount, pSubmits, fence);
   mtl_device_wait_end(dev->mtl_handle, in);
   mtl_device_note_call(dev->mtl_handle, MTL_DEVICE_WAIT_SUBMIT,
                        os_time_get_nano() - start);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_QueueWaitIdle(VkQueue _queue)
{
   VK_FROM_HANDLE(vk_queue, queue, _queue);
   struct kk_device *dev =
      container_of(queue->base.device, struct kk_device, vk);
   void *in =
      mtl_device_wait_begin(dev->mtl_handle, MTL_DEVICE_WAIT_QUEUE_IDLE, 0);
   VkResult result = vk_common_QueueWaitIdle(_queue);
   mtl_device_wait_end(dev->mtl_handle, in);
   return result;
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_DeviceWaitIdle(VkDevice device)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   void *in =
      mtl_device_wait_begin(dev->mtl_handle, MTL_DEVICE_WAIT_DEVICE_IDLE, 0);
   VkResult result = vk_common_DeviceWaitIdle(device);
   mtl_device_wait_end(dev->mtl_handle, in);
   return result;
}
#endif
