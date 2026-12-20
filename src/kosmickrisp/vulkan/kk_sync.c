/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_sync.h"

#include "kk_device.h"

#include "kosmickrisp/bridge/mtl_bridge.h"

#include "vk_sync_binary.h"

#include "util/os_time.h"

#if KK_PVG && !defined(_WIN32)
#include "util/libsync.h"
#include "util/os_file.h"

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
   if (timeline->mtl_handle == NULL)
      return vk_error(device, VK_ERROR_OUT_OF_DEVICE_MEMORY);
#if KK_REMOTE
   if (initial_value != 0)
#endif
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

#if KK_REMOTE
   if (!completed) {
      VkResult status = vk_device_check_status(device);
      if (status != VK_SUCCESS)
         return status;
   }
#endif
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

mtl_shared_event *
kk_sync_retain_mtl_shared_event(struct vk_sync *sync)
{
   if (!sync)
      return NULL;

   struct vk_sync_binary *binary = vk_sync_as_binary(sync);
   if (binary)
      sync = &binary->timeline;

   if (sync->type != &kk_sync_type)
      return NULL;

   struct kk_sync_timeline *timeline =
      container_of(sync, struct kk_sync_timeline, base);
   if (!timeline->mtl_handle)
      return NULL;

   return mtl_retain(timeline->mtl_handle);
}

#if KK_PVG && !defined(_WIN32)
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
   if (sync_wait(s->fd, timeout_ms) == 0)
      return VK_SUCCESS;
   if (errno == ETIME)
      return VK_TIMEOUT;
#if KK_REMOTE
   struct kk_device *dev = container_of(device, struct kk_device, vk);
   return kk_device_set_lost(dev, "sync_file wait failed (errno %d)", errno);
#else
   return VK_ERROR_DEVICE_LOST;
#endif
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
#endif
