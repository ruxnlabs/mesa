/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#include "ks_private.h"

#include <errno.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "util/libsync.h"

static void
ks_fence_clear_temp(struct ks_fence *f)
{
   if (f->temp_sync_fd >= 0) {
      close(f->temp_sync_fd);
      f->temp_sync_fd = -1;
   }
   f->has_temp_sync_fd = false;
}

static void
ks_sem_clear_temp(struct ks_semaphore *s)
{
   if (s->temp_sync_fd >= 0) {
      close(s->temp_sync_fd);
      s->temp_sync_fd = -1;
   }
   s->has_temp_sync_fd = false;
}

static VkResult
ks_export_commit_sync_fd(struct ks_ctx *ctx, uint32_t queue_idx,
                         uint64_t commit_no, int *pFd)
{
   ks_ring_publish(ctx);

   if (commit_no == 0) {
      *pFd = -1;
      return VK_SUCCESS;
   }

   struct drm_pvg_bypass_fence bf = {
      .queue = queue_idx,
      .flags = 0,
      .commit_no = commit_no,
      .fd = -1,
   };
   int ret = ks_drm_ioctl(ctx->drm_fd, DRM_IOCTL_PVG_BYPASS_FENCE, &bf);
   if (ret != 0 || bf.fd < 0)
      return (ret == -EMFILE) ? VK_ERROR_TOO_MANY_OBJECTS
                              : VK_ERROR_OUT_OF_HOST_MEMORY;

   *pFd = bf.fd;
   return VK_SUCCESS;
}

static void
ks_wait_sync_fd_on_queue(struct ks_queue *q, int fd)
{
   if (fd < 0)
      return;

   struct ks_ctx *ctx = q->dev->ctx;
   int info_ret = 0;

   if (ctx->page && (ctx->page->caps.features & KOSM_FEATURE_QUEUE_WAIT_CTX) &&
       !__atomic_load_n(&ctx->fence_info_unavail, __ATOMIC_RELAXED)) {
      struct drm_pvg_kosm_fence_info fi = {
         .fd = fd,
      };
      info_ret = ks_drm_ioctl(ctx->drm_fd, DRM_IOCTL_PVG_KOSM_FENCE_INFO, &fi);
      if (info_ret == 0) {
         if (fi.flags & PVG_KOSM_FENCE_SIGNALED)
            return;
         if ((fi.flags & PVG_KOSM_FENCE_CTX_WAIT) && fi.commit_no &&
             fi.ctx_index < KOSM_MAX_CONTEXTS && fi.queue < KOSM_MAX_QUEUES) {
            struct kosm_vk_wait_gate wg = {
               .hdr = KOSM_HDR(KOSM_OP_VK_WAIT_GATE,
                               KOSM_WORDS(struct kosm_vk_wait_gate),
                               q->queue_index),
               .queue_id = q->id,
               .prod_ctx = fi.ctx_index,
               .prod_queue = fi.queue,
               .prod_serial = fi.open_serial,
               .gate_slot = KVK_SYNC_NONE,
               .prod_commit = kosm_u64_make(fi.commit_no),
            };
            ks_ring_write(ctx, &wg, sizeof(wg), false);
            return;
         }
      } else if (info_ret == -ENOTTY) {
         __atomic_store_n(&ctx->fence_info_unavail, 1, __ATOMIC_RELAXED);
      }
   }

   struct drm_pvg_bypass_gate gate = {
      .fd = fd,
   };
   if (ks_drm_ioctl(ctx->drm_fd, DRM_IOCTL_PVG_BYPASS_GATE, &gate) == 0 &&
       gate.event < ctx->events_count && gate.value > 0) {
      if (info_ret == -EINVAL)
         __atomic_store_n(&ctx->fence_info_unavail, 1, __ATOMIC_RELAXED);

      struct kosm_vk_wait_gate wg = {
         .hdr = KOSM_HDR(KOSM_OP_VK_WAIT_GATE,
                         KOSM_WORDS(struct kosm_vk_wait_gate),
                         q->queue_index),
         .queue_id = q->id,
         .prod_ctx = KVK_SYNC_NONE,
         .prod_queue = 0,
         .prod_serial = 0,
         .gate_slot = gate.event,
         .prod_commit = kosm_u64_make(gate.value),
      };
      ks_ring_write(ctx, &wg, sizeof(wg), false);
      return;
   }

   /* Fallback if kernel does not support FENCE_INFO or BYPASS_GATE */
   sync_wait(fd, -1);
}

/* ------------------------------------------------------------------------
 * Fences
 * ------------------------------------------------------------------------ */

VKAPI_ATTR VkResult VKAPI_CALL
ks_CreateFence(VkDevice _device,
               const VkFenceCreateInfo *pCreateInfo,
               const VkAllocationCallbacks *pAllocator,
               VkFence *pFence)
{
   KS_FROM_HANDLE(ks_device, dev, _device);

   struct ks_fence *fence =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*fence),
                       VK_OBJECT_TYPE_FENCE);
   if (!fence)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   fence->event_slot = ks_alloc_event_slot(dev->ctx);
   if (fence->event_slot == KVK_SYNC_NONE) {
      vk_object_free(&dev->vk, pAllocator, fence);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   fence->temp_sync_fd = -1;
   fence->has_temp_sync_fd = false;

   uint64_t cur = KS_LOAD_ACQ(&dev->ctx->events[fence->event_slot]);
   if (pCreateInfo->flags & VK_FENCE_CREATE_SIGNALED_BIT)
      fence->target_val = cur;
   else
      fence->target_val = cur + 1;

   *pFence = ks_fence_to_handle(fence);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ks_DestroyFence(VkDevice _device,
                VkFence _fence,
                const VkAllocationCallbacks *pAllocator)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_fence, fence, _fence);
   if (!fence)
      return;

   ks_fence_clear_temp(fence);
   ks_free_event_slot(dev->ctx, fence->event_slot);
   vk_object_free(&dev->vk, pAllocator, fence);
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_ResetFences(VkDevice _device,
               uint32_t fenceCount,
               const VkFence *pFences)
{
   KS_FROM_HANDLE(ks_device, dev, _device);

   for (uint32_t i = 0; i < fenceCount; i++) {
      KS_FROM_HANDLE(ks_fence, fence, pFences[i]);
      ks_fence_clear_temp(fence);
      fence->last_commit_no = 0;
      uint64_t cur = KS_LOAD_ACQ(&dev->ctx->events[fence->event_slot]);
      fence->target_val = cur + 1;
   }
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_GetFenceStatus(VkDevice _device, VkFence _fence)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_fence, fence, _fence);

   if (!ks_ctx_ok(dev->ctx))
      return VK_ERROR_DEVICE_LOST;

   if (fence->has_temp_sync_fd) {
      if (fence->temp_sync_fd < 0)
         return VK_SUCCESS;
      return (sync_wait(fence->temp_sync_fd, 0) == 0) ? VK_SUCCESS : VK_NOT_READY;
   }

   uint64_t cur = KS_LOAD_ACQ(&dev->ctx->events[fence->event_slot]);
   return (cur >= fence->target_val) ? VK_SUCCESS : VK_NOT_READY;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_WaitForFences(VkDevice _device,
                 uint32_t fenceCount,
                 const VkFence *pFences,
                 VkBool32 waitAll,
                 uint64_t timeout)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   struct ks_ctx *ctx = dev->ctx;

   if (fenceCount == 0)
      return VK_SUCCESS;

   /* Lock-free, clock_gettime-free fast path when fences are already signaled
    * (common for non-blocking polls and already-retired frames). */
   if (waitAll || fenceCount == 1) {
      bool all_done = true;
      for (uint32_t i = 0; i < fenceCount; i++) {
         KS_FROM_HANDLE(ks_fence, f, pFences[i]);
         if (f->has_temp_sync_fd) {
            if (f->temp_sync_fd >= 0 && sync_wait(f->temp_sync_fd, 0) != 0) {
               all_done = false;
               break;
            }
         } else if (KS_LOAD_ACQ(&ctx->events[f->event_slot]) < f->target_val) {
            all_done = false;
            break;
         }
      }
      if (all_done)
         return VK_SUCCESS;
      if (timeout == 0)
         return ks_ctx_ok(ctx) ? VK_TIMEOUT : VK_ERROR_DEVICE_LOST;
   } else {
      for (uint32_t i = 0; i < fenceCount; i++) {
         KS_FROM_HANDLE(ks_fence, f, pFences[i]);
         if (f->has_temp_sync_fd) {
            if (f->temp_sync_fd < 0 || sync_wait(f->temp_sync_fd, 0) == 0)
               return VK_SUCCESS;
         } else if (KS_LOAD_ACQ(&ctx->events[f->event_slot]) >= f->target_val) {
            return VK_SUCCESS;
         }
      }
      if (timeout == 0)
         return ks_ctx_ok(ctx) ? VK_TIMEOUT : VK_ERROR_DEVICE_LOST;
   }

   ks_ring_publish(ctx);

   uint64_t now0 = ks_now_ns();
   uint64_t end = (timeout == UINT64_MAX || timeout > UINT64_MAX - now0)
                     ? UINT64_MAX
                     : (now0 + timeout);

   if (waitAll || fenceCount == 1) {
      for (uint32_t i = 0; i < fenceCount; i++) {
         KS_FROM_HANDLE(ks_fence, f, pFences[i]);
         if (f->has_temp_sync_fd) {
            if (f->temp_sync_fd < 0)
               continue;
            int timeout_ms = -1;
            if (end != UINT64_MAX) {
               uint64_t now = ks_now_ns();
               if (now >= end) {
                  timeout_ms = 0;
               } else {
                  uint64_t diff_ms = (end - now + 999999ull) / 1000000ull;
                  timeout_ms = (diff_ms > (uint64_t)INT_MAX) ? INT_MAX : (int)diff_ms;
               }
            }
            if (sync_wait(f->temp_sync_fd, timeout_ms) == 0)
               continue;
            if (errno == ETIME || errno == ETIMEDOUT)
               return VK_TIMEOUT;
            return VK_ERROR_DEVICE_LOST;
         }

         if (KS_LOAD_ACQ(&ctx->events[f->event_slot]) >= f->target_val)
            continue;
         if (!ks_ctx_ok(ctx))
            return VK_ERROR_DEVICE_LOST;

         int64_t rem = -1;
         if (end != UINT64_MAX) {
            uint64_t now = ks_now_ns();
            if (now >= end)
               return VK_TIMEOUT;
            uint64_t diff = end - now;
            rem = (diff > (uint64_t)INT64_MAX) ? INT64_MAX : (int64_t)diff;
         }

         int ret = ks_wait_nopub(ctx, KOSM_WAIT_EVENT, f->event_slot, f->target_val, rem);
         if (ret == -ETIME)
            return VK_TIMEOUT;
         if (ret != 0)
            return VK_ERROR_DEVICE_LOST;
      }
      return VK_SUCCESS;
   }

   /* waitAll == VK_FALSE && fenceCount > 1 */
   int64_t sleep_ns = 50000; /* 50 us -> 500 us */
   for (;;) {
      for (uint32_t i = 0; i < fenceCount; i++) {
         KS_FROM_HANDLE(ks_fence, f, pFences[i]);
         if (f->has_temp_sync_fd) {
            if (f->temp_sync_fd < 0 || sync_wait(f->temp_sync_fd, 0) == 0)
               return VK_SUCCESS;
         } else if (KS_LOAD_ACQ(&ctx->events[f->event_slot]) >= f->target_val) {
            return VK_SUCCESS;
         }
      }
      if (!ks_ctx_ok(ctx))
         return VK_ERROR_DEVICE_LOST;
      uint64_t now = ks_now_ns();
      if (now >= end)
         return VK_TIMEOUT;

      uint64_t rem = (end == UINT64_MAX) ? (uint64_t)sleep_ns : MIN2(end - now, (uint64_t)sleep_ns);
      ks_sleep_ns((int64_t)rem);
      if (sleep_ns < 500000)
         sleep_ns = MIN2(sleep_ns * 2, 500000ll);
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_GetFenceFdKHR(VkDevice _device,
                 const VkFenceGetFdInfoKHR *pGetFdInfo,
                 int *pFd)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_fence, fence, pGetFdInfo->fence);

   if (pGetFdInfo->handleType != VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT)
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   if (fence->has_temp_sync_fd) {
      *pFd = fence->temp_sync_fd;
      fence->temp_sync_fd = -1;
      fence->has_temp_sync_fd = false;
      return VK_SUCCESS;
   }

   VkResult res = ks_export_commit_sync_fd(dev->ctx, fence->last_queue_idx,
                                           fence->last_commit_no, pFd);
   if (res == VK_SUCCESS) {
      /* SYNC_FD export has transference semantics: reset fence to unsignaled. */
      fence->last_commit_no = 0;
      uint64_t cur = KS_LOAD_ACQ(&dev->ctx->events[fence->event_slot]);
      fence->target_val = cur + 1;
   }
   return res;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_ImportFenceFdKHR(VkDevice _device,
                    const VkImportFenceFdInfoKHR *pImportFenceFdInfo)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_fence, fence, pImportFenceFdInfo->fence);

   if (pImportFenceFdInfo->handleType != VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT)
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   ks_fence_clear_temp(fence);
   fence->temp_sync_fd = pImportFenceFdInfo->fd;
   fence->has_temp_sync_fd = true;
   return VK_SUCCESS;
}

/* ------------------------------------------------------------------------
 * Semaphores (Binary & Timeline)
 * ------------------------------------------------------------------------ */

VKAPI_ATTR VkResult VKAPI_CALL
ks_CreateSemaphore(VkDevice _device,
                   const VkSemaphoreCreateInfo *pCreateInfo,
                   const VkAllocationCallbacks *pAllocator,
                   VkSemaphore *pSemaphore)
{
   KS_FROM_HANDLE(ks_device, dev, _device);

   struct ks_semaphore *sem =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*sem),
                       VK_OBJECT_TYPE_SEMAPHORE);
   if (!sem)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   VkSemaphoreType sem_type = VK_SEMAPHORE_TYPE_BINARY;
   uint64_t initial_value = 0;
   VkExternalSemaphoreHandleTypeFlags export_types = 0;

   vk_foreach_struct_const(sType, ext, pCreateInfo->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO: {
         const VkSemaphoreTypeCreateInfo *tci = ext;
         sem_type = tci->semaphoreType;
         initial_value = tci->initialValue;
         break;
      }
      case VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO: {
         const VkExportSemaphoreCreateInfo *eci = ext;
         export_types = eci->handleTypes;
         break;
      }
      default:
         break;
      }
   }

   sem->id = ks_alloc_id(dev->ctx);
   if (sem->id == KVK_ID_NONE) {
      vk_object_free(&dev->vk, pAllocator, sem);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   sem->type = sem_type;
   sem->event_slot = KVK_SYNC_NONE;
   sem->export_handle_types = export_types;
   sem->temp_sync_fd = -1;
   sem->has_temp_sync_fd = false;

   if (sem_type == VK_SEMAPHORE_TYPE_TIMELINE) {
      sem->event_slot = ks_alloc_event_slot(dev->ctx);
      if (sem->event_slot == KVK_SYNC_NONE) {
         ks_free_id(dev->ctx, sem->id);
         vk_object_free(&dev->vk, pAllocator, sem);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      KS_STORE_REL(&dev->ctx->events[sem->event_slot], initial_value);
   }

   struct kvk_op_create_semaphore op = {
      .hdr = { .op = KVK_OP_CREATE_SEMAPHORE, .flags = 0, .size = sizeof(op) },
      .dev_id = dev->id,
      .sem_id = sem->id,
      .sem_type = (uint32_t)sem_type,
      .pad = 0,
      .initial_value = kosm_u64_make(initial_value),
   };
   ks_call_async(dev->ctx, &op, sizeof(op), false);

   *pSemaphore = ks_semaphore_to_handle(sem);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ks_DestroySemaphore(VkDevice _device,
                    VkSemaphore _semaphore,
                    const VkAllocationCallbacks *pAllocator)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_semaphore, sem, _semaphore);
   if (!sem)
      return;

   ks_sem_clear_temp(sem);
   ks_send_destroy(dev->ctx, KVK_OP_DESTROY_SEMAPHORE, dev->id, sem->id);
   ks_free_id(dev->ctx, sem->id);
   if (sem->event_slot != KVK_SYNC_NONE)
      ks_free_event_slot(dev->ctx, sem->event_slot);
   vk_object_free(&dev->vk, pAllocator, sem);
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_GetSemaphoreFdKHR(VkDevice _device,
                     const VkSemaphoreGetFdInfoKHR *pGetFdInfo,
                     int *pFd)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_semaphore, sem, pGetFdInfo->semaphore);

   if (pGetFdInfo->handleType != VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT)
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   if (sem->has_temp_sync_fd) {
      *pFd = sem->temp_sync_fd;
      sem->temp_sync_fd = -1;
      sem->has_temp_sync_fd = false;
      return VK_SUCCESS;
   }

   VkResult res = ks_export_commit_sync_fd(dev->ctx, sem->last_queue_idx,
                                           sem->last_commit_no, pFd);
   if (res == VK_SUCCESS)
      sem->last_commit_no = 0;
   return res;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_ImportSemaphoreFdKHR(VkDevice _device,
                        const VkImportSemaphoreFdInfoKHR *pImportSemaphoreFdInfo)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_semaphore, sem, pImportSemaphoreFdInfo->semaphore);

   if (pImportSemaphoreFdInfo->handleType != VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT)
      return vk_error(dev, VK_ERROR_INVALID_EXTERNAL_HANDLE);

   ks_sem_clear_temp(sem);
   sem->temp_sync_fd = pImportSemaphoreFdInfo->fd;
   sem->has_temp_sync_fd = true;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_GetSemaphoreCounterValue(VkDevice _device,
                            VkSemaphore _semaphore,
                            uint64_t *pValue)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_semaphore, sem, _semaphore);

   if (!ks_ctx_ok(dev->ctx))
      return VK_ERROR_DEVICE_LOST;

   if (sem->event_slot != KVK_SYNC_NONE)
      *pValue = KS_LOAD_ACQ(&dev->ctx->events[sem->event_slot]);
   else
      *pValue = 0;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_SignalSemaphore(VkDevice _device,
                   const VkSemaphoreSignalInfo *pSignalInfo)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_semaphore, sem, pSignalInfo->semaphore);

   if (sem->event_slot != KVK_SYNC_NONE) {
      uint64_t cur = KS_LOAD_ACQ(&dev->ctx->events[sem->event_slot]);
      while (cur < pSignalInfo->value) {
         if (__atomic_compare_exchange_n(&dev->ctx->events[sem->event_slot],
                                         &cur, pSignalInfo->value, false,
                                         __ATOMIC_RELEASE, __ATOMIC_ACQUIRE))
            break;
      }
   }

   struct kvk_op_signal_semaphore op = {
      .hdr = { .op = KVK_OP_SIGNAL_SEMAPHORE, .flags = 0, .size = sizeof(op) },
      .dev_id = dev->id,
      .sem_id = sem->id,
      .value = kosm_u64_make(pSignalInfo->value),
   };
   ks_call_async(dev->ctx, &op, sizeof(op), true);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_WaitSemaphores(VkDevice _device,
                  const VkSemaphoreWaitInfo *pWaitInfo,
                  uint64_t timeout)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   struct ks_ctx *ctx = dev->ctx;

   uint32_t count = pWaitInfo->semaphoreCount;
   if (count == 0)
      return VK_SUCCESS;

   bool wait_any = (pWaitInfo->flags & VK_SEMAPHORE_WAIT_ANY_BIT) != 0;

   /* Lock-free, clock_gettime-free fast path when already signaled. */
   if (!wait_any || count == 1) {
      bool all_done = true;
      for (uint32_t i = 0; i < count; i++) {
         KS_FROM_HANDLE(ks_semaphore, sem, pWaitInfo->pSemaphores[i]);
         if (sem->event_slot != KVK_SYNC_NONE &&
             KS_LOAD_ACQ(&ctx->events[sem->event_slot]) < pWaitInfo->pValues[i]) {
            all_done = false;
            break;
         }
      }
      if (all_done)
         return VK_SUCCESS;
      if (timeout == 0)
         return ks_ctx_ok(ctx) ? VK_TIMEOUT : VK_ERROR_DEVICE_LOST;
   } else {
      for (uint32_t i = 0; i < count; i++) {
         KS_FROM_HANDLE(ks_semaphore, sem, pWaitInfo->pSemaphores[i]);
         if (sem->event_slot == KVK_SYNC_NONE ||
             KS_LOAD_ACQ(&ctx->events[sem->event_slot]) >= pWaitInfo->pValues[i])
            return VK_SUCCESS;
      }
      if (timeout == 0)
         return ks_ctx_ok(ctx) ? VK_TIMEOUT : VK_ERROR_DEVICE_LOST;
   }

   ks_ring_publish(ctx);

   uint64_t now0 = ks_now_ns();
   uint64_t end = (timeout == UINT64_MAX || timeout > UINT64_MAX - now0)
                     ? UINT64_MAX
                     : (now0 + timeout);

   if (!wait_any || count == 1) {
      for (uint32_t i = 0; i < count; i++) {
         KS_FROM_HANDLE(ks_semaphore, sem, pWaitInfo->pSemaphores[i]);
         uint64_t val = pWaitInfo->pValues[i];
         if (sem->event_slot == KVK_SYNC_NONE)
            continue;
         if (KS_LOAD_ACQ(&ctx->events[sem->event_slot]) >= val)
            continue;
         if (!ks_ctx_ok(ctx))
            return VK_ERROR_DEVICE_LOST;

         int64_t rem = -1;
         if (end != UINT64_MAX) {
            uint64_t now = ks_now_ns();
            if (now >= end)
               return VK_TIMEOUT;
            uint64_t diff = end - now;
            rem = (diff > (uint64_t)INT64_MAX) ? INT64_MAX : (int64_t)diff;
         }

         int ret = ks_wait_nopub(ctx, KOSM_WAIT_EVENT, sem->event_slot, val, rem);
         if (ret == -ETIME)
            return VK_TIMEOUT;
         if (ret != 0)
            return VK_ERROR_DEVICE_LOST;
      }
      return VK_SUCCESS;
   }

   int64_t sleep_ns = 50000;
   for (;;) {
      for (uint32_t i = 0; i < count; i++) {
         KS_FROM_HANDLE(ks_semaphore, sem, pWaitInfo->pSemaphores[i]);
         if (sem->event_slot != KVK_SYNC_NONE &&
             KS_LOAD_ACQ(&ctx->events[sem->event_slot]) >= pWaitInfo->pValues[i])
            return VK_SUCCESS;
      }
      if (!ks_ctx_ok(ctx))
         return VK_ERROR_DEVICE_LOST;
      uint64_t now = ks_now_ns();
      if (now >= end)
         return VK_TIMEOUT;

      uint64_t rem = (end == UINT64_MAX) ? (uint64_t)sleep_ns : MIN2(end - now, (uint64_t)sleep_ns);
      ks_sleep_ns((int64_t)rem);
      if (sleep_ns < 500000)
         sleep_ns = MIN2(sleep_ns * 2, 500000ll);
   }
}

/* ------------------------------------------------------------------------
 * Events
 * ------------------------------------------------------------------------ */

VKAPI_ATTR VkResult VKAPI_CALL
ks_CreateEvent(VkDevice _device,
               const VkEventCreateInfo *pCreateInfo,
               const VkAllocationCallbacks *pAllocator,
               VkEvent *pEvent)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   struct ks_event *ev =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*ev), VK_OBJECT_TYPE_EVENT);
   if (!ev)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   ev->id = ks_alloc_id(dev->ctx);
   if (ev->id == KVK_ID_NONE) {
      vk_object_free(&dev->vk, pAllocator, ev);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   struct kvk_op_create_event op = {
      .hdr = { .op = KVK_OP_CREATE_EVENT, .flags = 0, .size = sizeof(op) },
      .dev_id = dev->id,
      .event_id = ev->id,
      .flags = pCreateInfo->flags,
      .pad = 0,
   };
   ks_call_async(dev->ctx, &op, sizeof(op), false);

   *pEvent = ks_event_to_handle(ev);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ks_DestroyEvent(VkDevice _device,
                VkEvent _event,
                const VkAllocationCallbacks *pAllocator)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_event, ev, _event);
   if (!ev)
      return;

   ks_send_destroy(dev->ctx, KVK_OP_DESTROY_EVENT, dev->id, ev->id);
   ks_free_id(dev->ctx, ev->id);
   vk_object_free(&dev->vk, pAllocator, ev);
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_GetEventStatus(VkDevice _device, VkEvent _event)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_event, ev, _event);
   if (!ev)
      return VK_EVENT_RESET;
   struct kvk_op_event_ctrl op = {
      .hdr = { .op = KVK_OP_GET_EVENT_STATUS, .flags = 0, .size = sizeof(op) },
      .dev_id = dev->id,
      .event_id = ev->id,
   };
   struct kvk_reply_hdr rep = {0};
   uint32_t written = 0;
   return ks_call_sync(dev->ctx, &op, sizeof(op), &rep, sizeof(rep), &written);
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_SetEvent(VkDevice _device, VkEvent _event)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_event, ev, _event);
   if (!ev)
      return VK_SUCCESS;
   ev->signaled = 1;
   struct kvk_op_event_ctrl op = {
      .hdr = { .op = KVK_OP_SET_EVENT, .flags = 0, .size = sizeof(op) },
      .dev_id = dev->id,
      .event_id = ev->id,
   };
   ks_call_async(dev->ctx, &op, sizeof(op), true);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_ResetEvent(VkDevice _device, VkEvent _event)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_event, ev, _event);
   if (!ev)
      return VK_SUCCESS;
   ev->signaled = 0;
   struct kvk_op_event_ctrl op = {
      .hdr = { .op = KVK_OP_RESET_EVENT, .flags = 0, .size = sizeof(op) },
      .dev_id = dev->id,
      .event_id = ev->id,
   };
   ks_call_async(dev->ctx, &op, sizeof(op), true);
   return VK_SUCCESS;
}

/* ------------------------------------------------------------------------
 * Queue Submission
 * ------------------------------------------------------------------------ */

static VkResult
ks_submit_one(struct ks_queue *q,
              uint32_t wait_count, const struct kvk_sem_op *waits,
              uint32_t cb_count, struct ks_command_buffer *const *cbs,
              uint32_t signal_count, const struct kvk_sem_op *signals,
              struct ks_semaphore *const *signal_sems,
              struct ks_fence *fence,
              bool publish_last)
{
   struct ks_ctx *ctx = q->dev->ctx;

   /* Calculate max CBs that fit in one KOSM_OP_VK_SUBMIT ring record (<= 1020 B) */
   uint32_t base_bytes = (uint32_t)sizeof(struct kosm_vk_submit) +
                         wait_count * (uint32_t)sizeof(struct kvk_sem_op) +
                         signal_count * (uint32_t)sizeof(struct kvk_sem_op);
   uint32_t max_cbs = (base_bytes < KS_MAX_RING_RECORD_BYTES)
                         ? (KS_MAX_RING_RECORD_BYTES - base_bytes) / (uint32_t)sizeof(struct kosm_ref)
                         : 0;
   if (max_cbs == 0 && cb_count > 0)
      max_cbs = 1;

   uint32_t cb_done = 0;
   do {
      uint32_t chunk_cbs = (cb_count > cb_done) ? MIN2(cb_count - cb_done, max_cbs) : 0;
      bool is_first = (cb_done == 0);
      bool is_last = (cb_done + chunk_cbs >= cb_count);

      uint32_t w_n = is_first ? wait_count : 0;
      uint32_t s_n = is_last ? signal_count : 0;
      struct ks_fence *f = is_last ? fence : NULL;

      uint32_t total = (uint32_t)sizeof(struct kosm_vk_submit) +
                       w_n * (uint32_t)sizeof(struct kvk_sem_op) +
                       chunk_cbs * (uint32_t)sizeof(struct kosm_ref) +
                       s_n * (uint32_t)sizeof(struct kvk_sem_op);
      if (total > KS_MAX_RING_RECORD_BYTES) {
         if (cb_done > 0)
            ks_ring_publish(ctx);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }

      uint8_t buf[KS_MAX_RING_RECORD_BYTES];
      q->commit_no++;

      uint32_t fence_slot = KVK_SYNC_NONE;
      uint64_t fence_val = 0;
      if (f) {
         ks_fence_clear_temp(f);
         f->last_queue_idx = q->queue_index;
         f->last_commit_no = q->commit_no;
         fence_slot = f->event_slot;
         uint64_t cur = KS_LOAD_ACQ(&ctx->events[fence_slot]);
         if (f->target_val <= cur)
            f->target_val = cur + 1;
         fence_val = f->target_val;
      }

      if (s_n > 0 && signal_sems) {
         for (uint32_t i = 0; i < s_n; i++) {
            if (signal_sems[i]) {
               signal_sems[i]->last_queue_idx = q->queue_index;
               signal_sems[i]->last_commit_no = q->commit_no;
            }
         }
      }

      struct kosm_vk_submit hdr = {
         .hdr = KOSM_HDR(KOSM_OP_VK_SUBMIT, total / 4u, q->queue_index),
         .queue_id = q->id,
         .commit_no = kosm_u64_make(q->commit_no),
         .fence_slot = fence_slot,
         .pad = 0,
         .fence_val = kosm_u64_make(fence_val),
         .wait_count = (uint16_t)w_n,
         .cb_count = (uint16_t)chunk_cbs,
         .signal_count = (uint16_t)s_n,
         .flags = 0,
      };

      uint8_t *dst = buf;
      memcpy(dst, &hdr, sizeof(hdr));
      dst += sizeof(hdr);

      if (w_n > 0) {
         memcpy(dst, waits, w_n * sizeof(struct kvk_sem_op));
         dst += w_n * sizeof(struct kvk_sem_op);
      }
      for (uint32_t i = 0; i < chunk_cbs; i++) {
         struct ks_command_buffer *cb = cbs[cb_done + i];
         struct kosm_ref ref = {
            .region = cb->chunk_count ? cb->chunks[0].region_id : 0,
            .offset = cb->chunk_count ? cb->chunks[0].offset : 0,
         };
         memcpy(dst, &ref, sizeof(ref));
         dst += sizeof(ref);

         if (util_dynarray_num_elements(&cb->query_ops, struct ks_cb_query_op) > 0) {
            util_dynarray_foreach(&cb->query_ops, struct ks_cb_query_op, qop) {
               struct ks_query_pool *qp = qop->pool;
               if (!qp || !qp->shadow || qop->first_query >= qp->query_count)
                  continue;
               uint32_t end = qop->first_query +
                              MIN2(qp->query_count - qop->first_query, qop->query_count);
               mtx_lock(&qp->lock);
               if (qop->is_reset) {
                  for (uint32_t qi = qop->first_query; qi < end; qi++) {
                     qp->query_state[qi] = KS_QUERY_STATE_RESET;
                     qp->written_commit[qi] = 0;
                  }
               } else {
                  for (uint32_t qi = qop->first_query; qi < end; qi++) {
                     qp->query_state[qi] = KS_QUERY_STATE_WRITTEN;
                     qp->written_commit[qi] = q->commit_no;
                     qp->written_queue[qi] = (uint8_t)q->queue_index;
                  }
               }
               mtx_unlock(&qp->lock);
            }
         }
      }
      if (s_n > 0) {
         memcpy(dst, signals, s_n * sizeof(struct kvk_sem_op));
         dst += s_n * sizeof(struct kvk_sem_op);
      }

      uint64_t ring_pos = ks_ring_write(ctx, buf, total, is_last && publish_last);
      for (uint32_t i = 0; i < chunk_cbs; i++)
         cbs[cb_done + i]->last_submit_pos = ring_pos;

      cb_done += chunk_cbs;
   } while (cb_done < cb_count);

   return ks_ctx_ok(ctx) ? VK_SUCCESS : VK_ERROR_DEVICE_LOST;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_QueueSubmit(VkQueue _queue,
               uint32_t submitCount,
               const VkSubmitInfo *pSubmits,
               VkFence _fence)
{
   KS_FROM_HANDLE(ks_queue, q, _queue);
   KS_FROM_HANDLE(ks_fence, fence, _fence);

   if (submitCount == 0) {
      if (!fence)
         return VK_SUCCESS;
      return ks_submit_one(q, 0, NULL, 0, NULL, 0, NULL, NULL, fence, true);
   }

   for (uint32_t i = 0; i < submitCount; i++) {
      const VkSubmitInfo *s = &pSubmits[i];
      const VkTimelineSemaphoreSubmitInfo *ts = NULL;
      vk_foreach_struct_const(sType, ext, s->pNext) {
         if (sType == VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO) {
            ts = ext;
            break;
         }
      }

      struct kvk_sem_op stack_waits[16];
      struct kvk_sem_op stack_signals[16];
      struct ks_semaphore *stack_sig_sems[16];
      struct ks_command_buffer *stack_cbs[32];

      struct kvk_sem_op *waits = stack_waits;
      struct kvk_sem_op *signals = stack_signals;
      struct ks_semaphore **sig_sems = stack_sig_sems;
      struct ks_command_buffer **cbs = stack_cbs;

      if (s->waitSemaphoreCount > ARRAY_SIZE(stack_waits))
         waits = malloc(s->waitSemaphoreCount * sizeof(*waits));
      if (s->signalSemaphoreCount > ARRAY_SIZE(stack_signals)) {
         signals = malloc(s->signalSemaphoreCount * sizeof(*signals));
         sig_sems = malloc(s->signalSemaphoreCount * sizeof(*sig_sems));
      }
      if (s->commandBufferCount > ARRAY_SIZE(stack_cbs))
         cbs = malloc(s->commandBufferCount * sizeof(*cbs));

      if ((s->waitSemaphoreCount && !waits) ||
          (s->signalSemaphoreCount && (!signals || !sig_sems)) ||
          (s->commandBufferCount && !cbs)) {
         if (i > 0)
            ks_ring_publish(q->dev->ctx);
         if (waits != stack_waits) free(waits);
         if (signals != stack_signals) free(signals);
         if (sig_sems != stack_sig_sems) free(sig_sems);
         if (cbs != stack_cbs) free(cbs);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }

      uint32_t w_out = 0;
      for (uint32_t w = 0; w < s->waitSemaphoreCount; w++) {
         KS_FROM_HANDLE(ks_semaphore, sem, s->pWaitSemaphores[w]);
         if (sem && sem->has_temp_sync_fd) {
            int fd = sem->temp_sync_fd;
            sem->temp_sync_fd = -1;
            sem->has_temp_sync_fd = false;
            if (fd >= 0) {
               ks_wait_sync_fd_on_queue(q, fd);
               close(fd);
            }
            continue;
         }
         uint64_t val = (ts && w < ts->waitSemaphoreValueCount)
                           ? ts->pWaitSemaphoreValues[w] : 0;
         waits[w_out++] = (struct kvk_sem_op){
            .sem_id = sem ? sem->id : KVK_ID_NONE,
            .event_slot = sem ? sem->event_slot : KVK_SYNC_NONE,
            .stage_mask = s->pWaitDstStageMask ? s->pWaitDstStageMask[w] : 0,
            .pad = 0,
            .value = kosm_u64_make(val),
         };
      }

      for (uint32_t c = 0; c < s->commandBufferCount; c++)
         cbs[c] = ks_command_buffer_from_handle(s->pCommandBuffers[c]);

      for (uint32_t sig = 0; sig < s->signalSemaphoreCount; sig++) {
         KS_FROM_HANDLE(ks_semaphore, sem, s->pSignalSemaphores[sig]);
         uint64_t val = (ts && sig < ts->signalSemaphoreValueCount)
                           ? ts->pSignalSemaphoreValues[sig] : 0;
         sig_sems[sig] = sem;
         signals[sig] = (struct kvk_sem_op){
            .sem_id = sem ? sem->id : KVK_ID_NONE,
            .event_slot = sem ? sem->event_slot : KVK_SYNC_NONE,
            .stage_mask = 0,
            .pad = 0,
            .value = kosm_u64_make(val),
         };
      }

      VkResult res = ks_submit_one(q,
                                   w_out, waits,
                                   s->commandBufferCount, cbs,
                                   s->signalSemaphoreCount, signals, sig_sems,
                                   (i == submitCount - 1) ? fence : NULL,
                                   i == submitCount - 1);

      if (waits != stack_waits) free(waits);
      if (signals != stack_signals) free(signals);
      if (sig_sems != stack_sig_sems) free(sig_sems);
      if (cbs != stack_cbs) free(cbs);

      if (res != VK_SUCCESS) {
         ks_ring_publish(q->dev->ctx);
         return res;
      }
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_QueueSubmit2(VkQueue _queue,
                uint32_t submitCount,
                const VkSubmitInfo2 *pSubmits,
                VkFence _fence)
{
   KS_FROM_HANDLE(ks_queue, q, _queue);
   KS_FROM_HANDLE(ks_fence, fence, _fence);

   if (submitCount == 0) {
      if (!fence)
         return VK_SUCCESS;
      return ks_submit_one(q, 0, NULL, 0, NULL, 0, NULL, NULL, fence, true);
   }

   for (uint32_t i = 0; i < submitCount; i++) {
      const VkSubmitInfo2 *s = &pSubmits[i];

      struct kvk_sem_op stack_waits[16];
      struct kvk_sem_op stack_signals[16];
      struct ks_semaphore *stack_sig_sems[16];
      struct ks_command_buffer *stack_cbs[32];

      struct kvk_sem_op *waits = stack_waits;
      struct kvk_sem_op *signals = stack_signals;
      struct ks_semaphore **sig_sems = stack_sig_sems;
      struct ks_command_buffer **cbs = stack_cbs;

      if (s->waitSemaphoreInfoCount > ARRAY_SIZE(stack_waits))
         waits = malloc(s->waitSemaphoreInfoCount * sizeof(*waits));
      if (s->signalSemaphoreInfoCount > ARRAY_SIZE(stack_signals)) {
         signals = malloc(s->signalSemaphoreInfoCount * sizeof(*signals));
         sig_sems = malloc(s->signalSemaphoreInfoCount * sizeof(*sig_sems));
      }
      if (s->commandBufferInfoCount > ARRAY_SIZE(stack_cbs))
         cbs = malloc(s->commandBufferInfoCount * sizeof(*cbs));

      if ((s->waitSemaphoreInfoCount && !waits) ||
          (s->signalSemaphoreInfoCount && (!signals || !sig_sems)) ||
          (s->commandBufferInfoCount && !cbs)) {
         if (i > 0)
            ks_ring_publish(q->dev->ctx);
         if (waits != stack_waits) free(waits);
         if (signals != stack_signals) free(signals);
         if (sig_sems != stack_sig_sems) free(sig_sems);
         if (cbs != stack_cbs) free(cbs);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }

      uint32_t w_out = 0;
      for (uint32_t w = 0; w < s->waitSemaphoreInfoCount; w++) {
         const VkSemaphoreSubmitInfo *si = &s->pWaitSemaphoreInfos[w];
         KS_FROM_HANDLE(ks_semaphore, sem, si->semaphore);
         if (sem && sem->has_temp_sync_fd) {
            int fd = sem->temp_sync_fd;
            sem->temp_sync_fd = -1;
            sem->has_temp_sync_fd = false;
            if (fd >= 0) {
               ks_wait_sync_fd_on_queue(q, fd);
               close(fd);
            }
            continue;
         }
         waits[w_out++] = (struct kvk_sem_op){
            .sem_id = sem ? sem->id : KVK_ID_NONE,
            .event_slot = sem ? sem->event_slot : KVK_SYNC_NONE,
            .stage_mask = ks_stage2_to_stage1(si->stageMask),
            .pad = 0,
            .value = kosm_u64_make(si->value),
         };
      }

      for (uint32_t c = 0; c < s->commandBufferInfoCount; c++)
         cbs[c] = ks_command_buffer_from_handle(s->pCommandBufferInfos[c].commandBuffer);

      for (uint32_t sig = 0; sig < s->signalSemaphoreInfoCount; sig++) {
         const VkSemaphoreSubmitInfo *si = &s->pSignalSemaphoreInfos[sig];
         KS_FROM_HANDLE(ks_semaphore, sem, si->semaphore);
         sig_sems[sig] = sem;
         signals[sig] = (struct kvk_sem_op){
            .sem_id = sem ? sem->id : KVK_ID_NONE,
            .event_slot = sem ? sem->event_slot : KVK_SYNC_NONE,
            .stage_mask = ks_stage2_to_stage1(si->stageMask),
            .pad = 0,
            .value = kosm_u64_make(si->value),
         };
      }

      VkResult res = ks_submit_one(q,
                                   w_out, waits,
                                   s->commandBufferInfoCount, cbs,
                                   s->signalSemaphoreInfoCount, signals, sig_sems,
                                   (i == submitCount - 1) ? fence : NULL,
                                   i == submitCount - 1);

      if (waits != stack_waits) free(waits);
      if (signals != stack_signals) free(signals);
      if (sig_sems != stack_sig_sems) free(sig_sems);
      if (cbs != stack_cbs) free(cbs);

      if (res != VK_SUCCESS) {
         ks_ring_publish(q->dev->ctx);
         return res;
      }
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_QueueBindSparse(VkQueue _queue,
                   uint32_t bindInfoCount,
                   const VkBindSparseInfo *pBindInfo,
                   VkFence _fence)
{
   KS_FROM_HANDLE(ks_queue, q, _queue);
   KS_FROM_HANDLE(ks_fence, fence, _fence);
   if (bindInfoCount == 0 && fence)
      return ks_submit_one(q, 0, NULL, 0, NULL, 0, NULL, NULL, fence, true);
   return VK_ERROR_FEATURE_NOT_PRESENT;
}
