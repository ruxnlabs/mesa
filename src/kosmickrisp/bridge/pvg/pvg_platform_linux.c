/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Linux implementation of pvg_platform.h over /dev/dri/renderD* ioctls.
 */

#include "pvg_platform.h"
#include "wire/pvg_drm.h"

#include "util/macros.h"

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#ifndef PVG_QUEUE_FENCE_IN
#define PVG_QUEUE_FENCE_IN (1u << 1)
#endif

#ifndef DRM_IOCTL_PVG_BO_INFO
#define DRM_PVG_BO_INFO 0x09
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
#define DRM_IOCTL_PVG_BO_INFO                                                  \
   DRM_IOWR(DRM_COMMAND_BASE + DRM_PVG_BO_INFO, struct drm_pvg_bo_info)
#endif

struct pvg_platform {
   int fd;
};

static int
pvg_ioctl(int fd, unsigned long request, void *arg)
{
   int ret;
   do {
      ret = ioctl(fd, request, arg);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));
   return ret == -1 ? -errno : ret;
}

static int
open_pvg(void)
{
   const char *path = getenv("KK_PVG_DEVICE");
   if (path)
      return open(path, O_RDWR | O_CLOEXEC);

   for (int minor = 128; minor < 192; minor++) {
      char name[64];
      snprintf(name, sizeof(name), "/dev/dri/renderD%d", minor);
      int fd = open(name, O_RDWR | O_CLOEXEC);
      if (fd < 0)
         continue;
      char driver[16] = {0};
      struct drm_version version = {
         .name = driver,
         .name_len = sizeof(driver) - 1,
      };
      if (pvg_ioctl(fd, DRM_IOCTL_VERSION, &version) == 0 &&
          strcmp(driver, "pvg") == 0)
         return fd;
      close(fd);
   }
   return -1;
}

struct pvg_platform *
pvg_platform_open(void)
{
   int fd = open_pvg();
   if (fd < 0)
      return NULL;
   struct pvg_platform *p = calloc(1, sizeof(*p));
   if (!p) {
      close(fd);
      return NULL;
   }
   p->fd = fd;
   return p;
}

void
pvg_platform_close(struct pvg_platform *p)
{
   if (!p)
      return;
   if (p->fd >= 0)
      close(p->fd);
   free(p);
}

uint64_t
pvg_platform_get_param(struct pvg_platform *p, uint32_t param)
{
   struct drm_pvg_get_param get = {.param = param};
   if (pvg_ioctl(p->fd, DRM_IOCTL_PVG_GET_PARAM, &get))
      return 0;
   return get.value;
}

/* No parameter says it: 64 MiB up to version 2 of the interface, 256 MiB
 * since version 3 (PVG_BO_MAX_BYTES, pvg_bo.c). */
uint64_t
pvg_platform_max_bo_bytes(struct pvg_platform *p)
{
   return pvg_platform_get_param(p, PVG_PARAM_UAPI_VERSION) >= 3
             ? 256ull << 20
             : 64ull << 20;
}

bool
pvg_platform_get_luid(struct pvg_platform *p, uint8_t luid[8])
{
   (void)p;
   memset(luid, 0, 8);
   return false;
}

int
pvg_platform_get_drm_fd(struct pvg_platform *p)
{
   return p ? p->fd : -1;
}

int
pvg_platform_bo_create(struct pvg_platform *p, uint64_t size,
                       struct pvg_bo_info *out)
{
   struct drm_pvg_bo_create bo = {.size = size};
   int ret = pvg_ioctl(p->fd, DRM_IOCTL_PVG_BO_CREATE, &bo);
   if (ret)
      return ret;
   void *cpu =
      mmap(NULL, bo.size, PROT_READ | PROT_WRITE, MAP_SHARED, p->fd, bo.offset);
   if (cpu == MAP_FAILED) {
      ret = -errno;
      struct drm_gem_close close_bo = {.handle = bo.handle};
      pvg_ioctl(p->fd, DRM_IOCTL_GEM_CLOSE, &close_bo);
      return ret ? ret : -ENOMEM;
   }
   *out = (struct pvg_bo_info){
      .handle = bo.handle,
      .size = bo.size,
      .address = bo.address,
      .cpu = cpu,
   };
   return 0;
}

int
pvg_platform_surface_create(struct pvg_platform *p, uint32_t width,
                            uint32_t height, bool cpu_map,
                            struct pvg_bo_info *out)
{
   struct drm_pvg_bo_create bo = {
      .flags = PVG_BO_SURFACE,
      .width = width,
      .height = height,
   };
   int ret = pvg_ioctl(p->fd, DRM_IOCTL_PVG_BO_CREATE, &bo);
   if (ret)
      return ret;
   void *cpu = NULL;
   if (cpu_map) {
      cpu = mmap(NULL, bo.size, PROT_READ | PROT_WRITE, MAP_SHARED, p->fd,
                 bo.offset);
      if (cpu == MAP_FAILED) {
         ret = -errno;
         struct drm_gem_close close_bo = {.handle = bo.handle};
         pvg_ioctl(p->fd, DRM_IOCTL_GEM_CLOSE, &close_bo);
         return ret ? ret : -ENOMEM;
      }
   }
   *out = (struct pvg_bo_info){
      .handle = bo.handle,
      .width = width,
      .height = height,
      .pitch = bo.pitch,
      .size = bo.size,
      .cpu = cpu,
   };
   return 0;
}

void
pvg_platform_bo_destroy(struct pvg_platform *p, uint32_t handle, void *cpu,
                        uint64_t size, bool surface)
{
   (void)surface;
   if (cpu && size)
      munmap(cpu, size);
   if (handle) {
      struct drm_gem_close close_bo = {.handle = handle};
      pvg_ioctl(p->fd, DRM_IOCTL_GEM_CLOSE, &close_bo);
   }
}

int
pvg_platform_object_create(struct pvg_platform *p, uint32_t id, uint32_t kind,
                           uint32_t handle, uint32_t flags, uint64_t offset,
                           uint64_t size, const void *data, uint32_t data_size)
{
   struct drm_pvg_object_create create = {
      .id = id,
      .kind = kind,
      .handle = handle,
      .flags = flags,
      .offset = offset,
      .size = size,
      .data = (uintptr_t)data,
      .data_size = data_size,
   };
   return pvg_ioctl(p->fd, DRM_IOCTL_PVG_OBJECT_CREATE, &create);
}

int
pvg_platform_object_destroy(struct pvg_platform *p, uint32_t id)
{
   struct drm_pvg_object_destroy destroy = {.id = id};
   return pvg_ioctl(p->fd, DRM_IOCTL_PVG_OBJECT_DESTROY, &destroy);
}

int
pvg_platform_object_placement(struct pvg_platform *p, uint32_t id,
                              uint64_t words[2])
{
   struct drm_pvg_object_placement placement = {.id = id};
   int ret = pvg_ioctl(p->fd, DRM_IOCTL_PVG_OBJECT_PLACEMENT, &placement);
   if (ret == 0) {
      words[0] = placement.words[0];
      words[1] = placement.words[1];
   }
   return ret;
}

int
pvg_platform_submit(struct pvg_platform *p,
                    const struct pvg_resource *resources,
                    uint32_t resource_count, const struct pvg_cmd_buf *buffers,
                    uint32_t buffer_count, bool queued, int fence_in,
                    uint64_t *stamp_out, int *fence_out)
{
   /* As many as the kernel driver says it takes (GET_PARAM, MAX_RESOURCES
    * and MAX_BUFFERS), which the bridge asks before it fills a submit: 256
    * and 16 on a kernel driver of before, thousands and 90 on one of now. The
    * resource list is the kernel's own layout and goes in as it is; the
    * command buffers are copied, at most the bridge's 128 a submit. */
   static_assert(sizeof(struct pvg_resource) == sizeof(struct drm_pvg_resource) &&
                    offsetof(struct pvg_resource, id) ==
                       offsetof(struct drm_pvg_resource, id) &&
                    offsetof(struct pvg_resource, flags) ==
                       offsetof(struct drm_pvg_resource, flags),
                 "a resource is the kernel driver's");
   const struct drm_pvg_resource *drm_res =
      (const struct drm_pvg_resource *)resources;
   struct drm_pvg_command_buffer drm_bufs[128];
   if (buffer_count > ARRAY_SIZE(drm_bufs))
      return -E2BIG;
   for (uint32_t i = 0; i < buffer_count; i++)
      drm_bufs[i] = (struct drm_pvg_command_buffer){
         .handle = buffers[i].handle,
         .offset = buffers[i].offset,
         .size = buffers[i].size,
      };
   if (fence_out)
      *fence_out = -1;
   if (queued) {
      struct drm_pvg_queue q = {
         .resources = (uintptr_t)drm_res,
         .buffers = (uintptr_t)drm_bufs,
         .resource_count = resource_count,
         .buffer_count = buffer_count,
         .flags = PVG_QUEUE_FENCE_OUT | (fence_in >= 0 ? PVG_QUEUE_FENCE_IN : 0),
         .fence_fd = fence_in,
      };
      int ret = pvg_ioctl(p->fd, DRM_IOCTL_PVG_QUEUE, &q);
      if (ret == 0) {
         if (stamp_out)
            *stamp_out = q.stamp;
         if (fence_out)
            *fence_out = q.fence_fd;
      }
      return ret;
   }
   struct drm_pvg_submit submit = {
      .resources = (uintptr_t)drm_res,
      .buffers = (uintptr_t)drm_bufs,
      .resource_count = resource_count,
      .buffer_count = buffer_count,
   };
   return pvg_ioctl(p->fd, DRM_IOCTL_PVG_SUBMIT, &submit);
}

int
pvg_platform_wait(struct pvg_platform *p, uint64_t stamp, int64_t timeout_ns)
{
   struct drm_pvg_wait wait = {.stamp = stamp, .timeout_ns = timeout_ns};
   return pvg_ioctl(p->fd, DRM_IOCTL_PVG_WAIT, &wait);
}

int
pvg_platform_sync(struct pvg_platform *p, const uint32_t *ids, uint32_t count)
{
   struct drm_pvg_sync sync = {
      .ids = (uintptr_t)ids,
      .count = count,
   };
   return pvg_ioctl(p->fd, DRM_IOCTL_PVG_SYNC, &sync);
}

int
pvg_platform_surface_import_token(struct pvg_platform *p, uint64_t token,
                                  struct pvg_bo_info *out)
{
   (void)p;
   (void)token;
   (void)out;
   return -ENOSYS;
}

int
pvg_platform_query_my_surfaces(struct pvg_platform *p,
                               struct pvg_my_surface_entry *entries,
                               uint32_t max_entries, uint32_t *total_out)
{
   (void)p;
   (void)entries;
   (void)max_entries;
   if (total_out)
      *total_out = 0;
   return -ENOSYS;
}

int
pvg_platform_prime_import(struct pvg_platform *p, int fd, bool *surface,
                          struct pvg_bo_info *out)
{
   struct drm_prime_handle prime = {.fd = fd};
   int ret = pvg_ioctl(p->fd, DRM_IOCTL_PRIME_FD_TO_HANDLE, &prime);
   if (ret)
      return ret;
   struct drm_pvg_bo_info info = {.handle = prime.handle};
   ret = pvg_ioctl(p->fd, DRM_IOCTL_PVG_BO_INFO, &info);
   if (ret || (info.flags & PVG_BO_INFO_OTHER_DEVICE)) {
      *out = (struct pvg_bo_info){.handle = prime.handle};
      return ret ? ret : -EINVAL;
   }
   void *cpu = mmap(NULL, info.size, PROT_READ | PROT_WRITE, MAP_SHARED, p->fd,
                    info.offset);
   if (cpu == MAP_FAILED) {
      ret = -errno;
      *out = (struct pvg_bo_info){.handle = prime.handle};
      return ret ? ret : -ENOMEM;
   }
   *surface = (info.flags & PVG_BO_SURFACE) != 0;
   *out = (struct pvg_bo_info){
      .handle = prime.handle,
      .width = info.width,
      .height = info.height,
      .pitch = info.pitch,
      .size = info.size,
      .cpu = cpu,
   };
   return 0;
}

int
pvg_platform_prime_export(struct pvg_platform *p, uint32_t handle)
{
   struct drm_prime_handle prime = {
      .handle = handle,
      .flags = DRM_CLOEXEC | DRM_RDWR,
      .fd = -1,
   };
   int ret = pvg_ioctl(p->fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime);
   return ret ? ret : prime.fd;
}
