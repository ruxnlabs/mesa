/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom, guest side: what KosmicKrisp's WSI needs for a swapchain on the pvg
 * DRM node (PROTOCOL.md section 7).
 *
 *  - Swapchain images are surfaces: a pvg surface buffer object (BO_CREATE
 *    with PVG_BO_SURFACE, as bridge/pvg makes them, so KMS and the
 *    compositor take its dma-buf as today), announced to the helper as a
 *    region of kind KOSM_REGION_SURFACE (BYPASS_REGION with the BO's handle;
 *    the kernel maps the surface at once and writes K_REGION_NEW with the
 *    mapping id, size, pitch and format). The image's texture is then an
 *    ordinary CREATE_TEXTURE over that region, offset 0: the helper renders
 *    into the guest's pages through the mapper's IOSurface.
 *  - Imported dma-bufs that are surfaces take the same way with
 *    KOSM_REGION_IMPORTED. A dma-buf that is no surface is refused here (a
 *    GUEST region needs contiguous pages, which an imported BO has not).
 *  - Fence out (present): a sync_file of the queue's last commit
 *    (BYPASS_FENCE); Mesa's WSI puts it on the dma-buf.
 *  - Fence in (acquire): BYPASS_GATE turns the sync_file into an event slot
 *    the kernel sets when it signals; the queue writes QUEUE_WAIT_GATE
 *    (slot, value) before its next COMMIT, and the helper holds that queue's
 *    later commits until the slot is set. While the kernel answers
 *    EOPNOTSUPP, the caller waits on the CPU (mtl_device_add_fence_in's
 *    false).
 *
 * This file owns no seam function itself: the bridge's mtl_heap/mtl_device
 * code (bridge/remote/ *.c, its own heap and queue objects) calls the
 * kosm_wsi_* functions below, one line each. Their prototypes are here, for
 * kosm_guest_wsi.h.
 */

#include <errno.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "drm.h"

#include "kosm_drm.h"
#include "kosm_guest_kernel.h"
#include "kosm_protocol.h"
#include "../pvg/wire/pvg_drm.h"

/* ------------------------------------------------------------------------
 * For kosm_guest.h: the interface of this file
 * ------------------------------------------------------------------------ */

/* A surface region: one swapchain image (or an imported surface). */
struct kosm_wsi_surface {
   uint32_t handle;     /* GEM handle on k->fd */
   uint32_t region;     /* Kosmodrom region id: kosm_ref.region of its texture */
   uint32_t serial;
   uint32_t width, height;
   uint32_t pitch;      /* bytes a row, the kernel's */
   uint64_t size;       /* bytes of the BO */
   uint64_t map_offset; /* mmap offset on k->fd, for lazy CPU map */
   void *cpu;           /* the BO mapped, read-write, or NULL */
   bool imported;       /* from a dma-buf: the handle may be shared */
   bool memory;         /* its region is the pages, not the picture */
};

/* mtl_new_heap_surface: a new surface of width x height, BGRA8. 0 or a
 * negative errno. */
int kosm_wsi_surface_new(struct kosm_kernel *k, uint32_t width, uint32_t height,
                        struct kosm_wsi_surface *out);

/* Import an already-acquired GEM handle of this device: takes ownership of
 * handle (closes it on error). 0 and a surface region, -ENOTSUP for a BO that
 * is no surface (*is_surface false), another negative errno otherwise. */
int kosm_wsi_surface_import_handle(struct kosm_kernel *k, uint32_t handle,
                                  struct kosm_wsi_surface *out,
                                  bool *is_surface);

/* The same for the buffer's pages as plain memory: a region of kind GUEST
 * (PVG_FEATURE_BO_MEMORY, which kosm_wsi_takes_memory asks for). */
int kosm_wsi_memory_import_handle(struct kosm_kernel *k, uint32_t handle,
                                 struct kosm_wsi_surface *out);
bool kosm_wsi_takes_memory(struct kosm_kernel *k);

/* mtl_new_heap_from_dma_buf for a dma-buf of this device: 0 and a surface
 * region, -ENOTSUP for a dma-buf that is no surface (*is_surface false),
 * another negative errno otherwise. The fd stays the caller's. */
int kosm_wsi_surface_import(struct kosm_kernel *k, int dmabuf_fd,
                           struct kosm_wsi_surface *out, bool *is_surface);

/* Lazy CPU map of a surface BO, called only when CPU access is requested. */
void *kosm_wsi_surface_map(struct kosm_kernel *k, struct kosm_wsi_surface *s);

/* mtl_heap_export_dma_buf of a surface heap: a dma-buf fd the caller owns,
 * or a negative errno. */
int kosm_wsi_surface_export(struct kosm_kernel *k,
                           const struct kosm_wsi_surface *s);

/* The heap's destroy, after every texture over the region is destroyed
 * (delayed DESTROY rule, PROTOCOL.md section 3): REGION_FREE (the
 * kernel keeps the pages until the helper's free_done), unmap, GEM close. */
void kosm_wsi_surface_free(struct kosm_kernel *k, struct kosm_wsi_surface *s);

/* mtl_device_get_last_fence: a sync_file of commit_no on queue (the
 * queue's last COMMIT), the caller owns it; -1 when nothing was committed
 * yet (as bridge/pvg: no fence, the present needs none). */
int kosm_wsi_last_fence(struct kosm_kernel *k, uint32_t queue,
                       uint64_t commit_no);

/* Fence-in waits queued for a queue's next COMMIT: either a direct
 * cross-context GPU wait (KOSM_OP_QUEUE_WAIT_CTX) or a kernel gate slot
 * (KOSM_OP_QUEUE_WAIT_GATE). */
enum kosm_wsi_wait_kind {
   KOSM_WSI_WAIT_NONE = 0,
   KOSM_WSI_WAIT_GATE,
   KOSM_WSI_WAIT_CTX,
};

struct kosm_wsi_wait {
   uint32_t kind;             /* KOSM_WSI_WAIT_* */
   uint32_t slot;             /* GATE: event slot; CTX: producer_ctx */
   uint32_t producer_queue;   /* CTX: producer_queue */
   uint32_t producer_serial;  /* CTX: producer_open_serial */
   uint64_t value;            /* GATE: gate value; CTX: producer_commit_no */
};

#define KOSM_WSI_MAX_GATES 8u
struct kosm_wsi_gates {
   uint32_t count;
   struct kosm_wsi_wait wait[KOSM_WSI_MAX_GATES];
};

/* Acquire a kernel gate for sync_file fd without touching queue state. */
bool kosm_wsi_gate_acquire(struct kosm_kernel *k, int fd, uint32_t *slot,
                          uint64_t *value);

/* Acquire a direct cross-context wait (or already-signaled no-op, or fallback
 * kernel gate) for sync_file fd without touching queue state. */
bool kosm_wsi_wait_acquire(struct kosm_kernel *k, int fd,
                           struct kosm_wsi_wait *out);

/* mtl_device_add_fence_in: hands fd (stays the caller's) to FENCE_INFO /
 * BYPASS_GATE and keeps the wait for the queue's next commit. false when the
 * kernel has no gate (EOPNOTSUPP) or the queue's waits are full: the caller
 * waits on the CPU, as bridge/pvg's false means. Called under the queue's lock. */
bool kosm_wsi_fence_in(struct kosm_kernel *k, struct kosm_wsi_gates *gates,
                      int fd);

/* Right before a queue's COMMIT is written to the ring: moves up to room
 * queued waits into out, empties the taken slots, and returns the count.
 * Called under the queue's lock. */
uint32_t kosm_wsi_waits_take(struct kosm_wsi_gates *gates,
                             struct kosm_wsi_wait *out, uint32_t room);

/* Legacy helper: writes QUEUE_WAIT_GATE records for queued gate waits. */
uint32_t kosm_wsi_gates_take(struct kosm_wsi_gates *gates, uint32_t queue,
                            struct kosm_queue_event *out, uint32_t room);

/* ------------------------------------------------------------------------
 * The kernel calls this file needs beyond kosm_guest_kernel.h
 * ------------------------------------------------------------------------ */

/* BYPASS_REGION with a surface's handle. kosm_drm.h (1) has no handle field
 * yet (SURFACE and IMPORTED are "planned" there); this is the layout asked of
 * drm_pvg_bypass_region plus `handle` and `pad` at its end. When
 * kosm_drm.h has them, this struct and its request go and the real ones take
 * their place (one line each below). */
struct kosm_wsi_bypass_region {
   __u64 size;          /* in: 0 (the BO's); out: bytes */
   __u32 kind;          /* in: KOSM_REGION_SURFACE, or GUEST for the pages */
   __u32 flags;         /* in: KOSM_REGION_IMPORTED for a PRIME import */
   __u32 region;        /* out */
   __u32 serial;        /* out */
   __u64 mmap_offset;   /* out (unused for surfaces: the BO's own offset) */
   __u32 handle;        /* in, SURFACE: a GEM handle of this file that is a
                           pvg surface; the kernel maps it now and writes
                           K_REGION_NEW with mapping id, size, pitch, format */
   __u32 pad;
};
_Static_assert(sizeof(struct kosm_wsi_bypass_region) == 40, "region ioctl");
#define KOSM_WSI_IOCTL_REGION                                                \
   DRM_IOWR(DRM_COMMAND_BASE + DRM_PVG_BYPASS_REGION,                        \
            struct kosm_wsi_bypass_region)

#ifndef DRM_IOCTL_PVG_BO_INFO
/* BO_INFO of version 3 of the pvg interface, as bridge/pvg/mtl_heap.c has it
 * until the wire header is of version 3. */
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
#define DRM_IOCTL_PVG_BO_INFO                                                \
   DRM_IOWR(DRM_COMMAND_BASE + DRM_PVG_BO_INFO, struct drm_pvg_bo_info)
#endif

#ifndef PVG_FEATURE_BO_MEMORY
/* Of version 4 of the pvg interface: a buffer's pages as a GUEST region. */
#define PVG_PARAM_FEATURES 9
#define PVG_FEATURE_BO_MEMORY (1 << 9)
#endif

static int
wsi_ioctl(int fd, unsigned long request, void *arg)
{
   int ret;
   do {
      ret = ioctl(fd, request, arg);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));
   return ret == -1 ? -errno : 0;
}

static void
wsi_log(const char *what, int err)
{
   fprintf(stderr, "kosm wsi: %s: %s\n", what, strerror(-err));
}

static void
gem_close(int fd, uint32_t handle)
{
   struct drm_gem_close close_bo = {.handle = handle};
   wsi_ioctl(fd, DRM_IOCTL_GEM_CLOSE, &close_bo);
}

/* The surface's region: the kernel maps it now and tells the helper. */
static int
surface_region(struct kosm_kernel *k, struct kosm_wsi_surface *s)
{
   struct kosm_wsi_bypass_region r = {
      .kind = s->memory ? KOSM_REGION_GUEST : KOSM_REGION_SURFACE,
      .flags = s->imported ? KOSM_REGION_IMPORTED : 0,
      .handle = s->handle,
   };
   int ret = wsi_ioctl(k->fd, KOSM_WSI_IOCTL_REGION, &r);
   if (ret)
      return ret;
   if (!r.region || r.region >= k->regions_count)
      return -EPROTO;
   s->region = r.region;
   s->serial = r.serial;
   return 0;
}

static void
surface_map(struct kosm_kernel *k, struct kosm_wsi_surface *s, uint64_t offset)
{
   void *cpu = mmap(NULL, s->size, PROT_READ | PROT_WRITE, MAP_SHARED, k->fd,
                    (off_t)offset);
   s->cpu = cpu == MAP_FAILED ? NULL : cpu;
}

void *
kosm_wsi_surface_map(struct kosm_kernel *k, struct kosm_wsi_surface *s)
{
   if (!s->cpu && k->fd >= 0 && s->size)
      surface_map(k, s, s->map_offset);
   return s->cpu;
}

int
kosm_wsi_surface_new(struct kosm_kernel *k, uint32_t width, uint32_t height,
                    struct kosm_wsi_surface *out)
{
   memset(out, 0, sizeof(*out));
   if (k->fd < 0)
      return -ENODEV; /* loopback: no surfaces (acceptance draws offscreen) */

   struct drm_pvg_bo_create bo = {
      .flags = PVG_BO_SURFACE,
      .width = width,
      .height = height,
   };
   int ret = wsi_ioctl(k->fd, DRM_IOCTL_PVG_BO_CREATE, &bo);
   if (ret) {
      wsi_log("surface", ret);
      return ret;
   }
   out->handle = bo.handle;
   out->width = width;
   out->height = height;
   out->pitch = bo.pitch;
   out->size = bo.size;
   out->map_offset = bo.offset;
   ret = surface_region(k, out);
   if (ret) {
      wsi_log("surface region", ret);
      gem_close(k->fd, bo.handle);
      memset(out, 0, sizeof(*out));
      return ret;
   }
   return 0;
}

static int
import_handle(struct kosm_kernel *k, uint32_t handle, bool memory,
              struct kosm_wsi_surface *out, bool *is_surface)
{
   memset(out, 0, sizeof(*out));
   *is_surface = false;
   if (k->fd < 0)
      return -ENODEV;

   struct drm_pvg_bo_info info = {.handle = handle};
   int ret = wsi_ioctl(k->fd, DRM_IOCTL_PVG_BO_INFO, &info);
   if (!ret && (info.flags & PVG_BO_INFO_OTHER_DEVICE))
      ret = -EXDEV;
   if (!ret && !(info.flags & PVG_BO_SURFACE))
      ret = -ENOTSUP;
   if (ret) {
      /* PRIME of a BO of this file gives its own handle back: the bridge's heap
       * table decides before calling here whether the handle is its own
       * (bridge/pvg's heap_with_handle); this file closes only what it
       * took. */
      if (ret != -ENOTSUP)
         wsi_log("dma-buf info", ret);
      gem_close(k->fd, handle);
      return ret;
   }
   *is_surface = true;
   out->handle = handle;
   out->width = info.width;
   out->height = info.height;
   out->pitch = info.pitch;
   out->size = info.size;
   out->map_offset = info.offset;
   out->imported = true;
   out->memory = memory;
   ret = surface_region(k, out);
   if (ret) {
      wsi_log("imported surface region", ret);
      gem_close(k->fd, handle);
      memset(out, 0, sizeof(*out));
      return ret;
   }
   return 0;
}

int
kosm_wsi_surface_import_handle(struct kosm_kernel *k, uint32_t handle,
                              struct kosm_wsi_surface *out, bool *is_surface)
{
   return import_handle(k, handle, false, out, is_surface);
}

int
kosm_wsi_memory_import_handle(struct kosm_kernel *k, uint32_t handle,
                             struct kosm_wsi_surface *out)
{
   bool is_surface;
   return import_handle(k, handle, true, out, &is_surface);
}

bool
kosm_wsi_takes_memory(struct kosm_kernel *k)
{
   struct drm_pvg_get_param get = {.param = PVG_PARAM_FEATURES};
   return k->fd >= 0 && !wsi_ioctl(k->fd, DRM_IOCTL_PVG_GET_PARAM, &get) &&
          (get.value & PVG_FEATURE_BO_MEMORY);
}

int
kosm_wsi_surface_import(struct kosm_kernel *k, int dmabuf_fd,
                       struct kosm_wsi_surface *out, bool *is_surface)
{
   memset(out, 0, sizeof(*out));
   *is_surface = false;
   if (k->fd < 0)
      return -ENODEV;

   struct drm_prime_handle prime = {.fd = dmabuf_fd};
   int ret = wsi_ioctl(k->fd, DRM_IOCTL_PRIME_FD_TO_HANDLE, &prime);
   if (ret) {
      wsi_log("dma-buf import", ret);
      return ret;
   }
   return kosm_wsi_surface_import_handle(k, prime.handle, out, is_surface);
}

int
kosm_wsi_surface_export(struct kosm_kernel *k, const struct kosm_wsi_surface *s)
{
   if (k->fd < 0 || !s->handle)
      return -ENODEV;
   struct drm_prime_handle prime = {
      .handle = s->handle,
      .flags = DRM_CLOEXEC | DRM_RDWR,
      .fd = -1,
   };
   int ret = wsi_ioctl(k->fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime);
   return ret ? ret : prime.fd;
}

void
kosm_wsi_surface_free(struct kosm_kernel *k, struct kosm_wsi_surface *s)
{
   if (!s->handle)
      return;
   if (s->region)
      kosm_kernel_region_free(k, s->region, s->serial, NULL, 0);
   if (s->cpu)
      munmap(s->cpu, s->size);
   if (k->fd >= 0)
      gem_close(k->fd, s->handle);
   memset(s, 0, sizeof(*s));
}

int
kosm_wsi_last_fence(struct kosm_kernel *k, uint32_t queue, uint64_t commit_no)
{
   if (!commit_no)
      return -1;
   int fd = kosm_kernel_fence(k, queue, commit_no);
   if (fd < 0) {
      wsi_log("present fence", fd);
      /* Distinguish an actual ioctl failure (< -1) from "no commit queued"
       * (-1) so callers do not treat fence creation errors as signalled. */
      return fd < -1 ? fd : -EIO;
   }
   return fd;
}

bool
kosm_wsi_gate_acquire(struct kosm_kernel *k, int fd, uint32_t *slot,
                     uint64_t *value)
{
   uint32_t s = 0;
   uint64_t v = 0;
   int ret = kosm_kernel_gate(k, fd, &s, &v);
   if (ret) {
      if (ret != -EOPNOTSUPP)
         wsi_log("acquire gate", ret);
      return false;
   }
   if (s >= k->events_count || !v)
      return false;
   *slot = s;
   *value = v; /* what the kernel writes when it signals */
   return true;
}

bool
kosm_wsi_wait_acquire(struct kosm_kernel *k, int fd, struct kosm_wsi_wait *out)
{
   memset(out, 0, sizeof(*out));
   int info_ret = 0;
   if (k->page && (k->page->caps.features & KOSM_FEATURE_QUEUE_WAIT_CTX)) {
      uint32_t flags = 0, ctx_index = 0, pqueue = 0, pserial = 0;
      uint64_t pcommit = 0;
      info_ret = kosm_kernel_fence_info(k, fd, &flags, &ctx_index, &pqueue,
                                        &pserial, &pcommit);
      if (info_ret == 0) {
         const bool valid = pcommit && ctx_index < KOSM_MAX_CONTEXTS &&
                            pqueue < KOSM_MAX_QUEUES;
         if (flags & PVG_KOSM_FENCE_SIGNALED) {
            /* In deep the helper records this edge even though no GPU
             * wait is necessary. A completed foreign fence stays a no-op. */
            if (!valid || !(flags & PVG_KOSM_FENCE_HAS_PRODUCER) ||
                __atomic_load_n(&k->page->lens_level, __ATOMIC_RELAXED) < 2) {
               out->kind = KOSM_WSI_WAIT_NONE;
               return true;
            }
         }
         if (valid && (flags & (PVG_KOSM_FENCE_CTX_WAIT | PVG_KOSM_FENCE_SIGNALED))) {
            out->kind = KOSM_WSI_WAIT_CTX;
            out->slot = ctx_index;
            out->producer_queue = pqueue;
            out->producer_serial = pserial;
            out->value = pcommit;
            return true;
         }
      }
   }
   uint32_t slot = 0;
   uint64_t value = 0;
   if (!kosm_wsi_gate_acquire(k, fd, &slot, &value))
      return false;
   if (info_ret == -EINVAL) {
      /* Older kernels return -EINVAL from drm_ioctl() for an unknown driver
       * ioctl number; BYPASS_GATE succeeded on the same fd, so cache it. */
      __atomic_store_n(&k->fence_info_unavail, 1, __ATOMIC_RELAXED);
   }
   out->kind = KOSM_WSI_WAIT_GATE;
   out->slot = slot;
   out->value = value;
   return true;
}

bool
kosm_wsi_fence_in(struct kosm_kernel *k, struct kosm_wsi_gates *gates, int fd)
{
   if (gates->count >= KOSM_WSI_MAX_GATES)
      return false;
   struct kosm_wsi_wait w;
   if (!kosm_wsi_wait_acquire(k, fd, &w))
      return false;
   if (w.kind == KOSM_WSI_WAIT_NONE)
      return true;
   gates->wait[gates->count++] = w;
   return true;
}

uint32_t
kosm_wsi_waits_take(struct kosm_wsi_gates *gates, struct kosm_wsi_wait *out,
                    uint32_t room)
{
   uint32_t n = gates->count < room ? gates->count : room;
   for (uint32_t i = 0; i < n; i++)
      out[i] = gates->wait[i];
   /* What did not fit stays for the next commit. */
   for (uint32_t i = n; i < gates->count; i++)
      gates->wait[i - n] = gates->wait[i];
   gates->count -= n;
   return n;
}

uint32_t
kosm_wsi_gates_take(struct kosm_wsi_gates *gates, uint32_t queue,
                   struct kosm_queue_event *out, uint32_t room)
{
   uint32_t n = 0;
   uint32_t keep = 0;
   for (uint32_t i = 0; i < gates->count; i++) {
      if (gates->wait[i].kind == KOSM_WSI_WAIT_GATE && n < room) {
         out[n++] = (struct kosm_queue_event){
            .hdr = KOSM_HDR(KOSM_OP_QUEUE_WAIT_GATE,
                           KOSM_WORDS(struct kosm_queue_event), queue),
            .event = gates->wait[i].slot,
            .value = kosm_u64_make(gates->wait[i].value),
         };
      } else {
         gates->wait[keep++] = gates->wait[i];
      }
   }
   gates->count = keep;
   return n;
}
