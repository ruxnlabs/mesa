/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * mtl_heap.h, mtl_buffer.h and mtl_texture.h: memory. A heap is pages from
 * the kernel driver and one object of kind 1 over them; there is no heap
 * object on the wire (kind 13 is one, and it stays untouched). A buffer is a
 * range of it, a texture an object of kind 2 whose memory is a range of it.
 * A surface heap is a surface of the kernel driver, for the window system:
 * its one texture is an object of kind 11 over it.
 */

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/mtl_buffer.h"
#include "kosmickrisp/bridge/mtl_heap.h"
#include "kosmickrisp/bridge/mtl_texture.h"

#include "kk_image_layout.h"

#include "pvg_private.h"

#include "util/format/u_format.h"
#include "util/u_math.h"

#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

/* A slab's free ranges are kept from here on: util_vma_heap has no address
 * 0. */
#define PVG_SLAB_BASE PVG_SLAB_BYTES

static void
piece_destroy(struct pvg_heap *piece)
{
   struct pvg_device *dev = piece->dev;
   struct pvg_slab *slab = piece->slab;
   bool empty;

   simple_mtx_lock(&dev->slab_lock);
   util_vma_heap_free(&slab->free, PVG_SLAB_BASE + piece->offset, piece->size);
   slab->used -= piece->size;
   pvg_move(dev, slab_used, -(int64_t)piece->size);
   empty = slab->used == 0;
   if (empty) {
      util_dynarray_delete_unordered(&dev->slabs, struct pvg_slab *, slab);
      pvg_move(dev, slabs, -1);
      pvg_move(dev, slab_bytes, -(int64_t)slab->heap->size);
   }
   simple_mtx_unlock(&dev->slab_lock);
   pvg_log("piece of heap %u let go: %llu bytes at %#llx\n", piece->id,
           (unsigned long long)piece->size, (unsigned long long)piece->offset);

   /* An empty slab is given back, outside the lock: its object is
    * destroyed under the submit's. */
   if (empty) {
      util_vma_heap_finish(&slab->free);
      mtl_release(slab->heap);
      free(slab);
   }
}

static void
heap_destroy(struct pvg_object *object)
{
   struct pvg_heap *heap = (struct pvg_heap *)object;
   struct pvg_device *dev = heap->dev;

   if (heap->slab) {
      piece_destroy(heap);
      return;
   }

   if (heap->pageless) {
      pvg_move(dev, pageless_bytes, -(int64_t)heap->size);
      return;
   }

   if (heap->zeroes) {
      /* The kernel keeps the pages until the last texture over them is
       * destroyed. */
      pvg_stats_bo(dev, -(int64_t)heap->size);
      pvg_move(dev, zero_bytes, -(int64_t)heap->size);
      struct drm_gem_close close_bo = {.handle = heap->handle};
      pvg_ioctl(dev->fd, DRM_IOCTL_GEM_CLOSE, &close_bo);
      return;
   }

   if (heap->surface) {
      if (heap->cpu)
         munmap(heap->cpu, heap->size);
      struct drm_gem_close close_bo = {.handle = heap->handle};
      pvg_ioctl(dev->fd, DRM_IOCTL_GEM_CLOSE, &close_bo);
      return;
   }

   simple_mtx_lock(&dev->lock);
   util_dynarray_delete_unordered(&dev->heaps, struct pvg_heap *, heap);
   pvg_stats_lists(dev);
   pvg_stats_bo(dev, -(int64_t)heap->size);
   simple_mtx_unlock(&dev->lock);

   /* Command 37 for the buffer; the kernel keeps the memory until the host
    * has let go of it. */
   pvg_device_destroy_object(dev, heap->id);
   if (heap->cpu)
      munmap(heap->cpu, heap->size);
   struct drm_gem_close close_bo = {.handle = heap->handle};
   pvg_ioctl(dev->fd, DRM_IOCTL_GEM_CLOSE, &close_bo);
}

struct pvg_heap *
pvg_heap_new_alone(struct pvg_device *dev, uint64_t size)
{
   struct pvg_heap *heap =
      pvg_object_new(sizeof(*heap), PVG_TYPE_HEAP, NULL);
   if (heap == NULL)
      return NULL;
   heap->dev = dev;

   struct drm_pvg_bo_create bo = {.size = align64(size, PVG_WIRE_PAGE)};
   int ret = pvg_ioctl(dev->fd, DRM_IOCTL_PVG_BO_CREATE, &bo);
   if (ret) {
      pvg_log("a buffer object of %llu bytes: %s\n", (unsigned long long)size,
              strerror(-ret));
      pvg_count(dev, bo_refused, 1);
      pvg_scope_event(dev, PVG_E_bo_refused, PVG_NUMS(bo.size, -ret, 1));
      /* More than Vulkan was told an allocation can be: a refusal for
       * want of memory is the program's to meet, this one is not. */
      if (dev->max_bo_bytes && bo.size > dev->max_bo_bytes)
         pvg_fault(dev, PVG_E_heap_too_large,
                   PVG_NUMS(bo.size, dev->max_bo_bytes, -ret),
                   "a heap of %llu bytes is over the kernel driver's "
                   "largest buffer object, %llu",
                   (unsigned long long)bo.size,
                   (unsigned long long)dev->max_bo_bytes);
      free(heap);
      return NULL;
   }
   heap->handle = bo.handle;
   heap->size = bo.size;
   heap->cpu = mmap(NULL, bo.size, PROT_READ | PROT_WRITE, MAP_SHARED, dev->fd,
                    bo.offset);
   if (heap->cpu == MAP_FAILED) {
      heap->cpu = NULL;
      goto fail;
   }

   heap->id = pvg_device_new_id(dev, PVG_ID_HEAP);
   if (heap->id == 0)
      goto fail;
   struct drm_pvg_object_create create = {
      .id = heap->id,
      .kind = PVG_OBJECT_BUFFER,
      .handle = heap->handle,
      .offset = 0,
      .size = heap->size,
   };
   ret = pvg_ioctl(dev->fd, DRM_IOCTL_PVG_OBJECT_CREATE, &create);
   if (ret) {
      pvg_log("object %u of kind 1: %s\n", heap->id, strerror(-ret));
      pvg_scope_event(dev, PVG_E_object_refused,
                      PVG_NUMS(heap->id, PVG_OBJECT_BUFFER, -ret));
      pvg_device_free_id(dev, heap->id);
      heap->id = 0;
      goto fail;
   }

   heap->base.destroy = heap_destroy;
   simple_mtx_lock(&dev->lock);
   util_dynarray_append(&dev->heaps, heap);
   pvg_stats_lists(dev);
   pvg_stats_bo(dev, heap->size);
   simple_mtx_unlock(&dev->lock);
   pvg_log("heap %u: %llu bytes, handle %u\n", heap->id,
           (unsigned long long)heap->size, heap->handle);
   return heap;

fail:
   if (heap->cpu)
      munmap(heap->cpu, heap->size);
   struct drm_gem_close close_bo = {.handle = heap->handle};
   pvg_ioctl(dev->fd, DRM_IOCTL_GEM_CLOSE, &close_bo);
   free(heap);
   return NULL;
}

/* With the slabs' lock held: a new slab, in the device's list. */
static struct pvg_slab *
slab_new(struct pvg_device *dev)
{
   struct pvg_slab *slab = calloc(1, sizeof(*slab));
   if (slab == NULL)
      return NULL;
   slab->heap = pvg_heap_new_alone(dev, PVG_SLAB_BYTES);
   if (slab->heap == NULL) {
      free(slab);
      return NULL;
   }
   util_vma_heap_init(&slab->free, PVG_SLAB_BASE, slab->heap->size);
   util_dynarray_append(&dev->slabs, slab);
   pvg_count(dev, slabs_made, 1);
   pvg_move(dev, slabs, 1);
   pvg_most(dev, slabs_most, pvg_read(dev, slabs));
   pvg_move(dev, slab_bytes, slab->heap->size);
   pvg_most(dev, slab_bytes_most, pvg_read(dev, slab_bytes));
   pvg_log("heap %u is a slab\n", slab->heap->id);
   return slab;
}

/*
 * A heap that is a piece of a slab: the first slab with room, the oldest
 * first, or a new one. It costs no buffer object, no object number and no
 * entry in a submit's list of its own. Pieces start on the device's pages,
 * as a texture's memory must. What the piece holds is whatever the range
 * held before: Vulkan promises nothing of new memory.
 */
static struct pvg_heap *
piece_new(struct pvg_device *dev, uint64_t size)
{
   struct pvg_heap *piece =
      pvg_object_new(sizeof(*piece), PVG_TYPE_HEAP, NULL);
   if (piece == NULL)
      return NULL;
   size = align64(MAX2(size, 1), PVG_WIRE_PAGE);

   struct pvg_slab *slab = NULL;
   uint64_t at = 0;
   simple_mtx_lock(&dev->slab_lock);
   util_dynarray_foreach(&dev->slabs, struct pvg_slab *, s) {
      at = util_vma_heap_alloc(&(*s)->free, size, PVG_WIRE_PAGE);
      if (at) {
         slab = *s;
         break;
      }
   }
   if (slab == NULL) {
      slab = slab_new(dev);
      if (slab) {
         at = util_vma_heap_alloc(&slab->free, size, PVG_WIRE_PAGE);
         assert(at);
      }
   }
   if (slab == NULL || at == 0) {
      simple_mtx_unlock(&dev->slab_lock);
      free(piece);
      return NULL;
   }
   slab->used += size;
   pvg_count(dev, slab_pieces, 1);
   pvg_move(dev, slab_used, size);
   pvg_most(dev, slab_used_most, pvg_read(dev, slab_used));
   simple_mtx_unlock(&dev->slab_lock);

   piece->dev = dev;
   piece->slab = slab;
   piece->offset = at - PVG_SLAB_BASE;
   piece->size = size;
   piece->handle = slab->heap->handle;
   piece->id = slab->heap->id;
   piece->cpu = (uint8_t *)slab->heap->cpu + piece->offset;
   piece->base.destroy = heap_destroy;
   pvg_log("piece of heap %u: %llu bytes at %#llx\n", piece->id,
           (unsigned long long)size, (unsigned long long)piece->offset);
   return piece;
}

/* Creation */
mtl_heap *
mtl_new_heap(mtl_device *device, uint64_t size,
             enum mtl_resource_options resource_options)
{
   struct pvg_device *dev = device;
   if (dev->slabs_on && size <= PVG_SLAB_PIECE_MOST) {
      struct pvg_heap *piece = piece_new(dev, size);
      if (piece)
         return piece;
   }
   struct pvg_heap *heap = pvg_heap_new_alone(dev, size);
   if (heap)
      pvg_count(dev, heaps_large, 1);
   return heap;
}

mtl_heap *
mtl_new_heap_alone(mtl_device *device, uint64_t size,
                   enum mtl_resource_options resource_options)
{
   struct pvg_device *dev = device;
   struct pvg_heap *heap = pvg_heap_new_alone(dev, size);
   if (heap)
      pvg_count(dev, heaps_asked, 1);
   return heap;
}

/*
 * A heap without pages, KK_PVG_TEXTURE_PAGES=1. A texture of kind 2 names
 * guest memory, which the host loads it from at its first use and never
 * reads again: from then on its content is the host's, written by blits and
 * passes and read by them, and the guest's pages under it are zeroes held
 * for nothing (the bridge never sends command 53, which would write them).
 * A game's textures were held twice so, and the guest swapped.
 *
 * Such a heap is a size and nothing else. Every texture made in it lies
 * over the same buffer object of zeroes (zeroes_for), whatever its offset
 * in the heap: many textures over the same guest pages each keep their own
 * content, and pages written later change none (held against the device
 * with captures/pvg-cs2/pages/pagetest.c of the project that has the wire).
 * Nothing but a texture of kind 2 can be made in it: no buffer, no texture
 * over a buffer, no dma-buf, no address.
 */
mtl_heap *
mtl_new_heap_pageless(mtl_device *device, uint64_t size)
{
   struct pvg_device *dev = device;
   if (!dev->texture_pages_on)
      return NULL;
   struct pvg_heap *heap = pvg_object_new(sizeof(*heap), PVG_TYPE_HEAP, NULL);
   if (heap == NULL)
      return NULL;
   heap->dev = dev;
   heap->size = align64(MAX2(size, 1), PVG_WIRE_PAGE);
   heap->pageless = true;
   heap->base.destroy = heap_destroy;
   pvg_move(dev, pageless_bytes, heap->size);
   pvg_most(dev, pageless_bytes_most, pvg_read(dev, pageless_bytes));
   pvg_log("heap without pages: %llu bytes\n", (unsigned long long)heap->size);
   return heap;
}

/* The least the zeroes are, and each is a power of two: a smaller one
 * stays as long as a texture made over it does, so at worst there is one
 * of each size, which together are under four times the largest such
 * texture. As a rule the large textures come first and there are few. */
#define PVG_ZEROES_LEAST (1ull * 1024 * 1024)

/*
 * The buffer object of zeroes a texture of `bytes` in a heap without pages
 * lies over, kept for the caller: the device's, or a larger one that takes
 * its place. It has no object of kind 1 and no mapping: the kernel driver
 * hands out pages of zeroes, and no one here can write them.
 */
static struct pvg_heap *
zeroes_for(struct pvg_device *dev, uint64_t bytes)
{
   struct pvg_heap *zeroes, *old = NULL;

   simple_mtx_lock(&dev->slab_lock);
   zeroes = dev->zeroes;
   if (zeroes == NULL || zeroes->size < bytes) {
      zeroes = pvg_object_new(sizeof(*zeroes), PVG_TYPE_HEAP, NULL);
      struct drm_pvg_bo_create bo = {
         .size = MAX2(util_next_power_of_two64(bytes), PVG_ZEROES_LEAST),
      };
      int ret = zeroes ? pvg_ioctl(dev->fd, DRM_IOCTL_PVG_BO_CREATE, &bo)
                       : -ENOMEM;
      if (ret) {
         simple_mtx_unlock(&dev->slab_lock);
         pvg_log("zeroes of %llu bytes: %s\n", (unsigned long long)bo.size,
                 strerror(-ret));
         pvg_count(dev, bo_refused, 1);
         pvg_scope_event(dev, PVG_E_bo_refused, PVG_NUMS(bo.size, -ret, 7));
         free(zeroes);
         return NULL;
      }
      zeroes->dev = dev;
      zeroes->handle = bo.handle;
      zeroes->size = bo.size;
      zeroes->zeroes = true;
      zeroes->base.destroy = heap_destroy;
      pvg_stats_bo(dev, zeroes->size);
      pvg_move(dev, zero_bytes, zeroes->size);
      pvg_log("zeroes for textures without pages: %llu bytes, handle %u\n",
              (unsigned long long)zeroes->size, zeroes->handle);
      old = dev->zeroes;
      dev->zeroes = zeroes;
   }
   mtl_retain(zeroes);
   simple_mtx_unlock(&dev->slab_lock);
   /* Outside the lock: its textures keep it as long as they are. */
   mtl_release(old);
   return zeroes;
}

mtl_heap *
mtl_new_heap_surface(mtl_device *device, uint32_t width, uint32_t height,
                     uint32_t *pitch_B)
{
   struct pvg_device *dev = device;
   struct pvg_heap *heap =
      pvg_object_new(sizeof(*heap), PVG_TYPE_HEAP, NULL);
   if (heap == NULL)
      return NULL;
   heap->dev = dev;

   struct drm_pvg_bo_create bo = {
      .flags = PVG_BO_SURFACE,
      .width = width,
      .height = height,
   };
   int ret = pvg_ioctl(dev->fd, DRM_IOCTL_PVG_BO_CREATE, &bo);
   if (ret) {
      pvg_log("a surface of %ux%u: %s\n", width, height, strerror(-ret));
      pvg_count(dev, bo_refused, 1);
      pvg_scope_event(dev, PVG_E_bo_refused,
                      PVG_NUMS((uint64_t)width * height * 4, -ret, 2));
      free(heap);
      return NULL;
   }
   heap->handle = bo.handle;
   heap->size = bo.size;
   heap->surface = true;
   heap->width = width;
   heap->height = height;
   heap->pitch = bo.pitch;
   heap->cpu = mmap(NULL, bo.size, PROT_READ | PROT_WRITE, MAP_SHARED, dev->fd,
                    bo.offset);
   if (heap->cpu == MAP_FAILED) {
      heap->cpu = NULL;
      struct drm_gem_close close_bo = {.handle = heap->handle};
      pvg_ioctl(dev->fd, DRM_IOCTL_GEM_CLOSE, &close_bo);
      free(heap);
      return NULL;
   }
   heap->base.destroy = heap_destroy;
   if (pitch_B)
      *pitch_B = bo.pitch;
   pvg_log("surface: %ux%u, pitch %u, %llu bytes, handle %u\n", width, height,
           bo.pitch, (unsigned long long)bo.size, heap->handle);
   return heap;
}

#ifndef DRM_IOCTL_PVG_BO_INFO
/* BO_INFO of version 3 of the interface, from tools/pvg-linux/uapi/pvg_drm.h
 * at 6ac8562, until the bridge's copy of that header is of version 3. */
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

/* A heap of this file over the handle, when it has one: PRIME gives a
 * buffer object of the same file back as the handle it already has, which
 * must not be closed twice. */
static struct pvg_heap *
heap_with_handle(struct pvg_device *dev, uint32_t handle)
{
   struct pvg_heap *found = NULL;
   simple_mtx_lock(&dev->lock);
   util_dynarray_foreach(&dev->heaps, struct pvg_heap *, heap) {
      if ((*heap)->handle == handle)
         found = *heap;
   }
   util_dynarray_foreach(&dev->textures, struct pvg_texture *, texture) {
      if ((*texture)->surface && (*texture)->heap &&
          (*texture)->heap->handle == handle)
         found = (*texture)->heap;
   }
   if (found)
      mtl_retain(found);
   simple_mtx_unlock(&dev->lock);
   return found;
}

mtl_heap *
mtl_new_heap_from_dma_buf(mtl_device *device, int fd, bool *surface,
                          uint32_t *width, uint32_t *height)
{
   struct pvg_device *dev = device;
   struct drm_prime_handle prime = {.fd = fd};
   int ret = pvg_ioctl(dev->fd, DRM_IOCTL_PRIME_FD_TO_HANDLE, &prime);
   if (ret) {
      pvg_log("taking in dma-buf %d: %s\n", fd, strerror(-ret));
      pvg_count(dev, bo_refused, 1);
      pvg_scope_event(dev, PVG_E_bo_refused, PVG_NUMS(0, -ret, 5));
      return NULL;
   }
   struct drm_pvg_bo_info info = {.handle = prime.handle};
   ret = pvg_ioctl(dev->fd, DRM_IOCTL_PVG_BO_INFO, &info);
   if (ret || (info.flags & PVG_BO_INFO_OTHER_DEVICE)) {
      pvg_fault(dev, PVG_E_dma_buf_no_info, PVG_NUMS(-ret, info.flags),
                "taking in a dma-buf needs BO_INFO of the interface's "
                "version 3, and one of this device: %s, flags %#x",
                strerror(-ret), info.flags);
      struct pvg_heap *own = heap_with_handle(dev, prime.handle);
      if (own) {
         /* This file's own handle stays open. */
         mtl_release(own);
      } else {
         struct drm_gem_close close_bo = {.handle = prime.handle};
         pvg_ioctl(dev->fd, DRM_IOCTL_GEM_CLOSE, &close_bo);
      }
      return NULL;
   }
   *surface = info.flags & PVG_BO_SURFACE;
   *width = info.width;
   *height = info.height;

   struct pvg_heap *own = heap_with_handle(dev, prime.handle);
   if (own) {
      pvg_log("dma-buf %d is this file's handle %u\n", fd, prime.handle);
      return own;
   }

   struct pvg_heap *heap = pvg_object_new(sizeof(*heap), PVG_TYPE_HEAP, NULL);
   if (heap == NULL)
      goto fail_close;
   heap->dev = dev;
   heap->handle = prime.handle;
   heap->size = info.size;
   heap->cpu = mmap(NULL, info.size, PROT_READ | PROT_WRITE, MAP_SHARED,
                    dev->fd, info.offset);
   if (heap->cpu == MAP_FAILED) {
      heap->cpu = NULL;
      goto fail_free;
   }
   if (*surface) {
      heap->surface = true;
      heap->width = info.width;
      heap->height = info.height;
      heap->pitch = info.pitch;
   } else {
      /* A plain buffer object lies in this file's task too, at an address
       * of its own: an object of kind 1 over it, as mtl_new_heap makes. */
      heap->id = pvg_device_new_id(dev, PVG_ID_HEAP);
      if (heap->id == 0)
         goto fail_unmap;
      struct drm_pvg_object_create create = {
         .id = heap->id,
         .kind = PVG_OBJECT_BUFFER,
         .handle = heap->handle,
         .offset = 0,
         .size = heap->size,
      };
      ret = pvg_ioctl(dev->fd, DRM_IOCTL_PVG_OBJECT_CREATE, &create);
      if (ret) {
         pvg_log("object %u of kind 1 over a dma-buf: %s\n", heap->id,
                 strerror(-ret));
         pvg_scope_event(dev, PVG_E_object_refused,
                         PVG_NUMS(heap->id, PVG_OBJECT_BUFFER, -ret));
         pvg_device_free_id(dev, heap->id);
         goto fail_unmap;
      }
      simple_mtx_lock(&dev->lock);
      util_dynarray_append(&dev->heaps, heap);
      pvg_stats_lists(dev);
      pvg_stats_bo(dev, heap->size);
      simple_mtx_unlock(&dev->lock);
   }
   heap->base.destroy = heap_destroy;
   pvg_log("dma-buf %d taken in: handle %u, %s %ux%u pitch %u, %llu bytes\n",
           fd, heap->handle, *surface ? "surface" : "buffer", info.width,
           info.height, info.pitch, (unsigned long long)info.size);
   return heap;

fail_unmap:
   munmap(heap->cpu, heap->size);
fail_free:
   free(heap);
fail_close: {
   struct drm_gem_close close_bo = {.handle = prime.handle};
   pvg_ioctl(dev->fd, DRM_IOCTL_GEM_CLOSE, &close_bo);
   }
   return NULL;
}

int
mtl_heap_export_dma_buf(mtl_heap *heap)
{
   struct pvg_heap *h = heap;
   if (h->pageless) {
      pvg_fault(h->dev, PVG_E_pageless_use, PVG_NUMS(2, h->size),
                "a dma-buf of memory without pages is not given");
      return -1;
   }
   if (h->slab) {
      /* The handle is the slab's, with other heaps' memory in it. Memory
       * that is to leave is made with mtl_new_heap_alone. */
      pvg_fault(h->dev, PVG_E_dma_buf_of_piece, PVG_NUMS(h->size),
                "a dma-buf of a heap that is a piece of a slab is not "
                "given");
      return -1;
   }
   struct drm_prime_handle prime = {
      .handle = h->handle,
      .flags = DRM_CLOEXEC | DRM_RDWR,
      .fd = -1,
   };
   int ret = pvg_ioctl(h->dev->fd, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime);
   if (ret) {
      pvg_log("a dma-buf of handle %u: %s\n", h->handle, strerror(-ret));
      return -1;
   }
   return prime.fd;
}

uint64_t
pvg_heap_gpu(struct pvg_heap *heap)
{
   /* A surface does not lie in the task, nor does a heap without pages. */
   if (heap->surface || heap->pageless)
      return 0;
   /* A piece lies in its slab, which is placed once for all of them. */
   if (heap->slab) {
      uint64_t gpu = pvg_heap_gpu(heap->slab->heap);
      return gpu ? gpu + heap->offset : 0;
   }
   if (heap->gpu == 0) {
      /* A failure is said by the placing, and the heap, which is there
       * already, has no address: 0 is what its buffers answer then, and
       * mtl_set_address says an address of 0 set in a table. */
      uint64_t word = 0;
      if (pvg_device_place(heap->dev, &heap->id, 1, NULL, 0, NULL, 0, &word) == 0)
         heap->gpu = word;
   }
   return heap->gpu;
}

/* Utils */
uint64_t
mtl_heap_get_size(mtl_heap *heap)
{
   return ((struct pvg_heap *)heap)->size;
}

static void
buffer_destroy(struct pvg_object *object)
{
   struct pvg_buffer *buffer = (struct pvg_buffer *)object;
   mtl_release(buffer->owner);
}

/* Allocation from heap: a range of the heap's one buffer, or for a piece of
 * a slab a range of the slab's, so that all that reads a buffer's heap,
 * offset, address and mapping reads the slab's with the piece's offset
 * added here, once. */
mtl_buffer *
mtl_new_buffer_with_length(mtl_heap *heap, uint64_t size_B, uint64_t offset_B)
{
   struct pvg_heap *h = heap;
   if (offset_B + size_B > h->size)
      return NULL;
   struct pvg_buffer *buffer =
      pvg_object_new(sizeof(*buffer), PVG_TYPE_BUFFER, buffer_destroy);
   if (buffer == NULL)
      return NULL;
   buffer->owner = mtl_retain(h);
   buffer->heap = h->slab ? h->slab->heap : h;
   buffer->offset = h->offset + offset_B;
   buffer->length = size_B;
   return buffer;
}

uint64_t
mtl_buffer_get_length(mtl_buffer *buffer)
{
   return ((struct pvg_buffer *)buffer)->length;
}

uint64_t
mtl_buffer_get_gpu_address(mtl_buffer *buffer)
{
   struct pvg_buffer *b = buffer;
   uint64_t gpu = pvg_heap_gpu(b->heap);
   return gpu ? gpu + b->offset : 0;
}

void *
mtl_get_contents(mtl_buffer *buffer)
{
   struct pvg_buffer *b = buffer;
   /* Memory without pages has no contents a program can reach. */
   if (b->heap->cpu == NULL)
      return NULL;
   return (uint8_t *)b->heap->cpu + b->offset;
}

/* Textures */

/*
 * What a texture's memory is counted in: a pixel, or for a compressed
 * format its block, 4 by 4 pixels in 8 or 16 bytes for every BC format.
 */
struct pvg_texel {
   uint32_t width, height, bytes;
};

static struct pvg_texel
texel_of(enum pipe_format format)
{
   return (struct pvg_texel){
      .width = util_format_get_blockwidth(format),
      .height = util_format_get_blockheight(format),
      .bytes = util_format_get_blocksize(format),
   };
}

static bool
texel_is_block(struct pvg_texel texel)
{
   return texel.width != 1 || texel.height != 1;
}

/* The BC formats: S3TC (BC1 to BC3), RGTC (BC4, BC5) and BPTC (BC6H, BC7). */
static bool
format_is_bc(enum pipe_format format)
{
   enum util_format_layout layout = util_format_description(format)->layout;
   return layout == UTIL_FORMAT_LAYOUT_S3TC ||
          layout == UTIL_FORMAT_LAYOUT_RGTC ||
          layout == UTIL_FORMAT_LAYOUT_BPTC;
}

static uint64_t
texture_bytes(const struct pvg_wire_texture *desc, struct pvg_texel texel)
{
   if (texel_is_block(texel))
      return pvg_wire_compressed_texture_bytes(desc, texel.width, texel.height,
                                               texel.bytes);
   return pvg_wire_texture_bytes(desc, texel.bytes);
}

static uint64_t
texture_slice_bytes(const struct pvg_wire_texture *desc, struct pvg_texel texel)
{
   if (texel_is_block(texel))
      return pvg_wire_compressed_texture_slice_bytes(desc, texel.width,
                                                     texel.height, texel.bytes);
   return pvg_wire_texture_slice_bytes(desc, texel.bytes);
}

static bool
texture_desc(const struct kk_image_layout *layout, struct pvg_wire_texture *desc,
             bool bc_3d, bool msaa2)
{
   pvg_wire_texture_init(desc);
   desc->type = layout->type;
   desc->format = layout->format.mtl;
   desc->width = layout->width_px;
   desc->height = layout->height_px;
   desc->depth = layout->depth_px;
   desc->levels = layout->levels;
   desc->samples = layout->sample_count_sa;
   desc->array_length = layout->layers;
   desc->usage = layout->usage;
   /* No shader writes a compressed texture: an image a program means to
    * store into through views of another format asks for it, and its views
    * are textures of their own (kk_image_view.c). */
   if (util_format_is_compressed(layout->format.pipe))
      desc->usage &= ~(uint32_t)MTL_TEXTURE_USAGE_SHADER_WRITE;
   desc->gpu_optimized = layout->optimized_layout;
   /* What tools/pvg-wire writes and the helper was seen to take: 2D
    * textures, 2D arrays and 3D textures, with levels, of one sample, and
    * 2D textures and 2D arrays of four samples, and of two (the same
    * description with the other number; KK_PVG_MSAA2=0: not). The types
    * KosmicKrisp makes; its cubes are views of 2D arrays. */
   bool type = (layout->type == MTL_TEXTURE_TYPE_2D && layout->layers == 1 &&
                layout->depth_px == 1) ||
               (layout->type == MTL_TEXTURE_TYPE_2D_ARRAY &&
                layout->depth_px == 1) ||
               (layout->type == MTL_TEXTURE_TYPE_3D && layout->layers == 1);
   bool multisample =
      (layout->type == MTL_TEXTURE_TYPE_2D_MULTISAMPLE &&
       layout->layers == 1 && layout->depth_px == 1) ||
      (layout->type == MTL_TEXTURE_TYPE_2D_ARRAY_MULTISAMPLE &&
       layout->depth_px == 1);
   /* A compressed texture is one of BC, in 2D, a 2D array or 3D: its
    * description says its block, and its rows are rows of blocks; a 3D
    * one's depth planes lie in each level one after the other, blocks of
    * one plane deep (KK_PVG_BC3D=0: no 3D one). */
   bool compressed = util_format_is_compressed(layout->format.pipe);
   bool bc = format_is_bc(layout->format.pipe) && type &&
             (bc_3d || layout->type != MTL_TEXTURE_TYPE_3D) &&
             layout->sample_count_sa == 1;
   return ((type && layout->sample_count_sa == 1) ||
           (multisample &&
            (layout->sample_count_sa == 4 ||
             (msaa2 && layout->sample_count_sa == 2)) &&
            layout->levels == 1)) &&
          (!compressed || bc) &&
          util_format_get_num_planes(layout->format.pipe) == 1;
}

/*
 * The room a texture takes in its heap, whole pages. KosmicKrisp takes an
 * array's layer stride as the size of one layer asked alone, and holds that
 * times the layers against the whole: room for each slice in whole pages,
 * though the texture's slices lie a slice apart.
 */
static uint64_t
texture_room(const struct pvg_wire_texture *desc, struct pvg_texel texel)
{
   uint64_t bytes = texture_bytes(desc, texel);
   if (desc->array_length > 1)
      bytes = desc->array_length *
              align64(texture_slice_bytes(desc, texel), PVG_WIRE_PAGE);
   return align64(MAX2(bytes, 1), PVG_WIRE_PAGE);
}

/* The planes of a Depth32Float_Stencil8: four bytes a pixel, and one. */
static const struct pvg_texel depth_texel = {1, 1, 4};
static const struct pvg_texel stencil_texel = {1, 1, 1};

/*
 * Depth32Float_Stencil8 is a texture of two planes to the helper, which
 * refuses it as one plane ("Dual plane mismatch pixelFormat: 260 planeCount:
 * 1"); the kernel driver makes no object of two planes. So the bridge makes
 * two textures of kind 2, one after the other in the memory: the depth in
 * Depth32Float, then the stencil in Stencil8. Passes, pipelines, views and
 * blits name each where Metal names a plane of the one texture.
 */
static bool
texture_is_split(const struct pvg_wire_texture *desc)
{
   return desc->format == MTL_PIXEL_FORMAT_Z32_FLOAT_S8X24_UINT;
}

static void
split_desc(const struct pvg_wire_texture *desc, struct pvg_wire_texture *depth,
           struct pvg_wire_texture *stencil)
{
   *depth = *stencil = *desc;
   depth->format = MTL_PIXEL_FORMAT_Z32_FLOAT;
   stencil->format = MTL_PIXEL_FORMAT_S8_UINT;
}

void
mtl_heap_texture_size_and_align_with_descriptor(mtl_device *device,
                                                struct kk_image_layout *layout,
                                                uint64_t *size_B,
                                                uint64_t *align_B)
{
   struct pvg_wire_texture desc, depth, stencil;
   struct pvg_device *dev = device;
   texture_desc(layout, &desc, dev->bc_3d_on, dev->msaa2_on);
   uint64_t bytes;
   if (texture_is_split(&desc)) {
      split_desc(&desc, &depth, &stencil);
      bytes = texture_room(&depth, depth_texel) +
              texture_room(&stencil, stencil_texel);
   } else {
      bytes = texture_room(&desc, texel_of(layout->format.pipe));
   }
   if (size_B)
      *size_B = bytes;
   if (align_B)
      *align_B = PVG_WIRE_PAGE;
}

uint64_t
mtl_device_texture_level_bytes(mtl_device *device,
                               struct kk_image_layout *layout)
{
   struct pvg_wire_texture desc;
   struct pvg_device *dev = device;
   texture_desc(layout, &desc, dev->bc_3d_on, dev->msaa2_on);
   /* Asked of one plane of a 3D level, as a 2D one. */
   desc.array_length = 1;
   desc.levels = 1;
   return texture_slice_bytes(&desc, texel_of(layout->format.pipe));
}

static void
surface_view_destroy(struct pvg_object *object)
{
   struct pvg_surface_view *view = (struct pvg_surface_view *)object;
   pvg_device_destroy_object(view->dev, view->id);
   mtl_release(view->texture);
}

static void
texture_destroy(struct pvg_object *object)
{
   struct pvg_texture *texture = (struct pvg_texture *)object;
   if (texture->linear) {
      /* Over a buffer: not among the device's textures. */
      pvg_device_destroy_object(texture->dev, texture->id);
      mtl_release(texture->heap);
      return;
   }
   if (texture->surface_view) {
      /* A view over a surface's texture: no later segment names it, and
       * its object goes when the segments that do have run. */
      simple_mtx_lock(&texture->dev->lock);
      util_dynarray_delete_unordered(&texture->dev->surface_views,
                                     struct pvg_surface_view *,
                                     texture->surface_view);
      simple_mtx_unlock(&texture->dev->lock);
      mtl_release(texture->surface_view);
      mtl_release(texture->parent);
      return;
   }
   if (texture->parent) {
      /* A view: of kind 8, or the texture itself. */
      if (texture->whole_view)
         pvg_move(texture->dev, views_whole, -1);
      if (texture->spared_view)
         pvg_move(texture->dev, views_spared, -1);
      if (texture->late) {
         /* Never read: it took no number, and has none to give back. */
         pvg_move(texture->dev, views_late_waiting, -1);
         pvg_count(texture->dev, views_late_never, 1);
      }
      if (texture->id != texture->parent->id)
         pvg_device_destroy_object(texture->dev, texture->id);
      mtl_release(texture->parent);
      return;
   }
   simple_mtx_lock(&texture->dev->lock);
   util_dynarray_delete_unordered(&texture->dev->textures, struct pvg_texture *,
                                  texture);
   pvg_stats_lists(texture->dev);
   if (texture->surface)
      pvg_move(texture->dev, surface_textures, -1);
   else if (texture->zeroes)
      pvg_move(texture->dev, texture_bytes_spared, -(int64_t)texture->bytes);
   else
      pvg_move(texture->dev, texture_bytes, -(int64_t)texture->bytes);
   simple_mtx_unlock(&texture->dev->lock);
   pvg_device_destroy_object(texture->dev, texture->id);
   if (texture->stencil)
      mtl_release(texture->stencil);
   mtl_release(texture->zeroes);
   mtl_release(texture->heap);
}

/* MTLPixelFormatBGRA8Unorm, MTLTextureUsageShaderRead | RenderTarget and
 * MTLStorageModeShared, from Metal's public headers: the cube's picture on
 * the display, the one form of kind 11 the helper has taken. A surface an
 * image of BGRA8 sRGB lies over has its texture in MTLPixelFormatBGRA8Unorm_
 * sRGB: the same bytes, written and read through the sRGB curve. One of
 * RGBA8 (MTLPixelFormatRGBA8Unorm and its sRGB form) has its texture in that
 * format: Metal lays a texture of any format of four bytes a pixel over an
 * IOSurface and writes the bytes in the texture's order. */
#define PVG_SURFACE_FORMAT 80
#define PVG_SURFACE_FORMAT_SRGB 81
#define PVG_SURFACE_FORMAT_RGBA 70
#define PVG_SURFACE_FORMAT_RGBA_SRGB 71
#define PVG_SURFACE_USAGE 5
#define PVG_SURFACE_STORAGE 0

/* The texture that is a surface heap's picture: an object of kind 11, made
 * as the cube makes it, but for its width. The kernel writes the head, the
 * surface's mapping. */
static mtl_texture *
surface_texture(struct pvg_heap *h, const struct kk_image_layout *layout,
                uint64_t offset)
{
   struct pvg_device *dev = h->dev;
   uint8_t description[PVG_WIRE_MOST_DESCRIPTION];

   /* The surface may be wider than the image, up to the next multiple of
    * four pixels, for its rows to lie 16 bytes apart. */
   if (layout->type != MTL_TEXTURE_TYPE_2D || layout->layers != 1 ||
       layout->levels != 1 || layout->sample_count_sa != 1 ||
       layout->depth_px != 1 || layout->width_px > h->width ||
       align(layout->width_px, 4) != h->width ||
       layout->height_px != h->height || offset != 0 ||
       (layout->format.mtl != PVG_SURFACE_FORMAT &&
        layout->format.mtl != PVG_SURFACE_FORMAT_SRGB &&
        layout->format.mtl != PVG_SURFACE_FORMAT_RGBA &&
        layout->format.mtl != PVG_SURFACE_FORMAT_RGBA_SRGB)) {
      pvg_fault(dev, PVG_E_surface_texture_shape,
                PVG_NUMS(h->width, h->height, layout->width_px,
                         layout->height_px, layout->format.mtl),
                "a surface's texture is one level of %ux%u in BGRA8 or RGBA8, "
                "and this is %ux%u format %u with %u levels",
                h->width, h->height, layout->width_px, layout->height_px,
                layout->format.mtl, layout->levels);
      return NULL;
   }

   struct pvg_texture *texture =
      pvg_object_new(sizeof(*texture), PVG_TYPE_TEXTURE, NULL);
   if (texture == NULL)
      return NULL;
   texture->dev = dev;
   texture->surface = true;
   pvg_wire_texture_init(&texture->desc);
   texture->desc.format = layout->format.mtl;
   /* As wide as the image, not as the surface, where the kernel driver
    * takes that: a shader's coordinates count in the texture's width, and
    * over the whole of a wider surface a sample of the image reads up to
    * three pixels right of its place. A window system that copies by
    * sampling moves the picture left with every copy. */
   texture->desc.width =
      dev->surface_texture_width ? layout->width_px : h->width;
   texture->desc.height = h->height;
   texture->desc.usage = PVG_SURFACE_USAGE;
   texture->desc.storage = PVG_SURFACE_STORAGE;
   if (layout->usage & ~(uint32_t)PVG_SURFACE_USAGE)
      pvg_log("a surface's texture asked for usage %#x, made with %#x\n",
              layout->usage, PVG_SURFACE_USAGE);
   texture->id = pvg_device_new_id(dev, PVG_ID_SURFACE_TEXTURE);
   if (texture->id == 0) {
      free(texture);
      return NULL;
   }
   size_t length = pvg_wire_surface_texture(description, sizeof(description),
                                            texture->id, &texture->desc, 0, 0);
   if (length <= PVG_WIRE_HEAD_SURFACE_TEXTURE)
      goto fail;
   struct drm_pvg_object_create create = {
      .id = texture->id,
      .kind = PVG_OBJECT_SURFACE_TEXTURE,
      .handle = h->handle,
      .data = (uintptr_t)(description + PVG_WIRE_HEAD_SURFACE_TEXTURE),
      .data_size = length - PVG_WIRE_HEAD_SURFACE_TEXTURE,
   };
   int ret = pvg_ioctl(dev->fd, DRM_IOCTL_PVG_OBJECT_CREATE, &create);
   if (ret) {
      pvg_log("object %u of kind 11: %s\n", texture->id, strerror(-ret));
      pvg_scope_event(dev, PVG_E_object_refused,
                      PVG_NUMS(texture->id, PVG_OBJECT_SURFACE_TEXTURE, -ret));
      goto fail;
   }
   texture->heap = mtl_retain(h);
   texture->render_id = texture->id;
   texture->base.destroy = texture_destroy;

   simple_mtx_lock(&dev->lock);
   util_dynarray_append(&dev->textures, texture);
   pvg_stats_lists(dev);
   pvg_move(dev, surface_textures, 1);
   simple_mtx_unlock(&dev->lock);
   /* It has no resource id: a shader reads it through a view. */
   pvg_log("surface texture %u: %ux%u over handle %u (%u wide)\n",
           texture->id, texture->desc.width, h->height, h->handle, h->width);
   return texture;

fail:
   pvg_device_free_id(dev, texture->id);
   free(texture);
   return NULL;
}

/* A texture of kind 2 over the heap's memory from `offset` on. */
static struct pvg_texture *
new_texture(struct pvg_heap *h, const struct pvg_wire_texture *wire_desc,
            struct pvg_texel texel, uint64_t offset)
{
   struct pvg_device *dev = h->dev;
   struct pvg_wire_texture desc = *wire_desc;
   uint8_t description[PVG_WIRE_MOST_DESCRIPTION];
   uint64_t bytes = align64(texture_bytes(&desc, texel), PVG_WIRE_PAGE);
   if (offset % PVG_WIRE_PAGE || offset + bytes > h->size)
      return NULL;
   /* In a heap without pages: over the zeroes, from their start. */
   struct pvg_heap *zeroes = NULL;
   if (h->pageless) {
      zeroes = zeroes_for(dev, bytes);
      if (zeroes == NULL)
         return NULL;
   }

   struct pvg_texture *texture =
      pvg_object_new(sizeof(*texture), PVG_TYPE_TEXTURE, NULL);
   if (texture == NULL) {
      mtl_release(zeroes);
      return NULL;
   }
   texture->dev = dev;
   texture->desc = desc;
   texture->zeroes = zeroes;
   texture->id = pvg_device_new_id(dev, PVG_ID_TEXTURE);
   if (texture->id == 0) {
      mtl_release(zeroes);
      free(texture);
      return NULL;
   }
   /* The kernel writes the head, the length and the page. */
   size_t length =
      texel_is_block(texel)
         ? pvg_wire_compressed_texture(description, sizeof(description),
                                       texture->id, &desc, 0, texel.width,
                                       texel.height, texel.bytes)
         : pvg_wire_texture(description, sizeof(description), texture->id,
                            &desc, 0, texel.bytes);
   if (length <= PVG_WIRE_HEAD_TEXTURE)
      goto fail;
   struct drm_pvg_object_create create = {
      .id = texture->id,
      .kind = PVG_OBJECT_TEXTURE,
      .handle = zeroes ? zeroes->handle : h->handle,
      /* In the buffer object: a piece's own offset in its slab too. */
      .offset = zeroes ? 0 : h->offset + offset,
      .size = bytes,
      .data = (uintptr_t)(description + PVG_WIRE_HEAD_TEXTURE),
      .data_size = length - PVG_WIRE_HEAD_TEXTURE,
   };
   int ret = pvg_ioctl(dev->fd, DRM_IOCTL_PVG_OBJECT_CREATE, &create);
   if (ret) {
      pvg_log("object %u of kind 2: %s\n", texture->id, strerror(-ret));
      pvg_scope_event(dev, PVG_E_object_refused,
                      PVG_NUMS(texture->id, PVG_OBJECT_TEXTURE, -ret));
      goto fail;
   }
   texture->heap = mtl_retain(h);
   texture->render_id = texture->id;
   texture->bytes = bytes;
   texture->base.destroy = texture_destroy;
   simple_mtx_lock(&dev->lock);
   util_dynarray_append(&dev->textures, texture);
   dev->textures_made++;
   pvg_stats_lists(dev);
   if (zeroes) {
      pvg_move(dev, texture_bytes_spared, bytes);
      pvg_most(dev, texture_bytes_spared_most,
               pvg_read(dev, texture_bytes_spared));
   } else {
      pvg_move(dev, texture_bytes, bytes);
      pvg_most(dev, texture_bytes_most, pvg_read(dev, texture_bytes));
   }
   simple_mtx_unlock(&dev->lock);

   uint64_t word = 0;
   if (pvg_device_place(dev, &texture->id, 1, NULL, 0, NULL, 0, &word)) {
      /* Said by the placing. With resource id 0 a shader would read no
       * texture through it: it is not made. */
      mtl_release(texture);
      return NULL;
   }
   texture->resource_id = word;
   pvg_log("texture %u: %ux%u format %u, resource id %#llx\n", texture->id,
           desc.width, desc.height, desc.format,
           (unsigned long long)texture->resource_id);
   return texture;

fail:
   pvg_device_free_id(dev, texture->id);
   mtl_release(zeroes);
   free(texture);
   return NULL;
}

struct pvg_texture *
pvg_device_pieces_target(struct pvg_device *dev)
{
   static simple_mtx_t once = SIMPLE_MTX_INITIALIZER;
   simple_mtx_lock(&once);
   if (!dev->pieces_tried) {
      struct pvg_wire_texture desc;
      pvg_wire_texture_init(&desc);
      desc.format = MTL_PIXEL_FORMAT_R8G8B8A8_UNORM;
      desc.width = desc.height = 16;
      /* As a program's render target is, which the helper takes. */
      desc.usage =
         MTL_TEXTURE_USAGE_SHADER_READ | MTL_TEXTURE_USAGE_RENDER_TARGET;
      struct pvg_heap *heap = pvg_heap_new_alone(dev, PVG_WIRE_PAGE);
      struct pvg_texture *texture =
         heap ? new_texture(heap, &desc, (struct pvg_texel){1, 1, 4}, 0)
              : NULL;
      /* The texture holds its heap. */
      mtl_release(heap);
      if (texture == NULL)
         pvg_log("no texture for the segments that name in pieces\n");
      simple_mtx_lock(&dev->lock);
      dev->pieces_target = texture;
      dev->pieces_tried = true;
      simple_mtx_unlock(&dev->lock);
   }
   simple_mtx_unlock(&once);
   return dev->pieces_target;
}

/* Without heaps that have no pages the stand-in takes the guest's memory,
 * a byte a pixel: none is made above this, and the pass goes as it is. */
#define PVG_STAND_IN_MOST_PAGED (64ull * 1024 * 1024)

struct pvg_texture *
pvg_device_stand_in(struct pvg_device *dev, uint64_t width, uint64_t height)
{
   static simple_mtx_t making = SIMPLE_MTX_INITIALIZER;
   struct pvg_texture *texture = NULL;

   if (!width || !height || width > 16384 || height > 16384)
      return NULL;
   simple_mtx_lock(&making);
   simple_mtx_lock(&dev->lock);
   if (dev->stand_in) {
      /* One that is too small gives way to one that holds both. */
      if (dev->stand_in->desc.width >= width &&
          dev->stand_in->desc.height >= height)
         texture = mtl_retain(dev->stand_in);
      width = MAX2(width, dev->stand_in->desc.width);
      height = MAX2(height, dev->stand_in->desc.height);
   }
   simple_mtx_unlock(&dev->lock);

   if (texture == NULL) {
      const struct pvg_texel texel = {1, 1, 1};
      struct pvg_wire_texture desc;
      pvg_wire_texture_init(&desc);
      desc.format = PVG_STAND_IN_FORMAT;
      desc.width = width;
      desc.height = height;
      /* As a program's render target is, which the helper takes. */
      desc.usage =
         MTL_TEXTURE_USAGE_SHADER_READ | MTL_TEXTURE_USAGE_RENDER_TARGET;
      uint64_t bytes = texture_room(&desc, texel);
      struct pvg_heap *heap = NULL;
      if (dev->texture_pages_on)
         heap = mtl_new_heap_pageless(dev, bytes);
      else if (bytes <= PVG_STAND_IN_MOST_PAGED)
         heap = pvg_heap_new_alone(dev, bytes);
      if (heap)
         texture = new_texture(heap, &desc, texel, 0);
      /* The texture holds its heap. */
      mtl_release(heap);
      if (texture) {
         simple_mtx_lock(&dev->lock);
         struct pvg_texture *old = dev->stand_in;
         dev->stand_in = mtl_retain(texture);
         simple_mtx_unlock(&dev->lock);
         mtl_release(old);
      } else {
         pvg_log("no stand-in of %llux%llu for a pass with nothing "
                 "attached\n",
                 (unsigned long long)width, (unsigned long long)height);
      }
   }
   simple_mtx_unlock(&making);
   return texture;
}

mtl_texture *
mtl_new_texture_with_descriptor(mtl_heap *heap,
                                const struct kk_image_layout *layout,
                                uint64_t offset)
{
   struct pvg_heap *h = heap;
   struct pvg_wire_texture desc, depth, stencil;

   if (h->surface)
      return surface_texture(h, layout, offset);

   if (!texture_desc(layout, &desc, h->dev->bc_3d_on, h->dev->msaa2_on)) {
      pvg_fault(h->dev, PVG_E_texture_type,
                PVG_NUMS(layout->type, layout->sample_count_sa,
                         layout->format.mtl, layout->levels, layout->layers),
                "a texture of type %u with %u samples is not written yet: "
                "%ux%ux%u in format %u (%s), %u levels, %u layers",
                layout->type, layout->sample_count_sa, layout->width_px,
                layout->height_px, layout->depth_px, layout->format.mtl,
                util_format_short_name(layout->format.pipe), layout->levels,
                layout->layers);
      return NULL;
   }
   if (!texture_is_split(&desc))
      return new_texture(h, &desc, texel_of(layout->format.pipe), offset);
   split_desc(&desc, &depth, &stencil);
   struct pvg_texture *texture = new_texture(h, &depth, depth_texel, offset);
   if (texture == NULL)
      return NULL;
   texture->stencil = new_texture(h, &stencil, stencil_texel,
                                  offset + texture_room(&depth, depth_texel));
   if (texture->stencil == NULL) {
      mtl_release(texture);
      return NULL;
   }
   return texture;
}

mtl_texture *
mtl_new_texture_with_descriptor_linear(mtl_buffer *buffer,
                                       const struct kk_image_layout *layout,
                                       uint64_t offset)
{
   /* Operation 9 as an object of kind 8, which names the heap's object of
    * kind 1: held against the helper as a 2D texture and as a texture
    * buffer (tools/pvg-wire's README, texture-buffer, texel-buffer). */
   struct pvg_buffer *b = buffer;
   struct pvg_heap *h = b->heap;
   struct pvg_device *dev = h->dev;
   if (h->pageless) {
      pvg_fault(dev, PVG_E_pageless_use, PVG_NUMS(1, h->size),
                "a texture over a buffer in memory without pages is not "
                "made");
      return NULL;
   }
   if (h->id == 0 ||
       (layout->type != MTL_TEXTURE_TYPE_2D &&
        layout->type != MTL_TEXTURE_TYPE_TEXTURE_BUFFER) ||
       layout->levels != 1 || layout->layers != 1 ||
       layout->sample_count_sa != 1 ||
       util_format_is_compressed(layout->format.pipe) ||
       util_format_get_num_planes(layout->format.pipe) != 1) {
      pvg_fault(b->heap->dev, PVG_E_linear_texture_type,
                PVG_NUMS(layout->type),
                "a texture over a buffer of type %u is not written",
                layout->type);
      return NULL;
   }

   struct pvg_texture *texture =
      pvg_object_new(sizeof(*texture), PVG_TYPE_TEXTURE, NULL);
   if (texture == NULL)
      return NULL;
   texture->dev = dev;
   pvg_wire_texture_init(&texture->desc);
   texture->desc.type = layout->type;
   texture->desc.format = layout->format.mtl;
   texture->desc.width = layout->width_px;
   texture->desc.height = layout->height_px;
   texture->desc.usage = layout->usage;
   texture->desc.gpu_optimized = false;
   texture->id = pvg_device_new_id(dev, PVG_ID_TEXTURE);
   if (texture->id == 0) {
      free(texture);
      return NULL;
   }
   uint8_t operation[64];
   size_t length = pvg_wire_texture_buffer(
      operation, sizeof(operation), texture->id, h->id, b->offset + offset,
      layout->linear_stride_B, &texture->desc);
   struct drm_pvg_object_create create = {
      .id = texture->id,
      .kind = PVG_OBJECT_TEXTURE_VIEW,
      .data = (uintptr_t)operation,
      .data_size = length,
   };
   int ret = length ? pvg_ioctl(dev->fd, DRM_IOCTL_PVG_OBJECT_CREATE, &create)
                    : -EINVAL;
   if (ret) {
      pvg_log("object %u, a texture over a buffer: %s\n", texture->id,
              strerror(-ret));
      pvg_scope_event(dev, PVG_E_object_refused,
                      PVG_NUMS(texture->id, PVG_OBJECT_TEXTURE_VIEW, -ret));
      pvg_device_free_id(dev, texture->id);
      free(texture);
      return NULL;
   }
   /* Like a view it is no resource: the heap is listed. The heap kept is
    * the one the buffer was made in, whose number is `h`'s. */
   texture->heap = mtl_retain(b->owner);
   texture->linear = true;
   texture->render_id = texture->id;
   texture->base.destroy = texture_destroy;
   uint64_t words[2] = {0};
   if (pvg_device_place(dev, &h->id, 1, NULL, 0, &texture->id, 1, words)) {
      /* Said by the placing; not made, as a texture of kind 2 is not. */
      mtl_release(texture);
      return NULL;
   }
   texture->resource_id = words[1];
   return texture;
}

void
mtl_heap_set_label(mtl_heap *heap, const char *label)
{
}

void
mtl_resource_set_label(mtl_resource *resource, const char *label)
{
}

uint32_t
mtl_texture_first_mipmap_in_tail(mtl_texture *texture)
{
   /* Sparse only. */
   return 0u;
}

/* Kind 8 is in version 2 of the interface: its tail is the whole operation,
 * with no head. */
#ifndef PVG_OBJECT_TEXTURE_VIEW
#define PVG_OBJECT_TEXTURE_VIEW 8
#endif

static uint8_t
mtl_swizzle(uint8_t pipe)
{
   /* MTLTextureSwizzle from pipe_swizzle. */
   static const uint8_t map[] = {
      [PIPE_SWIZZLE_X] = MTL_TEXTURE_SWIZZLE_RED,
      [PIPE_SWIZZLE_Y] = MTL_TEXTURE_SWIZZLE_GREEN,
      [PIPE_SWIZZLE_Z] = MTL_TEXTURE_SWIZZLE_BLUE,
      [PIPE_SWIZZLE_W] = MTL_TEXTURE_SWIZZLE_ALPHA,
      [PIPE_SWIZZLE_0] = MTL_TEXTURE_SWIZZLE_ZERO,
      [PIPE_SWIZZLE_1] = MTL_TEXTURE_SWIZZLE_ONE,
   };
   return pipe < ARRAY_SIZE(map) ? map[pipe] : MTL_TEXTURE_SWIZZLE_ZERO;
}

static uint32_t
view_type(VkImageViewType type)
{
   switch (type) {
   case VK_IMAGE_VIEW_TYPE_1D:
      return MTL_TEXTURE_TYPE_1D;
   case VK_IMAGE_VIEW_TYPE_1D_ARRAY:
      return MTL_TEXTURE_TYPE_1D_ARRAY;
   case VK_IMAGE_VIEW_TYPE_2D_ARRAY:
      return MTL_TEXTURE_TYPE_2D_ARRAY;
   case VK_IMAGE_VIEW_TYPE_CUBE:
      return MTL_TEXTURE_TYPE_CUBE;
   case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
      return MTL_TEXTURE_TYPE_CUBE_ARRAY;
   case VK_IMAGE_VIEW_TYPE_3D:
      return MTL_TEXTURE_TYPE_3D;
   default:
      return MTL_TEXTURE_TYPE_2D;
   }
}

/* Makes the object of a view: of kind 8, from the view's shape. 0, or
 * -EOPNOTSUPP for a view that is its texture whole on a kernel driver with
 * no kind 8, which is the texture then; any other errno when it has no
 * object. */
static int
view_object(struct pvg_texture *view)
{
   struct pvg_texture *base = view->parent;
   struct pvg_device *dev = view->dev;
   const struct pvg_view_shape *shape = &view->shape;
   uint8_t operation[64];
   size_t length;
   uint32_t id = pvg_device_new_id(dev, PVG_ID_VIEW);
   if (id == 0)
      return -ENOSPC;
   if (shape->plain) {
      length = pvg_wire_texture_view(operation, sizeof(operation), id,
                                     base->id, shape->format);
   } else {
      length = pvg_wire_texture_view_range(
         operation, sizeof(operation), id, base->id, shape->format,
         shape->type, shape->base_level, shape->levels, shape->base_layer,
         shape->layers, shape->identity ? NULL : shape->channels);
   }
   if (length == 0) {
      pvg_device_free_id(dev, id);
      return -EINVAL;
   }
   struct drm_pvg_object_create create = {
      .id = id,
      .kind = PVG_OBJECT_TEXTURE_VIEW,
      .data = (uintptr_t)operation,
      .data_size = length,
   };
   int ret = pvg_ioctl(dev->fd, DRM_IOCTL_PVG_OBJECT_CREATE, &create);
   if (ret) {
      pvg_device_free_id(dev, id);
      view->id = base->id;
      if (shape->whole) {
         /* Version 1 has no kind 8: a view that is its texture whole is
          * the texture. */
         return -EOPNOTSUPP;
      }
      pvg_fault(dev, PVG_E_view_refused, PVG_NUMS(-ret),
                "a view of part of a texture needs object kind 8, which "
                "the kernel driver refused: %s", strerror(-ret));
      return ret == -EOPNOTSUPP ? -EINVAL : ret;
   }
   /* A view is no resource: its base is listed, and the view named. */
   uint64_t words[2] = {0};
   ret = pvg_device_place(dev, &base->id, 1, NULL, 0, &id, 1, words);
   if (ret) {
      /* Said by the placing. The view has no object then, as when the
       * kernel driver refused it: one made late is tried again when next
       * asked for, any other is not made. */
      pvg_device_destroy_object(dev, id);
      view->id = base->id;
      return ret == -EOPNOTSUPP ? -EINVAL : ret;
   }
   uint64_t resource_id = words[1];
   if (shape->plain && shape->format == base->desc.format && !base->surface) {
      view->whole_view = true;
      pvg_move(dev, views_whole, 1);
   }
   view->desc.format = shape->format;
   view->desc.type = shape->type;
   view->desc.levels = shape->levels;
   /* The number last: who reads the view while it is made late on another
    * thread waits for it (pvg_view_need). */
   view->resource_id = resource_id;
   if (!shape->whole)
      view->render_id = id;
   view->id = id;
   if (base->surface) {
      pvg_log("view %u of surface texture %u, %s, format %u: resource id "
              "%#llx\n",
              view->id, base->id,
              shape->plain ? "operation 7"
                           : shape->identity ? "a range" : "swizzled",
              shape->format, (unsigned long long)view->resource_id);
      /* Without it no segment names the view, and its shader reads
       * nothing; the view is the view's own to destroy then. */
      struct pvg_surface_view *named = pvg_object_new(
         sizeof(*named), PVG_TYPE_SURFACE_VIEW, surface_view_destroy);
      if (named) {
         named->dev = dev;
         named->id = view->id;
         named->texture = mtl_retain(base);
         view->surface_view = named;
         simple_mtx_lock(&dev->lock);
         util_dynarray_append(&dev->surface_views, named);
         simple_mtx_unlock(&dev->lock);
      }
   }
   return 0;
}

mtl_texture *
mtl_new_texture_view_with(mtl_texture *texture,
                          const struct kk_view_layout *layout, bool swizzle)
{
   struct pvg_texture *base = texture;
   while (base->parent)
      base = base->parent;
   struct pvg_device *dev = base->dev;
   uint32_t format = layout->format.mtl;
   /* Of a Depth32Float_Stencil8 made as two textures: the stencil's view is
    * of the second, in Stencil8, the depth's of the first. */
   if (base->stencil) {
      if (format == MTL_PIXEL_FORMAT_X32_S8X24_UINT) {
         base = base->stencil;
         format = MTL_PIXEL_FORMAT_S8_UINT;
      } else if (format == MTL_PIXEL_FORMAT_Z32_FLOAT_S8X24_UINT) {
         format = MTL_PIXEL_FORMAT_Z32_FLOAT;
      }
   }

   bool identity = !swizzle || (layout->swizzle.red == PIPE_SWIZZLE_X &&
                                layout->swizzle.green == PIPE_SWIZZLE_Y &&
                                layout->swizzle.blue == PIPE_SWIZZLE_Z &&
                                layout->swizzle.alpha == PIPE_SWIZZLE_W);
   uint32_t type = view_type(layout->view_type);
   if (layout->sample_count_sa > 1)
      type = type == MTL_TEXTURE_TYPE_2D_ARRAY
                ? MTL_TEXTURE_TYPE_2D_ARRAY_MULTISAMPLE
                : MTL_TEXTURE_TYPE_2D_MULTISAMPLE;
   bool whole = format == base->desc.format &&
                layout->base_array_layer == 0 && layout->array_len == 1 &&
                layout->base_level == 0 &&
                layout->num_levels == base->desc.levels &&
                (type == MTL_TEXTURE_TYPE_2D ||
                 type == MTL_TEXTURE_TYPE_2D_ARRAY) &&
                identity;
   /* A view of a 3D or a multisample texture as all of it is that texture:
    * it spares an object. */
   bool whole_3d = (type == MTL_TEXTURE_TYPE_3D ||
                    type == MTL_TEXTURE_TYPE_2D_MULTISAMPLE ||
                    type == MTL_TEXTURE_TYPE_2D_ARRAY_MULTISAMPLE) &&
                   type == base->desc.type &&
                   format == base->desc.format &&
                   layout->base_level == 0 &&
                   layout->num_levels == base->desc.levels &&
                   layout->base_array_layer == 0 &&
                   layout->array_len == base->desc.array_length && identity;

   struct pvg_texture *view =
      pvg_object_new(sizeof(*view), PVG_TYPE_TEXTURE, texture_destroy);
   if (view == NULL)
      return NULL;
   *view = *base;
   view->stencil = NULL;
   view->base.refs = 1;
   view->base.destroy = texture_destroy;
   view->parent = mtl_retain(base);
   view->heap = NULL;
   view->zeroes = NULL;
   view->bytes = 0;
   view->whole_view = false;
   view->spared_view = false;
   view->render_id = whole ? base->id : 0;

   /* A 2D or 2D array view of a 3D texture (2D_ARRAY_COMPATIBLE) is only an
    * attachment, which names the depth plane (mtl_encoder.c): the texture. */
   bool planes_of_3d = base->desc.type == MTL_TEXTURE_TYPE_3D &&
                       (type == MTL_TEXTURE_TYPE_2D ||
                        type == MTL_TEXTURE_TYPE_2D_ARRAY);
   if (whole_3d || planes_of_3d) {
      view->id = base->id;
      view->render_id = base->id;
      return view;
   }
   /* A 2D view of a 2D texture as all of it, in its format: operation 7,
    * which says a texture and a format and nothing more. */
   bool plain = identity && layout->base_array_layer == 0 &&
                layout->array_len == 1 && layout->base_level == 0 &&
                layout->num_levels == base->desc.levels &&
                type == MTL_TEXTURE_TYPE_2D &&
                base->desc.type == MTL_TEXTURE_TYPE_2D;
   /* Such a view in the texture's own format says nothing the texture does
    * not: it is the texture, as a whole view of a 3D one is above, and a
    * shader reads it by the texture's own resource id, which the texture
    * has from its place (mtl_new_texture_with_descriptor). A game's
    * thousands of them take no object number so. Not over a surface, whose
    * texture has no resource id and is read through its view; not over a
    * texture that lies over a buffer, which no shader was seen to read by
    * its own; and not where the texture got none. KK_PVG_VIEW_WHOLE=0: an
    * object of its own, as before. */
   if (plain && format == base->desc.format && !base->surface &&
       !base->linear && base->resource_id != 0 && dev->view_whole_on) {
      view->id = base->id;
      view->render_id = base->id;
      view->spared_view = true;
      pvg_move(dev, views_spared, 1);
      pvg_log("a whole view of texture %u is the texture: resource id "
              "%#llx\n",
              base->id, (unsigned long long)view->resource_id);
      return view;
   }
   if (type == MTL_TEXTURE_TYPE_1D || type == MTL_TEXTURE_TYPE_1D_ARRAY) {
      /* Kind 8 was held against the helper with types 2D, 2D array, cube,
       * cube array, 3D, 2D multisample and its array (tools/pvg-wire's
       * README); KosmicKrisp makes no 1D textures. */
      pvg_fault(dev, PVG_E_view_type, PVG_NUMS(type),
                "a view of type %u is not written", type);
      mtl_release(view->parent);
      free(view);
      return NULL;
   }

   /* An object of kind 8: operation 7, or 8 and 27 for ranges and swizzles,
    * as tools/pvg-wire writes them. Version 2 of the interface makes it.
    * Over a surface's texture it is how a shader reads the surface, with no
    * copy (tools/pvg-wire's surface-view-sample and surface-view-handle): a
    * client's buffer, and a compositor's own screen, which it reads back to
    * blur what lies behind a panel. Zink makes one with alpha one for a
    * buffer in XRGB. */
   view->shape = (struct pvg_view_shape){
      .format = format,
      .type = type,
      .base_level = layout->base_level,
      .levels = layout->num_levels,
      .base_layer = layout->base_array_layer,
      .layers = layout->array_len,
      .plain = plain,
      .whole = whole,
      .identity = identity,
   };
   for (unsigned i = 0; i < 4; i++)
      view->shape.channels[i] = mtl_swizzle(layout->swizzle.channels[i]);

   /* A view takes its number when it is first needed: when its resource id
    * is asked for, which is when a descriptor is written with it
    * (mtl_texture_get_gpu_resource_id), or when a pass or a blit is handed
    * it (pvg_view_need). A game makes an sRGB and a linear view of each of
    * some thousand textures and reads most through one; and KosmicKrisp
    * makes a second view, to draw into, for each view in another format of
    * an image that can be copied into (kk_image.c gives such an image the
    * usage of an attachment), which no pass ever names for a texture a
    * game only reads. Each object is one of the task's numbers. Until then
    * the view holds what its object is made from, and stands by its
    * texture's number, which is what a set's reach and a submit's list go
    * by in any case (mtl_reach_texture, resource_of). Not over a surface,
    * whose views every render segment names. KK_PVG_VIEW_LATE=0: each view
    * has its object when it is made, as before. */
   if (dev->view_late_on && !base->surface) {
      view->id = base->id;
      view->render_id = base->id;
      view->desc.format = format;
      view->desc.type = type;
      view->desc.levels = layout->num_levels;
      view->late = 1;
      pvg_count(dev, views_late, 1);
      pvg_move(dev, views_late_waiting, 1);
      return view;
   }
   int ret = view_object(view);
   if (ret == 0 || ret == -EOPNOTSUPP)
      return view;
   mtl_release(view->parent);
   free(view);
   return NULL;
}

/* A view that waited gets its object: at the first descriptor written with
 * it, on whichever thread writes it, or when a pass or a blit is handed it.
 * One at a time: the object's making is a submit of the bridge's own. A
 * view that gets no number stays as it is and is tried again when next
 * asked for; false then. */
bool
pvg_view_need(struct pvg_texture *view)
{
   if (view == NULL || !p_atomic_read(&view->late))
      return true;
   struct pvg_device *dev = view->dev;
   bool made = true;
   pvg_fair_lock(&dev->view_lock);
   if (view->late) {
      int ret = view_object(view);
      made = ret == 0 || ret == -EOPNOTSUPP;
      if (made) {
         pvg_count(dev, views_late_numbered, 1);
         pvg_move(dev, views_late_waiting, -1);
         p_atomic_set(&view->late, 0);
      }
   }
   pvg_fair_unlock(&dev->view_lock);
   return made;
}

uint64_t
mtl_texture_get_gpu_resource_id(mtl_texture *texture)
{
   struct pvg_texture *t = texture;
   /* No texture, when no object number was left for it. */
   if (t == NULL)
      return 0;
   if (!pvg_view_need(t)) {
      /* A view with no number: in another format only, it reads as its
       * texture, which is a picture with the wrong curve; any other reads
       * as no texture does. */
      uint64_t instead = t->shape.plain ? t->parent->resource_id : 0;
      pvg_fault(t->dev, PVG_E_view_no_number,
                PVG_NUMS(t->parent->id, t->shape.format, t->shape.type,
                         instead != 0),
                "a view of texture %u in format %u got no object number "
                "when it was first read",
                t->parent->id, t->shape.format);
      return instead;
   }
   return t->resource_id;
}

void
mtl_texture_get_bytes(mtl_texture *texture, void *host_ptr,
                      struct mtl_texture_memory_copy *data)
{
   /* The texture's paging memory, written back by ring command 53. */
   pvg_fault(((struct pvg_texture *)texture)->dev, PVG_E_texture_read,
             PVG_NUMS(0), "reading a texture from the host is not written yet");
}

void
mtl_texture_replace_region(mtl_texture *texture, const void *host_ptr,
                           struct mtl_texture_memory_copy *data)
{
   pvg_fault(((struct pvg_texture *)texture)->dev, PVG_E_texture_write,
             PVG_NUMS(0), "writing a texture from the host is not written yet");
}
