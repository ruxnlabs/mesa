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
#include "util/u_atomic.h"
#include "util/u_math.h"
#include "util/vma.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

#define PVG_HEAP_CHUNK_BYTES      (16u << 20)
#define PVG_HEAP_POOL_MAX         (4u << 20)
#define PVG_HEAP_MAX_EMPTY_CHUNKS 2u

struct pvg_heap_chunk {
   struct pvg_heap *backing;
   struct util_vma_heap vma;
   uint32_t alloc_count;
};

static bool
pvg_no_pool_env(void)
{
   static int no_pool = -1;
   if (no_pool < 0) {
      const char *v = getenv("KK_PVG_NO_POOL");
      no_pool = (v && v[0] == '1' && v[1] == '\0') ? 1 : 0;
   }
   return no_pool != 0;
}

void
pvg_heap_destroy_pools(struct pvg_device *dev)
{
   struct util_dynarray tmp;
   util_dynarray_init(&tmp, NULL);
   simple_mtx_lock(&dev->heap_pool_lock);
   util_dynarray_append_dynarray(&tmp, &dev->heap_chunks);
   util_dynarray_clear(&dev->heap_chunks);
   simple_mtx_unlock(&dev->heap_pool_lock);

   util_dynarray_foreach(&tmp, struct pvg_heap_chunk *, c) {
      util_vma_heap_finish(&(*c)->vma);
      mtl_release((*c)->backing);
      free(*c);
   }
   util_dynarray_fini(&tmp);
   util_dynarray_fini(&dev->heap_chunks);
}

static void
heap_destroy(struct pvg_object *object)
{
   struct pvg_heap *heap = (struct pvg_heap *)object;
   struct pvg_device *dev = heap->dev;

   if (heap->parent != NULL) {
      struct pvg_heap_chunk *dead_chunk = NULL;
      simple_mtx_lock(&dev->heap_pool_lock);
      util_vma_heap_free(&heap->chunk->vma, heap->parent_offset + PVG_WIRE_PAGE,
                         heap->size);
      heap->chunk->alloc_count--;
      if (heap->chunk->alloc_count == 0) {
         uint32_t empty = 0;
         util_dynarray_foreach(&dev->heap_chunks, struct pvg_heap_chunk *, c) {
            if ((*c)->alloc_count == 0)
               empty++;
         }
         if (empty > PVG_HEAP_MAX_EMPTY_CHUNKS) {
            dead_chunk = heap->chunk;
            util_dynarray_delete_unordered(&dev->heap_chunks,
                                           struct pvg_heap_chunk *, dead_chunk);
         }
      }
      simple_mtx_unlock(&dev->heap_pool_lock);
      if (dead_chunk) {
         util_vma_heap_finish(&dead_chunk->vma);
         mtl_release(dead_chunk->backing);
         free(dead_chunk);
      }
      mtl_release(heap->parent);
      return;
   }

   if (heap->pageless) {
      p_atomic_add(&dev->pageless_bytes, -(int64_t)heap->size);
      return;
   }

   if (heap->zeroes) {
      /* The kernel keeps the pages until the last texture over them is
       * destroyed. */
      p_atomic_add(&dev->zero_bytes, -(int64_t)heap->size);
      pvg_platform_bo_destroy(dev->plat, heap->handle, heap->cpu, heap->size,
                              false);
      return;
   }

   if (heap->surface) {
      pvg_platform_bo_destroy(dev->plat, heap->handle, heap->cpu, heap->size,
                              true);
      return;
   }

   simple_mtx_lock(&dev->lock);
   util_dynarray_delete_unordered(&dev->heaps, struct pvg_heap *, heap);
   simple_mtx_unlock(&dev->lock);
   p_atomic_add(&dev->allocated, -(int64_t)heap->size);

   /* Command 37 for the buffer; the kernel keeps the memory until the host
    * has let go of it. */
   pvg_device_destroy_object(dev, heap->id);
   pvg_platform_bo_destroy(dev->plat, heap->handle, heap->cpu, heap->size,
                           false);
}

static struct pvg_heap *
new_backing_heap(struct pvg_device *dev, uint64_t size)
{
   struct pvg_heap *heap =
      pvg_object_new(sizeof(*heap), PVG_TYPE_HEAP, NULL);
   if (heap == NULL)
      return NULL;
   heap->dev = dev;

   struct pvg_bo_info bo = {0};
   int ret =
      pvg_platform_bo_create(dev->plat, align64(size, PVG_WIRE_PAGE), &bo);
   if (ret || bo.cpu == NULL) {
      pvg_log("a buffer object of %llu bytes: %s\n", (unsigned long long)size,
              strerror(ret ? -ret : ENOMEM));
      if (bo.handle)
         pvg_platform_bo_destroy(dev->plat, bo.handle, bo.cpu, bo.size, false);
      free(heap);
      return NULL;
   }
   heap->handle = bo.handle;
   heap->size = bo.size;
   heap->cpu = bo.cpu;

   heap->id = pvg_device_new_id(dev);
   if (heap->id == 0)
      goto fail;
   ret = pvg_platform_object_create(dev->plat, heap->id, PVG_OBJECT_BUFFER,
                                    heap->handle, 0, 0, heap->size, NULL, 0);
   if (ret) {
      pvg_log("object %u of kind 1: %s\n", heap->id, strerror(-ret));
      pvg_device_free_id(dev, heap->id);
      heap->id = 0;
      goto fail;
   }
   pvg_device_mark_resource(dev, heap->id);

   heap->base.destroy = heap_destroy;
   simple_mtx_lock(&dev->lock);
   util_dynarray_append(&dev->heaps, heap);
   simple_mtx_unlock(&dev->lock);
   p_atomic_add(&dev->allocated, heap->size);
   pvg_log("heap %u: %llu bytes, handle %u\n", heap->id,
           (unsigned long long)heap->size, heap->handle);
   return heap;

fail:
   pvg_platform_bo_destroy(dev->plat, heap->handle, heap->cpu, heap->size,
                           false);
   free(heap);
   return NULL;
}

/* Creation */
mtl_heap *
mtl_new_heap(mtl_device *device, uint64_t size,
             enum mtl_resource_options resource_options)
{
   struct pvg_device *dev = device;
   uint64_t aligned = align64(MAX2(size, 1), PVG_WIRE_PAGE);

#ifdef _WIN32
   if (dev->scratch != NULL && aligned <= PVG_HEAP_POOL_MAX &&
       !pvg_no_pool_env()) {
      struct pvg_heap_chunk *chunk = NULL;
      struct pvg_heap *parent = NULL;
      uint64_t parent_offset = 0;

      simple_mtx_lock(&dev->heap_pool_lock);
      util_dynarray_foreach(&dev->heap_chunks, struct pvg_heap_chunk *, c) {
         uint64_t addr = util_vma_heap_alloc(&(*c)->vma, aligned, PVG_WIRE_PAGE);
         if (addr != 0) {
            chunk = *c;
            chunk->alloc_count++;
            parent_offset = addr - PVG_WIRE_PAGE;
            parent = mtl_retain(chunk->backing);
            break;
         }
      }
      simple_mtx_unlock(&dev->heap_pool_lock);

      if (chunk == NULL) {
         struct pvg_heap *backing =
            new_backing_heap(dev, PVG_HEAP_CHUNK_BYTES);
         if (backing == NULL)
            return new_backing_heap(dev, aligned);
         if (pvg_heap_gpu(backing) == 0) {
            mtl_release(backing);
            return NULL;
         }
         chunk = calloc(1, sizeof(*chunk));
         if (chunk == NULL) {
            mtl_release(backing);
            return NULL;
         }
         chunk->backing = backing;
         util_vma_heap_init(&chunk->vma, PVG_WIRE_PAGE, backing->size);
         uint64_t addr =
            util_vma_heap_alloc(&chunk->vma, aligned, PVG_WIRE_PAGE);
         if (addr == 0) {
            util_vma_heap_finish(&chunk->vma);
            mtl_release(backing);
            free(chunk);
            return new_backing_heap(dev, aligned);
         }
         chunk->alloc_count = 1;
         parent_offset = addr - PVG_WIRE_PAGE;
         parent = mtl_retain(backing);
         simple_mtx_lock(&dev->heap_pool_lock);
         util_dynarray_append(&dev->heap_chunks, chunk);
         simple_mtx_unlock(&dev->heap_pool_lock);
      }

      struct pvg_heap *heap =
         pvg_object_new(sizeof(*heap), PVG_TYPE_HEAP, heap_destroy);
      if (heap == NULL) {
         struct pvg_heap_chunk *dead_chunk = NULL;
         simple_mtx_lock(&dev->heap_pool_lock);
         util_vma_heap_free(&chunk->vma, parent_offset + PVG_WIRE_PAGE,
                            aligned);
         chunk->alloc_count--;
         if (chunk->alloc_count == 0) {
            uint32_t empty = 0;
            util_dynarray_foreach(&dev->heap_chunks, struct pvg_heap_chunk *, c) {
               if ((*c)->alloc_count == 0)
                  empty++;
            }
            if (empty > PVG_HEAP_MAX_EMPTY_CHUNKS) {
               dead_chunk = chunk;
               util_dynarray_delete_unordered(&dev->heap_chunks,
                                              struct pvg_heap_chunk *, dead_chunk);
            }
         }
         simple_mtx_unlock(&dev->heap_pool_lock);
         if (dead_chunk) {
            util_vma_heap_finish(&dead_chunk->vma);
            mtl_release(dead_chunk->backing);
            free(dead_chunk);
         }
         mtl_release(parent);
         return NULL;
      }

      heap->dev = dev;
      heap->parent = parent;
      heap->chunk = chunk;
      heap->parent_offset = parent_offset;
      heap->handle = parent->handle;
      heap->id = parent->id;
      heap->size = aligned;
      heap->cpu = (uint8_t *)parent->cpu + parent_offset;
      heap->gpu = p_atomic_read(&parent->gpu) + parent_offset;
      memset(heap->cpu, 0, aligned);
      return heap;
   }
#endif

   return new_backing_heap(dev, aligned);
}

mtl_heap *
mtl_new_heap_alone(mtl_device *device, uint64_t size)
{
   struct pvg_device *dev = device;
   return new_backing_heap(dev, align64(MAX2(size, 1), PVG_WIRE_PAGE));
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

   struct pvg_bo_info bo = {0};
   int ret = pvg_platform_surface_create(dev->plat, width, height, true, &bo);
   if (ret || bo.cpu == NULL) {
      pvg_log("a surface of %ux%u: %s\n", width, height,
              strerror(ret ? -ret : ENOMEM));
      if (bo.handle)
         pvg_platform_bo_destroy(dev->plat, bo.handle, bo.cpu, bo.size, true);
      free(heap);
      return NULL;
   }
   heap->handle = bo.handle;
   heap->size = bo.size;
   heap->surface = true;
   heap->width = width;
   heap->height = height;
   heap->pitch = bo.pitch;
   heap->cpu = bo.cpu;
   heap->base.destroy = heap_destroy;
   if (pitch_B)
      *pitch_B = bo.pitch;
   pvg_log("surface: %ux%u, pitch %u, %llu bytes, handle %u\n", width, height,
           bo.pitch, (unsigned long long)bo.size, heap->handle);
   return heap;
}

mtl_heap *
mtl_new_heap_from_surface_token(mtl_device *device, uint64_t token,
                                uint32_t *width, uint32_t *height,
                                uint32_t *pitch_B)
{
   struct pvg_device *dev = device;
   struct pvg_bo_info bo = {0};
   int ret = pvg_platform_surface_import_token(dev->plat, token, &bo);
   if (ret) {
      pvg_log("surface token %#llx import failed: %s\n",
              (unsigned long long)token, strerror(-ret));
      return NULL;
   }
   struct pvg_heap *heap = pvg_object_new(sizeof(*heap), PVG_TYPE_HEAP, NULL);
   if (heap == NULL) {
      pvg_platform_bo_destroy(dev->plat, bo.handle, NULL, 0, true);
      return NULL;
   }
   heap->dev = dev;
   heap->handle = bo.handle;
   heap->size = bo.size;
   heap->surface = true;
   heap->width = bo.width;
   heap->height = bo.height;
   heap->pitch = bo.pitch;
   heap->cpu = NULL;
   heap->base.destroy = heap_destroy;
   if (width)
      *width = bo.width;
   if (height)
      *height = bo.height;
   if (pitch_B)
      *pitch_B = bo.pitch;
   pvg_log("imported surface token %#llx: %ux%u pitch %u, handle %u\n",
           (unsigned long long)token, bo.width, bo.height, bo.pitch, bo.handle);
   return heap;
}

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

static void
pvg_most(uint64_t *most, uint64_t now)
{
   uint64_t was = p_atomic_read(most);
   while (now > was) {
      uint64_t seen = p_atomic_cmpxchg(most, was, now);
      if (seen == was)
         break;
      was = seen;
   }
}

/*
 * A heap without pages, KK_PVG_TEXTURE_PAGES=1. A texture of kind 2 names
 * guest memory, which the host loads it from at its first use and never
 * reads again: from then on its content is the host's, written by blits and
 * passes and read by them, and the guest's pages under it are zeroes that
 * the kernel driver holds from the buffer object's making to its end. A
 * game's textures were held twice so, by the host and as pinned guest pages,
 * and the guest swapped.
 *
 * Such a heap is a size and nothing else. Every texture made in it lies
 * over the same buffer object of zeroes (zeroes_for), from its start,
 * whatever its offset in the heap: many textures over the same guest pages
 * each keep their own content, and nothing writes the pages. Nothing but a
 * texture of kind 2 is made in it: no buffer with an address, no texture
 * over a buffer, no dma-buf.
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
   pvg_most(&dev->pageless_most,
            p_atomic_add_return(&dev->pageless_bytes, heap->size));
   pvg_log("heap without pages: %llu bytes\n", (unsigned long long)heap->size);
   return heap;
}

/* The least the zeroes are, and they double from there: the buffer objects
 * of zeroes a device holds at once stay under twice its largest texture,
 * plus this. */
#define PVG_ZEROES_LEAST (1ull << 20)

/*
 * The buffer object of zeroes a texture of `bytes` in a heap without pages
 * lies over, kept for the caller: the device's, or a larger one that takes
 * its place. It has no object of kind 1, and nothing in this process writes
 * its pages.
 */
static struct pvg_heap *
zeroes_for(struct pvg_device *dev, uint64_t bytes)
{
   struct pvg_heap *zeroes, *old = NULL;

   simple_mtx_lock(&dev->heap_pool_lock);
   zeroes = dev->zeroes;
   if (zeroes == NULL || zeroes->size < bytes) {
      zeroes = pvg_object_new(sizeof(*zeroes), PVG_TYPE_HEAP, NULL);
      uint64_t size = MAX2(util_next_power_of_two64(bytes), PVG_ZEROES_LEAST);
      struct pvg_bo_info bo = {0};
      int ret = zeroes ? pvg_platform_bo_create(dev->plat, size, &bo) : -ENOMEM;
      if (ret) {
         simple_mtx_unlock(&dev->heap_pool_lock);
         pvg_log("zeroes of %llu bytes: %s\n", (unsigned long long)size,
                 strerror(-ret));
         free(zeroes);
         return NULL;
      }
      zeroes->dev = dev;
      zeroes->handle = bo.handle;
      zeroes->size = bo.size;
      zeroes->cpu = bo.cpu;
      zeroes->zeroes = true;
      zeroes->base.destroy = heap_destroy;
      p_atomic_add(&dev->zero_bytes, zeroes->size);
      pvg_log("zeroes for textures without pages: %llu bytes, handle %u\n",
              (unsigned long long)zeroes->size, zeroes->handle);
      old = dev->zeroes;
      dev->zeroes = zeroes;
   }
   mtl_retain(zeroes);
   simple_mtx_unlock(&dev->heap_pool_lock);
   /* Outside the lock: its textures keep it as long as they are. */
   if (old)
      mtl_release(old);
   return zeroes;
}

mtl_heap *
mtl_new_heap_from_dma_buf(mtl_device *device, int fd, bool *surface,
                          uint32_t *width, uint32_t *height)
{
   struct pvg_device *dev = device;
   struct pvg_bo_info info = {0};
   bool is_surface = false;
   int ret = pvg_platform_prime_import(dev->plat, fd, &is_surface, &info);
   if (ret) {
      pvg_warn_once("taking in a dma-buf failed: %s", strerror(-ret));
      if (info.handle) {
         struct pvg_heap *own = heap_with_handle(dev, info.handle);
         if (own)
            mtl_release(own);
         else
            pvg_platform_bo_destroy(dev->plat, info.handle, NULL, 0, false);
      }
      return NULL;
   }
   *surface = is_surface;
   *width = info.width;
   *height = info.height;

   struct pvg_heap *own = heap_with_handle(dev, info.handle);
   if (own) {
      pvg_log("dma-buf %d is this file's handle %u\n", fd, info.handle);
      return own;
   }

   struct pvg_heap *heap = pvg_object_new(sizeof(*heap), PVG_TYPE_HEAP, NULL);
   if (heap == NULL)
      goto fail_close;
   heap->dev = dev;
   heap->handle = info.handle;
   heap->size = info.size;
   heap->cpu = info.cpu;
   if (is_surface) {
      heap->surface = true;
      heap->width = info.width;
      heap->height = info.height;
      heap->pitch = info.pitch;
   } else {
      /* A plain buffer object lies in this file's task too, at an address
       * of its own: an object of kind 1 over it, as mtl_new_heap makes. */
      heap->id = pvg_device_new_id(dev);
      if (heap->id == 0)
         goto fail_free;
      ret = pvg_platform_object_create(dev->plat, heap->id, PVG_OBJECT_BUFFER,
                                       heap->handle, 0, 0, heap->size, NULL, 0);
      if (ret) {
         pvg_log("object %u of kind 1 over a dma-buf: %s\n", heap->id,
                 strerror(-ret));
         pvg_device_free_id(dev, heap->id);
         goto fail_free;
      }
      pvg_device_mark_resource(dev, heap->id);
      simple_mtx_lock(&dev->lock);
      util_dynarray_append(&dev->heaps, heap);
      simple_mtx_unlock(&dev->lock);
      p_atomic_add(&dev->allocated, heap->size);
   }
   heap->base.destroy = heap_destroy;
   pvg_log("dma-buf %d taken in: handle %u, %s %ux%u pitch %u, %llu bytes\n",
           fd, heap->handle, *surface ? "surface" : "buffer", info.width,
           info.height, info.pitch, (unsigned long long)info.size);
   return heap;

fail_free:
   free(heap);
fail_close:
   pvg_platform_bo_destroy(dev->plat, info.handle, info.cpu, info.size, false);
   return NULL;
}

int
mtl_heap_export_dma_buf(mtl_heap *heap)
{
   struct pvg_heap *h = heap;
   if (h->pageless) {
      pvg_warn_once("a dma-buf of memory without pages is not given");
      return -1;
   }
   int fd = pvg_platform_prime_export(h->dev->plat, h->handle);
   if (fd < 0) {
      pvg_log("a dma-buf of handle %u: %s\n", h->handle, strerror(-fd));
      return -1;
   }
   return fd;
}

uint64_t
pvg_heap_gpu(struct pvg_heap *heap)
{
   /* A surface does not lie in the task, nor does a heap without pages. */
   if (heap->surface || heap->pageless)
      return 0;
   uint64_t gpu = p_atomic_read(&heap->gpu);
   if (gpu == 0) {
      uint64_t word = 0;
      if (pvg_device_place(heap->dev, &heap->id, 1, NULL, 0, NULL, 0, &word) == 0 &&
          word != 0) {
         p_atomic_set(&heap->gpu, word);
         gpu = word;
      }
   }
   return gpu;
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
   mtl_release(buffer->heap);
}

/* Allocation from heap: a range of the heap's one buffer. */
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
   buffer->heap = mtl_retain(h);
   buffer->offset = offset_B;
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

static uint32_t
whole_block_levels(uint32_t width, uint32_t height, uint32_t levels)
{
   uint32_t n = 0;

   while (n < levels && (width >> n) >= 4 && (height >> n) >= 4)
      n++;
   return n ? n : 1;
}

static bool
is_bc_format(enum pipe_format fmt, uint32_t *block_bytes)
{
   if (!util_format_is_compressed(fmt) ||
       util_format_get_blockwidth(fmt) != 4 ||
       util_format_get_blockheight(fmt) != 4)
      return false;
   uint32_t bs = util_format_get_blocksize(fmt);
   if (bs != 8 && bs != 16)
      return false;
   if (block_bytes)
      *block_bytes = bs;
   return true;
}

static bool
texture_desc(const struct kk_image_layout *layout, struct pvg_wire_texture *desc)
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
   desc->gpu_optimized = layout->optimized_layout;
   /* What tools/pvg-wire writes and the helper was seen to take: 2D
    * textures, 2D arrays and 3D textures, with levels, of one sample, and
    * 2D textures and 2D arrays of four samples. The types KosmicKrisp
    * makes; its cubes are views of 2D arrays. */
   bool type = (layout->type == MTL_TEXTURE_TYPE_2D && layout->layers == 1 &&
                layout->depth_px == 1) ||
               (layout->type == MTL_TEXTURE_TYPE_2D_ARRAY &&
                layout->depth_px == 1) ||
               (layout->type == MTL_TEXTURE_TYPE_CUBE && layout->layers == 1 &&
                layout->depth_px == 1) ||
               (layout->type == MTL_TEXTURE_TYPE_3D && layout->layers == 1);
   bool multisample =
      (layout->type == MTL_TEXTURE_TYPE_2D_MULTISAMPLE &&
       layout->layers == 1 && layout->depth_px == 1) ||
      (layout->type == MTL_TEXTURE_TYPE_2D_ARRAY_MULTISAMPLE &&
       layout->depth_px == 1);
   uint32_t bc_bytes = 0;
   bool compressed = is_bc_format(layout->format.pipe, &bc_bytes);
   if (compressed) {
      desc->storage = 2; /* MTLStorageModePrivate */
      if (desc->width < 4)
         desc->width = 4;
      if (desc->height < 4)
         desc->height = 4;
      desc->levels = whole_block_levels(desc->width, desc->height, desc->levels);
   }
   bool format_ok = !util_format_is_compressed(layout->format.pipe) ||
                    (compressed && layout->sample_count_sa == 1);
   return ((type && layout->sample_count_sa == 1) ||
           (multisample &&
            (layout->sample_count_sa == 2 || layout->sample_count_sa == 4) &&
            layout->levels == 1)) &&
          format_ok &&
          util_format_get_num_planes(layout->format.pipe) == 1;
}

/*
 * The room a texture takes in its heap, whole pages. KosmicKrisp takes an
 * array's layer stride as the size of one layer asked alone, and holds that
 * times the layers against the whole: room for each slice in whole pages,
 * though the texture's slices lie a slice apart.
 */
static uint64_t
texture_room(const struct pvg_wire_texture *desc, bool compressed, uint32_t bpp)
{
   uint64_t bytes = compressed
      ? pvg_wire_compressed_texture_bytes(desc, 4, 4, bpp)
      : pvg_wire_texture_bytes(desc, bpp);
   if (desc->array_length > 1) {
      uint64_t slice = compressed
         ? pvg_wire_compressed_texture_slice_bytes(desc, 4, 4, bpp)
         : pvg_wire_texture_slice_bytes(desc, bpp);
      bytes = desc->array_length * align64(slice, PVG_WIRE_PAGE);
   }
   return align64(MAX2(bytes, 1), PVG_WIRE_PAGE);
}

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
   uint32_t bc_bytes = 0;
   bool compressed = is_bc_format(layout->format.pipe, &bc_bytes);
   texture_desc(layout, &desc);
   uint64_t bytes;
   if (texture_is_split(&desc)) {
      split_desc(&desc, &depth, &stencil);
      bytes = texture_room(&depth, false, 4) + texture_room(&stencil, false, 1);
   } else {
      uint32_t bpp = compressed ? bc_bytes : util_format_get_blocksize(layout->format.pipe);
      bytes = texture_room(&desc, compressed, bpp);
   }
   if (size_B)
      *size_B = bytes;
   if (align_B)
      *align_B = PVG_WIRE_PAGE;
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
      if (texture->id != texture->parent->id)
         pvg_device_destroy_object(texture->dev, texture->id);
      mtl_release(texture->parent);
      return;
   }
   simple_mtx_lock(&texture->dev->lock);
   util_dynarray_delete_unordered(&texture->dev->textures, struct pvg_texture *,
                                  texture);
   simple_mtx_unlock(&texture->dev->lock);
   pvg_device_destroy_object(texture->dev, texture->id);
   if (texture->stencil)
      mtl_release(texture->stencil);
   if (texture->zeroes) {
      p_atomic_add(&texture->dev->spared_bytes, -(int64_t)texture->spared);
      mtl_release(texture->zeroes);
   }
   mtl_release(texture->heap);
}

/* MTLPixelFormatBGRA8Unorm, MTLTextureUsageShaderRead | RenderTarget and
 * MTLStorageModeShared, from Metal's public headers: the cube's picture on
 * the display, the one form of kind 11 the helper has taken. */
#define PVG_SURFACE_FORMAT 80
#define PVG_SURFACE_USAGE 5
#define PVG_SURFACE_STORAGE 0

/* The texture that is a surface heap's picture: an object of kind 11, made
 * as the cube makes it. The kernel writes the head, the surface's mapping. */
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
        layout->format.mtl != MTL_PIXEL_FORMAT_B8G8R8A8_SRGB)) {
      pvg_warn_once("a surface's texture is one level of %ux%u in BGRA8 "
                    "unorm/srgb, and this is %ux%u format %u with %u levels",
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
   texture->desc.width = h->width;
   texture->desc.height = h->height;
   texture->desc.usage = PVG_SURFACE_USAGE;
   texture->desc.storage = PVG_SURFACE_STORAGE;
   if (layout->usage & ~(uint32_t)PVG_SURFACE_USAGE)
      pvg_log("a surface's texture asked for usage %#x, made with %#x\n",
              layout->usage, PVG_SURFACE_USAGE);
   texture->id = pvg_device_new_id(dev);
   if (texture->id == 0) {
      free(texture);
      return NULL;
   }
   size_t length = pvg_wire_surface_texture(description, sizeof(description),
                                            texture->id, &texture->desc, 0, 0);
   if (length <= PVG_WIRE_HEAD_SURFACE_TEXTURE)
      goto fail;
   int ret = pvg_platform_object_create(
      dev->plat, texture->id, PVG_OBJECT_SURFACE_TEXTURE, h->handle, 0, 0, 0,
      description + PVG_WIRE_HEAD_SURFACE_TEXTURE,
      (uint32_t)(length - PVG_WIRE_HEAD_SURFACE_TEXTURE));
   if (ret) {
      pvg_log("object %u of kind 11: %s\n", texture->id, strerror(-ret));
      goto fail;
   }
   pvg_device_mark_resource(dev, texture->id);
   texture->heap = mtl_retain(h);
   texture->render_id = texture->id;
   texture->base.destroy = texture_destroy;

   simple_mtx_lock(&dev->lock);
   util_dynarray_append(&dev->textures, texture);
   simple_mtx_unlock(&dev->lock);
   /* It has no resource id: a shader reads it through a view. */
   pvg_log("surface texture %u: %ux%u over handle %u\n", texture->id, h->width,
           h->height, h->handle);
   return texture;

fail:
   pvg_device_free_id(dev, texture->id);
   free(texture);
   return NULL;
}

/* A texture of kind 2 over the heap's memory from `offset` on. */
static struct pvg_texture *
new_texture(struct pvg_heap *h, const struct pvg_wire_texture *wire_desc,
            bool compressed, uint32_t bpp, uint64_t offset)
{
   struct pvg_device *dev = h->dev;
   struct pvg_wire_texture desc = *wire_desc;
   uint8_t description[PVG_WIRE_MOST_DESCRIPTION];
   uint64_t raw_bytes = compressed
      ? pvg_wire_compressed_texture_bytes(&desc, 4, 4, bpp)
      : pvg_wire_texture_bytes(&desc, bpp);
   uint64_t bytes = align64(MAX2(raw_bytes, 1), PVG_WIRE_PAGE);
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
      if (zeroes)
         mtl_release(zeroes);
      return NULL;
   }
   texture->dev = dev;
   texture->desc = desc;
   texture->id = pvg_device_new_id(dev);
   if (texture->id == 0) {
      if (zeroes)
         mtl_release(zeroes);
      free(texture);
      return NULL;
   }
   /* The kernel writes the head, the length and the page. */
   size_t length = compressed
      ? pvg_wire_compressed_texture(description, sizeof(description),
                                    texture->id, &desc, 0, 4, 4, bpp)
      : pvg_wire_texture(description, sizeof(description),
                         texture->id, &desc, 0, bpp);
   if (length <= PVG_WIRE_HEAD_TEXTURE)
      goto fail;
   int ret = pvg_platform_object_create(
      dev->plat, texture->id, PVG_OBJECT_TEXTURE,
      zeroes ? zeroes->handle : h->handle, 0,
      zeroes ? 0 : h->parent_offset + offset, bytes,
      description + PVG_WIRE_HEAD_TEXTURE,
      (uint32_t)(length - PVG_WIRE_HEAD_TEXTURE));
   if (ret) {
      pvg_log("object %u of kind 2: %s\n", texture->id, strerror(-ret));
      goto fail;
   }
   if (zeroes) {
      texture->zeroes = zeroes;
      texture->spared = bytes;
      pvg_most(&dev->spared_most,
               p_atomic_add_return(&dev->spared_bytes, bytes));
   }
   pvg_device_mark_resource(dev, texture->id);
   texture->heap = mtl_retain(h);
   texture->render_id = texture->id;
   texture->shader_usable =
      (desc.usage & (MTL_TEXTURE_USAGE_SHADER_READ |
                     MTL_TEXTURE_USAGE_SHADER_WRITE |
                     MTL_TEXTURE_USAGE_PIXEL_FORMAT_VIEW)) != 0;
   texture->base.destroy = texture_destroy;
   simple_mtx_lock(&dev->lock);
   util_dynarray_append(&dev->textures, texture);
   simple_mtx_unlock(&dev->lock);

   pvg_log("texture %u: %ux%u format %u (lazy place)\n", texture->id,
           desc.width, desc.height, desc.format);
   return texture;

fail:
   pvg_device_free_id(dev, texture->id);
   if (zeroes)
      mtl_release(zeroes);
   free(texture);
   return NULL;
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

   if (!texture_desc(layout, &desc)) {
      pvg_warn_once("a texture of type %u with %u samples is not written yet",
                    layout->type, layout->sample_count_sa);
      return NULL;
   }
   if (!texture_is_split(&desc)) {
      uint32_t bc_bytes = 0;
      bool compressed = is_bc_format(layout->format.pipe, &bc_bytes);
      uint32_t bpp = compressed ? bc_bytes : util_format_get_blocksize(layout->format.pipe);
      return new_texture(h, &desc, compressed, bpp, offset);
   }
   split_desc(&desc, &depth, &stencil);
   struct pvg_texture *texture = new_texture(h, &depth, false, 4, offset);
   if (texture == NULL)
      return NULL;
   texture->stencil =
      new_texture(h, &stencil, false, 1, offset + texture_room(&depth, false, 4));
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
   if (h->id == 0 ||
       (layout->type != MTL_TEXTURE_TYPE_2D &&
        layout->type != MTL_TEXTURE_TYPE_TEXTURE_BUFFER) ||
       layout->levels != 1 || layout->layers != 1 ||
       layout->sample_count_sa != 1 ||
       util_format_is_compressed(layout->format.pipe) ||
       util_format_get_num_planes(layout->format.pipe) != 1) {
      pvg_warn_once("a texture over a buffer of type %u is not written",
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
   texture->id = pvg_device_new_id(dev);
   if (texture->id == 0) {
      free(texture);
      return NULL;
   }
   uint8_t operation[64];
   size_t length = pvg_wire_texture_buffer(
      operation, sizeof(operation), texture->id, h->id,
      h->parent_offset + b->offset + offset, layout->linear_stride_B,
      &texture->desc);
   int ret = length ? pvg_platform_object_create(dev->plat, texture->id,
                                                 PVG_OBJECT_TEXTURE_VIEW, 0, 0,
                                                 0, 0, operation,
                                                 (uint32_t)length)
                    : -EINVAL;
   if (ret) {
      pvg_log("object %u, a texture over a buffer: %s\n", texture->id,
              strerror(-ret));
      pvg_device_free_id(dev, texture->id);
      free(texture);
      return NULL;
   }
   /* Like a view it is no resource: the heap is listed. */
   texture->heap = mtl_retain(h);
   texture->linear = true;
   texture->shader_usable = true;
   texture->render_id = texture->id;
   texture->base.destroy = texture_destroy;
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
pvg_texture_resource_id(mtl_texture *tex, bool *is_surface)
{
   struct pvg_texture *t = tex;
   if (t == NULL)
      return 0;
   while (t->parent)
      t = t->parent;
   if (is_surface)
      *is_surface = t->surface;
   return t->linear ? t->heap->id : t->id;
}

static struct pvg_texture *
root_texture_of(struct pvg_texture *t)
{
   while (t->parent && t->id == t->parent->id)
      t = t->parent;
   return t;
}

void
pvg_place_textures_batch(mtl_texture **textures, uint32_t count)
{
   if (count == 0)
      return;

   uint32_t i = 0;
   while (i < count) {
      struct pvg_device *dev = NULL;
      struct pvg_texture *res_objs[63];
      uint32_t res_ids[63];
      uint32_t res_n = 0;
      struct pvg_texture *view_objs[240];
      uint32_t view_ids[240];
      uint32_t view_n = 0;
      struct pvg_texture *alias_src[256];
      struct pvg_texture *alias_dst[256];
      uint32_t alias_n = 0;

      for (; i < count; i++) {
         struct pvg_texture *t = textures[i];
         if (t == NULL)
            continue;
         struct pvg_texture *root = root_texture_of(t);
         if (p_atomic_read(&root->resource_id) != 0) {
            if (t != root && p_atomic_read(&t->resource_id) == 0)
               p_atomic_set(&t->resource_id, p_atomic_read(&root->resource_id));
            continue;
         }
         if (dev == NULL)
            dev = root->dev;
         else if (root->dev != dev)
            break;

         if (root->parent == NULL && !root->linear && !root->surface) {
            bool dup = false;
            for (uint32_t k = 0; k < res_n; k++) {
               if (res_ids[k] == root->id) {
                  dup = true;
                  break;
               }
            }
            if (!dup) {
               if (res_n == ARRAY_SIZE(res_ids))
                  break;
               res_objs[res_n] = root;
               res_ids[res_n++] = root->id;
            }
            if (t != root && alias_n < ARRAY_SIZE(alias_dst)) {
               alias_src[alias_n] = root;
               alias_dst[alias_n++] = t;
            }
         } else if (root->parent != NULL || root->linear) {
            struct pvg_texture *base = root;
            while (base->parent)
               base = base->parent;
            uint32_t base_id = root->linear ? root->heap->id : base->id;
            if (base_id == 0)
               continue;

            bool dup_v = false;
            for (uint32_t k = 0; k < view_n; k++) {
               if (view_ids[k] == root->id) {
                  dup_v = true;
                  break;
               }
            }
            if (!dup_v) {
               bool dup_r = false;
               for (uint32_t k = 0; k < res_n; k++) {
                  if (res_ids[k] == base_id) {
                     dup_r = true;
                     break;
                  }
               }
               if (!dup_r && res_n == ARRAY_SIZE(res_ids))
                  break;
               if (view_n == ARRAY_SIZE(view_ids))
                  break;
               if (!dup_r) {
                  res_objs[res_n] =
                     (!root->linear && !base->surface) ? base : NULL;
                  res_ids[res_n++] = base_id;
               }
               view_objs[view_n] = root;
               view_ids[view_n++] = root->id;
            }
            if (t != root && alias_n < ARRAY_SIZE(alias_dst)) {
               alias_src[alias_n] = root;
               alias_dst[alias_n++] = t;
            }
         }
      }

      if (res_n == 0 && view_n == 0)
         continue;

      uint64_t words[63 + 240] = {0};
      if (pvg_device_place(dev, res_ids, res_n, NULL, 0, view_ids, view_n,
                           words) == 0) {
         for (uint32_t k = 0; k < res_n; k++) {
            if (res_objs[k] && words[k]) {
               p_atomic_set(&res_objs[k]->resource_id, words[k]);
               res_objs[k]->shader_usable = true;
            }
         }
         for (uint32_t k = 0; k < view_n; k++) {
            uint64_t w = words[res_n + k];
            if (w) {
               p_atomic_set(&view_objs[k]->resource_id, w);
               view_objs[k]->shader_usable = true;
            }
         }
         for (uint32_t k = 0; k < alias_n; k++) {
            uint64_t w = p_atomic_read(&alias_src[k]->resource_id);
            if (w) {
               p_atomic_set(&alias_dst[k]->resource_id, w);
               alias_dst[k]->shader_usable = true;
            }
         }
      }
   }
}

uint64_t
mtl_texture_get_gpu_resource_id(mtl_texture *texture)
{
   struct pvg_texture *t = texture;
   /* No texture, when no object number was left for it. */
   if (t == NULL)
      return 0;
   uint64_t id = p_atomic_read(&t->resource_id);
   if (id)
      return id;
   pvg_place_textures_batch(&texture, 1);
   return p_atomic_read(&t->resource_id);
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

mtl_texture *
mtl_new_texture_view_with(mtl_texture *texture,
                          const struct kk_view_layout *layout, bool swizzle)
{
   if (texture == NULL)
      return NULL;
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
   uint32_t base_level = layout->base_level;
   uint32_t num_levels = layout->num_levels;
   if (base->desc.levels && base_level >= base->desc.levels)
      base_level = base->desc.levels - 1;
   if (base_level + num_levels > base->desc.levels)
      num_levels = base->desc.levels - base_level;
   bool whole = format == base->desc.format &&
                layout->base_array_layer == 0 && layout->array_len == 1 &&
                base_level == 0 &&
                num_levels == base->desc.levels &&
                (type == MTL_TEXTURE_TYPE_2D ||
                 type == MTL_TEXTURE_TYPE_2D_ARRAY) &&
                identity;
   /* A view of a 3D or a multisample texture as all of it is that texture:
    * it spares an object. */
   uint32_t base_slices =
      (base->desc.type == MTL_TEXTURE_TYPE_CUBE ||
       base->desc.type == MTL_TEXTURE_TYPE_CUBE_ARRAY)
         ? base->desc.array_length * 6
         : base->desc.array_length;
   bool exact_whole = !base->surface && !base->linear &&
                      type == base->desc.type &&
                      format == base->desc.format &&
                      base_level == 0 &&
                      num_levels == base->desc.levels &&
                      layout->base_array_layer == 0 &&
                      layout->array_len == base_slices &&
                      identity;
   bool whole_3d = (type == MTL_TEXTURE_TYPE_3D ||
                    type == MTL_TEXTURE_TYPE_2D_MULTISAMPLE ||
                    type == MTL_TEXTURE_TYPE_2D_ARRAY_MULTISAMPLE) &&
                   type == base->desc.type &&
                   format == base->desc.format &&
                   base_level == 0 &&
                   num_levels == base->desc.levels &&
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
   view->spared = 0;
   view->render_id = whole ? base->id : 0;

   /* A 2D or 2D array view of a 3D texture (2D_ARRAY_COMPATIBLE) is only an
    * attachment, which names the depth plane (mtl_encoder.c): the texture. */
   bool planes_of_3d = base->desc.type == MTL_TEXTURE_TYPE_3D &&
                       (type == MTL_TEXTURE_TYPE_2D ||
                        type == MTL_TEXTURE_TYPE_2D_ARRAY);
   if (exact_whole || whole_3d || planes_of_3d) {
      view->id = base->id;
      view->render_id = base->id;
      view->shader_usable = true;
      base->shader_usable = true;
      return view;
   }
   if (type == MTL_TEXTURE_TYPE_1D || type == MTL_TEXTURE_TYPE_1D_ARRAY) {
      /* Kind 8 was held against the helper with types 2D, 2D array, cube,
       * cube array, 3D, 2D multisample and its array (tools/pvg-wire's
       * README); KosmicKrisp makes no 1D textures. */
      pvg_warn_once("a view of type %u is not written", type);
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
   uint8_t operation[64];
   uint8_t channels[4];
   size_t length;
   view->id = pvg_device_new_id(dev);
   if (view->id == 0)
      goto fail;
   bool plain = identity && layout->base_array_layer == 0 &&
                layout->array_len == 1 && base_level == 0 &&
                num_levels == base->desc.levels &&
                type == MTL_TEXTURE_TYPE_2D &&
                base->desc.type == MTL_TEXTURE_TYPE_2D;
   if (plain) {
      length = pvg_wire_texture_view(operation, sizeof(operation), view->id,
                                     base->id, format);
   } else {
      for (unsigned i = 0; i < 4; i++)
         channels[i] = mtl_swizzle(layout->swizzle.channels[i]);
      length = pvg_wire_texture_view_range(
         operation, sizeof(operation), view->id, base->id, format,
         type, base_level, num_levels,
         layout->base_array_layer, layout->array_len,
         identity ? NULL : channels);
   }
   if (length == 0)
      goto fail_id;
   int ret = pvg_platform_object_create(dev->plat, view->id,
                                        PVG_OBJECT_TEXTURE_VIEW, 0, 0, 0, 0,
                                        operation, (uint32_t)length);
   if (ret) {
      pvg_device_free_id(dev, view->id);
      view->id = base->id;
      if (whole) {
         /* Version 1 has no kind 8: a view that is its texture whole is
          * the texture. */
         return view;
      }
      pvg_warn_once("a view of part of a texture needs object kind 8, which "
                    "the kernel driver refused: %s", strerror(-ret));
      goto fail;
   }
   if (!whole)
      view->render_id = view->id;
   view->desc.format = format;
   view->desc.type = type;
   view->desc.levels = num_levels;
   view->shader_usable = true;
   base->shader_usable = true;
   /* Place surface views eagerly (only 2-3 per app); regular views are
    * placed lazily or in batches on descriptor updates. */
   if (base->surface) {
      uint64_t words[2] = {0};
      if (pvg_device_place(dev, &base->id, 1, NULL, 0, &view->id, 1, words) ==
          0)
         view->resource_id = words[1];
      pvg_log("view %u of surface texture %u, %s, format %u: resource id "
              "%#llx\n",
              view->id, base->id,
              plain ? "operation 7" : identity ? "a range" : "swizzled", format,
              (unsigned long long)view->resource_id);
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
   return view;

fail_id:
   pvg_device_free_id(dev, view->id);
fail:
   mtl_release(view->parent);
   free(view);
   return NULL;
}

void
mtl_texture_get_bytes(mtl_texture *texture, void *host_ptr,
                      struct mtl_texture_memory_copy *data)
{
   /* The texture's paging memory, written back by ring command 53. */
   pvg_warn_once("reading a texture from the host is not written yet");
}

void
mtl_texture_replace_region(mtl_texture *texture, const void *host_ptr,
                           struct mtl_texture_memory_copy *data)
{
   pvg_warn_once("writing a texture from the host is not written yet");
}
