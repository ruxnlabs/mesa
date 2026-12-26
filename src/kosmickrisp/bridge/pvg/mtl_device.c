/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * mtl_device.h: the device is an open file of the kernel driver pvg, which
 * is a task on the host (ring command 56, written by the kernel). What Metal
 * would say of its GPU is answered from the kernel driver's limits and, where
 * the guest has no way to ask, from constants of the host's GPU.
 */

#include "kosmickrisp/bridge/mtl_device.h"
#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/ns_process_info.h"

#include "pvg_private.h"
#include "pvg_finalize.h"

#ifndef _WIN32
#include "util/libsync.h"
#include "util/os_file.h"
#include <unistd.h>
#endif
#include "util/os_time.h"
#include "util/bitscan.h"
#include "util/u_atomic.h"
#include "util/u_math.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

bool pvg_debug;

/* The host's GPU as Metal's public calls give it on the Mac this was written
 * on, an Apple M5 on macOS 27.2.1 (tools/pvg-kk/mac/limits.m). A guest has
 * no call that asks them: ring command 58 is the kernel's, and the interface
 * has no way to it. */
#define PVG_HOST_NAME                   "Apple M5 (paravirtualized)"
#define PVG_HOST_ARCHITECTURE           "applegpu_g17g"
#define PVG_HOST_APPLE_FAMILY           10u
#define PVG_HOST_THREADS_PER_GROUP      1024u
#define PVG_HOST_THREADGROUP_MEMORY     32768u
#define PVG_HOST_MAX_BUFFER             9534832640ull
/* A sampler is an object of the task: a quarter of the task's numbers may
 * be samplers, at least PVG_HOST_SAMPLERS (a task of 1023) and at most as
 * many as the Vulkan part's table of samplers holds (MSL_MAX_SAMPLERS), so
 * that what Vulkan tells is what a program gets. Metal's own answer is
 * 500000. */
#define PVG_HOST_SAMPLERS               256u
#define PVG_HOST_SAMPLERS_MOST          4096u

/* Metal 4's version of macOS is the host's; the device's protocol is that of
 * macOS 27. */
bool
ns_is_os_version_at_least(uint32_t major, uint32_t minor, uint32_t patch)
{
   return major < 27 || (major == 27 && minor <= 2);
}

void *
pvg_object_new(size_t size, enum pvg_type type,
               void (*destroy)(struct pvg_object *object))
{
   struct pvg_object *object = calloc(1, size);
   if (object == NULL)
      return NULL;
   object->type = type;
   object->refs = 1;
   object->destroy = destroy;
   return object;
}

void *
mtl_retain(void *handle)
{
   struct pvg_object *object = handle;
   if (object != NULL)
      p_atomic_inc(&object->refs);
   return handle;
}

void
mtl_release(void *handle)
{
   struct pvg_object *object = handle;
   if (object != NULL && p_atomic_dec_zero(&object->refs)) {
      if (object->destroy)
         object->destroy(object);
      free(object);
   }
}

mtl_texture *
mtl_drawable_get_texture(void *drawable_ptr)
{
   /* Replaced: the guest presents through its own kernel driver. */
   return NULL;
}

/* Object numbers. */

uint32_t
pvg_device_new_id(struct pvg_device *dev)
{
   uint32_t id = 0, in_use = 0;
   simple_mtx_lock(&dev->lock);
   for (uint32_t i = 0; i < dev->max_objects - 1; i++) {
      uint32_t n = 1 + (dev->next_id + i) % (dev->max_objects - 1);
      if (!(dev->ids[n / 32] & (1u << (n % 32)))) {
         dev->ids[n / 32] |= 1u << (n % 32);
         dev->next_id = n;
         id = n;
         break;
      }
   }
   if (id) {
      dev->ids_in_use++;
      if (dev->ids_in_use > dev->most.ids)
         dev->most.ids = dev->ids_in_use;
   }
   in_use = dev->ids_in_use;
   simple_mtx_unlock(&dev->lock);
   pvg_log("object number %u taken, %u in use\n", id, in_use);
   if (id == 0)
      pvg_warn_once("the task has no free object number");
   return id;
}

void
pvg_device_free_id(struct pvg_device *dev, uint32_t id)
{
   if (id == 0)
      return;
   simple_mtx_lock(&dev->lock);
   if (dev->ids[id / 32] & (1u << (id % 32)))
      dev->ids_in_use--;
   /* Before the generation moves on: whoever read the new generation finds
    * the number no resource's (pvg_command_buffer_use_batch). */
   dev->resource_ids[id / 32] &= ~(1u << (id % 32));
   p_atomic_inc(&dev->id_gen[id]);
   dev->ids[id / 32] &= ~(1u << (id % 32));
   simple_mtx_unlock(&dev->lock);
}

void
pvg_device_mark_resource(struct pvg_device *dev, uint32_t id)
{
   if (id == 0 || id >= dev->max_objects)
      return;
   simple_mtx_lock(&dev->lock);
   dev->resource_ids[id / 32] |= 1u << (id % 32);
   simple_mtx_unlock(&dev->lock);
}

uint32_t
pvg_device_new_state(struct pvg_device *dev, const void *operation,
                     size_t length)
{
   uint32_t id = 0;
   /* The operation names its object's number in its third word, which the
    * caller wrote. */
   memcpy(&id, (const uint8_t *)operation + 8, sizeof(id));
   int ret = pvg_platform_object_create(dev->plat, id, PVG_OBJECT_STATE, 0, 0,
                                        0, 0, operation, (uint32_t)length);
   if (ret) {
      pvg_log("a state object %u: %s\n", id, strerror(-ret));
      return 0;
   }
   return id;
}

void
pvg_device_destroy_object(struct pvg_device *dev, uint32_t id)
{
   if (id == 0)
      return;
   /* Not while a submit's list is on its way to the kernel: the list was
    * made when the number still had its object. */
   simple_mtx_lock(&dev->submit_lock);
   int ret = pvg_platform_object_destroy(dev->plat, id);
   pvg_log("object %u destroyed: %d\n", id, ret);
   pvg_device_free_id(dev, id);
   simple_mtx_unlock(&dev->submit_lock);
}

int
pvg_device_submit(struct pvg_device *dev,
                  const struct pvg_resource *resources,
                  uint32_t resource_count, const struct pvg_segment *segments,
                  uint32_t segment_count, uint64_t *stamp)
{
   struct pvg_cmd_buf buffers[PVG_MOST_BUFFERS];
   if (segment_count > ARRAY_SIZE(buffers) || segment_count > dev->max_buffers ||
       resource_count > dev->max_resources)
      return -E2BIG;
   for (uint32_t i = 0; i < segment_count; i++) {
      buffers[i] = (struct pvg_cmd_buf){
         .handle = segments[i].handle,
         .offset = segments[i].offset,
         .size = segments[i].size,
      };
   }
   int ret;
   uint64_t number;
   if (dev->queued) {
      /* Version 2 on a ring of the task's own: QUEUE returns at once with
       * the submit's number, the file's own. Version 3 holds it back in
       * the kernel until the fence going in has signalled. */
      simple_mtx_lock(&dev->lock);
      int in = dev->fence_in;
      dev->fence_in = -1;
      simple_mtx_unlock(&dev->lock);
      uint64_t q_stamp = 0;
      int out_fence = -1;
      ret = pvg_platform_submit(dev->plat, resources, resource_count, buffers,
                                segment_count, true, in, &q_stamp, &out_fence);
#ifndef _WIN32
      if (in >= 0) {
         pvg_log("submit with a fence going in: %d\n", ret);
         close(in);
      }
#endif
      simple_mtx_lock(&dev->lock);
      if (ret == 0) {
         dev->stamp = q_stamp;
         /* Submits are done in their order, so the last one's fence is
          * the fence of all before it. */
#ifndef _WIN32
         if (out_fence >= 0) {
            if (dev->last_fence >= 0)
               close(dev->last_fence);
            dev->last_fence = out_fence;
         }
#endif
      }
      number = dev->stamp;
      simple_mtx_unlock(&dev->lock);
   } else {
      /* Version 1's submit, which returns when the GPU is done. */
      ret = pvg_platform_submit(dev->plat, resources, resource_count, buffers,
                                segment_count, false, -1, NULL, NULL);
      simple_mtx_lock(&dev->lock);
      number = ++dev->stamp;
      dev->done = number;
      simple_mtx_unlock(&dev->lock);
   }
   if (stamp)
      *stamp = number;
   pvg_log("submit %llu: %u resources, %u segments: %d\n",
           (unsigned long long)number, resource_count, segment_count, ret);
   if (pvg_debug) {
      char text[2048];
      size_t at = 0;
      for (uint32_t i = 0; i < resource_count && at + 16 < sizeof(text); i++)
         at += snprintf(text + at, sizeof(text) - at, " %u%s", resources[i].id,
                        resources[i].flags & PVG_RESOURCE_WRITTEN ? "w" : "");
      text[at] = 0;
      pvg_log("submit %llu lists%s\n", (unsigned long long)number, text);
   }
   return ret;
}

int
pvg_device_wait_result_at(struct pvg_device *dev, uint64_t stamp,
                          enum pvg_wait site)
{
   if (!dev->queued || stamp == 0)
      return 0;
   uint64_t start = pvg_wait_start();

   int ret;
   do {
      /* A second at a time, so that a wait that never ends says so. */
      ret = pvg_platform_wait(dev->plat, stamp,
                              (int64_t)os_time_get_nano() + 1000000000ll);
      if (ret == -ETIMEDOUT)
         pvg_log("still waiting for submit %llu\n", (unsigned long long)stamp);
   } while (ret == -ETIMEDOUT);
   pvg_wait_end(site, start);
   if (ret == 0 || ret == -EIO) {
      simple_mtx_lock(&dev->lock);
      /* Numbers are done in their order. */
      if (stamp > dev->done)
         dev->done = stamp;
      simple_mtx_unlock(&dev->lock);
   }
   return ret;
}

int
pvg_device_wait_at(struct pvg_device *dev, uint64_t stamp, enum pvg_wait site)
{
   simple_mtx_lock(&dev->lock);
   bool done = !dev->queued || stamp == 0 || stamp <= dev->done;
   simple_mtx_unlock(&dev->lock);
   if (done)
      return 0;
   return pvg_device_wait_result_at(dev, stamp, site);
}

int
pvg_device_place(struct pvg_device *dev, const uint32_t *resources,
                 uint32_t resource_count, const uint32_t *samplers,
                 uint32_t sampler_count, const uint32_t *views,
                 uint32_t view_count, uint64_t *words)
{
   struct pvg_resource list[64];
   struct pvg_segment segments[16];
   struct pvg_wire wire;
   uint32_t count = 0, segment_count = 0;

   if (resource_count + 1 > ARRAY_SIZE(list) || sampler_count > 16 ||
       view_count > 240)
      return -E2BIG;

   simple_mtx_lock(&dev->place_lock);
   simple_mtx_lock(&dev->lock);

   /* The scratch page is written; the others are only listed. A buffer is
    * made when it is listed, and a texture has its pair then. */
   list[count++] = (struct pvg_resource){
      .id = dev->scratch->id,
      .flags = PVG_RESOURCE_WRITTEN,
   };
   for (uint32_t i = 0; i < resource_count; i++)
      list[count++] = (struct pvg_resource){.id = resources[i]};

   pvg_wire_init(&wire, dev->own_cpu, dev->own_size);
   pvg_wire_begin_blit(&wire);
   pvg_wire_fill_buffer(&wire, dev->scratch->id, 0, PVG_WIRE_PAGE, 0);
   size_t length = pvg_wire_end(&wire);
   segments[segment_count++] = (struct pvg_segment){
      .handle = dev->own_handle,
      .offset = wire.segment,
      .size = length,
   };
   /* A sampler or view has its pair once a command has named it. Pack up to
    * 16 samplers + 16 views into the first compute segment, and any extra
    * views into additional compute segments (up to 15 compute segments). */
   uint32_t v_off = 0;
   if (sampler_count || view_count) {
      uint32_t first_views = MIN2(view_count, 16u);
      pvg_wire_begin_compute(&wire);
      for (uint32_t i = 0; i < sampler_count; i++)
         pvg_wire_set_sampler(&wire, i, samplers[i]);
      for (uint32_t i = 0; i < first_views; i++)
         pvg_wire_set_texture(&wire, i, views[i]);
      length = pvg_wire_end(&wire);
      segments[segment_count++] = (struct pvg_segment){
         .handle = dev->own_handle,
         .offset = wire.segment,
         .size = length,
      };
      v_off = first_views;
      while (v_off < view_count && segment_count < ARRAY_SIZE(segments)) {
         uint32_t batch = MIN2(view_count - v_off, 16u);
         pvg_wire_begin_compute(&wire);
         for (uint32_t i = 0; i < batch; i++)
            pvg_wire_set_texture(&wire, i, views[v_off + i]);
         length = pvg_wire_end(&wire);
         segments[segment_count++] = (struct pvg_segment){
            .handle = dev->own_handle,
            .offset = wire.segment,
            .size = length,
         };
         v_off += batch;
      }
   }
   simple_mtx_unlock(&dev->lock);
   if (wire.failed || v_off < view_count) {
      simple_mtx_unlock(&dev->place_lock);
      return -ENOSPC;
   }

   /* The bridge's own memory is protected by place_lock across the wait. */
   uint64_t stamp;
   int ret = pvg_device_submit(dev, list, count, segments, segment_count, &stamp);
   if (ret == 0)
      ret = pvg_device_wait_at(dev, stamp, PVG_WAIT_wait_place);
   simple_mtx_unlock(&dev->place_lock);

   for (uint32_t i = 0;
        ret == 0 && i < resource_count + sampler_count + view_count; i++) {
      uint32_t id = i < resource_count ? resources[i]
                    : i < resource_count + sampler_count
                       ? samplers[i - resource_count]
                       : views[i - resource_count - sampler_count];
      uint64_t p_words[2] = {0};
      ret = pvg_platform_object_placement(dev->plat, id, p_words);
      if (ret)
         break;
      words[i] = p_words[0];
      pvg_log("object %u placed at %#llx\n", id,
              (unsigned long long)p_words[0]);
   }
   /* Every caller keeps what was to be placed from a shader then: a sampler
    * is not made, a texture or view is placed again when next asked for. */
   if (ret)
      pvg_warn_once("placing %u resources, %u samplers and %u views failed: "
                    "%s",
                    resource_count, sampler_count, view_count,
                    strerror(-ret));
   return ret;
}

struct pvg_heap *
pvg_device_heap_at(struct pvg_device *dev, uint64_t address, uint64_t *offset)
{
   struct pvg_heap *found = NULL;
   simple_mtx_lock(&dev->lock);
   util_dynarray_foreach(&dev->heaps, struct pvg_heap *, heap) {
      uint64_t gpu = p_atomic_read(&(*heap)->gpu);
      if (gpu && address >= gpu && address < gpu + (*heap)->size) {
         found = *heap;
         *offset = address - gpu;
         break;
      }
   }
   simple_mtx_unlock(&dev->lock);
   return found;
}

int
mtl_device_get_last_fence(mtl_device *device)
{
#ifdef _WIN32
   (void)device;
   return -1;
#else
   struct pvg_device *dev = device;
   simple_mtx_lock(&dev->lock);
   int fd = dev->last_fence >= 0 ? os_dupfd_cloexec(dev->last_fence) : -1;
   simple_mtx_unlock(&dev->lock);
   return fd;
#endif
}

bool
mtl_device_add_fence_in(mtl_device *device, int fd)
{
#ifdef _WIN32
   (void)device;
   (void)fd;
   return false;
#else
   struct pvg_device *dev = device;
   if (!dev->fence_in_ok)
      return false;
   simple_mtx_lock(&dev->lock);
   bool ok = sync_accumulate("kk-pvg", &dev->fence_in, fd) == 0;
   simple_mtx_unlock(&dev->lock);
   return ok;
#endif
}

bool
mtl_device_get_luid(mtl_device *device, uint8_t luid[8])
{
   struct pvg_device *dev = device;
   return dev ? pvg_platform_get_luid(dev->plat, luid) : false;
}

int
mtl_device_query_my_surfaces(mtl_device *device, void *entries,
                             uint32_t max_entries, uint32_t *total_out)
{
   struct pvg_device *dev = device;
   if (!dev)
      return -EINVAL;
   return pvg_platform_query_my_surfaces(
      dev->plat, (struct pvg_my_surface_entry *)entries, max_entries,
      total_out);
}

#ifdef _WIN32
void
mtl_device_win_surfsync_acquire(mtl_device *device, uint64_t surface_token)
{
   (void)device;
   (void)surface_token;
}

void
mtl_device_win_surfsync_present(mtl_device *device, uint64_t surface_token)
{
   (void)device;
   (void)surface_token;
}
#endif

int
mtl_device_get_drm_fd(mtl_device *device)
{
   struct pvg_device *dev = device;
   return dev ? pvg_platform_get_drm_fd(dev->plat) : -1;
}

/* Heaps without pages (mtl_heap.c, mtl_new_heap_pageless), with
 * KK_PVG_TEXTURE_PAGES=1 on Linux. */
bool
mtl_device_has_pageless_heaps(mtl_device *device)
{
   struct pvg_device *dev = device;
   return dev->texture_pages_on;
}

/* The device makes a surface's texture of the surface's own format. */
bool
mtl_device_surface_takes_rgba8(mtl_device *device)
{
   return false;
}

bool
mtl_device_takes_dma_buf_memory(mtl_device *device)
{
   return false;
}

bool
mtl_device_has_private_buffers(mtl_device *device)
{
   return false;
}

uint64_t
mtl_device_pageless_allocated_size(mtl_device *device)
{
   struct pvg_device *dev = device;
   return p_atomic_read(&dev->pageless_bytes);
}

/* Device creation */

static struct pvg_device *stats_devices[8];

static void
say_stats(struct pvg_device *dev)
{
   fprintf(stderr,
           "kk-pvg: stats: most object numbers %u of %u, most resources a "
           "submit %u of %u, %u submits, %u not sent for their list, most "
           "segments a command buffer %u in %u buffer objects, longest "
           "segment %llu bytes\n",
           dev->most.ids, dev->max_objects - 1, dev->most.resources,
           dev->max_resources, dev->most.submits, dev->most.refused,
           dev->most.segments, dev->most.chunks,
           (unsigned long long)dev->most.segment_bytes);
   if (dev->texture_pages_on)
      fprintf(stderr,
              "kk-pvg: stats: memory without pages: most %llu bytes of it at "
              "once, most %llu bytes of textures in it spared guest pages, "
              "%llu bytes of zeroes at the end\n",
              (unsigned long long)p_atomic_read(&dev->pageless_most),
              (unsigned long long)p_atomic_read(&dev->spared_most),
              (unsigned long long)p_atomic_read(&dev->zero_bytes));
}

static void
say_stats_at_exit(void)
{
   for (unsigned i = 0; i < ARRAY_SIZE(stats_devices); i++) {
      if (stats_devices[i])
         say_stats(stats_devices[i]);
   }
}

static void
keep_for_stats(struct pvg_device *dev, bool keep)
{
   static bool registered;
   if (!registered && keep) {
      registered = true;
      atexit(say_stats_at_exit);
   }
   for (unsigned i = 0; i < ARRAY_SIZE(stats_devices); i++) {
      if (keep ? stats_devices[i] == NULL : stats_devices[i] == dev) {
         stats_devices[i] = keep ? dev : NULL;
         return;
      }
   }
}

static void
device_destroy(struct pvg_object *object)
{
   struct pvg_device *dev = (struct pvg_device *)object;
   if (dev->stats) {
      say_stats(dev);
      keep_for_stats(dev, false);
   }
   mtl_release(dev->scratch);
   mtl_release(dev->zeroes);
   pvg_cmd_chunk_destroy_pool(dev);
   pvg_heap_destroy_pools(dev);
   pvg_compiler_destroy_pools(dev);
   if (dev->own_handle)
      pvg_platform_bo_destroy(dev->plat, dev->own_handle, dev->own_cpu,
                              dev->own_size, false);
   util_dynarray_foreach(&dev->depth_stencils, struct pvg_depth_stencil *, s)
      mtl_release(*s);
   util_dynarray_fini(&dev->depth_stencils);
   util_dynarray_fini(&dev->heaps);
   util_dynarray_fini(&dev->textures);
   util_dynarray_fini(&dev->surface_views);
   pvg_stats_device_fini(dev);
   pvg_finalize_device_fini(dev);
   free(dev->commit_written_seen);
   free(dev->commit_seen);
   free(dev->commit_list);
   free(dev->ids);
   free(dev->resource_ids);
   free(dev->id_gen);
#ifndef _WIN32
   if (dev->last_fence >= 0)
      close(dev->last_fence);
   if (dev->fence_in >= 0)
      close(dev->fence_in);
#endif
   simple_mtx_destroy(&dev->cmd_chunk_lock);
   simple_mtx_destroy(&dev->heap_pool_lock);
   simple_mtx_destroy(&dev->lib_lock);
   simple_mtx_destroy(&dev->place_lock);
   simple_mtx_destroy(&dev->submit_lock);
   simple_mtx_destroy(&dev->lock);
   pvg_platform_close(dev->plat);
}

mtl_device *
mtl_device_create(void)
{
   pvg_debug = getenv("KK_PVG_DEBUG") != NULL;

   struct pvg_platform *plat = pvg_platform_open();
   if (plat == NULL) {
      pvg_log("no pvg device\n");
      return NULL;
   }

   struct pvg_device *dev =
      pvg_object_new(sizeof(*dev), PVG_TYPE_DEVICE, device_destroy);
   if (dev == NULL) {
      pvg_platform_close(plat);
      return NULL;
   }
   dev->plat = plat;
   dev->stats = getenv("KK_PVG_STATS") != NULL;
   if (dev->stats)
      keep_for_stats(dev, true);
   dev->last_fence = -1;
   dev->fence_in = -1;
   simple_mtx_init(&dev->lock, mtx_plain);
   simple_mtx_init(&dev->submit_lock, mtx_plain);
   simple_mtx_init(&dev->place_lock, mtx_plain);
   simple_mtx_init(&dev->lib_lock, mtx_plain);
   simple_mtx_init(&dev->heap_pool_lock, mtx_plain);
   simple_mtx_init(&dev->cmd_chunk_lock, mtx_plain);
   util_dynarray_init(&dev->lib_chunks, NULL);
   util_dynarray_init(&dev->heap_chunks, NULL);
   util_dynarray_init(&dev->free_cmd_chunks, NULL);
   util_dynarray_init(&dev->heaps, NULL);
   util_dynarray_init(&dev->textures, NULL);
   util_dynarray_init(&dev->surface_views, NULL);
   util_dynarray_init(&dev->depth_stencils, NULL);
   dev->uapi_version = pvg_platform_get_param(plat, PVG_PARAM_UAPI_VERSION);
   dev->max_objects = pvg_platform_get_param(plat, PVG_PARAM_MAX_OBJECTS);
   dev->max_resources = pvg_platform_get_param(plat, PVG_PARAM_MAX_RESOURCES);
   dev->max_buffers = pvg_platform_get_param(plat, PVG_PARAM_MAX_BUFFERS);
   dev->task_bytes = pvg_platform_get_param(plat, PVG_PARAM_TASK_BYTES);
   dev->max_bo_bytes = pvg_platform_max_bo_bytes(plat);
   dev->max_samplers = CLAMP(dev->max_objects / 4, PVG_HOST_SAMPLERS,
                             PVG_HOST_SAMPLERS_MOST);
   /* A submit that does not wait needs version 2 and a ring of the task's
    * own; on the first ring QUEUE waits as SUBMIT does. KK_PVG_SUBMIT=1
    * keeps version 1's submit. */
   dev->queued = dev->uapi_version >= 2 && !getenv("KK_PVG_SUBMIT") &&
                 pvg_platform_get_param(plat, PVG_PARAM_OWN_RING) == 1;
   /* Version 3 takes a sync_file going in; KK_PVG_FENCE_IN=0 keeps the
    * wait on the CPU before the submit. */
   const char *fence_in = getenv("KK_PVG_FENCE_IN");
#ifndef _WIN32
   /* KK_PVG_TEXTURE_PAGES=1: memory without pages for textures. */
   const char *texture_pages = getenv("KK_PVG_TEXTURE_PAGES");
   dev->texture_pages_on = texture_pages && strcmp(texture_pages, "1") == 0;
#endif
   dev->fence_in_ok = dev->queued && dev->uapi_version >= 3 &&
                      !(fence_in && strcmp(fence_in, "0") == 0);
   pvg_log("interface %u, %u objects, %u resources, %u buffers a submit, "
           "%llu bytes, buffer objects up to %llu, %s\n",
           dev->uapi_version, dev->max_objects, dev->max_resources,
           dev->max_buffers, (unsigned long long)dev->task_bytes,
           (unsigned long long)dev->max_bo_bytes,
           dev->queued ? "QUEUE and WAIT" : "SUBMIT");
   if (dev->uapi_version < 1 || dev->max_objects < 2 ||
       dev->max_buffers < 2 || dev->task_bytes == 0)
      goto fail;

   dev->ids = calloc(DIV_ROUND_UP(dev->max_objects, 32), sizeof(uint32_t));
   dev->resource_ids =
      calloc(DIV_ROUND_UP(dev->max_objects, 32), sizeof(uint32_t));
   dev->id_gen = calloc(dev->max_objects, sizeof(uint32_t));
   dev->commit_list = malloc(sizeof(*dev->commit_list) * MAX2(dev->max_resources, 1));
   dev->commit_seen = malloc(DIV_ROUND_UP(dev->max_objects, 32) * sizeof(uint32_t));
   dev->commit_written_seen = malloc(DIV_ROUND_UP(dev->max_objects, 32) * sizeof(uint32_t));
   if (dev->ids == NULL || dev->resource_ids == NULL || dev->id_gen == NULL ||
       dev->commit_list == NULL ||
       dev->commit_seen == NULL || dev->commit_written_seen == NULL)
      goto fail;
   pvg_stats_device_init(dev);
   pvg_finalize_device_init(dev);
   /* Only the surface views a segment binds, unless KK_PVG_SURFACE_VIEWS=all. */
   const char *views = getenv("KK_PVG_SURFACE_VIEWS");
   dev->surface_views_bound = !(views && strcmp(views, "all") == 0);
   const char *copies = getenv("KK_PVG_TIME_COPIES");
   dev->cpu_time_copies = !(copies && strcmp(copies, "gpu") == 0);

   /* The bridge's own memory, for the commands it sends of its own. */
   struct pvg_bo_info bo = {0};
   if (pvg_platform_bo_create(plat, PVG_WIRE_PAGE, &bo) || bo.cpu == NULL)
      goto fail;
   dev->own_handle = bo.handle;
   dev->own_size = bo.size;
   dev->own_cpu = bo.cpu;
   p_atomic_add(&dev->allocated, bo.size);

   /* The page that placing submits write. */
   dev->scratch = mtl_new_heap(dev, PVG_WIRE_PAGE, 0);
   if (dev->scratch == NULL)
      goto fail;
   uint64_t word;
   if (pvg_device_place(dev, NULL, 0, NULL, 0, NULL, 0, &word))
      goto fail;
   /* The scratch page is listed in that submit too. */
   uint64_t p_words[2] = {0};
   if (pvg_platform_object_placement(plat, dev->scratch->id, p_words) == 0)
      dev->scratch->gpu = p_words[0];
   pvg_log("the scratch page is at %#llx\n",
           (unsigned long long)dev->scratch->gpu);

   return dev;

fail:
   pvg_log("the device could not be set up\n");
   mtl_release(dev);
   return NULL;
}

/* Device operations */
void
mtl_start_gpu_capture(mtl_device *mtl_dev_handle, const char *directory)
{
   /* Falls away: there is no capture on the wire. */
}

void
mtl_stop_gpu_capture(void)
{
}

/* Device feature query: constants of the guest's driver. */
void
mtl_device_get_name(mtl_device *dev, char buffer[256])
{
   snprintf(buffer, 256, "%s", PVG_HOST_NAME);
}

void
mtl_device_get_architecture_name(mtl_device *dev, char buffer[256])
{
   snprintf(buffer, 256, "%s", PVG_HOST_ARCHITECTURE);
}

uint32_t
mtl_device_get_gpu_apple_family(mtl_device *dev)
{
   return PVG_HOST_APPLE_FAMILY;
}

uint64_t
mtl_device_get_registry_id(mtl_device *dev)
{
   /* Only a UUID is made from it. */
   return 0x70766700u; /* "pvg" */
}

bool
mtl_device_supports_sample_count(mtl_device *dev, uint32_t sample_count)
{
   /* Four samples were held against the helper and draw what Metal draws
    * on the Mac (tools/pvg-wire's README, ms-draw); two and eight were not
    * sent. */
   return sample_count == 1 || sample_count == 2 || sample_count == 4;
}

struct mtl_size
mtl_device_max_threads_per_threadgroup(mtl_device *dev)
{
   return (struct mtl_size){PVG_HOST_THREADS_PER_GROUP,
                            PVG_HOST_THREADS_PER_GROUP,
                            PVG_HOST_THREADS_PER_GROUP};
}

uint32_t
mtl_device_max_threadgroup_memory_length(mtl_device *dev)
{
   return PVG_HOST_THREADGROUP_MEMORY;
}

uint64_t
mtl_device_max_buffer_length(mtl_device *dev)
{
   /* What one allocation and one buffer can be: a heap that is not one of
    * the small pooled ones is a buffer object of its own. The task's size
    * was told before, and an allocation between the two was refused by the
    * kernel driver with no word to the program beforehand. */
   struct pvg_device *pdev = dev;
   return MIN3(PVG_HOST_MAX_BUFFER, pdev->task_bytes, pdev->max_bo_bytes);
}

uint64_t
mtl_device_recommended_max_working_set_size(mtl_device *dev)
{
   /* A task's memory is the guest's, and the task is this large. */
   struct pvg_device *pdev = dev;
   return pdev->task_bytes;
}

uint64_t
mtl_device_sysmem_heap_size(mtl_device *dev)
{
   return mtl_device_recommended_max_working_set_size(dev);
}

uint64_t
mtl_device_hostmem_bytes(mtl_device *dev)
{
   return 0;
}

uint64_t
mtl_device_current_allocated_size(mtl_device *dev)
{
   struct pvg_device *pdev = dev;
   return p_atomic_read(&pdev->allocated);
}

uint32_t
mtl_device_max_argument_buffer_sampler_count(mtl_device *dev)
{
   return ((struct pvg_device *)dev)->max_samplers;
}

bool
mtl_device_supports_bc_texture_compression(mtl_device *dev)
{
   return true;
}

bool
mtl_device_supports_32_bit_float_filtering(mtl_device *dev)
{
   return true;
}

/* Timestamps: the wire has no command that writes one, so the bridge
 * writes the guest's monotonic clock, in nanoseconds, when it sees the
 * submit before a timestamp done (mtl_command_queue.c). They are as fine as
 * submits are. */
uint64_t
mtl_device_get_gpu_timestamp(mtl_device *dev)
{
   return os_time_get_nano();
}

uint64_t
mtl_device_timestamp_frequency(mtl_device *dev)
{
   return 1000000000ull;
}

mtl_counter_heap *
mtl_new_timestamp_counter_heap(mtl_device *dev, uint32_t count)
{
   /* Nothing on the host: the values go straight to where they are
    * resolved to. */
   return pvg_object_new(sizeof(struct pvg_object), PVG_TYPE_COUNTER_HEAP,
                         NULL);
}

/* Resource queries. The serializer's questions 22, 23 and 33 have no answer
 * that a guest gets, so the bridge computes: whole pages of the device. */
void
mtl_heap_buffer_size_and_align_with_length(mtl_device *device,
                                           uint64_t *size_B, uint64_t *align_B)
{
   *size_B = align64(*size_B, 256);
   *align_B = 256;
}

uint64_t
mtl_minimum_linear_texture_alignment_for_pixel_format(
   mtl_device *device, enum mtl_pixel_format format)
{
   return 16u;
}

uint32_t
mtl_sparse_tile_size_in_bytes(mtl_device *device)
{
   return 0u;
}

struct mtl_size
mtl_sparse_tile_size(mtl_device *device, struct kk_image_layout *layout)
{
   return (struct mtl_size){0u, 0u, 0u};
}

struct mtl_size
mtl_sparse_tile_count(mtl_device *device, struct kk_image_layout *layout,
                      struct mtl_size tile_size)
{
   return (struct mtl_size){0u, 0u, 0u};
}

/* Resource creation */
mtl_buffer *
mtl_new_buffer_with_bytes_no_copy(mtl_device *device, void *ptr,
                                  uint64_t size_B)
{
   /* Would need the kernel driver to pin a program's pages. */
   pvg_warn_once("memory of the program's own can't be a buffer yet");
   return NULL;
}
