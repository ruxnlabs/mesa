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

/* Version 3 of the interface: QUEUE waits in the kernel for the sync_file
 * in fence_fd (tools/pvg-linux/uapi/pvg_drm.h). */
#ifndef PVG_QUEUE_FENCE_IN
#define PVG_QUEUE_FENCE_IN (1 << 1)
#endif

#include "util/libsync.h"
#include "util/os_file.h"
#include "util/os_time.h"
#include "util/bitscan.h"
#include "util/u_atomic.h"
#include "util/u_math.h"
#include "util/u_thread.h"

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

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
 * be samplers. That is 256 for a task of 1023, and with 16383 and more as
 * many as the Vulkan part's table of samplers holds and Vulkan tells
 * (MSL_MAX_SAMPLERS, kk_physical_device.c), so that what is told is what a
 * program gets. Metal's own answer is 500000. */
#define PVG_HOST_SAMPLERS               256u
#define PVG_HOST_SAMPLERS_MOST          4096u
/* The kernel driver's largest buffer object (pvg_bo.c, PVG_BO_MAX_BYTES),
 * which no parameter says: 64 MiB up to version 2 of the interface, 256 MiB
 * since version 3. */
#define PVG_BO_MOST_V2                  (64ull << 20)
#define PVG_BO_MOST_V3                  (256ull << 20)

/* Metal 4's version of macOS is the host's; the device's protocol is that of
 * macOS 27. */
bool
ns_is_os_version_at_least(uint32_t major, uint32_t minor, uint32_t patch)
{
   return major < 27 || (major == 27 && minor <= 2);
}

int
pvg_ioctl(int fd, unsigned long request, void *arg)
{
   int ret;
   do {
      ret = ioctl(fd, request, arg);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));
   return ret == -1 ? -errno : ret;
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

/* The gauge of each kind of object number. */
static const enum pvg_counter id_counters[PVG_ID_KINDS] = {
   [PVG_ID_HEAP] = PVG_N_ids_heap,
   [PVG_ID_TEXTURE] = PVG_N_ids_texture,
   [PVG_ID_SURFACE_TEXTURE] = PVG_N_ids_surface_texture,
   [PVG_ID_VIEW] = PVG_N_ids_view,
   [PVG_ID_SAMPLER] = PVG_N_ids_sampler,
   [PVG_ID_FUNCTION] = PVG_N_ids_function,
   [PVG_ID_PIPELINE] = PVG_N_ids_pipeline,
   [PVG_ID_DEPTH_STENCIL] = PVG_N_ids_depth_stencil,
};

uint32_t
pvg_device_new_id(struct pvg_device *dev, enum pvg_id_kind kind)
{
   uint32_t id = 0, in_use = 0;
   /* With none free, those let go that the kernel has yet to be told of are
    * told now, and the search is made once more. */
   for (unsigned round = 0; round < 2 && id == 0; round++) {
      if (round) {
         if (!dev->destroy_late_on || pvg_read(dev, ids_dead) == 0)
            break;
         pvg_device_reap(dev);
      }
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
         dev->id_kind[id] = kind;
         pvg_move(dev, ids, 1);
         p_atomic_inc(pvg_counter(&dev->scope, id_counters[kind]));
         pvg_most(dev, ids_most, pvg_read(dev, ids));
      }
      in_use = pvg_read(dev, ids);
      simple_mtx_unlock(&dev->lock);
   }
   pvg_log("object number %u taken, %u in use\n", id, in_use);
   if (id == 0)
      pvg_fault(dev, PVG_E_no_object_number,
                PVG_NUMS(in_use, dev->max_objects - 1, kind),
                "the task has no free object number");
   return id;
}

/* With the device's lock held. `counted` is whether the number's generation
 * is to be counted on: not for one let go late, whose was when it was. */
static void
free_id_locked(struct pvg_device *dev, uint32_t id, bool counted)
{
   if (dev->ids[id / 32] & (1u << (id % 32))) {
      pvg_move(dev, ids, -1);
      p_atomic_dec(pvg_counter(&dev->scope, id_counters[dev->id_kind[id]]));
   }
   if (counted)
      dev->id_gen[id]++;
   dev->ids[id / 32] &= ~(1u << (id % 32));
}

void
pvg_device_free_id(struct pvg_device *dev, uint32_t id)
{
   if (id == 0)
      return;
   simple_mtx_lock(&dev->lock);
   free_id_locked(dev, id, true);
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
   struct drm_pvg_object_create create = {
      .id = id,
      .kind = PVG_OBJECT_STATE,
      .data = (uintptr_t)operation,
      .data_size = length,
   };
   int ret = pvg_ioctl(dev->fd, DRM_IOCTL_PVG_OBJECT_CREATE, &create);
   if (ret) {
      pvg_log("a state object %u: %s\n", id, strerror(-ret));
      pvg_scope_event(dev, PVG_E_object_refused,
                      PVG_NUMS(id, PVG_OBJECT_STATE, -ret));
      return 0;
   }
   return id;
}

/* The kernel driver's destroy of one number, with the submit lock held: not
 * while a submit's list is on its way to the kernel, since the list was
 * made when the number still had its object. True when the number is free:
 * one the kernel refused to let go of still has its object there, and a new
 * object by that number would be refused, so it stays taken. */
static bool
destroy_in_kernel(struct pvg_device *dev, uint32_t id)
{
   struct drm_pvg_object_destroy destroy = {.id = id};
   uint64_t start = os_time_get_nano();
   int ret = pvg_ioctl(dev->fd, DRM_IOCTL_PVG_OBJECT_DESTROY, &destroy);
   uint64_t took = os_time_get_nano() - start;
   pvg_count(dev, destroy_ioctls, 1);
   pvg_count(dev, destroy_ioctl_ns, took);
   pvg_most(dev, destroy_ioctl_ns_most, took);
   pvg_log("object %u destroyed: %d\n", id, ret);
   if (ret == 0 || ret == -ENOENT)
      return true;
   pvg_count(dev, destroy_refused, 1);
   pvg_fault(dev, PVG_E_destroy_refused,
             PVG_NUMS(id, dev->id_kind[id], -ret),
             "the kernel driver refused to destroy object %u: %s", id,
             strerror(-ret));
   return false;
}

/* Whether the device's thread should tell the kernel now. */
static bool
reap_due(struct pvg_device *dev)
{
   uint64_t dead = pvg_read(dev, ids_dead);
   if (dead == 0)
      return false;
   if (dead >= PVG_DEAD_MOST || p_atomic_read(&dev->dead_urgent))
      return true;
   /* With no submit in flight the kernel's destroy has none to wait for. */
   simple_mtx_lock(&dev->lock);
   bool idle = dev->stamp == dev->done;
   simple_mtx_unlock(&dev->lock);
   return idle;
}

static void
reap_wake(struct pvg_device *dev)
{
   mtx_lock(&dev->reap_lock);
   cnd_broadcast(&dev->reap_changed);
   mtx_unlock(&dev->reap_lock);
}

static int
reaper_thread(void *data)
{
   struct pvg_device *dev = data;
   u_thread_setname("kk-pvg:reap");
   mtx_lock(&dev->reap_lock);
   while (!dev->reap_stop) {
      if (!reap_due(dev)) {
         cnd_wait(&dev->reap_changed, &dev->reap_lock);
         continue;
      }
      mtx_unlock(&dev->reap_lock);
      pvg_device_reap(dev);
      mtx_lock(&dev->reap_lock);
   }
   mtx_unlock(&dev->reap_lock);
   return 0;
}

void
pvg_device_reap(struct pvg_device *dev)
{
   pvg_count(dev, destroy_reaps, 1);
   for (;;) {
      uint32_t ids[PVG_REAP_BATCH];
      bool freed[PVG_REAP_BATCH];
      /* A few in one hold of the lock, so that a submit gets in between. */
      simple_mtx_lock(&dev->submit_lock);
      simple_mtx_lock(&dev->lock);
      uint32_t have = util_dynarray_num_elements(&dev->dead, uint32_t);
      uint32_t n = MIN2(have, PVG_REAP_BATCH);
      if (n) {
         memcpy(ids, dev->dead.data, n * sizeof(uint32_t));
         memmove(dev->dead.data, (uint32_t *)dev->dead.data + n,
                 (have - n) * sizeof(uint32_t));
         dev->dead.size = (have - n) * sizeof(uint32_t);
      }
      simple_mtx_unlock(&dev->lock);
      for (uint32_t i = 0; i < n; i++)
         freed[i] = destroy_in_kernel(dev, ids[i]);
      simple_mtx_lock(&dev->lock);
      for (uint32_t i = 0; i < n; i++) {
         enum pvg_id_kind kind = dev->id_kind[ids[i]];
         if (kind == PVG_ID_HEAP || kind == PVG_ID_TEXTURE ||
             kind == PVG_ID_SURFACE_TEXTURE)
            dev->dead_urgent--;
         if (freed[i])
            free_id_locked(dev, ids[i], false);
         pvg_move(dev, ids_dead, -1);
      }
      simple_mtx_unlock(&dev->lock);
      simple_mtx_unlock(&dev->submit_lock);
      if (n < PVG_REAP_BATCH)
         break;
      /* The lock is not a fair one: whoever waits for it gets to run. */
      thrd_yield();
   }
}

/* Leaves a number to the device's thread, if it has one. */
static bool
destroy_late(struct pvg_device *dev, uint32_t id)
{
   if (!dev->has_reaper)
      return false;
   simple_mtx_lock(&dev->lock);
   /* No list made from here on names it. */
   dev->id_gen[id]++;
   util_dynarray_append(&dev->dead, id);
   enum pvg_id_kind kind = dev->id_kind[id];
   bool urgent = kind == PVG_ID_HEAP || kind == PVG_ID_TEXTURE ||
                 kind == PVG_ID_SURFACE_TEXTURE;
   if (urgent)
      dev->dead_urgent++;
   pvg_move(dev, ids_dead, 1);
   uint64_t dead = pvg_read(dev, ids_dead);
   pvg_most(dev, ids_dead_most, dead);
   simple_mtx_unlock(&dev->lock);
   /* The thread sleeps while reap_due says no: with one let go it looks
    * whether a submit is in flight, and a wait that comes back says when
    * none is any more (pvg_device_wait_result). */
   if (dead == 1 || urgent || dead == PVG_DEAD_MOST)
      reap_wake(dev);
   return true;
}

void
pvg_device_destroy_object(struct pvg_device *dev, uint32_t id)
{
   if (id == 0)
      return;
   uint64_t start = os_time_get_nano();
   pvg_count(dev, destroys, 1);
   if (dev->destroy_late_on && destroy_late(dev, id)) {
      pvg_count(dev, destroys_late, 1);
   } else {
      /* Those let go before it go first: a view before its texture. */
      if (pvg_read(dev, ids_dead))
         pvg_device_reap(dev);
      simple_mtx_lock(&dev->submit_lock);
      pvg_count(dev, destroy_lock_wait_ns, os_time_get_nano() - start);
      bool freed = destroy_in_kernel(dev, id);
      simple_mtx_lock(&dev->lock);
      if (freed)
         free_id_locked(dev, id, true);
      else
         dev->id_gen[id]++;
      simple_mtx_unlock(&dev->lock);
      simple_mtx_unlock(&dev->submit_lock);
   }
   uint64_t took = os_time_get_nano() - start;
   pvg_count(dev, destroy_ns, took);
   pvg_most(dev, destroy_ns_most, took);
}

int
pvg_device_submit(struct pvg_device *dev,
                  const struct drm_pvg_resource *resources,
                  uint32_t resource_count, const struct pvg_segment *segments,
                  uint32_t segment_count, uint64_t *stamp)
{
   struct drm_pvg_command_buffer buffers[PVG_MOST_SEGMENTS];
   if (segment_count > ARRAY_SIZE(buffers) || segment_count > dev->max_buffers ||
       resource_count > dev->max_resources)
      return -E2BIG;
   for (uint32_t i = 0; i < segment_count; i++) {
      buffers[i] = (struct drm_pvg_command_buffer){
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
      struct drm_pvg_queue queue = {
         .resources = (uintptr_t)resources,
         .buffers = (uintptr_t)buffers,
         .resource_count = resource_count,
         .buffer_count = segment_count,
         .flags = PVG_QUEUE_FENCE_OUT | (in >= 0 ? PVG_QUEUE_FENCE_IN : 0),
         .fence_fd = in,
      };
      uint64_t start = os_time_get_nano();
      ret = pvg_ioctl(dev->fd, DRM_IOCTL_PVG_QUEUE, &queue);
      pvg_count(dev, submit_ioctl_ns, os_time_get_nano() - start);
      if (in >= 0) {
         pvg_log("submit with a fence going in: %d\n", ret);
         close(in);
      }
      simple_mtx_lock(&dev->lock);
      if (ret == 0) {
         dev->stamp = queue.stamp;
         /* Submits are done in their order, so the last one's fence is
          * the fence of all before it. */
         if (queue.fence_fd >= 0) {
            if (dev->last_fence >= 0)
               close(dev->last_fence);
            dev->last_fence = queue.fence_fd;
         }
      }
      number = dev->stamp;
      simple_mtx_unlock(&dev->lock);
   } else {
      /* Version 1's submit, which returns when the GPU is done. */
      struct drm_pvg_submit submit = {
         .resources = (uintptr_t)resources,
         .buffers = (uintptr_t)buffers,
         .resource_count = resource_count,
         .buffer_count = segment_count,
      };
      uint64_t start = os_time_get_nano();
      ret = pvg_ioctl(dev->fd, DRM_IOCTL_PVG_SUBMIT, &submit);
      pvg_count(dev, submit_ioctl_ns, os_time_get_nano() - start);
      simple_mtx_lock(&dev->lock);
      number = ++dev->stamp;
      dev->done = number;
      simple_mtx_unlock(&dev->lock);
   }
   if (stamp)
      *stamp = number;
   if (ret == 0) {
      uint64_t bytes = 0;
      for (uint32_t i = 0; i < segment_count; i++)
         bytes += segments[i].size;
      pvg_count(dev, submit_segments, segment_count);
      pvg_count(dev, submit_bytes, bytes);
      pvg_scope_event(dev, PVG_E_submit,
                      PVG_NUMS(number, segment_count, resource_count, bytes));
   }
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

/* The kernel driver's answer for a submit's number: 0 when it is done,
 * -EIO when the device refused it, and it answers so for a number long done
 * too. Whoever needs the submit's own result asks here. */
int
pvg_device_wait_result(struct pvg_device *dev, uint64_t stamp)
{
   if (!dev->queued || stamp == 0)
      return 0;

   int ret;
   uint64_t start = os_time_get_nano();
   struct pvg_scope_wait *in = pvg_wait_begin(dev, PVG_W_submit_done, stamp);
   do {
      /* A second at a time, so that a wait that never ends says so. */
      struct drm_pvg_wait wait = {
         .stamp = stamp,
         .timeout_ns = os_time_get_nano() + 1000000000ll,
      };
      ret = pvg_ioctl(dev->fd, DRM_IOCTL_PVG_WAIT, &wait);
      if (ret == -ETIMEDOUT)
         pvg_log("still waiting for submit %llu\n", (unsigned long long)stamp);
   } while (ret == -ETIMEDOUT);
   pvg_wait_end(dev, in);
   uint64_t waited = os_time_get_nano() - start;
   pvg_count(dev, waits, 1);
   pvg_count(dev, wait_ns, waited);
   pvg_most(dev, wait_ns_most, waited);
   if (waited > 100000000ull) {
      pvg_count(dev, waits_long, 1);
      pvg_scope_event(dev, PVG_E_wait_long, PVG_NUMS(stamp, waited));
   }
   if (ret == 0 || ret == -EIO) {
      simple_mtx_lock(&dev->lock);
      /* Numbers are done in their order. */
      if (stamp > dev->done)
         dev->done = stamp;
      bool idle = dev->done == dev->stamp;
      simple_mtx_unlock(&dev->lock);
      /* No submit in flight: the moment for the numbers let go. */
      if (idle && dev->has_reaper && pvg_read(dev, ids_dead))
         reap_wake(dev);
   }
   return ret;
}

/* Waits until a submit has ended, done or refused: 0 for both once any
 * wait has come back for its number or a later one, with nothing asked. For
 * whoever only needs the host to have let go of the submit's memory; the
 * submit's own result is pvg_device_wait_result()'s. */
int
pvg_device_wait(struct pvg_device *dev, uint64_t stamp)
{
   simple_mtx_lock(&dev->lock);
   bool done = !dev->queued || stamp == 0 || stamp <= dev->done;
   simple_mtx_unlock(&dev->lock);
   if (done)
      return 0;
   return pvg_device_wait_result(dev, stamp);
}

int
pvg_device_place(struct pvg_device *dev, const uint32_t *resources,
                 uint32_t resource_count, const uint32_t *samplers,
                 uint32_t sampler_count, const uint32_t *views,
                 uint32_t view_count, uint64_t *words)
{
   struct drm_pvg_resource list[64];
   struct pvg_segment segments[2];
   struct pvg_wire wire;
   uint32_t count = 0, segment_count = 0;

   if (resource_count + 1 > ARRAY_SIZE(list) || sampler_count > 16 ||
       view_count > 16)
      return -E2BIG;

   /* The page the segments are written in is the device's one, and with
    * QUEUE the host reads it after the submit's call has returned: the next
    * placing writes it only when this one's submit is done. Two threads
    * that made a sampler or a view at once wrote each other's segments
    * before, and one of the two objects was never named. */
   pvg_fair_lock(&dev->place_lock);
   simple_mtx_lock(&dev->lock);

   /* The scratch page is written; the others are only listed. A buffer is
    * made when it is listed, and a texture has its pair then. */
   list[count++] = (struct drm_pvg_resource){
      .id = dev->scratch->id,
      .flags = PVG_RESOURCE_WRITTEN,
   };
   for (uint32_t i = 0; i < resource_count; i++)
      list[count++] = (struct drm_pvg_resource){.id = resources[i]};

   pvg_wire_init(&wire, dev->own_cpu, dev->own_size);
   pvg_wire_begin_blit(&wire);
   pvg_wire_fill_buffer(&wire, dev->scratch->id, 0, PVG_WIRE_PAGE, 0);
   size_t length = pvg_wire_end(&wire);
   segments[segment_count++] = (struct pvg_segment){
      .handle = dev->own_handle,
      .offset = wire.segment,
      .size = length,
   };
   /* A sampler has its pair once a command has named it. */
   if (sampler_count || view_count) {
      pvg_wire_begin_compute(&wire);
      for (uint32_t i = 0; i < sampler_count; i++)
         pvg_wire_set_sampler(&wire, i, samplers[i]);
      /* A view has its pair once a command has named it, a view over a
       * surface's texture too. */
      for (uint32_t i = 0; i < view_count; i++)
         pvg_wire_set_texture(&wire, i, views[i]);
      length = pvg_wire_end(&wire);
      segments[segment_count++] = (struct pvg_segment){
         .handle = dev->own_handle,
         .offset = wire.segment,
         .size = length,
      };
   }
   simple_mtx_unlock(&dev->lock);

   /* The bridge's own memory is used by one submit at a time: version 1's
    * submit waits, and a queued one is waited for under the lock. */
   uint64_t stamp;
   int ret = wire.failed ? -ENOSPC
                         : pvg_device_submit(dev, list, count, segments,
                                             segment_count, &stamp);
   if (ret == 0)
      ret = pvg_device_wait(dev, stamp);
   pvg_fair_unlock(&dev->place_lock);

   for (uint32_t i = 0;
        ret == 0 && i < resource_count + sampler_count + view_count; i++) {
      uint32_t id = i < resource_count ? resources[i]
                    : i < resource_count + sampler_count
                       ? samplers[i - resource_count]
                       : views[i - resource_count - sampler_count];
      struct drm_pvg_object_placement placement = {.id = id};
      ret = pvg_ioctl(dev->fd, DRM_IOCTL_PVG_OBJECT_PLACEMENT, &placement);
      if (ret)
         break;
      words[i] = placement.words[0];
      pvg_log("object %u placed at %#llx\n", placement.id,
              (unsigned long long)placement.words[0]);
   }
   if (ret) {
      /* Said here for every caller, none of which hands out what was to
       * be placed: with a resource id or an address of 0 a shader reads
       * no texture and a buffer is not bound, and nothing says why. */
      uint32_t first = view_count      ? views[0]
                       : sampler_count ? samplers[0]
                       : resource_count ? resources[0]
                                        : dev->scratch->id;
      pvg_fault(dev, PVG_E_place_failed,
                PVG_NUMS(resource_count, sampler_count, view_count, -ret,
                         first),
                "placing %u resources, %u samplers and %u views failed, the "
                "first of them object %u: %s",
                resource_count, sampler_count, view_count, first,
                strerror(-ret));
   }
   return ret;
}

struct pvg_heap *
pvg_device_heap_at(struct pvg_device *dev, uint64_t address, uint64_t *offset)
{
   struct pvg_heap *found = NULL;
   simple_mtx_lock(&dev->lock);
   util_dynarray_foreach(&dev->heaps, struct pvg_heap *, heap) {
      if ((*heap)->gpu && address >= (*heap)->gpu &&
          address < (*heap)->gpu + (*heap)->size) {
         found = *heap;
         *offset = address - (*heap)->gpu;
         break;
      }
   }
   simple_mtx_unlock(&dev->lock);
   return found;
}

int
mtl_device_get_last_fence(mtl_device *device)
{
   struct pvg_device *dev = device;
   simple_mtx_lock(&dev->lock);
   int fd = dev->last_fence >= 0 ? os_dupfd_cloexec(dev->last_fence) : -1;
   simple_mtx_unlock(&dev->lock);
   return fd;
}

bool
mtl_device_add_fence_in(mtl_device *device, int fd)
{
   struct pvg_device *dev = device;
   if (!dev->fence_in_ok)
      return false;
   simple_mtx_lock(&dev->lock);
   bool ok = sync_accumulate("kk-pvg", &dev->fence_in, fd) == 0;
   simple_mtx_unlock(&dev->lock);
   return ok;
}

int
mtl_device_get_drm_fd(mtl_device *device)
{
   struct pvg_device *dev = device;
   return dev ? dev->fd : -1;
}

/* Device creation */

static uint64_t
get_param(int fd, uint32_t param)
{
   struct drm_pvg_get_param get = {.param = param};
   if (pvg_ioctl(fd, DRM_IOCTL_PVG_GET_PARAM, &get))
      return 0;
   return get.value;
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

/* KK_PVG_STATS=1: what a device used at most, said at its end, or at the
 * program's end for a device that is still there then. */
static struct pvg_device *stats_devices[8];

static void
say_stats(struct pvg_device *dev)
{
   fprintf(stderr,
           "kk-pvg: stats: most object numbers %u of %u, most resources a "
           "submit %u of %u, %u submits, %u not sent for their list, most "
           "segments a command buffer %u in %u buffer objects, longest "
           "segment %llu bytes, %u submits halved and %u blit segments cut "
           "for their list\n",
           (unsigned)pvg_read(dev, ids_most), dev->max_objects - 1,
           (unsigned)pvg_read(dev, resources_most), dev->max_resources,
           (unsigned)pvg_read(dev, submits),
           (unsigned)pvg_read(dev, submits_not_sent),
           (unsigned)pvg_read(dev, segments_most),
           (unsigned)pvg_read(dev, chunks_most),
           (unsigned long long)pvg_read(dev, segment_bytes_most),
           (unsigned)pvg_read(dev, submits_split),
           (unsigned)pvg_read(dev, segments_cut));
   /* What the command buffers reached (mtl_command_buffer.h), and what a
    * submit would name if it named everything: the heaps and textures. */
   fprintf(stderr,
           "kk-pvg: stats: reach: %s, %u of %u command buffers given the "
           "whole list (kernel %u, stages %u, predicate %u, update after "
           "bind %u, memory %u, address %u), most heaps %u, most textures "
           "%u, %u heaps named always for an address\n",
           dev->reach_all ? "all" : "followed", (unsigned)pvg_read(dev, whole),
           (unsigned)pvg_read(dev, command_buffers),
           (unsigned)pvg_read(dev, whole_kernel),
           (unsigned)pvg_read(dev, whole_stages),
           (unsigned)pvg_read(dev, whole_predicate),
           (unsigned)pvg_read(dev, whole_update_after_bind),
           (unsigned)pvg_read(dev, whole_memory),
           (unsigned)pvg_read(dev, whole_address),
           (unsigned)pvg_read(dev, heaps_most),
           (unsigned)pvg_read(dev, textures_most),
           (unsigned)pvg_read(dev, heaps_always));
   /* The slabs (mtl_heap.c): what small heaps cost together, and the heaps
    * that have a buffer object of their own. */
   fprintf(stderr,
           "kk-pvg: stats: slabs: %s, %u made of %llu bytes, most %u at "
           "once, most %llu bytes held, most %llu bytes in use, %u pieces, "
           "alone %u too large and %u asked, now %u slabs with %llu bytes "
           "in use\n",
           dev->slabs_on ? "on" : "off", (unsigned)pvg_read(dev, slabs_made),
           (unsigned long long)PVG_SLAB_BYTES,
           (unsigned)pvg_read(dev, slabs_most),
           (unsigned long long)pvg_read(dev, slab_bytes_most),
           (unsigned long long)pvg_read(dev, slab_used_most),
           (unsigned)pvg_read(dev, slab_pieces),
           (unsigned)pvg_read(dev, heaps_large),
           (unsigned)pvg_read(dev, heaps_asked), (unsigned)pvg_read(dev, slabs),
           (unsigned long long)pvg_read(dev, slab_used));
   /* Memory without pages (mtl_heap.c). */
   fprintf(stderr,
           "kk-pvg: stats: memory without pages: %s, most %llu bytes of it "
           "at once, most %llu bytes of textures in it, which lay over %llu "
           "bytes of zeroes at the end\n",
           dev->texture_pages_on ? "on" : "off",
           (unsigned long long)pvg_read(dev, pageless_bytes_most),
           (unsigned long long)pvg_read(dev, texture_bytes_spared_most),
           (unsigned long long)pvg_read(dev, zero_bytes));
   /* What the commands take of the task (pvg_render.h), and the views that
    * took no object number (mtl_heap.c). */
   fprintf(stderr,
           "kk-pvg: stats: commands: pool %s, most %llu bytes of buffer "
           "objects for commands at once, now %llu with %llu of them in the "
           "pool, %llu bytes mapped to write in, %llu of them written since "
           "their begin, %llu calls that gave such back; whole views: %s, "
           "now %u "
           "by their texture's number and %u with their own; late views: "
           "%s, %llu made, %llu numbered, %llu let go with none, %u wait\n",
           dev->command_pool_on ? "on" : "off",
           (unsigned long long)pvg_read(dev, command_bytes_most),
           (unsigned long long)pvg_read(dev, command_bytes),
           (unsigned long long)pvg_read(dev, command_pool_bytes),
           (unsigned long long)pvg_read(dev, command_memory),
           (unsigned long long)pvg_read(dev, command_memory_used),
           (unsigned long long)pvg_read(dev, command_memory_given),
           dev->view_whole_on ? "on" : "off",
           (unsigned)pvg_read(dev, views_spared),
           (unsigned)pvg_read(dev, views_whole),
           dev->view_late_on ? "on" : "off",
           (unsigned long long)pvg_read(dev, views_late),
           (unsigned long long)pvg_read(dev, views_late_numbered),
           (unsigned long long)pvg_read(dev, views_late_never),
           (unsigned)pvg_read(dev, views_late_waiting));
}

/* The shaders' line. A shader here is one of Vulkan's, a stage of a
 * pipeline: compiled is from SPIR-V to a Metal library, taken from the cache
 * is a library read back, from the application's pipeline cache or from the
 * physical device's on disk. One found in memory is neither. */
void
mtl_device_count_shader(mtl_device *device, bool from_cache)
{
   struct pvg_device *dev = device;
   if (from_cache)
      pvg_count(dev, shaders_cached, 1);
   else
      pvg_count(dev, shaders_compiled, 1);
}

void
mtl_device_note_compile(mtl_device *device, uint32_t shaders, uint64_t ns)
{
   struct pvg_device *dev = device;
   pvg_count(dev, shader_ns, ns);
   pvg_scope_event(dev, PVG_E_shaders, PVG_NUMS(shaders, ns));
}

void
mtl_device_note_swapchain_asked(mtl_device *device, uint32_t format,
                                uint32_t color_space, uint32_t usage,
                                uint32_t flags, uint32_t present_mode)
{
   struct pvg_device *dev = device;
   pvg_scope_event(dev, PVG_E_swapchain_asked,
                   PVG_NUMS(format, color_space, usage, flags, present_mode));
}

void
mtl_device_note_swapchain(mtl_device *device, uint32_t width, uint32_t height,
                          uint32_t images, int result)
{
   struct pvg_device *dev = device;
   if (result == 0)
      pvg_count(dev, swapchains, 1);
   pvg_scope_event(dev, PVG_E_swapchain,
                   PVG_NUMS(width, height, images, -(int64_t)result));
}

void
mtl_device_note_present(mtl_device *device, uint32_t images, int result)
{
   struct pvg_device *dev = device;
   /* Suboptimal is positive: the image was shown. */
   if (result >= 0)
      pvg_count(dev, frames, images);
   else
      pvg_scope_event(dev, PVG_E_swapchain_gone, PVG_NUMS(-(int64_t)result));
}

void
mtl_device_note_present_time(mtl_device *device, uint64_t ns, uint32_t with_id)
{
   struct pvg_device *dev = device;
   /* The time itself is counted with the call (mtl_device_note_call). */
   (void)ns;
   if (with_id)
      pvg_count(dev, presents_with_id, with_id);
}

void
mtl_device_note_present_wait(mtl_device *device, uint64_t ns, bool ran_out,
                             uint64_t since_present_ns)
{
   struct pvg_device *dev = device;
   pvg_count(dev, present_waits, 1);
   pvg_count(dev, present_wait_ns, ns);
   pvg_most(dev, present_wait_ns_most, ns);
   if (ran_out)
      pvg_count(dev, present_waits_out, 1);
   if (since_present_ns) {
      pvg_count(dev, present_ids, 1);
      pvg_count(dev, present_id_ns, since_present_ns);
      pvg_most(dev, present_id_ns_most, since_present_ns);
   }
}

static_assert((int)MTL_DEVICE_WAIT_SYNC_FILE == PVG_W_sync_file &&
              (int)MTL_DEVICE_WAIT_FENCES == PVG_W_wait_for_fences &&
              (int)MTL_DEVICE_WAIT_SEMAPHORES == PVG_W_wait_semaphores &&
              (int)MTL_DEVICE_WAIT_ACQUIRE == PVG_W_acquire_image &&
              (int)MTL_DEVICE_WAIT_PRESENT == PVG_W_present &&
              (int)MTL_DEVICE_WAIT_SUBMIT == PVG_W_queue_submit &&
              (int)MTL_DEVICE_WAIT_QUEUE_IDLE == PVG_W_queue_wait_idle &&
              (int)MTL_DEVICE_WAIT_DEVICE_IDLE == PVG_W_device_wait_idle &&
              (int)MTL_DEVICE_WAIT_QUERY_RESULTS == PVG_W_query_results &&
              (int)MTL_DEVICE_WAIT_PRESENT_ID == PVG_W_present_id,
              "the Vulkan part's waits are the scope's kinds");

void
mtl_device_note_vulkan_lost(mtl_device *device, uint32_t what, int error)
{
   struct pvg_device *dev = device;
   pvg_fault(dev, PVG_E_vulkan_lost, PVG_NUMS(what, error),
             "the Vulkan part takes the device for lost: %s",
             what == 1 ? "a submit came after the loss, it is turned away "
                         "and what it would signal is never signalled"
                       : "a wait for a sync file failed");
}

void *
mtl_device_wait_begin(mtl_device *device, enum mtl_device_wait kind,
                      uint64_t number)
{
   return pvg_wait_begin(device, (enum pvg_wait)kind, number);
}

void
mtl_device_wait_end(mtl_device *device, void *wait)
{
   pvg_wait_end(device, wait);
}

void
mtl_device_note_call(mtl_device *device, enum mtl_device_wait kind, uint64_t ns)
{
   struct pvg_device *dev = device;
   if (kind == MTL_DEVICE_WAIT_SUBMIT) {
      pvg_count(dev, queue_submits, 1);
      pvg_count(dev, queue_submit_ns, ns);
      pvg_most(dev, queue_submit_ns_most, ns);
   } else if (kind == MTL_DEVICE_WAIT_PRESENT) {
      pvg_count(dev, presents, 1);
      pvg_count(dev, present_ns, ns);
      pvg_most(dev, present_ns_most, ns);
   }
}

void
mtl_device_note_occlusion_queries(mtl_device *device, uint32_t in_use,
                                  uint32_t limit)
{
   struct pvg_device *dev = device;
   pvg_set(dev, occlusion_queries, in_use);
   pvg_most(dev, occlusion_queries_most, in_use);
   pvg_set(dev, occlusion_queries_limit, limit);
}

void
mtl_device_note_occlusion_full(mtl_device *device, uint32_t asked,
                               uint32_t in_use, uint32_t limit)
{
   struct pvg_device *dev = device;
   pvg_count(dev, occlusion_pools_refused, 1);
   pvg_fault(dev, PVG_E_occlusion_queries_full, PVG_NUMS(asked, in_use, limit),
             "a query pool of %u occlusion queries is refused: %u of the "
             "device's %u are in use (KK_PVG_QUERIES)",
             asked, in_use, limit);
}

/* How long answers of not ready one after another, with none ready between
 * them, are a program that spins: a frame's worth is some milliseconds, and
 * a count says little, a loop with nothing else in it asks twenty million
 * times a second. The clock is read at every 1024th answer. Said once for a
 * device. */
#define PVG_QUERY_SPIN_NS 2000000000ull

void
mtl_device_note_query_results(mtl_device *device, bool wait, bool not_ready,
                              uint32_t pool, uint32_t query, uint32_t type,
                              uint32_t count)
{
   struct pvg_device *dev = device;
   if (wait) {
      pvg_count(dev, query_results_wait, 1);
      return;
   }
   pvg_count(dev, query_results_nowait, 1);
   if (!not_ready) {
      pvg_set(dev, query_not_ready_run, 0);
      pvg_set(dev, query_not_ready_row, 0);
      pvg_set(dev, query_not_ready_ns, 0);
      return;
   }
   pvg_count(dev, query_results_not_ready, 1);
   /* No lock: two threads that ask at once may count short. */
   uint64_t row = 1;
   if (pvg_read(dev, query_not_ready_pool) == pool &&
       pvg_read(dev, query_not_ready_query) == query)
      row = pvg_read(dev, query_not_ready_row) + 1;
   pvg_set(dev, query_not_ready_pool, pool);
   pvg_set(dev, query_not_ready_query, query);
   pvg_set(dev, query_not_ready_type, type);
   pvg_set(dev, query_not_ready_row, row);
   uint64_t run = pvg_read(dev, query_not_ready_run) + 1;
   pvg_set(dev, query_not_ready_run, run);
   pvg_most(dev, query_not_ready_run_most, run);
   if (run == 1) {
      p_atomic_set(&dev->query_run_start, os_time_get_nano());
   } else if (run % 1024 == 0) {
      uint64_t ns = os_time_get_nano() - p_atomic_read(&dev->query_run_start);
      pvg_set(dev, query_not_ready_ns, ns);
      pvg_most(dev, query_not_ready_ns_most, ns);
      if (ns > PVG_QUERY_SPIN_NS && !p_atomic_xchg(&dev->query_spin_said, 1))
         pvg_fault(dev, PVG_E_query_never_ready,
                   PVG_NUMS(pool, query, type, count, run),
                   "query %u of pool %u (type %u, %u queries) and others "
                   "were answered as not ready %llu times in two seconds "
                   "with none ready between: a program that asks so spins",
                   query, pool, type, count, (unsigned long long)run);
   }
}

void
mtl_device_note_query_wait_given_up(mtl_device *device, uint32_t pool,
                                    uint32_t query, uint32_t type,
                                    uint32_t count, uint64_t ns)
{
   struct pvg_device *dev = device;
   pvg_count(dev, query_waits_given_up, 1);
   pvg_fault(dev, PVG_E_query_wait_given_up,
             PVG_NUMS(pool, query, type, count, ns),
             "a wait for query %u of pool %u (type %u, %u queries) was given "
             "up after %llu ms: the Vulkan part takes the device for lost",
             query, pool, type, count, (unsigned long long)(ns / 1000000));
}

void
mtl_device_note_query_reset(mtl_device *device, uint32_t queries)
{
   struct pvg_device *dev = device;
   pvg_count(dev, query_resets, 1);
   pvg_count(dev, query_resets_queries, queries);
}

void
mtl_device_note_event_status(mtl_device *device, bool set)
{
   struct pvg_device *dev = device;
   pvg_count(dev, event_status_asked, 1);
   uint64_t run = set ? 0 : pvg_read(dev, event_status_unset_run) + 1;
   pvg_set(dev, event_status_unset_run, run);
   pvg_most(dev, event_status_unset_run_most, run);
}

void
mtl_device_note_timeline_value(mtl_device *device, uint64_t value)
{
   struct pvg_device *dev = device;
   pvg_count(dev, timeline_values_asked, 1);
   uint64_t run = p_atomic_xchg(&dev->timeline_value_last, value) == value
                     ? pvg_read(dev, timeline_values_same_run) + 1
                     : 0;
   pvg_set(dev, timeline_values_same_run, run);
   pvg_most(dev, timeline_values_same_run_most, run);
}

static void
say_stats_shaders(struct pvg_device *dev)
{
   fprintf(stderr,
           "kk-pvg: stats: shaders: %u compiled, %u taken from the cache, "
           "in %llu ms; %u functions handed to the device, %u pipelines "
           "made with code in %llu ms\n",
           (unsigned)pvg_read(dev, shaders_compiled),
           (unsigned)pvg_read(dev, shaders_cached),
           (unsigned long long)(pvg_read(dev, shader_ns) / 1000000),
           (unsigned)pvg_read(dev, functions),
           (unsigned)pvg_read(dev, pipelines),
           (unsigned long long)(pvg_read(dev, pipeline_ns) / 1000000));
}

static void
say_stats_at_exit(void)
{
   for (unsigned i = 0; i < ARRAY_SIZE(stats_devices); i++) {
      if (stats_devices[i]) {
         say_stats(stats_devices[i]);
         say_stats_shaders(stats_devices[i]);
      }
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
   /* Its thread first: what is destroyed from here on is told to the
    * kernel at once, after what the thread had left. */
   if (dev->has_reaper) {
      mtx_lock(&dev->reap_lock);
      dev->reap_stop = true;
      cnd_broadcast(&dev->reap_changed);
      mtx_unlock(&dev->reap_lock);
      thrd_join(dev->reap_thread, NULL);
      dev->has_reaper = false;
   }
   mtl_release(dev->pieces_target);
   mtl_release(dev->stand_in);
   mtl_release(dev->scratch);
   mtl_release(dev->zeroes);
   if (dev->own_cpu)
      munmap(dev->own_cpu, dev->own_size);
   if (dev->own_handle) {
      struct drm_gem_close close_bo = {.handle = dev->own_handle};
      pvg_ioctl(dev->fd, DRM_IOCTL_GEM_CLOSE, &close_bo);
   }
   util_dynarray_foreach(&dev->depth_stencils, struct pvg_depth_stencil *, s)
      mtl_release(*s);
   pvg_command_pool_fini(dev);
   /* What was let go and not yet told: the file's end would take it too. */
   if (dev->scope.counts && pvg_read(dev, ids_dead))
      pvg_device_reap(dev);
   util_dynarray_fini(&dev->dead);
   /* Nothing counts from here on: the lines, then the scope's end. A device
    * that could not be set up may have no counters. */
   if (dev->stats) {
      if (dev->scope.counts) {
         say_stats(dev);
         say_stats_shaders(dev);
      }
      keep_for_stats(dev, false);
   }
   pvg_scope_fini(dev);
   util_dynarray_fini(&dev->depth_stencils);
   util_dynarray_fini(&dev->slabs);
   util_dynarray_fini(&dev->heaps);
   util_dynarray_fini(&dev->textures);
   util_dynarray_fini(&dev->surface_views);
   free(dev->ids);
   free(dev->id_gen);
   free(dev->id_kind);
   if (dev->last_fence >= 0)
      close(dev->last_fence);
   if (dev->fence_in >= 0)
      close(dev->fence_in);
   simple_mtx_destroy(&dev->slab_lock);
   simple_mtx_destroy(&dev->submit_lock);
   cnd_destroy(&dev->reap_changed);
   mtx_destroy(&dev->reap_lock);
   pvg_fair_lock_destroy(&dev->view_lock);
   pvg_fair_lock_destroy(&dev->place_lock);
   simple_mtx_destroy(&dev->command_pool_lock);
   simple_mtx_destroy(&dev->lock);
   /* Closing the file deletes the task and all it held. */
   close(dev->fd);
}

mtl_device *
mtl_device_create(void)
{
   pvg_debug = getenv("KK_PVG_DEBUG") != NULL;

   int fd = open_pvg();
   if (fd < 0) {
      pvg_log("no pvg render node\n");
      return NULL;
   }

   struct pvg_device *dev =
      pvg_object_new(sizeof(*dev), PVG_TYPE_DEVICE, device_destroy);
   if (dev == NULL) {
      close(fd);
      return NULL;
   }
   dev->fd = fd;
   dev->stats = getenv("KK_PVG_STATS") != NULL;
   if (dev->stats)
      keep_for_stats(dev, true);
   dev->last_fence = -1;
   dev->fence_in = -1;
   simple_mtx_init(&dev->lock, mtx_plain);
   simple_mtx_init(&dev->submit_lock, mtx_plain);
   mtx_init(&dev->reap_lock, mtx_plain);
   cnd_init(&dev->reap_changed);
   util_dynarray_init(&dev->dead, NULL);
   pvg_fair_lock_init(&dev->view_lock);
   pvg_fair_lock_init(&dev->place_lock);
   simple_mtx_init(&dev->command_pool_lock, mtx_plain);
   util_dynarray_init(&dev->command_pool, NULL);
   simple_mtx_init(&dev->slab_lock, mtx_plain);
   util_dynarray_init(&dev->slabs, NULL);
   util_dynarray_init(&dev->heaps, NULL);
   util_dynarray_init(&dev->textures, NULL);
   util_dynarray_init(&dev->surface_views, NULL);
   util_dynarray_init(&dev->depth_stencils, NULL);
   dev->uapi_version = get_param(fd, PVG_PARAM_UAPI_VERSION);
   dev->surface_texture_width = (get_param(fd, PVG_PARAM_FEATURES) &
                                 PVG_FEATURE_SURFACE_TEXTURE_WIDTH) != 0;
   dev->max_objects = get_param(fd, PVG_PARAM_MAX_OBJECTS);
   dev->max_resources = get_param(fd, PVG_PARAM_MAX_RESOURCES);
   /* A kernel driver that takes a list of some thousand says so here, and
    * one of before says 256. KK_PVG_LISTS=0 holds a submit to that 256 on
    * either: a segment that would name more fails, as it did. */
   const char *lists = getenv("KK_PVG_LISTS");
   if (lists && strcmp(lists, "0") == 0)
      dev->max_resources = MIN2(dev->max_resources, PVG_LIST_SHORT);
   dev->max_buffers = get_param(fd, PVG_PARAM_MAX_BUFFERS);
   dev->task_bytes = get_param(fd, PVG_PARAM_TASK_BYTES);
   dev->max_bo_bytes =
      dev->uapi_version >= 3 ? PVG_BO_MOST_V3 : PVG_BO_MOST_V2;
   dev->max_samplers = CLAMP(dev->max_objects / 4, PVG_HOST_SAMPLERS,
                             PVG_HOST_SAMPLERS_MOST);
   /* A submit that does not wait needs version 2 and a ring of the task's
    * own; on the first ring QUEUE waits as SUBMIT does. KK_PVG_SUBMIT=1
    * keeps version 1's submit. */
   dev->queued = dev->uapi_version >= 2 && !getenv("KK_PVG_SUBMIT") &&
                 get_param(fd, PVG_PARAM_OWN_RING) == 1;
   /* A destroyed object's number is told to the kernel by the queue's
    * thread; KK_PVG_DESTROY_LATE=0: by the caller, as before. */
   const char *destroy_late_env = getenv("KK_PVG_DESTROY_LATE");
   dev->destroy_late_on =
      dev->queued && !(destroy_late_env && strcmp(destroy_late_env, "0") == 0);
   /* Version 3 takes a sync_file going in; KK_PVG_FENCE_IN=0 keeps the
    * wait on the CPU before the submit. */
   const char *fence_in = getenv("KK_PVG_FENCE_IN");
   dev->fence_in_ok = dev->queued && dev->uapi_version >= 3 &&
                      !(fence_in && strcmp(fence_in, "0") == 0);
   pvg_log("interface %u, %u objects, %u resources, %u buffers a submit, "
           "%llu bytes, %s\n",
           dev->uapi_version, dev->max_objects, dev->max_resources,
           dev->max_buffers, (unsigned long long)dev->task_bytes,
           dev->queued ? "QUEUE and WAIT" : "SUBMIT");
   if (dev->uapi_version < 1 || dev->max_objects < 2 ||
       dev->max_buffers < 2 || dev->task_bytes == 0)
      goto fail;

   /* The limits are the first thing the scope's file says, and nothing is
    * counted before the scope is there. A file that is no pvg device's
    * leaves none. */
   pvg_scope_init(dev);
   if (dev->scope.counts == NULL)
      goto fail;

   /* KK_PVG_REACH=all: every segment names all the device has. So it does
    * when the task has more object numbers than a command buffer has bits. */
   /* KK_PVG_SLAB=0: no heap is a piece of a slab. */
   const char *slab = getenv("KK_PVG_SLAB");
   dev->slabs_on = !(slab && strcmp(slab, "0") == 0);

   /* KK_PVG_BC=0: no BC format, as before. */
   const char *command_pool = getenv("KK_PVG_COMMAND_POOL");
   dev->command_pool_on = !(command_pool && strcmp(command_pool, "0") == 0);
   const char *command_keep = getenv("KK_PVG_COMMAND_KEEP");
   dev->command_keep = command_keep && strcmp(command_keep, "1") == 0;
   const char *view_whole = getenv("KK_PVG_VIEW_WHOLE");
   dev->view_whole_on = !(view_whole && strcmp(view_whole, "0") == 0);
   /* KK_PVG_VIEW_LATE=0: a view has its object when it is made. */
   const char *view_late = getenv("KK_PVG_VIEW_LATE");
   dev->view_late_on = !(view_late && strcmp(view_late, "0") == 0);
   /* KK_PVG_FUNCTIONS_GO=1: a try, see pvg_private.h. */
   const char *functions_go = getenv("KK_PVG_FUNCTIONS_GO");
   dev->functions_go = functions_go && strcmp(functions_go, "1") == 0;
   const char *bc = getenv("KK_PVG_BC");
   dev->bc_on = !(bc && strcmp(bc, "0") == 0);
   /* KK_PVG_BC3D=0: no BC texture in 3D, as before. */
   const char *bc3d = getenv("KK_PVG_BC3D");
   dev->bc_3d_on = dev->bc_on && !(bc3d && strcmp(bc3d, "0") == 0);
   /* KK_PVG_MSAA2=0: no texture of two samples, as before. */
   const char *msaa2 = getenv("KK_PVG_MSAA2");
   dev->msaa2_on = !(msaa2 && strcmp(msaa2, "0") == 0);

   /* KK_PVG_TEXTURE_PAGES=1: memory without pages for textures. */
   const char *texture_pages = getenv("KK_PVG_TEXTURE_PAGES");
   dev->texture_pages_on = texture_pages && strcmp(texture_pages, "1") == 0;

   const char *reach = getenv("KK_PVG_REACH");
   dev->reach_all = (reach && strcmp(reach, "all") == 0) ||
                    dev->max_objects > 32 * MTL_REACH_WORDS;

   dev->ids = calloc(DIV_ROUND_UP(dev->max_objects, 32), sizeof(uint32_t));
   dev->id_gen = calloc(dev->max_objects, sizeof(uint32_t));
   dev->id_kind = calloc(dev->max_objects, sizeof(uint8_t));
   if (dev->ids == NULL || dev->id_gen == NULL || dev->id_kind == NULL)
      goto fail;

   /* The bridge's own memory, for the commands it sends of its own. */
   struct drm_pvg_bo_create bo = {.size = PVG_WIRE_PAGE};
   if (pvg_ioctl(fd, DRM_IOCTL_PVG_BO_CREATE, &bo))
      goto fail;
   dev->own_handle = bo.handle;
   dev->own_size = bo.size;
   dev->own_cpu =
      mmap(NULL, bo.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, bo.offset);
   if (dev->own_cpu == MAP_FAILED) {
      dev->own_cpu = NULL;
      goto fail;
   }
   pvg_stats_bo(dev, bo.size);

   /* The page that placing submits write. */
   dev->scratch = pvg_heap_new_alone(dev, PVG_WIRE_PAGE);
   if (dev->scratch == NULL)
      goto fail;
   uint64_t word;
   if (pvg_device_place(dev, NULL, 0, NULL, 0, NULL, 0, &word))
      goto fail;
   /* The scratch page is listed in that submit too. */
   struct drm_pvg_object_placement placement = {.id = dev->scratch->id};
   if (pvg_ioctl(fd, DRM_IOCTL_PVG_OBJECT_PLACEMENT, &placement) == 0)
      dev->scratch->gpu = placement.words[0];
   pvg_log("the scratch page is at %#llx\n",
           (unsigned long long)dev->scratch->gpu);

   if (dev->destroy_late_on &&
       thrd_create(&dev->reap_thread, reaper_thread, dev) == thrd_success)
      dev->has_reaper = true;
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
    * on the Mac (tools/pvg-wire's README, ms-draw); two were held by this
    * driver's own draw and resolve against lavapipe's (KK_PVG_MSAA2=0: not
    * told); eight were not sent. */
   struct pvg_device *pdev = dev;
   return sample_count == 1 || sample_count == 4 ||
          (sample_count == 2 && pdev->msaa2_on);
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
   /* What one allocation and one buffer can be: a heap alone is one buffer
    * object. The task's size was told before, and an allocation between the
    * two was refused by the kernel driver with no word to the program
    * beforehand. */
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
mtl_device_current_allocated_size(mtl_device *dev)
{
   struct pvg_device *pdev = dev;
   return pvg_read(pdev, bo_bytes);
}

bool
mtl_device_has_pageless_heaps(mtl_device *dev)
{
   struct pvg_device *pdev = dev;
   return pdev->texture_pages_on;
}

uint64_t
mtl_device_pageless_allocated_size(mtl_device *dev)
{
   struct pvg_device *pdev = dev;
   return pvg_read(pdev, pageless_bytes);
}

uint32_t
mtl_device_max_argument_buffer_sampler_count(mtl_device *dev)
{
   return ((struct pvg_device *)dev)->max_samplers;
}

bool
mtl_device_supports_bc_texture_compression(mtl_device *dev)
{
   /* Metal on a Mac has every BC format, and the wire carries a compressed
    * texture as kind 2 with its block in the description (mtl_heap.c).
    * KK_PVG_BC=0: none is offered. */
   struct pvg_device *pdev = dev;
   return pdev->bc_on;
}

bool
mtl_device_supports_bc_3d(mtl_device *dev)
{
   /* A 3D texture of a BC format: its depth planes lie in each level one
    * after the other, each of rows of blocks (wire/pvg_wire.c).
    * KK_PVG_BC3D=0: none is made or offered. */
   struct pvg_device *pdev = dev;
   return pdev->bc_3d_on;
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
   pvg_fault(device, PVG_E_buffer_no_copy, PVG_NUMS(size_B),
             "memory of the program's own can't be a buffer yet");
   return NULL;
}
