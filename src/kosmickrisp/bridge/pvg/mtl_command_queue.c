/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * mtl_command_queue.h, mtl_command_buffer.h, mtl_residency_set.h,
 * mtl_argument_table.h and mtl_sync.h.
 *
 * The queue is the task's ring. A command buffer is a list of segments in
 * one buffer object; its commit is ring command 67 with every heap and
 * texture of the device in the resource list, at most 16 segments a submit,
 * so a longer one goes as several submits in order. On version 1 of the
 * interface a submit returns when the GPU is done, and the feedback handlers
 * are called then. The events a queue signals and waits for are a timeline
 * in the guest, since the host has no shared events to offer.
 */

#include "kosmickrisp/bridge/mtl_argument_table.h"
#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/mtl_command_buffer.h"
#include "kosmickrisp/bridge/mtl_command_queue.h"
#include "kosmickrisp/bridge/mtl_residency_set.h"
#include "kosmickrisp/bridge/mtl_sync.h"

#include "pvg_private.h"
#include "pvg_render.h"

#include "c11/threads.h"
#include "util/os_time.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

/* Memory of each command buffer for its segments. */
#define PVG_COMMAND_BYTES (256u * 1024u)

/* The allocator is the command buffer's own memory. */
mtl_command_allocator *
mtl_new_command_allocator(mtl_device *device)
{
   return pvg_object_new(sizeof(struct pvg_object), PVG_TYPE_COMMAND_ALLOCATOR,
                         NULL);
}

void
mtl_command_allocator_reset(mtl_command_allocator *allocator)
{
}

static void
command_buffer_destroy(struct pvg_object *object)
{
   struct pvg_command_buffer *cmd = (struct pvg_command_buffer *)object;
   if (cmd->cpu)
      munmap(cmd->cpu, cmd->size);
   if (cmd->handle) {
      struct drm_gem_close close_bo = {.handle = cmd->handle};
      pvg_ioctl(cmd->dev->fd, DRM_IOCTL_GEM_CLOSE, &close_bo);
      cmd->dev->allocated -= cmd->size;
   }
   util_dynarray_fini(&cmd->written);
}

mtl_command_buffer *
mtl_new_command_buffer(mtl_device *device)
{
   struct pvg_device *dev = device;
   struct pvg_command_buffer *cmd = pvg_object_new(
      sizeof(*cmd), PVG_TYPE_COMMAND_BUFFER, command_buffer_destroy);
   if (cmd == NULL)
      return NULL;
   cmd->dev = dev;
   util_dynarray_init(&cmd->written, NULL);

   struct drm_pvg_bo_create bo = {.size = PVG_COMMAND_BYTES};
   if (pvg_ioctl(dev->fd, DRM_IOCTL_PVG_BO_CREATE, &bo)) {
      mtl_release(cmd);
      return NULL;
   }
   cmd->handle = bo.handle;
   cmd->size = bo.size;
   dev->allocated += bo.size;
   cmd->cpu =
      mmap(NULL, bo.size, PROT_READ | PROT_WRITE, MAP_SHARED, dev->fd, bo.offset);
   if (cmd->cpu == MAP_FAILED) {
      cmd->cpu = NULL;
      mtl_release(cmd);
      return NULL;
   }
   pvg_wire_init(&cmd->wire, cmd->cpu, cmd->size);
   return cmd;
}

void
mtl_begin_command_buffer(mtl_command_buffer *command_buffer,
                         mtl_command_allocator *allocator)
{
   struct pvg_command_buffer *cmd = command_buffer;
   pvg_wire_init(&cmd->wire, cmd->cpu, cmd->size);
   cmd->segment_count = 0;
   cmd->failed = false;
   util_dynarray_clear(&cmd->written);
}

void
mtl_end_command_buffer(mtl_command_buffer *command_buffer)
{
}

/* An encoder opens a segment with one of the library's begin calls and then
 * says so here; its end is recorded as a command buffer of the submit. */
void
pvg_command_buffer_segment_begin(struct pvg_command_buffer *cmd)
{
}

void
pvg_command_buffer_segment_end(struct pvg_command_buffer *cmd)
{
   size_t length = pvg_wire_end(&cmd->wire);
   if (length == 0 || cmd->wire.failed) {
      pvg_warn_once("a command buffer is longer than its memory");
      cmd->failed = true;
      return;
   }
   if (cmd->segment_count == PVG_MOST_SEGMENTS) {
      pvg_warn_once("a command buffer has more than %u segments",
                    PVG_MOST_SEGMENTS);
      cmd->failed = true;
      return;
   }
   cmd->segments[cmd->segment_count++] = (struct pvg_segment){
      .handle = cmd->handle,
      .offset = cmd->wire.segment,
      .size = length,
   };
}

void
pvg_command_buffer_written(struct pvg_command_buffer *cmd, uint32_t id)
{
   util_dynarray_foreach(&cmd->written, uint32_t, w) {
      if (*w == id)
         return;
   }
   util_dynarray_append(&cmd->written, id);
}

void
mtl_command_resolve_counter_heap(mtl_command_buffer *command_buffer,
                                 mtl_counter_heap *heap, uint32_t first_index,
                                 uint32_t count, uint64_t dst_addr)
{
   /* No counterpart: timestamps. */
}

void
mtl_command_buffer_set_label(mtl_command_buffer *cb, const char *label)
{
}

void
mtl_command_buffer_push_debug_group(mtl_command_buffer *command_buffer,
                                    const char *label)
{
}

void
mtl_command_buffer_pop_debug_group(mtl_command_buffer *command_buffer)
{
}

/* Commit options: the stamp is the feedback. */

#define PVG_MOST_HANDLERS 4

struct pvg_commit_options {
   struct pvg_object base;
   uint32_t count;
   mtl_feedback_handler_callback callbacks[PVG_MOST_HANDLERS];
   void *data[PVG_MOST_HANDLERS];
};

mtl_commit_options *
mtl_new_commit_options(void)
{
   return pvg_object_new(sizeof(struct pvg_commit_options),
                         PVG_TYPE_COMMIT_OPTIONS, NULL);
}

void
mtl_commit_options_add_feedback_handler(mtl_commit_options *options,
                                        mtl_feedback_handler_callback callback,
                                        void *data)
{
   struct pvg_commit_options *o = options;
   if (o->count < PVG_MOST_HANDLERS) {
      o->callbacks[o->count] = callback;
      o->data[o->count] = data;
      o->count++;
   }
}

/* The queue */

struct pvg_queue {
   struct pvg_object base;
   struct pvg_device *dev;
   mtx_t lock;
};

static void
queue_destroy(struct pvg_object *object)
{
   struct pvg_queue *queue = (struct pvg_queue *)object;
   mtx_destroy(&queue->lock);
   mtl_release(queue->dev);
}

mtl_command_queue *
mtl_new_command_queue(mtl_device *device)
{
   /* Falls away: the task's ring is the queue. */
   struct pvg_queue *queue =
      pvg_object_new(sizeof(*queue), PVG_TYPE_QUEUE, queue_destroy);
   if (queue == NULL)
      return NULL;
   queue->dev = mtl_retain(device);
   mtx_init(&queue->lock, mtx_plain);
   return queue;
}

void
mtl_command_queue_add_residency_set(mtl_command_queue *cmd_queue,
                                    mtl_residency_set *set)
{
   /* Every heap and texture of the device is listed in each submit. */
}

void
mtl_command_queue_remove_residency_set(mtl_command_queue *cmd_queue,
                                       mtl_residency_set *set)
{
}

/* The resources of a submit: every heap of the device, as written, since a
 * shader reaches them by address, and every texture, as written where the
 * command buffer writes it. Views and states stay out. */
static uint32_t
list_resources(struct pvg_device *dev, struct pvg_command_buffer *cmd,
               struct drm_pvg_resource *list, uint32_t most)
{
   uint32_t count = 0;
   simple_mtx_lock(&dev->lock);
   util_dynarray_foreach(&dev->heaps, struct pvg_heap *, heap) {
      if (count < most)
         list[count++] = (struct drm_pvg_resource){
            .id = (*heap)->id,
            .flags = PVG_RESOURCE_WRITTEN,
         };
   }
   util_dynarray_foreach(&dev->textures, struct pvg_texture *, texture) {
      bool written = false;
      util_dynarray_foreach(&cmd->written, uint32_t, w)
         written |= *w == (*texture)->id;
      if (count < most)
         list[count++] = (struct drm_pvg_resource){
            .id = (*texture)->id,
            .flags = written ? PVG_RESOURCE_WRITTEN : 0,
         };
   }
   uint32_t wanted = util_dynarray_num_elements(&dev->heaps, struct pvg_heap *) +
                     util_dynarray_num_elements(&dev->textures,
                                                struct pvg_texture *);
   simple_mtx_unlock(&dev->lock);
   if (wanted > most)
      pvg_warn_once("a submit can name %u resources, and the device has %u",
                    most, wanted);
   return count;
}

void
mtl_command_queue_commit(mtl_command_queue *queue,
                         mtl_command_buffer **command_buffers, uint32_t count,
                         mtl_commit_options *options)
{
   struct pvg_queue *q = queue;
   struct pvg_device *dev = q->dev;
   struct pvg_commit_options *o = options;
   struct drm_pvg_resource *list =
      malloc(sizeof(*list) * MAX2(dev->max_resources, 1));
   const char *message = NULL;
   enum mtl_command_queue_error error = MTL_COMMAND_QUEUE_ERROR_NONE;

   mtx_lock(&q->lock);
   for (uint32_t c = 0; c < count && list; c++) {
      struct pvg_command_buffer *cmd = command_buffers[c];
      if (cmd->failed) {
         error = MTL_COMMAND_QUEUE_ERROR_INTERNAL;
         message = "the bridge could not write a command";
         continue;
      }
      uint32_t resources = list_resources(dev, cmd, list, dev->max_resources);
      uint32_t per_submit = MIN2(dev->max_buffers, 16);
      for (uint32_t s = 0; s < cmd->segment_count; s += per_submit) {
         uint32_t n = MIN2(per_submit, cmd->segment_count - s);
         int ret = pvg_device_submit(dev, list, resources, &cmd->segments[s], n,
                                     NULL);
         if (ret) {
            error = ret == -EIO ? MTL_COMMAND_QUEUE_ERROR_INTERNAL
                                : MTL_COMMAND_QUEUE_ERROR_NOT_PERMITTED;
            message = ret == -EIO ? "the device refused a command buffer"
                                  : strerror(-ret);
         }
      }
   }
   mtx_unlock(&q->lock);
   if (list == NULL) {
      error = MTL_COMMAND_QUEUE_ERROR_OUT_OF_MEMORY;
      message = "no memory for the resource list";
   }
   free(list);

   /* Version 1: the GPU is done now. */
   if (o) {
      for (uint32_t i = 0; i < o->count; i++) {
         struct mtl_feedback_data data = {
            .user_data = o->data[i],
            .error_message = message,
            .error = error,
         };
         o->callbacks[i](&data);
      }
   }
}

void
mtl_command_queue_wait_for_drawable(mtl_command_queue *queue, void *drawable)
{
   /* Replaced: the guest presents through its own kernel driver. */
}

void
mtl_command_queue_signal_drawable(mtl_command_queue *queue, void *drawable)
{
}

/* Events: a timeline in the guest. Every submit before a signal is done when
 * the signal is reached, on version 1 of the interface. */

struct pvg_event {
   struct pvg_object base;
   mtx_t lock;
   cnd_t changed;
   uint64_t value;
};

static void
event_destroy(struct pvg_object *object)
{
   struct pvg_event *event = (struct pvg_event *)object;
   cnd_destroy(&event->changed);
   mtx_destroy(&event->lock);
}

static struct pvg_event *
new_event(void)
{
   struct pvg_event *event =
      pvg_object_new(sizeof(*event), PVG_TYPE_EVENT, event_destroy);
   if (event) {
      mtx_init(&event->lock, mtx_plain);
      cnd_init(&event->changed);
   }
   return event;
}

static void
event_signal(struct pvg_event *event, uint64_t value)
{
   mtx_lock(&event->lock);
   if (value > event->value)
      event->value = value;
   cnd_broadcast(&event->changed);
   mtx_unlock(&event->lock);
}

/* Waits until the value is there; false when the time ran out. */
static bool
event_wait(struct pvg_event *event, uint64_t value, uint64_t timeout_ms)
{
   int64_t until = os_time_get_nano() + (int64_t)MIN2(timeout_ms, INT64_MAX / 2000000) * 1000000;
   bool reached = true;
   mtx_lock(&event->lock);
   while (event->value < value) {
      struct timespec ts = {
         .tv_sec = until / 1000000000,
         .tv_nsec = until % 1000000000,
      };
      if (timeout_ms == UINT64_MAX)
         cnd_wait(&event->changed, &event->lock);
      else if (cnd_timedwait(&event->changed, &event->lock, &ts) ==
               thrd_timedout) {
         reached = event->value >= value;
         break;
      }
   }
   mtx_unlock(&event->lock);
   return reached;
}

void
mtl_signal_event(mtl_command_queue *queue, mtl_event *event, uint64_t value)
{
   event_signal(event, value);
}

void
mtl_wait_for_event(mtl_command_queue *queue, mtl_event *event, uint64_t value)
{
   /* A queue that waits: the next submit is sent after the value is there. */
   event_wait(event, value, UINT64_MAX);
}

mtl_fence *
mtl_new_fence(mtl_device *device)
{
   /* Unused by the driver. */
   return pvg_object_new(sizeof(struct pvg_object), PVG_TYPE_FENCE, NULL);
}

mtl_event *
mtl_new_event(mtl_device *device)
{
   return new_event();
}

mtl_shared_event *
mtl_new_shared_event(mtl_device *device)
{
   return new_event();
}

int
mtl_shared_event_wait_until_signaled_value(mtl_shared_event *event_handle,
                                           uint64_t value, uint64_t timeout_ms)
{
   /* 0 for a time-out, as Metal's waitUntilSignaledValue answers NO. */
   return event_wait(event_handle, value, timeout_ms) ? 1 : 0;
}

uint64_t
mtl_shared_event_get_signaled_value(mtl_shared_event *event_handle)
{
   struct pvg_event *event = event_handle;
   mtx_lock(&event->lock);
   uint64_t value = event->value;
   mtx_unlock(&event->lock);
   return value;
}

void
mtl_shared_event_set_signaled_value(mtl_shared_event *event_handle,
                                    uint64_t value)
{
   struct pvg_event *event = event_handle;
   mtx_lock(&event->lock);
   event->value = value;
   cnd_broadcast(&event->changed);
   mtx_unlock(&event->lock);
}

/* Residency sets: every heap and texture is in each submit and in each
 * segment's useResource, so a set is only counted. */
mtl_residency_set *
mtl_new_residency_set(mtl_device *device)
{
   return pvg_object_new(sizeof(struct pvg_object), PVG_TYPE_RESIDENCY_SET,
                         NULL);
}

void
mtl_residency_set_add_allocation(mtl_residency_set *residency_set,
                                 mtl_allocation *allocation)
{
}

void
mtl_residency_set_remove_allocation(mtl_residency_set *residency_set,
                                    mtl_allocation *allocation)
{
}

void
mtl_residency_set_commit(mtl_residency_set *residency_set)
{
}

void
mtl_residency_set_request_residency(mtl_residency_set *residency_set)
{
}

void
mtl_residency_set_end_residency(mtl_residency_set *residency_set)
{
}

/* Argument tables: the bridge's own array. The encoder turns an address
 * into a buffer and an offset at an index when it draws. */
mtl_argument_table_descriptor *
mtl_new_argument_table_descriptor(void)
{
   struct pvg_argument_table *desc = pvg_object_new(
      sizeof(*desc), PVG_TYPE_ARGUMENT_TABLE_DESCRIPTOR, NULL);
   return desc;
}

void
mtl_set_max_buffer_binding_count(mtl_argument_table_descriptor *descriptor,
                                 uint32_t count)
{
   ((struct pvg_argument_table *)descriptor)->count =
      MIN2(count, PVG_TABLE_BINDINGS);
}

mtl_argument_table *
mtl_new_argument_table(mtl_device *dev,
                       mtl_argument_table_descriptor *descriptor)
{
   struct pvg_argument_table *table =
      pvg_object_new(sizeof(*table), PVG_TYPE_ARGUMENT_TABLE, NULL);
   if (table) {
      table->dev = dev;
      table->count = ((struct pvg_argument_table *)descriptor)->count;
   }
   return table;
}

void
mtl_set_address(mtl_argument_table *table, uint64_t address, uint32_t binding)
{
   struct pvg_argument_table *t = table;
   if (binding < PVG_TABLE_BINDINGS)
      t->addresses[binding] = address;
}
