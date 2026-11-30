/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * mtl_command_queue.h, mtl_command_buffer.h, mtl_residency_set.h,
 * mtl_argument_table.h and mtl_sync.h.
 *
 * The queue is the task's ring. A command buffer is a list of segments in
 * buffer objects of its own; its commit is ring command 67 with what its
 * segments name in the resource list, at most 16 segments a submit, so a
 * longer one goes as several submits in order. On version 1 of the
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
#include "util/list.h"
#include "util/os_time.h"
#include "util/u_atomic.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

/* The longest segment the bridge writes. KK_PVG_SEGMENT_BYTES=N sets
 * another, for a probe of what the helper takes. */
static size_t
segment_most(void)
{
   static size_t most;
   if (most == 0) {
      const char *value = getenv("KK_PVG_SEGMENT_BYTES");
      size_t n = value ? strtoull(value, NULL, 0) : 0;
      most = n >= 4096 && n <= PVG_COMMAND_BYTES ? n : PVG_SEGMENT_BYTES;
   }
   return most;
}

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
   util_dynarray_foreach(&cmd->chunks, struct pvg_command_chunk, chunk) {
      munmap(chunk->cpu, chunk->size);
      struct drm_gem_close close_bo = {.handle = chunk->handle};
      pvg_ioctl(cmd->dev->fd, DRM_IOCTL_GEM_CLOSE, &close_bo);
      pvg_stats_bo(cmd->dev, -(int64_t)chunk->size);
   }
   util_dynarray_fini(&cmd->chunks);
   mtl_release(cmd->args);
   util_dynarray_fini(&cmd->segments);
   util_dynarray_fini(&cmd->uses);
   util_dynarray_fini(&cmd->stamps);
   util_dynarray_fini(&cmd->written);
   pvg_command_buffer_release_held(cmd);
   util_dynarray_fini(&cmd->held);
}

/* One more buffer object for a command buffer's segments. */
static bool
add_chunk(struct pvg_command_buffer *cmd)
{
   struct pvg_device *dev = cmd->dev;
   struct drm_pvg_bo_create bo = {.size = PVG_COMMAND_BYTES};
   int ret = pvg_ioctl(dev->fd, DRM_IOCTL_PVG_BO_CREATE, &bo);
   if (ret) {
      pvg_count(dev, bo_refused, 1);
      pvg_scope_event(dev, PVG_E_bo_refused, PVG_NUMS(bo.size, -ret, 4));
      return false;
   }
   void *cpu =
      mmap(NULL, bo.size, PROT_READ | PROT_WRITE, MAP_SHARED, dev->fd, bo.offset);
   if (cpu == MAP_FAILED) {
      struct drm_gem_close close_bo = {.handle = bo.handle};
      pvg_ioctl(dev->fd, DRM_IOCTL_GEM_CLOSE, &close_bo);
      return false;
   }
   util_dynarray_append(&cmd->chunks, ((struct pvg_command_chunk){
                                         .handle = bo.handle,
                                         .cpu = cpu,
                                         .size = bo.size,
                                      }));
   pvg_stats_bo(dev, bo.size);
   return true;
}

static struct pvg_command_chunk *
chunk_at(struct pvg_command_buffer *cmd, uint32_t i)
{
   return util_dynarray_element(&cmd->chunks, struct pvg_command_chunk, i);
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
   util_dynarray_init(&cmd->chunks, NULL);
   util_dynarray_init(&cmd->segments, NULL);
   util_dynarray_init(&cmd->uses, NULL);
   util_dynarray_init(&cmd->stamps, NULL);
   util_dynarray_init(&cmd->written, NULL);
   util_dynarray_init(&cmd->held, NULL);
   if (!add_chunk(cmd)) {
      mtl_release(cmd);
      return NULL;
   }
   struct pvg_command_chunk *chunk = chunk_at(cmd, 0);
   pvg_wire_init(&cmd->wire, chunk->cpu, chunk->size);
   return cmd;
}

void
mtl_begin_command_buffer(mtl_command_buffer *command_buffer,
                         mtl_command_allocator *allocator)
{
   struct pvg_command_buffer *cmd = command_buffer;
   /* The host reads the segments when it runs them: they are written again
    * only once the last submit of them is done. */
   pvg_device_wait(cmd->dev, cmd->last_stamp);
   cmd->chunk = 0;
   struct pvg_command_chunk *chunk = chunk_at(cmd, 0);
   pvg_wire_init(&cmd->wire, chunk->cpu, chunk->size);
   util_dynarray_clear(&cmd->segments);
   util_dynarray_clear(&cmd->uses);
   util_dynarray_clear(&cmd->stamps);
   cmd->open_uses = 0;
   cmd->args_used = 0;
   cmd->failed = false;
   memset(cmd->reach, 0, sizeof(cmd->reach));
   memset(cmd->reach_pass, 0, sizeof(cmd->reach_pass));
   cmd->reach_whole = 0;
   cmd->reach_serial++;
   util_dynarray_clear(&cmd->written);
   pvg_command_buffer_release_held(cmd);
}

void
mtl_end_command_buffer(mtl_command_buffer *command_buffer)
{
}

size_t
pvg_command_buffer_room(struct pvg_command_buffer *cmd)
{
   struct pvg_wire *wire = &cmd->wire;
   size_t start = wire->open ? wire->segment : wire->used;
   size_t end = MIN2(wire->size, start + segment_most());
   return wire->failed || end <= wire->used ? 0 : end - wire->used;
}

size_t
pvg_command_buffer_fresh_room(void)
{
   return MIN2(PVG_COMMAND_BYTES, segment_most());
}

bool
pvg_command_buffer_make_room(struct pvg_command_buffer *cmd, size_t bytes)
{
   if (cmd->wire.open || cmd->failed)
      return !cmd->failed;
   if (pvg_command_buffer_room(cmd) >= bytes)
      return true;
   /* The next buffer object, which is empty. */
   if (cmd->chunk + 1 ==
          util_dynarray_num_elements(&cmd->chunks, struct pvg_command_chunk) &&
       !add_chunk(cmd)) {
      pvg_fault(cmd->dev, PVG_E_segments_no_memory, PVG_NUMS(bytes),
                "no memory for a command buffer's next segments");
      cmd->failed = true;
      return false;
   }
   cmd->chunk++;
   struct pvg_command_chunk *chunk = chunk_at(cmd, cmd->chunk);
   pvg_wire_init(&cmd->wire, chunk->cpu, chunk->size);
   pvg_log("a command buffer goes on in buffer object %u, its %u.\n",
           chunk->handle, cmd->chunk + 1);
   return true;
}

void
pvg_command_buffer_use(struct pvg_command_buffer *cmd, uint32_t id,
                       bool written)
{
   if (id == 0)
      return;
   struct pvg_device *dev = cmd->dev;
   if (id >= dev->max_objects)
      return;
   util_dynarray_append(&cmd->uses, ((struct pvg_use){
                                       .id = id,
                                       .flags = written ? PVG_RESOURCE_WRITTEN : 0,
                                       .gen = p_atomic_read(&dev->id_gen[id]),
                                    }));
}

/* An encoder opens a segment with one of the library's begin calls; its
 * end is recorded as a command buffer of the submit, with what it named. */
void
pvg_command_buffer_segment_end(struct pvg_command_buffer *cmd)
{
   size_t length = pvg_wire_end(&cmd->wire);
   uint32_t uses = util_dynarray_num_elements(&cmd->uses, struct pvg_use);
   uint32_t first = cmd->open_uses;
   cmd->open_uses = uses;
   if (length == 0 || cmd->wire.failed) {
      pvg_fault(cmd->dev, PVG_E_segment_too_long, PVG_NUMS(length),
                "a segment is longer than the memory it was given");
      cmd->failed = true;
      return;
   }
   struct pvg_command_chunk *chunk = chunk_at(cmd, cmd->chunk);
   util_dynarray_append(&cmd->segments, ((struct pvg_command_segment){
                                           .segment =
                                              {
                                                 .handle = chunk->handle,
                                                 .offset = cmd->wire.segment,
                                                 .size = length,
                                              },
                                           .first_use = first,
                                           .use_count = uses - first,
                                        }));
   pvg_most(cmd->dev, segment_bytes_most, length);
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

/* A timestamp is the time the guest sees the submit with the segments so
 * far done: the commit ends a submit there. Each of `count` entries is a
 * 64-bit value at dst_addr on, in a heap that the guest's processor maps. */
void
mtl_command_resolve_counter_heap(mtl_command_buffer *command_buffer,
                                 mtl_counter_heap *heap, uint32_t first_index,
                                 uint32_t count, uint64_t dst_addr)
{
   struct pvg_command_buffer *cmd = command_buffer;
   uint32_t segments =
      util_dynarray_num_elements(&cmd->segments, struct pvg_command_segment);
   for (uint32_t i = 0; i < count; i++) {
      uint64_t offset = 0;
      struct pvg_heap *h =
         pvg_device_heap_at(cmd->dev, dst_addr + 8 * i, &offset);
      if (h == NULL || h->cpu == NULL || offset + 8 > h->size) {
         pvg_fault(cmd->dev, PVG_E_timestamp_no_heap,
                   PVG_NUMS(dst_addr + 8 * i),
                   "a timestamp's address lies in no heap");
         cmd->failed = true;
         return;
      }
      util_dynarray_append(&cmd->stamps,
                           ((struct pvg_time_write){
                              .segments = segments,
                              .cpu = (uint64_t *)((uint8_t *)h->cpu + offset),
                           }));
   }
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

/* The queue. With QUEUE a commit returns before the GPU is done, and a
 * thread of the queue's waits for the numbers in their order and then calls
 * the feedback handlers and signals the events that came after them. */

struct pvg_event;
static void event_signal(struct pvg_event *event, uint64_t value);

/* A timestamp to write when a submit is done. */
struct pvg_pending_time {
   uint64_t stamp;
   uint64_t *cpu;
};

struct pvg_pending {
   struct list_head link;
   struct util_dynarray stamps; /* uint64_t, in their order */
   struct util_dynarray times;  /* struct pvg_pending_time */
   bool failed; /* refused before it was queued */
   const char *message;
   /* What it failed for, as the scope's code, and at which submit. */
   enum pvg_scope_code cause;
   uint64_t cause_stamp;
   struct pvg_commit_options *options; /* or NULL */
   struct pvg_event *event;            /* or NULL */
   uint64_t value;
};

struct pvg_queue {
   struct pvg_object base;
   struct pvg_device *dev;
   mtx_t lock;
   cnd_t changed;
   struct list_head pending;
   uint32_t timed; /* entries on the list with timestamps to write */
   thrd_t thread;
   bool has_thread, stop;
};

/* The time a timestamp gets: the guest's monotonic clock, never less than
 * the one before. */
static uint64_t
next_time(struct pvg_device *dev)
{
   uint64_t now = os_time_get_nano();
   simple_mtx_lock(&dev->lock);
   if (now <= dev->last_time)
      now = dev->last_time + 1;
   dev->last_time = now;
   simple_mtx_unlock(&dev->lock);
   return now;
}

static void
finish(struct pvg_pending *p, enum mtl_command_queue_error error,
       const char *message)
{
   if (p->options) {
      for (uint32_t i = 0; i < p->options->count; i++) {
         struct mtl_feedback_data data = {
            .user_data = p->options->data[i],
            .error_message = message,
            .error = error,
         };
         p->options->callbacks[i](&data);
      }
      mtl_release(p->options);
   }
   if (p->event) {
      pvg_log("an event signalled with %llu\n", (unsigned long long)p->value);
      event_signal(p->event, p->value);
      mtl_release(p->event);
   }
   util_dynarray_fini(&p->stamps);
   util_dynarray_fini(&p->times);
   free(p);
}

/* KK_PVG_LOSE_AT=N: the Nth submit to be done, and every one after it, is
 * reported as refused though the device took it, as a lost device reports
 * them. A test of what a loss does above the bridge, with no word sent that
 * the device has not had. */
static bool
lost_by_test(void)
{
   static uint64_t at;
   static uint64_t done;
   if (at == 0) {
      const char *value = getenv("KK_PVG_LOSE_AT");
      uint64_t n = value ? strtoull(value, NULL, 0) : 0;
      at = n ? n : UINT64_MAX;
   }
   return at != UINT64_MAX && p_atomic_inc_return(&done) >= at;
}

/* Waits for each number of a pending entry and finishes it. An entry that
 * ends in an error is what the Vulkan part takes for a lost device: the
 * scope says so, with the code of what the entry failed for. */
static void
complete(struct pvg_queue *queue, struct pvg_pending *p)
{
   struct pvg_device *dev = queue->dev;
   enum mtl_command_queue_error error =
      p->failed ? MTL_COMMAND_QUEUE_ERROR_INTERNAL : MTL_COMMAND_QUEUE_ERROR_NONE;
   const char *message = p->message;
   enum pvg_scope_code cause = p->cause;
   uint64_t at = p->cause_stamp;
   util_dynarray_foreach(&p->stamps, uint64_t, stamp) {
      int ret = pvg_device_wait(dev, *stamp);
      pvg_log("submit %llu done: %d\n", (unsigned long long)*stamp, ret);
      if (ret) {
         error = MTL_COMMAND_QUEUE_ERROR_INTERNAL;
         message = ret == -EIO ? "the device refused a command buffer"
                               : "waiting for a submit failed";
         cause = ret == -EIO ? PVG_E_device_refused : PVG_E_wait_failed;
         at = *stamp;
         pvg_scope_event(dev, cause, PVG_NUMS(*stamp, -ret));
      } else if (lost_by_test()) {
         error = MTL_COMMAND_QUEUE_ERROR_INTERNAL;
         message = "a loss made by KK_PVG_LOSE_AT";
         cause = PVG_E_lose_at;
         at = *stamp;
         pvg_scope_event(dev, cause, PVG_NUMS(*stamp));
      }
      uint64_t time = 0;
      util_dynarray_foreach(&p->times, struct pvg_pending_time, t) {
         if (t->stamp != *stamp)
            continue;
         if (time == 0)
            time = next_time(dev);
         *t->cpu = time;
      }
   }
   if (error != MTL_COMMAND_QUEUE_ERROR_NONE)
      pvg_scope_lost(dev, cause, at, message);
   finish(p, error, message);
}

static int
queue_thread(void *data)
{
   struct pvg_queue *queue = data;
   mtx_lock(&queue->lock);
   for (;;) {
      while (list_is_empty(&queue->pending) && !queue->stop)
         cnd_wait(&queue->changed, &queue->lock);
      if (list_is_empty(&queue->pending))
         break;
      struct pvg_pending *p =
         list_first_entry(&queue->pending, struct pvg_pending, link);
      /* complete() frees the entry, so it leaves the list first. */
      list_del(&p->link);
      bool timed = util_dynarray_num_elements(&p->times,
                                              struct pvg_pending_time) > 0;
      mtx_unlock(&queue->lock);
      complete(queue, p);
      mtx_lock(&queue->lock);
      if (timed)
         queue->timed--;
      cnd_broadcast(&queue->changed);
   }
   mtx_unlock(&queue->lock);
   return 0;
}

/* Hands an entry to the queue's thread, or finishes it here when submits
 * wait anyway. */
static void
add_pending(struct pvg_queue *queue, struct pvg_pending *p)
{
   if (!queue->has_thread) {
      complete(queue, p);
      return;
   }
   mtx_lock(&queue->lock);
   list_addtail(&p->link, &queue->pending);
   if (util_dynarray_num_elements(&p->times, struct pvg_pending_time))
      queue->timed++;
   cnd_broadcast(&queue->changed);
   mtx_unlock(&queue->lock);
}

/* Waits until the queue's thread has written the timestamps it has: a
 * submit after them may read them on the GPU. */
static void
wait_for_times(struct pvg_queue *queue)
{
   if (!queue->has_thread)
      return;
   mtx_lock(&queue->lock);
   while (queue->timed)
      cnd_wait(&queue->changed, &queue->lock);
   mtx_unlock(&queue->lock);
}

static void
queue_destroy(struct pvg_object *object)
{
   struct pvg_queue *queue = (struct pvg_queue *)object;
   if (queue->has_thread) {
      mtx_lock(&queue->lock);
      queue->stop = true;
      cnd_broadcast(&queue->changed);
      mtx_unlock(&queue->lock);
      thrd_join(queue->thread, NULL);
   }
   cnd_destroy(&queue->changed);
   mtx_destroy(&queue->lock);
   mtl_release(queue->dev);
}

mtl_command_queue *
mtl_new_command_queue(mtl_device *device)
{
   /* The task's ring is the queue. */
   struct pvg_queue *queue =
      pvg_object_new(sizeof(*queue), PVG_TYPE_QUEUE, queue_destroy);
   if (queue == NULL)
      return NULL;
   queue->dev = mtl_retain(device);
   mtx_init(&queue->lock, mtx_plain);
   cnd_init(&queue->changed);
   list_inithead(&queue->pending);
   if (queue->dev->queued &&
       thrd_create(&queue->thread, queue_thread, queue) == thrd_success)
      queue->has_thread = true;
   return queue;
}

void
mtl_command_queue_add_residency_set(mtl_command_queue *cmd_queue,
                                    mtl_residency_set *set)
{
   /* A command buffer names what it reaches (mtl_command_buffer.h). */
}

void
mtl_command_queue_remove_residency_set(mtl_command_queue *cmd_queue,
                                       mtl_residency_set *set)
{
}

/* Whether a submit that names more resources than the device takes is sent
 * as several of fewer segments. KK_PVG_SPLIT=0 says no. */
static bool
split_submits(void)
{
   static int split = -1;
   if (split < 0) {
      const char *value = getenv("KK_PVG_SPLIT");
      split = !(value && value[0] == '0');
   }
   return split;
}

/* The resources of a submit: what its segments name, each once, written
 * where one of them writes it. Views and states are never named. Returns
 * how many there are, which may be more than `most`: then the list is not
 * whole and is not to be sent. */
static uint32_t
list_resources(struct pvg_device *dev, struct pvg_command_buffer *cmd,
               uint32_t first, uint32_t count, struct drm_pvg_resource *list,
               uint32_t most, uint32_t *seen)
{
   uint32_t n = 0;
   uint32_t words = DIV_ROUND_UP(dev->max_objects, 32);
   memset(seen, 0, words * sizeof(uint32_t));
   simple_mtx_lock(&dev->lock);
   for (uint32_t s = first; s < first + count; s++) {
      struct pvg_command_segment *segment = util_dynarray_element(
         &cmd->segments, struct pvg_command_segment, s);
      for (uint32_t u = 0; u < segment->use_count; u++) {
         struct pvg_use *use = util_dynarray_element(
            &cmd->uses, struct pvg_use, segment->first_use + u);
         /* Let go of since the segment was written: another command
          * buffer's, which this one may not use. */
         if (dev->id_gen[use->id] != use->gen)
            continue;
         uint32_t bit = 1u << (use->id % 32);
         if (seen[use->id / 32] & bit) {
            /* Written by one segment is written for the submit. */
            for (uint32_t i = 0; i < MIN2(n, most); i++) {
               if (list[i].id == use->id)
                  list[i].flags |= use->flags;
            }
            continue;
         }
         seen[use->id / 32] |= bit;
         if (n < most)
            list[n] = (struct drm_pvg_resource){.id = use->id,
                                                .flags = use->flags};
         n++;
      }
   }
   simple_mtx_unlock(&dev->lock);
   /* A texture a pass or a blit of the command buffer writes. */
   for (uint32_t i = 0; i < MIN2(n, most); i++) {
      util_dynarray_foreach(&cmd->written, uint32_t, w) {
         if (*w == list[i].id)
            list[i].flags |= PVG_RESOURCE_WRITTEN;
      }
   }
   return n;
}

void
mtl_command_queue_commit(mtl_command_queue *queue,
                         mtl_command_buffer **command_buffers, uint32_t count,
                         mtl_commit_options *options)
{
   struct pvg_queue *q = queue;
   struct pvg_device *dev = q->dev;
   struct pvg_pending *p = calloc(1, sizeof(*p));
   struct drm_pvg_resource *list =
      malloc(sizeof(*list) * MAX2(dev->max_resources, 1));
   uint32_t *seen = malloc(DIV_ROUND_UP(dev->max_objects, 32) * sizeof(uint32_t));

   if (p == NULL || list == NULL || seen == NULL) {
      free(list);
      free(seen);
      if (p == NULL)
         return;
      p->failed = true;
      p->message = "no memory for the resource list";
      p->cause = PVG_E_commit_no_memory;
      pvg_scope_event(dev, p->cause, PVG_NUMS(0));
      p->options = mtl_retain(options);
      add_pending(q, p);
      return;
   }
   p->options = mtl_retain(options);
   /* What is sent now may read timestamps the queue's thread has yet to
    * write. */
   wait_for_times(q);

   for (uint32_t c = 0; c < count; c++) {
      struct pvg_command_buffer *cmd = command_buffers[c];
      uint32_t segment_count =
         util_dynarray_num_elements(&cmd->segments, struct pvg_command_segment);
      pvg_log("commit: a command buffer of %u segments in %u buffer objects%s\n",
              segment_count, cmd->chunk + 1, cmd->failed ? ", failed" : "");
      pvg_most(dev, segments_most, segment_count);
      pvg_most(dev, chunks_most, cmd->chunk + 1);
      pvg_count(dev, command_buffers, 1);
      if (cmd->reach_whole) {
         pvg_count(dev, whole, 1);
         /* The kinds' counters lie in the order of the kinds. */
         static_assert(PVG_N_whole_address - PVG_N_whole_kernel ==
                          MTL_REACH_KINDS - 1,
                       "a counter for each kind");
         for (unsigned k = 0; k < MTL_REACH_KINDS; k++) {
            if (cmd->reach_whole & (1u << k))
               p_atomic_inc(pvg_counter(&dev->scope, PVG_N_whole_kernel + k));
         }
      }
      if (cmd->failed) {
         p->failed = true;
         p->message = "the bridge could not write a command";
         p->cause = PVG_E_command_not_written;
         pvg_scope_event(dev, p->cause, PVG_NUMS(0));
         continue;
      }
      uint32_t per_submit = MIN2(dev->max_buffers, 16);
      /* Timestamps before any segment: now. */
      util_dynarray_foreach(&cmd->stamps, struct pvg_time_write, t) {
         if (t->segments == 0)
            *t->cpu = next_time(dev);
      }
      bool stopped = false;
      for (uint32_t s = 0; s < segment_count && !stopped;) {
         uint32_t n = MIN2(per_submit, segment_count - s);
         /* A submit ends where a timestamp is. */
         bool timed = false;
         util_dynarray_foreach(&cmd->stamps, struct pvg_time_write, t) {
            if (t->segments > s && t->segments <= s + n) {
               n = t->segments - s;
               timed = true;
            }
         }
         /* The list is made and handed to the kernel with no object
          * destroyed in between: list_resources leaves out what was let go
          * before, and what is let go after is the kernel's to hold. */
         simple_mtx_lock(&dev->submit_lock);
         uint32_t resources =
            list_resources(dev, cmd, s, n, list, dev->max_resources, seen);
         /* More than the device takes in one submit: fewer segments name
          * fewer, and what is left goes in the submits after. A desktop's X
          * server names some hundreds in a frame of many windows.
          * KK_PVG_SPLIT=0 leaves the submit whole, to be refused. */
         while (resources > dev->max_resources && n > 1 && split_submits()) {
            n /= 2;
            pvg_count(dev, submits_split, 1);
            resources =
               list_resources(dev, cmd, s, n, list, dev->max_resources, seen);
            timed = false;
            util_dynarray_foreach(&cmd->stamps, struct pvg_time_write, t) {
               if (t->segments == s + n)
                  timed = true;
            }
         }
         pvg_count(dev, submits, 1);
         pvg_most(dev, resources_most, resources);
         if (resources > dev->max_resources) {
            simple_mtx_unlock(&dev->submit_lock);
            /* A short list would leave out what a segment names: the rest
             * of the command buffer is not sent. */
            pvg_count(dev, submits_not_sent, 1);
            pvg_fault(dev, PVG_E_submit_not_sent,
                      PVG_NUMS(n, resources, dev->max_resources),
                      "%u segments of a submit name %u resources, and "
                      "the device takes %u: it is not sent",
                      n, resources, dev->max_resources);
            p->cause = PVG_E_submit_not_sent;
            p->failed = true;
            p->message = "a submit names more resources than the device takes";
            stopped = true;
            break;
         }
         struct pvg_segment segments[16];
         for (uint32_t i = 0; i < n; i++)
            segments[i] = util_dynarray_element(&cmd->segments,
                                                struct pvg_command_segment,
                                                s + i)
                             ->segment;
         uint64_t stamp = 0;
         int ret =
            pvg_device_submit(dev, list, resources, segments, n, &stamp);
         simple_mtx_unlock(&dev->submit_lock);
         s += n;
         if (ret) {
            pvg_count(dev, submits_refused, 1);
            pvg_fault(dev, PVG_E_submit_refused,
                      PVG_NUMS(resources, n, -ret),
                      "a submit of %u resources was refused: %s", resources,
                      strerror(-ret));
            p->cause = PVG_E_submit_refused;
            p->cause_stamp = stamp;
            p->failed = true;
            p->message = ret == -EIO ? "the device refused a command buffer"
                                     : "the submit was refused";
            continue;
         }
         cmd->last_stamp = stamp;
         util_dynarray_append(&p->stamps, stamp);
         if (!timed)
            continue;
         if (s < segment_count || c + 1 < count) {
            /* More follows that may read the times on the GPU: they are
             * written first, here. */
            ret = pvg_device_wait(dev, stamp);
            if (ret) {
               p->failed = true;
               p->message = "a submit with a timestamp failed";
               p->cause = PVG_E_timed_submit_failed;
               p->cause_stamp = stamp;
               pvg_scope_event(dev, p->cause, PVG_NUMS(stamp, -ret));
            }
            uint64_t time = next_time(dev);
            util_dynarray_foreach(&cmd->stamps, struct pvg_time_write, t) {
               if (t->segments == s)
                  *t->cpu = time;
            }
         } else {
            util_dynarray_foreach(&cmd->stamps, struct pvg_time_write, t) {
               if (t->segments == s)
                  util_dynarray_append(&p->times,
                                       ((struct pvg_pending_time){
                                          .stamp = stamp,
                                          .cpu = t->cpu,
                                       }));
            }
         }
      }
   }
   free(seen);
   free(list);
   add_pending(q, p);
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

/* Waits until the value is there; false when the time ran out. C11's timed
 * wait counts on the calendar's clock, TIME_UTC. */
static bool
event_wait(struct pvg_event *event, uint64_t value, uint64_t timeout_ms)
{
   struct timespec until;
   timespec_get(&until, TIME_UTC);
   if (timeout_ms != UINT64_MAX) {
      uint64_t ns = until.tv_nsec + (timeout_ms % 1000) * 1000000ull;
      until.tv_sec += timeout_ms / 1000 + ns / 1000000000ull;
      until.tv_nsec = ns % 1000000000ull;
   }
   bool reached = true;
   mtx_lock(&event->lock);
   while (event->value < value) {
      if (timeout_ms == UINT64_MAX) {
         cnd_wait(&event->changed, &event->lock);
      } else if (cnd_timedwait(&event->changed, &event->lock, &until) ==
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
   /* Signalled when every submit before it is done: after the entries the
    * queue's thread has. */
   struct pvg_pending *p = calloc(1, sizeof(*p));
   if (p == NULL) {
      event_signal(event, value);
      return;
   }
   p->event = mtl_retain(event);
   p->value = value;
   add_pending(queue, p);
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
