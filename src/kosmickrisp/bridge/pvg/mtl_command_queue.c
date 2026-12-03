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
#include "pvg_finalize.h"
#include "pvg_render.h"

#include "c11/threads.h"
#include "util/list.h"
#include "util/os_time.h"
#include "util/u_atomic.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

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

static struct pvg_command_chunk *
chunk_at(struct pvg_command_buffer *cmd, uint32_t i)
{
   return util_dynarray_element(&cmd->chunks, struct pvg_command_chunk, i);
}

#define PVG_CMD_CHUNK_POOL_MAX 256u

void
pvg_cmd_chunk_destroy_pool(struct pvg_device *dev)
{
   simple_mtx_lock(&dev->cmd_chunk_lock);
   util_dynarray_foreach(&dev->free_cmd_chunks, struct pvg_command_chunk, c) {
      pvg_platform_bo_destroy(dev->plat, c->handle, c->cpu, c->size, false);
      p_atomic_add(&dev->allocated, -(int64_t)c->size);
   }
   util_dynarray_fini(&dev->free_cmd_chunks);
   simple_mtx_unlock(&dev->cmd_chunk_lock);
}

/* One more buffer object for a command buffer's segments. */
static bool
add_chunk(struct pvg_command_buffer *cmd, size_t bytes)
{
   struct pvg_device *dev = cmd->dev;
   struct pvg_bo_info bo = {0};
   int ret = pvg_platform_bo_create(dev->plat, bytes, &bo);
   if (ret || bo.cpu == NULL) {
      pvg_warn_once("add_chunk: bo_create(%zu) failed (%d, cpu=%p, alloc=%llu)",
                    bytes, ret, bo.cpu, (unsigned long long)dev->allocated);
      if (bo.handle)
         pvg_platform_bo_destroy(dev->plat, bo.handle, bo.cpu, bo.size, false);
      return false;
   }
   util_dynarray_append(&cmd->chunks, ((struct pvg_command_chunk){
                                         .handle = bo.handle,
                                         .cpu = bo.cpu,
                                         .size = bo.size,
                                      }));
   p_atomic_add(&dev->allocated, bo.size);
   return true;
}

static bool
acquire_chunk(struct pvg_command_buffer *cmd, size_t bytes)
{
   struct pvg_device *dev = cmd->dev;
   simple_mtx_lock(&dev->cmd_chunk_lock);
   uint32_t n = util_dynarray_num_elements(&dev->free_cmd_chunks,
                                           struct pvg_command_chunk);
   for (uint32_t i = n; i > 0; i--) {
      uint32_t idx = i - 1;
      struct pvg_command_chunk *c =
         util_dynarray_element(&dev->free_cmd_chunks,
                               struct pvg_command_chunk, idx);
      if (c->size >= bytes) {
         struct pvg_command_chunk found = *c;
         if (idx + 1 < n) {
            *c = *util_dynarray_element(&dev->free_cmd_chunks,
                                        struct pvg_command_chunk, n - 1);
         }
         dev->free_cmd_chunks.size = (n - 1) * sizeof(struct pvg_command_chunk);
         simple_mtx_unlock(&dev->cmd_chunk_lock);
         util_dynarray_append(&cmd->chunks, found);
         return true;
      }
   }
   simple_mtx_unlock(&dev->cmd_chunk_lock);
   return add_chunk(cmd, bytes);
}

static void
release_chunks(struct pvg_command_buffer *cmd, uint32_t from)
{
   struct pvg_device *dev = cmd->dev;
   uint32_t nchunks =
      util_dynarray_num_elements(&cmd->chunks, struct pvg_command_chunk);
   if (from >= nchunks)
      return;
   for (uint32_t i = from; i < nchunks; i++) {
      struct pvg_command_chunk c = *chunk_at(cmd, i);
      bool pooled = false;
      simple_mtx_lock(&dev->cmd_chunk_lock);
      if (util_dynarray_num_elements(&dev->free_cmd_chunks,
                                     struct pvg_command_chunk) <
          PVG_CMD_CHUNK_POOL_MAX) {
         util_dynarray_append(&dev->free_cmd_chunks, c);
         pooled = true;
      }
      simple_mtx_unlock(&dev->cmd_chunk_lock);
      if (!pooled) {
         pvg_platform_bo_destroy(dev->plat, c.handle, c.cpu, c.size, false);
         p_atomic_add(&dev->allocated, -(int64_t)c.size);
      }
   }
   cmd->chunks.size = from * sizeof(struct pvg_command_chunk);
}

static void
command_buffer_destroy(struct pvg_object *object)
{
   struct pvg_command_buffer *cmd = (struct pvg_command_buffer *)object;
   if (cmd->pending_render) {
      mtl_release(cmd->pending_render);
      cmd->pending_render = NULL;
   }
   pvg_device_wait_at(cmd->dev, cmd->last_stamp, PVG_WAIT_wait_destroy);
   free(cmd->scratch_ids);
   release_chunks(cmd, 0);
   util_dynarray_fini(&cmd->chunks);
   mtl_release(cmd->args);
   util_dynarray_fini(&cmd->segments);
   util_dynarray_fini(&cmd->uses);
   util_dynarray_fini(&cmd->stamps);
   util_dynarray_fini(&cmd->time_copies);
   util_dynarray_fini(&cmd->query_ranges);
   util_dynarray_fini(&cmd->written);
   pvg_command_buffer_release_held(cmd);
   util_dynarray_fini(&cmd->held);
   util_dynarray_fini(&cmd->deferred);
   util_dynarray_fini(&cmd->heads);
   free(cmd->bound_map);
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
   util_dynarray_init(&cmd->time_copies, NULL);
   util_dynarray_init(&cmd->query_ranges, NULL);
   util_dynarray_init(&cmd->written, NULL);
   util_dynarray_init(&cmd->held, NULL);
   util_dynarray_init(&cmd->deferred, NULL);
   util_dynarray_init(&cmd->heads, NULL);
   cmd->open_deferred = -1;
   pvg_wire_init(&cmd->wire, NULL, 0);
   return cmd;
}

void
mtl_begin_command_buffer(mtl_command_buffer *command_buffer,
                         mtl_command_allocator *allocator)
{
   struct pvg_command_buffer *cmd = command_buffer;
   if (cmd->pending_render) {
      mtl_release(cmd->pending_render);
      cmd->pending_render = NULL;
   }
   /* The host reads the segments when it runs them: they are written again
    * only once the last submit of them is done. */
   pvg_device_wait_at(cmd->dev, cmd->last_stamp, PVG_WAIT_wait_begin);
   release_chunks(cmd, 0);
   cmd->chunk = 0;
   pvg_wire_init(&cmd->wire, NULL, 0);
   util_dynarray_clear(&cmd->segments);
   util_dynarray_clear(&cmd->uses);
   util_dynarray_clear(&cmd->stamps);
   util_dynarray_clear(&cmd->time_copies);
   util_dynarray_clear(&cmd->query_ranges);
   cmd->open_uses = 0;
   cmd->args_used = 0;
   cmd->failed = false;
   util_dynarray_clear(&cmd->written);
   pvg_command_buffer_release_held(cmd);
   util_dynarray_clear(&cmd->deferred);
   util_dynarray_clear(&cmd->heads);
   cmd->open_deferred = -1;
   cmd->committed = false;
}

/* vkFreeCommandBuffers, and a reset that asks for it, give back the buffer
 * objects a command buffer wrote its segments in (pvg_render.h). Without
 * this a freed command buffer, which the Vulkan pool keeps to hand out again,
 * held the chunks of its last recording until it was begun again, which may
 * be never. Its chunks go to the device's pool of them, as at a begin. */
void
pvg_command_buffer_give_back(mtl_command_buffer *cmd_buf)
{
   struct pvg_command_buffer *cmd = cmd_buf;
   if (cmd == NULL)
      return;
   if (cmd->pending_render) {
      mtl_release(cmd->pending_render);
      cmd->pending_render = NULL;
   }
   pvg_device_wait_at(cmd->dev, cmd->last_stamp, PVG_WAIT_wait_begin);
   release_chunks(cmd, 0);
   cmd->chunk = 0;
   pvg_wire_init(&cmd->wire, NULL, 0);
   util_dynarray_clear(&cmd->segments);
   pvg_command_buffer_release_held(cmd);
}

void
mtl_end_command_buffer(mtl_command_buffer *command_buffer)
{
   pvg_command_buffer_flush_pending_render(command_buffer);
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
   uint32_t nchunks =
      util_dynarray_num_elements(&cmd->chunks, struct pvg_command_chunk);
   if (nchunks == 0) {
      size_t first_bytes =
         (bytes == SIZE_MAX || bytes > PVG_COMMAND_FIRST_BYTES)
            ? PVG_COMMAND_BYTES
            : PVG_COMMAND_FIRST_BYTES;
      if (!acquire_chunk(cmd, first_bytes)) {
         pvg_warn_once("no memory for a command buffer's first segments");
         cmd->failed = true;
         return false;
      }
      cmd->chunk = 0;
      struct pvg_command_chunk *chunk = chunk_at(cmd, 0);
      pvg_wire_init(&cmd->wire, chunk->cpu, chunk->size);
      return true;
   }
   if (pvg_command_buffer_room(cmd) >= bytes)
      return true;
   /* The next buffer object, which is empty. */
   if (cmd->chunk + 1 == nchunks && !acquire_chunk(cmd, PVG_COMMAND_BYTES)) {
      pvg_warn_once("no memory for a command buffer's next segments");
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
   /* As pvg_command_buffer_use_batch: a compute segment names every heap
    * from a list taken under the device's lock, and another thread may let
    * one go before this. */
   uint32_t gen = p_atomic_read(&dev->id_gen[id]);
   if (!pvg_device_is_resource(dev, id)) {
      pvg_count(dev, PVG_COUNT_use_gone, 1);
      return;
   }
   util_dynarray_append(&cmd->uses, ((struct pvg_use){
                                       .id = id,
                                       .flags = written ? PVG_RESOURCE_WRITTEN : 0,
                                       .gen = gen,
                                    }));
}

void
pvg_command_buffer_use_batch(struct pvg_command_buffer *cmd,
                             const uint32_t *ids, uint32_t count, bool written)
{
   if (count == 0)
      return;
   struct pvg_device *dev = cmd->dev;
   uint32_t max_obj = dev->max_objects;
   uint32_t flags = written ? PVG_RESOURCE_WRITTEN : 0;
   uint32_t old_n = util_dynarray_num_elements(&cmd->uses, struct pvg_use);
   struct pvg_use *dst = util_dynarray_grow(&cmd->uses, struct pvg_use, count);
   if (dst == NULL) {
      cmd->failed = true;
      return;
   }
   uint32_t out = 0;
   for (uint32_t i = 0; i < count; i++) {
      uint32_t id = ids[i];
      if (id == 0 || id >= max_obj)
         continue;
      /* The generation first: a number let go after this reads as no
       * resource here, or as another generation when the list is made. A
       * number let go before, which a descriptor set may still hold or a
       * render segment took from the device's heaps a moment ago, is left
       * out: the kernel would refuse the whole submit for it. */
      uint32_t gen = p_atomic_read(&dev->id_gen[id]);
      if (!pvg_device_is_resource(dev, id)) {
         pvg_count(dev, PVG_COUNT_use_gone, 1);
         continue;
      }
      dst[out++] = (struct pvg_use){
         .id = id,
         .flags = flags,
         .gen = gen,
      };
   }
   cmd->uses.size = (old_n + out) * sizeof(struct pvg_use);
}

/* An encoder opens a segment with one of the library's begin calls; its
 * end is recorded as a command buffer of the submit, with what it named. */
void
pvg_command_buffer_segment_end(struct pvg_command_buffer *cmd)
{
   size_t length = pvg_wire_end(&cmd->wire);
   uint32_t uses = util_dynarray_num_elements(&cmd->uses, struct pvg_use);
   uint32_t first = cmd->open_uses;
   int32_t deferred = cmd->open_deferred;
   cmd->open_uses = uses;
   cmd->open_deferred = -1;
   if (length == 0 || cmd->wire.failed) {
      pvg_warn_once("a segment is longer than the memory it was given");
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
                                           .deferred = deferred,
                                        }));
   if (deferred >= 0)
      util_dynarray_element(&cmd->deferred, struct pvg_deferred, deferred)
         ->end = cmd->wire.segment + length;
   pvg_stats_segment(cmd->dev, length);
   pvg_count(cmd->dev,
             cmd->open_kind == PVG_SEGMENT_RENDER    ? PVG_COUNT_seg_render
             : cmd->open_kind == PVG_SEGMENT_COMPUTE ? PVG_COUNT_seg_compute
                                                     : PVG_COUNT_seg_blit,
             1);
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
pvg_command_buffer_note_query_range(mtl_command_buffer *cmd_buf,
                                    const void *lo, const void *hi)
{
   struct pvg_command_buffer *cmd = cmd_buf;
   if (!cmd || !lo || hi <= lo)
      return;
   pvg_command_buffer_flush_pending_render(cmd);
   uint32_t segments =
      util_dynarray_num_elements(&cmd->segments, struct pvg_command_segment);
   util_dynarray_append(&cmd->query_ranges,
                        ((struct pvg_query_range){
                           .segments = segments,
                           .lo = lo,
                           .hi = hi,
                        }));
}

/* A copy of timestamps the guest's processor makes once the stamps before
 * it are written: in the queue's thread when its submit is done, or, when
 * anything of the commit follows it, in the commit, which then ends the
 * submit there and waits for it (what follows may read the copy on the
 * GPU). */
bool
pvg_command_buffer_copy_times(mtl_command_buffer *cmd_buf, const void *reports,
                              uint32_t count, uint64_t dst_addr,
                              uint64_t dst_stride, uint32_t flags)
{
   struct pvg_command_buffer *cmd = cmd_buf;
   if (!cmd->dev->cpu_time_copies || cmd->failed || count == 0)
      return false;
   pvg_command_buffer_flush_pending_render(cmd);
   uint32_t segments =
      util_dynarray_num_elements(&cmd->segments, struct pvg_command_segment);
   /* Before any segment the commit would have to make it before its first
    * submit, after the ones of the commits before: the kernel does that. */
   if (cmd->wire.open || segments == 0)
      return false;
   uint64_t size = (flags & PVG_TIME_COPY_64 ? 8 : 4) *
                   (flags & PVG_TIME_COPY_AVAILABILITY ? 2 : 1);
   uint64_t span = (uint64_t)(count - 1) * dst_stride + size;
   uint64_t offset = 0;
   struct pvg_heap *h = pvg_device_heap_at(cmd->dev, dst_addr, &offset);
   if (h == NULL || h->cpu == NULL || offset + span > h->size)
      return false;
   uint32_t index =
      util_dynarray_num_elements(&cmd->time_copies, struct pvg_time_copy);
   util_dynarray_append(&cmd->time_copies,
                        ((struct pvg_time_copy){
                           .reports = reports,
                           .dst = (uint8_t *)h->cpu + offset,
                           .stride = dst_stride,
                           .count = count,
                           .flags = flags,
                        }));
   util_dynarray_append(&cmd->stamps, ((struct pvg_time_write){
                                         .segments = segments,
                                         .heap_id = h->id,
                                         .cpu = NULL,
                                         .copy = index,
                                      }));
   return true;
}

/* A timestamp is the time the guest sees the submit with the segments so
 * far done: the time of the submit those segments end in, written when it
 * is done. Each of `count` entries is a 64-bit value at dst_addr on, in a
 * heap that the guest's processor maps. */
void
mtl_command_resolve_counter_heap(mtl_command_buffer *command_buffer,
                                 mtl_counter_heap *heap, uint32_t first_index,
                                 uint32_t count, uint64_t dst_addr)
{
   struct pvg_command_buffer *cmd = command_buffer;
   pvg_command_buffer_flush_pending_render(cmd);
   uint32_t segments =
      util_dynarray_num_elements(&cmd->segments, struct pvg_command_segment);
   for (uint32_t i = 0; i < count; i++) {
      uint64_t offset = 0;
      struct pvg_heap *h =
         pvg_device_heap_at(cmd->dev, dst_addr + 8 * i, &offset);
      if (h == NULL || h->cpu == NULL || offset + 8 > h->size) {
         pvg_warn_once("a timestamp's address lies in no heap");
         cmd->failed = true;
         return;
      }
      util_dynarray_append(&cmd->stamps,
                           ((struct pvg_time_write){
                              .segments = segments,
                              .heap_id = h->id,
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

/* A timestamp to write when a submit is done, or a copy of timestamps to
 * make then (cpu NULL), in the order of the commands. */
struct pvg_pending_time {
   uint64_t stamp;
   uint64_t *cpu;
   struct pvg_time_copy copy;
   bool done; /* in the commit already */
};

struct pvg_pending {
   struct list_head link;
   struct util_dynarray stamps; /* uint64_t, in their order */
   struct util_dynarray times;  /* struct pvg_pending_time */
   bool failed; /* refused before it was queued */
   const char *message;
   struct pvg_commit_options *options; /* or NULL */
   struct pvg_event *event;            /* or NULL */
   uint64_t value;
   uint64_t committed; /* pvg_wait_start() at the commit (submit_latency) */
   /* Counted in the queue's `timed` and `copying`. */
   bool counted_times, counted_copies;
};

struct pvg_queue {
   struct pvg_object base;
   struct pvg_device *dev;
   mtx_t lock;
   cnd_t changed;
   struct list_head pending;
   struct pvg_pending *completing; /* entry currently in complete() */
   uint32_t timed; /* entries on the list or completing with timestamps */
   uint32_t copying; /* and with copies of timestamps to make */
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

/* One value of a query's results, as vkCmdCopyQueryPoolResults' kernel
 * writes it (libkk/kk_query.cl, vk_write_query). */
static void
put_result(uint8_t *dst, unsigned index, uint32_t flags, uint64_t value)
{
   if (flags & PVG_TIME_COPY_64) {
      memcpy(dst + 8 * index, &value, 8);
   } else {
      uint32_t low = (uint32_t)value;
      memcpy(dst + 4 * index, &low, 4);
   }
}

static void
copy_times(struct pvg_device *dev, const struct pvg_time_copy *c)
{
   for (uint32_t i = 0; i < c->count; i++) {
      /* Written before, by this thread or one it waited for. */
      uint64_t value = c->reports[i];
      /* LIBKK_QUERY_UNAVAILABLE: no time was written. */
      bool available = value != UINT64_MAX;
      uint8_t *dst = c->dst + (uint64_t)i * c->stride;
      if (available || (c->flags & PVG_TIME_COPY_PARTIAL))
         put_result(dst, 0, c->flags, value);
      if (c->flags & PVG_TIME_COPY_AVAILABILITY)
         put_result(dst, 1, c->flags, available);
   }
   pvg_count(dev, PVG_COUNT_time_copies, 1);
}

/* The times and copies of an entry that wait for submit `stamp`, or for any
 * of its submits with `all`: the times all one, and the copies after them,
 * in their order. */
static void
run_times(struct pvg_device *dev, struct pvg_pending *p, uint64_t stamp,
          bool all)
{
   uint64_t time = 0;
   util_dynarray_foreach(&p->times, struct pvg_pending_time, t) {
      if ((!all && t->stamp != stamp) || t->done)
         continue;
      t->done = true;
      if (t->cpu) {
         if (time == 0)
            time = next_time(dev);
         *t->cpu = time;
      } else {
         copy_times(dev, &t->copy);
      }
   }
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

/* Waits for each number of a pending entry and finishes it. */
static void
complete(struct pvg_queue *queue, struct pvg_pending *p)
{
   enum mtl_command_queue_error error =
      p->failed ? MTL_COMMAND_QUEUE_ERROR_INTERNAL : MTL_COMMAND_QUEUE_ERROR_NONE;
   const char *message = p->message;
   util_dynarray_foreach(&p->stamps, uint64_t, stamp) {
      /* The submit's own result: a wait on another thread (a command
       * buffer begun again, a placing) may have come back first for this
       * number or a later one, and a refusal is not to be lost with it. */
      int ret =
         pvg_device_wait_result_at(queue->dev, *stamp, PVG_WAIT_wait_complete);
      pvg_log("submit %llu done: %d\n", (unsigned long long)*stamp, ret);
      if (ret) {
         error = MTL_COMMAND_QUEUE_ERROR_INTERNAL;
         message = ret == -EIO ? "the device refused a command buffer"
                               : "waiting for a submit failed";
      } else if (lost_by_test()) {
         error = MTL_COMMAND_QUEUE_ERROR_INTERNAL;
         message = "a loss made by KK_PVG_LOSE_AT";
      }
      run_times(queue->dev, p, *stamp, false);
   }
   if (p->stamps.size)
      pvg_wait_end(PVG_WAIT_submit_latency, p->committed);
   if (p->counted_times || p->counted_copies) {
      mtx_lock(&queue->lock);
      queue->completing = NULL;
      queue->timed -= p->counted_times;
      queue->copying -= p->counted_copies;
      cnd_broadcast(&queue->changed);
      mtx_unlock(&queue->lock);
   }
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
      if (p->counted_times)
         queue->completing = p;
      mtx_unlock(&queue->lock);
      complete(queue, p);
      mtx_lock(&queue->lock);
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
   util_dynarray_foreach(&p->times, struct pvg_pending_time, t) {
      if (t->done)
         continue;
      if (t->cpu)
         p->counted_times = true;
      else
         p->counted_copies = true;
   }
   mtx_lock(&queue->lock);
   list_addtail(&p->link, &queue->pending);
   queue->timed += p->counted_times;
   queue->copying += p->counted_copies;
   cnd_broadcast(&queue->changed);
   mtx_unlock(&queue->lock);
}

/* Waits until the queue's thread has written the timestamps of the entries
 * it has. */
static void
wait_for_queue_times(struct pvg_queue *queue)
{
   if (!queue->has_thread)
      return;
   uint64_t start = pvg_wait_start();
   mtx_lock(&queue->lock);
   while (queue->timed)
      cnd_wait(&queue->changed, &queue->lock);
   mtx_unlock(&queue->lock);
   pvg_wait_end(PVG_WAIT_times_wait, start);
}

static bool
pending_overlaps_ranges(const struct pvg_pending *p,
                        struct pvg_command_buffer **cmds, uint32_t count)
{
   util_dynarray_foreach(&p->times, struct pvg_pending_time, t) {
      if (t->done || t->cpu == NULL)
         continue;
      for (uint32_t c = 0; c < count; c++) {
         util_dynarray_foreach(&cmds[c]->query_ranges, struct pvg_query_range,
                               r) {
            if (t->cpu >= r->lo && t->cpu < r->hi)
               return true;
         }
      }
   }
   return false;
}

/* Waits if any pending CPU timestamp write overlaps a query range read or
 * reset by this commit, and for copies of timestamps still to be made:
 * nothing says what of their results this commit reads on the GPU. */
static void
wait_for_times_if_needed(struct pvg_queue *queue,
                         struct pvg_command_buffer **cmds, uint32_t count)
{
   if (!queue->has_thread)
      return;
   bool any_range = false;
   for (uint32_t c = 0; c < count; c++) {
      if (util_dynarray_num_elements(&cmds[c]->query_ranges,
                                     struct pvg_query_range) > 0) {
         any_range = true;
         break;
      }
   }
   if (!any_range && !p_atomic_read(&queue->copying))
      return;
   uint64_t start = pvg_wait_start();
   mtx_lock(&queue->lock);
   while (queue->copying)
      cnd_wait(&queue->changed, &queue->lock);
   while (any_range && queue->timed) {
      bool overlap =
         queue->completing && pending_overlaps_ranges(queue->completing, cmds, count);
      list_for_each_entry(struct pvg_pending, p, &queue->pending, link) {
         if (overlap)
            break;
         if (pending_overlaps_ranges(p, cmds, count))
            overlap = true;
      }
      if (!overlap)
         break;
      cnd_wait(&queue->changed, &queue->lock);
   }
   mtx_unlock(&queue->lock);
   pvg_wait_end(PVG_WAIT_times_wait, start);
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
   /* Every heap and texture of the device is listed in each submit. */
}

void
mtl_command_queue_remove_residency_set(mtl_command_queue *cmd_queue,
                                       mtl_residency_set *set)
{
}

/* The resources of a submit: what its segments name, each once, written
 * where one of them writes it. Views and states are never named. Returns
 * how many there are, which may be more than `most`: then the list is not
 * whole and is not to be sent. */

static uint32_t
list_resources_entries(struct pvg_device *dev,
                       const struct pvg_seg_entry *entries, uint32_t count,
                       struct pvg_resource *list, uint32_t most,
                       uint32_t *seen, uint32_t *written_seen)
{
   uint32_t n = 0;
   uint32_t words = DIV_ROUND_UP(dev->max_objects, 32);
   memset(seen, 0, words * sizeof(uint32_t));
   memset(written_seen, 0, words * sizeof(uint32_t));
   for (uint32_t i = 0; i < count; i++) {
      struct pvg_command_buffer *cmd = entries[i].cmd;
      struct pvg_command_segment *segment = util_dynarray_element(
         &cmd->segments, struct pvg_command_segment, entries[i].seg);
      for (uint32_t u = 0; u < segment->use_count; u++) {
         struct pvg_use *use = util_dynarray_element(
            &cmd->uses, struct pvg_use, segment->first_use + u);
         /* Let go of since the segment was written: another command
          * buffer's, which this one may not use. */
         if (p_atomic_read(&dev->id_gen[use->id]) != use->gen)
            continue;
         uint32_t word = use->id / 32;
         uint32_t bit = 1u << (use->id % 32);
         if (use->flags & PVG_RESOURCE_WRITTEN)
            written_seen[word] |= bit;
         if (seen[word] & bit)
            continue;
         seen[word] |= bit;
         if (n < most)
            list[n] = (struct pvg_resource){.id = use->id, .flags = use->flags};
         n++;
      }
   }
   /* Textures written by any command buffer whose segments are in this batch. */
   for (uint32_t i = 0; i < count; i++) {
      struct pvg_command_buffer *cmd = entries[i].cmd;
      bool dup = false;
      for (uint32_t j = 0; j < i; j++) {
         if (entries[j].cmd == cmd) {
            dup = true;
            break;
         }
      }
      if (dup)
         continue;
      util_dynarray_foreach(&cmd->written, uint32_t, w) {
         if (*w < dev->max_objects)
            written_seen[*w / 32] |= 1u << (*w % 32);
      }
   }
   for (uint32_t i = 0; i < MIN2(n, most); i++) {
      uint32_t id = list[i].id;
      if (written_seen[id / 32] & (1u << (id % 32)))
         list[i].flags |= PVG_RESOURCE_WRITTEN;
   }
   return n;
}

static uint32_t
list_resources(struct pvg_device *dev, struct pvg_command_buffer *cmd,
               uint32_t first, uint32_t count, struct pvg_resource *list,
               uint32_t most, uint32_t *seen, uint32_t *written_seen)
{
   struct pvg_seg_entry entries[PVG_MOST_BUFFERS];
   assert(count <= ARRAY_SIZE(entries));
   for (uint32_t i = 0; i < count; i++)
      entries[i] = (struct pvg_seg_entry){.cmd = cmd, .seg = first + i};
   return list_resources_entries(dev, entries, count, list, most, seen,
                                 written_seen);
}

static uint32_t
submit_simple_batch(struct pvg_device *dev, struct pvg_pending *p,
                    struct pvg_seg_entry *entries, uint32_t entry_count,
                    uint32_t per_submit, struct pvg_resource *list,
                    uint32_t *seen, uint32_t *written_seen, bool flush_all)
{
   uint32_t idx = 0;
   while (entry_count - idx >= per_submit || (flush_all && idx < entry_count)) {
      uint32_t n = MIN2(per_submit, entry_count - idx);
      uint64_t locking = pvg_wait_start();
      simple_mtx_lock(&dev->submit_lock);
      pvg_wait_end(PVG_WAIT_submit_lock, locking);
      uint32_t resources = list_resources_entries(
         dev, &entries[idx], n, list, dev->max_resources, seen, written_seen);
      while (resources > dev->max_resources && n > 1) {
         n = MAX2(n / 2, 1u);
         resources = list_resources_entries(dev, &entries[idx], n, list,
                                            dev->max_resources, seen,
                                            written_seen);
      }
      pvg_stats_submit(dev, resources);
      pvg_count_submit(dev, n, resources);
      if (resources > dev->max_resources) {
         simple_mtx_unlock(&dev->submit_lock);
         pvg_warn_once("a submit names %u resources, and the device takes "
                       "%u: it is not sent",
                       resources, dev->max_resources);
         p->failed = true;
         p->message = "a submit names more resources than the device takes";
         return 0;
      }
      pvg_finalize_submit(dev, &entries[idx], n);
      struct pvg_segment segments[PVG_MOST_BUFFERS];
      for (uint32_t i = 0; i < n; i++) {
         segments[i] = util_dynarray_element(&entries[idx + i].cmd->segments,
                                             struct pvg_command_segment,
                                             entries[idx + i].seg)
                          ->segment;
      }
      uint64_t stamp = 0;
      int ret = pvg_device_submit(dev, list, resources, segments, n, &stamp);
      simple_mtx_unlock(&dev->submit_lock);
      idx += n;
      if (ret) {
         pvg_warn_once("a submit of %u resources was refused: %s", resources,
                       strerror(-ret));
         p->failed = true;
         p->message = ret == -EIO ? "the device refused a command buffer"
                                  : "the submit was refused";
         continue;
      }
      for (uint32_t i = 0; i < n; i++)
         entries[idx - n + i].cmd->last_stamp = stamp;
      util_dynarray_append(&p->stamps, stamp);
   }
   if (idx < entry_count) {
      memmove(entries, &entries[idx],
              (entry_count - idx) * sizeof(entries[0]));
      return entry_count - idx;
   }
   return 0;
}

void
mtl_command_queue_commit(mtl_command_queue *queue,
                         mtl_command_buffer **command_buffers, uint32_t count,
                         mtl_commit_options *options)
{
   struct pvg_queue *q = queue;
   struct pvg_device *dev = q->dev;
   struct pvg_pending *p = calloc(1, sizeof(*p));
   struct pvg_resource *list = dev->commit_list;
   uint32_t *seen = dev->commit_seen;
   uint32_t *written_seen = dev->commit_written_seen;

   if (p == NULL)
      return;
   p->committed = pvg_wait_start();
   if (list == NULL || seen == NULL || written_seen == NULL) {
      p->failed = true;
      p->message = "no memory for the resource list";
      p->options = mtl_retain(options);
      add_pending(q, p);
      return;
   }
   p->options = mtl_retain(options);
   wait_for_times_if_needed(q, (struct pvg_command_buffer **)command_buffers,
                            count);

   uint32_t per_submit = MIN2(dev->max_buffers, PVG_MOST_BUFFERS);
   struct pvg_seg_entry batch[PVG_MOST_BUFFERS];
   uint32_t batch_n = 0;

   for (uint32_t c = 0; c < count; c++) {
      struct pvg_command_buffer *cmd = command_buffers[c];
      pvg_command_buffer_flush_pending_render(cmd);
      pvg_finalize_commit_start(cmd);
      uint32_t segment_count =
         util_dynarray_num_elements(&cmd->segments, struct pvg_command_segment);
      uint32_t chunk_count =
         util_dynarray_num_elements(&cmd->chunks, struct pvg_command_chunk);
      pvg_log("commit: a command buffer of %u segments in %u buffer objects%s\n",
              segment_count, chunk_count, cmd->failed ? ", failed" : "");
      pvg_stats_command_buffer(dev, segment_count, chunk_count);
      if (!cmd->failed && cmd->stamps.size == 0) {
         for (uint32_t s = 0; s < segment_count; s++) {
            batch[batch_n++] = (struct pvg_seg_entry){.cmd = cmd, .seg = s};
            if (batch_n >= per_submit) {
               batch_n = submit_simple_batch(dev, p, batch, batch_n, per_submit,
                                             list, seen, written_seen, false);
            }
         }
         continue;
      }
      if (batch_n > 0) {
         submit_simple_batch(dev, p, batch, batch_n, per_submit, list, seen,
                             written_seen, true);
         batch_n = 0;
      }
      if (cmd->failed) {
         p->failed = true;
         p->message = "the bridge could not write a command";
         continue;
      }
      pvg_count(dev, PVG_COUNT_cb_timed, cmd->stamps.size != 0);
      pvg_count(dev, PVG_COUNT_cb_query_ranges, cmd->query_ranges.size != 0);
      /* Timestamps before any segment: now. */
      util_dynarray_foreach(&cmd->stamps, struct pvg_time_write, t) {
         if (t->segments == 0 && t->cpu)
            *t->cpu = next_time(dev);
      }
      bool stopped = false;
      for (uint32_t s = 0; s < segment_count && !stopped;) {
         uint32_t prev_s = s;
         uint32_t n = MIN2(per_submit, segment_count - s);
         /* A segment that reads or resets timestamps on the GPU runs after
          * the times before it are written: the submit ends before it, and
          * the commit waits for that submit below. */
         util_dynarray_foreach(&cmd->query_ranges, struct pvg_query_range, r) {
            if (r->segments <= s || r->segments >= s + n)
               continue;
            util_dynarray_foreach(&cmd->stamps, struct pvg_time_write, t) {
               if (t->cpu && t->segments > s && t->segments <= r->segments &&
                   t->cpu >= r->lo && t->cpu < r->hi) {
                  n = r->segments - s;
                  break;
               }
            }
         }
         /* A copy of times that segments follow ends the submit: they may
          * read its results on the GPU. */
         util_dynarray_foreach(&cmd->stamps, struct pvg_time_write, t) {
            if (t->cpu == NULL && t->segments > s && t->segments < s + n)
               n = t->segments - s;
         }
         /* The list is made and handed to the kernel with no object
          * destroyed in between: list_resources leaves out what was let go
          * before, and what is let go after is the kernel's to hold.
          * Shrink the segment batch if combined resources exceed the cap. */
         uint64_t locking = pvg_wait_start();
         simple_mtx_lock(&dev->submit_lock);
         pvg_wait_end(PVG_WAIT_submit_lock, locking);
         uint32_t resources = list_resources(dev, cmd, s, n, list,
                                             dev->max_resources, seen,
                                             written_seen);
         while (resources > dev->max_resources && n > 1) {
            n = MAX2(n / 2, 1u);
            resources = list_resources(dev, cmd, s, n, list,
                                       dev->max_resources, seen, written_seen);
         }
         pvg_stats_submit(dev, resources);
         pvg_count_submit(dev, n, resources);
         if (resources > dev->max_resources) {
            simple_mtx_unlock(&dev->submit_lock);
            /* A short list would leave out what a segment names: the rest
             * of the command buffer is not sent. */
            pvg_warn_once("a submit names %u resources, and the device takes "
                          "%u: it is not sent",
                          resources, dev->max_resources);
            p->failed = true;
            p->message = "a submit names more resources than the device takes";
            stopped = true;
            break;
         }
         struct pvg_seg_entry own[PVG_MOST_BUFFERS];
         for (uint32_t i = 0; i < n; i++)
            own[i] = (struct pvg_seg_entry){.cmd = cmd, .seg = s + i};
         pvg_finalize_submit(dev, own, n);
         struct pvg_segment segments[PVG_MOST_BUFFERS];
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
            pvg_warn_once("a submit of %u resources was refused: %s",
                          resources, strerror(-ret));
            p->failed = true;
            p->message = ret == -EIO ? "the device refused a command buffer"
                                     : "the submit was refused";
            continue;
         }
         cmd->last_stamp = stamp;
         util_dynarray_append(&p->stamps, stamp);
         bool sync_here = false, copies = false;
         util_dynarray_foreach(&cmd->stamps, struct pvg_time_write, t) {
            if (t->segments <= prev_s || t->segments > s)
               continue;
            struct pvg_pending_time time = {.stamp = stamp, .cpu = t->cpu};
            if (t->cpu == NULL) {
               time.copy = *util_dynarray_element(
                  &cmd->time_copies, struct pvg_time_copy, t->copy);
               copies = true;
            } else {
               util_dynarray_foreach(&cmd->query_ranges,
                                     struct pvg_query_range, r) {
                  if (r->segments >= s && t->cpu >= r->lo && t->cpu < r->hi)
                     sync_here = true;
               }
            }
            util_dynarray_append(&p->times, time);
         }
         /* What follows in the commit may read a copy's results. */
         if (copies && (s < segment_count || c + 1 < count))
            sync_here = true;
         if (sync_here) {
            ret = pvg_device_wait_result_at(dev, stamp,
                                            PVG_WAIT_wait_timestamp);
            if (ret) {
               p->failed = true;
               p->message = "a submit with a timestamp failed";
            }
            /* A copy reads the times of the entries before too. */
            if (copies)
               wait_for_queue_times(q);
            /* This submit's times and copies, and those of the submits
             * before it in the commit, all done now. */
            run_times(dev, p, stamp, true);
         }
      }
   }
   if (batch_n > 0) {
      submit_simple_batch(dev, p, batch, batch_n, per_submit, list, seen,
                          written_seen, true);
   }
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
   struct pvg_queue *queued_queue;
   uint64_t queued_value;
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
   struct pvg_event *e = event;
   /* Signalled when every submit before it is done: after the entries the
    * queue's thread has. */
   struct pvg_pending *p = calloc(1, sizeof(*p));
   if (p == NULL) {
      event_signal(event, value);
      return;
   }
   mtx_lock(&e->lock);
   if (value > e->queued_value) {
      e->queued_queue = queue;
      e->queued_value = value;
   }
   mtx_unlock(&e->lock);
   p->event = mtl_retain(event);
   p->value = value;
   add_pending(queue, p);
}

void
mtl_wait_for_event(mtl_command_queue *queue, mtl_event *event, uint64_t value)
{
   struct pvg_event *e = event;
   mtx_lock(&e->lock);
   bool same_queue_pending =
      e->value >= value || (e->queued_queue == queue && e->queued_value >= value);
   mtx_unlock(&e->lock);
   if (same_queue_pending)
      return;
   /* Wait on the CPU when waiting on a signal from a different queue or CPU. */
   uint64_t start = pvg_wait_start();
   event_wait(event, value, UINT64_MAX);
   pvg_wait_end(PVG_WAIT_event_wait_submit, start);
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
   uint64_t start = pvg_wait_start();
   int reached = event_wait(event_handle, value, timeout_ms) ? 1 : 0;
   pvg_wait_end(timeout_ms ? PVG_WAIT_event_wait_block : PVG_WAIT_event_wait_poll,
                start);
   return reached;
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
   if (value >= event->queued_value) {
      event->queued_value = value;
   } else {
      event->queued_queue = NULL;
      event->queued_value = value;
   }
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
