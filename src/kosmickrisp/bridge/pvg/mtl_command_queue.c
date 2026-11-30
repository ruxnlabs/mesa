/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * mtl_command_queue.h, mtl_command_buffer.h, mtl_residency_set.h,
 * mtl_argument_table.h and mtl_sync.h.
 *
 * The queue is the task's ring. A command buffer is a list of segments in
 * memory of its own, which a commit copies into buffer objects of the
 * device's pool (pvg_render.h); the commit is ring command 67 with what the
 * segments name in the resource list, as many segments a submit as the
 * kernel driver takes (segments_per_submit), so a longer one goes as
 * several submits in order. On version 1 of the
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
#include "util/u_math.h"
#include "util/os_time.h"
#include "util/u_atomic.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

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

/* A buffer object for commands, mapped. */
static bool
new_command_bo(struct pvg_device *dev, struct pvg_command_chunk *chunk,
               uint32_t why)
{
   struct drm_pvg_bo_create bo = {.size = PVG_COMMAND_BYTES};
   int ret = pvg_ioctl(dev->fd, DRM_IOCTL_PVG_BO_CREATE, &bo);
   if (ret) {
      pvg_count(dev, bo_refused, 1);
      pvg_scope_event(dev, PVG_E_bo_refused, PVG_NUMS(bo.size, -ret, why));
      return false;
   }
   void *cpu =
      mmap(NULL, bo.size, PROT_READ | PROT_WRITE, MAP_SHARED, dev->fd, bo.offset);
   if (cpu == MAP_FAILED) {
      struct drm_gem_close close_bo = {.handle = bo.handle};
      pvg_ioctl(dev->fd, DRM_IOCTL_GEM_CLOSE, &close_bo);
      return false;
   }
   *chunk = (struct pvg_command_chunk){
      .handle = bo.handle,
      .cpu = cpu,
      .size = bo.size,
   };
   pvg_stats_bo(dev, bo.size);
   pvg_move(dev, command_bytes, bo.size);
   pvg_most(dev, command_bytes_most, pvg_read(dev, command_bytes));
   return true;
}

/* Lets go of a chunk: a buffer object, which the kernel driver keeps in the
 * task for as long as a submit that names it has not ended, or memory. */
static void
free_chunk(struct pvg_device *dev, struct pvg_command_chunk *chunk)
{
   munmap(chunk->cpu, chunk->size);
   if (chunk->handle == 0) {
      pvg_move(dev, command_memory, -(int64_t)chunk->size);
      return;
   }
   struct drm_gem_close close_bo = {.handle = chunk->handle};
   pvg_ioctl(dev->fd, DRM_IOCTL_GEM_CLOSE, &close_bo);
   pvg_stats_bo(dev, -(int64_t)chunk->size);
   pvg_move(dev, command_bytes, -(int64_t)chunk->size);
}

/* The pool. A commit copies its segments into the buffer object the device
 * is filling, one after the other, and a commit after it goes on where it
 * ended: a frame's commits lie in one or two. Each entry of the queue with
 * segments in a buffer object has a hold on it until its submits are done,
 * since the host reads the segments when it runs them; the device has one
 * on the one it fills. With only the device's left it is filled from its
 * start again, and one that is full and let go by all is kept for the next
 * time one is needed, up to PVG_COMMAND_POOL_MOST of them. */
struct pvg_pool_chunk {
   struct pvg_command_chunk chunk;
   uint64_t used;
   uint32_t holds;
   /* A submit that names it may not have ended, its wait having failed: it
    * is not written again. */
   bool spoiled;
};

/* With the pool's lock held. What is to be closed is handed back, to be
 * closed without the lock. */
static struct pvg_pool_chunk *
pool_let_go(struct pvg_device *dev, struct pvg_pool_chunk *pc)
{
   if (--pc->holds) {
      if (pc->holds == 1 && pc == dev->command_fill && !pc->spoiled)
         pc->used = 0;
      return NULL;
   }
   if (pc->spoiled ||
       util_dynarray_num_elements(&dev->command_pool, struct pvg_pool_chunk *) >=
          PVG_COMMAND_POOL_MOST)
      return pc;
   pc->used = 0;
   util_dynarray_append(&dev->command_pool, pc);
   pvg_move(dev, command_pool_bytes, pc->chunk.size);
   return NULL;
}

static void
pool_close(struct pvg_device *dev, struct pvg_pool_chunk *pc)
{
   if (pc == NULL)
      return;
   free_chunk(dev, &pc->chunk);
   free(pc);
}

/* Room for `size` bytes of a segment in the buffer object being filled, or
 * in the next when that one has less: where, and the buffer object, which
 * is the caller's to hold. */
static struct pvg_pool_chunk *
pool_room(struct pvg_device *dev, uint64_t size, uint64_t *offset,
          struct pvg_pool_chunk *held)
{
   struct pvg_pool_chunk *full = NULL;
   if (size > PVG_COMMAND_BYTES)
      return NULL;
   simple_mtx_lock(&dev->command_pool_lock);
   struct pvg_pool_chunk *pc = dev->command_fill;
   if (pc == NULL || pc->spoiled || size > pc->chunk.size - pc->used) {
      if (pc) {
         dev->command_fill = NULL;
         full = pool_let_go(dev, pc);
      }
      if (util_dynarray_num_elements(&dev->command_pool,
                                     struct pvg_pool_chunk *)) {
         pc = util_dynarray_pop(&dev->command_pool, struct pvg_pool_chunk *);
         pvg_move(dev, command_pool_bytes, -(int64_t)pc->chunk.size);
      } else {
         pc = calloc(1, sizeof(*pc));
         if (pc && !new_command_bo(dev, &pc->chunk, 6)) {
            free(pc);
            pc = NULL;
         }
      }
      if (pc) {
         pc->holds = 1;
         dev->command_fill = pc;
      }
   }
   if (pc) {
      *offset = pc->used;
      pc->used += size;
      if (pc != held)
         pc->holds++;
   }
   simple_mtx_unlock(&dev->command_pool_lock);
   pool_close(dev, full);
   return pc;
}

void
pvg_command_pool_fini(struct pvg_device *dev)
{
   if (dev->command_fill)
      pool_close(dev, dev->command_fill);
   dev->command_fill = NULL;
   util_dynarray_foreach(&dev->command_pool, struct pvg_pool_chunk *, pc) {
      pvg_move(dev, command_pool_bytes, -(int64_t)(*pc)->chunk.size);
      pool_close(dev, *pc);
   }
   util_dynarray_fini(&dev->command_pool);
}

static void
command_buffer_destroy(struct pvg_object *object)
{
   struct pvg_command_buffer *cmd = (struct pvg_command_buffer *)object;
   if (cmd->used_counted)
      pvg_move(cmd->dev, command_memory_used, -(int64_t)cmd->used_counted);
   util_dynarray_foreach(&cmd->chunks, struct pvg_command_chunk, chunk)
      free_chunk(cmd->dev, chunk);
   util_dynarray_fini(&cmd->chunks);
   mtl_release(cmd->args);
   util_dynarray_fini(&cmd->segments);
   util_dynarray_fini(&cmd->uses);
   util_dynarray_fini(&cmd->names);
   util_dynarray_fini(&cmd->stamps);
   util_dynarray_fini(&cmd->cuts);
   util_dynarray_fini(&cmd->written);
   pvg_command_buffer_release_held(cmd);
   util_dynarray_fini(&cmd->held);
   pvg_command_buffer_pipelines_sent(cmd, 0);
   util_dynarray_fini(&cmd->pipelines);
}

/* One more chunk for a command buffer's segments: memory of the process's,
 * which costs what is written of it, or with the pool switched off a buffer
 * object. */
static bool
add_chunk(struct pvg_command_buffer *cmd)
{
   struct pvg_device *dev = cmd->dev;
   struct pvg_command_chunk chunk;
   if (dev->command_pool_on) {
      void *cpu = mmap(NULL, PVG_COMMAND_BYTES, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      if (cpu == MAP_FAILED)
         return false;
      chunk = (struct pvg_command_chunk){.cpu = cpu, .size = PVG_COMMAND_BYTES};
      pvg_move(dev, command_memory, chunk.size);
   } else if (!new_command_bo(dev, &chunk, 4)) {
      return false;
   }
   util_dynarray_append(&cmd->chunks, chunk);
   return true;
}

static struct pvg_command_chunk *
chunk_at(struct pvg_command_buffer *cmd, uint32_t i)
{
   return util_dynarray_element(&cmd->chunks, struct pvg_command_chunk, i);
}

/* What a command buffer wrote since its begin, for command_memory_used:
 * memory of the process's only, as command_memory. */
static void
count_used(struct pvg_command_buffer *cmd)
{
   if (!cmd->dev->command_pool_on)
      return;
   uint64_t now = cmd->written_before + (cmd->wire.bytes ? cmd->wire.used : 0);
   if (now != cmd->used_counted) {
      pvg_move(cmd->dev, command_memory_used,
               (int64_t)now - (int64_t)cmd->used_counted);
      cmd->used_counted = now;
   }
}

/* Gives back the memory a command buffer writes in that its last recording
 * did not need, at a begin: the chunks after the last it wrote are
 * unmapped, and the pages of that one after what it wrote, written by an
 * earlier recording, go back by MADV_DONTNEED when they are
 * PVG_COMMAND_GIVE_MOST bytes or more. A command buffer that writes as much
 * every time makes no system call; one that wrote less than before pays
 * one munmap a chunk it no longer needs and at most one madvise, once.
 * `all` unmaps every chunk: the command buffer goes back to the Vulkan
 * pool's free list, and a begin maps its first chunk again when a segment
 * asks for room.
 *
 * Nothing reads the memory after a commit (it copies the segments into the
 * pool's buffer objects), so it can go while a submit of it runs; buffer
 * objects of its own (KK_PVG_COMMAND_POOL=0) are the host's to read and are
 * kept, as with KK_PVG_COMMAND_KEEP=1. The pages read as zero after
 * MADV_DONTNEED, and the wire zeroes what it takes anyway. */
static void
give_back(struct pvg_command_buffer *cmd, bool all)
{
   struct pvg_device *dev = cmd->dev;
   uint32_t count =
      util_dynarray_num_elements(&cmd->chunks, struct pvg_command_chunk);
   uint32_t used = cmd->wire.bytes ? cmd->chunk + 1 : 0;
   if (used)
      chunk_at(cmd, cmd->chunk)->used = cmd->wire.used;
   for (uint32_t i = 0; i < used; i++) {
      struct pvg_command_chunk *chunk = chunk_at(cmd, i);
      chunk->dirty = MAX2(chunk->dirty, chunk->used);
   }

   if (dev->command_pool_on && !dev->command_keep) {
      uint32_t keep = MIN2(all ? 0 : MAX2(used, 1), count);
      for (uint32_t i = keep; i < count; i++) {
         free_chunk(dev, chunk_at(cmd, i));
         pvg_count(dev, command_memory_given, 1);
      }
      cmd->chunks.size = keep * sizeof(struct pvg_command_chunk);
      if (keep) {
         static uint64_t page;
         if (page == 0)
            page = (uint64_t)sysconf(_SC_PAGESIZE);
         struct pvg_command_chunk *last = chunk_at(cmd, keep - 1);
         uint64_t from = keep == used ? align64(last->used, page) : 0;
         if (last->dirty > from &&
             last->dirty - from >= PVG_COMMAND_GIVE_MOST) {
            if (madvise((uint8_t *)last->cpu + from, last->dirty - from,
                        MADV_DONTNEED) == 0)
               last->dirty = from;
            pvg_count(dev, command_memory_given, 1);
         }
      }
      if (keep < used) {
         cmd->chunk = 0;
         pvg_wire_init(&cmd->wire, NULL, 0);
      }
   }

   util_dynarray_foreach(&cmd->chunks, struct pvg_command_chunk, chunk)
      chunk->used = 0;
   cmd->written_before = 0;
   if (cmd->used_counted) {
      pvg_move(dev, command_memory_used, -(int64_t)cmd->used_counted);
      cmd->used_counted = 0;
   }
}

void
mtl_command_buffer_give_back(mtl_command_buffer *command_buffer)
{
   struct pvg_command_buffer *cmd = command_buffer;
   give_back(cmd, true);
   util_dynarray_clear(&cmd->segments);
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
   util_dynarray_init(&cmd->names, NULL);
   util_dynarray_init(&cmd->stamps, NULL);
   util_dynarray_init(&cmd->cuts, NULL);
   util_dynarray_init(&cmd->written, NULL);
   util_dynarray_init(&cmd->held, NULL);
   util_dynarray_init(&cmd->pipelines, NULL);
   /* Memory is mapped when the first segment asks for room; a buffer
    * object of its own it has from the start, as it always had. */
   if (!dev->command_pool_on && !add_chunk(cmd)) {
      mtl_release(cmd);
      return NULL;
   }
   pvg_wire_init(&cmd->wire, NULL, 0);
   return cmd;
}

void
mtl_begin_command_buffer(mtl_command_buffer *command_buffer,
                         mtl_command_allocator *allocator)
{
   struct pvg_command_buffer *cmd = command_buffer;
   /* The host reads the segments of a buffer object of the command
    * buffer's own when it runs them: they are written again only once the
    * last submit of them is done. So are its draws' arguments, and what it
    * holds is let go below. */
   int waited = pvg_device_wait(cmd->dev, cmd->last_stamp);
   /* A wait that failed is not a submit that ended. The queue's thread
    * meets the same number and takes the device for lost; said here too,
    * since this thread goes on to write. */
   if (waited)
      pvg_scope_event(cmd->dev, PVG_E_wait_failed,
                      PVG_NUMS(cmd->last_stamp, -waited));
   give_back(cmd, false);
   /* No memory until a segment asks for room, which gives the first chunk. */
   cmd->chunk = 0;
   pvg_wire_init(&cmd->wire, NULL, 0);
   util_dynarray_clear(&cmd->segments);
   util_dynarray_clear(&cmd->uses);
   util_dynarray_clear(&cmd->stamps);
   util_dynarray_clear(&cmd->cuts);
   cmd->pieces = 0;
   cmd->named_apart = false;
   cmd->open_uses = 0;
   cmd->args_used = 0;
   cmd->failed = false;
   memset(cmd->reach, 0, sizeof(cmd->reach));
   memset(cmd->reach_pass, 0, sizeof(cmd->reach_pass));
   cmd->reach_whole = 0;
   cmd->reach_whole_pass = 0;
   cmd->reach_whole_ever = 0;
   cmd->once_segment = UINT32_MAX;
   cmd->once_listed = UINT32_MAX;
   cmd->listed_by = 0;
   cmd->cut = 0;
   cmd->reach_serial++;
   util_dynarray_clear(&cmd->written);
   pvg_command_buffer_release_held(cmd);
   /* Named and never committed. */
   pvg_command_buffer_pipelines_sent(cmd, 0);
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
   /* The next chunk, which is empty: the first when the wire has none. */
   uint32_t next = cmd->wire.bytes ? cmd->chunk + 1 : 0;
   if (next ==
          util_dynarray_num_elements(&cmd->chunks, struct pvg_command_chunk) &&
       !add_chunk(cmd)) {
      pvg_fault(cmd->dev, PVG_E_segments_no_memory, PVG_NUMS(bytes),
                "no memory for a command buffer's next segments");
      cmd->failed = true;
      return false;
   }
   if (cmd->wire.bytes) {
      chunk_at(cmd, cmd->chunk)->used = cmd->wire.used;
      cmd->written_before += cmd->wire.used;
   }
   cmd->chunk = next;
   struct pvg_command_chunk *chunk = chunk_at(cmd, cmd->chunk);
   pvg_wire_init(&cmd->wire, chunk->cpu, chunk->size);
   count_used(cmd);
   if (next)
      pvg_log("a command buffer goes on in buffer object %u, its %u.\n",
              chunk->handle, cmd->chunk + 1);
   return true;
}

int
pvg_name_once(void)
{
   static int once = -1;
   if (once < 0) {
      const char *value = getenv("KK_PVG_NAME_ONCE");
      once = value && value[0] >= '0' && value[0] <= '2' ? value[0] - '0'
                                                         : PVG_NAME_ONCE;
   }
   return once;
}

/* The most segments a submit has: what the kernel driver says it takes,
 * 16 for long and 90 since it counts the ring's room, and no more than the
 * bridge's own arrays hold. Each submit carries the whole list and is
 * waited for by the next, and a segment that names every texture names
 * them again in each submit, so a command buffer of some hundred segments
 * is better off in few. KK_PVG_SEGMENTS=N holds it to N, 16 as before. */
static uint32_t
segments_per_submit(const struct pvg_device *dev)
{
   static int asked = -1;
   if (asked < 0) {
      const char *value = getenv("KK_PVG_SEGMENTS");
      long n = value ? strtol(value, NULL, 10) : 0;
      asked = n >= 1 && n <= PVG_MOST_SEGMENTS ? n : PVG_MOST_SEGMENTS;
   }
   return MAX2(MIN2(dev->max_buffers, (uint32_t)asked), 1);
}

/* The segments of the submit that begins at segment `s`, of at most
 * `most`: a submit ends where a timestamp is, and before a segment the
 * writer asked a new one for (pvg_command_buffer_cut_here). */
static uint32_t
segments_to_stamp(struct pvg_command_buffer *cmd, uint32_t s, uint32_t most,
                  bool *timed)
{
   uint32_t n = most;
   util_dynarray_foreach(&cmd->cuts, uint32_t, c) {
      if (*c > s && *c < s + n)
         n = *c - s;
   }
   util_dynarray_foreach(&cmd->stamps, struct pvg_time_write, t) {
      if (t->segments > s && t->segments <= s + n) {
         n = t->segments - s;
         *timed = true;
      }
   }
   return n;
}

uint32_t
pvg_command_buffer_cut(struct pvg_command_buffer *cmd, uint32_t segment)
{
   /* Timestamps come in the order of the segments, so a submit that began
    * before `segment` ends where it did when its own segments were asked
    * for. */
   for (;;) {
      bool timed = false;
      uint32_t n = segments_to_stamp(cmd, cmd->cut,
                                     segments_per_submit(cmd->dev), &timed);
      if (segment < cmd->cut + n)
         return cmd->cut;
      cmd->cut += n;
   }
}

uint32_t
pvg_command_buffer_per_submit(const struct pvg_command_buffer *cmd)
{
   return segments_per_submit(cmd->dev);
}

uint32_t
pvg_command_buffer_slots(struct pvg_command_buffer *cmd, uint32_t segment)
{
   return pvg_command_buffer_cut(cmd, segment) +
          segments_per_submit(cmd->dev) - segment;
}

bool
pvg_command_buffer_cut_here(struct pvg_command_buffer *cmd)
{
   uint32_t index =
      util_dynarray_num_elements(&cmd->segments, struct pvg_command_segment);
   if (pvg_command_buffer_cut(cmd, index) == index)
      return false;
   util_dynarray_append(&cmd->cuts, index);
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
pvg_command_buffer_segment_end(struct pvg_command_buffer *cmd,
                               enum pvg_segment_kind kind)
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
                                           .chunk = cmd->chunk,
                                           .first_use = first,
                                           .use_count = uses - first,
                                           .kind = kind,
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
   } else {
      /* KosmicKrisp adds one. A handler dropped is a submit that is never
       * reported done. */
      pvg_fault(NULL, PVG_E_feedback_handler_dropped,
                PVG_NUMS(PVG_MOST_HANDLERS),
                "a commit's options take %u feedback handlers and one more "
                "was added: it is never called",
                PVG_MOST_HANDLERS);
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
   /* The pool's buffer objects its submits' segments were copied into,
    * each held until the stamps are done. */
   struct util_dynarray chunks; /* struct pvg_pool_chunk * */
   /* Not a commit's entry but a gate: the queue's thread sleeps here until
    * this event has the value, and what lies behind is held back. */
   struct pvg_event *gate;
   uint64_t gate_value;
   /* Or a commit held back behind a gate: its command buffers, which the
    * queue's thread commits when it comes to it (`options` above). */
   mtl_command_buffer **held;
   uint32_t held_count;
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
   /* Gates and commits held back on the list that the thread has yet to
    * pass or send: while there are any, a commit is held back behind them,
    * so that the queue's submits keep their order. */
   uint32_t held;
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

/* Copies a segment out of a command buffer's memory into the pool's
 * buffer object that is being filled, on which the entry takes a hold if it
 * has none, and says where the segment lies now. */
static bool
copy_segment(struct pvg_device *dev, struct pvg_pending *p, const void *bytes,
             struct pvg_segment *segment)
{
   uint32_t count =
      util_dynarray_num_elements(&p->chunks, struct pvg_pool_chunk *);
   /* A buffer object the entry holds is not in the pool, so the one being
    * filled is its last or none of its. */
   struct pvg_pool_chunk *last =
      count ? *util_dynarray_element(&p->chunks, struct pvg_pool_chunk *,
                                     count - 1)
            : NULL;
   uint64_t offset = 0;
   struct pvg_pool_chunk *pc = pool_room(dev, segment->size, &offset, last);
   if (pc == NULL)
      return false;
   if (pc != last)
      util_dynarray_append(&p->chunks, pc);
   memcpy((uint8_t *)pc->chunk.cpu + offset, bytes, segment->size);
   segment->handle = pc->chunk.handle;
   segment->offset = offset;
   return true;
}

/* An entry lets go of its buffer objects when its submits have ended. One
 * whose submit may not have ended, the wait having failed, is not written
 * again: it is closed when all have let go, and the kernel driver keeps it
 * for the submit. */
static void
chunks_back(struct pvg_device *dev, struct pvg_pending *p, bool ended)
{
   util_dynarray_foreach(&p->chunks, struct pvg_pool_chunk *, pc) {
      simple_mtx_lock(&dev->command_pool_lock);
      if (!ended)
         (*pc)->spoiled = true;
      struct pvg_pool_chunk *gone = pool_let_go(dev, *pc);
      simple_mtx_unlock(&dev->command_pool_lock);
      pool_close(dev, gone);
   }
   util_dynarray_fini(&p->chunks);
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
complete(struct pvg_queue *queue, struct pvg_pending *p, bool timed)
{
   struct pvg_device *dev = queue->dev;
   enum mtl_command_queue_error error =
      p->failed ? MTL_COMMAND_QUEUE_ERROR_INTERNAL : MTL_COMMAND_QUEUE_ERROR_NONE;
   const char *message = p->message;
   enum pvg_scope_code cause = p->cause;
   uint64_t at = p->cause_stamp;
   bool ended = true;
   util_dynarray_foreach(&p->stamps, uint64_t, stamp) {
      /* The submit's own result: another thread's wait for this number or
       * a later one may have come back first, and a refusal is not to be
       * lost with it. */
      int ret = pvg_device_wait_result(dev, *stamp);
      pvg_log("submit %llu done: %d\n", (unsigned long long)*stamp, ret);
      if (ret && ret != -EIO)
         ended = false;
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
   /* The entry's timestamps are written: a commit that waits for them
    * goes on now, before the entry's callbacks run. A callback of the
    * Vulkan part takes its queue's mutex, which a thread holds while it
    * commits a command buffer recorded anew, and that commit waits here
    * (wait_for_times): told only after the callbacks, the two would wait
    * for each other for ever. */
   if (timed) {
      mtx_lock(&queue->lock);
      queue->timed--;
      cnd_broadcast(&queue->changed);
      mtx_unlock(&queue->lock);
   }
   chunks_back(dev, p, ended);
   finish(p, error, message);
}

static bool event_wait(struct pvg_event *event, uint64_t value,
                       uint64_t timeout_ms);
static void commit_now(struct pvg_queue *q, mtl_command_buffer **command_buffers,
                       uint32_t count, mtl_commit_options *options,
                       bool in_thread);

/* The queue's thread at a gate: it sleeps until the event has the value. A
 * queue that is given back with the value never there goes on, so that its
 * end does not wait for ever. */
static void
pass_gate(struct pvg_queue *queue, struct pvg_pending *p)
{
   uint64_t start = os_time_get_nano();
   for (;;) {
      if (event_wait(p->gate, p->gate_value, 100))
         break;
      mtx_lock(&queue->lock);
      bool stop = queue->stop;
      mtx_unlock(&queue->lock);
      if (stop)
         break;
   }
   pvg_count(queue->dev, event_wait_queue_ns, os_time_get_nano() - start);
   mtl_release(p->gate);
}

/* And at a commit held back behind one. */
static void
send_held(struct pvg_queue *queue, struct pvg_pending *p)
{
   commit_now(queue, p->held, p->held_count, p->options, true);
   for (uint32_t i = 0; i < p->held_count; i++)
      mtl_release(p->held[i]);
   free(p->held);
   mtl_release(p->options);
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
      if (p->gate || p->held) {
         mtx_unlock(&queue->lock);
         if (p->gate)
            pass_gate(queue, p);
         else
            send_held(queue, p);
         free(p);
         mtx_lock(&queue->lock);
         queue->held--;
         cnd_broadcast(&queue->changed);
         continue;
      }
      bool timed = util_dynarray_num_elements(&p->times,
                                              struct pvg_pending_time) > 0;
      mtx_unlock(&queue->lock);
      complete(queue, p, timed);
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
      complete(queue, p, false);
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
   bool sleeps = queue->timed > 0;
   uint64_t start = sleeps ? os_time_get_nano() : 0;
   struct pvg_scope_wait *in =
      sleeps ? pvg_wait_begin(queue->dev, PVG_W_timestamps, 0) : NULL;
   while (queue->timed)
      cnd_wait(&queue->changed, &queue->lock);
   pvg_wait_end(queue->dev, in);
   mtx_unlock(&queue->lock);
   if (sleeps) {
      pvg_count(queue->dev, times_waits, 1);
      pvg_count(queue->dev, times_wait_ns, os_time_get_nano() - start);
   }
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
 * whole and is not to be sent. `heaps` is how many of them are heaps, the
 * others being textures. */
static uint32_t
list_resources(struct pvg_device *dev, struct pvg_command_buffer *cmd,
               uint32_t first, uint32_t count, struct drm_pvg_resource *list,
               uint32_t most, uint32_t *seen, uint32_t *heaps)
{
   uint32_t n = 0;
   *heaps = 0;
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
            /* Written by one segment is written for the submit. One that
             * only reads adds nothing, and is not looked for: every
             * segment of a command buffer that names all the device has
             * says the same some thousand again. */
            for (uint32_t i = 0; use->flags && i < MIN2(n, most); i++) {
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
         if (dev->id_kind[use->id] == PVG_ID_HEAP)
            (*heaps)++;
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

/* An entry made by a commit goes to the queue's thread; one the thread made
 * itself, for a commit held back, is finished by it there and then, before
 * what lies behind it on the list. */
static void
hand_over(struct pvg_queue *q, struct pvg_pending *p, bool in_thread)
{
   if (in_thread)
      complete(q, p, false);
   else
      add_pending(q, p);
}

void
mtl_command_queue_commit(mtl_command_queue *queue,
                         mtl_command_buffer **command_buffers, uint32_t count,
                         mtl_commit_options *options)
{
   struct pvg_queue *q = queue;
   /* Behind a gate (mtl_wait_for_event) the commit is the queue's thread's
    * to make: the command buffers are kept as they are until then, as a
    * program may not touch one that is pending. */
   if (q->has_thread) {
      mtx_lock(&q->lock);
      struct pvg_pending *p = q->held ? calloc(1, sizeof(*p)) : NULL;
      if (p)
         p->held = malloc(sizeof(*p->held) * MAX2(count, 1));
      if (p && p->held) {
         for (uint32_t i = 0; i < count; i++)
            p->held[i] = mtl_retain(command_buffers[i]);
         p->held_count = count;
         p->options = mtl_retain(options);
         list_addtail(&p->link, &q->pending);
         q->held++;
         cnd_broadcast(&q->changed);
         mtx_unlock(&q->lock);
         pvg_count(q->dev, commits_held, 1);
         return;
      }
      /* With no memory for that it is sent now, out of its order. */
      free(p);
      mtx_unlock(&q->lock);
   }
   commit_now(q, command_buffers, count, options, false);
}

void
mtl_command_queue_flush_held(mtl_command_queue *queue)
{
   struct pvg_queue *q = queue;
   if (!q->has_thread)
      return;
   mtx_lock(&q->lock);
   while (q->held)
      cnd_wait(&q->changed, &q->lock);
   mtx_unlock(&q->lock);
}

static void
commit_now(struct pvg_queue *q, mtl_command_buffer **command_buffers,
           uint32_t count, mtl_commit_options *options, bool in_thread)
{
   struct pvg_device *dev = q->dev;
   uint64_t commit_start = os_time_get_nano();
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
      hand_over(q, p, in_thread);
      return;
   }
   p->options = mtl_retain(options);
   /* What is sent now may read timestamps the queue's thread has yet to
    * write; the thread itself has written those of every entry before. */
   if (!in_thread)
      wait_for_times(q);

   for (uint32_t c = 0; c < count; c++) {
      struct pvg_command_buffer *cmd = command_buffers[c];
      uint32_t segment_count =
         util_dynarray_num_elements(&cmd->segments, struct pvg_command_segment);
      uint32_t chunk_count = cmd->wire.bytes ? cmd->chunk + 1 : 0;
      pvg_log("commit: a command buffer of %u segments in %u buffer objects%s\n",
              segment_count, chunk_count, cmd->failed ? ", failed" : "");
      pvg_most(dev, segments_most, segment_count);
      pvg_most(dev, chunks_most, chunk_count);
      pvg_count(dev, command_buffers, 1);
      count_used(cmd);
      if (cmd->reach_whole_ever) {
         pvg_count(dev, whole, 1);
         /* The kinds' counters lie in the order of the kinds. */
         static_assert(PVG_N_whole_address - PVG_N_whole_kernel ==
                          MTL_REACH_KINDS - 1,
                       "a counter for each kind");
         for (unsigned k = 0; k < MTL_REACH_KINDS; k++) {
            if (cmd->reach_whole_ever & (1u << k))
               p_atomic_inc(pvg_counter(&dev->scope, PVG_N_whole_kernel + k));
         }
      }
      if (cmd->failed) {
         p->failed = true;
         p->message = "the bridge could not write a command";
         p->cause = PVG_E_command_not_written;
         pvg_scope_event(dev, p->cause, PVG_NUMS(0));
         pvg_command_buffer_pipelines_sent(cmd, 0);
         continue;
      }
      uint32_t per_submit = segments_per_submit(dev);
      /* Timestamps before any segment: now. */
      util_dynarray_foreach(&cmd->stamps, struct pvg_time_write, t) {
         if (t->segments == 0)
            *t->cpu = next_time(dev);
      }
      bool stopped = false;
      for (uint32_t s = 0; s < segment_count && !stopped;) {
         /* A submit ends where a timestamp is. */
         bool timed = false;
         uint32_t n = segments_to_stamp(
            cmd, s, MIN2(per_submit, segment_count - s), &timed);
         /* The list is made and handed to the kernel with no object
          * destroyed in between: list_resources leaves out what was let go
          * before, and what is let go after is the kernel's to hold. */
         uint64_t lock_asked = os_time_get_nano();
         simple_mtx_lock(&dev->submit_lock);
         uint64_t lock_had = os_time_get_nano();
         pvg_count(dev, submit_lock_wait_ns, lock_had - lock_asked);
         uint32_t heaps;
         uint32_t resources = list_resources(dev, cmd, s, n, list,
                                             dev->max_resources, seen, &heaps);
         /* More than the device takes in one submit: fewer segments name
          * fewer, and what is left goes in the submits after. A desktop's X
          * server names some hundreds in a frame of many windows.
          * KK_PVG_SPLIT=0 leaves the submit whole, to be refused. */
         while (resources > dev->max_resources && n > 1 && split_submits()) {
            n /= 2;
            pvg_count(dev, submits_split, 1);
            resources = list_resources(dev, cmd, s, n, list,
                                       dev->max_resources, seen, &heaps);
            timed = false;
            util_dynarray_foreach(&cmd->stamps, struct pvg_time_write, t) {
               if (t->segments == s + n)
                  timed = true;
            }
         }
         pvg_count(dev, submits, 1);
         pvg_most(dev, resources_most, resources);
         if (resources > PVG_LIST_SHORT && resources <= dev->max_resources)
            pvg_count(dev, submits_long, 1);
         if (resources > dev->max_resources) {
            simple_mtx_unlock(&dev->submit_lock);
            /* A short list would leave out what a segment names: the rest
             * of the command buffer is not sent. What the segments are says
             * where the names came from: a blit's from its copies, a render
             * or a compute segment's from what its shaders reach. */
            uint32_t kinds = 0;
            for (uint32_t i = 0; i < n; i++)
               kinds |= util_dynarray_element(&cmd->segments,
                                              struct pvg_command_segment,
                                              s + i)
                           ->kind;
            pvg_count(dev, submits_not_sent, 1);
            pvg_fault(dev, PVG_E_submit_not_sent,
                      PVG_NUMS(n, resources, dev->max_resources, kinds, heaps),
                      "%u segments of a submit name %u resources, and "
                      "the device takes %u: it is not sent (1 render, 2 "
                      "compute, 4 blit: %u; %u of the names are heaps, the "
                      "others textures)",
                      n, resources, dev->max_resources, kinds, heaps);
            p->cause = PVG_E_submit_not_sent;
            p->failed = true;
            p->message = "a submit names more resources than the device takes";
            stopped = true;
            break;
         }
         /* A segment that left every texture to an earlier one has to be
          * in the submit of the one that lists them, and is, as the
          * submits are cut where the segment's writer saw them cut; not
          * after a submit was halved. Its shaders would read zeroes. */
         uint32_t orphan = UINT32_MAX;
         for (uint32_t i = 0; i < n; i++) {
            const struct pvg_command_segment *segment = util_dynarray_element(
               &cmd->segments, struct pvg_command_segment, s + i);
            if (segment->listed_by && segment->listed_by - 1 < s) {
               orphan = s + i;
               break;
            }
         }
         if (orphan != UINT32_MAX) {
            simple_mtx_unlock(&dev->submit_lock);
            pvg_count(dev, submits_not_sent, 1);
            pvg_fault(dev, PVG_E_names_in_other_submit,
                      PVG_NUMS(orphan, s, n, resources),
                      "segment %u leaves its textures to a segment before "
                      "its submit, which begins at %u: it is not sent",
                      orphan, s);
            p->cause = PVG_E_names_in_other_submit;
            p->failed = true;
            p->message = "a segment's names lie in another submit";
            stopped = true;
            break;
         }
         /* The segments as they lie in buffer objects: the command
          * buffer's own, or the pool's, into which they are copied here. */
         struct pvg_segment segments[PVG_MOST_SEGMENTS];
         bool copied = true;
         for (uint32_t i = 0; i < n && copied; i++) {
            struct pvg_command_segment *segment = util_dynarray_element(
               &cmd->segments, struct pvg_command_segment, s + i);
            segments[i] = segment->segment;
            if (segments[i].handle == 0)
               copied = copy_segment(
                  dev, p,
                  (uint8_t *)chunk_at(cmd, segment->chunk)->cpu +
                     segment->segment.offset,
                  &segments[i]);
         }
         if (!copied) {
            simple_mtx_unlock(&dev->submit_lock);
            pvg_fault(dev, PVG_E_commit_no_segments, PVG_NUMS(n, s),
                      "no buffer object for the %u segments of a submit: it "
                      "is not sent",
                      n);
            p->cause = PVG_E_commit_no_segments;
            p->failed = true;
            p->message = "no buffer object for a submit's segments";
            stopped = true;
            break;
         }
         uint64_t stamp = 0;
         int ret =
            pvg_device_submit(dev, list, resources, segments, n, &stamp);
         simple_mtx_unlock(&dev->submit_lock);
         pvg_count(dev, submit_lock_held_ns, os_time_get_nano() - lock_had);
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
            uint64_t times_start = os_time_get_nano();
            ret = pvg_device_wait_result(dev, stamp);
            pvg_count(dev, times_waits, 1);
            pvg_count(dev, times_wait_ns, os_time_get_nano() - times_start);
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
      /* The pipelines it was the first to name are the host's once its
       * last submit is done; none of them if anything was held back. */
      pvg_command_buffer_pipelines_sent(
         cmd, p->failed || segment_count == 0 ? 0 : cmd->last_stamp);
   }
   free(seen);
   free(list);
   hand_over(q, p, in_thread);
   if (!in_thread)
      pvg_count(dev, commit_ns, os_time_get_nano() - commit_start);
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
   /* The highest value a signal for which is on a queue's list, and the
    * device of that queue (only compared): the submits before that signal
    * are in the device's ring, so one sent now runs after them. */
   uint64_t queued;
   const struct pvg_device *ring;
   /* The queue on whose list that signal lies behind commits held back,
    * or NULL: those are not in the ring yet, and only that queue's own
    * submits are sure to go after them. */
   const struct pvg_queue *held_by;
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
   /* An event has no device: the wait is said in the file of one there is. */
   struct pvg_scope_wait *in =
      event->value < value ? pvg_wait_begin(NULL, PVG_W_event, value) : NULL;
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
   pvg_wait_end(NULL, in);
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
   struct pvg_event *e = event;
   struct pvg_queue *q = queue;
   mtx_lock(&q->lock);
   bool behind_held = q->held > 0;
   mtx_unlock(&q->lock);
   mtx_lock(&e->lock);
   if (value > e->queued) {
      e->queued = value;
      e->ring = q->dev;
      e->held_by = behind_held ? q : NULL;
   }
   mtx_unlock(&e->lock);
   add_pending(queue, p);
}

/* KK_PVG_EVENT_WAIT=caller: a vkQueueSubmit sleeps until each event it
 * waits for has its value, as before. */
static bool
event_wait_in_caller(void)
{
   static int caller = -1;
   if (caller < 0) {
      const char *value = getenv("KK_PVG_EVENT_WAIT");
      caller = value && strcmp(value, "caller") == 0;
   }
   return caller;
}

void
mtl_wait_for_event(mtl_command_queue *queue, mtl_event *event, uint64_t value)
{
   /* A queue that waits: the next submit is sent after the value is there.
    * Upstream's Metal call returns at once and the queue holds the submit
    * back. Here the ring does, where it can: when the signal for the value
    * is on a queue's list of this device, the submits it stands behind were
    * handed to the kernel before, and the ring runs its submits in their
    * order, so the next one is sent now and runs after them. That is a
    * frame's chain (the present's submit behind the frame's last, each
    * submit behind the one before), and the thread in vkQueueSubmit no
    * longer sleeps for the GPU there.
    *
    * A value nothing in the ring signals (a wait before its signal, a
    * value the program sets itself, another device's queue) is a gate on
    * the queue's list: its thread sleeps there, the commits that come
    * while it does are held back behind it and sent by the thread in
    * their order (mtl_command_queue_commit), and the signals behind them
    * follow as ever. So a thread that waits for what it signals later
    * itself gets to do so.
    *
    * KK_PVG_EVENT_WAIT=caller, or a queue with no thread: the caller
    * sleeps, as before, and is counted. */
   struct pvg_queue *q = queue;
   struct pvg_event *e = event;
   bool queue_waits = !event_wait_in_caller() && q->has_thread;
   mtx_lock(&e->lock);
   bool there = e->value >= value;
   bool ordered = !there && queue_waits && e->queued >= value &&
                  e->ring == q->dev && (e->held_by == NULL || e->held_by == q);
   mtx_unlock(&e->lock);
   if (there)
      return;
   if (ordered) {
      pvg_count(q->dev, event_waits_ordered, 1);
      return;
   }
   struct pvg_pending *gate = queue_waits ? calloc(1, sizeof(*gate)) : NULL;
   if (gate) {
      gate->gate = mtl_retain(event);
      gate->gate_value = value;
      mtx_lock(&q->lock);
      list_addtail(&gate->link, &q->pending);
      q->held++;
      cnd_broadcast(&q->changed);
      mtx_unlock(&q->lock);
      pvg_count(q->dev, event_waits_queue, 1);
      return;
   }
   uint64_t start = os_time_get_nano();
   event_wait(event, value, UINT64_MAX);
   uint64_t waited = os_time_get_nano() - start;
   pvg_count(q->dev, event_waits_submit, 1);
   pvg_count(q->dev, event_wait_submit_ns, waited);
   pvg_most(q->dev, event_wait_submit_ns_most, waited);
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
   if (binding >= PVG_TABLE_BINDINGS) {
      /* KosmicKrisp uses three. */
      pvg_fault(t->dev, PVG_E_table_binding_dropped,
                PVG_NUMS(binding, PVG_TABLE_BINDINGS),
                "an address for binding %u of an argument table, which has "
                "%u: dropped",
                binding, PVG_TABLE_BINDINGS);
      return;
   }
   /* An address of 0 is one that a heap never placed answers, and a draw
    * leaves such a binding as it was (sync_table). It is not said as a
    * fault: KosmicKrisp sets 0 for a binding with nothing bound all the
    * time (Steam's web helper 26551 times in two minutes, the game 320 in
    * one), so the code table_address_zero is no longer raised. */
   t->addresses[binding] = address;
}
