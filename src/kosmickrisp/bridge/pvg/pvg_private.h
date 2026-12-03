/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * KosmicKrisp's bridge for a Linux guest on Apple's paravirtualized graphics
 * device. In place of Metal's calls it writes what the device takes, with
 * tools/pvg-wire (copied into wire/), and hands it to the guest's kernel
 * driver through its interface for programs (wire/pvg_drm.h). The study of
 * the seam is docs/apple-host/kosmickrisp-seam.md of the project that has
 * the wire and the driver; each function here is written as its row says.
 *
 * What the bridge keeps:
 * - A device is one open file of the kernel driver, and so one task on the
 *   host. Objects are named by numbers the bridge hands out.
 * - A heap is one buffer object of the kernel driver and one object of kind
 *   1 over all of it. Buffers are ranges of it. Its GPU address is what the
 *   host writes into the placement list once a submit has named it.
 * - A command buffer is a list of segments, each one wire command buffer,
 *   in memory of the bridge's own; a commit sends them in one submit.
 */

#ifndef PVG_PRIVATE_H
#define PVG_PRIVATE_H 1

#include "kosmickrisp/bridge/mtl_types.h"

#include "util/simple_mtx.h"
#include "util/u_atomic.h"
#include "util/u_dynarray.h"

#include "pvg_counts.h"
#include "pvg_platform.h"
#include "pvg_waits.h"
#include "wire/pvg_wire.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

enum pvg_type {
   PVG_TYPE_DEVICE = 1,
   PVG_TYPE_HEAP,
   PVG_TYPE_BUFFER,
   PVG_TYPE_TEXTURE,
   PVG_TYPE_SAMPLER_DESCRIPTOR,
   PVG_TYPE_SAMPLER,
   PVG_TYPE_COMPILER,
   PVG_TYPE_LIBRARY,
   PVG_TYPE_FUNCTION,
   PVG_TYPE_RENDER_PIPELINE_DESCRIPTOR,
   PVG_TYPE_PIPELINE,
   PVG_TYPE_RENDER_PASS_DESCRIPTOR,
   PVG_TYPE_STENCIL_DESCRIPTOR,
   PVG_TYPE_DEPTH_STENCIL_DESCRIPTOR,
   PVG_TYPE_DEPTH_STENCIL,
   PVG_TYPE_QUEUE,
   PVG_TYPE_COMMAND_ALLOCATOR,
   PVG_TYPE_COMMAND_BUFFER,
   PVG_TYPE_ENCODER,
   PVG_TYPE_ARGUMENT_TABLE_DESCRIPTOR,
   PVG_TYPE_ARGUMENT_TABLE,
   PVG_TYPE_RESIDENCY_SET,
   PVG_TYPE_COMMIT_OPTIONS,
   PVG_TYPE_EVENT,
   PVG_TYPE_FENCE,
   PVG_TYPE_COUNTER_HEAP,
   PVG_TYPE_SURFACE_VIEW,
};

/* Every handle the bridge hands out starts with this. */
struct pvg_object {
   enum pvg_type type;
   int refs;
   void (*destroy)(struct pvg_object *object);
};

void *pvg_object_new(size_t size, enum pvg_type type,
                     void (*destroy)(struct pvg_object *object));

/* Says why something is not done, once for each place, on stderr. */
#define pvg_warn_once(...)                                                     \
   do {                                                                        \
      static bool _warned;                                                     \
      if (!_warned) {                                                          \
         _warned = true;                                                       \
         fprintf(stderr, "kk-pvg: " __VA_ARGS__);                              \
         fprintf(stderr, "\n");                                                \
      }                                                                        \
   } while (0)

extern bool pvg_debug;
#define pvg_log(...)                                                           \
   do {                                                                        \
      if (pvg_debug)                                                           \
         fprintf(stderr, "kk-pvg: " __VA_ARGS__);                              \
   } while (0)

struct pvg_heap;
struct pvg_heap_chunk;

struct pvg_device {
   struct pvg_object base;
   struct pvg_platform *plat;
   uint32_t uapi_version;
   uint32_t max_objects, max_resources, max_buffers;
   uint64_t task_bytes;
   /* The largest buffer object the kernel driver makes: what an allocation
    * and a buffer are told to be at most. */
   uint64_t max_bo_bytes;
   /* How many samplers the Vulkan part may keep at once. */
   uint32_t max_samplers;
   uint64_t allocated; /* bytes of buffer objects made */

   simple_mtx_t lock;
   /* Held from the making of a submit's list until the kernel has taken the
    * submit, and while an object is destroyed. Without it another thread
    * may destroy an object between the two, and the kernel refuses a list
    * that names a number with no object: the device is lost. Taken before
    * `lock`, never inside it. */
   simple_mtx_t submit_lock;
   simple_mtx_t place_lock;
   uint32_t *ids;    /* a bit for each object number in use */
   /* A bit for each number whose object is a buffer or a texture the kernel
    * driver has taken, what a submit's list may name. A descriptor set keeps
    * the numbers of what was written to it, and Vulkan lets the image or
    * buffer go while the set still holds it: such a number has no object, or
    * one of another kind, and must not reach a list. */
   uint32_t *resource_ids;
   /* For each object number, how often it was let go: a command buffer
    * that named it before knows it is another object's now. */
   uint32_t *id_gen;
   uint32_t next_id; /* where the search for a free number starts */

   /* Every heap, for finding a heap from an address, and every texture of
    * kind 2: each submit lists them all. */
   struct util_dynarray heaps;
   struct util_dynarray textures;
   /* Every view of kind 8 over a surface's texture that its maker still
    * has: a render segment names them, for a shader to read the surface
    * (mtl_encoder.c). */
   struct util_dynarray surface_views; /* struct pvg_surface_view * */

   /* One page with an object of kind 1, which a submit that only names
    * new objects writes into, as the fill of tools/pvg-wire's scenes. */
   struct pvg_heap *scratch;

   /* Memory for commands that the bridge sends of its own. */
   uint32_t own_handle;
   void *own_cpu;
   uint64_t own_size;

   /* The number of the last submit, and of the last one known done. On
    * version 1 of the interface, or on the first ring, every submit waits,
    * so the two are the same when a call returns. With a ring of the task's
    * own, version 2's QUEUE returns at once and WAIT waits for a number. */
   bool queued;
   uint64_t stamp, done;
   uint64_t last_time; /* the last timestamp written */

   /* What the device used at most, said at its end with KK_PVG_STATS=1. */
   bool stats;
   uint32_t ids_in_use;
   struct {
      uint32_t ids, resources, segments, chunks, submits, refused;
      uint64_t segment_bytes;
   } most;
   /* A sync_file of the last queued submit, or -1: the fence a semaphore
    * exported as a sync file hands out. */
   int last_fence;
   /* A sync_file the next queued submit waits for in the kernel, or -1
    * (mtl_device_add_fence_in). */
   int fence_in;
   bool fence_in_ok; /* version 3, a ring of the task's own, not switched off */

   /* Library suballocation chunks (mtl_compiler.c). */
   struct util_dynarray lib_chunks;
   simple_mtx_t lib_lock;

   /* Heap suballocation chunks (mtl_heap.c). */
   struct util_dynarray heap_chunks; /* struct pvg_heap_chunk * */
   simple_mtx_t heap_pool_lock;

   /* KK_PVG_TEXTURE_PAGES=1: heaps without pages (mtl_new_heap_pageless),
    * for textures only, each of which lies over `zeroes`. Off unless set,
    * and never on Windows. */
   bool texture_pages_on;
   /* The buffer object of zeroes the next texture of a heap without pages
    * lies over, or NULL: as large as the largest such texture so far. A
    * larger one takes its place when a larger texture comes; a texture keeps
    * the one it was made over. Under heap_pool_lock. */
   struct pvg_heap *zeroes;
   /* Bytes of heaps without pages, of the textures in them (what they would
    * have lain over in guest pages), and of the zeroes, with the most of the
    * first two at once. Atomic. */
   uint64_t pageless_bytes, pageless_most;
   uint64_t spared_bytes, spared_most;
   uint64_t zero_bytes;

   /* Recycled command-buffer BO chunks (mtl_command_queue.c). */
   struct util_dynarray free_cmd_chunks;
   simple_mtx_t cmd_chunk_lock;

   /* Scratch arrays reused during mtl_command_queue_commit (under submit_lock). */
   struct pvg_resource *commit_list;
   uint32_t *commit_seen;
   uint32_t *commit_written_seen;

   /* Depth and stencil states made, each kept and given again for the same
    * description: KosmicKrisp makes one for each draw whose dynamic state
    * changed, and each is an object number of the task's 1024. Past
    * PVG_KEPT_DEPTH_STENCILS those no one else holds are let go. */
   struct util_dynarray depth_stencils; /* struct pvg_depth_stencil * */

   /* Declare-once at commit (pvg_finalize.h): its scratch, and a byte for
    * each object number a render or compute segment ever wrote. */
   struct pvg_finalize_scratch *finalize;
   uint8_t *shader_written;

   /* A render segment names only the views over surfaces its descriptors
    * name, unless KK_PVG_SURFACE_VIEWS=all (mtl_encoder.c, use_surface_views).
    */
   bool surface_views_bound;

   /* A copy of timestamps' results into memory the guest's processor maps is
    * made by the processor, unless KK_PVG_TIME_COPIES=gpu
    * (mtl_command_queue.c, pvg_command_buffer_copy_times). */
   bool cpu_time_copies;

   /* KK_PVG_STATS=path (pvg_stats.c). */
   bool counts_on;
   char *counts_path;
   uint64_t counts[PVG_COUNT_MAX];
};

/* Adds to a count of KK_PVG_STATS=path. */
static inline void
pvg_count(struct pvg_device *dev, enum pvg_count which, uint64_t n)
{
   if (dev->counts_on && n)
      __atomic_add_fetch(&dev->counts[which], n, __ATOMIC_RELAXED);
}

/* pvg_stats.c. pvg_count_submit is called under submit_lock for each
 * command 67. */
void pvg_stats_device_init(struct pvg_device *dev);
void pvg_stats_device_fini(struct pvg_device *dev);
void pvg_count_submit(struct pvg_device *dev, uint32_t segments,
                      uint32_t resources);

#define PVG_KEPT_DEPTH_STENCILS 512
#define PVG_MOST_BUFFERS 128u

/* The longest segment the bridge writes, unless KK_PVG_SEGMENT_BYTES says
 * another. */
#define PVG_SEGMENT_BYTES (128u * 1024u)

/* Counts for KK_PVG_STATS. */
static inline void
pvg_stats_segment(struct pvg_device *dev, uint64_t bytes)
{
   if (bytes > dev->most.segment_bytes)
      dev->most.segment_bytes = bytes;
}

static inline void
pvg_stats_command_buffer(struct pvg_device *dev, uint32_t segments,
                         uint32_t chunks)
{
   if (segments > dev->most.segments)
      dev->most.segments = segments;
   if (chunks > dev->most.chunks)
      dev->most.chunks = chunks;
}

static inline void
pvg_stats_submit(struct pvg_device *dev, uint32_t resources)
{
   dev->most.submits++;
   if (resources > dev->most.resources)
      dev->most.resources = resources;
   if (resources > dev->max_resources)
      dev->most.refused++;
}

/* How far from its heap's start the host writes a pass's visibility results:
 * 32768 of them, Metal's bound on a visibility offset. Results were right
 * below it and 0 from it on, in a heap of 256 KiB, 4 MiB or 8 MiB alike. */
#define PVG_VISIBILITY_BYTES (256ull * 1024)

struct pvg_heap {
   struct pvg_object base;
   struct pvg_device *dev;
   struct pvg_heap *parent;
   struct pvg_heap_chunk *chunk;
   uint64_t parent_offset;
   uint32_t handle; /* the kernel driver's buffer object */
   uint64_t size;
   void *cpu;
   uint32_t id; /* the object of kind 1 over all of it; 0 for a surface */
   uint64_t gpu; /* 0 until a submit named it */
   /* A surface of the kernel driver, a picture the display can show: it
    * does not lie in the task, so it has no object of kind 1 and no GPU
    * address. A texture over it is an object of kind 11. */
   bool surface;
   uint32_t width, height, pitch;
   /* A heap without pages (mtl_new_heap_pageless): a size and nothing else,
    * no buffer object, no number, no address, no mapping. Only textures of
    * kind 2 are made in it, whose content is the host's. */
   bool pageless;
   /* The buffer object of zeroes such textures lie over (`zeroes` of the
    * device): no number, and nothing here writes it. */
   bool zeroes;
};

struct pvg_buffer {
   struct pvg_object base;
   struct pvg_heap *heap;
   uint64_t offset, length;
};

struct pvg_texture {
   struct pvg_object base;
   struct pvg_device *dev;
   struct pvg_heap *heap; /* NULL for a texture that is another's */
   struct pvg_texture *parent;
   /* In a heap without pages: the zeroes the object of kind 2 lies over,
    * kept, and the bytes it would have lain over in the heap. */
   struct pvg_heap *zeroes;
   uint64_t spared;
   uint32_t id;
   /* What a pass or a blit names: the texture's own number, or for a view
    * that is its texture whole, the texture's. Rendering into a view of
    * kind 8 is not seen yet. */
   uint32_t render_id;
   uint64_t resource_id;
   struct pvg_wire_texture desc;
   /* An object of kind 11 over a surface: listed in each submit. The device
    * gives it no resource id, placed or named in useResource (seen
    * 2026-11-26), so a shader reads it through a view of kind 8, which has
    * one once a command has named it (tools/pvg-wire's surface-view-handle):
    * the surface's own pixels as they are when the command runs, whichever
    * file drew them. */
   bool surface;
   /* For a view of kind 8 over a surface's texture: what has its object. */
   struct pvg_surface_view *surface_view;
   /* Depth32Float_Stencil8 is made as two textures (mtl_heap.c): this one
    * the depth in Depth32Float, and its stencil in Stencil8 here. */
   struct pvg_texture *stencil;
   /* Operation 9 over a heap's buffer (mtl_new_texture_with_descriptor_linear):
    * no resource of its own, the heap is. */
   bool linear;
   /* True when the texture may be sampled/read/written by a shader (needs
    * placement/useResource; false for pure attachment-only targets). */
   bool shader_usable;
};

/* The object of a view of kind 8 over a surface's texture. Every render
 * segment names every such view of the device, so a segment may wait to run
 * when the view's maker lets go of it: the object is the view's and each
 * such command buffer's, and is destroyed when the last of them lets go.
 * The view leaves the device's surface_views when its maker lets go, so no
 * later segment names it. */
struct pvg_surface_view {
   struct pvg_object base;
   struct pvg_device *dev;
   uint32_t id;
   struct pvg_texture *texture; /* the surface's texture, kept */
};

struct pvg_sampler {
   struct pvg_object base;
   struct pvg_device *dev;
   uint32_t id;
   uint64_t resource_id;
};

/* What a function of a library is: the library file of one function. */
struct pvg_function {
   struct pvg_object base;
   struct pvg_device *dev;
   uint32_t id; /* 0 when there is no code for it */
};

struct pvg_pipeline {
   struct pvg_object base;
   struct pvg_device *dev;
   uint32_t id; /* 0 when it could not be made */
   /* The host makes a pipeline when a command first names it, and then
    * needs its functions: they stay as long as the pipeline. */
   struct pvg_function *functions[2];
};

struct pvg_depth_stencil {
   struct pvg_object base;
   struct pvg_device *dev;
   uint32_t id;
   struct pvg_wire_depth_stencil wire; /* what it was made from */
};

/* The device's calls, mtl_device.c. */
uint32_t pvg_device_new_id(struct pvg_device *dev);
void pvg_device_free_id(struct pvg_device *dev, uint32_t id);
/* The object of this number is a buffer or a texture, made. */
void pvg_device_mark_resource(struct pvg_device *dev, uint32_t id);

static inline bool
pvg_device_is_resource(struct pvg_device *dev, uint32_t id)
{
   return id < dev->max_objects &&
          (p_atomic_read(&dev->resource_ids[id / 32]) & (1u << (id % 32)));
}

/* Makes an object of a kind whose description has no head, kind 7. */
uint32_t pvg_device_new_state(struct pvg_device *dev, const void *operation,
                              size_t length);
void pvg_device_destroy_object(struct pvg_device *dev, uint32_t id);

/* Has the host make the objects named, by a submit that lists the buffers
 * and textures, names the samplers and the views in a compute segment, and
 * reads their placements: words has one for each, in that order. */
int pvg_device_place(struct pvg_device *dev, const uint32_t *resources,
                     uint32_t resource_count, const uint32_t *samplers,
                     uint32_t sampler_count, const uint32_t *views,
                     uint32_t view_count, uint64_t *words);

/* One segment of a command buffer, as it is handed to the kernel. */
struct pvg_segment {
   uint32_t handle;
   uint64_t offset, size;
};

/* A submit: the resources with their flags and the segments. Returns 0 or a
 * negative errno; on version 1 it returns when the GPU is done. */
int pvg_device_submit(struct pvg_device *dev,
                      const struct pvg_resource *resources,
                      uint32_t resource_count,
                      const struct pvg_segment *segments,
                      uint32_t segment_count, uint64_t *stamp);

/* Waits until submit `stamp` has ended. pvg_device_wait_result_at() asks
 * the kernel driver each time and answers 0, or -EIO when the device refused
 * the submit: its own result, which the kernel driver gives for a number
 * long done too. pvg_device_wait_at() answers 0 at once, with nothing asked,
 * for a number at or below one that some wait came back for, a refused one
 * too: for whoever only needs the host to have let go of the submit's
 * memory. */
int pvg_device_wait_result_at(struct pvg_device *dev, uint64_t stamp,
                              enum pvg_wait site);
int pvg_device_wait_at(struct pvg_device *dev, uint64_t stamp,
                       enum pvg_wait site);
static inline int
pvg_device_wait(struct pvg_device *dev, uint64_t stamp)
{
   return pvg_device_wait_at(dev, stamp, PVG_WAIT_wait_other);
}

/* Finds the heap whose range holds a GPU address. */
struct pvg_heap *pvg_device_heap_at(struct pvg_device *dev, uint64_t address,
                                    uint64_t *offset);

/* The heap's address, placed on first use. */
uint64_t pvg_heap_gpu(struct pvg_heap *heap);

/* Frees library BO pools held by the device. */
void pvg_compiler_destroy_pools(struct pvg_device *dev);

/* Frees heap suballocation pools held by the device. */
void pvg_heap_destroy_pools(struct pvg_device *dev);

/* Frees pooled command-buffer BO chunks held by the device. */
void pvg_cmd_chunk_destroy_pool(struct pvg_device *dev);

/* Batch-places unplaced textures/views in one submit when possible. */
void pvg_place_textures_batch(mtl_texture **textures, uint32_t count);
uint32_t pvg_texture_resource_id(mtl_texture *tex, bool *is_surface);

#endif /* PVG_PRIVATE_H */
