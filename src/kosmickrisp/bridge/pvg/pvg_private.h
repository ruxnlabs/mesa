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
 *   host writes into the placement list once a submit has named it. A small
 *   heap is a piece of a slab, a heap of the bridge's own that several
 *   share: its number is the slab's, and what it holds lies at its offset.
 * - A command buffer is a list of segments, each one wire command buffer,
 *   in memory of the bridge's own; a commit sends them in one submit.
 */

#ifndef PVG_PRIVATE_H
#define PVG_PRIVATE_H 1

#include "kosmickrisp/bridge/mtl_command_buffer.h"
#include "kosmickrisp/bridge/mtl_types.h"

#include "util/simple_mtx.h"
#include "util/u_dynarray.h"
#include "util/vma.h"

#include "wire/pvg_drm.h"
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

struct pvg_device {
   struct pvg_object base;
   int fd;
   uint32_t uapi_version;
   uint32_t max_objects, max_resources, max_buffers;
   uint64_t task_bytes;
   uint64_t allocated; /* bytes of buffer objects made */

   simple_mtx_t lock;
   /* Held from the making of a submit's list until the kernel has taken the
    * submit, and while an object is destroyed. Without it another thread
    * may destroy an object between the two, and the kernel refuses a list
    * that names a number with no object: the device is lost. Taken before
    * `lock`, never inside it. */
   simple_mtx_t submit_lock;
   uint32_t *ids;    /* a bit for each object number in use */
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

   /* KK_PVG_REACH=all, or more object numbers than a command buffer's set
    * has bits: every segment names every heap and texture, as before a
    * command buffer knew what it reaches (mtl_command_buffer.h). */
   bool reach_all;
   /* For KK_PVG_STATS: command buffers committed, those given everything
    * and why, the most heaps and textures there were at once, and the heaps
    * named always for an address handed out. */
   struct {
      uint32_t command_buffers, whole, kinds[MTL_REACH_KINDS];
      uint32_t heaps, textures, always;
   } reach;
   /* A sync_file of the last queued submit, or -1: the fence a semaphore
    * exported as a sync file hands out. */
   int last_fence;
   /* A sync_file the next queued submit waits for in the kernel, or -1
    * (mtl_device_add_fence_in). */
   int fence_in;
   bool fence_in_ok; /* version 3, a ring of the task's own, not switched off */

   /* Small heaps are pieces of slabs (mtl_heap.c); KK_PVG_SLAB=0 gives each
    * a buffer object and an object number of its own, as before. */
   bool slabs_on;
   /* BC textures are made and their formats offered (KK_PVG_BC=0: not). */
   bool bc_on;
   /* For the slabs and their counts. `lock` may be taken inside it; no
    * object is destroyed while it is held. */
   simple_mtx_t slab_lock;
   struct util_dynarray slabs; /* struct pvg_slab * */
   /* For KK_PVG_STATS: slabs made, there now and at most, their bytes and
    * the bytes of the pieces in them, now and at most, pieces made, and the
    * heaps that got a buffer object of their own: too large for a piece, or
    * asked for alone (memory that leaves as a dma-buf). */
   struct {
      uint32_t made, now, most, pieces, large, asked;
      uint64_t held, most_held, used, most_used;
   } slab;

   /* Depth and stencil states made, each kept and given again for the same
    * description: KosmicKrisp makes one for each draw whose dynamic state
    * changed, and each is an object number of the task's 1024. Past
    * PVG_KEPT_DEPTH_STENCILS those no one else holds are let go. */
   struct util_dynarray depth_stencils; /* struct pvg_depth_stencil * */

   /* Shaders the Vulkan part compiled and shaders it took from a cache
    * (mtl_device_count_shader), said with the stats in a line of their own. */
   uint32_t shaders_compiled, shaders_cached;
};

#define PVG_KEPT_DEPTH_STENCILS 64

/* The longest segment the bridge writes, unless KK_PVG_SEGMENT_BYTES says
 * another. */
#define PVG_SEGMENT_BYTES (64u * 1024u)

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

/* With the device's lock held, after a heap or a texture joined its list. */
static inline void
pvg_stats_lists(struct pvg_device *dev)
{
   uint32_t heaps = util_dynarray_num_elements(&dev->heaps, void *);
   uint32_t textures = util_dynarray_num_elements(&dev->textures, void *);
   if (heaps > dev->reach.heaps)
      dev->reach.heaps = heaps;
   if (textures > dev->reach.textures)
      dev->reach.textures = textures;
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

struct pvg_heap {
   struct pvg_object base;
   struct pvg_device *dev;
   uint32_t handle; /* the kernel driver's buffer object */
   uint64_t size;
   void *cpu;
   uint32_t id; /* the object of kind 1 over all of it; 0 for a surface */
   uint64_t gpu; /* 0 until a submit named it */
   /* The program was told an address in it: named by every segment. */
   bool always;
   /* A surface of the kernel driver, a picture the display can show: it
    * does not lie in the task, so it has no object of kind 1 and no GPU
    * address. A texture over it is an object of kind 11. */
   bool surface;
   uint32_t width, height, pitch;
   /* A piece of a slab, or NULL. `handle` and `id` are then the slab's,
    * `cpu` and `size` the piece's own, and `offset` is where the piece
    * starts in the slab's buffer object: whoever names the handle or the
    * number with an offset adds it. `gpu` and `always` are the slab's only
    * (pvg_heap_gpu, and a buffer's `heap`). */
   struct pvg_slab *slab;
   uint64_t offset;
};

/* A slab: a heap of the bridge's own whose memory small heaps share, each a
 * piece on whole pages. It is in the device's list of heaps, so a submit
 * names it and an address is found in it; its pieces are not. It is given
 * back when its last piece is. */
struct pvg_slab {
   struct pvg_heap *heap;
   struct util_vma_heap free; /* offsets from PVG_SLAB_BASE */
   uint64_t used;             /* bytes of its pieces */
};

/* A slab's size, and the largest heap that is a piece of one. */
#define PVG_SLAB_BYTES (32ull * 1024 * 1024)
#define PVG_SLAB_PIECE_MOST (4ull * 1024 * 1024)

struct pvg_buffer {
   struct pvg_object base;
   /* What has the buffer object and the object of kind 1: the heap the
    * buffer was made in, or that heap's slab. `offset` is from its start. */
   struct pvg_heap *heap;
   /* The heap the buffer was made in, kept: `heap` itself, or a piece. */
   struct pvg_heap *owner;
   uint64_t offset, length;
};

struct pvg_texture {
   struct pvg_object base;
   struct pvg_device *dev;
   struct pvg_heap *heap; /* NULL for a texture that is another's */
   struct pvg_texture *parent;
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

/* The device's calls, pvg_device.c. */
uint32_t pvg_device_new_id(struct pvg_device *dev);
void pvg_device_free_id(struct pvg_device *dev, uint32_t id);
int pvg_ioctl(int fd, unsigned long request, void *arg);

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
                      const struct drm_pvg_resource *resources,
                      uint32_t resource_count,
                      const struct pvg_segment *segments,
                      uint32_t segment_count, uint64_t *stamp);

/* Waits until submit `stamp` is done: 0, or -EIO when the device refused
 * it. Returns at once for a number that is known done. */
int pvg_device_wait(struct pvg_device *dev, uint64_t stamp);

/* Finds the heap whose range holds a GPU address. */
struct pvg_heap *pvg_device_heap_at(struct pvg_device *dev, uint64_t address,
                                    uint64_t *offset);

/* The heap's address, placed on first use. */
uint64_t pvg_heap_gpu(struct pvg_heap *heap);

/* A heap with a buffer object and an object number of its own, never a
 * piece of a slab: for the bridge's own memory, which names its number. */
struct pvg_heap *pvg_heap_new_alone(struct pvg_device *dev, uint64_t size);

#endif /* PVG_PRIVATE_H */
