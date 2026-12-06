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

#include "c11/threads.h"
#include "util/simple_mtx.h"
#include "util/u_dynarray.h"
#include "util/vma.h"

#include "pvg_scope.h"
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

/* Why something is not done is said by pvg_fault (pvg_scope.h): once for
 * each place on stderr, with the fault's code, and each time in the scope's
 * ring. */

extern bool pvg_debug;
#define pvg_log(...)                                                           \
   do {                                                                        \
      if (pvg_debug)                                                           \
         fprintf(stderr, "kk-pvg: " __VA_ARGS__);                              \
   } while (0)

struct pvg_heap;
struct pvg_queue;

/* A lock that is handed over in the order it was asked for. A view takes
 * its number and every new object is placed under one (`view_lock`,
 * `place_lock`), for the length of a submit and its wait: with a lock that
 * whoever comes first takes, a thread that makes views one after another
 * takes it again before the one that waited has woken, and that one was
 * seen to wait 146 ms for what takes 0.7. */
struct pvg_fair_lock {
   mtx_t lock;
   cnd_t turn;
   uint64_t next, serving;
};

static inline void
pvg_fair_lock_init(struct pvg_fair_lock *fair)
{
   mtx_init(&fair->lock, mtx_plain);
   cnd_init(&fair->turn);
   fair->next = fair->serving = 0;
}

static inline void
pvg_fair_lock_destroy(struct pvg_fair_lock *fair)
{
   cnd_destroy(&fair->turn);
   mtx_destroy(&fair->lock);
}

static inline void
pvg_fair_lock(struct pvg_fair_lock *fair)
{
   mtx_lock(&fair->lock);
   uint64_t mine = fair->next++;
   while (fair->serving != mine)
      cnd_wait(&fair->turn, &fair->lock);
   mtx_unlock(&fair->lock);
}

static inline void
pvg_fair_unlock(struct pvg_fair_lock *fair)
{
   mtx_lock(&fair->lock);
   fair->serving++;
   cnd_broadcast(&fair->turn);
   mtx_unlock(&fair->lock);
}

/* The most segments of one submit the bridge has room for, whatever the
 * kernel driver takes. */
#define PVG_MOST_SEGMENTS 128

struct pvg_device {
   struct pvg_object base;
   int fd;
   uint32_t uapi_version;
   /* The kernel driver takes a surface's texture narrower than the surface
    * (PVG_FEATURE_SURFACE_TEXTURE_WIDTH). */
   bool surface_texture_width;
   uint32_t max_objects, max_resources, max_buffers;
   uint64_t task_bytes;

   /* The device's counters and its file of them (pvg_scope.h). Every count
    * the bridge keeps is there: KK_PVG_STATS says its lines from them. */
   struct pvg_scope scope;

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
   /* For each object number in use, what has it (enum pvg_id_kind). */
   uint8_t *id_kind;
   uint32_t next_id; /* where the search for a free number starts */
   /* The numbers let go that the kernel driver has yet to be told of, in
    * the order they were let go (a view before its texture), under `lock`.
    * The kernel driver's destroy waits for every submit of the file that is
    * in flight and then for the host's answer, so the caller does not make
    * it: the number's generation is counted on at once, so that no list
    * names it again, its bit in `ids` stays set, so that it is not given
    * out, and a thread of the device's own tells the kernel
    * (pvg_device_reap): when no submit is in flight, when the list is
    * PVG_DEAD_MOST long, or at once for what holds memory (`dead_urgent`:
    * heaps and textures). Not the queue's thread, which signals fences and
    * would hold them back meanwhile. KK_PVG_DESTROY_LATE=0: the caller
    * tells the kernel, under the submit lock, as before. `reap_lock` is for
    * the thread's sleep; `lock` is taken inside it and it inside no other. */
   bool destroy_late_on;
   struct util_dynarray dead; /* uint32_t */
   uint32_t dead_urgent;
   mtx_t reap_lock;
   cnd_t reap_changed;
   thrd_t reap_thread;
   bool has_reaper, reap_stop;

   /* Every heap, for finding a heap from an address, and every texture of
    * kind 2: each submit lists them all. */
   struct util_dynarray heaps;
   struct util_dynarray textures;
   /* Counts the textures of kind 2 that joined the list, under the lock: a
    * segment that leaves the naming of every texture to an earlier one of
    * its submit sees by it that none came since (mtl_encoder.c). */
   uint32_t textures_made;
   /* Every view of kind 8 over a surface's texture that its maker still
    * has: a render segment names them, for a shader to read the surface
    * (mtl_encoder.c). */
   struct util_dynarray surface_views; /* struct pvg_surface_view * */

   /* One page with an object of kind 1, which a submit that only names
    * new objects writes into, as the fill of tools/pvg-wire's scenes. */
   struct pvg_heap *scratch;

   /* A texture of 16 by 16 of the bridge's own, which the render segments
    * that only name a piece of every texture have as their pass's colour
    * attachment, neither loaded nor stored (mtl_encoder.c, write_pieces).
    * Made when first asked for; pieces_tried says it was asked for. */
   struct pvg_texture *pieces_target;
   bool pieces_tried;

   /* A texture of the bridge's own that a pass with nothing attached draws
    * into, neither loaded nor stored (pvg_device_stand_in). The newest and
    * largest one; an encoder keeps the one it was given. */
   struct pvg_texture *stand_in;

   /* Memory for commands that the bridge sends of its own: one page, so
    * one placing submit at a time writes it, sends it and waits for it,
    * under `place_lock`. That lock is the outermost but for `view_lock`:
    * `lock` and `submit_lock` are taken inside it. */
   uint32_t own_handle;
   void *own_cpu;
   uint64_t own_size;
   struct pvg_fair_lock place_lock;

   /* The largest buffer object the kernel driver makes: what an allocation
    * and a buffer are told to be at most. */
   uint64_t max_bo_bytes;
   /* How many samplers the Vulkan part may keep at once. */
   uint32_t max_samplers;

   /* The number of the last submit, and of the last one known done. On
    * version 1 of the interface, or on the first ring, every submit waits,
    * so the two are the same when a call returns. With a ring of the task's
    * own, version 2's QUEUE returns at once and WAIT waits for a number. */
   bool queued;
   uint64_t stamp, done;
   uint64_t last_time; /* the last timestamp written */
   /* When the answers of not ready that go on began, and that a program
    * that asks for ever was said (E67), once. */
   uint64_t query_run_start;
   int query_spin_said;
   uint64_t timeline_value_last; /* the last a program asked and got */

   /* KK_PVG_STATS=1: the counters' lines are said at the device's end. */
   bool stats;

   /* KK_PVG_REACH=all, or more object numbers than a command buffer's set
    * has bits: every segment names every heap and texture, as before a
    * command buffer knew what it reaches (mtl_command_buffer.h). */
   bool reach_all;
   /* A sync_file of the last queued submit, or -1: the fence a semaphore
    * exported as a sync file hands out. */
   int last_fence;
   /* A sync_file the next queued submit waits for in the kernel, or -1
    * (mtl_device_add_fence_in). */
   int fence_in;
   bool fence_in_ok; /* version 3, a ring of the task's own, not switched off */

   /* Command buffers write into memory of the process's, and a commit
    * copies their segments into buffer objects of this pool, which a submit
    * has until it is done (pvg_render.h); KK_PVG_COMMAND_POOL=0 gives each
    * command buffer buffer objects of its own, as before. command_fill is
    * the one the next commit's segments go into, command_pool those that no
    * submit has; the lock is for both, and nothing else is taken in it. */
   bool command_pool_on;
   /* A command buffer gives back the memory it writes in that its last
    * recording did not need, at its begin, and all of it when it goes back
    * to the Vulkan pool's free list (mtl_command_queue.c, give_back);
    * KK_PVG_COMMAND_KEEP=1 keeps it until the command buffer is destroyed,
    * as before. */
   bool command_keep;
   simple_mtx_t command_pool_lock;
   struct pvg_pool_chunk *command_fill;
   struct util_dynarray command_pool; /* struct pvg_pool_chunk * */
   /* A view that is its 2D texture whole stands by the texture's number
    * (mtl_heap.c); KK_PVG_VIEW_WHOLE=0 gives it an object of its own. */
   bool view_whole_on;
   /* A view takes its object number when it is first needed, by a
    * descriptor, a pass or a blit (mtl_heap.c); KK_PVG_VIEW_LATE=0 gives it
    * one when it is made. The
    * lock is held while such a view gets its object; `lock` and
    * `submit_lock` are taken inside it. */
   bool view_late_on;
   struct pvg_fair_lock view_lock;
   /* KK_PVG_FUNCTIONS_GO=1: a render pipeline's functions give their
    * object numbers back once the host has made the pipeline. Off unless
    * asked for: seen in one run only. */
   bool functions_go;
   /* Small heaps are pieces of slabs (mtl_heap.c); KK_PVG_SLAB=0 gives each
    * a buffer object and an object number of its own, as before. */
   bool slabs_on;
   /* BC textures are made and their formats offered (KK_PVG_BC=0: not). */
   bool bc_on;
   /* And in 3D (KK_PVG_BC3D=0: not). */
   bool bc_3d_on;
   /* Multisample textures and pipelines of two samples are made and two is
    * told as a sample count (KK_PVG_MSAA2=0: one and four only). */
   bool msaa2_on;
   /* KK_PVG_TEXTURE_PAGES=1: a heap may be made without pages
    * (mtl_new_heap_pageless), for textures only, each of which lies over
    * `zeroes`. Off unless set. */
   bool texture_pages_on;
   /* The buffer object of zeroes that the next texture of a heap without
    * pages lies over, or NULL: as large as the largest such texture so far.
    * A larger one takes its place when a larger texture comes; a texture
    * keeps the one it was made over. Under the slabs' lock. */
   struct pvg_heap *zeroes;
   /* For the slabs and their counts. `lock` may be taken inside it; no
    * object is destroyed while it is held. */
   simple_mtx_t slab_lock;
   struct util_dynarray slabs; /* struct pvg_slab * */
   /* Depth and stencil states made, each kept and given again for the same
    * description: KosmicKrisp makes one for each draw whose dynamic state
    * changed, and each is an object number of the task's 1024. Past
    * PVG_KEPT_DEPTH_STENCILS those no one else holds are let go. */
   struct util_dynarray depth_stencils; /* struct pvg_depth_stencil * */
};

#define PVG_KEPT_DEPTH_STENCILS 64

/* The most resources a submit named before the kernel driver took a longer
 * list, and still the most with KK_PVG_LISTS=0 and on a kernel driver of
 * before, which says this number itself. */
#define PVG_LIST_SHORT 256

/* The longest segment the bridge writes, unless KK_PVG_SEGMENT_BYTES says
 * another. */
#define PVG_SEGMENT_BYTES (64u * 1024u)

/* With the device's lock held, after a heap or a texture joined or left
 * its list. */
static inline void
pvg_stats_lists(struct pvg_device *dev)
{
   uint32_t heaps = util_dynarray_num_elements(&dev->heaps, void *);
   uint32_t textures = util_dynarray_num_elements(&dev->textures, void *);
   pvg_set(dev, heaps, heaps);
   pvg_most(dev, heaps_most, heaps);
   pvg_set(dev, textures, textures);
   pvg_most(dev, textures_most, textures);
}

/* A buffer object was made, or given back with a negative number. */
static inline void
pvg_stats_bo(struct pvg_device *dev, int64_t bytes)
{
   pvg_move(dev, bo_bytes, bytes);
   if (bytes > 0)
      pvg_most(dev, bo_bytes_most, pvg_read(dev, bo_bytes));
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
   /* A heap without pages (mtl_new_heap_pageless): a size and nothing else,
    * no buffer object, no number, no address, no mapping. Only textures of
    * kind 2 are made in it, whose content is the host's. */
   bool pageless;
   /* A buffer object of zeroes that such textures lie over (`zeroes` of the
    * device): a handle and a size, no number and no mapping, so nothing in
    * this process can write it. */
   bool zeroes;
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

/* How far from its heap's start the host writes a pass's visibility results:
 * 32768 of them. Held against the device, captures/pvg-cs2/queries: results
 * were right below it and 0 from it on, in a heap of 256 KiB, 4 MiB or
 * 8 MiB alike, and all 0 in a piece at the top of a slab. */
#define PVG_VISIBILITY_BYTES (256ull * 1024)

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

/* What a view's object of kind 8 is made from. */
struct pvg_view_shape {
   uint32_t format, type;
   uint32_t base_level, levels, base_layer, layers;
   uint8_t channels[4];
   bool plain;    /* operation 7: all of a 2D texture, in a format */
   bool whole;    /* all of its texture in the texture's format */
   bool identity; /* no swizzle */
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
   /* The bytes of its heap an object of kind 2 lies over: the guest's pages
    * the host loads it from at its first use, counted as texture_bytes. In
    * a heap without pages they are counted as texture_bytes_spared, and the
    * object lies over `zeroes`, kept here. */
   uint64_t bytes;
   struct pvg_heap *zeroes;
   /* A view of kind 8 that is its 2D texture whole, in its format: counted
    * as views_whole, the numbers that a view being its texture would spare. */
   bool whole_view;
   /* Such a view that took no object: it has its texture's number and
    * resource id, counted as views_spared. */
   bool spared_view;
   /* A view that has no object yet, and what it will be made from: it
    * stands by its texture's number until pvg_view_need has made it. Not
    * zero while it waits; read with p_atomic_read outside the device's
    * view_lock. */
   int late;
   struct pvg_view_shape shape;
};

/* Before a view's own number or resource id is read: makes its object if
 * it waited (mtl_heap.c). False when it got none. */
bool pvg_view_need(struct pvg_texture *view);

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
    * needs its functions: they stay as long as the pipeline. With
    * KK_PVG_FUNCTIONS_GO=1, a try, a render pipeline's functions are let
    * go once a submit that named it is done (mtl_compiler.c): `state` says
    * how far that is, and `sent` is that submit's number. */
   struct pvg_function *functions[2];
   bool render;
   int state; /* enum pvg_pipeline_state, read and set with p_atomic */
   uint64_t sent;
};

enum pvg_pipeline_state {
   PVG_PIPELINE_FRESH, /* no command has named it */
   PVG_PIPELINE_NAMED, /* a command buffer that is not sent yet names it */
   PVG_PIPELINE_SENT,  /* named by submit `sent` */
   PVG_PIPELINE_ALONE, /* its functions are let go */
};

struct pvg_depth_stencil {
   struct pvg_object base;
   struct pvg_device *dev;
   uint32_t id;
   struct pvg_wire_depth_stencil wire; /* what it was made from */
};

/* What has an object number, for the counters of them. */
enum pvg_id_kind {
   PVG_ID_HEAP,
   PVG_ID_TEXTURE,
   PVG_ID_SURFACE_TEXTURE,
   PVG_ID_VIEW,
   PVG_ID_SAMPLER,
   PVG_ID_FUNCTION,
   PVG_ID_PIPELINE,
   PVG_ID_DEPTH_STENCIL,
   PVG_ID_KINDS,
};

/* The device's calls, pvg_device.c. */
uint32_t pvg_device_new_id(struct pvg_device *dev, enum pvg_id_kind kind);
void pvg_device_free_id(struct pvg_device *dev, uint32_t id);
int pvg_ioctl(int fd, unsigned long request, void *arg);

/* Makes an object of a kind whose description has no head, kind 7. */
uint32_t pvg_device_new_state(struct pvg_device *dev, const void *operation,
                              size_t length);
void pvg_device_destroy_object(struct pvg_device *dev, uint32_t id);

/* The most numbers let go that wait for a moment with no submit in flight
 * before the device's thread tells the kernel anyway, and how many it tells
 * in one hold of the submit lock. */
#define PVG_DEAD_MOST  256u
#define PVG_REAP_BATCH 16u
/* Tells the kernel of every number let go and frees them (mtl_device.c). */
void pvg_device_reap(struct pvg_device *dev);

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

/* Waits until submit `stamp` has ended. pvg_device_wait_result() asks the
 * kernel driver each time and answers 0, or -EIO when the device refused
 * the submit: its own result. pvg_device_wait() answers 0 at once, with
 * nothing asked, for a number at or below one some wait came back for, a
 * refused one too: for whoever only needs the host to have let go of the
 * submit's memory. */
int pvg_device_wait(struct pvg_device *dev, uint64_t stamp);
int pvg_device_wait_result(struct pvg_device *dev, uint64_t stamp);

/* At the device's end: the buffer objects of the pool for commands are
 * closed (mtl_command_queue.c). */
void pvg_command_pool_fini(struct pvg_device *dev);

/* Finds the heap whose range holds a GPU address. */
struct pvg_heap *pvg_device_heap_at(struct pvg_device *dev, uint64_t address,
                                    uint64_t *offset);

/* The heap's address, placed on first use. */
uint64_t pvg_heap_gpu(struct pvg_heap *heap);

/* A heap with a buffer object and an object number of its own, never a
 * piece of a slab: for the bridge's own memory, which names its number. */
struct pvg_heap *pvg_heap_new_alone(struct pvg_device *dev, uint64_t size);

/* dev->pieces_target, made at the first call; NULL if it could not be. */
struct pvg_texture *pvg_device_pieces_target(struct pvg_device *dev);

/* The format of the stand-in, and of colour attachment 0 of a pipeline
 * that has a fragment function and nothing to draw into: Metal's R8Unorm,
 * a byte a pixel. */
#define PVG_STAND_IN_FORMAT MTL_PIXEL_FORMAT_R8_UNORM

/*
 * A texture of at least width by height for a pass with nothing attached,
 * kept for the caller; NULL if there is none to be had.
 *
 * The device has no such pass: render 26 has no field known for Metal's
 * defaultRasterSampleCount, which starts as 0, and Metal fails the command
 * buffer of a pass with no attachment and that count ("Internal Error",
 * IOGPUCommandQueueErrorDomain 269; seen with Metal alone on a Mac too).
 * The device then refuses the submit, and ours is lost. With one colour
 * attachment that is not loaded, not stored and not written, the pass
 * runs, and its fragment functions do what they do beside drawing.
 */
struct pvg_texture *pvg_device_stand_in(struct pvg_device *dev, uint64_t width,
                                        uint64_t height);

#endif /* PVG_PRIVATE_H */
