/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * What the bridge keeps of a render pass, of commands as they are encoded,
 * and of what a command buffer sends.
 */

#ifndef PVG_RENDER_H
#define PVG_RENDER_H 1

#include "pvg_private.h"

#define PVG_PASS_DEPTH   0
#define PVG_PASS_STENCIL 1
#define PVG_PASS_COLOUR  2
#define PVG_PASS_ATTACHMENTS (PVG_PASS_COLOUR + PVG_WIRE_MOST_COLOURS)

struct pvg_pass_attachment {
   struct pvg_wire_attachment wire; /* texture numbers are filled in at begin */
   struct pvg_texture *texture, *resolve;
};

struct pvg_render_pass {
   struct pvg_object base;
   struct pvg_pass_attachment attachments[PVG_PASS_ATTACHMENTS];
   struct pvg_buffer *visibility;
   uint64_t array_length, width, height;
};

/* The buffers an argument table holds, by binding. KosmicKrisp uses three. */
#define PVG_TABLE_BINDINGS 4

struct pvg_argument_table {
   struct pvg_object base;
   struct pvg_device *dev;
   uint32_t count;
   uint64_t addresses[PVG_TABLE_BINDINGS];
};

/* A command buffer: segments laid out one after the other in memory of its
 * own, buffer objects of the kernel driver's of PVG_COMMAND_BYTES each, as
 * many as it needs. A segment lies in one of them and is at most
 * PVG_SEGMENT_BYTES long; a longer render pass is cut into several. A
 * commit sends at most 16 segments a submit. */
#define PVG_COMMAND_FIRST_BYTES (32u * 1024u)
#define PVG_COMMAND_BYTES       (256u * 1024u)

struct pvg_command_chunk {
   uint32_t handle;
   void *cpu;
   uint64_t size;
};

/* A resource a segment names, with the number's generation then. */
struct pvg_use {
   uint32_t id, flags, gen;
};

/* What a segment is: the wire's three kinds. */
enum pvg_segment_kind {
   PVG_SEGMENT_RENDER,
   PVG_SEGMENT_COMPUTE,
   PVG_SEGMENT_BLIT,
};

/* A segment, and the resources it names: uses[first_use] on, use_count of
 * them. */
struct pvg_command_segment {
   struct pvg_segment segment;
   uint32_t first_use, use_count;
   /* Its declarations are written again at each commit (pvg_finalize.h):
    * an index into the command buffer's `deferred`, or -1. */
   int32_t deferred;
};

/* A segment of a submit being made: a command buffer's segment. */
struct pvg_seg_entry {
   struct pvg_command_buffer *cmd;
   uint32_t seg;
};

struct pvg_render_encoder;

struct pvg_command_buffer {
   struct pvg_object base;
   struct pvg_device *dev;
   struct util_dynarray chunks; /* struct pvg_command_chunk */
   uint32_t chunk;              /* the one the wire writes into */
   struct pvg_wire wire;
   struct util_dynarray segments; /* struct pvg_command_segment */
   /* What the segments name, as a submit lists it: object numbers of heaps
    * and textures with their flags. Each segment has a range of it; the
    * open segment's starts at open_uses. */
   struct util_dynarray uses; /* struct pvg_use */
   uint32_t open_uses;
   uint32_t *scratch_ids;
   uint32_t scratch_ids_cap;
   bool failed; /* something was not written; the commit is refused */
   uint64_t last_stamp; /* the last submit of its segments */

   /* Textures written by its render passes and blits, to be listed as
    * written. */
   struct util_dynarray written; /* uint32_t object numbers */

   /* Timestamps, which the wire has no command for: each is written by the
    * guest's processor, as the time the submit that ends after `segments`
    * segments was seen done. Copies of timestamps the processor makes
    * (pvg_command_buffer_copy_times) lie among them, in the order of the
    * commands: a copy reads what the stamps before it wrote. */
   struct util_dynarray stamps; /* struct pvg_time_write */
   struct util_dynarray time_copies; /* struct pvg_time_copy */
   struct util_dynarray query_ranges; /* struct pvg_query_range */

   /* Objects its commands name that the driver may release while they wait
    * to run, such as a draw's dynamic depth and stencil state, which Metal's
    * encoder would retain: held until it is begun again or destroyed. */
   struct util_dynarray held; /* struct pvg_object * */

   /* Arguments of draws that the bridge writes as indirect ones, render 16:
    * a heap of its own, made when first needed. One that filled up is in
    * `held`, and this is the next, larger one. */
   struct pvg_heap *args;
   uint64_t args_used;

   struct pvg_render_encoder *pending_render;
   uint8_t open_kind; /* of the open segment, enum pvg_segment_kind */

   /* Declare-once (pvg_finalize.h): where the declarations of its segments
    * lie, and the bytes of each segment's head, kept to write the segment
    * again at each commit. */
   struct util_dynarray deferred; /* struct pvg_deferred */
   struct util_dynarray heads;    /* uint8_t */
   int32_t open_deferred;         /* the open segment's, or -1 */
   uint64_t *bound_map; /* bound surface textures, by object number */
   bool committed;                /* since it was begun */
};

void pvg_command_buffer_flush_pending_render(struct pvg_command_buffer *cmd);

struct pvg_time_write {
   uint32_t segments;
   uint32_t heap_id;
   uint64_t *cpu; /* a time's, or NULL for a copy */
   uint32_t copy; /* a copy's index in time_copies */
};

enum pvg_time_copy_flags {
   PVG_TIME_COPY_64 = 1 << 0,
   PVG_TIME_COPY_PARTIAL = 1 << 1,
   PVG_TIME_COPY_AVAILABILITY = 1 << 2,
};

/* A copy of `count` timestamps' reports into the program's memory, made by
 * the guest's processor once the stamps before it are written: what
 * vkCmdCopyQueryPoolResults' kernel writes, for a pool whose reports the
 * processor writes. */
struct pvg_time_copy {
   const uint64_t *reports;
   uint8_t *dst;
   uint64_t stride;
   uint32_t count;
   uint32_t flags; /* enum pvg_time_copy_flags */
};

struct pvg_query_range {
   uint32_t segments;
   const uint64_t *lo;
   const uint64_t *hi;
};

/* Bytes the open segment may still take, or a new one if none is open. */
size_t pvg_command_buffer_room(struct pvg_command_buffer *cmd);

/* Bytes a segment at the start of a buffer object may take. */
size_t pvg_command_buffer_fresh_room(void);

/* With no segment open: makes sure the next one has `bytes` of room, in the
 * next buffer object if this one has less. False if no memory was had; the
 * command buffer is then failed. */
bool pvg_command_buffer_make_room(struct pvg_command_buffer *cmd, size_t bytes);

/* The open segment names a resource: a heap's or a texture's number. */
void pvg_command_buffer_use(struct pvg_command_buffer *cmd, uint32_t id,
                            bool written);
void pvg_command_buffer_use_batch(struct pvg_command_buffer *cmd,
                                  const uint32_t *ids, uint32_t count,
                                  bool written);

enum pvg_encoder_kind {
   PVG_ENCODER_RENDER,
   PVG_ENCODER_COMPUTE,
};

struct pvg_encoder {
   struct pvg_object base;
   enum pvg_encoder_kind kind;
   struct pvg_command_buffer *cmd;
   /* Which wire segment is open: a compute encoder of Metal 4 also copies,
    * and the wire has those in a blit segment. */
   enum { PVG_OPEN_NONE, PVG_OPEN_RENDER, PVG_OPEN_COMPUTE, PVG_OPEN_BLIT } open;

   struct pvg_argument_table *table;
   uint32_t table_stages; /* mtl_render_stages, for a render encoder */
   /* What the open segment has at each binding, so that a draw writes only
    * what changed. */
   uint32_t bound_object[2][PVG_TABLE_BINDINGS];
   uint64_t bound_offset[2][PVG_TABLE_BINDINGS];
   bool bound_valid[2][PVG_TABLE_BINDINGS];

   /* Resource IDs bound via descriptor sets for draws/dispatches on this
    * encoder, plus fallback flag when an UPDATE_AFTER_BIND set or internal
    * path requests all shader-usable resources. */
   struct util_dynarray bound_ids; /* uint32_t */
   uint64_t *bound_bits;
   uint32_t bound_bits_words;
   struct util_dynarray bound_vs_ids; /* uint32_t */
   uint64_t *bound_vs_bits;
   uint32_t bound_vs_bits_words;
   struct util_dynarray bound_rw_ids; /* uint32_t */
   uint64_t *bound_rw_bits;
   uint32_t bound_rw_bits_words;
#define PVG_ENCODER_SET_CACHE 8u
   const void *cached_sets[PVG_ENCODER_SET_CACHE];
   uint32_t cached_gens[PVG_ENCODER_SET_CACHE];
   uint8_t cached_stages[PVG_ENCODER_SET_CACHE];
   uint32_t cached_set_count;
   uint32_t cached_set_next;
   bool has_bound_tracking;
   bool use_all;
};

void pvg_command_buffer_segment_end(struct pvg_command_buffer *cmd);
void pvg_command_buffer_written(struct pvg_command_buffer *cmd, uint32_t id);
/* Releases what the command buffer held for its commands. */
void pvg_command_buffer_release_held(struct pvg_command_buffer *cmd);

/* useResource for every heap of the device, at the start of a segment. */
void pvg_encoder_use_heaps(struct pvg_encoder *encoder);
void pvg_encoder_set_bound_tracking(void *encoder);
void pvg_encoder_set_use_all(void *encoder);
void pvg_encoder_use_resource_id(void *encoder, uint32_t id);
void pvg_encoder_use_resource_ids(void *encoder, const uint32_t *ids,
                                  uint32_t count);
void pvg_encoder_use_vs_resource_ids(void *encoder, const uint32_t *ids,
                                     uint32_t count);
void pvg_encoder_use_rw_resource_ids(void *encoder, const uint32_t *ids,
                                     uint32_t count);
bool pvg_encoder_has_cached_set(void *encoder, const void *set, uint32_t gen,
                                uint8_t stages);
void pvg_encoder_cache_set(void *encoder, const void *set, uint32_t gen,
                           uint8_t stages);
uint32_t pvg_texture_resource_id(mtl_texture *tex, bool *is_surface);
/* A command buffer that is reset with its resources released, or freed into
 * the Vulkan pool's list, gives back the buffer objects it wrote its segments
 * in and the objects it held, which a begin would have let go. */
void pvg_command_buffer_give_back(mtl_command_buffer *cmd_buf);
void pvg_command_buffer_note_query_range(mtl_command_buffer *cmd_buf,
                                         const void *lo, const void *hi);

/* vkCmdCopyQueryPoolResults of a timestamp pool, made by the guest's
 * processor after the times before it in the command buffer are written, in
 * place of a kernel that reads them on the GPU and so makes the commit wait
 * for them. `reports` are the pool's, one 64-bit report a query, all ones
 * where none was written (LIBKK_QUERY_UNAVAILABLE); `flags` are enum
 * pvg_time_copy_flags. Asked with no encoder open. False when it is not made
 * so (KK_PVG_TIME_COPIES=gpu, no segment before it, or a destination the
 * processor does not map): the caller dispatches the kernel then. */
bool pvg_command_buffer_copy_times(mtl_command_buffer *cmd_buf,
                                   const void *reports, uint32_t count,
                                   uint64_t dst_addr, uint64_t dst_stride,
                                   uint32_t flags);

#endif /* PVG_RENDER_H */
