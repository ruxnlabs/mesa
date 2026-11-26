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
 * own, a buffer object of the kernel driver's. */
#define PVG_MOST_SEGMENTS 64

struct pvg_command_buffer {
   struct pvg_object base;
   struct pvg_device *dev;
   uint32_t handle;
   void *cpu;
   uint64_t size;
   struct pvg_wire wire;
   struct pvg_segment segments[PVG_MOST_SEGMENTS];
   uint32_t segment_count;
   bool failed; /* something was not written; the commit is refused */
   uint64_t last_stamp; /* the last submit of its segments */

   /* Textures written by its render passes and blits, to be listed as
    * written. Everything else of the device is listed as read. */
   struct util_dynarray written; /* uint32_t object numbers */

   /* Objects its commands name that the driver may release while they wait
    * to run, such as a draw's dynamic depth and stencil state, which Metal's
    * encoder would retain: held until it is begun again or destroyed. */
   struct util_dynarray held; /* struct pvg_object * */
};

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
};

void pvg_command_buffer_segment_begin(struct pvg_command_buffer *cmd);
void pvg_command_buffer_segment_end(struct pvg_command_buffer *cmd);
void pvg_command_buffer_written(struct pvg_command_buffer *cmd, uint32_t id);
/* Releases what the command buffer held for its commands. */
void pvg_command_buffer_release_held(struct pvg_command_buffer *cmd);

/* useResource for every heap of the device, at the start of a segment. */
void pvg_encoder_use_heaps(struct pvg_encoder *encoder);

#endif /* PVG_RENDER_H */
