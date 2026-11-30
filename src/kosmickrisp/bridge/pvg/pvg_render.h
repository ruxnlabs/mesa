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
 * own, chunks of PVG_COMMAND_BYTES each, as many as it needs. A segment lies
 * in one of them and is at most PVG_SEGMENT_BYTES long; a longer render pass
 * is cut into several. A commit sends at most PVG_MOST_SEGMENTS segments a
 * submit, and no more than the kernel driver takes.
 *
 * A chunk is the process's own memory, mapped when the first segment is
 * written, and the device reads none of it: a commit copies the segments of
 * a submit into a buffer object of the same size that the device fills,
 * commit after commit, and that is written again when the submits whose
 * segments lie in it are done (mtl_command_queue.c: the pool). So a command
 * buffer that is kept, written or waiting to run, holds no buffer
 * object, and a game that keeps thousands of them does not fill its task
 * with them. With KK_PVG_COMMAND_POOL=0 a chunk is a buffer object of the
 * command buffer's own, made with it, and a submit names it as it lies. */
#define PVG_COMMAND_BYTES (256u * 1024u)

/* The buffer objects the pool keeps that no submit has; more are closed. */
#define PVG_COMMAND_POOL_MOST 16

struct pvg_command_chunk {
   uint32_t handle; /* 0 for memory that is no buffer object */
   void *cpu;
   uint64_t size;
   /* Of memory of the process's: the bytes written since the last begin,
    * and how far pages were written since they were last given back. */
   uint64_t used, dirty;
};

/* Pages of a command buffer's memory that the last recording left
 * unwritten are given back at a begin when they are at least this many
 * bytes (mtl_command_queue.c, give_back). */
#define PVG_COMMAND_GIVE_MOST (64u * 1024u)

/* A resource a segment names, with the number's generation then. */
struct pvg_use {
   uint32_t id, flags, gen;
};

/* What a segment is, a bit each, so that several can be said in one number
 * (E30). A render and a compute segment name what their shaders reach, as it
 * is when the segment is begun, and a render segment its attachments; a blit
 * segment names what each of its copies reads and writes, so its list grows
 * with its commands. */
enum pvg_segment_kind {
   PVG_SEGMENT_RENDER = 1,
   PVG_SEGMENT_COMPUTE = 2,
   PVG_SEGMENT_BLIT = 4,
};

/* A segment, and the resources it names: uses[first_use] on, use_count of
 * them. */
struct pvg_command_segment {
   struct pvg_segment segment;
   uint32_t chunk; /* which of the command buffer's it lies in */
   uint32_t first_use, use_count;
   uint32_t kind; /* enum pvg_segment_kind */
   /* One more than the segment that lists every texture for this one too,
    * which has to be in the same submit; 0 for a segment that names what
    * it reads itself. */
   uint32_t listed_by;
};

struct pvg_command_buffer {
   struct pvg_object base;
   struct pvg_device *dev;
   struct util_dynarray chunks; /* struct pvg_command_chunk */
   /* The one the wire writes into, when the wire has memory: it has none
    * from a begin until the first segment asks for room. */
   uint32_t chunk;
   struct pvg_wire wire;
   /* The bytes of the chunks before `chunk` written since the last begin,
    * and what of all of it the counter command_memory_used has. */
   uint64_t written_before, used_counted;
   struct util_dynarray segments; /* struct pvg_command_segment */
   /* What the segments name, as a submit lists it: object numbers of heaps
    * and textures with their flags. Each segment has a range of it; the
    * open segment's starts at open_uses. */
   struct util_dynarray uses; /* struct pvg_use */
   uint32_t open_uses;
   /* The numbers the segment being written names by useResource, gathered
    * before it begins, so that its start is given room for them. */
   struct util_dynarray names; /* uint32_t */
   bool failed; /* something was not written; the commit is refused */

   /* What its shaders reach by address or by resource id: a bit for each
    * object number of a heap or a texture, gathered until it is begun
    * again. A segment names those of them the device has when the segment
    * is written. reach_serial counts the changes, so that an open compute
    * segment knows it has named too little. reach_whole has a bit for each
    * mtl_reach_kind that made it name everything. */
   uint32_t reach[MTL_REACH_WORDS];
   /* The same for what the sets of a draw or a dispatch reach, gathered
    * until a render pass's segments are written: the next pass names what
    * its own draws reach, not all the command buffer has drawn with. */
   uint32_t reach_pass[MTL_REACH_WORDS];
   uint32_t reach_serial;
   uint32_t reach_whole;
   /* The kinds a draw or a dispatch said since the last render pass was
    * written, of those that are kept for a pass (mtl_encoder.c,
    * pass_whole): a set that may change after it is bound makes the passes
    * that draw with it name every texture, and no other. reach_whole_ever
    * is every kind the command buffer had, for the commit's counters. */
   uint32_t reach_whole_pass;
   uint32_t reach_whole_ever;
   /* Every texture is named once a submit (pvg_name_once; mtl_encoder.c,
    * reachable): the render segment that named them last by useResource,
    * or UINT32_MAX, and the device's textures_made then; the segment that
    * last put them into its list, which is the same one unless a name is
    * taken from another submit; listed_by is what reachable found for the
    * segment to be written (pvg_command_segment's); cut is where the
    * submit begins that the commit will put that segment in
    * (pvg_command_buffer_cut). */
   uint32_t once_segment;
   uint32_t once_textures;
   uint32_t once_listed;
   uint32_t listed_by;
   uint32_t cut;
   /* Every texture named in pieces (mtl_encoder.c, write_pieces): how many
    * of cmd->names, at its end, reachable left for the pieces, in how many
    * pieces; named_apart while the segment that draws is gathered after
    * pieces that went into submits of their own. cuts are the segments
    * before which a submit ends for them. */
   uint32_t pieces, piece_count;
   bool named_apart;
   struct util_dynarray cuts; /* uint32_t */
   uint64_t last_stamp; /* the last submit of its segments */

   /* Textures written by its render passes and blits, to be listed as
    * written. */
   struct util_dynarray written; /* uint32_t object numbers */

   /* Timestamps, which the wire has no command for: each is written by the
    * guest's processor, as the time the submit that ends after `segments`
    * segments was seen done. */
   struct util_dynarray stamps; /* struct pvg_time_write */

   /* Objects its commands name that the driver may release while they wait
    * to run, such as a draw's dynamic depth and stencil state, which Metal's
    * encoder would retain: held until it is begun again or destroyed. */
   struct util_dynarray held; /* struct pvg_object * */

   /* Pipelines this command buffer is the first to name, each kept until
    * the commit says whether it was sent (pvg_command_buffer_pipelines_sent,
    * mtl_compiler.c). Empty without KK_PVG_FUNCTIONS_GO. */
   struct util_dynarray pipelines; /* struct pvg_pipeline * */

   /* Arguments of draws that the bridge writes as indirect ones, render 16:
    * a heap of its own, made when first needed. */
   struct pvg_heap *args;
   uint64_t args_used;
};

struct pvg_time_write {
   uint32_t segments;
   uint64_t *cpu;
};

/* Bytes the open segment may still take, or a new one if none is open. */
size_t pvg_command_buffer_room(struct pvg_command_buffer *cmd);

/* Bytes a segment at the start of a buffer object may take. */
size_t pvg_command_buffer_fresh_room(void);

/* With no segment open: makes sure the next one has `bytes` of room, in the
 * next buffer object if this one has less. False if no memory was had; the
 * command buffer is then failed. */
bool pvg_command_buffer_make_room(struct pvg_command_buffer *cmd, size_t bytes);

/* Whether a render segment leaves the naming of every texture to an
 * earlier render segment that named them (mtl_encoder.c, reachable), by
 * KK_PVG_NAME_ONCE:
 * 1, to one that the commit sends in the same submit, which is what is
 *    done unless the switch says otherwise;
 * 0, never: each names what it reads itself, as before;
 * 2, to one of the same command buffer, in whatever submit, with the
 *    textures in each submit's list all the same. The host was seen to
 *    serve that too, in one scene; what makes it hold is not known, so it
 *    is done only when asked for. */
#define PVG_NAME_ONCE 1
int pvg_name_once(void);

/* Where the submit begins in which a commit will send the segment of this
 * index, the next to be written or a later one: a commit sends so many
 * segments a submit (pvg_command_buffer_per_submit) and ends one where a
 * timestamp is. A submit that is
 * halved for its long list is cut elsewhere, which the commit sees. */
uint32_t pvg_command_buffer_cut(struct pvg_command_buffer *cmd,
                                uint32_t segment);

/* The most segments a submit has, and how many of them are left from the
 * segment of this index on in the submit the commit will send it in. */
uint32_t pvg_command_buffer_per_submit(const struct pvg_command_buffer *cmd);
uint32_t pvg_command_buffer_slots(struct pvg_command_buffer *cmd,
                                  uint32_t segment);

/* The commit ends a submit before the segment to be written next. False
 * if one begins there anyway. */
bool pvg_command_buffer_cut_here(struct pvg_command_buffer *cmd);

/* The open segment names a resource: a heap's or a texture's number. */
void pvg_command_buffer_use(struct pvg_command_buffer *cmd, uint32_t id,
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
};

/* Ends the open segment, of this kind. */
void pvg_command_buffer_segment_end(struct pvg_command_buffer *cmd,
                                    enum pvg_segment_kind kind);
void pvg_command_buffer_written(struct pvg_command_buffer *cmd, uint32_t id);
/* Releases what the command buffer held for its commands. */
void pvg_command_buffer_release_held(struct pvg_command_buffer *cmd);

/* A command of the command buffer names the pipeline. */
void pvg_pipeline_named(struct pvg_command_buffer *cmd,
                        struct pvg_pipeline *pipeline);
/* The command buffer's segments all went out, the last in submit `stamp`;
 * or with 0 they did not, or it is begun again or destroyed. */
void pvg_command_buffer_pipelines_sent(struct pvg_command_buffer *cmd,
                                       uint64_t stamp);

/* The command buffer reaches the heap or texture of this number. */
static inline void
pvg_command_buffer_reach_id(struct pvg_command_buffer *cmd, uint32_t id)
{
   if (cmd->dev->reach_all || id == 0 || id >= 32 * MTL_REACH_WORDS)
      return;
   uint32_t bit = 1u << (id % 32);
   if (!(cmd->reach[id / 32] & bit)) {
      cmd->reach[id / 32] |= bit;
      cmd->reach_serial++;
   }
}

#endif /* PVG_RENDER_H */
