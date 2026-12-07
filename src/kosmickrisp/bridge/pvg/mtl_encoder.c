/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * mtl_encoder.h: an encoder writes one wire segment, render or compute; a
 * copy on Metal 4's compute encoder closes the compute segment and goes into
 * a blit segment. KosmicKrisp sets a render pass's store actions when the
 * pass ends, and render command 26, which starts the segment, carries them,
 * so a render encoder keeps its commands and writes the segment at its end.
 *
 * The argument table's addresses become a buffer and an offset at an index
 * (render 125 and 110, compute 203) when a draw or a dispatch is encoded.
 * What the command buffer's shaders reach by number (pvg_render.h, reach) is
 * named by useResource (render 137) at the start of a render segment.
 */

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/mtl_encoder.h"

#include "pvg_private.h"
#include "pvg_render.h"

#include <stdlib.h>
#include <string.h>

/* Memory for the arguments of 4096 draws with a base instance: a command
 * buffer's first heap of them. One that is full is kept until the command
 * buffer is begun again, and a next of twice its size is written, up to
 * PVG_ARGS_MOST_BYTES each. */
#define PVG_ARGS_BYTES (64u * 1024u)
#define PVG_ARGS_MOST_BYTES (1024u * 1024u)

/* The most resources one useResource names: as many as it was seen to
 * take, which was a submit's list before the kernel driver took a longer
 * one. A segment that names more has several. */
#define PVG_MOST_USED 256

/* The bytes of the useResource commands that name `count` resources. */
static size_t
names_size(uint32_t count)
{
   return 16 * (size_t)DIV_ROUND_UP(count, PVG_MOST_USED) + 4 * (size_t)count;
}

/* Every texture in pieces. The host's time for a render segment that names
 * N textures by useResource goes by the square of N (0.13 ms and 0.165 ns
 * times N squared, seen 2026-11-30: 8 ms for 6900), and the square is of
 * the segment's own names, not of the submit's list: the same 6900 named
 * by 2, 4, 8 and 15 render segments of one submit, which lists them all,
 * cost it 3.7, 2.3, 1.6 and 1.3 ms in place of 7.1, of which some 0.7 are
 * the list's. So a segment that would name every texture has small render
 * segments before it in its submit, each of which names a piece of them
 * and draws nothing, and leaves the textures to those as a later segment
 * of the submit leaves them to it (reachable). A piece has
 * PVG_PIECE_NAMES numbers or, when the textures are more than
 * PVG_PIECES_MOST such pieces, as many as that count of pieces needs: the
 * pieces take segments of a submit's sixteen, and half of them are left
 * for those that draw. A table of fewer than three pieces' numbers is
 * named whole.
 *
 * KK_PVG_NAME_PIECES=0: none, the segment names them itself, as before;
 * a number from 16 on is a piece's numbers. KK_PVG_NAME_PIECES_MOST=N: at
 * most N pieces a submit, 2 to 15. KK_PVG_NAME_PIECES_APART=1, for
 * measuring only: each piece in a submit of its own, which lists that
 * piece alone, and the segment that draws lists every texture and names
 * none, as with KK_PVG_NAME_ONCE=2; it was no faster (more submits). */
#define PVG_PIECE_NAMES 512
#define PVG_PIECES_MOST 8

static uint32_t
piece_names(void)
{
   static int names = -1;
   if (names < 0) {
      const char *value = getenv("KK_PVG_NAME_PIECES");
      long n = value ? strtol(value, NULL, 10) : PVG_PIECE_NAMES;
      names = value && value[0] == '0' ? 0
              : n >= 16 && n <= 65536  ? n
                                       : PVG_PIECE_NAMES;
   }
   return names;
}

static uint32_t
pieces_most(void)
{
   static int most = -1;
   if (most < 0) {
      const char *value = getenv("KK_PVG_NAME_PIECES_MOST");
      long n = value ? strtol(value, NULL, 10) : PVG_PIECES_MOST;
      most = n >= 2 && n <= 15 ? n : PVG_PIECES_MOST;
   }
   return most;
}

static bool
pieces_apart(void)
{
   static int apart = -1;
   if (apart < 0) {
      const char *value = getenv("KK_PVG_NAME_PIECES_APART");
      apart = value && value[0] == '1';
   }
   return apart;
}

/* What a render encoder keeps until its end. */
enum render_op_kind {
   OP_PIPELINE,
   OP_DEPTH_STENCIL,
   OP_VERTEX_BUFFER,
   OP_FRAGMENT_BUFFER,
   OP_VIEWPORT,
   OP_SCISSOR,
   OP_CULL,
   OP_WINDING,
   OP_STENCIL_REFERENCE,
   OP_DRAW,
   OP_DRAW_INDEXED,
   OP_DRAW_INDIRECT,
   OP_DRAW_INDEXED_INDIRECT,
   OP_VISIBILITY,
   OP_DEPTH_BIAS,
   OP_DEPTH_CLIP_MODE,
   OP_VIEWPORTS,
   OP_SCISSORS,
};

struct render_op {
   enum render_op_kind kind;
   union {
      uint32_t id;
      struct {
         uint32_t index, buffer;
         uint64_t offset;
      } bind;
      double viewport[6];
      uint64_t scissor[4];
      uint32_t value[2];
      float bias[3];
      struct {
         uint32_t offset, count; /* into the encoder's lists */
      } list;
      struct {
         uint32_t primitive;
         uint64_t start, count, instances;
      } draw;
      struct {
         uint32_t primitive, index_type, buffer;
         uint64_t count, offset, instances, base_instance;
         int64_t base_vertex;
      } indexed;
      struct {
         uint32_t primitive, index_type, index_buffer, buffer;
         uint64_t index_offset, offset;
      } indirect;
      struct {
         uint32_t mode;
         uint64_t offset;
         /* Whose heap the offset is counted in: the pass's own, or the one
          * mtl_set_visibility_result_buffer named. The device's, never let
          * go before a command buffer. */
         struct pvg_buffer *buffer;
      } visibility;
   };
};

struct pvg_render_encoder {
   struct pvg_encoder e;
   struct pvg_render_pass pass; /* a copy, with its textures retained */
   struct util_dynarray ops;    /* struct render_op */
   struct util_dynarray lists;  /* several viewports' or scissors' numbers */
   /* Where the visibility modes set from now on write, when it is not the
    * pass's visibility buffer (mtl_set_visibility_result_buffer). */
   struct pvg_buffer *visibility;
};

struct pvg_compute_encoder {
   struct pvg_encoder e;
   uint32_t pipeline; /* to set again after a blit segment */
   uint32_t threadgroup_memory[4];
   /* The command buffer's reach_serial when the open compute segment named
    * what it reaches. */
   uint32_t named_serial;
};


void
pvg_command_buffer_release_held(struct pvg_command_buffer *cmd)
{
   util_dynarray_foreach(&cmd->held, struct pvg_object *, object)
      mtl_release(*object);
   util_dynarray_clear(&cmd->held);
}

static void
add_op(struct pvg_render_encoder *encoder, struct render_op op)
{
   util_dynarray_append(&encoder->ops, op);
}

/* The argument table at the moment of a draw or a dispatch: a buffer and an
 * offset for each address that changed. */
static void
sync_table(struct pvg_encoder *encoder, struct pvg_render_encoder *render)
{
   struct pvg_argument_table *table = encoder->table;
   if (table == NULL)
      return;
   for (uint32_t b = 0; b < table->count; b++) {
      uint64_t address = table->addresses[b];
      if (address == 0)
         continue;
      uint64_t offset = 0;
      struct pvg_heap *heap =
         pvg_device_heap_at(encoder->cmd->dev, address, &offset);
      if (heap == NULL) {
         pvg_fault(encoder->cmd->dev, PVG_E_table_address_no_heap,
                   PVG_NUMS(address),
                   "an address in the argument table lies in no heap");
         encoder->cmd->failed = true;
         continue;
      }
      pvg_command_buffer_reach_id(encoder->cmd, heap->id);
      for (unsigned stage = 0; stage < 2; stage++) {
         if (render == NULL && stage == 1)
            break;
         if (render && !(encoder->table_stages & (1u << stage)))
            continue;
         if (encoder->bound_valid[stage][b] &&
             encoder->bound_object[stage][b] == heap->id &&
             encoder->bound_offset[stage][b] == offset)
            continue;
         encoder->bound_valid[stage][b] = true;
         encoder->bound_object[stage][b] = heap->id;
         encoder->bound_offset[stage][b] = offset;
         if (render) {
            add_op(render, (struct render_op){
                              .kind = stage == 0 ? OP_VERTEX_BUFFER
                                                 : OP_FRAGMENT_BUFFER,
                              .bind = {b, heap->id, offset},
                           });
         } else {
            pvg_wire_set_buffer(&encoder->cmd->wire, b, heap->id, offset);
         }
      }
   }
}

/* The heaps of the addresses in an encoder's argument table are reached. */
static void
reach_table(struct pvg_encoder *encoder)
{
   struct pvg_argument_table *table = encoder->table;
   if (table == NULL || encoder->cmd->dev->reach_all)
      return;
   for (uint32_t b = 0; b < table->count; b++) {
      uint64_t offset = 0;
      struct pvg_heap *heap = table->addresses[b]
         ? pvg_device_heap_at(encoder->cmd->dev, table->addresses[b], &offset)
         : NULL;
      if (heap)
         pvg_command_buffer_reach_id(encoder->cmd, heap->id);
   }
}

static bool
reached(const struct pvg_command_buffer *cmd, uint32_t id)
{
   return id < 32 * MTL_REACH_WORDS &&
          ((cmd->reach[id / 32] | cmd->reach_pass[id / 32]) &
           (1u << (id % 32)));
}

/* Whether what a draw's sets reach is named by its own render pass alone,
 * and not by every segment of the command buffer after it. An X server
 * draws from some hundreds of pixmaps in one command buffer, a few in each
 * pass. KK_PVG_PASS_REACH=0 keeps it for the whole command buffer. */
static bool
pass_reach(void)
{
   static int pass = -1;
   if (pass < 0) {
      const char *value = getenv("KK_PVG_PASS_REACH");
      pass = !(value && value[0] == '0');
   }
   return pass;
}

/* Whether a set that may change after it is bound makes only the passes
 * that draw with it name every texture: the kind is kept as what a pass's
 * sets reach is, until the pass's segments are written. A game keeps its
 * textures in one such table and has some hundred passes in a command
 * buffer, of which a depth pass, a blit by a shader and the interface's
 * read none of it; each segment that names some thousand textures costs
 * milliseconds on the host's side. KK_PVG_PASS_WHOLE=0 keeps the kind for
 * the whole command buffer, as before. */
static bool
pass_whole(void)
{
   static int pass = -1;
   if (pass < 0) {
      const char *value = getenv("KK_PVG_PASS_WHOLE");
      pass = pass_reach() && !(value && value[0] == '0');
   }
   return pass;
}

/* Whether a segment names every surface's texture and every view of one,
 * as it did before a shader's reach was kept for them too:
 * KK_PVG_SURFACES=all. */
static bool
every_surface(void)
{
   static int every = -1;
   if (every < 0) {
      const char *value = getenv("KK_PVG_SURFACES");
      every = value && strcmp(value, "all") == 0;
   }
   return every;
}

/* Whether a shader of the command buffer reads the surface's texture: a
 * descriptor of a view of it was reached (mtl_reach_texture, which says a
 * linear texture by its heap). */
/* Whether the segment to be written names every texture: its pass, or a
 * dispatch since the pass before, used a set whose descriptors may change
 * after it is bound, which says nothing of what it holds. The other ways the driver does not follow (a kernel's addresses, a
 * geometry or tessellation stage run as kernels, a predicate, a fill of
 * memory) reach memory by its address, which is a heap's and never a
 * texture's: they name every heap, and the textures their sets say. An X
 * server draws its rectangles through a geometry stage, in every command
 * buffer. KK_PVG_REACH=all names every texture as before. */
static bool
every_texture(const struct pvg_command_buffer *cmd)
{
   return cmd->dev->reach_all ||
          ((cmd->reach_whole | cmd->reach_whole_pass) &
           (1u << MTL_REACH_UPDATE_AFTER_BIND));
}

static bool
surface_reached(const struct pvg_command_buffer *cmd,
                const struct pvg_texture *texture)
{
   return every_texture(cmd) || every_surface() ||
          reached(cmd, texture->id) ||
          (texture->heap && reached(cmd, texture->heap->id));
}

/* What a shader of the command buffer may reach by number: the heaps and
 * textures its reach has a bit for, and the heaps an address was handed out
 * of; or, for a command buffer that used a way to memory the driver does
 * not follow, and with KK_PVG_REACH=all, every heap and every texture of
 * the device. Never the scratch page. Only what the device's lists have is
 * named, so a bit left from an object that is gone names nothing, and one
 * whose number another object took names that one, which does no harm.
 *
 * Each is named by the segment and so in its submit's list. A surface's
 * texture that a shader reads is listed too, since the segment names the
 * views of it (use_surface_views), but stays out of useResource: it has no
 * resource id. One that is drawn into or copied is named by its pass or
 * blit. An X server makes every pixmap a surface, some hundreds under a
 * desktop, which is more than a submit takes.
 *
 * Called before the segment begins: the numbers are kept in cmd->names for
 * use_everything, and their count says the room the segment's start needs.
 * A command buffer that reaches everything by number (a set that may change
 * after it is bound) names every texture, some thousand under a game. None
 * when there are more than a submit can name: the command buffer is then
 * failed.
 *
 * Every texture, once a submit (pvg_name_once): the host was seen to give a
 * shader what an earlier render segment of the same submit named by
 * useResource, and naming some thousand costs it milliseconds a segment. So
 * a render segment that would name every texture leaves them to the last
 * one that did, if the commit will send both in one submit
 * (pvg_command_buffer_cut) and no texture was made since; it names its
 * heaps, and its surfaces' views, itself. cmd->listed_by says so to the
 * segment's writer. A compute segment names what it reads itself and is
 * leant on by none: only render segments were tried. With
 * KK_PVG_NAME_ONCE=2 the one that named them may be in an earlier submit of
 * the command buffer; the first such segment of a submit then puts every
 * texture into the submit's list, and names none.
 *
 * In pieces (write_pieces): with `pieces`, a render segment that would
 * name every texture itself, and has enough of them, leaves them at the
 * end of cmd->names, not yet listed, says how many in cmd->pieces and in
 * how many pieces, and returns as if it had named them; its caller writes
 * the pieces and asks again, for what the segment itself then names. */
static uint32_t
reachable(struct pvg_command_buffer *cmd, bool render, bool pieces)
{
   struct pvg_device *dev = cmd->dev;
   uint32_t whole = cmd->reach_whole | cmd->reach_whole_pass;
   bool all = dev->reach_all || whole;
   uint32_t most = dev->max_resources;
   uint32_t n = 0, heaps = 0, surfaces = 0;
   uint32_t index =
      util_dynarray_num_elements(&cmd->segments, struct pvg_command_segment);
   bool once = render && pvg_name_once() && !dev->reach_all &&
               every_texture(cmd);
   /* Whether the textures' names are left to an earlier segment, and
    * whether this one lists them all the same. */
   bool lean = false, list = false;
   /* After pieces that went into submits of their own. */
   bool apart = cmd->named_apart;
   util_dynarray_clear(&cmd->names);
   cmd->listed_by = 0;
   cmd->pieces = 0;
   cmd->named_apart = false;
   if (cmd->failed)
      return 0;
   simple_mtx_lock(&dev->lock);
   if (once && cmd->once_segment != UINT32_MAX &&
       cmd->once_textures == dev->textures_made) {
      uint32_t cut = pvg_command_buffer_cut(cmd, index);
      if (pvg_name_once() == 2 || apart) {
         lean = true;
         list = cmd->once_listed < cut;
      } else {
         lean = cmd->once_segment >= cut;
      }
   }
   pieces = pieces && once && !lean && piece_names() && dev->pieces_target;
   util_dynarray_foreach(&dev->heaps, struct pvg_heap *, heap) {
      if (*heap == dev->scratch)
         continue;
      if (!all && !(*heap)->always && !reached(cmd, (*heap)->id))
         continue;
      if (n < most)
         util_dynarray_append(&cmd->names, (*heap)->id);
      n++;
      heaps++;
      pvg_command_buffer_use(cmd, (*heap)->id, true);
   }
   util_dynarray_foreach(&dev->textures, struct pvg_texture *, texture) {
      /* A surface's texture is an attachment, or a blit's, or read through
       * a view. */
      if ((*texture)->surface) {
         if (surface_reached(cmd, *texture)) {
            pvg_command_buffer_use(cmd, (*texture)->id, false);
            surfaces++;
         }
         continue;
      }
      /* The bridge's own, which no shader reads. */
      if (*texture == dev->pieces_target)
         continue;
      if (!every_texture(cmd) && !reached(cmd, (*texture)->id))
         continue;
      /* Named by the segment this one leans on, and listed by it, or
       * here when that one is in another submit. */
      if (lean) {
         if (list)
            pvg_command_buffer_use(cmd, (*texture)->id, false);
         continue;
      }
      /* In pieces, each piece lists its own. */
      if (!pieces)
         pvg_command_buffer_use(cmd, (*texture)->id, false);
      if (n < most)
         util_dynarray_append(&cmd->names, (*texture)->id);
      n++;
   }
   if (pieces) {
      uint32_t textures = n - heaps;
      uint32_t count =
         n > most || textures < 3 * piece_names()
            ? 0
            : pieces_apart()
                 ? DIV_ROUND_UP(textures, piece_names())
                 : MIN3(DIV_ROUND_UP(textures, piece_names()), pieces_most(),
                        pvg_command_buffer_per_submit(cmd) - 1);
      if (count >= 2) {
         cmd->pieces = textures;
         cmd->piece_count = count;
      } else {
         /* Too few for pieces: named and listed here after all. */
         const uint32_t *ids = cmd->names.data;
         for (uint32_t i = heaps; i < MIN2(n, most); i++)
            pvg_command_buffer_use(cmd, ids[i], false);
      }
   }
   if (lean) {
      if (list)
         cmd->once_listed = index;
      cmd->listed_by = cmd->once_listed + 1;
      /* After pieces apart, the later segments of this submit lean on
       * this one, which lists every texture. */
      if (apart)
         cmd->once_segment = index;
      pvg_count(dev, segments_named_by, 1);
   } else if (once && n <= most) {
      cmd->once_segment = index;
      cmd->once_listed = index;
      cmd->once_textures = dev->textures_made;
   }
   if (!lean && every_texture(cmd))
      pvg_count(dev, segments_whole, 1);
   simple_mtx_unlock(&dev->lock);
   /* What a list near the device's number is made of, said once. */
   if (n + surfaces > dev->max_resources * 3 / 4)
      pvg_fault(dev, PVG_E_segment_list_long,
                PVG_NUMS(heaps, n - heaps, surfaces, whole),
                "a segment names %u heaps, %u textures and %u surfaces' "
                "textures (everything for kinds %#x), of %u heaps and %u "
                "textures the device has",
                heaps, n - heaps, surfaces, whole,
                (uint32_t)util_dynarray_num_elements(&dev->heaps,
                                                     struct pvg_heap *),
                (uint32_t)util_dynarray_num_elements(&dev->textures,
                                                     struct pvg_texture *));
   /* The submit's list, with the surfaces, is held to the device's number
    * at the commit. */
   if (n > most) {
      pvg_fault(dev, PVG_E_segment_list_too_long, PVG_NUMS(n, most),
                "a segment would name %u resources, and a submit takes %u", n,
                most);
      cmd->failed = true;
      util_dynarray_clear(&cmd->names);
      return 0;
   }
   return n;
}

/* useResource, render 137, for what a shader reaches by number: what
 * reachable gathered, PVG_MOST_USED numbers a command.
 * MTLResourceUsageRead | Write, MTLRenderStageVertex | Fragment. */
static void
use_everything(struct pvg_command_buffer *cmd)
{
   const uint32_t *ids = cmd->names.data;
   uint32_t count = util_dynarray_num_elements(&cmd->names, uint32_t);
   for (uint32_t i = 0; i < count; i += PVG_MOST_USED)
      pvg_wire_use_resources(&cmd->wire, ids + i,
                             MIN2(count - i, PVG_MOST_USED), 3, 3);
   pvg_count(cmd->dev, name_bytes, names_size(count));
}

static size_t render_start(uint32_t names);

/* Writes the pieces reachable left in cmd->names: render segments of a
 * pass over the bridge's own small texture, neither loaded nor stored,
 * each with the useResource commands for its piece and nothing else, and
 * its piece in its list. They and the segment that draws have to share a
 * submit, so a submit is ended before them when the one they would be in
 * has too few segments left. reachable has put down the first piece's
 * index as the segment that names every texture (once_segment), so the
 * segment that draws, gathered after this, leans on it. */
static void
write_pieces(struct pvg_command_buffer *cmd)
{
   struct pvg_device *dev = cmd->dev;
   uint32_t textures = cmd->pieces, count = cmd->piece_count;
   uint32_t heaps =
      util_dynarray_num_elements(&cmd->names, uint32_t) - textures;
   uint32_t size = DIV_ROUND_UP(textures, count);
   uint32_t first =
      util_dynarray_num_elements(&cmd->segments, struct pvg_command_segment);
   bool apart = pieces_apart();
   struct pvg_wire_pass pass;

   if ((apart || pvg_command_buffer_slots(cmd, first) < count + 1) &&
       pvg_command_buffer_cut_here(cmd))
      pvg_count(dev, submits_cut_pieces, 1);
   pvg_wire_pass_init(&pass);
   pass.colours[0].texture = dev->pieces_target->render_id;
   pass.colours[0].load = MTL_LOAD_ACTION_DONT_CARE;
   pass.colours[0].store = MTL_STORE_ACTION_DONT_CARE;
   for (uint32_t at = 0; at < textures; at += size) {
      uint32_t n = MIN2(size, textures - at);
      if (!pvg_command_buffer_make_room(cmd, render_start(n) + 128))
         return;
      const uint32_t *ids = (const uint32_t *)cmd->names.data + heaps + at;
      pvg_wire_begin_render(&cmd->wire, &pass);
      for (uint32_t i = 0; i < n; i += PVG_MOST_USED)
         pvg_wire_use_resources(&cmd->wire, ids + i,
                                MIN2(n - i, PVG_MOST_USED), 3, 3);
      for (uint32_t i = 0; i < n; i++)
         pvg_command_buffer_use(cmd, ids[i], false);
      pvg_command_buffer_use(cmd, dev->pieces_target->id, true);
      pvg_command_buffer_segment_end(cmd, PVG_SEGMENT_RENDER);
      if (cmd->failed)
         return;
      pvg_count(dev, name_bytes, names_size(n));
      pvg_count(dev, segments_pieces, 1);
      if (apart)
         pvg_command_buffer_cut_here(cmd);
   }
   cmd->named_apart = apart;
}

/* The most views over surfaces a render segment names, as many numbers as
 * one useResource was seen to take. A compositor has one or two for each
 * buffer of each client that draws with the GPU, and for each buffer of a
 * screen it reads back. */
#define PVG_MOST_SURFACE_VIEWS PVG_MOST_USED

/* The surface a texture or a view lies over, or NULL. */
static struct pvg_heap *
surface_of(struct pvg_texture *texture)
{
   while (texture && texture->parent)
      texture = texture->parent;
   return texture && texture->surface ? texture->heap : NULL;
}

/* useResource for the views over surfaces' textures, which a fragment
 * shader reaches by number: MTLResourceUsageRead, MTLRenderStageFragment, as
 * tools/pvg-wire's surface-view-handle names one. A view of a surface the
 * pass draws into is left out: the pass may not read what it writes. A
 * kernel of a compute segment reaches none, as none was held against the
 * helper there.
 *
 * The command buffer holds the object of each view it names until it is
 * begun again: a segment names every such view of the device, also those
 * their maker lets go of before the segment has run (pvg_surface_view). */
static void
use_surface_views(struct pvg_command_buffer *cmd,
                  const struct pvg_render_pass *pass)
{
   struct pvg_device *dev = cmd->dev;
   uint32_t ids[PVG_MOST_SURFACE_VIEWS];
   uint32_t n = 0, left_out = 0;

   simple_mtx_lock(&dev->lock);
   util_dynarray_foreach(&dev->surface_views, struct pvg_surface_view *,
                         view) {
      struct pvg_heap *surface = surface_of((*view)->texture);
      bool drawn = false;
      /* A view no shader of the command buffer reads has no texture in the
       * submit's list. */
      if (!surface_reached(cmd, (*view)->texture))
         continue;
      for (unsigned i = 0; i < PVG_PASS_ATTACHMENTS && !drawn; i++)
         drawn = surface_of(pass->attachments[i].texture) == surface ||
                 surface_of(pass->attachments[i].resolve) == surface;
      if (drawn)
         continue;
      if (n == ARRAY_SIZE(ids)) {
         left_out++;
         continue;
      }
      struct pvg_object *held = mtl_retain(*view);
      util_dynarray_append(&cmd->held, held);
      ids[n++] = (*view)->id;
   }
   simple_mtx_unlock(&dev->lock);
   if (left_out)
      pvg_fault(dev, PVG_E_surface_views_left_out, PVG_NUMS(n, left_out),
                "a segment names %u views over surfaces, and %u more are "
                "not read by its shaders",
                n, left_out);
   if (n)
      pvg_wire_use_resources(&cmd->wire, ids, n, 1, 2);
}

/* The same for a compute segment, compute 135, read and write. */
static void
use_everything_compute(struct pvg_command_buffer *cmd)
{
   const uint32_t *ids = cmd->names.data;
   uint32_t count = util_dynarray_num_elements(&cmd->names, uint32_t);
   for (uint32_t i = 0; i < count; i += PVG_MOST_USED)
      pvg_wire_use_compute_resources(&cmd->wire, ids + i,
                                     MIN2(count - i, PVG_MOST_USED), 3);
   pvg_count(cmd->dev, name_bytes, names_size(count));
}

static void
encoder_destroy(struct pvg_object *object)
{
   struct pvg_encoder *encoder = (struct pvg_encoder *)object;
   if (encoder->kind == PVG_ENCODER_RENDER) {
      struct pvg_render_encoder *render = (struct pvg_render_encoder *)encoder;
      for (unsigned i = 0; i < PVG_PASS_ATTACHMENTS; i++) {
         mtl_release(render->pass.attachments[i].texture);
         mtl_release(render->pass.attachments[i].resolve);
      }
      mtl_release(render->pass.visibility);
      util_dynarray_fini(&render->ops);
      util_dynarray_fini(&render->lists);
   }
   mtl_release(encoder->table);
   mtl_release(encoder->cmd);
}

static uint32_t
texture_id(struct pvg_texture *texture)
{
   return texture ? texture->render_id : 0;
}

/* What a texture is listed as: the texture a view is of, or for a texture
 * over a buffer (operation 9, mtl_heap.c) the buffer's heap, since such a
 * texture is no resource of its own and the kernel driver refuses it in a
 * list. */
static uint32_t
resource_of(struct pvg_texture *texture)
{
   while (texture->parent)
      texture = texture->parent;
   if (texture->linear)
      return texture->heap->id;
   return texture->id;
}

/* An attachment of a 3D texture names a depth plane where KosmicKrisp says
 * a slice (a 2D view of a 3D image, kk_image.c). */
static void
plane_of_3d(struct pvg_wire_attachment *attachment, struct pvg_texture *texture,
            struct pvg_texture *resolve)
{
   struct pvg_texture *base = texture && texture->parent ? texture->parent : texture;
   if (base && base->desc.type == MTL_TEXTURE_TYPE_3D) {
      attachment->depth_plane = attachment->slice;
      attachment->slice = 0;
   }
   base = resolve && resolve->parent ? resolve->parent : resolve;
   if (base && base->desc.type == MTL_TEXTURE_TYPE_3D) {
      attachment->resolve_depth_plane = attachment->resolve_slice;
      attachment->resolve_slice = 0;
   }
}

/* The texture that holds a Depth32Float_Stencil8's stencil (mtl_heap.c), or
 * the texture itself. */
static struct pvg_texture *
stencil_plane(struct pvg_texture *texture)
{
   if (texture == NULL)
      return NULL;
   struct pvg_texture *base = texture->parent ? texture->parent : texture;
   return base->stencil ? base->stencil : texture;
}

/* What a render segment's start takes before its commands: the segment's
 * head, command 26 of 592 bytes, the useResource commands for `names`
 * numbers and another of the views over surfaces. The state set again
 * comes on top. */
static size_t
render_start(uint32_t names)
{
   return 8 + 592 + names_size(MAX2(names, PVG_MOST_USED)) + 16 +
          4 * PVG_MOST_SURFACE_VIEWS;
}

/* The state an encoder has set before a given command, to set again at the
 * start of a segment that goes on with a pass. */
struct render_state {
   const struct render_op *pipeline, *depth_stencil, *viewport, *scissor,
      *cull, *winding, *stencil, *visibility, *depth_bias, *clip_mode;
   const struct render_op *vertex[PVG_TABLE_BINDINGS],
      *fragment[PVG_TABLE_BINDINGS];
};

static void
keep_state(struct render_state *state, const struct render_op *op)
{
   switch (op->kind) {
   case OP_PIPELINE: state->pipeline = op; break;
   case OP_DEPTH_STENCIL: state->depth_stencil = op; break;
   /* One viewport or several, and one scissor or several: the last set. */
   case OP_VIEWPORT:
   case OP_VIEWPORTS: state->viewport = op; break;
   case OP_SCISSOR:
   case OP_SCISSORS: state->scissor = op; break;
   case OP_DEPTH_BIAS: state->depth_bias = op; break;
   case OP_DEPTH_CLIP_MODE: state->clip_mode = op; break;
   case OP_CULL: state->cull = op; break;
   case OP_WINDING: state->winding = op; break;
   case OP_STENCIL_REFERENCE: state->stencil = op; break;
   case OP_VISIBILITY: state->visibility = op; break;
   case OP_VERTEX_BUFFER:
      if (op->bind.index < PVG_TABLE_BINDINGS)
         state->vertex[op->bind.index] = op;
      break;
   case OP_FRAGMENT_BUFFER:
      if (op->bind.index < PVG_TABLE_BINDINGS)
         state->fragment[op->bind.index] = op;
      break;
   default:
      break;
   }
}

static void
write_op(struct pvg_wire *wire, const struct pvg_render_encoder *render,
         const struct render_op *op)
{
   switch (op->kind) {
   case OP_PIPELINE:
      pvg_wire_set_render_pipeline(wire, op->id);
      break;
   case OP_DEPTH_STENCIL:
      pvg_wire_set_depth_stencil(wire, op->id);
      break;
   case OP_VERTEX_BUFFER:
      pvg_wire_set_vertex_buffer(wire, op->bind.index, op->bind.buffer,
                                 op->bind.offset);
      break;
   case OP_FRAGMENT_BUFFER:
      pvg_wire_set_fragment_buffer(wire, op->bind.index, op->bind.buffer,
                                   op->bind.offset);
      break;
   case OP_VIEWPORT:
      pvg_wire_set_viewport(wire, op->viewport[0], op->viewport[1],
                            op->viewport[2], op->viewport[3], op->viewport[4],
                            op->viewport[5]);
      break;
   case OP_SCISSOR:
      pvg_wire_set_scissor(wire, op->scissor[0], op->scissor[1],
                           op->scissor[2], op->scissor[3]);
      break;
   case OP_CULL:
      pvg_wire_set_cull_mode(wire, op->value[0]);
      break;
   case OP_WINDING:
      pvg_wire_set_front_facing(wire, op->value[0]);
      break;
   case OP_STENCIL_REFERENCE:
      pvg_wire_set_stencil_reference(wire, op->value[0], op->value[1]);
      break;
   case OP_DRAW:
      if (op->draw.instances == 1)
         pvg_wire_draw(wire, op->draw.primitive, op->draw.start,
                       op->draw.count);
      else
         pvg_wire_draw_instanced(wire, op->draw.primitive, op->draw.start,
                                 op->draw.count, op->draw.instances);
      break;
   case OP_DRAW_INDEXED:
      pvg_wire_draw_indexed_base(wire, op->indexed.primitive, op->indexed.count,
                                 op->indexed.index_type, op->indexed.buffer,
                                 op->indexed.offset, op->indexed.instances,
                                 op->indexed.base_vertex,
                                 op->indexed.base_instance);
      break;
   case OP_DRAW_INDIRECT:
      pvg_wire_draw_indirect(wire, op->indirect.primitive, op->indirect.buffer,
                             op->indirect.offset);
      break;
   case OP_DRAW_INDEXED_INDIRECT:
      pvg_wire_draw_indexed_indirect(
         wire, op->indirect.primitive, op->indirect.index_type,
         op->indirect.index_buffer, op->indirect.index_offset,
         op->indirect.buffer, op->indirect.offset);
      break;
   case OP_VISIBILITY:
      pvg_wire_set_visibility_result_mode(wire, op->visibility.mode,
                                          op->visibility.offset);
      break;
   case OP_DEPTH_BIAS:
      pvg_wire_set_depth_bias(wire, op->bias[0], op->bias[1], op->bias[2]);
      break;
   case OP_DEPTH_CLIP_MODE:
      pvg_wire_set_depth_clip_mode(wire, op->value[0]);
      break;
   case OP_VIEWPORTS:
      pvg_wire_set_viewports(
         wire,
         (const double(*)[6])((const uint8_t *)render->lists.data +
                              op->list.offset),
         op->list.count);
      break;
   case OP_SCISSORS:
      pvg_wire_set_scissors(
         wire,
         (const uint64_t(*)[4])((const uint8_t *)render->lists.data +
                                op->list.offset),
         op->list.count);
      break;
   }
}

/* How many bytes a command takes: written once into memory of its own. The
 * longest is render 131 with 16 viewports, 788 bytes. */
static size_t
op_size(const struct pvg_render_encoder *render, const struct render_op *op)
{
   uint8_t bytes[1024];
   struct pvg_wire scratch;
   pvg_wire_init(&scratch, bytes, sizeof(bytes));
   scratch.open = true;
   write_op(&scratch, render, op);
   return scratch.failed ? sizeof(bytes) : scratch.used;
}

static size_t
state_size(const struct pvg_render_encoder *render,
           const struct render_state *state)
{
   size_t size = 0;
   const struct render_op *ops[] = {
      state->pipeline,   state->depth_stencil, state->viewport,
      state->scissor,    state->cull,          state->winding,
      state->stencil,    state->visibility,    state->depth_bias,
      state->clip_mode,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(ops); i++)
      size += ops[i] ? op_size(render, ops[i]) : 0;
   for (unsigned b = 0; b < PVG_TABLE_BINDINGS; b++) {
      size += state->vertex[b] ? op_size(render, state->vertex[b]) : 0;
      size += state->fragment[b] ? op_size(render, state->fragment[b]) : 0;
   }
   return size;
}

static void
write_state(struct pvg_wire *wire, const struct pvg_render_encoder *render,
            const struct render_state *state)
{
   const struct render_op *ops[] = {
      state->pipeline,   state->depth_stencil, state->viewport,
      state->scissor,    state->cull,          state->winding,
      state->stencil,    state->visibility,    state->depth_bias,
      state->clip_mode,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(ops); i++) {
      if (ops[i])
         write_op(wire, render, ops[i]);
   }
   for (unsigned b = 0; b < PVG_TABLE_BINDINGS; b++) {
      if (state->vertex[b])
         write_op(wire, render, state->vertex[b]);
      if (state->fragment[b])
         write_op(wire, render, state->fragment[b]);
   }
}

static bool
op_draws(const struct render_op *op)
{
   return op->kind == OP_DRAW || op->kind == OP_DRAW_INDEXED ||
          op->kind == OP_DRAW_INDIRECT ||
          op->kind == OP_DRAW_INDEXED_INDIRECT;
}

static bool
op_counts(const struct render_op *op)
{
   return op->kind == OP_VISIBILITY &&
          op->visibility.mode != MTL_VISIBILITY_RESULT_MODE_DISABLED;
}

/* Whether a draw comes at or after command `from` before another visibility
 * mode is set: whether the mode set before `from` still counts anything. */
static bool
visibility_goes_on(const struct render_op *ops, uint32_t from, uint32_t count)
{
   for (uint32_t i = from; i < count; i++) {
      if (ops[i].kind == OP_VISIBILITY)
         return false;
      if (op_draws(&ops[i]))
         return true;
   }
   return false;
}

/* Writes a render encoder's commands, as one segment or, when they are more
 * than one segment holds, as several: each after the first loads what the
 * one before it stored, and each but the last stores.
 *
 * Each part is a pass of its own to the host, and a pass has one visibility
 * buffer, into which the host writes a result for every offset a mode was
 * set with, a 0 where no draw followed. So:
 * - a part ends before a visibility mode that writes into another buffer
 *   than the part's (the device has several, of the 32768 results the host
 *   writes each: 256 KiB from a heap's start);
 * - the mode kept from the part before is not set again where another mode
 *   comes before any draw: it would write 0 over a result that part wrote;
 * - where the room ends between a query's draws the part ends before the
 *   query's mode instead, if it can, for its second part would write over
 *   what its first counted. A query with more draws than a segment holds
 *   still loses those of its earlier parts. */
static void
write_render(struct pvg_render_encoder *render)
{
   struct pvg_command_buffer *cmd = render->e.cmd;
   struct pvg_wire *wire = &cmd->wire;
   struct pvg_wire_pass pass;

   pvg_wire_pass_init(&pass);
   for (unsigned i = 0; i < PVG_WIRE_MOST_COLOURS; i++) {
      struct pvg_pass_attachment *a =
         &render->pass.attachments[PVG_PASS_COLOUR + i];
      pass.colours[i] = a->wire;
      pass.colours[i].texture = texture_id(a->texture);
      pass.colours[i].resolve_texture = texture_id(a->resolve);
      plane_of_3d(&pass.colours[i], a->texture, a->resolve);
      if (a->texture)
         pvg_command_buffer_written(cmd, resource_of(a->texture));
      if (a->resolve)
         pvg_command_buffer_written(cmd, resource_of(a->resolve));
   }
   pass.depth = render->pass.attachments[PVG_PASS_DEPTH].wire;
   pass.depth.texture = texture_id(render->pass.attachments[PVG_PASS_DEPTH].texture);
   pass.depth.resolve_texture =
      texture_id(render->pass.attachments[PVG_PASS_DEPTH].resolve);
   pass.stencil = render->pass.attachments[PVG_PASS_STENCIL].wire;
   pass.stencil.texture = texture_id(
      stencil_plane(render->pass.attachments[PVG_PASS_STENCIL].texture));
   pass.stencil.resolve_texture = texture_id(
      stencil_plane(render->pass.attachments[PVG_PASS_STENCIL].resolve));
   for (unsigned i = PVG_PASS_DEPTH; i <= PVG_PASS_STENCIL; i++) {
      struct pvg_texture *t = render->pass.attachments[i].texture;
      struct pvg_texture *r = render->pass.attachments[i].resolve;
      if (i == PVG_PASS_STENCIL) {
         t = stencil_plane(t);
         r = stencil_plane(r);
      }
      if (t)
         pvg_command_buffer_written(cmd, resource_of(t));
      if (r)
         pvg_command_buffer_written(cmd, resource_of(r));
   }
   pass.width = render->pass.width;
   pass.height = render->pass.height;
   pass.array_length = render->pass.array_length;
   /* The visibility buffer is its heap's object; the offsets of render 132
    * are counted from the heap's start. */
   if (render->pass.visibility)
      pass.visibility_buffer = render->pass.visibility->heap->id;

   const struct render_op *ops = render->ops.data;
   uint32_t op_count =
      util_dynarray_num_elements(&render->ops, struct render_op);
   struct render_state state = {0};
   uint32_t next = 0;
   bool first = true;
   do {
      /* What fits: the commands from `next` on that the room here takes, or
       * a fresh buffer object's when not all of them fit here. */
      if (!first && state.visibility &&
          !visibility_goes_on(ops, next, op_count))
         state.visibility = NULL;
      /* A segment that would name every texture has them named in
       * pieces before it, and names what is left. */
      if (piece_names() && every_texture(cmd))
         pvg_device_pieces_target(cmd->dev);
      uint32_t names = reachable(cmd, true, true);
      if (cmd->pieces) {
         write_pieces(cmd);
         names = reachable(cmd, true, false);
      }
      size_t start = render_start(names) +
                     (first ? 0 : state_size(render, &state));
      /* The buffer this part's visibility results go to, once known. */
      struct pvg_buffer *kept =
         !first && state.visibility && op_counts(state.visibility)
            ? state.visibility->visibility.buffer
            : NULL;
      struct pvg_buffer *counted = kept;
      bool other = false;
      uint32_t n = 0;
      for (int tries = 0; tries < 2; tries++) {
         if (!pvg_command_buffer_make_room(cmd, start + 128))
            return;
         size_t room = pvg_command_buffer_room(cmd) - start;
         size_t used = 0;
         counted = kept;
         other = false;
         for (n = 0; next + n < op_count; n++) {
            const struct render_op *op = &ops[next + n];
            if (op_counts(op) && counted && op->visibility.buffer != counted) {
               other = true;
               break;
            }
            size_t size = op_size(render, op);
            if (used + size > room)
               break;
            used += size;
            if (op_counts(op))
               counted = op->visibility.buffer;
         }
         /* All of them, or as many as a fresh buffer object would take, or
          * all that count into this part's visibility buffer. */
         if (next + n == op_count || other ||
             room + start >= pvg_command_buffer_fresh_room())
            break;
         /* Not all of them here: in the next buffer object. */
         if (!pvg_command_buffer_make_room(cmd, SIZE_MAX))
            return;
      }
      /* A pass with no commands, that only clears, is one segment. */
      if (n == 0 && next < op_count) {
         pvg_fault(cmd->dev, PVG_E_render_command_no_room, PVG_NUMS(0),
                   "a render command does not fit a segment");
         cmd->failed = true;
         return;
      }
      if (other)
         pvg_count(cmd->dev, passes_cut_queries, 1);
      /* The room ended between a query's draws: end before its mode. */
      if (!other && next + n < op_count &&
          ops[next + n].kind != OP_VISIBILITY) {
         uint32_t at = n;
         while (at > 0 && ops[next + at - 1].kind != OP_VISIBILITY)
            at--;
         if (at > 1 && op_counts(&ops[next + at - 1]))
            n = at - 1;
      }
      /* What the part counts into: the kept mode's buffer, or that of the
       * first mode in it, or the pass's own as a pass with no query has. */
      counted = kept;
      for (uint32_t i = next; counted == NULL && i < next + n; i++) {
         if (op_counts(&ops[i]))
            counted = ops[i].visibility.buffer;
      }
      if (counted == NULL)
         counted = render->pass.visibility;
      bool last = next + n == op_count;
      struct pvg_wire_pass part = pass;
      part.visibility_buffer = counted ? counted->heap->id : 0;
      struct pvg_wire_attachment *all[2 + PVG_WIRE_MOST_COLOURS];
      all[0] = &part.depth;
      all[1] = &part.stencil;
      for (unsigned i = 0; i < PVG_WIRE_MOST_COLOURS; i++)
         all[2 + i] = &part.colours[i];
      for (unsigned i = 0; i < ARRAY_SIZE(all); i++) {
         if (all[i]->texture == 0)
            continue;
         if (!first)
            all[i]->load = MTL_LOAD_ACTION_LOAD;
         if (!last)
            all[i]->store = MTL_STORE_ACTION_STORE;
      }
      if (!first || !last)
         pvg_log("a render pass in parts: commands %u to %u of %u\n", next,
                 next + n, op_count);

      pvg_wire_begin_render(wire, &part);
      use_everything(cmd);
      use_surface_views(cmd, &render->pass);
      for (unsigned i = 0; i < PVG_PASS_ATTACHMENTS; i++) {
         struct pvg_texture *t = render->pass.attachments[i].texture;
         struct pvg_texture *r = render->pass.attachments[i].resolve;
         if (i == PVG_PASS_STENCIL) {
            t = stencil_plane(t);
            r = stencil_plane(r);
         }
         if (t)
            pvg_command_buffer_use(cmd, resource_of(t), true);
         if (r)
            pvg_command_buffer_use(cmd, resource_of(r), true);
      }
      if (counted)
         pvg_command_buffer_use(cmd, counted->heap->id, true);
      if (!first)
         write_state(wire, render, &state);
      for (uint32_t i = next; i < next + n; i++) {
         write_op(wire, render, &ops[i]);
         keep_state(&state, &ops[i]);
      }
      pvg_command_buffer_segment_end(cmd, PVG_SEGMENT_RENDER);
      if (cmd->listed_by && !cmd->failed)
         util_dynarray_top_ptr(&cmd->segments, struct pvg_command_segment)
            ->listed_by = cmd->listed_by;
      next += n;
      first = false;
   } while (next < op_count && !cmd->failed);
   /* The pass's draws are written: what their sets reached is the next
    * pass's to say again, at its own draws. */
   if (pass_reach())
      memset(cmd->reach_pass, 0, sizeof(cmd->reach_pass));
   cmd->reach_whole_pass = 0;
}

/* Ends the segment a compute encoder has open, if it has one. */
static void
end_open(struct pvg_encoder *e)
{
   if (e->open != PVG_OPEN_NONE)
      pvg_command_buffer_segment_end(e->cmd, e->open == PVG_OPEN_BLIT
                                                ? PVG_SEGMENT_BLIT
                                                : PVG_SEGMENT_COMPUTE);
   e->open = PVG_OPEN_NONE;
}

/* Common encoder utils */
void
mtl_end_encoding(void *encoder)
{
   struct pvg_encoder *e = encoder;
   if (e->kind == PVG_ENCODER_RENDER)
      write_render((struct pvg_render_encoder *)e);
   else
      end_open(e);
   e->open = PVG_OPEN_NONE;
}

void
mtl_barrier_after_stages(void *encoder, enum mtl_stages after_stages,
                         enum mtl_stages before_queue_stages)
{
   /* Between segments the old encoders order their work themselves; whether
    * that holds for the helper's buffers is open. Inside a compute segment
    * compute 215. */
   struct pvg_encoder *e = encoder;
   if (e->kind == PVG_ENCODER_COMPUTE && e->open == PVG_OPEN_COMPUTE)
      pvg_wire_memory_barrier(&e->cmd->wire, MTL_BARRIER_SCOPE_BUFFERS |
                                                MTL_BARRIER_SCOPE_TEXTURES);
}

void
mtl_barrier_after_encoder_stages(void *encoder, enum mtl_stages after_stages,
                                 enum mtl_stages before_queue_stages)
{
   mtl_barrier_after_stages(encoder, after_stages, before_queue_stages);
}

void
mtl_barrier_after_queue_stages(void *encoder,
                               enum mtl_stages after_queue_stages,
                               enum mtl_stages before_stages)
{
   mtl_barrier_after_stages(encoder, after_queue_stages, before_stages);
}

void
mtl_update_fence(void *encoder, mtl_fence *fence, enum mtl_stages after_stages)
{
   /* Unused by the driver. */
}

void
mtl_wait_for_fence(void *encoder, mtl_fence *fence,
                   enum mtl_stages before_stages)
{
}

void
mtl_encoder_set_label(void *encoder, const char *label)
{
}

void
mtl_encoder_insert_debug_signpost(void *encoder, const char *label)
{
}

void
mtl_encoder_push_debug_group(void *encoder, const char *label)
{
}

void
mtl_encoder_pop_debug_group(void *encoder)
{
}

/* MTLComputeEncoder */

/* A compute or blit segment's commands are written as they come. When the
 * open one has less room than this, it ends, and the next command opens
 * another in the room that is left, or in the next buffer object. The most
 * a command takes is 96 bytes, compute 135 with 256 numbers 1040. */
#define PVG_COMPUTE_ROOM 2048
#define PVG_COMPUTE_START 4096

static void
open_compute(struct pvg_compute_encoder *c)
{
   struct pvg_encoder *e = &c->e;
   if (e->open == PVG_OPEN_COMPUTE &&
       pvg_command_buffer_room(e->cmd) >= PVG_COMPUTE_ROOM)
      return;
   end_open(e);
   /* Compute 135 for what a kernel reaches by number has its room too. */
   if (!pvg_command_buffer_make_room(
          e->cmd,
          PVG_COMPUTE_START + names_size(reachable(e->cmd, false, false))))
      return;
   pvg_wire_begin_compute(&e->cmd->wire);
   e->open = PVG_OPEN_COMPUTE;
   memset(e->bound_valid, 0, sizeof(e->bound_valid));
   if (c->pipeline)
      pvg_wire_set_compute_pipeline(&e->cmd->wire, c->pipeline);
   for (unsigned i = 0; i < ARRAY_SIZE(c->threadgroup_memory); i++) {
      if (c->threadgroup_memory[i])
         pvg_wire_set_threadgroup_memory_length(&e->cmd->wire, i,
                                                c->threadgroup_memory[i]);
   }
   /* Compute 135: what a kernel reaches by number. */
   use_everything_compute(e->cmd);
   c->named_serial = e->cmd->reach_serial;
}

/* Before a dispatch: what its argument table and its indirect buffer point
 * at is reached, and an open compute segment that named less than the
 * command buffer reaches now ends, so that the dispatch goes into one that
 * names it all. */
static void
reach_for_dispatch(struct pvg_compute_encoder *c, struct pvg_heap *indirect)
{
   struct pvg_encoder *e = &c->e;
   reach_table(e);
   if (indirect)
      pvg_command_buffer_reach_id(e->cmd, indirect->id);
   if (e->open == PVG_OPEN_COMPUTE && c->named_serial != e->cmd->reach_serial)
      end_open(e);
}

static void
open_blit(struct pvg_compute_encoder *c)
{
   struct pvg_encoder *e = &c->e;
   if (e->open == PVG_OPEN_BLIT &&
       pvg_command_buffer_room(e->cmd) >= PVG_COMPUTE_ROOM)
      return;
   end_open(e);
   if (!pvg_command_buffer_make_room(e->cmd, PVG_COMPUTE_START))
      return;
   pvg_wire_begin_blit(&e->cmd->wire);
   e->open = PVG_OPEN_BLIT;
}

/* Whether a blit segment ends before the copy that would bring its list of
 * resources past what a submit takes. A blit segment names what each of its
 * copies reads and writes, and a segment has room for some hundreds of
 * copies: a game that fills its textures out of one buffer in one command
 * buffer named 348 in one segment, and a submit takes 256. The commit can
 * halve a submit down to one segment and no further, so the segment is cut
 * here, between two copies, where nothing is left open: the parts are
 * segments like any other, in their order, and a timestamp counts them as
 * they are. KK_PVG_CUT=0 leaves the segment whole, to be refused at the
 * commit (E30).
 *
 * A render or a compute segment is not cut: its list is what its shaders
 * reach, said once at its start, and each part would say the same again. */
static bool
cut_segments(void)
{
   static int cut = -1;
   if (cut < 0) {
      const char *value = getenv("KK_PVG_CUT");
      cut = !(value && value[0] == '0');
   }
   return cut;
}

/* The open segment's use of an object, or NULL when it has not named it:
 * the object that has the number now, not one that had it before. */
static struct pvg_use *
open_use(struct pvg_command_buffer *cmd, uint32_t id)
{
   if (id == 0 || id >= cmd->dev->max_objects)
      return NULL;
   uint32_t gen = p_atomic_read(&cmd->dev->id_gen[id]);
   uint32_t count = util_dynarray_num_elements(&cmd->uses, struct pvg_use);
   for (uint32_t u = cmd->open_uses; u < count; u++) {
      struct pvg_use *use =
         util_dynarray_element(&cmd->uses, struct pvg_use, u);
      if (use->id == id && use->gen == gen)
         return use;
   }
   return NULL;
}

/* A copy of the open blit segment names a resource. Each is named once in
 * a segment, so that the number of its uses is the length of its list;
 * with KK_PVG_CUT=0 once for each copy, as before. */
static void
blit_use(struct pvg_command_buffer *cmd, uint32_t id, bool written)
{
   struct pvg_use *use = cut_segments() ? open_use(cmd, id) : NULL;
   if (use == NULL)
      pvg_command_buffer_use(cmd, id, written);
   else if (written)
      use->flags |= PVG_RESOURCE_WRITTEN;
}

/* A blit segment for one copy between two resources: the open one, unless
 * it has no room, or would with this copy name more than a submit takes. */
static void
open_blit_for(struct pvg_compute_encoder *c, uint32_t a, uint32_t b)
{
   struct pvg_encoder *e = &c->e;
   struct pvg_command_buffer *cmd = e->cmd;
   if (e->open == PVG_OPEN_BLIT && cut_segments()) {
      uint32_t named =
         util_dynarray_num_elements(&cmd->uses, struct pvg_use) -
         cmd->open_uses;
      uint32_t fresh = !open_use(cmd, a) + (b != a && !open_use(cmd, b));
      if (named && named + fresh > cmd->dev->max_resources) {
         end_open(e);
         pvg_count(cmd->dev, segments_cut, 1);
      }
   }
   open_blit(c);
}

mtl_compute_encoder *
mtl_new_compute_command_encoder(mtl_command_buffer *cmd_buffer)
{
   struct pvg_compute_encoder *c =
      pvg_object_new(sizeof(*c), PVG_TYPE_ENCODER, encoder_destroy);
   if (c == NULL)
      return NULL;
   c->e.kind = PVG_ENCODER_COMPUTE;
   c->e.cmd = mtl_retain(cmd_buffer);
   return c;
}

static bool
buffer_at(struct pvg_encoder *e, struct pvg_buffer *buffer, uint32_t *id,
          uint64_t *offset)
{
   if (buffer == NULL)
      return false;
   *id = buffer->heap->id;
   *offset += buffer->offset;
   return true;
}

void
mtl_copy_from_buffer_to_buffer(mtl_compute_encoder *encoder,
                               mtl_buffer *src_buf, size_t src_offset,
                               mtl_buffer *dst_buf, size_t dst_offset,
                               size_t size)
{
   struct pvg_compute_encoder *c = encoder;
   uint32_t src, dst;
   uint64_t so = src_offset, d = dst_offset;
   if (!buffer_at(&c->e, src_buf, &src, &so) ||
       !buffer_at(&c->e, dst_buf, &dst, &d))
      return;
   open_blit_for(c, src, dst);
   pvg_wire_copy_buffer(&c->e.cmd->wire, src, so, dst, d, size);
   blit_use(c->e.cmd, src, false);
   blit_use(c->e.cmd, dst, true);
}

static uint32_t
base_id(struct pvg_texture *texture)
{
   /* A view that waited for its number has it before a blit names it. */
   pvg_view_need(texture);
   return texture->render_id;
}

/* The plane of a Depth32Float_Stencil8 a blit's options name. */
static struct pvg_texture *
blit_plane(struct pvg_texture *texture, enum mtl_blit_options options)
{
   if (options & MTL_BLIT_OPTION_STENCIL_FROM_DEPTH_STENCIL)
      return stencil_plane(texture);
   return texture;
}

void
mtl_copy_from_buffer_to_texture(mtl_compute_encoder *encoder,
                                struct mtl_buffer_image_copy *data)
{
   struct pvg_compute_encoder *c = encoder;
   struct pvg_texture *texture = data->image;
   uint32_t buffer;
   uint64_t offset = data->buffer_offset_B;
   if (!buffer_at(&c->e, data->buffer, &buffer, &offset) || texture == NULL)
      return;
   texture = blit_plane(texture, data->options);
   uint64_t size[3] = {data->image_size.x, data->image_size.y,
                       data->image_size.z};
   uint64_t origin[3] = {data->image_origin.x, data->image_origin.y,
                         data->image_origin.z};
   open_blit_for(c, buffer, resource_of(texture));
   pvg_wire_copy_buffer_to_texture(&c->e.cmd->wire, buffer, offset,
                                   data->buffer_stride_B,
                                   data->buffer_2d_image_size_B, size,
                                   base_id(texture), data->image_slice,
                                   data->image_level, origin);
   blit_use(c->e.cmd, buffer, false);
   blit_use(c->e.cmd, resource_of(texture), true);
   pvg_command_buffer_written(c->e.cmd, resource_of(texture));
}

void
mtl_copy_from_texture_to_buffer(mtl_compute_encoder *encoder,
                                struct mtl_buffer_image_copy *data)
{
   struct pvg_compute_encoder *c = encoder;
   struct pvg_texture *texture = data->image;
   uint32_t buffer;
   uint64_t offset = data->buffer_offset_B;
   if (!buffer_at(&c->e, data->buffer, &buffer, &offset) || texture == NULL)
      return;
   texture = blit_plane(texture, data->options);
   uint64_t size[3] = {data->image_size.x, data->image_size.y,
                       data->image_size.z};
   uint64_t origin[3] = {data->image_origin.x, data->image_origin.y,
                         data->image_origin.z};
   open_blit_for(c, resource_of(texture), buffer);
   pvg_wire_copy_texture_to_buffer(&c->e.cmd->wire, base_id(texture),
                                   data->image_slice, data->image_level, origin,
                                   size, buffer, offset, data->buffer_stride_B,
                                   data->buffer_2d_image_size_B);
   blit_use(c->e.cmd, resource_of(texture), false);
   blit_use(c->e.cmd, buffer, true);
}

void
mtl_copy_from_texture_to_texture(
   mtl_compute_encoder *encoder, mtl_texture *src_tex_handle, size_t src_slice,
   size_t src_level, struct mtl_origin src_origin, struct mtl_size src_size,
   mtl_texture *dst_tex_handle, size_t dst_slice, size_t dst_level,
   struct mtl_origin dst_origin)
{
   struct pvg_compute_encoder *c = encoder;
   uint64_t so[3] = {src_origin.x, src_origin.y, src_origin.z};
   uint64_t size[3] = {src_size.x, src_size.y, src_size.z};
   uint64_t d[3] = {dst_origin.x, dst_origin.y, dst_origin.z};
   open_blit_for(c, resource_of(src_tex_handle), resource_of(dst_tex_handle));
   pvg_wire_copy_texture(&c->e.cmd->wire, base_id(src_tex_handle), src_slice,
                         src_level, so, size, base_id(dst_tex_handle),
                         dst_slice, dst_level, d);
   blit_use(c->e.cmd, resource_of(src_tex_handle), false);
   blit_use(c->e.cmd, resource_of(dst_tex_handle), true);
   pvg_command_buffer_written(c->e.cmd, resource_of(dst_tex_handle));
   /* A Depth32Float_Stencil8's stencil is a texture of its own. */
   struct pvg_texture *src_stencil = stencil_plane(src_tex_handle);
   struct pvg_texture *dst_stencil = stencil_plane(dst_tex_handle);
   if (src_stencil != (struct pvg_texture *)src_tex_handle &&
       dst_stencil != (struct pvg_texture *)dst_tex_handle) {
      open_blit_for(c, resource_of(src_stencil), resource_of(dst_stencil));
      pvg_wire_copy_texture(&c->e.cmd->wire, base_id(src_stencil), src_slice,
                            src_level, so, size, base_id(dst_stencil),
                            dst_slice, dst_level, d);
      blit_use(c->e.cmd, resource_of(src_stencil), false);
      blit_use(c->e.cmd, resource_of(dst_stencil), true);
      pvg_command_buffer_written(c->e.cmd, resource_of(dst_stencil));
   }
}

void
mtl_compute_set_pipeline_state(mtl_compute_encoder *encoder,
                               mtl_compute_pipeline_state *state_handle)
{
   struct pvg_compute_encoder *c = encoder;
   struct pvg_pipeline *pipeline = state_handle;
   if (pipeline == NULL || pipeline->id == 0) {
      pvg_fault(c->e.cmd->dev, PVG_E_compute_pipeline_no_code, PVG_NUMS(0),
                "a compute pipeline with no code is not sent");
      c->e.cmd->failed = true;
      return;
   }
   c->pipeline = pipeline->id;
   if (c->e.open == PVG_OPEN_COMPUTE)
      pvg_wire_set_compute_pipeline(&c->e.cmd->wire, pipeline->id);
}

void
mtl_compute_set_argument_table(mtl_compute_encoder *encoder,
                               mtl_argument_table *table)
{
   struct pvg_compute_encoder *c = encoder;
   mtl_release(c->e.table);
   c->e.table = mtl_retain(table);
   memset(c->e.bound_valid, 0, sizeof(c->e.bound_valid));
}

void
mtl_set_threadgroup_memory_length(mtl_compute_encoder *encoder,
                                  uint32_t length, uint32_t index)
{
   struct pvg_compute_encoder *c = encoder;
   if (index < ARRAY_SIZE(c->threadgroup_memory))
      c->threadgroup_memory[index] = length;
   if (c->e.open == PVG_OPEN_COMPUTE)
      pvg_wire_set_threadgroup_memory_length(&c->e.cmd->wire, index, length);
}

void
mtl_dispatch_threads(mtl_compute_encoder *encoder, struct mtl_size grid_size,
                     struct mtl_size local_size)
{
   struct pvg_compute_encoder *c = encoder;
   reach_for_dispatch(c, NULL);
   open_compute(c);
   sync_table(&c->e, NULL);
   if (local_size.x == 0 || local_size.y == 0 || local_size.z == 0) {
      pvg_fault(c->e.cmd->dev, PVG_E_dispatch_empty_group, PVG_NUMS(0),
                "a dispatch with an empty group");
      c->e.cmd->failed = true;
      return;
   }
   uint64_t threads[3] = {local_size.x, local_size.y, local_size.z};
   /* Whole groups by 200, as before; a grid that is not made of them by
    * 202, which cuts the last groups short. */
   if (grid_size.x % local_size.x || grid_size.y % local_size.y ||
       grid_size.z % local_size.z) {
      uint64_t grid[3] = {grid_size.x, grid_size.y, grid_size.z};
      pvg_wire_dispatch_threads(&c->e.cmd->wire, grid, threads);
      return;
   }
   uint64_t groups[3] = {grid_size.x / local_size.x, grid_size.y / local_size.y,
                         grid_size.z / local_size.z};
   pvg_wire_dispatch(&c->e.cmd->wire, groups, threads);
}

void
mtl_dispatch_threadgroups_with_indirect_buffer(mtl_compute_encoder *encoder,
                                               uint64_t addr,
                                               struct mtl_size local_size)
{
   struct pvg_compute_encoder *c = encoder;
   uint64_t offset = 0;
   struct pvg_heap *heap = pvg_device_heap_at(c->e.cmd->dev, addr, &offset);
   reach_for_dispatch(c, heap);
   open_compute(c);
   sync_table(&c->e, NULL);
   if (heap == NULL) {
      pvg_fault(c->e.cmd->dev, PVG_E_indirect_dispatch_no_heap,
                PVG_NUMS(addr),
                "an indirect dispatch's address lies in no heap");
      c->e.cmd->failed = true;
      return;
   }
   uint64_t threads[3] = {local_size.x, local_size.y, local_size.z};
   pvg_wire_dispatch_indirect(&c->e.cmd->wire, heap->id, offset, threads);
}

void
mtl_dispatch_threads_with_indirect_buffer(mtl_compute_encoder *encoder,
                                          uint64_t addr)
{
   struct pvg_compute_encoder *c = encoder;
   pvg_fault(c->e.cmd->dev, PVG_E_dispatch_threads_indirect, PVG_NUMS(0),
             "a dispatch of threads from an indirect buffer has no "
             "counterpart");
   c->e.cmd->failed = true;
}

/* MTLRenderEncoder */
mtl_render_encoder *
mtl_new_render_command_encoder_with_descriptor(
   mtl_command_buffer *command_buffer, mtl_render_pass_descriptor *descriptor)
{
   struct pvg_render_encoder *r =
      pvg_object_new(sizeof(*r), PVG_TYPE_ENCODER, encoder_destroy);
   if (r == NULL)
      return NULL;
   r->e.kind = PVG_ENCODER_RENDER;
   r->e.cmd = mtl_retain(command_buffer);
   r->e.open = PVG_OPEN_RENDER;
   r->pass = *(struct pvg_render_pass *)descriptor;
   /* A pass with nothing attached draws into the device's stand-in: the
    * device refuses it otherwise (pvg_device_stand_in). The pipelines of
    * such a pass name the stand-in's format (mtl_compiler.c). */
   struct pvg_texture *stand_in = NULL;
   bool attached = false;
   for (unsigned i = 0; i < PVG_PASS_ATTACHMENTS; i++)
      attached |= r->pass.attachments[i].texture != NULL;
   if (!attached)
      stand_in =
         pvg_device_stand_in(r->e.cmd->dev, r->pass.width, r->pass.height);
   if (stand_in) {
      struct pvg_pass_attachment *a = &r->pass.attachments[PVG_PASS_COLOUR];
      memset(&a->wire, 0, sizeof(a->wire));
      a->wire.load = MTL_LOAD_ACTION_DONT_CARE;
      a->wire.store = MTL_STORE_ACTION_DONT_CARE;
      a->texture = stand_in;
      a->resolve = NULL;
   }
   for (unsigned i = 0; i < PVG_PASS_ATTACHMENTS; i++) {
      mtl_retain(r->pass.attachments[i].texture);
      mtl_retain(r->pass.attachments[i].resolve);
      /* A view that waited for its number and got none when the pass was
       * handed it (mtl_render_state.c), nor now: the pass can't draw into
       * its texture in the view's place, so the command buffer is not
       * sent. */
      struct pvg_texture *both[2] = {r->pass.attachments[i].texture,
                                     r->pass.attachments[i].resolve};
      for (unsigned t = 0; t < 2; t++) {
         if (pvg_view_need(both[t]))
            continue;
         pvg_fault(r->e.cmd->dev, PVG_E_view_no_number,
                   PVG_NUMS(both[t]->parent->id, both[t]->shape.format,
                            both[t]->shape.type, 2),
                   "a view of texture %u in format %u got no object number "
                   "when a pass first drew into it",
                   both[t]->parent->id, both[t]->shape.format);
         r->e.cmd->failed = true;
      }
   }
   /* The pass keeps the stand-in from here. */
   mtl_release(stand_in);
   mtl_retain(r->pass.visibility);
   util_dynarray_init(&r->ops, NULL);
   util_dynarray_init(&r->lists, NULL);
   return r;
}

void
mtl_set_viewports(mtl_render_encoder *encoder, struct mtl_viewport *viewports,
                  uint32_t count)
{
   if (count == 0)
      return;
   if (count > 1) {
      /* Render 131, held against the helper and Metal's picture
       * (tools/pvg-wire's README, viewports). */
      struct pvg_render_encoder *r = encoder;
      struct render_op op = {.kind = OP_VIEWPORTS};
      op.list.offset = r->lists.size;
      op.list.count = count;
      for (uint32_t i = 0; i < count; i++) {
         const double v[6] = {viewports[i].originX, viewports[i].originY,
                              viewports[i].width,   viewports[i].height,
                              viewports[i].znear,   viewports[i].zfar};
         util_dynarray_append_array(&r->lists, double, v, 6);
      }
      add_op(r, op);
      return;
   }
   struct render_op op = {.kind = OP_VIEWPORT};
   op.viewport[0] = viewports[0].originX;
   op.viewport[1] = viewports[0].originY;
   op.viewport[2] = viewports[0].width;
   op.viewport[3] = viewports[0].height;
   op.viewport[4] = viewports[0].znear;
   op.viewport[5] = viewports[0].zfar;
   add_op(encoder, op);
}

void
mtl_set_scissor_rects(mtl_render_encoder *encoder,
                      struct mtl_scissor_rect *scissor_rects, uint32_t count)
{
   if (count == 0)
      return;
   if (count > 1) {
      /* Render 118, as render 131 above. */
      struct pvg_render_encoder *r = encoder;
      struct render_op op = {.kind = OP_SCISSORS};
      op.list.offset = r->lists.size;
      op.list.count = count;
      for (uint32_t i = 0; i < count; i++) {
         const uint64_t rect[4] = {scissor_rects[i].x, scissor_rects[i].y,
                                   scissor_rects[i].width,
                                   scissor_rects[i].height};
         util_dynarray_append_array(&r->lists, uint64_t, rect, 4);
      }
      add_op(r, op);
      return;
   }
   add_op(encoder, (struct render_op){
                      .kind = OP_SCISSOR,
                      .scissor = {scissor_rects[0].x, scissor_rects[0].y,
                                  scissor_rects[0].width,
                                  scissor_rects[0].height},
                   });
}

void
mtl_render_set_pipeline_state(mtl_render_encoder *encoder,
                              mtl_render_pipeline_state *pipeline)
{
   struct pvg_render_encoder *r = encoder;
   struct pvg_pipeline *p = pipeline;
   if (p == NULL || p->id == 0) {
      pvg_fault(r->e.cmd->dev, PVG_E_render_pipeline_no_code, PVG_NUMS(0),
                "a render pipeline with no code is not sent");
      r->e.cmd->failed = true;
      return;
   }
   pvg_log("render pipeline %u set\n", p->id);
   pvg_pipeline_named(r->e.cmd, p);
   add_op(r, (struct render_op){.kind = OP_PIPELINE, .id = p->id});
}

void
mtl_set_depth_stencil_state(mtl_render_encoder *encoder,
                            mtl_depth_stencil_state *state)
{
   struct pvg_render_encoder *r = encoder;
   struct pvg_depth_stencil *s = state;
   if (s) {
      /* The driver releases a dynamic state when the next one is set, and
       * its object must still be there when the commands run. */
      struct pvg_object *held = mtl_retain(s);
      util_dynarray_append(&r->e.cmd->held, held);
      add_op(encoder, (struct render_op){.kind = OP_DEPTH_STENCIL, .id = s->id});
   }
}

void
mtl_set_stencil_references(mtl_render_encoder *encoder, uint32_t front,
                           uint32_t back)
{
   add_op(encoder, (struct render_op){.kind = OP_STENCIL_REFERENCE,
                                      .value = {front, back}});
}

void
mtl_set_front_face_winding(mtl_render_encoder *encoder,
                           enum mtl_winding winding)
{
   add_op(encoder, (struct render_op){.kind = OP_WINDING, .value = {winding}});
}

void
mtl_set_cull_mode(mtl_render_encoder *encoder, enum mtl_cull_mode mode)
{
   add_op(encoder, (struct render_op){.kind = OP_CULL, .value = {mode}});
}

void
mtl_set_visibility_result_mode(mtl_render_encoder *encoder,
                               enum mtl_visibility_result_mode mode,
                               size_t offset)
{
   struct pvg_render_encoder *r = encoder;
   struct pvg_buffer *visibility =
      r->visibility ? r->visibility : r->pass.visibility;
   if (visibility == NULL) {
      if (mode != MTL_VISIBILITY_RESULT_MODE_DISABLED)
         pvg_fault(r->e.cmd->dev, PVG_E_visibility_no_buffer, PVG_NUMS(0),
                   "a visibility mode with no visibility buffer");
      return;
   }
   /* The host writes a result only below 256 KiB from the heap's start,
    * which is Metal's bound on the offset, and says nothing of one beyond:
    * the query reads 0. So it is with a buffer that is a piece of a slab. */
   if (mode != MTL_VISIBILITY_RESULT_MODE_DISABLED &&
       visibility->offset + offset >= PVG_VISIBILITY_BYTES)
      pvg_fault(r->e.cmd->dev, PVG_E_visibility_offset_far,
                PVG_NUMS(visibility->offset + offset, PVG_VISIBILITY_BYTES),
                "a visibility result at %#llx of its heap, and the host "
                "writes none from %#llx on: the query reads 0",
                (unsigned long long)(visibility->offset + offset),
                (unsigned long long)PVG_VISIBILITY_BYTES);
   add_op(r, (struct render_op){
                .kind = OP_VISIBILITY,
                .visibility = {mode, visibility->offset + offset, visibility},
             });
}

void
mtl_set_visibility_result_buffer(mtl_render_encoder *encoder,
                                 mtl_buffer *buffer)
{
   struct pvg_render_encoder *r = encoder;
   r->visibility = buffer;
}

/* Render 108 and 109, as tools/pvg-wire writes them; the helper draws with
 * them what Metal draws (captures/pvg-desktop/X, "render 108, 109 and 124"). */
void
mtl_set_depth_bias(mtl_render_encoder *encoder, float depth_bias,
                   float slope_scale, float clamp)
{
   add_op(encoder, (struct render_op){
                      .kind = OP_DEPTH_BIAS,
                      .bias = {depth_bias, slope_scale, clamp},
                   });
}

void
mtl_set_depth_clip_mode(mtl_render_encoder *encoder,
                        enum mtl_depth_clip_mode mode)
{
   add_op(encoder,
          (struct render_op){.kind = OP_DEPTH_CLIP_MODE, .value = {mode}});
}

void
mtl_set_depth_test_bounds(mtl_render_encoder *encoder, float min, float max)
{
   /* No counterpart, and Vulkan is told so (KK_PVG_DEPTH_BOUNDS). The
    * call comes all the same, for the family the device tells: with 0 to
    * 1, which is Metal's word for no test, as long as a program keeps to
    * what it was told. */
   if (min > 0.0f || max < 1.0f)
      pvg_fault(((struct pvg_render_encoder *)encoder)->e.cmd->dev,
                PVG_E_depth_bounds,
                PVG_NUMS((uint64_t)(int64_t)(min * 1e6f),
                         (uint64_t)(int64_t)(max * 1e6f)),
                "depth bounds %f to %f were set: the wire has no command "
                "for them and the test is not made",
                min, max);
}

void
mtl_set_vertex_amplification_count(mtl_render_encoder *encoder,
                                   uint32_t *layer_ids, uint32_t id_count)
{
   if (id_count > 1)
      pvg_fault(((struct pvg_render_encoder *)encoder)->e.cmd->dev,
                PVG_E_vertex_amplification, PVG_NUMS(id_count),
                "vertex amplification has no counterpart");
}

void
mtl_render_set_argument_table(mtl_render_encoder *encoder,
                              mtl_argument_table *table,
                              enum mtl_render_stages stages)
{
   struct pvg_render_encoder *r = encoder;
   mtl_release(r->e.table);
   r->e.table = mtl_retain(table);
   r->e.table_stages = stages;
   memset(r->e.bound_valid, 0, sizeof(r->e.bound_valid));
}

void
mtl_draw_primitives(mtl_render_encoder *encoder,
                    enum mtl_primitive_type primitve_type, uint32_t vertexStart,
                    uint32_t vertexCount, uint32_t instanceCount,
                    uint32_t baseInstance)
{
   struct pvg_render_encoder *r = encoder;
   struct pvg_command_buffer *cmd = r->e.cmd;
   sync_table(&r->e, r);
   if (baseInstance != 0) {
      /* The wire's draws with a base instance, render 4 and 5, have not been
       * through the helper; the indirect draw, render 16, has. Its four
       * words, MTLDrawPrimitivesIndirectArguments, go into memory of the
       * command buffer's, which is written again only after its submits. */
      if (cmd->args == NULL) {
         cmd->args = pvg_heap_new_alone(cmd->dev, PVG_ARGS_BYTES);
      } else if (cmd->args_used + 16 > cmd->args->size) {
         /* The heap is full: the draws written so far read it when the
          * command buffer runs, so it is held until then, and the draws
          * from here on have a next one. The 4097th such draw of a
          * command buffer lost the device before. */
         struct pvg_heap *next = pvg_heap_new_alone(
            cmd->dev, MIN2(cmd->args->size * 2, PVG_ARGS_MOST_BYTES));
         if (next) {
            struct pvg_object *full = &cmd->args->base;
            util_dynarray_append(&cmd->held, full);
            cmd->args = next;
            cmd->args_used = 0;
         }
      }
      if (cmd->args == NULL || cmd->args_used + 16 > cmd->args->size) {
         pvg_fault(cmd->dev, PVG_E_draw_arguments_no_room,
                   PVG_NUMS(cmd->args ? cmd->args->size : 0, cmd->args_used),
                   "no room for a draw's arguments");
         cmd->failed = true;
         return;
      }
      pvg_command_buffer_reach_id(cmd, cmd->args->id);
      uint32_t *words = (uint32_t *)((uint8_t *)cmd->args->cpu + cmd->args_used);
      words[0] = vertexCount;
      words[1] = instanceCount;
      words[2] = vertexStart;
      words[3] = baseInstance;
      add_op(r, (struct render_op){
                   .kind = OP_DRAW_INDIRECT,
                   .indirect = {.primitive = primitve_type,
                                .buffer = cmd->args->id,
                                .offset = cmd->args_used},
                });
      cmd->args_used += 16;
      return;
   }
   add_op(r, (struct render_op){
                .kind = OP_DRAW,
                .draw = {primitve_type, vertexStart, vertexCount,
                         instanceCount},
             });
}

void
mtl_draw_indexed_primitives(mtl_render_encoder *encoder,
                            enum mtl_primitive_type primitve_type,
                            uint32_t index_count, enum mtl_index_type index_type,
                            uint64_t index_addr, uint64_t index_buffer_length,
                            uint32_t instance_count, int32_t base_vertex,
                            uint32_t base_instance)
{
   struct pvg_render_encoder *r = encoder;
   sync_table(&r->e, r);
   uint64_t offset = 0;
   struct pvg_heap *heap = pvg_device_heap_at(r->e.cmd->dev, index_addr, &offset);
   if (heap == NULL) {
      pvg_fault(r->e.cmd->dev, PVG_E_index_buffer_no_heap,
                PVG_NUMS(index_addr),
                "an index buffer's address lies in no heap");
      r->e.cmd->failed = true;
      return;
   }
   pvg_command_buffer_reach_id(r->e.cmd, heap->id);
   add_op(r, (struct render_op){
                .kind = OP_DRAW_INDEXED,
                .indexed = {primitve_type, index_type, heap->id, index_count,
                            offset, instance_count, base_instance, base_vertex},
             });
}

void
mtl_draw_primitives_indirect(mtl_render_encoder *encoder,
                             enum mtl_primitive_type primitve_type,
                             uint64_t addr)
{
   struct pvg_render_encoder *r = encoder;
   sync_table(&r->e, r);
   uint64_t offset = 0;
   struct pvg_heap *heap = pvg_device_heap_at(r->e.cmd->dev, addr, &offset);
   if (heap == NULL) {
      pvg_fault(r->e.cmd->dev, PVG_E_indirect_draw_no_heap, PVG_NUMS(addr),
                "an indirect draw's address lies in no heap");
      r->e.cmd->failed = true;
      return;
   }
   pvg_command_buffer_reach_id(r->e.cmd, heap->id);
   add_op(r, (struct render_op){
                .kind = OP_DRAW_INDIRECT,
                .indirect = {.primitive = primitve_type,
                             .buffer = heap->id,
                             .offset = offset},
             });
}

void
mtl_draw_indexed_primitives_indirect(mtl_render_encoder *encoder,
                                     enum mtl_primitive_type primitve_type,
                                     enum mtl_index_type index_type,
                                     uint64_t index_addr,
                                     uint64_t index_buffer_length,
                                     uint64_t addr)
{
   struct pvg_render_encoder *r = encoder;
   sync_table(&r->e, r);
   uint64_t offset = 0, index_offset = 0;
   struct pvg_heap *heap = pvg_device_heap_at(r->e.cmd->dev, addr, &offset);
   struct pvg_heap *indices =
      pvg_device_heap_at(r->e.cmd->dev, index_addr, &index_offset);
   if (heap == NULL || indices == NULL) {
      pvg_fault(r->e.cmd->dev, PVG_E_indirect_indexed_draw_no_heap,
                PVG_NUMS(addr, index_addr),
                "an indirect draw's or its indices' address lies in no "
                "heap");
      r->e.cmd->failed = true;
      return;
   }
   pvg_command_buffer_reach_id(r->e.cmd, heap->id);
   pvg_command_buffer_reach_id(r->e.cmd, indices->id);
   add_op(r, (struct render_op){
                .kind = OP_DRAW_INDEXED_INDIRECT,
                .indirect = {primitve_type, index_type, indices->id, heap->id,
                             index_offset, offset},
             });
}

void
mtl_compute_write_timestamp(mtl_compute_encoder *encoder,
                            mtl_counter_heap *heap, uint32_t index)
{
   /* No counterpart. */
}

void
mtl_render_write_timestamp(mtl_render_encoder *encoder,
                           enum mtl_render_stages stage,
                           mtl_counter_heap *heap, uint32_t index)
{
}

/* The store actions go into command 26, which is written at the end. */
void
mtl_render_set_color_store_action(mtl_render_encoder *encoder,
                                  enum mtl_store_action action, uint32_t index)
{
   struct pvg_render_encoder *r = encoder;
   if (index < PVG_WIRE_MOST_COLOURS)
      r->pass.attachments[PVG_PASS_COLOUR + index].wire.store = action;
}

void
mtl_render_set_depth_store_action(mtl_render_encoder *encoder,
                                  enum mtl_store_action action)
{
   ((struct pvg_render_encoder *)encoder)
      ->pass.attachments[PVG_PASS_DEPTH]
      .wire.store = action;
}

void
mtl_render_set_stencil_store_action(mtl_render_encoder *encoder,
                                    enum mtl_store_action action)
{
   ((struct pvg_render_encoder *)encoder)
      ->pass.attachments[PVG_PASS_STENCIL]
      .wire.store = action;
}

/* What a command buffer reaches (mtl_command_buffer.h). */

static void
reach_word(uint32_t *words, uint32_t id)
{
   if (id && id < 32 * MTL_REACH_WORDS) {
      words[id / 32] |= 1u << (id % 32);
      words[MTL_REACH_WORDS + id / 1024] |= 1u << (id / 32 % 32);
   }
}

void
mtl_reach_buffer(uint32_t *words, mtl_buffer *buffer)
{
   struct pvg_buffer *b = buffer;
   if (b && b->heap)
      reach_word(words, b->heap->id);
}

/* A view is listed as the texture it is of, a texture over a buffer as the
 * buffer's heap (resource_of), and a Depth32Float_Stencil8 is two textures. */
void
mtl_reach_texture(uint32_t *words, mtl_texture *texture)
{
   struct pvg_texture *t = texture;
   if (t == NULL)
      return;
   while (t->parent)
      t = t->parent;
   if (t->linear) {
      if (t->heap)
         reach_word(words, t->heap->id);
      return;
   }
   reach_word(words, t->id);
   if (t->stencil)
      reach_word(words, t->stencil->id);
}

void
mtl_command_buffer_reach(mtl_command_buffer *command_buffer,
                         const uint32_t *words)
{
   struct pvg_command_buffer *cmd = command_buffer;
   if (cmd == NULL || cmd->dev->reach_all)
      return;
   uint32_t fresh = 0;
   for (unsigned s = 0; s < MTL_REACH_WORDS / 32; s++) {
      uint32_t summary = words[MTL_REACH_WORDS + s];
      while (summary) {
         unsigned i = s * 32 + (unsigned)__builtin_ctz(summary);
         summary &= summary - 1;
         fresh |= words[i] & ~(cmd->reach[i] | cmd->reach_pass[i]);
         cmd->reach_pass[i] |= words[i];
      }
   }
   if (fresh)
      cmd->reach_serial++;
}

void
mtl_command_buffer_reach_buffer(mtl_command_buffer *command_buffer,
                                mtl_buffer *buffer)
{
   struct pvg_command_buffer *cmd = command_buffer;
   struct pvg_buffer *b = buffer;
   if (cmd && b && b->heap)
      pvg_command_buffer_reach_id(cmd, b->heap->id);
}

void
mtl_command_buffer_reach_all(mtl_command_buffer *command_buffer,
                             enum mtl_reach_kind kind)
{
   struct pvg_command_buffer *cmd = command_buffer;
   if (cmd == NULL || cmd->dev->reach_all)
      return;
   /* A kind that is new to the segments to come: an open compute segment
    * has named too little. */
   if (!((cmd->reach_whole | cmd->reach_whole_pass) & (1u << kind)))
      cmd->reach_serial++;
   cmd->reach_whole_ever |= 1u << kind;
   if (kind == MTL_REACH_UPDATE_AFTER_BIND && pass_whole())
      cmd->reach_whole_pass |= 1u << kind;
   else
      cmd->reach_whole |= 1u << kind;
}

void
mtl_command_buffer_reach_address(mtl_command_buffer *command_buffer,
                                 uint64_t address)
{
   struct pvg_command_buffer *cmd = command_buffer;
   if (cmd == NULL || cmd->dev->reach_all || address == 0)
      return;
   uint64_t offset = 0;
   struct pvg_heap *heap = pvg_device_heap_at(cmd->dev, address, &offset);
   if (heap)
      pvg_command_buffer_reach_id(cmd, heap->id);
   else
      mtl_command_buffer_reach_all(cmd, MTL_REACH_ADDRESS);
}

void
mtl_buffer_reached_always(mtl_buffer *buffer)
{
   struct pvg_buffer *b = buffer;
   if (b == NULL || b->heap == NULL)
      return;
   struct pvg_device *dev = b->heap->dev;
   simple_mtx_lock(&dev->lock);
   if (!b->heap->always) {
      b->heap->always = true;
      pvg_count(dev, heaps_always, 1);
   }
   simple_mtx_unlock(&dev->lock);
}
