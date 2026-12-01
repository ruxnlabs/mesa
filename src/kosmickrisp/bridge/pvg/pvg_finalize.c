/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Declare-once at commit: see pvg_finalize.h.
 */

#include "pvg_finalize.h"

#include <assert.h>
#include <stdlib.h>
#include <string.h>

/* What one submit's filter keeps, under submit_lock. */
struct pvg_finalize_scratch {
   uint32_t words;
   uint64_t *written;  /* written by a segment of the submit */
   uint64_t *declared; /* declared by an earlier segment of it */
   uint32_t *rw, *ro;  /* the lists of one segment, as they are written */
   uint32_t cap;
};

static inline bool
has(const uint64_t *map, uint32_t id)
{
   return (map[id >> 6] >> (id & 63u)) & 1u;
}

static inline void
put(uint64_t *map, uint32_t id)
{
   map[id >> 6] |= 1ull << (id & 63u);
}

void
pvg_finalize_device_init(struct pvg_device *dev)
{
   /* On unless KK_PVG_DECLARE_ONCE=0. */
   const char *once = getenv("KK_PVG_DECLARE_ONCE");
   if (once && strcmp(once, "0") == 0)
      return;
   uint32_t words = DIV_ROUND_UP(dev->max_objects, 64);
   struct pvg_finalize_scratch *f = calloc(1, sizeof(*f));
   uint64_t *maps = calloc(2 * words, sizeof(uint64_t));
   uint8_t *shader_written = calloc(dev->max_objects, 1);
   if (f == NULL || maps == NULL || shader_written == NULL) {
      free(f);
      free(maps);
      free(shader_written);
      return;
   }
   f->words = words;
   f->written = maps;
   f->declared = maps + words;
   dev->finalize = f;
   dev->shader_written = shader_written;
}

void
pvg_finalize_device_fini(struct pvg_device *dev)
{
   struct pvg_finalize_scratch *f = dev->finalize;
   if (f == NULL)
      return;
   free(f->written);
   free(f->rw);
   free(f->ro);
   free(f);
   free(dev->shader_written);
   dev->finalize = NULL;
}

void
pvg_finalize_shader_written(struct pvg_device *dev, const uint32_t *ids,
                            uint32_t count)
{
   if (dev->finalize == NULL)
      return;
   /* A byte each: threads that record at once do not lose each other's. */
   for (uint32_t i = 0; i < count; i++) {
      if (ids[i] != 0 && ids[i] < dev->max_objects)
         dev->shader_written[ids[i]] = 1;
   }
}

void
pvg_finalize_record(struct pvg_command_buffer *cmd, size_t head_end,
                    uint32_t first_use, const uint32_t *ids, uint32_t n_rw,
                    uint32_t n_ro)
{
   struct pvg_wire *wire = &cmd->wire;
   uint32_t uses = util_dynarray_num_elements(&cmd->uses, struct pvg_use);
   if (cmd->dev->finalize == NULL || cmd->failed || wire->failed ||
       first_use + n_rw + n_ro > uses)
      return;
   /* The lists are read back from the uses: they must be the same ids. */
   const struct pvg_use *use =
      util_dynarray_element(&cmd->uses, struct pvg_use, first_use);
   for (uint32_t i = 0; i < n_rw + n_ro; i++) {
      if (use[i].id != ids[i])
         return; /* left as it was written */
   }
   uint32_t head = cmd->heads.size;
   size_t head_bytes = head_end - wire->segment;
   uint8_t *copy = util_dynarray_grow_bytes(&cmd->heads, 1, head_bytes);
   if (copy == NULL)
      return;
   memcpy(copy, wire->bytes + wire->segment, head_bytes);
   cmd->open_deferred =
      util_dynarray_num_elements(&cmd->deferred, struct pvg_deferred);
   util_dynarray_append(&cmd->deferred, ((struct pvg_deferred){
                                           .chunk = cmd->chunk,
                                           .head = head,
                                           .head_bytes = head_bytes,
                                           .start = wire->segment,
                                           .decl_end = wire->used,
                                           .first_use = first_use,
                                           .n_rw = n_rw,
                                           .n_ro = n_ro,
                                        }));
}

void
pvg_finalize_commit_start(struct pvg_command_buffer *cmd)
{
   /* Its segments are written again below: not while the GPU may still
    * read them for an earlier submit of the same command buffer. */
   if (cmd->deferred.size && cmd->committed)
      pvg_device_wait_at(cmd->dev, cmd->last_stamp, PVG_WAIT_wait_resubmit);
   cmd->committed = true;
}

/* The bytes a list of `count` entries takes, in commands of PVG_USE_BATCH. */
static size_t
list_bytes(uint32_t count)
{
   return count ? DIV_ROUND_UP(count, PVG_FINALIZE_BATCH) * 16u + 4u * count
                : 0;
}

static void
write_list(struct pvg_wire *w, const uint32_t *ids, uint32_t count,
           uint32_t usage)
{
   for (uint32_t off = 0; off < count; off += PVG_FINALIZE_BATCH)
      pvg_wire_use_resources(w, ids + off,
                             MIN2(PVG_FINALIZE_BATCH, count - off), usage, 3);
}

static bool
reserve(struct pvg_finalize_scratch *f, uint32_t count)
{
   if (count <= f->cap)
      return true;
   uint32_t *rw = realloc(f->rw, count * sizeof(*rw));
   if (rw)
      f->rw = rw;
   uint32_t *ro = realloc(f->ro, count * sizeof(*ro));
   if (ro)
      f->ro = ro;
   if (rw == NULL || ro == NULL)
      return false;
   f->cap = count;
   return true;
}

/* Filters one segment's lists and writes it again in place. */
static void
rewrite(struct pvg_device *dev, struct pvg_finalize_scratch *f,
        struct pvg_command_buffer *cmd, struct pvg_command_segment *seg,
        const struct pvg_deferred *df)
{
   if (!reserve(f, MAX2(df->n_rw, df->n_ro)))
      return; /* left as it was written: every entry */
   const struct pvg_use *use =
      util_dynarray_element(&cmd->uses, struct pvg_use, df->first_use);
   uint32_t k1 = 0, first = 0, written = 0;

   for (uint32_t i = 0; i < df->n_rw; i++) {
      f->rw[i] = use[i].id;
      put(f->declared, use[i].id);
   }
   for (uint32_t i = 0; i < df->n_ro; i++) {
      uint32_t id = use[df->n_rw + i].id;
      bool declared = has(f->declared, id);
      if (declared && !has(f->written, id) && !dev->shader_written[id])
         continue;
      if (declared)
         written++;
      else
         first++;
      f->ro[k1++] = id;
      put(f->declared, id);
   }

   /* The lists end where they ended; the head goes right before them. */
   size_t bytes = list_bytes(df->n_rw) + list_bytes(k1);
   uint64_t start = df->decl_end - bytes - df->head_bytes;
   struct pvg_command_chunk *chunk =
      util_dynarray_element(&cmd->chunks, struct pvg_command_chunk, df->chunk);
   uint8_t *cpu = chunk->cpu;
   memcpy(cpu + start, (const uint8_t *)cmd->heads.data + df->head,
          df->head_bytes);
   struct pvg_wire w = {
      .bytes = cpu,
      .size = df->decl_end,
      .used = start + df->head_bytes,
      .segment = start,
      .open = true,
   };
   write_list(&w, f->rw, df->n_rw, 3);
   write_list(&w, f->ro, k1, 1);
   assert(!w.failed && w.used == df->decl_end);
   uint32_t length = df->end - start; /* the segment's first word */
   memcpy(cpu + start, &length, sizeof(length)); /* little-endian, as put32 */
   seg->segment.offset = start;
   seg->segment.size = length;

   pvg_count(dev, PVG_COUNT_use_entries, df->n_rw + k1);
   pvg_count(dev, PVG_COUNT_use_ro_first, first);
   pvg_count(dev, PVG_COUNT_use_ro_written, written);
   pvg_count(dev, PVG_COUNT_use_skipped, df->n_ro - k1);
}

void
pvg_finalize_submit(struct pvg_device *dev, const struct pvg_seg_entry *entries,
                    uint32_t n)
{
   struct pvg_finalize_scratch *f = dev->finalize;
   if (f == NULL)
      return;
   bool any = false;
   for (uint32_t i = 0; i < n && !any; i++) {
      any = util_dynarray_element(&entries[i].cmd->segments,
                                  struct pvg_command_segment, entries[i].seg)
               ->deferred >= 0;
   }
   if (!any)
      return;

   memset(f->written, 0, 2 * f->words * sizeof(uint64_t));
   /* What the submit writes, anywhere in it. */
   for (uint32_t i = 0; i < n; i++) {
      struct pvg_command_buffer *cmd = entries[i].cmd;
      const struct pvg_command_segment *seg = util_dynarray_element(
         &cmd->segments, struct pvg_command_segment, entries[i].seg);
      const struct pvg_use *use =
         util_dynarray_element(&cmd->uses, struct pvg_use, seg->first_use);
      for (uint32_t u = 0; u < seg->use_count; u++) {
         if (use[u].flags & PVG_RESOURCE_WRITTEN)
            put(f->written, use[u].id);
      }
   }

   /* In the submit's order, each kept segment filtered and written again. */
   for (uint32_t i = 0; i < n; i++) {
      struct pvg_command_buffer *cmd = entries[i].cmd;
      struct pvg_command_segment *seg = util_dynarray_element(
         &cmd->segments, struct pvg_command_segment, entries[i].seg);
      if (seg->deferred < 0)
         continue;
      rewrite(dev, f, cmd, seg,
              util_dynarray_element(&cmd->deferred, struct pvg_deferred,
                                    seg->deferred));
   }
}
