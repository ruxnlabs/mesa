/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Declare-once at commit, on unless KK_PVG_DECLARE_ONCE=0. Every render
 * segment names every read-only texture its descriptors reach in useResource
 * (render 137), and in a bindless game that is thousands of entries a
 * segment, which the host adds one by one to each of its command buffers.
 * Within one command 67 a texture that an earlier segment has named stays
 * resident, so a later segment of the same submit need not name it again.
 *
 * A render segment's lists are written in full when the pass ends, right
 * after the segment's head (its begin and render command 26), and where they
 * lie is kept. When a submit is made, its segments are known in their order,
 * across command buffers. Each kept segment is then written again in place:
 * its head moves up and the filtered lists end where they ended before, so
 * the commands after them stay where they are, and the segment begins later
 * and is shorter. The full lists are read back from the command buffer's
 * uses, so a command buffer submitted again is filtered again.
 *
 * A read-only entry is left out when an earlier segment of the submit has
 * declared it, no segment of the submit writes it (as an attachment, a
 * read-write binding or a blit's destination), and no render or compute
 * segment of the device has ever written it, so that Metal's hazard
 * tracking still sees every texture that is both read and written. The
 * read-write list and the buffer objects are always written, and every
 * read-only declaration names both stages. The submit's resource list is
 * not touched.
 */

#ifndef PVG_FINALIZE_H
#define PVG_FINALIZE_H 1

#include "pvg_render.h"

/* Entries a useResource command holds, as mtl_encoder.c writes them. */
#define PVG_FINALIZE_BATCH 4096u

/* Where a segment's declarations lie, as they were written. */
struct pvg_deferred {
   uint32_t chunk;      /* the buffer object, an index into the chunks */
   uint32_t head;       /* the saved head, an offset into `heads` */
   uint32_t head_bytes; /* its length */
   uint64_t start;      /* the segment's offset as written */
   uint64_t end;        /* its end, which does not move */
   uint64_t decl_end;   /* the end of its declarations, which does not move */
   uint32_t first_use;  /* the declarations are uses from here on: */
   uint32_t n_rw, n_ro; /* usage 3, then usage 1 */
};

/* Reads KK_PVG_DECLARE_ONCE and makes the device's scratch. */
void pvg_finalize_device_init(struct pvg_device *dev);
void pvg_finalize_device_fini(struct pvg_device *dev);

/* A render or compute segment writes these, as attachments or through a
 * read-write binding: they are never left out again on this device. */
void pvg_finalize_shader_written(struct pvg_device *dev, const uint32_t *ids,
                                 uint32_t count);

/* In the open segment, after its declarations, which are `ids`: `n_rw` of
 * usage 3 then `n_ro` of usage 1, also the uses from `first_use` on. The
 * head is the segment's bytes before `head_end`. */
void pvg_finalize_record(struct pvg_command_buffer *cmd, size_t head_end,
                         uint32_t first_use, const uint32_t *ids,
                         uint32_t n_rw, uint32_t n_ro);

/* At a commit, before any of the command buffer's segments is written
 * again: waits until an earlier submit of it is done. */
void pvg_finalize_commit_start(struct pvg_command_buffer *cmd);

/* Under submit_lock, before the submit of entries[0, n) is handed over. */
void pvg_finalize_submit(struct pvg_device *dev,
                         const struct pvg_seg_entry *entries, uint32_t n);

#endif /* PVG_FINALIZE_H */
