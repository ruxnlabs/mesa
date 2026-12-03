/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * The counts of KK_PVG_STATS=path (any value but 1): cumulative, one line of
 * name=value every PVG_STATS_EVERY submits, followed by the waits of
 * pvg_waits.h (pvg_stats.c). Each costs a bool test when the variable is
 * unset.
 */

#ifndef PVG_COUNTS_H
#define PVG_COUNTS_H 1

#define PVG_STATS_EVERY 300u

/* clang-format off */
#define PVG_COUNTS(X)                                                          \
   /* Submits, and the command buffers (segments) and list entries in them. */\
   X(submits) X(segments) X(list_entries)                                     \
   /* Segments by kind; render passes written with no draw or under four. */ \
   X(seg_render) X(seg_compute) X(seg_blit)                                   \
   X(render_no_draw) X(render_few_draws)                                      \
   /* useResource entries written, in all and by class: buffer objects,      \
    * read-write textures, read-only textures, everything (KK_PVG_USE_ALL    \
    * and untracked encoders), views over surfaces. */                       \
   X(use_entries) X(use_heap) X(use_rw) X(use_ro) X(use_all) X(use_surface)   \
   /* Declare-once (pvg_finalize.h): read-only textures declared first in    \
    * their submit, declared again because they are written in the submit   \
    * or ever were, and left out. */                                         \
   X(use_ro_first) X(use_ro_written) X(use_skipped)                           \
   /* Numbers let go before they were named (a descriptor set's, or a heap's\
    * freed by another thread), left out of the submit's list. */            \
   X(use_gone)                                                                \
   /* Render passes dropped as no-ops, merged into the one before, and why a \
    * pass did not merge (the first check that failed). */                   \
   X(pass_noop) X(pass_merged)                                                \
   X(nomerge_array) X(nomerge_visibility) X(nomerge_ops) X(nomerge_clear_size)\
   X(nomerge_attachment) X(nomerge_resolve) X(nomerge_level)                  \
   X(nomerge_cur_clears) X(nomerge_store_load)                                \
   /* Render passes cut where their occlusion queries go on in another page \
    * of the device's table, whose results the host writes into another      \
    * visibility buffer. */                                                  \
   X(passes_cut_queries)                                                      \
   /* Why a waiting pass was written: a compute or blit segment opened, the  \
    * command buffer ended or was committed, or the next pass did not merge.  \
    */                                                                        \
   X(flush_by_compute) X(flush_by_blit) X(flush_by_end) X(flush_by_pass)    \
   /* Command buffers committed with GPU timestamps, which are not packed    \
    * with others, and of those the ones a later query copy of theirs reads; \
    * copies of timestamps made by the guest's processor.                    \
    */                                                                        \
   X(cb_timed) X(cb_query_ranges) X(time_copies)
/* clang-format on */

enum pvg_count {
#define PVG_COUNT_ENUM(name) PVG_COUNT_##name,
   PVG_COUNTS(PVG_COUNT_ENUM)
#undef PVG_COUNT_ENUM
   PVG_COUNT_MAX
};

#endif /* PVG_COUNTS_H */
