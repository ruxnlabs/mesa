/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * libkosm_host's record dump: what the ring thread took from a guest, in a
 * file, so that fuzz/kosm_host_fuzz can play it again on the Mac alone.
 *
 * Off unless the helper's environment has GUESTHOUSE_KOSM_DUMP=PREFIX; the
 * file is then PREFIX.<pid>.kdmp, at most GUESTHOUSE_KOSM_DUMP_MB (512)
 * megabytes. The file is a kosm_dump_file, then events, each a
 * kosm_dump_event and its bytes, padded to 4:
 *
 *  K  a kernel ring record, after the helper took it (the guest memory it
 *     made the helper read is in the G events before it)
 *  G  guest memory the helper read for a kernel record: a table of pieces,
 *     a cursor glyph (where = guest physical address)
 *  R  a context ring record (ctx = the context's index), after the helper
 *     decoded it, refused or not
 *  S  a stream chunk a COMMIT names, from its first record to its S_JUMP or
 *     S_END (ctx, region, where = offset in the region); before its R
 *  B  a library blob a CREATE_LIBRARY names; before its R
 *  W  never written by the helper: the harness's seeds have it where the
 *     guest waited for its earlier work to complete (before a DESTROY, a K_REGION_FREE):
 *     the harness waits until the context consumed all it was given
 *
 * Ring positions, GPU addresses and value slots are not in the file: they
 * are the helper's again when the file is played.
 */
#ifndef KOSM_HOST_DUMP_H
#define KOSM_HOST_DUMP_H 1

#include <stdint.h>

#define KOSM_DUMP_MAGIC 0x504d444bu /* "KDMP" */
#define KOSM_DUMP_VERSION 1u

enum kosm_dump_type {
   KOSM_DUMP_K = 'K',
   KOSM_DUMP_G = 'G',
   KOSM_DUMP_R = 'R',
   KOSM_DUMP_S = 'S',
   KOSM_DUMP_B = 'B',
   KOSM_DUMP_W = 'W',
};

struct kosm_dump_file {
   uint32_t magic;            /* KOSM_DUMP_MAGIC */
   uint32_t version;          /* KOSM_DUMP_VERSION */
   uint32_t protocol;         /* KOSM_VERSION of the helper that wrote it */
   uint32_t kring_size;       /* the kernel ring's size then */
};

struct kosm_dump_event {
   uint32_t type;             /* enum kosm_dump_type */
   uint32_t ctx;
   uint32_t region;
   uint32_t bytes;            /* that follow, padded to 4 */
   uint64_t where;
};

#endif /* KOSM_HOST_DUMP_H */
