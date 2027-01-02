/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom, guest side: everything that talks to the guest kernel (the pvg DRM
 * node's bypass calls, kosm_drm.h) lies behind this interface, in
 * kosm_guest_kernel.c. With KOSM_LOOPBACK=DIR in the environment there is no
 * kernel and no helper: the device page, the context block and the regions
 * are process memory, and a thread of this process plays the helper. It
 * checks every record against kosm_protocol.h, answers values, region bases
 * and commits, and writes every ring record and every stream byte to DIR
 * (ring.bin, kring.bin, stream-NNNNNN.bin, records.txt) so that the Mac's
 * decoder can replay them.
 */
#ifndef KOSM_GUEST_KERNEL_H
#define KOSM_GUEST_KERNEL_H 1

#include <stdbool.h>
#include <stdint.h>

#include "kosm_protocol.h"

struct kosm_loopback;

struct kosm_kernel {
   int fd;                                /* the DRM node, -1 in loopback */
   const struct kosm_device_page *page;    /* read-only */
   struct kosm_ctx_header *header;         /* the context block's start */
   uint8_t *block;
   uint32_t block_size;
   volatile uint32_t *doorbell;           /* NULL in loopback */
   uint32_t ctx_index;
   uint32_t open_serial;                  /* K_CTX_OPEN, 0 with older Linux kernels */
   uint32_t version;
   /* The layout, from the header's line 0 as the kernel wrote it. */
   uint32_t queues;
   uint32_t ring_size, compl_count, values_count, events_count, regions_count;
   uint8_t *ring;
   struct kosm_completion *compl;
   struct kosm_value_slot *values;
   uint64_t *events;
   struct kosm_region_slot *regions;
   struct kosm_loopback *loop;             /* NULL unless KOSM_LOOPBACK */
   int fence_info_unavail;                 /* cached once if kernel lacks FENCE_INFO */
#ifdef _WIN32
   void *win;
   uint64_t pool_bytes;
#else
   int surface_commit_unavail;            /* cached if kernel lacks SURFACE_COMMIT */
#endif
};

/* Opens the device: the DRM node's BYPASS_OPEN, or the loopback. Returns 0,
 * or a negative errno (ENODEV: no Kosmodrom here). */
int kosm_kernel_open(struct kosm_kernel *k);
void kosm_kernel_close(struct kosm_kernel *k);

/* A region of guest-visible memory, mapped into the process. flags are
 * KOSM_REGION_*. Returns 0 or a negative errno. */
int kosm_kernel_region(struct kosm_kernel *k, uint64_t size, uint32_t flags,
                      uint32_t *region, uint32_t *serial, void **cpu);
void kosm_kernel_region_free(struct kosm_kernel *k, uint32_t region,
                            uint32_t serial, void *cpu, uint64_t size);

/* DRM_PVG_BYPASS_WAIT: what is KOSM_WAIT_*. Returns 0 when it is so,
 * -ETIME, -EIO (context refused or lost), -ENODEV (helper gone), -EINVAL
 * (the kernel does not know `what`: the caller spins instead). */
int kosm_kernel_wait(struct kosm_kernel *k, uint32_t what, uint32_t index,
                    uint64_t value, int64_t timeout_ns);

/* A sync_file of a commit, or a negative errno. */
int kosm_kernel_fence(struct kosm_kernel *k, uint32_t queue, uint64_t commit_no);

#ifndef _WIN32
/* Record the producer before handing its buffer to the window system. */
int kosm_kernel_surface_commit(struct kosm_kernel *k, uint32_t handle,
                               uint32_t queue, uint64_t commit_no);
#endif

/* A sync_file in; out the event slot and the value the kernel writes into
 * it when the fence signals (a count per slot, kosm_drm.h).
 * Returns 0 or a negative errno (EOPNOTSUPP while the kernel lacks it). */
int kosm_kernel_gate(struct kosm_kernel *k, int fd, uint32_t *event,
                    uint64_t *value);

/* Inspect a sync_file for direct cross-context GPU waiting (kosm_drm.h).
 * Returns 0 with flags_out set to PVG_KOSM_FENCE_* (or 0 to fall back to
 * BYPASS_GATE), or a negative errno (EOPNOTSUPP / ENOTTY on old kernels). */
int kosm_kernel_fence_info(struct kosm_kernel *k, int fd, uint32_t *flags_out,
                           uint32_t *ctx_index, uint32_t *queue,
                           uint32_t *open_serial, uint64_t *commit_no);

/* The doorbell: only when the device page's helper_sleeping reads 1. */
void kosm_kernel_ring_doorbell(struct kosm_kernel *k);

#ifdef _WIN32
bool kosm_kernel_get_luid(struct kosm_kernel *k, uint8_t luid[8]);
int kosm_kernel_query_my_surfaces(struct kosm_kernel *k, void *entries,
                                  uint32_t max_entries, uint32_t *total_out);
int kosm_kernel_mark_surface_commit(struct kosm_kernel *k,
                                    uint64_t surface_token, uint32_t queue,
                                    uint64_t commit_no);
#endif

#endif /* KOSM_GUEST_KERNEL_H */
