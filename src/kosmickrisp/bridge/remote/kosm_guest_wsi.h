/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom, guest side: the interface of kosm_wsi.c, as its head
 * gives it, for the heap and queue code of this bridge. kosm_wsi.c keeps its
 * own copy of these lines; the two are to stay the same.
 */
#ifndef KOSM_GUEST_WSI_H
#define KOSM_GUEST_WSI_H 1

#include <stdbool.h>
#include <stdint.h>

#include "kosm_guest_kernel.h"
#include "kosm_protocol.h"

/* A surface region: one swapchain image (or an imported surface). */
struct kosm_wsi_surface {
   uint32_t handle;     /* GEM handle on k->fd */
   uint32_t region;     /* Kosmodrom region id: kosm_ref.region of its texture */
   uint32_t serial;
   uint32_t width, height;
   uint32_t pitch;      /* bytes a row, the kernel's */
   uint64_t size;       /* bytes of the BO */
   uint64_t map_offset; /* mmap offset on k->fd, for lazy CPU map */
   void *cpu;           /* the BO mapped, read-write, or NULL */
   bool imported;       /* from a dma-buf: the handle may be shared */
   bool memory;         /* its region is the pages, not the picture */
};

/* mtl_new_heap_surface: a new surface of width x height, BGRA8. 0 or a
 * negative errno. */
int kosm_wsi_surface_new(struct kosm_kernel *k, uint32_t width, uint32_t height,
                        struct kosm_wsi_surface *out);

/* Import an already-acquired GEM handle of this device: takes ownership of
 * handle (closes it on error). 0 and a surface region, -ENOTSUP for a BO that
 * is no surface (*is_surface false), another negative errno otherwise. */
int kosm_wsi_surface_import_handle(struct kosm_kernel *k, uint32_t handle,
                                  struct kosm_wsi_surface *out,
                                  bool *is_surface);

/* The same for the buffer's pages as plain memory: a region of kind GUEST
 * (PVG_FEATURE_BO_MEMORY, which kosm_wsi_takes_memory asks for). */
int kosm_wsi_memory_import_handle(struct kosm_kernel *k, uint32_t handle,
                                 struct kosm_wsi_surface *out);
bool kosm_wsi_takes_memory(struct kosm_kernel *k);

/* mtl_new_heap_from_dma_buf for a dma-buf of this device: 0 and a surface
 * region, -ENOTSUP for a dma-buf that is no surface (*is_surface false),
 * another negative errno otherwise. The fd stays the caller's. */
int kosm_wsi_surface_import(struct kosm_kernel *k, int dmabuf_fd,
                           struct kosm_wsi_surface *out, bool *is_surface);

/* Lazy CPU map of a surface BO, called only when CPU access is requested. */
void *kosm_wsi_surface_map(struct kosm_kernel *k, struct kosm_wsi_surface *s);

/* mtl_heap_export_dma_buf of a surface heap: a dma-buf fd the caller owns,
 * or a negative errno. */
int kosm_wsi_surface_export(struct kosm_kernel *k,
                           const struct kosm_wsi_surface *s);

/* The heap's destroy, after every texture over the region is destroyed
 * (delayed DESTROY rule, PROTOCOL.md section 3): REGION_FREE (the
 * kernel keeps the pages until the helper's free_done), unmap, GEM close. */
void kosm_wsi_surface_free(struct kosm_kernel *k, struct kosm_wsi_surface *s);

/* mtl_device_get_last_fence: a sync_file of commit_no on queue (the
 * queue's last COMMIT), the caller owns it; -1 when nothing was committed
 * yet (as bridge/pvg: no fence, the present needs none). */
int kosm_wsi_last_fence(struct kosm_kernel *k, uint32_t queue,
                       uint64_t commit_no);

/* Fence-in waits queued for a queue's next COMMIT: either a direct
 * cross-context GPU wait (KOSM_OP_QUEUE_WAIT_CTX) or a kernel gate slot
 * (KOSM_OP_QUEUE_WAIT_GATE). */
enum kosm_wsi_wait_kind {
   KOSM_WSI_WAIT_NONE = 0,
   KOSM_WSI_WAIT_GATE,
   KOSM_WSI_WAIT_CTX,
};

struct kosm_wsi_wait {
   uint32_t kind;             /* KOSM_WSI_WAIT_* */
   uint32_t slot;             /* GATE: event slot; CTX: producer_ctx */
   uint32_t producer_queue;   /* CTX: producer_queue */
   uint32_t producer_serial;  /* CTX: producer_open_serial */
   uint64_t value;            /* GATE: gate value; CTX: producer_commit_no */
};

#define KOSM_WSI_MAX_GATES 8u
struct kosm_wsi_gates {
   uint32_t count;
   struct kosm_wsi_wait wait[KOSM_WSI_MAX_GATES];
};

/* Acquire a kernel gate for sync_file fd without touching queue state. */
bool kosm_wsi_gate_acquire(struct kosm_kernel *k, int fd, uint32_t *slot,
                          uint64_t *value);

/* Acquire a direct cross-context wait (or already-signaled no-op, or fallback
 * kernel gate) for sync_file fd without touching queue state. */
bool kosm_wsi_wait_acquire(struct kosm_kernel *k, int fd,
                           struct kosm_wsi_wait *out);

/* mtl_device_add_fence_in: hands fd (stays the caller's) to FENCE_INFO /
 * BYPASS_GATE and keeps the wait for the queue's next commit. false when the
 * kernel has no gate (EOPNOTSUPP) or the queue's waits are full: the caller
 * waits on the CPU, as bridge/pvg's false means. Called under the queue's lock. */
bool kosm_wsi_fence_in(struct kosm_kernel *k, struct kosm_wsi_gates *gates,
                      int fd);

/* Right before a queue's COMMIT is written to the ring: moves up to room
 * queued waits into out, empties the taken slots, and returns the count.
 * Called under the queue's lock. */
uint32_t kosm_wsi_waits_take(struct kosm_wsi_gates *gates,
                             struct kosm_wsi_wait *out, uint32_t room);

/* Legacy helper: writes QUEUE_WAIT_GATE records for queued gate waits. */
uint32_t kosm_wsi_gates_take(struct kosm_wsi_gates *gates, uint32_t queue,
                            struct kosm_queue_event *out, uint32_t room);

#ifdef _WIN32
/* Import a Windows PVG surface token as a KOSM_REGION_SURFACE. */
int kosm_wsi_surface_import_token(struct kosm_kernel *k, uint64_t token,
                                  struct kosm_wsi_surface *out);
/* Enqueue a direct cross-context GPU wait (KOSM_OP_QUEUE_WAIT_CTX) onto gates. */
bool kosm_wsi_wait_ctx_add(struct kosm_wsi_gates *gates, uint32_t prod_ctx,
                           uint32_t prod_queue, uint32_t prod_serial,
                           uint64_t prod_commit);
/* Local\RuxnSurfSync2 v2 cross-process swapchain surface sync on Windows:
 * acquire reads DWM's last reader tuple (waiting for any pending uncommitted
 * reader frame) so the caller can queue KOSM_OP_QUEUE_WAIT_CTX; present
 * publishes Vulkan's real (ctx, queue, serial, commit_no) and stamps K_SHOW. */
bool kosm_wsi_win_surfsync_acquire(struct kosm_kernel *k,
                                   uint64_t surface_token,
                                   uint32_t *prod_ctx, uint32_t *prod_queue,
                                   uint32_t *prod_serial,
                                   uint64_t *prod_commit);
void kosm_wsi_win_surfsync_present(struct kosm_kernel *k,
                                   uint64_t surface_token, uint32_t queue,
                                   uint64_t commit_no);
#endif

#endif /* KOSM_GUEST_WSI_H */
