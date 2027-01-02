/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_SYNC_TYPES_H
#define KK_SYNC_TYPES_H 1

#include "kosmickrisp/bridge/mtl_types.h"

#include "vk_sync.h"

struct kk_queue;

struct kk_sync_timeline {
   struct vk_sync base;
   mtl_shared_event *mtl_handle;
};

extern const struct vk_sync_type kk_sync_type;

mtl_shared_event *kk_sync_retain_mtl_shared_event(struct vk_sync *sync);

#if KK_PVG && !defined(_WIN32)
/* A binary payload that is a sync_file of the kernel driver, for semaphores
 * and fences shared as SYNC_FD: Zink's implicit sync on dma-bufs and Mesa's
 * window system. A signal by the queue takes the fence of the last submit;
 * a wait by the queue waits for the file on the CPU before the submit. */
struct kk_sync_file {
   struct vk_sync base;
   int fd;         /* the sync_file, or -1 */
   bool signalled; /* with no file: signalled, or not yet */
#if KK_REMOTE && defined(__linux__)
   /* Only set on WSI's private semaphore for the duration of a present. */
   mtl_heap *present_heap;
   struct kosm_lens_present_entry *present_entry;
#endif
};

extern const struct vk_sync_type kk_sync_file_type;
#endif

#endif
