/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Where a thread of the Vulkan driver can block, timed for KK_PVG_STATS=path:
 * for each place the calls, the microseconds in all and the longest, on the
 * stats line as name=calls/us/max_us, cumulative. Process-wide: the window
 * system and the Vulkan driver note theirs here too. When KK_PVG_STATS is
 * not a path, pvg_wait_start() is a load and a branch, and nothing more.
 */

#ifndef PVG_WAITS_H
#define PVG_WAITS_H 1

#include <stdbool.h>
#include <stdint.h>

/* clang-format off */
#define PVG_WAITS(X)                                                           \
   /* The kernel driver's controls: QUEUE (which waits for room in the      \
    * ring), SYNC (texture readback). */                                     \
   X(queue_ioctl) X(sync_ioctl)                                               \
   /* WAIT for a submit's number, by who waits: the queue's thread, which    \
    * signals fences and semaphores; a command buffer begun again; one       \
    * destroyed; placing new objects; a timestamp the commit must read;      \
    * anything else. */                                                      \
   X(wait_complete) X(wait_begin) X(wait_destroy) X(wait_place)               \
   X(wait_timestamp) X(wait_other)                                            \
   /* A commit: taking the submit lock; the time from the commit to the      \
    * queue's thread seeing its last submit done; waiting for timestamps a   \
    * query range of the commit reads. */                                     \
   X(submit_lock) X(submit_latency) X(times_wait)                             \
   /* Timelines (fences, semaphores): a submit waiting on the CPU for a      \
    * semaphore of another queue or the CPU; a blocking wait (vkWaitForFences,\
    * vkWaitSemaphores, idle); a poll with no time (vkGetFenceStatus). */     \
   X(event_wait_submit) X(event_wait_block) X(event_wait_poll)                \
   /* The Vulkan driver: vkQueueSubmit's whole time; a command buffer        \
    * recorded again to be submitted again; queue idle; query results        \
    * waited for (VK_QUERY_RESULT_WAIT_BIT); shader and pipeline compiles.   \
    */                                                                        \
   X(vk_queue_submit) X(vk_rerecord) X(vk_queue_idle) X(vk_query_wait)        \
   X(vk_compile)                                                              \
   /* The window system (wsi_common_win32.cpp), in this order: acquire's     \
    * whole time; waiting for an image the present thread has not handed     \
    * back; waiting for an image's last fence; vkQueuePresentKHR waiting for \
    * room in the present thread's queue; the present thread waiting for the \
    * image's fence; Present1; and the queue's depth at each present (as     \
    * "us": the sum of depths, max the deepest). */                          \
   X(wsi_acquire) X(wsi_acquire_image) X(wsi_acquire_fence)                   \
   X(wsi_present_room) X(wsi_present_fence) X(wsi_present1)                   \
   X(wsi_present_depth)
/* clang-format on */

enum pvg_wait {
#define PVG_WAIT_ENUM(name) PVG_WAIT_##name,
   PVG_WAITS(PVG_WAIT_ENUM)
#undef PVG_WAIT_ENUM
   PVG_WAIT_MAX
};

extern bool pvg_waits_on;

/* 0 when the counts are off; otherwise now, in nanoseconds. */
uint64_t pvg_wait_now(void);
static inline uint64_t
pvg_wait_start(void)
{
   return pvg_waits_on ? pvg_wait_now() : 0;
}

/* The wait that began at `start` is over. Nothing when start is 0. */
void pvg_wait_end(enum pvg_wait which, uint64_t start);

/* A value that is not a time, kept as one (wsi_present_depth). */
void pvg_wait_value(enum pvg_wait which, uint64_t value);

/* The line's part for the waits: " name=calls/us/max" for each. */
void pvg_waits_print(void *file);

#endif /* PVG_WAITS_H */
