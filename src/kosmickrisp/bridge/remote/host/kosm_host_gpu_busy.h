/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 */
#ifndef KOSM_HOST_GPU_BUSY_H
#define KOSM_HOST_GPU_BUSY_H

#include <math.h>
#include <os/lock.h>
#include <pthread.h>
#include <stddef.h>
#include <stdlib.h>

/* Metal reports absolute host seconds on completion. Retain the last
 * feedbacks regardless of queue order; merge their times only on request,
 * keeping the completion callback constant-time. */
#define KH_GPU_HISTORY 16384
struct kh_gpu_interval {
   double start, end;
};

struct kh_gpu_history {
   pthread_mutex_t lock;
   os_unfair_lock scratch_lock; /* zero-init safe; guards scratch[] outside lock */
   size_t next, count;
   double newest_end, newest_evicted_end;
   struct kh_gpu_interval intervals[KH_GPU_HISTORY];
   struct kh_gpu_interval scratch[KH_GPU_HISTORY];
};

static inline void
kh_gpu_record(struct kh_gpu_history *history, double start, double end)
{
   if (!(isfinite(start) && isfinite(end) && start > 0 && end > start))
      return;
   pthread_mutex_lock(&history->lock);
   if (history->count == KH_GPU_HISTORY) {
      double evicted = history->intervals[history->next].end;
      if (evicted > history->newest_evicted_end)
         history->newest_evicted_end = evicted;
   } else {
      history->count++;
   }
   history->newest_end = fmax(history->newest_end, end);
   history->intervals[history->next] = (struct kh_gpu_interval){start, end};
   history->next = (history->next + 1) % KH_GPU_HISTORY;
   pthread_mutex_unlock(&history->lock);
}

static inline int
kh_gpu_by_start(const void *a, const void *b)
{
   const struct kh_gpu_interval *x = a, *y = b;
   return (x->start > y->start) - (x->start < y->start);
}

static inline double
kh_gpu_percent(struct kh_gpu_history *history, double now)
{
   /* Leave a short margin for delivery of completion callbacks. The result
    * covers one second of completed GPU work across all guest queues. */
   double through = now - 0.1, from = through - 1.0;
   size_t count = 0;
   os_unfair_lock_lock(&history->scratch_lock);
   pthread_mutex_lock(&history->lock);
   if (!history->count || history->newest_evicted_end > from) {
      pthread_mutex_unlock(&history->lock);
      os_unfair_lock_unlock(&history->scratch_lock);
      return -1;
   }
   if (history->newest_end <= from) {
      pthread_mutex_unlock(&history->lock);
      os_unfair_lock_unlock(&history->scratch_lock);
      return 0;
   }
   struct kh_gpu_interval *recent = history->scratch;
   for (size_t i = 0; i < history->count; i++) {
      struct kh_gpu_interval span = history->intervals[i];
      if (span.end <= from || span.start >= through)
         continue;
      span.start = fmax(span.start, from);
      span.end = fmin(span.end, through);
      recent[count++] = span;
   }
   pthread_mutex_unlock(&history->lock);

   qsort(recent, count, sizeof(*recent), kh_gpu_by_start);
   double busy = 0, last = from;
   for (size_t i = 0; i < count; i++) {
      if (recent[i].end > last) {
         busy += recent[i].end - fmax(recent[i].start, last);
         last = recent[i].end;
      }
   }
   os_unfair_lock_unlock(&history->scratch_lock);
   return fmin(100.0, 100.0 * busy);
}
#endif
