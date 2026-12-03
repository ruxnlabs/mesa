/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * KK_PVG_STATS=path: the counts of pvg_counts.h and the waits of
 * pvg_waits.h, one line appended to the file every PVG_STATS_EVERY submits.
 * KK_PVG_STATS=1 keeps its meaning, the summary on stderr at the end
 * (mtl_device.c).
 */

#include "pvg_private.h"

#include "util/os_time.h"
#include "util/u_atomic.h"

#include <stdlib.h>
#include <string.h>

void
pvg_stats_device_init(struct pvg_device *dev)
{
   const char *stats = getenv("KK_PVG_STATS");
   if (stats && stats[0] && strcmp(stats, "1") != 0) {
      dev->counts_path = strdup(stats);
      dev->counts_on = dev->counts_path != NULL;
      pvg_waits_on |= dev->counts_on;
   }
}

void
pvg_stats_device_fini(struct pvg_device *dev)
{
   free(dev->counts_path);
}

void
pvg_count_submit(struct pvg_device *dev, uint32_t segments, uint32_t resources)
{
   static const char *const names[] = {
#define PVG_COUNT_NAME(name) #name,
      PVG_COUNTS(PVG_COUNT_NAME)
#undef PVG_COUNT_NAME
   };
   if (!dev->counts_on)
      return;
   pvg_count(dev, PVG_COUNT_segments, segments);
   pvg_count(dev, PVG_COUNT_list_entries, resources);
   pvg_count(dev, PVG_COUNT_submits, 1);
   if (dev->counts[PVG_COUNT_submits] % PVG_STATS_EVERY != 0)
      return;
   FILE *f = fopen(dev->counts_path, "a");
   if (f == NULL)
      return;
   fprintf(f, "kk-pvg counts: t_ms=%llu",
           (unsigned long long)(os_time_get_nano() / 1000000));
   for (unsigned i = 0; i < PVG_COUNT_MAX; i++)
      fprintf(f, " %s=%llu", names[i],
              (unsigned long long)__atomic_load_n(&dev->counts[i],
                                                  __ATOMIC_RELAXED));
   /* Memory now: buffer objects with pages, and with KK_PVG_TEXTURE_PAGES=1
    * memory without pages, the bytes its textures spared and the zeroes. */
   fprintf(f, " bo_bytes=%llu pageless_bytes=%llu spared_bytes=%llu "
           "zero_bytes=%llu",
           (unsigned long long)p_atomic_read(&dev->allocated),
           (unsigned long long)p_atomic_read(&dev->pageless_bytes),
           (unsigned long long)p_atomic_read(&dev->spared_bytes),
           (unsigned long long)p_atomic_read(&dev->zero_bytes));
   pvg_waits_print(f);
   fprintf(f, "\n");
   fclose(f);
}
