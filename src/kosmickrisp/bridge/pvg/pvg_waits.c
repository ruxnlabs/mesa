/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * The waits of KK_PVG_STATS=path: see pvg_waits.h.
 */

#include "pvg_waits.h"

#include "util/os_time.h"

#include <stdio.h>

bool pvg_waits_on;

static struct {
   uint64_t calls, us, max;
} waits[PVG_WAIT_MAX];

uint64_t
pvg_wait_now(void)
{
   return os_time_get_nano();
}

void
pvg_wait_value(enum pvg_wait which, uint64_t value)
{
   if (!pvg_waits_on)
      return;
   __atomic_add_fetch(&waits[which].calls, 1, __ATOMIC_RELAXED);
   __atomic_add_fetch(&waits[which].us, value, __ATOMIC_RELAXED);
   uint64_t max = __atomic_load_n(&waits[which].max, __ATOMIC_RELAXED);
   while (value > max &&
          !__atomic_compare_exchange_n(&waits[which].max, &max, value, true,
                                       __ATOMIC_RELAXED, __ATOMIC_RELAXED))
      ;
}

void
pvg_wait_end(enum pvg_wait which, uint64_t start)
{
   if (start == 0)
      return;
   pvg_wait_value(which, (os_time_get_nano() - start) / 1000);
}

void
pvg_waits_print(void *file)
{
   static const char *const names[] = {
#define PVG_WAIT_NAME(name) #name,
      PVG_WAITS(PVG_WAIT_NAME)
#undef PVG_WAIT_NAME
   };
   for (unsigned i = 0; i < PVG_WAIT_MAX; i++) {
      fprintf(file, " %s=%llu/%llu/%llu", names[i],
              (unsigned long long)__atomic_load_n(&waits[i].calls,
                                                  __ATOMIC_RELAXED),
              (unsigned long long)__atomic_load_n(&waits[i].us,
                                                  __ATOMIC_RELAXED),
              (unsigned long long)__atomic_load_n(&waits[i].max,
                                                  __ATOMIC_RELAXED));
   }
}
