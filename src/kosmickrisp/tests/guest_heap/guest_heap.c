/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * The heaps and budgets a Linux guest is told (vulkan/kk_guest_heap.h).
 * Not part of the meson build, as the other tests here. From the top of the
 * tree, on any machine:
 *
 *   cc -std=c11 -Wall -DHAVE___BUILTIN_FFSLL -DHAVE_STRUCT_TIMESPEC \
 *      -Iinclude -Isrc -Isrc/kosmickrisp/vulkan \
 *      src/kosmickrisp/tests/guest_heap/guest_heap.c -lm -o guest_heap && ./guest_heap
 */
#include <stdio.h>

#include "kk_guest_heap.h"

#define MIB(n) ((uint64_t)(n) << 20)

static int failed;

static void
is(const char *what, uint64_t got, uint64_t want)
{
   if (got != want)
      failed = 1;
   printf("%s: %s: %llu MiB, wants %llu\n", got == want ? "ok" : "FAIL", what,
          (unsigned long long)(got >> 20), (unsigned long long)(want >> 20));
}

int
main(void)
{
   const uint64_t task = MIB(25559), window = MIB(2048);

   /* no window: a quarter of the guest */
   is("16 GiB", kk_guest_heap_size(MIB(15936), 0, task), MIB(3984));
   is("least", kk_guest_heap_size(MIB(512), 0, task), MIB(256));
   /* a window raises the heap and never lowers it */
   is("16 GiB, window", kk_guest_heap_size(MIB(15936), window, task), MIB(3984));
   is("4 GiB, window", kk_guest_heap_size(MIB(4096), window, task), window);
   is("task", kk_guest_heap_size(MIB(15936), window, MIB(1000)), MIB(1000));

   /* the texture heap lies on the Mac, not in the window */
   is("textures", kk_guest_texture_heap_size(MIB(3984), MIB(15936), 0, task),
      MIB(9623));
   is("textures, window",
      kk_guest_texture_heap_size(MIB(3984), MIB(15936), window, task), MIB(7575));
   is("textures, small Mac",
      kk_guest_texture_heap_size(MIB(3984), MIB(15936), window, MIB(12000)),
      MIB(3984));

   /* half of what is held and free, under the heap */
   const uint64_t room = MIB(20000);
   is("budget", kk_guest_heap_budget(MIB(3984), MIB(1000), MIB(4000), room),
      MIB(2500));
   is("budget, heap",
      kk_guest_heap_budget(MIB(3984), MIB(1000), MIB(12000), room), MIB(3984));
   is("budget, nothing", kk_guest_heap_budget(MIB(3984), 0, 0, 0), MIB(1));

   /* no more than the Mac has room for, however much the guest has free */
   is("budget, Mac nearly full",
      kk_guest_heap_budget(MIB(3984), MIB(100), MIB(12000), MIB(700)),
      MIB(800));
   is("budget, Mac full",
      kk_guest_heap_budget(MIB(3984), MIB(100), MIB(12000), 0), MIB(100));
   is("budget, Mac full, nothing held",
      kk_guest_heap_budget(MIB(3984), 0, MIB(12000), 0), MIB(1));

   /* a window raises the heap of a small guest, and its budget stays what
    * the guest can give: the window may be off, or held by others */
   const uint64_t small = kk_guest_heap_size(MIB(4096), window, task);
   is("budget, 4 GiB, window",
      kk_guest_heap_budget(small, 0, MIB(1000), room), MIB(500));
   is("budget, 4 GiB, window, some held",
      kk_guest_heap_budget(small, MIB(400), MIB(1000), room), MIB(700));
   return failed;
}
