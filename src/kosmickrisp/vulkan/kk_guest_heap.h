/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * The sizes a Linux guest's program is told of its two heaps, as arithmetic
 * alone (tests/guest_heap/guest_heap.c). kk_physical_device.c has the
 * reasons, at kk_guest_heap and kk_get_texture_heap_size.
 *
 * total:   the guest's own memory
 * hostmem: the host's BAR 2 window, 0 if it offers none
 * task:    the Mac's recommended working set
 */
#ifndef KK_GUEST_HEAP_H
#define KK_GUEST_HEAP_H 1

#include <stdint.h>

#include "util/macros.h"
#include "util/u_math.h"

#define KK_GUEST_HEAP_SHARE   4
#define KK_GUEST_HEAP_LEAST_B (256ull << 20)
#define KK_GUEST_BUDGET_SHARE 2

/* Memory with pages. The window adds to what the guest can give and never
 * takes from it: the kernel driver makes a region of the guest's memory once
 * the window is full, and of nothing else if it does not know the window. */
static inline uint64_t
kk_guest_heap_size(uint64_t total, uint64_t hostmem, uint64_t task)
{
   uint64_t heap = MAX2(total / KK_GUEST_HEAP_SHARE, KK_GUEST_HEAP_LEAST_B);
   heap = MAX2(heap, hostmem);
   return MIN2(ROUND_DOWN_TO(heap, 1 << 20), task);
}

/* used: this process's memory with pages; available: what the guest could
 * give now; room: what the Mac's working set has left, beyond which kk_bo.c
 * refuses. Never zero.
 *
 * The window is not in it. The host tells its size only. The kernel driver
 * may not use it, and tells no process how much of it is free; a region that
 * finds no place there is the guest's pages. What this process does get of
 * it raises used and leaves available as it is. */
static inline uint64_t
kk_guest_heap_budget(uint64_t heap, uint64_t used, uint64_t available,
                     uint64_t room)
{
   uint64_t budget = (used + available) / KK_GUEST_BUDGET_SHARE;
   budget = MIN3(budget, used + room, heap);
   budget = ROUND_DOWN_TO(budget, 1 << 20);
   return MAX2(budget, 1ull << 20);
}

/* Memory without pages: the Mac's alone, and never in the window. What the
 * working set has beyond the guest and its window, and no less than the heap
 * of memory with pages. */
static inline uint64_t
kk_guest_texture_heap_size(uint64_t heap, uint64_t total, uint64_t hostmem,
                           uint64_t task)
{
   const uint64_t guest = total + hostmem;
   return guest < task ? MAX2(heap, ROUND_DOWN_TO(task - guest, 1 << 20)) : heap;
}

#endif
