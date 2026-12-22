/*
 * SPDX-License-Identifier: MIT
 *
 * From the Mesa root on a Mac:
 * H=src/kosmickrisp/bridge/remote/host
 * xcrun clang -Iinclude -Isrc -Isrc/kosmickrisp -Isrc/kosmickrisp/bridge \
 *   -I$H $H/tests/barrier_split.c -o barrier_split && ./barrier_split
 */
#undef NDEBUG
#include "kosm_host_priv.h"
#include <assert.h>
#include <stdio.h>

enum { V = 1, F = 2, D = 4, B = 8, RENDER = V | F, COMPUTE = D | B, ALL = RENDER | COMPUTE, ODD = 64 };

/* What one queue holds back, and what each encoder in turn waits for, by the
 * function the host calls at an encoder's begin (pend_take). That the host
 * keeps the rest from encoder to encoder is for fuzz/'s "parts barrier". */
static uint32_t pend_after, pend_before;

static void
hold(uint32_t after, uint32_t before)
{
   pend_after |= after;
   pend_before |= before;
}

static void
encoder(uint32_t mine, uint32_t want_after, uint32_t want_before)
{
   uint32_t after, before;
   if (!kh_pend_split(&pend_after, &pend_before, ALL, mine, &after, &before))
      after = before = 0;
   assert(after == want_after && before == want_before);
}

int
main(void)
{
   /* everything after everything: each encoder waits */
   hold(ALL | ODD, ALL | ODD);
   encoder(RENDER, ALL, RENDER);
   encoder(COMPUTE, ALL, COMPUTE);
   encoder(RENDER, 0, 0);

   /* a dispatch, another compute encoder, then the pass that reads it */
   hold(D, F);
   encoder(COMPUTE, 0, 0);
   encoder(RENDER, D, F);
   encoder(RENDER, 0, 0);

   /* a second barrier joins one that still waits */
   hold(D, F);
   encoder(COMPUTE, 0, 0);
   hold(B, V);
   encoder(RENDER, D | B, V | F);
   assert(!pend_after && !pend_before);

   /* stages no encoder has order nothing and do not linger */
   hold(ODD, F);
   encoder(COMPUTE, 0, 0);
   assert(!pend_after && !pend_before);
   hold(D, ODD);
   encoder(COMPUTE, 0, 0);
   assert(!pend_after && !pend_before);

   /* without the switch the first encoder takes it all, as written */
   uint32_t after, before;
   hold(D, F);
   assert(kh_pend_split(&pend_after, &pend_before, 0, 0, &after, &before));
   assert(after == D && before == F && !pend_after && !pend_before);
   puts("barrier_split: ok");
   return 0;
}
