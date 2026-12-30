/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Verifies Metal 4 MTL4CommitOptions feedback-handler lifecycle on the host GPU:
 *  1. Fresh MTL4CommitOptions per submission delivers every feedback handler.
 *  2. Reusing an MTL4CommitOptions instance without re-adding a handler drops
 *     feedback on subsequent commits (commit:count:options: consumes registered
 *     handlers), demonstrating why libkosm_host allocates fresh options per commit.
 *
 * From the Mesa root on a Metal 4 Mac:
 * H=src/kosmickrisp/bridge/remote/host
 * xcrun clang -O1 -Wall -Werror -fsanitize=address \
 *   "$H/tests/commit_options.m" -framework Foundation -framework Metal \
 *   -o commit_options
 * ./commit_options
 * MTL_DEBUG_LAYER=1 ./commit_options
 */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>
#include <stdatomic.h>
#include <stdio.h>

int
main(void)
{
   @autoreleasepool {
      id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
      if (!dev || ![dev respondsToSelector:@selector(newMTL4CommandQueue)]) {
         puts("commit_options: no Metal 4 device");
         return 77;
      }
      id<MTL4CommandQueue> q = [dev newMTL4CommandQueue];
      id<MTL4CommandAllocator> alloc = [dev newCommandAllocator];
      id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
      assert(q && alloc && cb);

      /* 1. Fresh MTL4CommitOptions per commit: every feedback handler fires. */
      enum { FRESH_N = 100 };
      __block _Atomic int fresh_fired = 0;
      __block _Atomic int fresh_err = 0;
      for (int i = 0; i < FRESH_N; i++) {
         @autoreleasepool {
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            MTL4CommitOptions *opt = [MTL4CommitOptions new];
            [opt addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
               if (fb.error)
                  atomic_fetch_add(&fresh_err, 1);
               atomic_fetch_add(&fresh_fired, 1);
               dispatch_semaphore_signal(sem);
            }];
            [alloc reset];
            [cb beginCommandBufferWithAllocator:alloc];
            [cb endCommandBuffer];
            [q commit:&cb count:1 options:opt];
            [opt release];
            assert(dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW,
                                                              5ll * NSEC_PER_SEC)) == 0);
            dispatch_release(sem);
         }
      }
      assert(atomic_load(&fresh_fired) == FRESH_N && atomic_load(&fresh_err) == 0);

      /* 2. Reusing one MTL4CommitOptions without re-adding a handler: commit 0
       *    fires feedback, commit 1 does not (Metal 4 drains handlers on commit). */
      __block _Atomic int reuse_fired = 0;
      __block dispatch_semaphore_t sem = dispatch_semaphore_create(0);
      MTL4CommitOptions *opt = [MTL4CommitOptions new];
      [opt addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
         (void)fb;
         atomic_fetch_add(&reuse_fired, 1);
         dispatch_semaphore_signal(sem);
      }];

      [alloc reset];
      [cb beginCommandBufferWithAllocator:alloc];
      [cb endCommandBuffer];
      [q commit:&cb count:1 options:opt];
      assert(dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW,
                                                        5ll * NSEC_PER_SEC)) == 0);
      assert(atomic_load(&reuse_fired) == 1);

      [alloc reset];
      [cb beginCommandBufferWithAllocator:alloc];
      [cb endCommandBuffer];
      [q commit:&cb count:1 options:opt];
      long second = dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW,
                                                               200ll * NSEC_PER_MSEC));
      /* Drain queue via a fresh commit so any deferred callback would have fired. */
      dispatch_semaphore_t flush = dispatch_semaphore_create(0);
      MTL4CommitOptions *fopt = [MTL4CommitOptions new];
      [fopt addFeedbackHandler:^(id<MTL4CommitFeedback> fb) {
         (void)fb;
         dispatch_semaphore_signal(flush);
      }];
      id<MTL4CommandAllocator> alloc2 = [dev newCommandAllocator];
      id<MTL4CommandBuffer> cb2 = [dev newCommandBuffer];
      assert(alloc2 != nil && cb2 != nil);
      [cb2 beginCommandBufferWithAllocator:alloc2];
      [cb2 endCommandBuffer];
      [q commit:&cb2 count:1 options:fopt];
      [fopt release];
      assert(dispatch_semaphore_wait(flush, dispatch_time(DISPATCH_TIME_NOW,
                                                          5ll * NSEC_PER_SEC)) == 0);
      [cb2 release];
      [alloc2 release];
      dispatch_release(flush);

      assert(second != 0 && atomic_load(&reuse_fired) == 1);

      [opt release];
      dispatch_release(sem);
      [cb release];
      [alloc release];
      [q release];
      [dev release];
      printf("PASS commit_options: fresh=%d/%d fired, reused-without-readd=%d/2 (handlers consumed on commit)\n",
             atomic_load(&fresh_fired), FRESH_N, atomic_load(&reuse_fired));
   }
   return 0;
}
