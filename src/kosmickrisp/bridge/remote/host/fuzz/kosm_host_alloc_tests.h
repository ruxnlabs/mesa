/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 */
#pragma once

#include <mach/mach.h>

/* ------------------------------------------------------------------------
 * Command allocators (kosm_host_decode.c: allocator_take)
 *
 * An allocator that is encoded with while an earlier submission from it
 * completes can end the process on an assertion of Metal's, when it is
 * released and so much later. What these look for:
 *
 *   quit SEED SECONDS   contexts closed while long commits are encoded and
 *                       run; Metal's assertion ends the program
 *   cost [ENCODERS]     CPU of the encode thread a commit, allocator memory
 *
 * quit writes the contexts so far to the file STRESS_LOG.
 * ------------------------------------------------------------------------ */

#ifndef ALLOC_AT /* the harness's before-and-after builds */
#define ALLOC_AT(q, i) ((q)->alloc[i].mtl)
#endif

static int
stress_log(void)
{
   const char *path = getenv("STRESS_LOG");
   return path ? open(path, O_CREAT | O_WRONLY | O_TRUNC, 0600) : -1;
}

static void
stress_count(int fd, uint64_t n)
{
   if (fd >= 0)
      pwrite(fd, &n, sizeof(n), 0);
}

static int
alloc_quit(uint32_t seed, double seconds)
{
   srandom(seed);
   const uint32_t A = 61;
   const uint64_t end = now_ns() + (uint64_t)(seconds * 1e9);
   const int fd = stress_log();
   uint64_t k = 0;
   for (; now_ns() < end; stress_count(fd, ++k)) {
      const uint32_t serial = 1000 + (uint32_t)k;
      const uint32_t most = 1 + random() % 24, us = random() % 1500;
      ctx_open_at(A, 64ull << 20, serial, PARTS_BYTES);
      parts_empty_stream(A, 0, false);
      for (uint32_t no = 1; no <= most; no++)
         parts_commit(A, no, 0);
      rflush_head(A);
      kosm_host_kick(H);
      usleep(us);
      ctx_close_at(A, serial);
   }
   printf("PASS quit: %llu contexts closed at work\n", (unsigned long long)k);
   kosm_host_stop(H);
   return 0;
}

static uint64_t
alloc_bytes(struct kh_queue *q, uint32_t *n)
{
   uint64_t (*size)(id, SEL) = (uint64_t (*)(id, SEL))objc_msgSend;
   uint64_t bytes = 0;
   *n = 0;
   for (uint32_t i = 0; i < KH_ALLOCATORS; i++)
      if (ALLOC_AT(q, i)) {
         bytes += size((id)ALLOC_AT(q, i), sel_registerName("allocatedSize"));
         ++*n;
      }
   return bytes;
}

static double
thread_cpu_us(mach_port_t port)
{
   thread_basic_info_data_t ti;
   mach_msg_type_number_t n = THREAD_BASIC_INFO_COUNT;
   if (thread_info(port, THREAD_BASIC_INFO, (thread_info_t)&ti, &n))
      return 0;
   return (ti.user_time.seconds + ti.system_time.seconds) * 1e6 + ti.user_time.microseconds +
          ti.system_time.microseconds;
}

/* Commits of so many encoders, each with a few copies, three in flight and
 * 4 ms apart, as a game's images come. */
static int
alloc_cost(uint32_t encoders)
{
   enum { COPIES = 8, WARM = 50, COMMITS = 1000 };
   const uint32_t A = 61;
   struct kh_ctx *a = ctx_open_at(A, 64ull << 20, 1000, PARTS_BYTES);
   uint32_t off = 0;
   const uint32_t begin[2] = {KOSM_HDR(KOSM_OP_S_BEGIN, 2, 0), 0};
   region_write(A, 1, off, begin, sizeof(begin));
   off += sizeof(begin);
   struct {
      uint32_t compute;
      struct kosm_s_copy_buffer copy[COPIES];
      uint32_t end;
   } enc = {.compute = KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0),
            .end = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0)};
   for (uint32_t i = 0; i < COPIES; i++)
      enc.copy[i] = (struct kosm_s_copy_buffer){
         .hdr = KOSM_HDR(KOSM_OP_S_COPY_BUFFER, KOSM_WORDS(struct kosm_s_copy_buffer), 0),
         .src = {1, 16u << 20}, .dst = {1, (17u << 20) + i * 4096}, .size = 256};
   for (uint32_t i = 0; i < encoders; i++, off += sizeof(enc))
      region_write(A, 1, off, &enc, sizeof(enc));
   const uint32_t done = KOSM_HDR(KOSM_OP_S_END, 1, 0);
   region_write(A, 1, off, &done, sizeof(done));
   double cpu = 0;
   uint64_t most = 0;
   uint32_t most_n = 0;
   for (uint64_t no = 1; no <= WARM + COMMITS; no++) {
      const uint64_t t = now_ns();
      if (no == WARM + 1)
         cpu = thread_cpu_us(a->q[0].thread_port);
      parts_commit(A, no, 0);
      rflush_head(A);
      kosm_host_kick(H);
      WAIT("cost", ld(&a->hdr->completed[0]) + 3 > no);
      ctx_consumed(A); /* the encode thread is through: its allocators stand still */
      uint32_t n;
      const uint64_t bytes = alloc_bytes(&a->q[0], &n);
      if (bytes > most)
         most = bytes;
      if (n > most_n)
         most_n = n;
      const uint64_t took = (now_ns() - t) / 1000;
      if (took < 4000)
         usleep(4000 - (uint32_t)took);
   }
   cpu = (thread_cpu_us(a->q[0].thread_port) - cpu) / COMMITS;
   printf("cost: %u encoders a commit: %.1f us of the encode thread, %u allocators, %.2f MB at most\n",
          encoders, cpu, most_n, most / 1048576.0);
   ctx_close_at(A, 1000);
   kosm_host_stop(H);
   return 0;
}
