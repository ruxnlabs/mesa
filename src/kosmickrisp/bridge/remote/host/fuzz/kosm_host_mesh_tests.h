/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * S_MESH_RANGE: a body replayed as often as the GPU's count says, on the GPU,
 * and what the replays take of the helper's memory. Part of kosm_host_fuzz.c.
 */

#include <mach/mach.h>

static uint64_t
footprint(void)
{
   task_vm_info_data_t info;
   mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
   if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &n) != KERN_SUCCESS)
      fail("no task info");
   return info.phys_footprint;
}

static _Atomic uint64_t foot_most;
static _Atomic bool foot_stop;

static void *
foot_main(void *arg)
{
   (void)arg;
   while (!atomic_load(&foot_stop)) {
      const uint64_t f = footprint();
      if (f > atomic_load(&foot_most))
         atomic_store(&foot_most, f);
      struct timespec ts = {0, 2000000};
      nanosleep(&ts, NULL);
   }
   return NULL;
}

/* A body of one compute encoder that fills 4 bytes and copies them behind the
 * last, count times: the GPU writes the count itself. */
static int
test_mesh_range(uint32_t count)
{
   start_helper(true);
   struct kh_ctx *c = ctx_open_at(51, 1024ull << 20, 1, 4u << 20);
   struct kosm_k_region_new d;
   region_rec(&d, 51, 2, 1040ull << 20, 4u << 20);
   d.flags = 0;
   kput_raw(&d, sizeof(d));
   struct kosm_region_slot *slot = (struct kosm_region_slot *)(c->block + c->regions_offset) + 2;
   WAIT("mesh range's region", ld32(&slot->serial) == d.serial);
   const struct kh_region *r = kh_region_get(c, 2);
   const uint32_t counts[2] = {0, count};
   memcpy(r->ptr, counts, sizeof(counts));
   struct {
      struct kosm_s_begin begin;
      uint32_t compute;
      struct kosm_s_copy_buffer copy;
      uint32_t end_encoder;
      struct kosm_s_mesh_range range;
      uint32_t compute2;
      struct kosm_s_fill_buffer fill;
      uint32_t end_encoder2, next, end;
   } s = {
      .begin.hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(s.begin), 0),
      .compute = KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0),
      .copy = {.hdr = KOSM_HDR(KOSM_OP_S_COPY_BUFFER, KOSM_WORDS(s.copy), 0),
               .src = {2, 4}, .dst = {2, 0}, .size = 4},
      .end_encoder = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0),
      .range = {KOSM_HDR(KOSM_OP_S_MESH_RANGE, KOSM_WORDS(s.range), 0), kosm_u64_make(r->gpu)},
      .compute2 = KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0),
      .fill = {.hdr = KOSM_HDR(KOSM_OP_S_FILL_BUFFER, KOSM_WORDS(s.fill), 42),
               .dst = {2, 4096}, .length = 4},
      .end_encoder2 = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0),
      .next = KOSM_HDR(KOSM_OP_S_MESH_NEXT, 1, 0),
      .end = KOSM_HDR(KOSM_OP_S_END, 1, 0),
   };
   region_write(51, 1, 0, &s, sizeof(s));
   const uint64_t before = footprint(), records = atomic_load(&H->st.stream_records), t0 = now_ns();
   atomic_store(&foot_most, before);
   pthread_t t;
   if (pthread_create(&t, NULL, foot_main, NULL))
      fail("no thread");
   const uint32_t rec[6] = {KOSM_HDR(KOSM_OP_COMMIT, 6, 0), 0, 1, 0, 1, 0};
   rput(51, rec, sizeof(rec));
   while (!ctx_dead(c) && ld(&c->hdr->completed[0]) < 1 && now_ns() - t0 < 60000000000ull) {
      struct timespec ts = {0, 1000000};
      nanosleep(&ts, NULL);
   }
   const uint64_t ms = (now_ns() - t0) / 1000000;
   atomic_store(&foot_stop, true);
   pthread_join(t, NULL);
   if (ctx_dead(c) || ld(&c->hdr->completed[0]) < 1 || ld32(&c->hdr->state) != KOSM_STATE_OK)
      fail("mesh range: the commit did not complete");
   const uint64_t replayed = (atomic_load(&H->st.stream_records) - records) / 4;
   const uint64_t mib = (atomic_load(&foot_most) - before) >> 20;
   printf("mesh range: %llu bodies in %llu ms, at most %llu MiB more\n",
          (unsigned long long)replayed, (unsigned long long)ms, (unsigned long long)mib);
   if (replayed < count || *(uint32_t *)(r->ptr + 4096) != 0x2a2a2a2au)
      fail("mesh range: bodies missing");
   ctx_close_at(51, 1);
   if (!sentinel_ok())
      fail("mesh range: the sentinel is lost");
   kosm_host_stop(H);
   if (mib > 1024) /* the address sanitizer keeps a quarter of it */
      fail("mesh range: the replays took too much memory");
   puts("PASS mesh-range");
   return 0;
}
