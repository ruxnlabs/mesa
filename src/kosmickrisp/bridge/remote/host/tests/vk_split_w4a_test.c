/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Host C11 test for Wave 4A Split-ICD transport helpers, wire parity,
 * kh_helper_sleeping() Dekker guard, 3-thread Dekker doorbell stress, and
 * values_seq-before-serial wait ordering.
 */
#undef NDEBUG
#include "kosm_host_priv.h"
#include "kosm_vk_proto.h"
#include "ks_ring_helpers.h"

#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define TEST_TIMEOUT_NS (5000000000ull)

static inline void
test_cpu_relax(void)
{
#if defined(__aarch64__)
   __asm__ __volatile__("yield");
#elif defined(__x86_64__) || defined(__i386__)
   __asm__ __volatile__("pause");
#else
   sched_yield();
#endif
}

static uint64_t
test_now_ns(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void
test_sleep_us(uint64_t us)
{
   struct timespec ts = {
      .tv_sec = (time_t)(us / 1000000ull),
      .tv_nsec = (long)((us % 1000000ull) * 1000ull),
   };
   nanosleep(&ts, NULL);
}

static int
test_cond_wait_deadline(pthread_cond_t *cond, pthread_mutex_t *lock,
                        uint64_t deadline_ns)
{
   uint64_t now = test_now_ns();
   if (now >= deadline_ns)
      return ETIMEDOUT;
   uint64_t rem = deadline_ns - now;
   struct timespec ts = {
      .tv_sec = (time_t)(rem / 1000000000ull),
      .tv_nsec = (long)(rem % 1000000000ull),
   };
   return pthread_cond_timedwait_relative_np(cond, lock, &ts);
}

static void
test_wire_layout_and_offsets(void)
{
   assert(offsetof(struct kosm_device_page, helper_sleeping) == 128u);
   assert(offsetof(struct kosm_ctx_header, ring_head) == 128u);
   assert(offsetof(struct kosm_ctx_header, ring_tail) == 256u);
   assert(offsetof(struct kosm_ctx_header, values_seq) == 520u);
   assert(offsetof(struct kosm_ctx_header, vk_sleeping) == 528u);
   assert(sizeof(struct kosm_ctx_header) == 640u);

   assert(sizeof(struct kosm_vk_init) == 32u);
   assert(sizeof(struct kosm_vk_call) == 20u);
   assert(sizeof(struct kosm_vk_blob) == 32u);
   assert(sizeof(struct kosm_vk_mem_import) == 32u);
   assert(sizeof(struct kosm_vk_mem_release) == 12u);
   assert(sizeof(struct kvk_sem_op) == 24u);
   assert(sizeof(struct kosm_vk_submit) == 40u);
   assert(sizeof(struct kosm_vk_wait_gate) == 32u);
   assert(sizeof(struct kvk_reply_hdr) == 8u);
   assert(sizeof(struct kvk_init_reply) == 448u);

   assert(KVK_PROTOCOL_VERSION == 1u);
   assert(KVK_ID_NONE == 0u);
   assert(KVK_ID_MAX == 0x00ffffffu);
   assert(KVK_SYNC_NONE == 0xffffffffu);
   assert(KVK_CALL_FLAG_SYNC == 1u);
   assert(KVK_MEM_IMPORT_SURFACE == 1u);
   assert(KOSM_HOST_PAGE == 16384u);
}

static void
test_dekker_doorbell_matrix(void)
{
   struct kosm_device_page dp;
   struct kosm_ctx_header hdr;
   memset(&dp, 0, sizeof(dp));
   memset(&hdr, 0, sizeof(hdr));

   /* NULL dp or invalid magic must always ring. */
   assert(ks_should_ring_doorbell(NULL, NULL, false));
   assert(ks_should_ring_doorbell(NULL, &hdr, true));
   assert(ks_should_ring_doorbell(&dp, &hdr, false));
   assert(ks_should_ring_doorbell(&dp, &hdr, true));

   dp.magic = KOSM_MAGIC;

   /* helper_sleeping == 0 suppresses doorbell regardless of vk_sleeping. */
   dp.helper_sleeping = 0u;
   for (uint32_t vs = 0; vs <= 1; vs++) {
      hdr.vk_sleeping = vs;
      assert(!ks_should_ring_doorbell(&dp, &hdr, false));
      assert(!ks_should_ring_doorbell(&dp, &hdr, true));
   }

   /* helper_sleeping == 1 before Split-ICD init always rings. */
   dp.helper_sleeping = 1u;
   hdr.vk_sleeping = 0u;
   assert(ks_should_ring_doorbell(&dp, &hdr, false));
   hdr.vk_sleeping = 1u;
   assert(ks_should_ring_doorbell(&dp, &hdr, false));

   /* helper_sleeping == 1 after Split-ICD init suppresses iff vk_sleeping == 0. */
   hdr.vk_sleeping = 0u;
   assert(!ks_should_ring_doorbell(&dp, &hdr, true));
   hdr.vk_sleeping = 1u;
   assert(ks_should_ring_doorbell(&dp, &hdr, true));
   assert(ks_should_ring_doorbell(&dp, NULL, true));

   /* Host kh_helper_sleeping() guard matches dp != NULL && magic == KOSM_MAGIC. */
   struct kosm_host h;
   memset(&h, 0, sizeof(h));
   assert(!kh_helper_sleeping(NULL));
   assert(!kh_helper_sleeping(&h));
   dp.magic = 0u;
   dp.helper_sleeping = 1u;
   h.dp = &dp;
   assert(!kh_helper_sleeping(&h));
   dp.magic = KOSM_MAGIC;
   dp.helper_sleeping = 0u;
   assert(!kh_helper_sleeping(&h));
   dp.helper_sleeping = 1u;
   assert(kh_helper_sleeping(&h));
}

static void
test_liveness_and_layout_validation(void)
{
   struct kosm_device_page dp;
   struct kosm_ctx_header hdr;
   memset(&dp, 0, sizeof(dp));
   memset(&hdr, 0, sizeof(hdr));

   dp.magic = KOSM_MAGIC;
   dp.helper_state = KOSM_HELPER_READY;
   hdr.state = KOSM_STATE_OK;
   assert(ks_helper_alive(&dp, &hdr, false));
   assert(!ks_helper_alive(&dp, &hdr, true));
   assert(!ks_helper_alive(NULL, &hdr, false));
   assert(!ks_helper_alive(&dp, NULL, false));

   dp.magic = 0u;
   assert(!ks_helper_alive(&dp, &hdr, false));
   dp.magic = KOSM_MAGIC;
   dp.helper_state = KOSM_HELPER_GONE;
   assert(!ks_helper_alive(&dp, &hdr, false));
   dp.helper_state = KOSM_HELPER_READY;
   hdr.state = KOSM_STATE_REFUSED;
   assert(!ks_helper_alive(&dp, &hdr, false));

   /* Valid context layout. */
   memset(&hdr, 0, sizeof(hdr));
   hdr.magic = KOSM_MAGIC;
   hdr.version = KOSM_VERSION;
   hdr.queues = 1u;
   hdr.ring_offset = 1024u;
   hdr.ring_size = 262144u;
   hdr.compl_offset = hdr.ring_offset + hdr.ring_size;
   hdr.compl_count = 1024u;
   hdr.values_offset = hdr.compl_offset + hdr.compl_count * 32u;
   hdr.values_count = 4096u;
   hdr.events_offset = hdr.values_offset + hdr.values_count * 16u;
   hdr.events_count = 4096u;
   hdr.regions_offset = hdr.events_offset + hdr.events_count * 8u;
   hdr.regions_count = 1024u;
   uint64_t sz = hdr.regions_offset + (uint64_t)hdr.regions_count * 32u;
   assert(ks_layout_valid(&hdr, sz));
   assert(!ks_layout_valid(NULL, sizeof(hdr)));
   assert(!ks_layout_valid(&hdr, 0u));
   assert(!ks_layout_valid(&hdr, sizeof(hdr) - 1u));
   assert(!ks_layout_valid(&hdr, sz - 1u));
   /* Verify sz < sizeof(hdr) returns false before dereferencing h->*. */
   _Alignas(struct kosm_ctx_header) uint8_t tiny[8] = {0};
   assert(!ks_layout_valid((const struct kosm_ctx_header *)tiny, sizeof(tiny)));

   struct kosm_ctx_header bad = hdr;
   bad.compl_count = 0u;
   assert(!ks_layout_valid(&bad, sz));
   bad = hdr;
   bad.compl_count = 300u;
   assert(!ks_layout_valid(&bad, sz));
   bad = hdr;
   bad.ring_offset = 1028u;
   assert(!ks_layout_valid(&bad, sz));
   bad = hdr;
   bad.ring_offset = 512u;
   assert(!ks_layout_valid(&bad, sz));
   bad = hdr;
   bad.ring_size = 2048u;
   assert(!ks_layout_valid(&bad, sz));
   bad = hdr;
   bad.values_count = 1u;
   assert(!ks_layout_valid(&bad, sz));
   bad = hdr;
   bad.events_count = KOSM_GATE_SLOTS + 1u;
   assert(!ks_layout_valid(&bad, sz));
   bad = hdr;
   bad.regions_count = 1u;
   assert(!ks_layout_valid(&bad, sz));

   /* Verify all 10 pairs of sub-regions reject overlaps. */
   const uint32_t *base_offs[5] = {
      &hdr.ring_offset,
      &hdr.compl_offset,
      &hdr.values_offset,
      &hdr.events_offset,
      &hdr.regions_offset,
   };
   for (unsigned i = 0; i < 5u; i++) {
      for (unsigned j = i + 1u; j < 5u; j++) {
         bad = hdr;
         uint32_t *bad_offs[5] = {
            &bad.ring_offset,
            &bad.compl_offset,
            &bad.values_offset,
            &bad.events_offset,
            &bad.regions_offset,
         };
         *bad_offs[j] = *base_offs[i];
         assert(!ks_layout_valid(&bad, sz));
         *bad_offs[j] = *base_offs[i] + 8u;
         assert(!ks_layout_valid(&bad, sz));
      }
   }
}

static void
test_ring_math_and_watermark(void)
{
   const uint32_t ring_sz = 256u << 10;
   uint32_t pad = 99u;

   assert(ks_ring_need(1024ull, ring_sz, 64u, &pad) == 64u && pad == 0u);
   assert(ks_ring_has_room(1024ull, 0ull, ring_sz, 64u));
   assert(!ks_ring_has_room(ring_sz, 0ull, ring_sz, 64u));
   assert(ks_ring_has_room(ring_sz, 64ull, ring_sz, 64u));
   assert(!ks_ring_has_room(ring_sz, 60ull, ring_sz, 64u));
   assert(!ks_ring_has_room(100ull, 104ull, ring_sz, 4u));
   assert(!ks_ring_has_room(0ull, 1ull, ring_sz, 4u));
   assert(!ks_ring_has_room(ring_sz, (uint64_t)ring_sz + 64ull, ring_sz, 64u));
   assert(!ks_ring_has_room(100ull, UINT64_MAX, ring_sz, 4u));

   uint64_t near_end = (uint64_t)ring_sz - 16ull;
   uint32_t need = ks_ring_need(near_end, ring_sz, 32u, &pad);
   assert(pad == 16u && need == 48u);
   assert(!ks_ring_has_room(near_end, 16ull, ring_sz, need));
   assert(ks_ring_has_room(near_end, 32ull, ring_sz, need));
   assert(ks_ring_wait_target(near_end, ring_sz, need) == 32ull);

   uint64_t high_head = (200ull * ring_sz) + ring_sz - 8ull;
   need = ks_ring_need(high_head, ring_sz, 40u, &pad);
   assert(pad == 8u && need == 48u);
   uint64_t target = ks_ring_wait_target(high_head, ring_sz, need);
   assert(ks_ring_has_room(high_head, target, ring_sz, need));
   assert(!ks_ring_has_room(high_head, target - 4ull, ring_sz, need));

   assert(!ks_ring_should_auto_flush(1000ull, 1000ull, ring_sz));
   assert(!ks_ring_should_auto_flush(65532ull, 0ull, ring_sz));
   assert(ks_ring_should_auto_flush(65536ull, 0ull, ring_sz));
   assert(!ks_ring_should_auto_flush(4092ull, 0ull, 4096u));
   assert(ks_ring_should_auto_flush(4096ull, 0ull, 4096u));
}

/* ------------------------------------------------------------------------
 * 3-thread Dekker doorbell stress test (Guest + kosm-ring + kvk-decode)
 * ------------------------------------------------------------------------ */

struct dekker_state {
   struct kosm_device_page dp;
   struct kosm_ctx_header hdr;
   pthread_mutex_t r_lock;
   pthread_cond_t r_cond;
   _Atomic bool r_bell;
   pthread_mutex_t k_lock;
   pthread_cond_t k_cond;
   _Atomic uint64_t k_wake_seq;
   _Atomic bool done;
   _Atomic bool failed;
   uint64_t target;
   _Atomic uint64_t bells;
   _Atomic uint64_t wakes;
   _Atomic uint64_t k_sleeps;
   _Atomic uint64_t r_sleeps;
};

static void *
dekker_kvk_decode(void *arg)
{
   struct dekker_state *s = arg;
   for (;;) {
      uint64_t wseq = atomic_load_explicit(&s->k_wake_seq, memory_order_acquire);
      uint64_t head = atomic_load_explicit((_Atomic uint64_t *)&s->hdr.ring_head,
                                           memory_order_acquire);
      uint64_t tail = atomic_load_explicit((_Atomic uint64_t *)&s->hdr.ring_tail,
                                           memory_order_relaxed);
      if (head != tail) {
         atomic_store_explicit((_Atomic uint64_t *)&s->hdr.ring_tail, head,
                               memory_order_release);
         if (head >= s->target)
            break;
         continue;
      }
      if (atomic_load_explicit(&s->done, memory_order_acquire) ||
          atomic_load_explicit(&s->failed, memory_order_acquire))
         break;
      uint64_t deadline = test_now_ns() + TEST_TIMEOUT_NS;
      bool timed_out = false;
      pthread_mutex_lock(&s->k_lock);
      atomic_store_explicit((_Atomic uint32_t *)&s->hdr.vk_sleeping, 1u,
                            memory_order_release);
      atomic_thread_fence(memory_order_seq_cst);
      while (atomic_load_explicit(&s->k_wake_seq, memory_order_acquire) == wseq &&
             atomic_load_explicit((_Atomic uint64_t *)&s->hdr.ring_head,
                                  memory_order_acquire) == tail &&
             !atomic_load_explicit(&s->done, memory_order_acquire) &&
             !atomic_load_explicit(&s->failed, memory_order_acquire)) {
         atomic_fetch_add_explicit(&s->k_sleeps, 1u, memory_order_relaxed);
         if (test_cond_wait_deadline(&s->k_cond, &s->k_lock, deadline) == ETIMEDOUT &&
             test_now_ns() >= deadline) {
            fprintf(stderr,
                    "FAIL dekker-3thread: kvk_decode timed out at tail=%llu head=%llu wseq=%llu\n",
                    (unsigned long long)tail,
                    (unsigned long long)atomic_load_explicit(
                       (_Atomic uint64_t *)&s->hdr.ring_head, memory_order_acquire),
                    (unsigned long long)wseq);
            atomic_store_explicit(&s->failed, true, memory_order_release);
            timed_out = true;
            break;
         }
      }
      atomic_store_explicit((_Atomic uint32_t *)&s->hdr.vk_sleeping, 0u,
                            memory_order_release);
      pthread_mutex_unlock(&s->k_lock);
      if (timed_out) {
         pthread_mutex_lock(&s->r_lock);
         pthread_cond_signal(&s->r_cond);
         pthread_mutex_unlock(&s->r_lock);
         break;
      }
   }
   return NULL;
}

static void *
dekker_kosm_ring(void *arg)
{
   struct dekker_state *s = arg;
   for (;;) {
      if (atomic_load_explicit(&s->done, memory_order_acquire) ||
          atomic_load_explicit(&s->failed, memory_order_acquire))
         break;
      if (atomic_load_explicit((_Atomic uint32_t *)&s->hdr.vk_sleeping,
                               memory_order_acquire)) {
         uint64_t head = atomic_load_explicit((_Atomic uint64_t *)&s->hdr.ring_head,
                                              memory_order_acquire);
         uint64_t tail = atomic_load_explicit((_Atomic uint64_t *)&s->hdr.ring_tail,
                                              memory_order_acquire);
         if (head != tail) {
            pthread_mutex_lock(&s->k_lock);
            atomic_store_explicit((_Atomic uint32_t *)&s->hdr.vk_sleeping, 0u,
                                  memory_order_release);
            atomic_fetch_add_explicit(&s->k_wake_seq, 1u, memory_order_release);
            pthread_cond_signal(&s->k_cond);
            pthread_mutex_unlock(&s->k_lock);
            atomic_fetch_add_explicit(&s->wakes, 1u, memory_order_relaxed);
            continue;
         }
      }
      uint64_t deadline = test_now_ns() + TEST_TIMEOUT_NS;
      bool timed_out = false;
      pthread_mutex_lock(&s->r_lock);
      atomic_store_explicit((_Atomic uint32_t *)&s->dp.helper_sleeping, 1u,
                            memory_order_relaxed);
      atomic_thread_fence(memory_order_seq_cst);
      bool pending = false;
      if (atomic_load_explicit((_Atomic uint32_t *)&s->hdr.vk_sleeping,
                               memory_order_acquire)) {
         uint64_t head = atomic_load_explicit((_Atomic uint64_t *)&s->hdr.ring_head,
                                              memory_order_acquire);
         uint64_t tail = atomic_load_explicit((_Atomic uint64_t *)&s->hdr.ring_tail,
                                              memory_order_acquire);
         pending = (head != tail);
      }
      while (!pending &&
             !atomic_load_explicit(&s->r_bell, memory_order_acquire) &&
             !atomic_load_explicit(&s->done, memory_order_acquire) &&
             !atomic_load_explicit(&s->failed, memory_order_acquire)) {
         atomic_fetch_add_explicit(&s->r_sleeps, 1u, memory_order_relaxed);
         if (test_cond_wait_deadline(&s->r_cond, &s->r_lock, deadline) == ETIMEDOUT &&
             test_now_ns() >= deadline) {
            fprintf(stderr,
                    "FAIL dekker-3thread: kosm_ring timed out at tail=%llu head=%llu vk_sleeping=%u\n",
                    (unsigned long long)atomic_load_explicit(
                       (_Atomic uint64_t *)&s->hdr.ring_tail, memory_order_acquire),
                    (unsigned long long)atomic_load_explicit(
                       (_Atomic uint64_t *)&s->hdr.ring_head, memory_order_acquire),
                    atomic_load_explicit(
                       (_Atomic uint32_t *)&s->hdr.vk_sleeping, memory_order_acquire));
            atomic_store_explicit(&s->failed, true, memory_order_release);
            timed_out = true;
            break;
         }
         if (atomic_load_explicit((_Atomic uint32_t *)&s->hdr.vk_sleeping,
                                  memory_order_acquire)) {
            uint64_t head = atomic_load_explicit((_Atomic uint64_t *)&s->hdr.ring_head,
                                                 memory_order_acquire);
            uint64_t tail = atomic_load_explicit((_Atomic uint64_t *)&s->hdr.ring_tail,
                                                 memory_order_acquire);
            pending = (head != tail);
         }
      }
      atomic_store_explicit(&s->r_bell, false, memory_order_relaxed);
      atomic_store_explicit((_Atomic uint32_t *)&s->dp.helper_sleeping, 0u,
                            memory_order_release);
      pthread_mutex_unlock(&s->r_lock);
      if (timed_out) {
         pthread_mutex_lock(&s->k_lock);
         pthread_cond_signal(&s->k_cond);
         pthread_mutex_unlock(&s->k_lock);
         break;
      }
   }
   return NULL;
}

static void
test_dekker_3thread_stress(void)
{
   struct dekker_state *s = calloc(1, sizeof(*s));
   assert(s);
   s->dp.magic = KOSM_MAGIC;
   s->dp.helper_state = KOSM_HELPER_READY;
   s->hdr.state = KOSM_STATE_OK;
   s->target = 20000u;
   pthread_mutex_init(&s->r_lock, NULL);
   pthread_cond_init(&s->r_cond, NULL);
   pthread_mutex_init(&s->k_lock, NULL);
   pthread_cond_init(&s->k_cond, NULL);

   pthread_t t_ring, t_dec;
   assert(pthread_create(&t_ring, NULL, dekker_kosm_ring, s) == 0);
   assert(pthread_create(&t_dec, NULL, dekker_kvk_decode, s) == 0);

   for (uint64_t i = 1; i <= s->target; i++) {
      /* Periodically pause briefly so both reader threads enter sleep and
       * genuinely exercise the Dekker wakeup handshake. */
      if ((i & 2047u) == 0u ||
          (i == 1u &&
           (atomic_load_explicit(&s->k_sleeps, memory_order_relaxed) == 0u ||
            atomic_load_explicit(&s->r_sleeps, memory_order_relaxed) == 0u))) {
         uint64_t pause_deadline = test_now_ns() + 200000000ull;
         while ((atomic_load_explicit(&s->k_sleeps, memory_order_relaxed) == 0u ||
                 atomic_load_explicit(&s->r_sleeps, memory_order_relaxed) == 0u) &&
                test_now_ns() < pause_deadline) {
            test_sleep_us(200u);
         }
         test_sleep_us(200u);
      }

      atomic_store_explicit((_Atomic uint64_t *)&s->hdr.ring_head, i,
                            memory_order_release);
      atomic_thread_fence(memory_order_seq_cst);
      if (ks_should_ring_doorbell(&s->dp, &s->hdr, true)) {
         atomic_fetch_add_explicit(&s->bells, 1u, memory_order_relaxed);
         pthread_mutex_lock(&s->r_lock);
         atomic_store_explicit(&s->r_bell, true, memory_order_release);
         pthread_cond_signal(&s->r_cond);
         pthread_mutex_unlock(&s->r_lock);
      }
      uint64_t deadline = test_now_ns() + TEST_TIMEOUT_NS;
      while (atomic_load_explicit((_Atomic uint64_t *)&s->hdr.ring_tail,
                                  memory_order_acquire) < i) {
         if (atomic_load_explicit(&s->failed, memory_order_acquire) ||
             test_now_ns() >= deadline) {
            fprintf(stderr,
                    "FAIL dekker-3thread: producer timed out at i=%llu tail=%llu head=%llu vk_sleeping=%u helper_sleeping=%u\n",
                    (unsigned long long)i,
                    (unsigned long long)atomic_load_explicit(
                       (_Atomic uint64_t *)&s->hdr.ring_tail, memory_order_acquire),
                    (unsigned long long)atomic_load_explicit(
                       (_Atomic uint64_t *)&s->hdr.ring_head, memory_order_acquire),
                    atomic_load_explicit(
                       (_Atomic uint32_t *)&s->hdr.vk_sleeping, memory_order_acquire),
                    atomic_load_explicit(
                       (_Atomic uint32_t *)&s->dp.helper_sleeping, memory_order_acquire));
            atomic_store_explicit(&s->failed, true, memory_order_release);
            break;
         }
         test_cpu_relax();
      }
      if (atomic_load_explicit(&s->failed, memory_order_acquire))
         break;
   }

   atomic_store_explicit(&s->done, true, memory_order_release);
   pthread_mutex_lock(&s->k_lock);
   pthread_cond_signal(&s->k_cond);
   pthread_mutex_unlock(&s->k_lock);
   pthread_mutex_lock(&s->r_lock);
   pthread_cond_signal(&s->r_cond);
   pthread_mutex_unlock(&s->r_lock);

   pthread_join(t_dec, NULL);
   pthread_join(t_ring, NULL);
   uint64_t bells = atomic_load_explicit(&s->bells, memory_order_relaxed);
   uint64_t wakes = atomic_load_explicit(&s->wakes, memory_order_relaxed);
   uint64_t k_sleeps = atomic_load_explicit(&s->k_sleeps, memory_order_relaxed);
   uint64_t r_sleeps = atomic_load_explicit(&s->r_sleeps, memory_order_relaxed);
   assert(!atomic_load_explicit(&s->failed, memory_order_acquire));
   assert(s->hdr.ring_tail == s->target);
   assert(k_sleeps > 0u && r_sleeps > 0u && bells > 0u && wakes > 0u);
   printf("PASS dekker-3thread: %llu round-trips, k_sleeps=%llu, r_sleeps=%llu, bells=%llu, ring_wakes=%llu, 0 lost wakes\n",
          (unsigned long long)s->target,
          (unsigned long long)k_sleeps,
          (unsigned long long)r_sleeps,
          (unsigned long long)bells,
          (unsigned long long)wakes);
   pthread_cond_destroy(&s->k_cond);
   pthread_mutex_destroy(&s->k_lock);
   pthread_cond_destroy(&s->r_cond);
   pthread_mutex_destroy(&s->r_lock);
   free(s);
}

/* ------------------------------------------------------------------------
 * values_seq-before-serial sync reply wait stress test
 * ------------------------------------------------------------------------ */

struct val_wait_state {
   struct kosm_ctx_header hdr;
   struct kosm_value_slot slot;
   pthread_mutex_t lock;
   pthread_cond_t cond;
   uint32_t iters;
   _Atomic uint32_t req_serial;
   _Atomic uint64_t sleeps;
   _Atomic bool failed;
};

static void *
val_wait_host(void *arg)
{
   struct val_wait_state *s = arg;
   for (uint32_t i = 1; i <= s->iters; i++) {
      uint64_t deadline = test_now_ns() + TEST_TIMEOUT_NS;
      while (atomic_load_explicit(&s->req_serial, memory_order_acquire) < i) {
         if (atomic_load_explicit(&s->failed, memory_order_acquire) ||
             test_now_ns() >= deadline) {
            fprintf(stderr,
                    "FAIL values-seq-before-serial: host timed out waiting for req_serial=%u\n",
                    i);
            atomic_store_explicit(&s->failed, true, memory_order_release);
            pthread_mutex_lock(&s->lock);
            pthread_cond_signal(&s->cond);
            pthread_mutex_unlock(&s->lock);
            return NULL;
         }
         test_cpu_relax();
      }
      if (i == 1u || (i & 2047u) == 0u) {
         uint64_t pause_deadline = test_now_ns() + 200000000ull;
         while (atomic_load_explicit(&s->sleeps, memory_order_relaxed) == 0u &&
                !atomic_load_explicit(&s->failed, memory_order_acquire) &&
                test_now_ns() < pause_deadline) {
            test_sleep_us(200u);
         }
         test_sleep_us(200u);
      }
      s->slot.value = (uint64_t)i * 16ull;
      s->slot.status = i & 7u;
      atomic_store_explicit((_Atomic uint32_t *)&s->slot.serial, i,
                            memory_order_release);
      pthread_mutex_lock(&s->lock);
      atomic_fetch_add_explicit((_Atomic uint64_t *)&s->hdr.values_seq, 1u,
                                memory_order_release);
      pthread_cond_signal(&s->cond);
      pthread_mutex_unlock(&s->lock);
   }
   return NULL;
}

static void
test_values_seq_before_serial_stress(void)
{
   struct val_wait_state *s = calloc(1, sizeof(*s));
   assert(s);
   s->iters = 20000u;
   pthread_mutex_init(&s->lock, NULL);
   pthread_cond_init(&s->cond, NULL);

   pthread_t host;
   assert(pthread_create(&host, NULL, val_wait_host, s) == 0);

   for (uint32_t i = 1; i <= s->iters; i++) {
      atomic_store_explicit(&s->req_serial, i, memory_order_release);
      uint64_t deadline = test_now_ns() + TEST_TIMEOUT_NS;
      for (;;) {
         uint64_t seq = atomic_load_explicit((_Atomic uint64_t *)&s->hdr.values_seq,
                                             memory_order_acquire);
         if (atomic_load_explicit((_Atomic uint32_t *)&s->slot.serial,
                                  memory_order_acquire) == i)
            break;
         if (atomic_load_explicit(&s->failed, memory_order_acquire))
            break;
         pthread_mutex_lock(&s->lock);
         while (atomic_load_explicit((_Atomic uint64_t *)&s->hdr.values_seq,
                                     memory_order_acquire) == seq &&
                !atomic_load_explicit(&s->failed, memory_order_acquire)) {
            atomic_fetch_add_explicit(&s->sleeps, 1u, memory_order_relaxed);
            if (test_cond_wait_deadline(&s->cond, &s->lock, deadline) == ETIMEDOUT &&
                test_now_ns() >= deadline) {
               fprintf(stderr,
                       "FAIL values-seq-before-serial: waiter timed out at i=%u seq=%llu slot_serial=%u\n",
                       i, (unsigned long long)seq,
                       atomic_load_explicit((_Atomic uint32_t *)&s->slot.serial,
                                            memory_order_acquire));
               atomic_store_explicit(&s->failed, true, memory_order_release);
               break;
            }
         }
         pthread_mutex_unlock(&s->lock);
         if (atomic_load_explicit(&s->failed, memory_order_acquire))
            break;
      }
      if (atomic_load_explicit(&s->failed, memory_order_acquire))
         break;
      assert(s->slot.value == (uint64_t)i * 16ull);
      assert(s->slot.status == (i & 7u));
   }

   pthread_join(host, NULL);
   uint64_t sleeps = atomic_load_explicit(&s->sleeps, memory_order_relaxed);
   assert(!atomic_load_explicit(&s->failed, memory_order_acquire));
   assert(sleeps > 0u);
   printf("PASS values-seq-before-serial: %u sync completions, sleeps=%llu, 0 lost wakes\n",
          s->iters, (unsigned long long)sleeps);
   pthread_cond_destroy(&s->cond);
   pthread_mutex_destroy(&s->lock);
   free(s);
}

int
main(void)
{
   test_wire_layout_and_offsets();
   test_dekker_doorbell_matrix();
   test_liveness_and_layout_validation();
   test_ring_math_and_watermark();
   test_dekker_3thread_stress();
   test_values_seq_before_serial_stress();
   puts("vk_split_w4a_test: all checks passed");
   return 0;
}
