/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * RT v2 against a guest that means harm, or has no order. Part of
 * kosm_host_rt_tests.h.
 *   first    the first CREATE_AS2 and a DESTROY read while a commit that
 *            began before both is still encoded: it keeps its one table
 *   corrupt  instances of nonsense, some changed while the GPU reads them:
 *            only live bottom structures are ever taken
 *   storm    [SEED [SECONDS]] builds, copies, sizes and destroys on three
 *            queues, ordered on the GPU alone, under a budget that runs out;
 *            every context ends in the middle, by a close, a reopen or a bad
 *            record
 *   chaos    [SEED [SECONDS]] the same with no order whatever, on ids that
 *            come and go: nothing of it is given to the GPU, which could hang
 */

/* Pipeline pl of a function nobody had before: the helper knows those it
 * built by their contents. */
static void
hs_new_pipeline(uint32_t pl)
{
   char msl[128], name[16];
   snprintf(name, sizeof(name), "k%u_%u", pl, rt_ctx->open_serial);
   snprintf(msl, sizeof(msl), "kernel void %s(device uint *o [[buffer(0)]]) { o[0] = %u; }\n", name, pl);
   pipe_submit_msl(RT_CTX, (4u << 20) + pl * 256, pl + 100, pl + 200, name, msl);
   pipe_submit_compute(RT_CTX, pl, pl + 200);
   ctx_read(RT_CTX);
   WAIT("a slow pipeline handed over",
        atomic_load(&kh_obj_get(rt_ctx, pl, KH_COMPUTE_PIPELINE)->state) != KH_OBJ_PENDING);
}

static bool
hs_built(uint32_t pl)
{
   return kosm_host_pipeline_ready(kh_obj_get(rt_ctx, pl, KH_COMPUTE_PIPELINE)->pl);
}

static void
hs_dispatch(uint32_t pl)
{
   const struct kosm_s_table t = {KOSM_HDR(KOSM_OP_S_COMPUTE_TABLE, KOSM_WORDS(t), 0), 30};
   rt_put(&t, sizeof(t));
   const struct kosm_s_addr a = {KOSM_HDR(KOSM_OP_S_ADDR, KOSM_WORDS(a), 0), 30,
                                 kosm_u64_make(rt_gpu + RT_SIZES)};
   rt_put(&a, sizeof(a));
   rt_word(KOSM_OP_S_COMPUTE_PIPELINE, pl);
   const struct kosm_s_dispatch d = {KOSM_HDR(KOSM_OP_S_DISPATCH, KOSM_WORDS(d), 0), {1, 1, 1},
                                     {1, 1, 1}, 0};
   rt_put(&d, sizeof(d));
}

/* false: this Mac was too slow for it, once more then */
static bool
hs_first(uint32_t serial)
{
   rt_open(serial);
   const struct kosm_create_argument_table tb = {
      KOSM_HDR(KOSM_OP_CREATE_ARGUMENT_TABLE, KOSM_WORDS(tb), 0), 30, 31};
   rput(RT_CTX, &tb, sizeof(tb));
   uint64_t bottom[3], top[3];
   rt_triangle_at(0);
   struct kosm_as_geometry g;
   memcpy(&g, rt_ptr + RT_GEOMETRY, sizeof(g));
   rt_geometries(RT_GEOMETRY + 4096, &g, 1, true);
   if (rt_query(KOSM_AS2_BOTTOM, 0, 1, RT_GEOMETRY + 4096, bottom) ||
       rt_query(KOSM_AS2_TOP, 0, 1, 0, top) || atomic_load(&rt_ctx->as2))
      fail("rt-v2 first: no sizes, or structures already");
   /* each build takes 1.2 s, and one begins 0.7 s behind the other */
   kosm_host_pipeline_test_hold_ms = 1200;
   hs_new_pipeline(50);
   usleep(700000);
   hs_new_pipeline(51);

   rt_begin();
   rt_compute();
   hs_dispatch(50);
   const struct kosm_s_build_as2 below_it =
      rt_build_record(KOSM_AS2_BOTTOM, 100, 0, 0, 1, RT_GEOMETRY, bottom[1]);
   const struct kosm_s_build_as2 scene =
      rt_build_record(KOSM_AS2_TOP, 110, 0, 0, 1, RT_INSTANCES, top[1]);
   rt_put(&below_it, sizeof(below_it));
   rt_order();
   rt_put(&scene, sizeof(scene));
   hs_dispatch(51);
   rt_order();
   rt_put(&scene, sizeof(scene));
   rt_word(KOSM_OP_S_END_ENCODER, 0);
   rt_commit_as(0, KOSM_COMMIT_AS);
   ctx_read(RT_CTX);
   struct kh_queue *q = &rt_ctx->q[0];
   for (bool taken = false; !taken;) {
      pthread_mutex_lock(&q->lock);
      taken = !q->head;
      pthread_mutex_unlock(&q->lock);
   }
   usleep(20000);
   /* the encoder stands at it, and there is no as2 yet */
   const bool made = !hs_built(50) && !rt_create(100, bottom[0], 0) && !rt_create(110, top[0], 0);
   if (!made || hs_built(50)) {
      kosm_host_pipeline_test_hold_ms = 0;
      ctx_close_at(RT_CTX, serial);
      return false;
   }
   rt_instance(0, 0, rt_token(100));
   struct kh_as2_ctx *a = atomic_load(&rt_ctx->as2);
   for (bool table = false; !table && !hs_built(51);) {
      pthread_mutex_lock(&a->lock);
      table = a->q[0].table.page != NULL;
      pthread_mutex_unlock(&a->lock);
   }
   rt_destroy(100);
   pthread_mutex_lock(&a->lock);
   const struct kh_as2_queue *aq = &a->q[0];
   const bool kept = aq->encoding && aq->table.page && aq->table.stale;
   const bool in_time = !hs_built(51);
   pthread_mutex_unlock(&a->lock);
   if (in_time && !kept)
      fail("rt-v2 first: a commit's table ended while it was encoded");
   rt_wait("a commit that began before the first structure");
   kosm_host_pipeline_test_hold_ms = 0;
   ctx_consumed(RT_CTX);
   pthread_mutex_lock(&a->lock);
   const bool over = !aq->encoding && !aq->table.page;
   pthread_mutex_unlock(&a->lock);
   if (in_time && !over)
      fail("rt-v2 first: a stale table outlived its commit");
   if (rt_kept(110) != 1)
      fail("rt-v2 first: not the child of the scene");
   rt_destroy(110);
   rt_empty_close("the first structures");
   return in_time;
}

static void
rt_v2_first(void)
{
   uint32_t i = 1;
   while (!hs_first(i))
      if (++i > 5)
         fail("rt-v2 first: never in time");
   if (!sentinel_ok())
      fail("rt-v2 first: the sentinel is lost");
   puts("PASS rt-v2 first");
}

#define HS_INSTANCES 256u

static void
rt_v2_corrupt(void)
{
   enum { ROUNDS = 40, LIVE = 5 };     /* 100 to 104 live, 105 destroyed, 106 never built */
   uint64_t s = 0x6b6f736d;
   rt_open(1);
   rt_tracer();
   rt_begin();
   rt_compute();
   for (uint32_t i = 0; i < 6; i++)
      rt_bottom_of(100 + i, 0, 0);
   rt_done("bottom structures");
   if (rt_create(106, 4096, KOSM_AS2_BOTTOM))
      fail("rt-v2 corrupt: no room");
   const uint64_t gone = rt_token(105);
   ctx_consumed(RT_CTX);
   rt_destroy(105);
   uint64_t sizes[3], nonsense = 0, flipped = 0, hits = 0;
   if (rt_query(KOSM_AS2_TOP, 0, HS_INSTANCES, 0, sizes) || rt_create(110, sizes[0], KOSM_AS2_TOP))
      fail("rt-v2 corrupt: no scene");
   float at[HS_INSTANCES][2];
   for (uint32_t i = 0; i < HS_INSTANCES; i++) {
      at[i][0] = 10.0f * i;
      at[i][1] = 0;
   }
   for (uint32_t round = 0; round < ROUNDS; round++) {
      const bool flip = round & 1;     /* the first 16 change under the GPU */
      bool good[HS_INSTANCES];
      uint32_t took = 0, bad = 0;
      for (uint32_t i = 0; i < HS_INSTANCES; i++) {
         const uint32_t c = below(&s, LIVE);
         const uint64_t live = rt_token(100 + c);
         uint64_t token = live;
         switch (round < 2 ? below(&s, 11) : below(&s, 16)) {
         case 0: token = rnd(&s); break;
         case 1: token = live ^ 1ull << below(&s, 64); break;
         case 2: token = live & UINT32_MAX; break;
         case 3: token = live & ~(uint64_t)UINT32_MAX; break;
         case 4: token = live | 0xfffff; break; /* the last slot */
         case 5: token = gone; break;
         case 6: token = rt_token(106); break;
         case 7: token = rt_token(110); break;  /* itself */
         case 8: token = 0; break;
         case 9: token = KOSM_AS_INACTIVE; break;
         case 10: token = kh_obj_get(rt_ctx, 100 + c, KH_AS2)->gpu_resource_id; break;
         default: break;
         }
         good[i] = false;
         for (uint32_t k = 0; k < LIVE; k++)
            if (token == rt_token(100 + k)) {
               good[i] = true;
               took |= 1u << k;
            }
         bad += !good[i] && token != KOSM_AS_INACTIVE;
         rt_instance(i, 10.0f * i, token);
         struct kosm_as_instance *n = (struct kosm_as_instance *)(rt_ptr + RT_INSTANCES) + i;
         n->options = (uint32_t)rnd(&s) & ~15u; /* bits nobody knows */
         n->mask |= (uint32_t)rnd(&s);
         n->function_offset = 0;
         if (!good[i]) {               /* finite, but nothing one could mean */
            for (uint32_t k = 0; k < 12; k++)
               n->transform[k] = (float)(int32_t)rnd(&s);
            n->options = (uint32_t)rnd(&s);
         }
      }
      nonsense += bad;
      rt_begin();
      rt_compute();
      const struct kosm_s_build_as2 b =
         rt_build_record(KOSM_AS2_TOP, 110, 0, 0, HS_INSTANCES, RT_INSTANCES, sizes[1]);
      rt_put(&b, sizeof(b));
      rt_word(KOSM_OP_S_END_ENCODER, 0);
      rt_commit_as(round % 2, KOSM_COMMIT_AS);
      while (flip && !rt_all_done() && !ctx_dead(rt_ctx)) {
         _Atomic uint32_t *w = (_Atomic uint32_t *)(rt_ptr + RT_INSTANCES + below(&s, 16) * 72 + 64);
         const uint64_t t = below(&s, 2) ? rt_token(100 + below(&s, LIVE)) : rnd(&s);
         atomic_store_explicit(&w[0], (uint32_t)t, memory_order_relaxed);
         atomic_store_explicit(&w[1], (uint32_t)(t >> 32), memory_order_relaxed);
         flipped++;
      }
      rt_wait("a scene of nonsense");
      const uint32_t kept = rt_kept(110);
      if (kept > LIVE || (!flip && kept != (uint32_t)__builtin_popcount(took)))
         fail("rt-v2 corrupt: a scene keeps something else than it took");
      const struct rt_hit *h = rt_trace(0, 110, (const float (*)[2])at, HS_INSTANCES);
      for (uint32_t i = flip ? 16 : 0; i < HS_INSTANCES; i++) {
         rt_expect(h, i, good[i], i, 0, 0, "corrupt");
         hits += good[i];
      }
   }
   ctx_consumed(RT_CTX);
   for (uint32_t i = 100; i <= 110; i++)
      if (i < 105 || i == 106 || i == 110)
         rt_destroy(i);
   rt_wait("corrupt");
   WAIT("builds with nonsense counted", ld(&rt_ctx->hdr->refusals) >= ROUNDS / 2);
   rt_empty_close("every structure of nonsense");
   if (!sentinel_ok())
      fail("rt-v2 corrupt: the sentinel is lost");
   printf("PASS rt-v2 corrupt: %u scenes, %llu bad instances, %llu changed meanwhile, %llu hits\n", ROUNDS,
          (unsigned long long)nonsense, (unsigned long long)flipped, (unsigned long long)hits);
}

/* ids 100 to 115 bottom, 116 to 123 scenes */
#define HS_IDS    24u
#define HS_BOTTOM 16u
#define HS_FLAGS  (KOSM_AS2_ALLOW_UPDATE | KOSM_AS2_ALLOW_COMPACTION)

struct storm {
   uint64_t s, bottom[3], top[3];
   bool there[HS_IDS], built[HS_IDS];
   uint64_t commits, records, limits, destroys;
   bool chaos;
};

/* Whether the id may stand in a record: always in chaos, now and then. */
static bool
hs_any(struct storm *m, bool good)
{
   return good || (m->chaos && below(&m->s, 400) == 0);
}

static void
hs_create(struct storm *m, uint32_t i)
{
   const bool top = i >= HS_BOTTOM;
   /* up to 6 MiB more than it needs: 64 are soon used up */
   const uint64_t size = (top ? m->top[0] : m->bottom[0]) + below(&m->s, 6u << 20);
   const struct kosm_create_as2 r = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_AS2, KOSM_WORDS(r), 0), .id = 100 + i, .serial = ++rt_serial,
      .token_slot = RT_TOKEN(100 + i), .size = kosm_u64_make(size), .type = KOSM_AS2_GENERIC};
   rput(RT_CTX, &r, sizeof(r));
   m->built[i] = false;
   const struct kosm_value_slot *v = rt_value(100 + i);
   if (ctx_dead(rt_ctx))
      return;
   if (v->serial != r.serial || (v->status && v->status != KOSM_ERR_LIMIT))
      fail("rt-v2 storm: a create refused for something else than the budget");
   if (rt_ctx->as_bytes > H->rt.budget_bytes)
      fail("rt-v2 storm: more than the budget");
   m->there[i] = !v->status;
   if (v->status) {
      m->limits++;
      rt_destroy(100 + i);
   }
}

static void
hs_record(struct storm *m)
{
   uint64_t *s = &m->s;
   const uint32_t i = below(s, HS_IDS), from = below(s, HS_IDS);
   const bool top = i >= HS_BOTTOM;
   if (!m->there[i])
      hs_create(m, i);
   if (ctx_dead(rt_ctx) || !hs_any(m, m->there[i]))
      return;
   switch (below(s, 6)) {
   case 0: case 1: case 2: {
      const bool update = m->built[i] && below(s, 2);
      if (top)
         for (uint32_t k = 0; k < 8; k++) {
            const uint32_t c = below(s, HS_BOTTOM);
            rt_instance(i * 8 + k, 10.0f * k, below(s, 6) ? rt_value(RT_TOKEN(100 + c))->value : rnd(s));
         }
      const struct kosm_s_build_as2 b =
         rt_build_record(top ? KOSM_AS2_TOP : KOSM_AS2_BOTTOM, 100 + i, update ? 100 + i : 0, HS_FLAGS,
                         top ? 8 : 1, top ? RT_INSTANCES + i * 8 * 72 : RT_GEOMETRY + (i % 16) * 80,
                         (top ? m->top : m->bottom)[update ? 2 : 1]);
      rt_put(&b, sizeof(b));
      m->built[i] = true;
      break;
   }
   case 3: case 4: {
      if (from == i || (from >= HS_BOTTOM) != top || !hs_any(m, m->there[from] && m->built[from]))
         return;
      const struct kh_obj *a = kh_obj_get(rt_ctx, 100 + from, KH_AS2);
      const struct kh_obj *o = kh_obj_get(rt_ctx, 100 + i, KH_AS2);
      if (!hs_any(m, a && o && o->size >= a->size))
         return;
      rt_copy(100 + from, 100 + i, below(s, 2) ? KOSM_AS2_COMPACT : KOSM_AS2_CLONE);
      m->built[i] = true;
      break;
   }
   default:
      if (!hs_any(m, m->built[i]))
         return;
      rt_write_size(100 + i, RT_SIZES + i * 8);
   }
   m->records++;
   if (!m->chaos || below(s, 2))
      rt_order();
}

enum { HS_CLOSE, HS_BAD_RECORD, HS_BAD_STREAM, HS_REOPEN, HS_CALM, HS_ENDS };

static void
rt_v2_storm(uint64_t seed, double seconds, bool chaos)
{
   struct storm m = {.s = seed * 0x2545f4914f6cdd1dull, .chaos = chaos};
   const char *name = chaos ? "chaos" : "storm";
   uint32_t lives = 0, serial = 0, ends[HS_ENDS] = {0}, dead = 0;
   uint64_t slowest = 0;
   if (H->rt.budget_bytes != 64u << 20)
      fail("rt-v2 storm: not the budget of the environment");
   open_queues = 3;
   log_level = KOSM_HOST_LOG_ERROR - 1; /* refusals are what it is about */
   const uint64_t t0 = now_ns();
   for (; (now_ns() - t0) / 1e9 < seconds || lives < HS_ENDS; lives++) {
      rt_open(++serial);
      rt_event_make();
      memset(m.there, 0, sizeof(m.there));
      memset(m.built, 0, sizeof(m.built));
      for (uint32_t w = 0; w < 16; w++)
         rt_triangle_at(w);
      if (!lives) {
         struct kosm_as_geometry g;
         memcpy(&g, rt_ptr + RT_GEOMETRY, sizeof(g));
         rt_geometries(RT_GEOMETRY + 4096, &g, 1, true);
         if (rt_query(KOSM_AS2_BOTTOM, HS_FLAGS, 1, RT_GEOMETRY + 4096, m.bottom) ||
             rt_query(KOSM_AS2_TOP, HS_FLAGS, 8, 0, m.top))
            fail("rt-v2 storm: no sizes");
      }
      uint32_t queue = 0;
      for (uint32_t n = 4 + below(&m.s, 60); n && !ctx_dead(rt_ctx); n--) {
         const uint32_t next = below(&m.s, 3);
         if (!chaos)
            rt_then(queue, next);
         queue = next;
         rt_begin();
         rt_compute();
         for (uint32_t k = 1 + below(&m.s, 6); k; k--)
            hs_record(&m);
         rt_word(KOSM_OP_S_END_ENCODER, 0);
         rt_commit_as(queue, KOSM_COMMIT_AS);
         m.commits++;
         if (below(&m.s, 4) == 0)
            rt_nothing(below(&m.s, 3), below(&m.s, 2) ? KOSM_COMMIT_AS : 0);
         /* what a stream not yet encoded names may not go, but for harm */
         if (below(&m.s, 3) || ctx_dead(rt_ctx))
            continue;
         if (!chaos || below(&m.s, 16))
            ctx_consumed(RT_CTX);
         for (uint32_t k = below(&m.s, 5); k; k--) {
            const uint32_t i = below(&m.s, HS_IDS);
            if (!m.there[i] || ctx_dead(rt_ctx))
               continue;
            rt_destroy(100 + i);
            m.there[i] = m.built[i] = false;
            m.destroys++;
         }
      }
      dead += ctx_dead(rt_ctx);
      if (!chaos && ctx_dead(rt_ctx)) {
         fprintf(stderr, "rt-v2 storm: error %u, op 0x%x\n", rt_ctx->hdr->error, rt_ctx->hdr->error_op);
         fail("rt-v2 storm: refused with nothing wrong");
      }
      const uint32_t end = below(&m.s, HS_ENDS);
      ends[end]++;
      if (end == HS_BAD_RECORD) {
         const uint32_t bad = KOSM_HDR(0xff, 1, 0);
         rput(RT_CTX, &bad, sizeof(bad));
      } else if (end == HS_BAD_STREAM && !ctx_dead(rt_ctx)) {
         rt_begin();
         rt_compute();
         rt_copy(100, KOSM_ID_MAX, KOSM_AS2_CLONE);
         rt_commit_as(below(&m.s, 3), KOSM_COMMIT_AS);
         rt_nothing(below(&m.s, 3), KOSM_COMMIT_AS);
      } else if (end == HS_CALM && !ctx_dead(rt_ctx)) {
         /* and once in a while to the end: every byte comes back. In chaos
          * a stream may be refused only now. */
         WAIT("the end of a storm", ctx_dead(rt_ctx) || rt_all_done());
         if (chaos && ctx_dead(rt_ctx)) {
            dead++;
            ctx_close_at(RT_CTX, serial);
            continue;
         }
         rt_wait(name);
         ctx_consumed(RT_CTX);
         for (uint32_t i = 0; i < HS_IDS; i++)
            if (m.there[i])
               rt_destroy(100 + i);
         if (atomic_load(&rt_ctx->as2))
            rt_empty_close("every structure of a storm");
         else
            ctx_close_at(RT_CTX, serial);
         continue;
      }
      if (below(&m.s, 2))
         usleep(below(&m.s, 3000));
      const uint64_t c0 = now_ns();
      if (end == HS_REOPEN) {
         hc[RT_CTX].dirty = false;
         serial++;
         ctx_open_at(RT_CTX, RT_GPA + (512ull << 20), serial, 8u << 20);
      }
      ctx_close_at(RT_CTX, serial);
      const uint64_t took = now_ns() - c0;
      slowest = took > slowest ? took : slowest;
      if (!sentinel_ok())
         fail("rt-v2 storm: the sentinel is lost");
   }
   open_queues = 2;
   /* the limit of a close with work that stands is 2 s: none of this does */
   if (slowest > 1500000000ull)
      fail("rt-v2 storm: a close waited for more than the work there was");
   if (seconds >= 2 && (!m.limits || !m.destroys))
      fail("rt-v2 storm: the budget never ran out, or nothing was destroyed");
   printf("PASS rt-v2 %s: seed %llu, %u contexts (%u closed, %u by a bad record, %u by a bad stream, %u reopened, "
          "%u to the end; %u refused before), %llu commits, %llu records, %llu destroys, the budget full %llu "
          "times, slowest end %.1f ms\n", name, (unsigned long long)seed, lives, ends[HS_CLOSE],
          ends[HS_BAD_RECORD], ends[HS_BAD_STREAM], ends[HS_REOPEN], ends[HS_CALM], dead,
          (unsigned long long)m.commits, (unsigned long long)m.records, (unsigned long long)m.destroys,
          (unsigned long long)m.limits, slowest / 1e6);
}
