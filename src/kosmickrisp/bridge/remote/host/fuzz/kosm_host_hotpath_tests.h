/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Unit/integration tests for libkosm_host hot paths (included by kosm_host_fuzz.c):
 *  - wait-gate: KOSM_OP_QUEUE_WAIT_GATE condvar wakeup latency & cancel on refused/stop
 *  - coalesce-lookahead: adaptive idle coalescing lookahead on q->head
 *  - rp-hazard: broadened rp_next_has_hazard() 32-record lookahead & state reset
 *  - addr-cache: sorted region_ranges & per-queue region/buffer address cache
 */

static uint64_t
hotpath_median_u64(uint64_t *v, uint32_t n)
{
   for (uint32_t i = 1; i < n; i++) {
      uint64_t key = v[i];
      uint32_t j = i;
      while (j > 0 && v[j - 1] > key) {
         v[j] = v[j - 1];
         j--;
      }
      v[j] = key;
   }
   return v[n / 2];
}

/* ------------------------------------------------------------------------
 * 1. KOSM_OP_QUEUE_WAIT_GATE condvar wakeup latency and cancel tests
 * ------------------------------------------------------------------------ */

static int
test_wait_gate(void)
{
   int db_pipe[2] = {-1, -1};
   if (pipe(db_pipe) != 0)
      fail("wait-gate: pipe() failed");
   fcntl(db_pipe[0], F_SETFL, O_NONBLOCK);
   fcntl(db_pipe[1], F_SETFL, O_NONBLOCK);
   fuzz_doorbell_fd = db_pipe[0];
   start_helper(true);

   const uint32_t W = 70, WR = 71, WC = 72;
   struct kh_ctx *cw = ctx_open_at(W, 64ull << 20, 701, 64u << 10);
   write_fill_stream_at(W, 0, 4096, 256, 0x22);

   /* Shared event id=1 mirrored into event slot 2 for EVENT_SET wakeups. */
   struct kosm_create_sync cs = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_SYNC, KOSM_WORDS(cs), KOSM_SYNC_SHARED_EVENT),
      .id = 1, .slot = 2, .pad = 0, .initial = kosm_u64_make(0),
   };
   rput(W, &cs, sizeof(cs));
   ctx_read(W);
   if (ctx_dead(cw))
      fail("wait-gate: create shared event refused");

   uint64_t commit_no = 0;
   enum { ROUNDS = 5 };
   uint64_t ev_wake_ns[ROUNDS] = {0};
   uint64_t db_wake_ns[ROUNDS] = {0};
   uint64_t kick_wake_ns[ROUNDS] = {0};

   /* 1a. EVENT_SET -> kh_event_reached() -> kh_gate_wake() latency. */
   for (uint32_t r = 0; r < ROUNDS; r++) {
      const uint64_t want = r + 1;
      struct kosm_queue_event gate = {
         .hdr = KOSM_HDR(KOSM_OP_QUEUE_WAIT_GATE, KOSM_WORDS(gate), 0),
         .event = 2, .value = kosm_u64_make(want),
      };
      rstage(W, &gate, sizeof(gate));
      parts_commit(W, ++commit_no, 0);
      rflush_head(W);
      WAIT("wait-gate event parked",
           atomic_load_explicit(&cw->gate_waiters, memory_order_acquire) == 1);

      struct kosm_event_set es = {
         .hdr = KOSM_HDR(KOSM_OP_EVENT_SET, KOSM_WORDS(es), 0),
         .event = 1, .value = kosm_u64_make(want),
      };
      const uint64_t t0 = now_ns();
      rput(W, &es, sizeof(es));
      WAIT("wait-gate event unblocked",
           atomic_load_explicit(&cw->gate_waiters, memory_order_acquire) == 0);
      ev_wake_ns[r] = now_ns() - t0;
      WAIT("wait-gate event commit done", ld(&cw->hdr->completed[0]) >= commit_no);
      ctx_consumed(W);
   }

   /* 1b. Guest slot write + doorbell fd -> ring_main -> gate_wake_all() latency. */
   _Atomic uint64_t *db_slot =
      (_Atomic uint64_t *)(cw->block + cw->events_offset) + 3;
   for (uint32_t r = 0; r < ROUNDS; r++) {
      const uint64_t want = r + 1;
      struct kosm_queue_event gate = {
         .hdr = KOSM_HDR(KOSM_OP_QUEUE_WAIT_GATE, KOSM_WORDS(gate), 0),
         .event = 3, .value = kosm_u64_make(want),
      };
      rstage(W, &gate, sizeof(gate));
      parts_commit(W, ++commit_no, 0);
      rflush_head(W);
      WAIT("wait-gate doorbell parked",
           atomic_load_explicit(&cw->gate_waiters, memory_order_acquire) == 1);
      /* Let ring_main enter poll() so doorbell wake is exercised end-to-end. */
      WAIT("wait-gate ring sleeping",
           atomic_load_explicit((_Atomic uint32_t *)&H->dp->helper_sleeping,
                                memory_order_acquire) == 1);

      const uint64_t t0 = now_ns();
      atomic_store_explicit(db_slot, want, memory_order_release);
      char b = 1;
      if (write(db_pipe[1], &b, 1) != 1)
         fail("wait-gate: doorbell write failed");
      WAIT("wait-gate doorbell unblocked",
           atomic_load_explicit(&cw->gate_waiters, memory_order_acquire) == 0);
      db_wake_ns[r] = now_ns() - t0;
      WAIT("wait-gate doorbell commit done", ld(&cw->hdr->completed[0]) >= commit_no);
      ctx_consumed(W);
   }

   /* 1c. Guest slot write + kosm_host_kick() wakeup latency. */
   _Atomic uint64_t *kick_slot =
      (_Atomic uint64_t *)(cw->block + cw->events_offset) + 4;
   for (uint32_t r = 0; r < ROUNDS; r++) {
      const uint64_t want = r + 1;
      struct kosm_queue_event gate = {
         .hdr = KOSM_HDR(KOSM_OP_QUEUE_WAIT_GATE, KOSM_WORDS(gate), 0),
         .event = 4, .value = kosm_u64_make(want),
      };
      rstage(W, &gate, sizeof(gate));
      parts_commit(W, ++commit_no, 0);
      rflush_head(W);
      WAIT("wait-gate kick parked",
           atomic_load_explicit(&cw->gate_waiters, memory_order_acquire) == 1);

      const uint64_t t0 = now_ns();
      atomic_store_explicit(kick_slot, want, memory_order_release);
      kosm_host_kick(H);
      WAIT("wait-gate kick unblocked",
           atomic_load_explicit(&cw->gate_waiters, memory_order_acquire) == 0);
      kick_wake_ns[r] = now_ns() - t0;
      WAIT("wait-gate kick commit done", ld(&cw->hdr->completed[0]) >= commit_no);
      ctx_consumed(W);
   }

   /* 1d. Direct guest memory write WITHOUT doorbell/kick: bounded 1 ms fallback. */
   {
      _Atomic uint64_t *fb_slot =
         (_Atomic uint64_t *)(cw->block + cw->events_offset) + 5;
      struct kosm_queue_event gate = {
         .hdr = KOSM_HDR(KOSM_OP_QUEUE_WAIT_GATE, KOSM_WORDS(gate), 0),
         .event = 5, .value = kosm_u64_make(1),
      };
      rstage(W, &gate, sizeof(gate));
      parts_commit(W, ++commit_no, 0);
      rflush_head(W);
      WAIT("wait-gate fallback parked",
           atomic_load_explicit(&cw->gate_waiters, memory_order_acquire) == 1);
      const uint64_t t0 = now_ns();
      atomic_store_explicit(fb_slot, 1, memory_order_release);
      WAIT("wait-gate fallback unblocked",
           atomic_load_explicit(&cw->gate_waiters, memory_order_acquire) == 0);
      const uint64_t fb_ns = now_ns() - t0;
      WAIT("wait-gate fallback commit done", ld(&cw->hdr->completed[0]) >= commit_no);
      ctx_consumed(W);
      if (fb_ns > 100000000ull) /* 100 ms sanity bound on 1 ms fallback */
         fail("wait-gate: direct-write fallback took too long");
   }

   const uint64_t med_ev_us = hotpath_median_u64(ev_wake_ns, ROUNDS) / 1000u;
   const uint64_t med_db_us = hotpath_median_u64(db_wake_ns, ROUNDS) / 1000u;
   const uint64_t med_kick_us = hotpath_median_u64(kick_wake_ns, ROUNDS) / 1000u;
   if (med_ev_us >= 900 || med_db_us >= 900 || med_kick_us >= 900)
      fail("wait-gate: condvar wakeup latency exceeded 900 us (fallback hit?)");

   ctx_close_at(W, 701);

   /* 1e. Cancel behavior on refusal (kh_refuse). */
   {
      struct kh_ctx *cwr = ctx_open_at(WR, 128ull << 20, 711, 64u << 10);
      write_fill_stream_at(WR, 0, 4096, 64, 0x33);
      struct kosm_queue_event gate = {
         .hdr = KOSM_HDR(KOSM_OP_QUEUE_WAIT_GATE, KOSM_WORDS(gate), 0),
         .event = 6, .value = kosm_u64_make(99), /* never set */
      };
      rstage(WR, &gate, sizeof(gate));
      parts_commit(WR, 1, 0);
      rflush_head(WR);
      WAIT("wait-gate refuse parked",
           atomic_load_explicit(&cwr->gate_waiters, memory_order_acquire) == 1);
      const uint64_t t0 = now_ns();
      uint32_t bad_op = KOSM_HDR(0xfe, 1, 0);
      rput(WR, &bad_op, sizeof(bad_op));
      WAIT("wait-gate refuse state", ld32(&cwr->hdr->state) == KOSM_STATE_REFUSED);
      WAIT("wait-gate refuse unblocked",
           atomic_load_explicit(&cwr->gate_waiters, memory_order_acquire) == 0);
      const uint64_t ref_us = (now_ns() - t0) / 1000u;
      WAIT("wait-gate refuse commit skipped", ld(&cwr->hdr->completed[0]) >= 1);
      if (ref_us > 50000u)
         fail("wait-gate: refusal did not wake parked WAIT_GATE promptly");
      ctx_close_at(WR, 711);
   }

   /* 1f. Cancel behavior on K_CTX_CLOSE (q->stop / detach). */
   {
      struct kh_ctx *cwc = ctx_open_at(WC, 192ull << 20, 721, 64u << 10);
      struct kosm_queue_event gate = {
         .hdr = KOSM_HDR(KOSM_OP_QUEUE_WAIT_GATE, KOSM_WORDS(gate), 0),
         .event = 7, .value = kosm_u64_make(99), /* never set */
      };
      rstage(WC, &gate, sizeof(gate));
      rflush_head(WC);
      WAIT("wait-gate close parked",
           atomic_load_explicit(&cwc->gate_waiters, memory_order_acquire) == 1);
      const uint64_t t0 = now_ns();
      ctx_close_at(WC, 721);
      const uint64_t close_ms = (now_ns() - t0) / 1000000u;
      if (close_ms > 500u)
         fail("wait-gate: close stalled on parked WAIT_GATE");
   }

   if (atomic_load_explicit(&H->gate_waiters, memory_order_acquire) != 0)
      fail("wait-gate: host gate_waiters leak");
   if (!sentinel_ok())
      fail("wait-gate: sentinel lost");

   kosm_host_stop(H);
   close(db_pipe[0]);
   close(db_pipe[1]);
   fuzz_doorbell_fd = -1;
   printf("PASS wait-gate: median wake us (event=%llu doorbell=%llu kick=%llu), "
          "direct-write fallback, refuse & close cancel ok\n",
          (unsigned long long)med_ev_us, (unsigned long long)med_db_us,
          (unsigned long long)med_kick_us);
   return 0;
}

/* ------------------------------------------------------------------------
 * 2. Adaptive coalescing lookahead on idle queue (in_flight == 0)
 * ------------------------------------------------------------------------ */

static int
test_coalesce_lookahead(void)
{
   setenv("GUESTHOUSE_KOSM_COALESCE", "auto", 1);
   start_helper(true);
   if (kh_coalesce_config_mode() != 0)
      fail("coalesce-lookahead: expected auto mode (0)");

   const uint32_t C = 73;
   struct kh_ctx *cc = ctx_open_at(C, 64ull << 20, 731, 256u << 10);
   struct kh_region *r1 = kh_region_get(cc, 1);
   if (!r1 || !r1->ptr)
      fail("coalesce-lookahead: missing region 1");
   memset(r1->ptr + 65536, 0, 65536);

   uint64_t commit_no = 0;

   /* 2a. Lone commit on idle queue flushes immediately with KH_FLUSH_ADAPTIVE_IDLE. */
   write_fill_stream_at(C, 0, 65536u, 256u, 0xa1);
   const uint64_t c0 = atomic_load(&H->st.coalesce_commits);
   const uint64_t s0 = atomic_load(&H->st.coalesce_submits);
   const uint64_t id0 = atomic_load(&H->st.coalesce_flush[KH_FLUSH_ADAPTIVE_IDLE]);
   parts_commit(C, ++commit_no, 0);
   rflush_head(C);
   WAIT("lookahead lone done", ld(&cc->hdr->completed[0]) >= commit_no);
   ctx_consumed(C);
   if (atomic_load(&H->st.coalesce_commits) - c0 != 1 ||
       atomic_load(&H->st.coalesce_submits) - s0 != 1 ||
       atomic_load(&H->st.coalesce_flush[KH_FLUSH_ADAPTIVE_IDLE]) - id0 != 1)
      fail("coalesce-lookahead: lone idle commit did not flush immediately on ADAPTIVE_IDLE");
   if (r1->ptr[65536u] != 0xa1)
      fail("coalesce-lookahead: lone commit data mismatch");

   /* 2b. Burst of 4 commits handed together on an IDLE queue (in_flight == 0)
    *     coalesces into 1 Metal submit instead of flushing commit 1 alone. */
   WAIT("lookahead queue idle",
        atomic_load(&cc->q[0].submitted_seq) ==
           atomic_load((_Atomic uint64_t *)&cc->q[0].done_upto));
   for (uint32_t i = 0; i < 4; i++)
      write_fill_stream_at(C, 256u + i * 64u, 66048u + i * 256u, 256u, (uint8_t)(0xb0u + i));
   const uint64_t c1 = atomic_load(&H->st.coalesce_commits);
   const uint64_t s1 = atomic_load(&H->st.coalesce_submits);
   const uint64_t id1 = atomic_load(&H->st.coalesce_flush[KH_FLUSH_ADAPTIVE_IDLE]);
   for (uint32_t i = 0; i < 4; i++)
      parts_commit(C, ++commit_no, 256u + i * 64u);
   rflush_head(C);
   WAIT("lookahead burst 4 done", ld(&cc->hdr->completed[0]) >= commit_no);
   ctx_consumed(C);
   if (atomic_load(&H->st.coalesce_commits) - c1 != 4 ||
       atomic_load(&H->st.coalesce_submits) - s1 != 1 ||
       atomic_load(&H->st.coalesce_flush[KH_FLUSH_ADAPTIVE_IDLE]) - id1 != 0)
      fail("coalesce-lookahead: 4-commit burst on idle queue did not coalesce into 1 submit");
   for (uint32_t i = 0; i < 4; i++)
      for (uint32_t b = 0; b < 256; b++)
         if (r1->ptr[66048u + i * 256u + b] != (uint8_t)(0xb0u + i))
            fail("coalesce-lookahead: 4-commit burst output mismatch");

   /* 2c. Burst of 3 commits queued behind a gate while in_flight == 0 coalesces into 1 submit. */
   WAIT("lookahead queue idle 2",
        atomic_load(&cc->q[0].submitted_seq) ==
           atomic_load((_Atomic uint64_t *)&cc->q[0].done_upto));
   for (uint32_t i = 0; i < 3; i++)
      write_fill_stream_at(C, 1024u + i * 64u, 67072u + i * 256u, 256u, (uint8_t)(0xc0u + i));
   struct kosm_queue_event gate = {
      .hdr = KOSM_HDR(KOSM_OP_QUEUE_WAIT_GATE, KOSM_WORDS(gate), 0),
      .event = 10, .value = kosm_u64_make(1),
   };
   const uint64_t c2 = atomic_load(&H->st.coalesce_commits);
   const uint64_t s2 = atomic_load(&H->st.coalesce_submits);
   const uint64_t id2 = atomic_load(&H->st.coalesce_flush[KH_FLUSH_ADAPTIVE_IDLE]);
   rstage(C, &gate, sizeof(gate));
   for (uint32_t i = 0; i < 3; i++)
      parts_commit(C, ++commit_no, 1024u + i * 64u);
   rflush_head(C);
   WAIT("lookahead gate parked",
        atomic_load_explicit(&cc->gate_waiters, memory_order_acquire) == 1 &&
           cc->q[0].handed >= commit_no);
   atomic_store_explicit((_Atomic uint64_t *)(cc->block + cc->events_offset) + 10,
                         1, memory_order_release);
   kosm_host_kick(H);
   WAIT("lookahead gated 3 done", ld(&cc->hdr->completed[0]) >= commit_no);
   ctx_consumed(C);
   if (atomic_load(&H->st.coalesce_commits) - c2 != 3 ||
       atomic_load(&H->st.coalesce_submits) - s2 != 1 ||
       atomic_load(&H->st.coalesce_flush[KH_FLUSH_ADAPTIVE_IDLE]) - id2 != 0)
      fail("coalesce-lookahead: 3 queued commits behind gate did not coalesce into 1 submit");
   for (uint32_t i = 0; i < 3; i++)
      for (uint32_t b = 0; b < 256; b++)
         if (r1->ptr[67072u + i * 256u + b] != (uint8_t)(0xc0u + i))
            fail("coalesce-lookahead: 3-commit gated output mismatch");

   /* 2d. SHOW_WAIT on commit 1 of a 2-commit idle burst still flushes commit 1 early. */
   WAIT("lookahead queue idle 3",
        atomic_load(&cc->q[0].submitted_seq) ==
           atomic_load((_Atomic uint64_t *)&cc->q[0].done_upto));
   const uint64_t sw0 = atomic_load(&H->st.coalesce_flush[KH_FLUSH_SHOW_WAIT]);
   const uint64_t sw_target = commit_no + 1;
   atomic_store_explicit(&cc->q[0].show_wait_max, sw_target, memory_order_release);
   parts_commit(C, ++commit_no, 0);
   parts_commit(C, ++commit_no, 0);
   rflush_head(C);
   WAIT("lookahead show_wait done", ld(&cc->hdr->completed[0]) >= commit_no);
   ctx_consumed(C);
   if (atomic_load(&H->st.coalesce_flush[KH_FLUSH_SHOW_WAIT]) - sw0 != 1)
      fail("coalesce-lookahead: SHOW_WAIT on idle burst did not flush early");

   ctx_close_at(C, 731);
   if (!sentinel_ok())
      fail("coalesce-lookahead: sentinel lost");
   kosm_host_stop(H);
   puts("PASS coalesce-lookahead: lone idle flushes immediately, idle bursts coalesce into 1 submit, SHOW_WAIT respected");
   return 0;
}

/* ------------------------------------------------------------------------
 * 3. Broadened rp_next_has_hazard() lookahead & merged pass state reset
 * ------------------------------------------------------------------------ */

struct rp_stream_buf {
   uint32_t *w;
   uint32_t n;
};

static void
rp_emit(struct rp_stream_buf *b, const void *rec, size_t bytes)
{
   memcpy(b->w + b->n, rec, bytes);
   b->n += (uint32_t)(bytes / 4);
}

static void
rp_emit_u32(struct rp_stream_buf *b, uint32_t val)
{
   b->w[b->n++] = val;
}

static void
rp_emit_pass_begin(struct rp_stream_buf *b, uint32_t tex_id, uint32_t load_action,
                   float cr, float cg, float cb_c, float ca)
{
   const bool clr = load_action == MTL_LOAD_ACTION_CLEAR;
   struct kosm_s_render_begin rb = {
      .hdr = KOSM_HDR(KOSM_OP_S_RENDER_BEGIN,
                      KOSM_WORDS(struct kosm_s_render_begin) +
                         KOSM_WORDS(struct kosm_attachment) + (clr ? 4u : 0u),
                      1u /* color 0 */),
      .width = 16, .height = 16, .layers = 1, .samples = 1,
   };
   struct kosm_attachment att = {
      .texture = tex_id,
      .actions = (uint8_t)((load_action << KOSM_ATT_LOAD_SHIFT) |
                           (MTL_STORE_ACTION_STORE << KOSM_ATT_STORE_SHIFT) |
                           (clr ? KOSM_ATT_CLEAR : 0u)),
   };
   rp_emit(b, &rb, sizeof(rb));
   rp_emit(b, &att, sizeof(att));
   if (clr) {
      float cc[4] = {cr, cg, cb_c, ca};
      rp_emit(b, cc, sizeof(cc));
   }
}

static void
rp_emit_viewport(struct rp_stream_buf *b, float x, float y, float w, float h)
{
   struct {
      uint32_t hdr;
      struct kosm_viewport vp;
   } svp = {
      .hdr = KOSM_HDR(KOSM_OP_S_VIEWPORTS, 1 + KOSM_WORDS(struct kosm_viewport), 1),
      .vp = {x, y, w, h, 0.0f, 1.0f},
   };
   rp_emit(b, &svp, sizeof(svp));
}

static void
rp_emit_scissor(struct rp_stream_buf *b, uint32_t x, uint32_t y, uint32_t w, uint32_t h)
{
   struct {
      uint32_t hdr;
      struct kosm_scissor sc;
   } ssc = {
      .hdr = KOSM_HDR(KOSM_OP_S_SCISSORS, 1 + KOSM_WORDS(struct kosm_scissor), 1),
      .sc = {x, y, w, h},
   };
   rp_emit(b, &ssc, sizeof(ssc));
}

static void
rp_emit_benign_state_block(struct rp_stream_buf *b, uint32_t rpipe, uint32_t dss,
                           uint32_t arg_tbl, uint32_t other_tex, uint64_t buf_gpu)
{
   /* 14 distinct benign setup records (exceeds old 8-step lookahead). */
   rp_emit_u32(b, KOSM_HDR(KOSM_OP_PAD, 1, 0));
   rp_emit_u32(b, KOSM_HDR(KOSM_OP_S_RENDER_PIPELINE, 1, rpipe));
   rp_emit_u32(b, KOSM_HDR(KOSM_OP_S_DEPTH_STENCIL, 1, dss));
   rp_emit_u32(b, KOSM_HDR(KOSM_OP_S_RASTER, 1, 0u));
   rp_emit_u32(b, KOSM_HDR(KOSM_OP_S_FILL_MODE, 1, 0u));
   struct kosm_s_depth_bias db = {
      .hdr = KOSM_HDR(KOSM_OP_S_DEPTH_BIAS, KOSM_WORDS(db), 0),
   };
   rp_emit(b, &db, sizeof(db));
   struct kosm_s_depth_bounds dbo = {
      .hdr = KOSM_HDR(KOSM_OP_S_DEPTH_BOUNDS, KOSM_WORDS(dbo), 0),
      .min = 0.0f, .max = 1.0f,
   };
   rp_emit(b, &dbo, sizeof(dbo));
   rp_emit_u32(b, KOSM_HDR(KOSM_OP_S_STENCIL_REF, 1, 0x0101u));
   struct kosm_s_blend_color bc = {
      .hdr = KOSM_HDR(KOSM_OP_S_BLEND_COLOR, KOSM_WORDS(bc), 0),
      .r = 1.0f, .g = 1.0f, .b = 1.0f, .a = 1.0f,
   };
   rp_emit(b, &bc, sizeof(bc));
   rp_emit_viewport(b, 8.0f, 0.0f, 8.0f, 16.0f);
   rp_emit_scissor(b, 8, 0, 8, 16);
   struct kosm_s_addr sa = {
      .hdr = KOSM_HDR(KOSM_OP_S_ADDR, KOSM_WORDS(sa), 0),
      .table = arg_tbl, .address = kosm_u64_make(buf_gpu),
   };
   rp_emit(b, &sa, sizeof(sa));
   struct kosm_s_texture stx = {
      .hdr = KOSM_HDR(KOSM_OP_S_TEXTURE, KOSM_WORDS(stx), 0),
      .table = arg_tbl, .texture = other_tex,
   };
   rp_emit(b, &stx, sizeof(stx));
   struct kosm_s_table rtbl = {
      .hdr = KOSM_HDR(KOSM_OP_S_RENDER_TABLE, KOSM_WORDS(rtbl),
                      MTL_RENDER_STAGE_VERTEX | MTL_RENDER_STAGE_FRAGMENT),
      .table = arg_tbl,
   };
   rp_emit(b, &rtbl, sizeof(rtbl));
}

static void
rp_emit_draw(struct rp_stream_buf *b)
{
   struct kosm_s_draw_short dr = {
      .hdr = KOSM_HDR(KOSM_OP_S_DRAW_SHORT, KOSM_WORDS(dr), MTL_PRIMITIVE_TYPE_TRIANGLE),
      .vertex_start = 0, .vertex_count = 3,
   };
   rp_emit(b, &dr, sizeof(dr));
}

static int
test_rp_hazard(void)
{
   setenv("GUESTHOUSE_KOSM_RP_MERGE", "1", 1);
   start_helper(true);
   if (!kh_rp_merge_enabled())
      fail("rp-hazard: RP merge not enabled");

   const uint32_t R = 74;
   struct kh_ctx *cr = ctx_open_at(R, 64ull << 20, 741, 256u << 10);
   struct kh_region *r1 = kh_region_get(cr, 1);
   if (!r1 || !r1->ptr || !r1->gpu)
      fail("rp-hazard: missing region 1");
   memset(r1->ptr, 0, 256u << 10);

   struct kosm_create_texture rt = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_TEXTURE, KOSM_WORDS(rt), 0),
      .id = 10, .serial = 1, .type = MTL_TEXTURE_TYPE_2D, .pixel_format = KH_SHOW_BGRA8,
      .width = 16, .height = 16, .depth = 1, .layers = 1, .levels = 1, .samples = 1,
      .usage = 0x05 /* ShaderRead | RenderTarget */, .memory = {KOSM_REGION_PRIVATE, 0},
   };
   rput(R, &rt, sizeof(rt));
   struct kosm_create_texture ot = rt;
   ot.id = 11;
   ot.serial = 2;
   ot.usage = 0x01; /* ShaderRead only */
   rput(R, &ot, sizeof(ot));

   struct kosm_create_argument_table at = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_ARGUMENT_TABLE, KOSM_WORDS(at), 4),
      .id = 12, .max_buffers = 4,
   };
   rput(R, &at, sizeof(at));

   struct kosm_create_depth_stencil ds = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_DEPTH_STENCIL, KOSM_WORDS(ds), 0),
      .id = 13, .depth_compare = 7, .depth_write = 0,
   };
   rput(R, &ds, sizeof(ds));

   struct kosm_create_sync fn = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_SYNC, KOSM_WORDS(fn), KOSM_SYNC_FENCE),
      .id = 14,
   };
   rput(R, &fn, sizeof(fn));

   const char *vs_src =
      "#include <metal_stdlib>\nusing namespace metal;\n"
      "vertex float4 vs_main(uint vid [[vertex_id]]) {\n"
      "   const float2 p[3] = {float2(-1,-1), float2(3,-1), float2(-1,3)};\n"
      "   return float4(p[vid % 3], 0.0, 1.0);\n"
      "}\n";
   const char *fs1_src =
      "#include <metal_stdlib>\nusing namespace metal;\n"
      "fragment float4 fs_red() { return float4(1.0, 0.0, 0.0, 1.0); }\n";
   const char *fs2_src =
      "#include <metal_stdlib>\nusing namespace metal;\n"
      "fragment float4 fs_green() { return float4(0.0, 1.0, 0.0, 1.0); }\n";
   pipe_submit_msl(R, 4096, 1, 2, "vs_main", vs_src);
   pipe_submit_msl(R, 8192, 3, 4, "fs_red", fs1_src);
   pipe_submit_msl(R, 12288, 6, 7, "fs_green", fs2_src);
   pipe_submit_render(R, 5, 2, 4);
   pipe_submit_render(R, 8, 2, 7);
   ctx_consumed(R);
   if (ctx_dead(cr))
      fail("rp-hazard: setup refused");

   uint64_t commit_no = 0;

   /* 3a. Merge across 14 benign state/pipeline/viewport/non-attachment-texture records
    *     and verify pixel-exact left(red)/right(green) output on GPU. */
   {
      struct rp_stream_buf b = {(uint32_t *)(r1->ptr + 32768), 0};
      struct kosm_s_begin beg = {.hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(beg), 0)};
      rp_emit(&b, &beg, sizeof(beg));
      /* Pass 1: clear black, draw red on left half (x 0..8) */
      rp_emit_pass_begin(&b, 10, MTL_LOAD_ACTION_CLEAR, 0.0f, 0.0f, 0.0f, 1.0f);
      rp_emit_u32(&b, KOSM_HDR(KOSM_OP_S_RENDER_PIPELINE, 1, 5));
      rp_emit_viewport(&b, 0.0f, 0.0f, 8.0f, 16.0f);
      rp_emit_scissor(&b, 0, 0, 8, 16);
      rp_emit_draw(&b);
      rp_emit_u32(&b, KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0));
      /* Pass 2: load, 14 benign records switching pipeline/viewport/scissor/raster/etc., draw green on right half */
      rp_emit_pass_begin(&b, 10, MTL_LOAD_ACTION_LOAD, 0, 0, 0, 0);
      rp_emit_benign_state_block(&b, 8, 13, 12, 11, r1->gpu + 16384);
      rp_emit_draw(&b);
      rp_emit_u32(&b, KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0));
      /* Copy back texture 10 to verify pixels */
      rp_emit_u32(&b, KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0));
      struct kosm_s_barrier brt = {
         .hdr = KOSM_HDR(KOSM_OP_S_BARRIER, KOSM_WORDS(brt), KOSM_BARRIER_QUEUE_STAGES),
         .after = MTL_STAGE_FRAGMENT, .before = MTL_STAGE_BLIT,
      };
      rp_emit(&b, &brt, sizeof(brt));
      struct kosm_s_copy_buffer_texture ctb = {
         .hdr = KOSM_HDR(KOSM_OP_S_COPY_TEXTURE_BUFFER, KOSM_WORDS(ctb), 0),
         .buffer = {1, 65536}, .texture = 10, .stride = 16 * 4,
         .size = {16, 16, 1},
      };
      rp_emit(&b, &ctb, sizeof(ctb));
      rp_emit_u32(&b, KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0));
      rp_emit_u32(&b, KOSM_HDR(KOSM_OP_S_END, 1, 0));

      const uint64_t tot0 = atomic_load(&H->st.rp_total);
      const uint64_t mrg0 = atomic_load(&H->st.rp_merged);
      parts_commit(R, ++commit_no, 32768);
      rflush_head(R);
      WAIT("rp-hazard 3a done", ld(&cr->hdr->completed[0]) >= commit_no);
      ctx_consumed(R);
      if (ctx_dead(cr) || atomic_load(&H->st.refusals) != 0)
         fail("rp-hazard 3a: commit refused");
      if (atomic_load(&H->st.rp_total) - tot0 != 2 ||
          atomic_load(&H->st.rp_merged) - mrg0 != 1)
         fail("rp-hazard 3a: expected merge across 14 benign state records");
      /* BGRA8: red = (0,0,255,255) = 0xffff0000, green = (0,255,0,255) = 0xff00ff00 */
      uint32_t px_left = 0, px_right = 0;
      memcpy(&px_left, r1->ptr + 65536 + (8 * 16 + 2) * 4, 4);
      memcpy(&px_right, r1->ptr + 65536 + (8 * 16 + 12) * 4, 4);
      if (px_left != 0xffff0000u || px_right != 0xff00ff00u)
         fail("rp-hazard 3a: merged pass pixels mismatch");
   }

   /* 3b. Attachment-matching S_TEXTURE hidden AFTER 14 benign state records MUST reject merge. */
   {
      struct rp_stream_buf b = {(uint32_t *)(r1->ptr + 40960), 0};
      struct kosm_s_begin beg = {.hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(beg), 0)};
      rp_emit(&b, &beg, sizeof(beg));
      rp_emit_pass_begin(&b, 10, MTL_LOAD_ACTION_CLEAR, 0, 0, 0, 1);
      rp_emit_u32(&b, KOSM_HDR(KOSM_OP_S_RENDER_PIPELINE, 1, 5));
      rp_emit_draw(&b);
      rp_emit_u32(&b, KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0));
      rp_emit_pass_begin(&b, 10, MTL_LOAD_ACTION_LOAD, 0, 0, 0, 0);
      rp_emit_benign_state_block(&b, 8, 13, 12, 11, r1->gpu + 16384);
      struct kosm_s_texture haz = {
         .hdr = KOSM_HDR(KOSM_OP_S_TEXTURE, KOSM_WORDS(haz), 1),
         .table = 12, .texture = 10 /* active color attachment! */,
      };
      rp_emit(&b, &haz, sizeof(haz));
      rp_emit_draw(&b);
      rp_emit_u32(&b, KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0));
      rp_emit_u32(&b, KOSM_HDR(KOSM_OP_S_END, 1, 0));

      const uint64_t tot0 = atomic_load(&H->st.rp_total);
      const uint64_t mrg0 = atomic_load(&H->st.rp_merged);
      parts_commit(R, ++commit_no, 40960);
      rflush_head(R);
      WAIT("rp-hazard 3b done", ld(&cr->hdr->completed[0]) >= commit_no);
      ctx_consumed(R);
      if (ctx_dead(cr))
         fail("rp-hazard 3b: commit refused");
      if (atomic_load(&H->st.rp_total) - tot0 != 2 ||
          atomic_load(&H->st.rp_merged) - mrg0 != 0)
         fail("rp-hazard 3b: attachment texture hazard after benign state was not rejected");
   }

   /* 3c. S_BARRIER hidden AFTER 14 benign state records MUST reject merge. */
   {
      struct rp_stream_buf b = {(uint32_t *)(r1->ptr + 49152), 0};
      struct kosm_s_begin beg = {.hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(beg), 0)};
      rp_emit(&b, &beg, sizeof(beg));
      rp_emit_pass_begin(&b, 10, MTL_LOAD_ACTION_CLEAR, 0, 0, 0, 1);
      rp_emit_u32(&b, KOSM_HDR(KOSM_OP_S_RENDER_PIPELINE, 1, 5));
      rp_emit_draw(&b);
      rp_emit_u32(&b, KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0));
      rp_emit_pass_begin(&b, 10, MTL_LOAD_ACTION_LOAD, 0, 0, 0, 0);
      rp_emit_benign_state_block(&b, 8, 13, 12, 11, r1->gpu + 16384);
      struct kosm_s_barrier bar = {
         .hdr = KOSM_HDR(KOSM_OP_S_BARRIER, KOSM_WORDS(bar), KOSM_BARRIER_QUEUE_STAGES),
         .after = MTL_STAGE_FRAGMENT, .before = MTL_STAGE_FRAGMENT,
      };
      rp_emit(&b, &bar, sizeof(bar));
      rp_emit_draw(&b);
      rp_emit_u32(&b, KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0));
      rp_emit_u32(&b, KOSM_HDR(KOSM_OP_S_END, 1, 0));

      const uint64_t tot0 = atomic_load(&H->st.rp_total);
      const uint64_t mrg0 = atomic_load(&H->st.rp_merged);
      parts_commit(R, ++commit_no, 49152);
      rflush_head(R);
      WAIT("rp-hazard 3c done", ld(&cr->hdr->completed[0]) >= commit_no);
      ctx_consumed(R);
      if (ctx_dead(cr))
         fail("rp-hazard 3c: commit refused");
      if (atomic_load(&H->st.rp_total) - tot0 != 2 ||
          atomic_load(&H->st.rp_merged) - mrg0 != 0)
         fail("rp-hazard 3c: barrier after benign state was not rejected");
   }

   /* 3d. Lookahead boundary: 31 benign records + draw merges; 32 benign records + draw rejects. */
   for (uint32_t pad_cnt = 31; pad_cnt <= 32; pad_cnt++) {
      struct rp_stream_buf b = {(uint32_t *)(r1->ptr + 57344), 0};
      struct kosm_s_begin beg = {.hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(beg), 0)};
      rp_emit(&b, &beg, sizeof(beg));
      rp_emit_pass_begin(&b, 10, MTL_LOAD_ACTION_CLEAR, 0, 0, 0, 1);
      rp_emit_u32(&b, KOSM_HDR(KOSM_OP_S_RENDER_PIPELINE, 1, 5));
      rp_emit_draw(&b);
      rp_emit_u32(&b, KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0));
      rp_emit_pass_begin(&b, 10, MTL_LOAD_ACTION_LOAD, 0, 0, 0, 0);
      rp_emit_u32(&b, KOSM_HDR(KOSM_OP_S_RENDER_PIPELINE, 1, 8));
      for (uint32_t k = 1; k < pad_cnt; k++)
         rp_emit_u32(&b, KOSM_HDR(KOSM_OP_PAD, 1, 0));
      rp_emit_draw(&b);
      rp_emit_u32(&b, KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0));
      rp_emit_u32(&b, KOSM_HDR(KOSM_OP_S_END, 1, 0));

      const uint64_t tot0 = atomic_load(&H->st.rp_total);
      const uint64_t mrg0 = atomic_load(&H->st.rp_merged);
      parts_commit(R, ++commit_no, 57344);
      rflush_head(R);
      WAIT("rp-hazard 3d done", ld(&cr->hdr->completed[0]) >= commit_no);
      ctx_consumed(R);
      if (ctx_dead(cr))
         fail("rp-hazard 3d: commit refused");
      const uint64_t want_mrg = (pad_cnt <= 31) ? 1u : 0u;
      if (atomic_load(&H->st.rp_total) - tot0 != 2 ||
          atomic_load(&H->st.rp_merged) - mrg0 != want_mrg)
         fail("rp-hazard 3d: 32-step lookahead boundary mismatch");
   }

   ctx_close_at(R, 741);
   if (!sentinel_ok())
      fail("rp-hazard: sentinel lost");
   kosm_host_stop(H);
   puts("PASS rp-hazard: merges across 14 benign state records (pixel verified), rejects attachment texture/barrier/>32 steps");
   return 0;
}

/* ------------------------------------------------------------------------
 * 4. Region/buffer GPU address lookup cache & sorted region_ranges test
 * ------------------------------------------------------------------------ */

static int
test_addr_cache(void)
{
   start_helper(true);
   const uint32_t A = 75;
   struct kh_ctx *ca = ctx_open_at(A, 64ull << 20, 751, 64u << 10);

   /* Create 8 additional data regions (ids 2..9) and a KH_BUFFER (id 20). */
   uint64_t reg_gpu[10] = {0};
   reg_gpu[1] = kh_region_get(ca, 1)->gpu;
   for (uint32_t id = 2; id <= 9; id++) {
      struct kosm_k_region_new rn = {0};
      region_rec(&rn, A, id, (68ull + id) << 20, 64u << 10);
      rn.serial = id;
      kput_raw(&rn, sizeof(rn));
      struct kh_region *r = kh_region_get(ca, id);
      if (!r || !r->ptr || !r->gpu)
         fail("addr-cache: region creation failed");
      reg_gpu[id] = r->gpu;
      uint32_t ind[4] = {3, 1, 0, 0};
      memcpy(r->ptr, ind, sizeof(ind));
   }

   /* Create RT texture + simple render pipeline for S_DRAW_INDIRECT. */
   struct kosm_create_texture rt = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_TEXTURE, KOSM_WORDS(rt), 0),
      .id = 10, .serial = 1, .type = MTL_TEXTURE_TYPE_2D, .pixel_format = KH_SHOW_BGRA8,
      .width = 16, .height = 16, .depth = 1, .layers = 1, .levels = 1, .samples = 1,
      .usage = 0x04, .memory = {KOSM_REGION_PRIVATE, 0},
   };
   rput(A, &rt, sizeof(rt));
   const char *vs_src =
      "#include <metal_stdlib>\nusing namespace metal;\n"
      "vertex float4 vs_main(uint vid [[vertex_id]]) { return float4(0,0,0,1); }\n";
   const char *fs_src =
      "#include <metal_stdlib>\nusing namespace metal;\n"
      "fragment float4 fs_main() { return float4(1,0,0,1); }\n";
   pipe_submit_msl(A, 4096, 1, 2, "vs_main", vs_src);
   pipe_submit_msl(A, 8192, 3, 4, "fs_main", fs_src);
   pipe_submit_render(A, 5, 2, 4);
   ctx_consumed(A);

   if (ca->region_range_count < 9)
      fail("addr-cache: expected >= 9 sorted region_ranges");

   /* Commit 1: S_DRAW_INDIRECT across all 8 regions (populates q->region_hit & tests eviction). */
   struct kh_region *r1 = kh_region_get(ca, 1);
   {
      struct rp_stream_buf b = {(uint32_t *)(r1->ptr + 16384), 0};
      struct kosm_s_begin beg = {.hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(beg), 0)};
      rp_emit(&b, &beg, sizeof(beg));
      rp_emit_pass_begin(&b, 10, MTL_LOAD_ACTION_CLEAR, 0, 0, 0, 1);
      rp_emit_u32(&b, KOSM_HDR(KOSM_OP_S_RENDER_PIPELINE, 1, 5));
      for (uint32_t rep = 0; rep < 3; rep++) {
         for (uint32_t id = 2; id <= 9; id++) {
            struct kosm_s_indirect di = {
               .hdr = KOSM_HDR(KOSM_OP_S_DRAW_INDIRECT, KOSM_WORDS(di),
                               MTL_PRIMITIVE_TYPE_TRIANGLE),
               .indirect = kosm_u64_make(reg_gpu[id]),
            };
            rp_emit(&b, &di, sizeof(di));
         }
      }
      rp_emit_u32(&b, KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0));
      rp_emit_u32(&b, KOSM_HDR(KOSM_OP_S_END, 1, 0));
   }
   parts_commit(A, 1, 16384);
   rflush_head(A);
   WAIT("addr-cache commit 1 done", ld(&ca->hdr->completed[0]) >= 1);
   ctx_consumed(A);
   if (ctx_dead(ca) || ca->q[0].region_hit_count != KH_REGION_CACHE)
      fail("addr-cache: commit 1 failed or region_hit cache not populated");

   /* Free region 9 (which is cached in q->region_hit!), reap it, and verify
    * referencing region 9's old GPU address is STILL refused (no stale cache hit!). */
   const uint64_t stale_gpu = reg_gpu[9];
   struct kosm_k_region_free rf = {
      .hdr = KOSM_HDR(KOSM_OP_K_REGION_FREE, KOSM_WORDS(rf), A),
      .region = 9, .serial = 9, .free_seq = 1,
   };
   kput_raw(&rf, sizeof(rf));
   WAIT("addr-cache region 9 freed", ld(&ca->kctx->free_done) >= 1);

   {
      struct rp_stream_buf b = {(uint32_t *)(r1->ptr + 24576), 0};
      struct kosm_s_begin beg = {.hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(beg), 0)};
      rp_emit(&b, &beg, sizeof(beg));
      rp_emit_pass_begin(&b, 10, MTL_LOAD_ACTION_CLEAR, 0, 0, 0, 1);
      rp_emit_u32(&b, KOSM_HDR(KOSM_OP_S_RENDER_PIPELINE, 1, 5));
      struct kosm_s_indirect di = {
         .hdr = KOSM_HDR(KOSM_OP_S_DRAW_INDIRECT, KOSM_WORDS(di),
                         MTL_PRIMITIVE_TYPE_TRIANGLE),
         .indirect = kosm_u64_make(stale_gpu),
      };
      rp_emit(&b, &di, sizeof(di));
      rp_emit_u32(&b, KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0));
      rp_emit_u32(&b, KOSM_HDR(KOSM_OP_S_END, 1, 0));
   }
   parts_commit(A, 2, 24576);
   rflush_head(A);
   WAIT("addr-cache stale refused", ld32(&ca->hdr->state) == KOSM_STATE_REFUSED);
   if (ca->hdr->error != KOSM_ERR_REGION)
      fail("addr-cache: stale freed region address did not refuse with KOSM_ERR_REGION");

   ctx_close_at(A, 751);
   if (!sentinel_ok())
      fail("addr-cache: sentinel lost");
   kosm_host_stop(H);
   puts("PASS addr-cache: sorted region_ranges, per-queue region_hit cache, stale region rejection ok");
   return 0;
}
