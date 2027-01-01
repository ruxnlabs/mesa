/*
 * Copyright 2027 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 */
#pragma once

static _Atomic bool lens_seen[KH_LENS_ROWS];

static void *
lens_reader(void *unused)
{
   uint64_t prev = 0, last = 0, lost;
   struct kosm_host_lens_row r[23];
   uint32_t n;
   while ((n = kosm_host_lens_read(H, r, 23, &lost))) {
      if (lost != 37)
         fail("lens: lost changed on read");
      for (uint32_t i = 0; i < n; i++) {
         uint64_t no = r[i].commit_no;
         if (no <= 37 || no > KH_LENS_ROWS + 37 || no <= prev ||
             r[i].t[0] < last || atomic_exchange(&lens_seen[no - 38], true))
            fail("lens: row corrupt, repeated or out of order");
         prev = no;
         last = r[i].t[0];
      }
   }
   return NULL;
}

static void
lens_ring(struct kh_ctx *c)
{
   struct kosm_host_lens_row r;
   uint64_t lost;
   kh_lens_skip(c, 0, 1, 0, 0, 0, 1);
   if (!sentinel_ok() || kosm_host_lens_read(H, &r, 1, &lost) || lost)
      fail("lens: wrote when off");
   kosm_host_lens_set(H, KOSM_HOST_LENS_LIGHT, 0);
   for (uint32_t i = 1; i <= KH_LENS_ROWS + 37; i++)
      kh_lens_skip(c, 0, i, 0, 0, 0, 1);
   kosm_host_lens_set(H, KOSM_HOST_LENS_OFF, 0);
   pthread_t t[4];
   for (unsigned i = 0; i < 4; i++)
      if (pthread_create(t + i, NULL, lens_reader, NULL))
         fail("lens: reader");
   for (unsigned i = 0; i < 4; i++)
      pthread_join(t[i], NULL);
   for (uint32_t i = 0; i < KH_LENS_ROWS; i++)
      if (!atomic_load(&lens_seen[i]))
         fail("lens: reader missed a row");
   puts("PASS lens ring: off, 37 overwritten, four readers");
}

static void
lens_wait_done(struct kh_ctx *c, uint64_t no)
{
   WAIT("lens commit", ctx_dead(c) || ld(&c->hdr->completed[0]) >= no);
   if (ctx_dead(c) || ld32(&c->hdr->state) != KOSM_STATE_OK)
      fail("lens: context failed");
}

static void
lens_parts(struct kh_ctx *c)
{
   enum { N = 16 };
   uint32_t ctx = c->index;
   /* A synchronous prefix after three early parts, and ordinary commits
    * beside the suffix. Each early Metal interval must appear once. */
   struct kosm_k_region_new d;
   region_rec(&d, ctx, 2, 112ull << 20, 64u << 10);
   d.flags = 0;
   kput_raw(&d, sizeof(d));
   struct kosm_region_slot *slot = (struct kosm_region_slot *)(c->block + c->regions_offset) + 2;
   WAIT("lens region", ld32(&slot->serial) == d.serial);
   struct kh_region *data = kh_region_get(c, 2);
   *(uint32_t *)data->ptr = 1;
   parts_stream(ctx, 0, false);
   const uint32_t end = sizeof(struct kosm_s_begin) + PARTS_ENCODERS *
      (8 + sizeof(struct kosm_s_copy_buffer) + sizeof(struct kosm_s_barrier));
   struct {
      struct kosm_s_mesh_range range;
      uint32_t compute;
      struct kosm_s_fill_buffer fill;
      uint32_t finish, next, end;
   } tail = {
      .range = {KOSM_HDR(KOSM_OP_S_MESH_RANGE, KOSM_WORDS(tail.range), 0), kosm_u64_make(data->gpu)},
      .compute = KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0),
      .fill = {.hdr = KOSM_HDR(KOSM_OP_S_FILL_BUFFER, KOSM_WORDS(tail.fill), 17),
               .dst = {2, 32}, .length = 4},
      .finish = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0),
      .next = KOSM_HDR(KOSM_OP_S_MESH_NEXT, 1, 0),
      .end = KOSM_HDR(KOSM_OP_S_END, 1, 0),
   };
   region_write(ctx, 1, end, &tail, sizeof(tail));
   write_fill_stream_at(ctx, 16384, 65536, 256, 1);
   uint64_t before = atomic_load(&H->st.parts);
   kosm_host_lens_set(H, KOSM_HOST_LENS_LIGHT, 0);
   for (uint32_t i = 1; i <= N; i++)
      parts_commit(ctx, i, i == 1 ? 0 : 16384);
   rflush_head(ctx);
   lens_wait_done(c, N);
   bool seen[N + 1] = {0};
   uint32_t parts = 0, mask = 0, commits = 0, shared = 0;
   struct kosm_host_lens_row rows[64];
   uint32_t n = kosm_host_lens_read(H, rows, 64, NULL);
   for (uint32_t i = 0; i < n; i++) {
      struct kosm_host_lens_row *r = &rows[i];
      if (r->ctx != ctx || r->pid != c->pid || r->open_serial != c->open_serial ||
          !r->commit_no || r->commit_no > N || r->a || !r->t[2] ||
          !r->t[3] || r->t[4] < r->t[3])
         fail("lens: wrong identity or GPU interval");
      if (r->kind == KOSM_HOST_LENS_PART) {
         if (r->commit_no != 1 || r->what < 1 || r->what > 4 || (mask & (1u << r->what)))
            fail("lens: repeated part");
         mask |= 1u << r->what;
         parts++;
      } else {
         if (r->kind != KOSM_HOST_LENS_COMMIT || seen[r->commit_no] ||
             !r->t[0] || r->t[0] > r->t[1] || r->t[1] > r->t[2] ||
             r->what != (r->commit_no == 1 ? 4 : 0))
            fail("lens: repeated commit or bad times");
         for (uint32_t j = 0; j < i; j++)
            if (rows[j].kind == KOSM_HOST_LENS_COMMIT && rows[j].t[2] == r->t[2] &&
                rows[j].t[3] == r->t[3] && rows[j].t[4] == r->t[4])
               shared++;
         commits++;
         seen[r->commit_no] = true;
      }
   }
   if (commits != N || parts != 4 || atomic_load(&H->st.parts) != before + 3 || !shared)
      fail("lens: missing part, prefix or batch");
   puts("PASS lens commits: 16 commits, shared batches, three early parts and a prefix");
}

static void
lens_skipped(struct kh_ctx *c)
{
   uint32_t ctx = c->index;
   /* A library refused by Metal still yields a pipeline handle. */
   kosm_host_pipeline_test_hold_ms = 25;
   pipe_submit_msl(ctx, 8192, 10, 11, "missing", "this is not MSL");
   pipe_submit_compute(ctx, 12, 11);
   struct {
      struct kosm_s_begin begin;
      uint32_t compute, pipeline;
      struct kosm_s_dispatch dispatch;
      uint32_t finish, end;
   } s = {
      .begin.hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(s.begin), 0),
      .compute = KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0),
      .pipeline = KOSM_HDR(KOSM_OP_S_COMPUTE_PIPELINE, 1, 12),
      .dispatch = {.hdr = KOSM_HDR(KOSM_OP_S_DISPATCH, KOSM_WORDS(s.dispatch), 0),
                   .grid = {1, 1, 1}, .local = {1, 1, 1}},
      .finish = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0),
      .end = KOSM_HDR(KOSM_OP_S_END, 1, 0),
   };
   region_write(ctx, 1, 0, &s, sizeof(s));
   parts_commit(ctx, 17, 0);
   rflush_head(ctx);
   lens_wait_done(c, 17);
   struct kosm_host_lens_row r;
   kosm_host_pipeline_test_hold_ms = 0;
   unsigned skips = 0, libraries = 0, builds = 0, waits = 0;
   while (kosm_host_lens_read(H, &r, 1, NULL)) {
      if (r.ctx != ctx || r.pid != c->pid)
         fail("lens: wrong pipeline owner");
      if (r.kind == KOSM_HOST_LENS_SKIP && r.op == KOSM_OP_S_DISPATCH &&
          r.what == KOSM_HOST_LENS_SKIP_PIPELINE && r.a == 12 && r.b == 1 && r.commit_no == 17)
         skips++;
      if (r.kind == KOSM_HOST_LENS_SKIP && r.op == KOSM_OP_CREATE_LIBRARY && r.a == 10)
         libraries++;
      if (r.kind == KOSM_HOST_LENS_PIPE && r.b == 12 && r.commit_no == 17 &&
          (r.what & KOSM_HOST_LENS_PIPE_WAIT) && r.t[3] && r.t[4] >= r.t[3])
         waits++;
      if (r.kind == KOSM_HOST_LENS_PIPE && r.b == 12 && r.t[0] &&
          r.t[0] <= r.t[1] && r.t[1] <= r.t[2] &&
          r.what == (KOSM_HOST_LENS_COMPUTE | KOSM_HOST_LENS_PIPE_FAILED))
         builds++;
   }
   if (skips != 1 || libraries != 1 || builds != 1 || !waits)
      fail("lens: missing refused pipeline, library or skipped dispatch");
   puts("PASS lens skip: refused library, pipeline and omitted dispatch");
}

static void
lens_display(struct kh_ctx *c)
{
   uint32_t ctx = c->index;
   struct kh_ctx *other = ctx_open_at(59, 128ull << 20, 715, 64u << 10);
   parts_event(ctx);
   parts_wait_event(ctx, 1);
   parts_commit(ctx, 18, 16384);
   rflush_head(ctx);
   WAIT("lens producer", atomic_load(&c->q[0].submitted_seq) == 18);
   send_wait_ctx(59, 0, ctx, 0, c->open_serial, 18, 0, true);
   ctx_read(59);
   struct kosm_k_show_wait show = {
      .show = {KOSM_HDR(KOSM_OP_K_SHOW, KOSM_WORDS(show), KOSM_SHOW_WAIT_COMMIT),
               7, 64, 64, 256, KH_SHOW_BGRA8, kosm_u64_make(++show_seq)},
      .wait_ctx = ctx, .wait_open_serial = c->open_serial, .wait_commit_no = kosm_u64_make(18),
   };
   kput_raw(&show, sizeof(show));
   kh_x_signal_event_cpu(kh_obj_get(c, 1, KH_SHARED_EVENT)->mtl, 1);
   lens_wait_done(c, 18);
   struct kosm_host_lens_row r;
   unsigned waits = 0, shows = 0, answers = 0;
   while (kosm_host_lens_read(H, &r, 1, NULL)) {
      if (r.kind == KOSM_HOST_LENS_WAIT && r.pid == other->pid &&
          r.commit_no == 1 && r.a == ((uint64_t)ctx << 48 | c->open_serial) && r.b == 18)
         waits++;
      if (r.pid == c->pid && r.commit_no == 18 && r.a == show_seq) {
         shows += r.kind == KOSM_HOST_LENS_SHOW && r.b == 7;
         answers += r.kind == KOSM_HOST_LENS_SHOWN;
      }
   }
   if (waits != 1 || shows != 1 || answers != 1)
      fail("lens: wait or show attribution");
   ctx_close_at(59, 715);
   puts("PASS lens wait and show: producer and consumer identities");
}

static int
test_lens(void)
{
   setenv("GUESTHOUSE_KOSM_COALESCE", "4", 1);
   setenv("GUESTHOUSE_KOSM_SPLIT_ENCODERS", "32", 1);
   start_helper(true);
   struct kh_ctx *c = ctx_open_at(60, 64ull << 20, 714, PARTS_BYTES);
   lens_ring(c);
   lens_parts(c);
   lens_skipped(c);
   lens_display(c);
   ctx_close_at(60, 714);
   kosm_host_stop(H);
   return 0;
}
