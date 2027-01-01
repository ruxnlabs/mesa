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

/* Let the producer close between the request and its answer. The display
 * owns the event, and Lens must retain only numbers about its producer. */
static _Atomic uint64_t lens_display_seq;

static void
lens_show_wait(void *user, uint32_t mapping, uint32_t width, uint32_t height,
               uint32_t pitch, uint32_t format, uint64_t seq, void *event, uint64_t value)
{
   if (!event || value != 18 || mapping != 7)
      fail("lens: missing show wait");
   mtl_release(event);
   atomic_store(&lens_display_seq, seq);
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
   uint32_t pid = c->pid, serial = c->open_serial;
   if (atomic_load(&lens_display_seq) != show_seq)
      fail("lens: missed show callback");
   ctx_close_at(ctx, serial);
   kosm_host_shown(H, show_seq, 1);
   struct kosm_host_lens_row r;
   unsigned waits = 0, shows = 0, answers = 0;
   while (kosm_host_lens_read(H, &r, 1, NULL)) {
      if (r.kind == KOSM_HOST_LENS_WAIT && r.pid == other->pid &&
          r.commit_no == 1 && r.a == ((uint64_t)ctx << 48 | serial) && r.b == 18)
         waits++;
      if (r.pid == pid && r.ctx == ctx && r.open_serial == serial &&
          r.commit_no == 18 && r.a == show_seq) {
         shows += r.kind == KOSM_HOST_LENS_SHOW && r.b == 7;
         answers += r.kind == KOSM_HOST_LENS_SHOWN && r.b == 1;
      }
   }
   if (waits != 1 || shows != 1 || answers != 1)
      fail("lens: wait or show attribution");
   ctx_close_at(59, 715);
   puts("PASS lens wait and show: producer and consumer identities");
}

/* Complete synthetic submissions out of order. An error that loses the
 * context reports only the uncompleted ones, including the failing one.
 * Disabling Lens while those same commits run must silence the report. */
static void
lens_lost(void)
{
   for (uint32_t off = 0; off < 3; off++) {
      struct kh_ctx *c = ctx_open_at(62, 200ull << 20, 730 + off, 64u << 10);
      struct kh_queue *q = &c->q[0];
      struct kh_lens_commit *l = q->lens_slots = calloc(KH_WINDOW, sizeof(*l)); /* the close frees it */
      /* the last time as if another thread had logged since this one looked */
      const uint64_t later = off == 2 ? kh_now_ns() + 500000000 : 0;
      atomic_store(&H->lens.reported, later);
      q->handed = 3;
      kosm_host_lens_set(H, KOSM_HOST_LENS_LIGHT, 0);
      for (uint32_t i = 1; l && i <= 3; i++) {
         l[i].no = i;
         l[i].read = kh_now_ns();
         q->fb[i].lens = &l[i];
      }
      kh_lens_submit(q, 1, 3);
      if (off == 1)
         kosm_host_lens_set(H, KOSM_HOST_LENS_OFF, 0);
      kh_commit_done(c, 0, 2, 0, 0, 0, 0);
      kh_commit_done(c, 0, 1, 0, MTL_COMMAND_QUEUE_ERROR_NOT_PERMITTED, 0, 0);
      kh_commit_done(c, 0, 3, 0, 0, 0, 0);
      if (ld32(&c->hdr->state) != KOSM_STATE_LOST || atomic_load(&lens_lines) != 2 ||
          atomic_load(&lens_mask) != ((1u << 1) | (1u << 3)))
         fail("lens: wrong outstanding commits after error");
      if (later && atomic_load(&H->lens.reported) != later)
         fail("lens: the time of the last report went back");
      ctx_close_at(62, 730 + off);
   }
   puts("PASS lens lost: error, out-of-order completion and off");
}

static void lens_deep(void);

static int
test_lens(void)
{
   setenv("GUESTHOUSE_KOSM_COALESCE", "4", 1);
   setenv("GUESTHOUSE_KOSM_SPLIT_ENCODERS", "32", 1);
   test_show_wait = lens_show_wait;
   start_helper(true);
   struct kh_ctx *c = ctx_open_at(60, 64ull << 20, 714, PARTS_BYTES);
   lens_ring(c);
   lens_parts(c);
   lens_skipped(c);
   lens_display(c);
   lens_deep();
   lens_lost();
   kosm_host_stop(H);
   return 0;
}

#define LENS_SHADER UINT64_C(0x89abcdef1234deed)
#define LENS_OUTPUT (1u << 20)
#define LENS_LARGE (1u << 20)

static void
lens_objects(struct kh_ctx *c)
{
   uint32_t ctx = c->index;
   struct kosm_create_argument_table table = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_ARGUMENT_TABLE, KOSM_WORDS(table), 0),
      .id = 32, .max_buffers = 1};
   rput(ctx, &table, sizeof(table));
   pipe_submit_msl_hash(ctx, 32768, 33, 34, "cs",
      "#include <metal_stdlib>\nusing namespace metal;\n"
      "kernel void cs(device atomic_uint *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {"
      " uint x = tid + 1; for (int i = 0; i < 64; ++i) x = (x ^ (x >> 5)) * 0x9e3779b9u;"
      " atomic_store_explicit(out + tid, x, memory_order_relaxed); }", LENS_SHADER);
   pipe_submit_compute(ctx, 35, 34);
   struct kosm_create_texture rt = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_TEXTURE, KOSM_WORDS(rt), 0),
      .id = 36, .serial = 1, .type = MTL_TEXTURE_TYPE_2D, .pixel_format = KH_SHOW_BGRA8,
      .width = 64, .height = 64, .depth = 1, .layers = 1, .levels = 1, .samples = 1,
      .usage = 4, .memory = {KOSM_REGION_PRIVATE, 0}};
   rput(ctx, &rt, sizeof(rt));
   pipe_submit_msl(ctx, 36864, 37, 38, "vs",
      "#include <metal_stdlib>\nusing namespace metal;\n"
      "vertex float4 vs(uint i [[vertex_id]]) {"
      " return float4(i == 1 ? 3 : -1, i == 2 ? 3 : -1, 0, 1); }");
   pipe_submit_msl_hash(ctx, 40960, 39, 40, "fs",
      "#include <metal_stdlib>\nusing namespace metal;\n"
      "fragment float4 fs() { return float4(1,0,0,1); }", LENS_SHADER + 1);
   pipe_submit_render(ctx, 41, 38, 40);
   ctx_consumed(ctx);
   if (ctx_dead(c))
      fail("lens: GPU objects");
}

static void
lens_stream(struct kh_ctx *c, uint32_t dispatches, uint32_t renders, bool barrier)
{
   uint32_t w[8192], n = 0;
#define PUT(...) do { __VA_ARGS__; memcpy(w + n, &r, sizeof(r)); n += sizeof(r) / 4; } while (0)
   PUT(struct kosm_s_begin r = {.hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(r), 0)});
   PUT(uint32_t r = KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0));
   PUT(struct kosm_s_addr r = {
      .hdr = KOSM_HDR(KOSM_OP_S_ADDR, KOSM_WORDS(r), 0), .table = 32,
      .address = kosm_u64_make(kh_region_get(c, 1)->gpu + LENS_OUTPUT)});
   PUT(struct kosm_s_table r = {.hdr = KOSM_HDR(KOSM_OP_S_COMPUTE_TABLE, KOSM_WORDS(r), 0),
                                 .table = 32});
   PUT(uint32_t r = KOSM_HDR(KOSM_OP_S_COMPUTE_PIPELINE, 1, 35));
   for (uint32_t i = 0; i < dispatches; i++) {
      if (i && barrier)
         PUT(struct kosm_s_barrier r = {
            .hdr = KOSM_HDR(KOSM_OP_S_BARRIER, KOSM_WORDS(r), KOSM_BARRIER_ENCODER_STAGES),
            .after = MTL_STAGE_DISPATCH, .before = MTL_STAGE_DISPATCH});
      PUT(struct kosm_s_dispatch r = {
         .hdr = KOSM_HDR(KOSM_OP_S_DISPATCH, KOSM_WORDS(r), 0),
         .grid = {i && dispatches == 2 ? LENS_LARGE : 64, 1, 1}, .local = {64, 1, 1}});
   }
   PUT(uint32_t r = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0));
   for (uint32_t i = 0; i < renders; i++) {
      PUT(struct { struct kosm_s_render_begin begin; struct kosm_attachment att; } r = {
         .begin = {.hdr = KOSM_HDR(KOSM_OP_S_RENDER_BEGIN, KOSM_WORDS(r), 1),
                   .width = 64, .height = 64, .layers = 1, .samples = 1},
         .att = {.texture = 36, .actions = (1u << KOSM_ATT_STORE_SHIFT) |
                                          (i ? 1u << KOSM_ATT_LOAD_SHIFT : 0)}});
      PUT(uint32_t r = KOSM_HDR(KOSM_OP_S_RENDER_PIPELINE, 1, 41));
      PUT(struct kosm_s_draw_short r = {
         .hdr = KOSM_HDR(KOSM_OP_S_DRAW_SHORT, KOSM_WORDS(r), MTL_PRIMITIVE_TYPE_TRIANGLE),
         .vertex_count = 3});
      PUT(uint32_t r = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0));
   }
   PUT(uint32_t r = KOSM_HDR(KOSM_OP_S_END, 1, 0));
#undef PUT
   region_write(c->index, 1, 0, w, n * 4);
}

static void
lens_deep(void)
{
   struct kh_ctx *c = ctx_open_at(61, 160ull << 20, 721, 8u << 20);
   kosm_host_lens_set(H, KOSM_HOST_LENS_DEEP, c->pid + 1);
   lens_objects(c);
   lens_stream(c, 2, 1, true);
   struct kosm_host_lens_row r, p[KH_LENS_PASSES], commit;
   uint32_t builds = 0, longer = 0;
   for (uint32_t i = 1; i <= 8; i++) {
      if (i == 2)
         kosm_host_lens_set(H, KOSM_HOST_LENS_DEEP, c->pid);
      if (i == 3)
         lens_stream(c, 2, 2, false);
      if (i == 4)
         lens_stream(c, KH_LENS_PASSES + 5, 0, true);
      if (i == 5)
         lens_stream(c, 2, 1, true);
      parts_commit(c->index, i, 0);
      rflush_head(c->index);
      lens_wait_done(c, i);
      uint32_t n = 0, commits = 0;
      while (kosm_host_lens_read(H, &r, 1, NULL)) {
         if (r.kind == KOSM_HOST_LENS_PIPE && r.t[2] && r.a == LENS_SHADER)
            builds++;
         if (r.kind == KOSM_HOST_LENS_COMMIT) {
            commit = r;
            commits++;
         }
         if (r.kind != KOSM_HOST_LENS_PASS)
            continue;
         if (n >= KH_LENS_PASSES || (r.what >> 8) != n || r.commit_no != i || r.pid != c->pid)
            fail("lens: pass owner or index");
         p[n++] = r;
      }
      if (commits != 1 || commit.a || commit.commit_no != i || builds != 1)
         fail("lens: commit or shader label");
      if (i == 1) {
         if (n || commit.op || commit.b != ((1ull << 32) | 2))
            fail("lens: deep pid selection");
         continue;
      }
      if (i == 4) {
         if (n != KH_LENS_PASSES || commit.op != 5)
            fail("lens: pass cap");
         continue;
      }
      const bool separate = i == 3 && !kh_rp_merge_enabled();
      if (i == 3) {
         /* no barrier: one group of both */
         if (n != (separate ? 3 : 2) || commit.op ||
             commit.b != ((separate ? 2ull : 1ull) << 32 | 2) ||
             p[0].what != KOSM_HOST_LENS_COMPUTE || p[0].a != LENS_SHADER || p[0].b != 2 ||
             p[0].op || p[1].what != (256 | KOSM_HOST_LENS_RENDER) ||
             p[1].b != (64ull << 48 | 64ull << 32 | (separate ? 1 : 2)) ||
             (separate && (p[2].b != p[1].b || p[2].a != p[1].a)))
            fail("lens: dispatches without a barrier or merged passes");
         continue;
      }
      if (n != 3 || commit.op || commit.b != (1ull << 32 | 2) ||
          p[0].what != KOSM_HOST_LENS_COMPUTE || p[1].what != (256 | KOSM_HOST_LENS_COMPUTE) ||
          p[2].what != (512 | KOSM_HOST_LENS_RENDER) || p[0].a != LENS_SHADER ||
          p[1].a != LENS_SHADER || p[0].b != 1 || p[1].b != 1 || p[2].a != LENS_SHADER + 1 ||
          p[2].b != (64ull << 48 | 64ull << 32 | 1))
         fail("lens: pass counts, sizes or shader labels");
      struct kh_gpu_interval spans[3];
      for (uint32_t j = 0; j < n; j++)
         spans[j] = (struct kh_gpu_interval){p[j].t[0], p[j].t[2]};
      qsort(spans, n, sizeof(spans[0]), kh_gpu_by_start);
      uint64_t busy = 0, through = 0;
      for (uint32_t j = 0; j < n; j++) {
         uint64_t start = spans[j].start, end = spans[j].end;
         if (start > through)
            through = start;
         if (end > through) {
            busy += end - through;
            through = end;
         }
      }
      uint64_t small = p[0].t[2] - p[0].t[0], large = p[1].t[2] - p[1].t[0];
      printf("lens GPU ns: 64 threads %llu, %u threads %llu, render %llu, union %llu of %llu\n",
             small, LENS_LARGE, large, p[2].t[2] - p[2].t[0], busy, commit.t[4] - commit.t[3]);
      /* On the M6 the precise end is sometimes one tick later than
       * GPUEndTime (41 or 42 ns at 24 MHz). Keep the original samples.
       * The render encoder is independent and can run before either. */
      uint64_t hz = H->dp->caps.timestamp_frequency;
      uint64_t tick = (1000000000ull + hz - 1) / hz;
      longer += large > small;
      if (p[0].op || p[1].op || p[0].t[2] > p[1].t[0] || !small || !large ||
          p[2].t[0] > p[2].t[1] || p[2].t[1] > p[2].t[2] ||
          spans[0].start + tick < commit.t[3] || through > commit.t[4] + tick ||
          busy > commit.t[4] - commit.t[3] + tick)
         fail("lens: GPU intervals");
   }
   if (longer < 3)
      fail("lens: larger dispatch did not usually take longer");
   /* The heap limit cannot make a dispatch wait or fail. */
   struct kh_lens_counters *held[KH_LENS_SLOTS];
   for (unsigned j = 0; j < KH_LENS_SLOTS; j++)
      held[j] = kh_lens_take(H);
   parts_commit(c->index, 9, 0);
   rflush_head(c->index);
   lens_wait_done(c, 9);
   if (!kosm_host_lens_read(H, &r, 1, NULL) || r.kind != KOSM_HOST_LENS_COMMIT ||
       r.a || r.op != 3 || r.b != ((1ull << 32) | 2))
      fail("lens: no heap fallback");
   for (unsigned j = 0; j < KH_LENS_SLOTS; j++)
      if (held[j])
         atomic_fetch_sub_explicit(&held[j]->refs, 1, memory_order_release);
   ctx_close_at(61, 721);
   printf("PASS lens deep: pid, timestamps, groups, render merge %u, cap and reuse\n",
          kh_rp_merge_enabled());
}

/* Keep more than sixteen commits, including real counter heaps, behind
 * an event across host teardown. Their late callbacks must touch no host. */
static int
test_lens_late(void)
{
   enum { N = 20 };
   setenv("GUESTHOUSE_KOSM_AHEAD", "128", 1);
   start_helper(true);
   struct kh_ctx *c = ctx_open_at(61, 160ull << 20, 733, 8u << 20);
   lens_objects(c);
   lens_stream(c, 1, 1, false);
   parts_event(c->index);
   parts_wait_event(c->index, 1);
   kosm_host_lens_set(H, KOSM_HOST_LENS_DEEP, c->pid);
   for (uint32_t i = 1; i <= N; i++)
      parts_commit(c->index, i, 0);
   rflush_head(c->index);
   ctx_consumed(c->index);
   if (ctx_dead(c) || ld(&c->q[0].done_upto))
      fail("lens late: work did not wait");
   void *event = mtl_retain(kh_obj_get(c, 1, KH_SHARED_EVENT)->mtl);
   kosm_host_stop(H);
   if (!atomic_load(&kept_lines) || ld(&c->q[0].done_upto) || atomic_load(&lens_lines) != 16 ||
       atomic_load(&lens_mask) != (0xffffu << 1) || atomic_load(&lens_described) != 16)
      fail("lens late: expected descriptions of the oldest sixteen submissions");
   kh_x_signal_event_cpu(event, 1);
   /* WAIT also kicks the host, which has already gone. */
   for (uint32_t i = 0; i < 1000 &&
        (ld(&c->q[0].done_upto) < N || atomic_load(&c->callbacks)); i++)
      usleep(10000);
   if (ld(&c->q[0].done_upto) != N || atomic_load(&c->callbacks) ||
       c->lens_newest || c->lens_oldest || !atomic_load(&c->gone))
      fail("lens late: pending after late feedback");
   for (uint32_t i = 1; i <= N; i++)
      if (c->q[0].fb[i].lens)
         fail("lens late: held feedback slot");
   mtl_release(event);
   puts("PASS lens late: oldest 16 of 20, deep feedback after host stop");
   return 0;
}

/* One small dispatch per commit. Keep a supply of work ahead of the
 * encoder, well inside the guest ring, and wait through final feedback.
 * Time the whole path and process CPU separately. Results in ns/commit. */
static uint64_t
lens_cpu(void)
{
   struct rusage u;
   getrusage(RUSAGE_SELF, &u);
   return (u.ru_utime.tv_sec + u.ru_stime.tv_sec) * 1000000000ull +
          (u.ru_utime.tv_usec + u.ru_stime.tv_usec) * 1000ull;
}

static void
lens_cost_run(struct kh_ctx *c, uint32_t count, uint32_t level, int round)
{
   const uint64_t before = ld(&c->q[0].done_upto);
   kosm_host_lens_set(H, level, c->pid);
   uint64_t lost, lost_before;
   kosm_host_lens_read(H, NULL, 0, &lost_before);
   uint64_t cpu = lens_cpu(), wall = now_ns();
   for (uint32_t i = 0; i < count; i++) {
      if (!(i % 128) && i >= 1024)
         lens_wait_done(c, before + i - 896);
      uint64_t no = before + i + 1;
      uint32_t rec[6] = {KOSM_HDR(KOSM_OP_COMMIT, 6, 0), 0, (uint32_t)no, no >> 32, 1, 0};
      rstage(c->index, rec, sizeof(rec));
      if ((i + 1) % 128 == 0 || i + 1 == count)
         rflush_head(c->index);
   }
   lens_wait_done(c, before + count);
   wall = now_ns() - wall;
   cpu = lens_cpu() - cpu;
   /* Drain between measurements. Every row beyond the commit count
    * represents one measured dispatch in this workload. */
   struct kosm_host_lens_row rows[256];
   uint32_t taken = 0, n;
   while ((n = kosm_host_lens_read(H, rows, 256, &lost)))
      taken += n;
   uint64_t total = taken + lost - lost_before;
   if (total < (level ? count : 0) || total > (uint64_t)level * count)
      fail("lens cost: row count");
   if (round >= 0) {
      double load[3] = {0};
      getloadavg(load, 3);
      printf("lens cost: round %d level %u commits %u wall %.2f cpu %.2f load %.2f %.2f %.2f passes %llu\n",
             round, level, count, (double)wall / count, (double)cpu / count,
             load[0], load[1], load[2], total - (level ? count : 0));
      fflush(stdout);
   }
}

static int
test_lens_cost(int argc, char **argv)
{
   int rounds = argc ? atoi(argv[0]) : 12;
   int count = argc > 1 ? atoi(argv[1]) : 16384;
   const char *order = argc > 2 ? argv[2] : "012";
   if (rounds < 1 || count < 1 || !*order || strspn(order, "012") != strlen(order))
      fail("lens-cost [rounds [count [order, e.g. 012 or 10]]]");
   start_helper(true);
   struct kh_ctx *c = ctx_open_at(61, 160ull << 20, 721, 8u << 20);
   lens_objects(c);
   lens_stream(c, 1, 0, false);
   printf("lens cost: %s, coalesce %u, ahead %u, wall and CPU in ns/commit\n",
          H->dp->caps.name, kh_commit_coalesce_max(), kh_ahead());
   for (int i = -1; i < rounds; i++)
      for (unsigned j = 0; order[j]; j++)
         lens_cost_run(c, i < 0 ? 2048 : count, order[j] - '0', i);
   ctx_close_at(61, 721);
   kosm_host_stop(H);
   return 0;
}
