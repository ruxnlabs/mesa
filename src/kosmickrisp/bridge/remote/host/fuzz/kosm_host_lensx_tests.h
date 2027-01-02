/*
 * Copyright 2027 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Lens: what a PASS row covers, and what happens when heaps are refused,
 * contexts close or the level changes meanwhile. lensx runs each case in a
 * separate helper process. Part of kosm_host_fuzz.c.
 */
#pragma once

#define LX_CTX   61u
#define LX_ARGS  (2u << 20)            /* indirect dispatches and draws */
#define LX_COPY  (4u << 20)
#define LX_COPIED (2u << 20)

static uint32_t lx_w[32768], lx_n;

static void
lx_put(const void *rec, uint32_t bytes)
{
   if (lx_n + bytes / 4 > sizeof(lx_w) / 4)
      fail("lensx: a stream is too long");
   memcpy(lx_w + lx_n, rec, bytes);
   lx_n += bytes / 4;
}

static void
lx_word(uint32_t op, uint32_t arg)
{
   const uint32_t w = KOSM_HDR(op, 1, arg);
   lx_put(&w, 4);
}

static void
lx_begin(void)
{
   const struct kosm_s_begin b = {.hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(b), 0)};
   lx_n = 0;
   lx_put(&b, sizeof(b));
}

static void
lx_compute(struct kh_ctx *c)
{
   const struct kosm_s_addr a = {.hdr = KOSM_HDR(KOSM_OP_S_ADDR, KOSM_WORDS(a), 0), .table = 32,
                                 .address = kosm_u64_make(kh_region_get(c, 1)->gpu + LENS_OUTPUT)};
   const struct kosm_s_table t = {.hdr = KOSM_HDR(KOSM_OP_S_COMPUTE_TABLE, KOSM_WORDS(t), 0),
                                  .table = 32};
   lx_word(KOSM_OP_S_COMPUTE_BEGIN, 0);
   lx_put(&a, sizeof(a));
   lx_put(&t, sizeof(t));
}

static void
lx_encoder_end(void)
{
   lx_word(KOSM_OP_S_END_ENCODER, 0);
}

static void
lx_barrier(uint32_t kind, uint32_t after, uint32_t before)
{
   const struct kosm_s_barrier b = {KOSM_HDR(KOSM_OP_S_BARRIER, KOSM_WORDS(b), kind), after, before};
   lx_put(&b, sizeof(b));
}

static void
lx_order(void)
{
   lx_barrier(KOSM_BARRIER_ENCODER_STAGES, MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH);
}

static void
lx_dispatch(uint32_t pipeline, uint32_t groups)
{
   const struct kosm_s_dispatch d = {.hdr = KOSM_HDR(KOSM_OP_S_DISPATCH, KOSM_WORDS(d), 0),
                                     .grid = {groups * 64, 1, 1}, .local = {64, 1, 1}};
   lx_word(KOSM_OP_S_COMPUTE_PIPELINE, pipeline);
   lx_put(&d, sizeof(d));
}

static void
lx_indirect(struct kh_ctx *c, uint32_t pipeline)
{
   const uint32_t groups[3] = {100, 1, 1};
   region_write(c->index, 1, LX_ARGS, groups, sizeof(groups));
   const struct kosm_s_dispatch_indirect d = {
      .hdr = KOSM_HDR(KOSM_OP_S_DISPATCH_INDIRECT, KOSM_WORDS(d), 0),
      .indirect = kosm_u64_make(kh_region_get(c, 1)->gpu + LX_ARGS), .local = {64, 1, 1}};
   lx_word(KOSM_OP_S_COMPUTE_PIPELINE, pipeline);
   lx_put(&d, sizeof(d));
}

static void
lx_copy(void)
{
   const struct kosm_s_copy_buffer b = {.hdr = KOSM_HDR(KOSM_OP_S_COPY_BUFFER, KOSM_WORDS(b), 0),
                                        .src = {1, LX_COPY}, .dst = {1, LX_COPY + LX_COPIED},
                                        .size = LX_COPIED};
   lx_put(&b, sizeof(b));
}

static void
lx_prepare(struct kh_ctx *c)
{
   const struct kosm_s_multi_prepare p = {
      .hdr = KOSM_HDR(KOSM_OP_S_MULTI_PREPARE, KOSM_WORDS(p), 0),
      .flags = MTL_PRIMITIVE_TYPE_TRIANGLE, .max_count = 4096, .stride = 16,
      .args = kosm_u64_make(kh_region_get(c, 1)->gpu + LX_ARGS)};
   lx_put(&p, sizeof(p));
}

static int
lx_by_time(const void *a, const void *b)
{
   const uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
   return x < y ? -1 : x > y;
}

static int
lx_by_size(const void *a, const void *b)
{
   const int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
   return x < y ? -1 : x > y;
}

static void
lx_render_begin(void)
{
   const struct {
      struct kosm_s_render_begin begin;
      struct kosm_attachment att;
      uint32_t clear[4];
   } r = {
      .begin = {.hdr = KOSM_HDR(KOSM_OP_S_RENDER_BEGIN, KOSM_WORDS(r), 1),
                .width = 64, .height = 64, .layers = 1, .samples = 1},
      .att = {.texture = 36, .actions = 2u << KOSM_ATT_LOAD_SHIFT | 1u << KOSM_ATT_STORE_SHIFT |
                                        KOSM_ATT_CLEAR},
      .clear = {0, 0, 0, 0x3f800000u}};
   lx_put(&r, sizeof(r));
}

static void
lx_draw(void)
{
   const struct kosm_s_draw_short d = {
      .hdr = KOSM_HDR(KOSM_OP_S_DRAW_SHORT, KOSM_WORDS(d), MTL_PRIMITIVE_TYPE_TRIANGLE),
      .vertex_count = 3};
   lx_word(KOSM_OP_S_RENDER_PIPELINE, 41);
   lx_put(&d, sizeof(d));
}

static void
lx_render(bool draw)
{
   lx_render_begin();
   if (draw)
      lx_draw();
   lx_encoder_end();
}

static void
lx_write(struct kh_ctx *c, uint32_t at)
{
   lx_word(KOSM_OP_S_END, 0);
   if (at + lx_n * 4 > LENS_OUTPUT)
      fail("lensx: a stream is too long for its place");
   region_write(c->index, 1, at, lx_w, lx_n * 4);
}

/* lens_objects() and a slow kernel, 45, whose dispatch takes long enough to
 * tell one behind another from two side by side. */
#define LX_SLOW (LENS_SHADER + 2)
static struct kh_ctx *
lx_open(uint32_t index, uint64_t gpa, uint32_t serial)
{
   struct kh_ctx *c = ctx_open_at(index, gpa, serial, 8u << 20);
   lens_objects(c);
   pipe_submit_msl_hash(index, 45056, 43, 44, "slow",
      "#include <metal_stdlib>\nusing namespace metal;\n"
      "kernel void slow(device atomic_uint *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {"
      " uint x = tid + 1; for (int i = 0; i < 4096; ++i) x = (x ^ (x >> 5)) * 0x9e3779b9u;"
      " atomic_store_explicit(out + (tid & 1023), x, memory_order_relaxed); }", LX_SLOW);
   pipe_submit_compute(index, 45, 44);
   ctx_consumed(index);
   if (ctx_dead(c))
      fail("lensx: objects");
   return c;
}

struct lx_rows {
   struct kosm_host_lens_row pass[KH_LENS_PASSES], commit;
   uint32_t passes, commits, parts;
};

/* Whether a commit's rows lie in its submission, when it has no parts. */
static bool
lx_inside(const struct kosm_host_lens_row *pass, const struct kosm_host_lens_row *commit)
{
   return commit->what & 0xffff ||
          (pass->t[0] + 42 >= commit->t[2] && pass->t[2] >= pass->t[0] && pass->t[2] <= commit->t[4] + 42 &&
           (!pass->t[1] || (pass->t[1] >= pass->t[0] && pass->t[1] <= pass->t[2])));
}

/* Every row there is, of one commit at most. */
static struct lx_rows *
lx_read(void)
{
   static struct lx_rows r;
   memset(&r, 0, sizeof(r));
   struct kosm_host_lens_row row;
   while (kosm_host_lens_read(H, &row, 1, NULL)) {
      if (row.kind == KOSM_HOST_LENS_PASS) {
         if (r.commits || r.passes == KH_LENS_PASSES ||
             (r.passes && row.what >> 8 <= r.pass[r.passes - 1].what >> 8))
            fail("lensx: a PASS row out of order");
         r.pass[r.passes++] = row;
      } else if (row.kind == KOSM_HOST_LENS_COMMIT) {
         r.commit = row;
         r.commits++;
         for (uint32_t i = 0; i < r.passes; i++)
            if (!lx_inside(&r.pass[i], &row))
               fail("lensx: a PASS row outside its commit");
      } else if (row.kind == KOSM_HOST_LENS_PART) {
         r.parts++;
      }
   }
   return &r;
}

static void
lx_discard(void)
{
   struct kosm_host_lens_row rows[64];
   while (kosm_host_lens_read(H, rows, 64, NULL))
      ;
}

static const struct lx_rows *
lx_run(struct kh_ctx *c)
{
   const uint64_t no = ld(&c->q[0].done_upto) + 1;
   lx_write(c, 0);
   lx_read();
   parts_commit(c->index, no, 0);
   rflush_head(c->index);
   lens_wait_done(c, no);
   const struct lx_rows *r = lx_read();
   if (r->commits != 1 || r->commit.commit_no != no || r->commit.a || !r->commit.t[2])
      fail("lensx: a commit without its row");
   return r;
}

/* The rows are as many compute ones, with these counts. */
static void
lx_expect(const struct lx_rows *r, const char *what, uint32_t n, const uint32_t *counts, uint32_t op)
{
   bool ok = r->passes == n && !r->commit.op;
   for (uint32_t i = 0; ok && i < n; i++)
      ok = r->pass[i].what == (i << 8 | KOSM_HOST_LENS_COMPUTE) && r->pass[i].b == counts[i] &&
           r->pass[i].op == op && r->pass[i].t[0] && !r->pass[i].t[1] &&
           r->pass[i].t[2] >= r->pass[i].t[0];
   if (ok)
      return;
   fprintf(stderr, "lensx: %s: %u rows, %u not measured\n", what, r->passes, r->commit.op);
   for (uint32_t i = 0; i < r->passes; i++)
      fprintf(stderr, "  %#x: %llu dispatches, op %u, shader %llx, %llu..%llu\n", r->pass[i].what,
              r->pass[i].b, r->pass[i].op, r->pass[i].a, r->pass[i].t[0] - r->commit.t[3],
              r->pass[i].t[2] - r->commit.t[3]);
   fail(what);
}
#define LX_EXPECT(r, what, op, ...)                                          \
   do {                                                                      \
      const uint32_t counts_[] = {__VA_ARGS__};                              \
      lx_expect(r, what, sizeof(counts_) / 4, counts_, op);                  \
   } while (0)

/* Only what orders dispatches within the encoder ends a group. */
static void
lx_points(void)
{
   struct kh_ctx *c = lx_open(LX_CTX, 160ull << 20, 741);
   kosm_host_lens_set(H, KOSM_HOST_LENS_DEEP, c->pid);
   const struct lx_rows *r;

   lx_begin();
   lx_compute(c);
   for (uint32_t i = 0; i < 4; i++)
      lx_dispatch(45, 1);
   lx_encoder_end();
   r = lx_run(c);
   LX_EXPECT(r, "four side by side", 0, 4);
   if (r->pass[0].a != LX_SLOW)
      fail("lensx: the group's shader");

   lx_begin();
   lx_compute(c);
   lx_order();                         /* nothing to end yet */
   lx_dispatch(45, 1);
   lx_order();
   lx_order();                         /* once is enough */
   lx_dispatch(45, 1);
   lx_dispatch(45, 1);
   lx_order();
   lx_dispatch(45, 1);
   lx_order();                         /* nor anything to begin */
   lx_encoder_end();
   r = lx_run(c);
   LX_EXPECT(r, "three groups", 0, 1, 2, 1);
   for (uint32_t i = 0; i < 2; i++)
      if (r->pass[i].t[2] != r->pass[i + 1].t[0])
         fail("lensx: two groups do not share their point");
   /* now and then somebody else's work on the GPU falls into one of them */
   uint32_t behind = 0;
   for (uint32_t i = 0; i < 9; i++) {
      const uint32_t words = lx_n - 1;
      behind += r->pass[1].t[2] - r->pass[1].t[0] >= 2 * (r->pass[0].t[2] - r->pass[0].t[0]);
      lx_n = words;
      r = lx_run(c);
      if (r->passes != 3)
         fail("lensx: not the same groups again");
   }
   if (behind > 4)
      fail("lensx: two dispatches with nothing between them ran one after the other");

   lx_begin();
   lx_compute(c);
   lx_dispatch(45, 1);
   lx_barrier(KOSM_BARRIER_STAGES, MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH);
   lx_dispatch(45, 1);
   lx_barrier(KOSM_BARRIER_QUEUE_STAGES, MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH);
   lx_dispatch(45, 1);
   lx_barrier(KOSM_BARRIER_ENCODER_STAGES, MTL_STAGE_BLIT, MTL_STAGE_DISPATCH);
   lx_dispatch(45, 1);
   lx_barrier(KOSM_BARRIER_ENCODER_STAGES, MTL_STAGE_DISPATCH, MTL_STAGE_BLIT);
   lx_dispatch(45, 1);
   lx_encoder_end();
   LX_EXPECT(lx_run(c), "barriers that order no dispatches of the encoder", 0, 5);

   /* the most threadgroups, of those known before the GPU runs them */
   lx_begin();
   lx_compute(c);
   lx_dispatch(45, 1);
   lx_dispatch(35, 3);
   lx_dispatch(45, 2);
   lx_order();
   lx_indirect(c, 45);                 /* 100 groups, which only the GPU sees */
   lx_dispatch(35, 1);
   lx_encoder_end();
   r = lx_run(c);
   LX_EXPECT(r, "two shaders", KOSM_HOST_LENS_PASS_MIXED, 3, 2);
   if (r->pass[0].a != LENS_SHADER || r->pass[1].a != LENS_SHADER)
      fail("lensx: not the shader with the most threadgroups");
   lx_begin();
   lx_compute(c);
   lx_indirect(c, 45);
   lx_encoder_end();
   r = lx_run(c);
   LX_EXPECT(r, "indirect alone", 0, 1);
   if (r->pass[0].a != LX_SLOW)
      fail("lensx: the shader of an indirect dispatch");

   /* A copy is in the time of the group behind it, also with a barrier
    * between them: no sample of Metal's waits for it. Copies alone have no
    * row and no sample. */
   for (uint32_t apart = 0; apart < 2; apart++) {
      lx_begin();
      lx_compute(c);
      lx_copy();
      if (apart)
         lx_barrier(KOSM_BARRIER_ENCODER_STAGES, MTL_STAGE_DISPATCH | MTL_STAGE_BLIT,
                    MTL_STAGE_DISPATCH | MTL_STAGE_BLIT);
      lx_dispatch(35, 1);
      lx_encoder_end();
      const uint32_t words = lx_n;
      uint32_t without = 0;
      for (uint32_t i = 0; i < 9; i++) {
         lx_n = words;
         r = lx_run(c);
         LX_EXPECT(r, "a copy before a dispatch", 0, 1);
         without += r->pass[0].t[2] - r->pass[0].t[0] < (r->commit.t[4] - r->commit.t[3]) / 2;
      }
      if (without > 4)
         fail("lensx: a copy's time is missing");
   }
   lx_begin();
   lx_compute(c);
   lx_copy();
   lx_barrier(KOSM_BARRIER_ENCODER_STAGES, MTL_STAGE_DISPATCH | MTL_STAGE_BLIT,
              MTL_STAGE_DISPATCH | MTL_STAGE_BLIT);
   lx_copy();
   lx_encoder_end();
   for (uint32_t i = 0; i < KH_LENS_SLOTS; i++)
      if (H->lens.pool[i])
         H->lens.pool[i]->used = 0;
   if (lx_run(c)->passes || lx_read()->commit.op)
      fail("lensx: a row for copies");
   for (uint32_t i = 0; i < KH_LENS_SLOTS; i++)
      if (H->lens.pool[i] && H->lens.pool[i]->used)
         fail("lensx: a timestamp for copies alone");
   ctx_close_at(LX_CTX, 741);
   puts("PASS lensx points: groups, barriers of every kind, shaders and copies");
}

/* As lx_indirect(), but there are no groups: Metal writes no sample behind it. */
static void
lx_nothing(struct kh_ctx *c, uint32_t pipeline)
{
   const uint32_t groups[3] = {0, 1, 1};
   region_write(c->index, 1, LX_ARGS + 64, groups, sizeof(groups));
   const struct kosm_s_dispatch_indirect d = {
      .hdr = KOSM_HDR(KOSM_OP_S_DISPATCH_INDIRECT, KOSM_WORDS(d), 0),
      .indirect = kosm_u64_make(kh_region_get(c, 1)->gpu + LX_ARGS + 64), .local = {64, 1, 1}};
   lx_word(KOSM_OP_S_COMPUTE_PIPELINE, pipeline);
   lx_put(&d, sizeof(d));
}

/* Letters: a and s dispatches of two kernels, n and N indirect ones of theirs
 * without groups, | a new encoder. A barrier before each but an encoder's first. */
static void
lx_chain(struct kh_ctx *c, const char *p, uint32_t times)
{
   lx_begin();
   lx_compute(c);
   for (bool first = true; times--;)
      for (const char *l = p; *l; l++) {
         if (*l == '|') {
            lx_encoder_end();
            lx_compute(c);
            first = true;
            continue;
         }
         if (!first)
            lx_order();
         first = false;
         switch (*l) {
         case 'a': lx_dispatch(35, 1); break;
         case 's': lx_dispatch(45, 1); break;
         case 'n': lx_nothing(c, 35); break;
         case 'N': lx_nothing(c, 45); break;
         }
      }
   lx_encoder_end();
}

/* The slots of commits before are used again by commits where Metal leaves
 * samples out: none of the old times may turn up, no work may be lost. */
static void
lx_reuse(void)
{
   struct kh_ctx *c = lx_open(LX_CTX, 160ull << 20, 780);
   kosm_host_lens_set(H, KOSM_HOST_LENS_DEEP, c->pid);
   uint64_t no = 0;
   uint32_t rows = 0;
   for (uint32_t round = 0; round < 12; round++) {
      /* many in flight: every slot there is has every counter written */
      for (uint32_t kind = 0; kind < 2; kind++) {
         lx_chain(c, kind ? "an" : "a", kind ? 60 : 120);
         lx_write(c, 0);
         for (uint32_t i = 0; i < 48; i++)
            parts_commit(LX_CTX, ++no, 0);
         rflush_head(LX_CTX);
         lens_wait_done(c, no);
         static struct kosm_host_lens_row pass[KH_LENS_PASSES];
         uint32_t n = 0, sum = 0, commits = 0;
         struct kosm_host_lens_row r;
         while (kosm_host_lens_read(H, &r, 1, NULL)) {
            if (r.kind == KOSM_HOST_LENS_PASS) {
               if (n == KH_LENS_PASSES)
                  fail("lensx: too many rows");
               sum += (uint32_t)r.b;
               pass[n++] = r;
            } else if (r.kind == KOSM_HOST_LENS_COMMIT) {
               for (uint32_t i = 0; i < n; i++)
                  if (!lx_inside(&pass[i], &r) || (i && pass[i].t[0] < pass[i - 1].t[2])) {
                     fprintf(stderr, "lensx: commit %llu, row %u: %lld..%lld us from its submission\n",
                             r.commit_no, i, (int64_t)(pass[i].t[0] - r.t[2]) / 1000,
                             (int64_t)(pass[i].t[2] - r.t[2]) / 1000);
                     fail("lensx: a time of an earlier commit");
                  }
               /* all of them, or no slot for the commit */
               if (sum + r.op != 120 || (r.op && n) || (n && n != (kind ? 60 : 120))) {
                  fprintf(stderr, "lensx: %u rows of %u dispatches, %u not measured\n", n, sum, r.op);
                  fail("lensx: groups beside a sample left out are lost");
               }
               rows += n;
               commits++;
               n = sum = 0;
            }
         }
         if (commits != 48)
            fail("lensx: commits without a row");
      }
   }
   /* what is joined, and as what */
   static const struct { const char *chain; uint32_t n, count[4], mixed, op; } cases[] = {
      {"ss", 2, {1, 1}, 0, 0},
      {"sns", 2, {1, 2}, 2, 0},
      {"sNs", 2, {1, 2}, 0, 0},
      {"sNNNs", 2, {1, 4}, 0, 0},
      {"Ns", 1, {2}, 0, 0},
      {"sN", 1, {2}, 0, 0},                   /* the encoder's end is left out */
      {"snNN", 1, {4}, 1, 0},
      {"sNsNs", 3, {1, 2, 2}, 0, 0},
      {"s|Ns|s", 3, {1, 2, 1}, 0, 0},         /* and never across encoders */
      {"sN|s", 2, {2, 1}, 0, 0},
      {"N", 0, {0}, 0, 1},                    /* nothing ran at all */
      {"s|N|s", 2, {1, 1}, 0, 1},
   };
   for (uint32_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
      lx_chain(c, cases[i].chain, 1);
      const struct lx_rows *r = lx_run(c);
      bool ok = r->passes == cases[i].n && r->commit.op == cases[i].op;
      for (uint32_t k = 0; ok && k < r->passes; k++)
         ok = r->pass[k].b == cases[i].count[k] && r->pass[k].a == LX_SLOW &&
              r->pass[k].op == (cases[i].mixed >> k & 1 ? KOSM_HOST_LENS_PASS_MIXED : 0) &&
              r->pass[k].t[2] - r->pass[k].t[0] > 1000;
      if (ok)
         continue;
      fprintf(stderr, "lensx: %s: %u rows, %u not measured\n", cases[i].chain, r->passes, r->commit.op);
      for (uint32_t k = 0; k < r->passes; k++)
         fprintf(stderr, "  %#x: %llu dispatches, op %u, shader %llx, %llu ns\n", r->pass[k].what,
                 r->pass[k].b, r->pass[k].op, r->pass[k].a, r->pass[k].t[2] - r->pass[k].t[0]);
      fail("lensx: groups beside a sample left out");
   }
   ctx_close_at(LX_CTX, 780);
   printf("PASS lensx reuse: %llu commits over the same slots, %u rows, each in its own\n", no, rows);
}

/* The helper's own dispatches are in no group, or the row says so. */
static void
lx_own(void)
{
   if (!(H->dp->caps.features & KOSM_FEATURE_MULTI_DRAW)) {
      puts("SKIP lensx own: no multi draws");
      return;
   }
   struct kh_ctx *c = lx_open(LX_CTX, 160ull << 20, 742);
   kosm_host_lens_set(H, KOSM_HOST_LENS_DEEP, c->pid);
   for (uint32_t apart = 0; apart < 2; apart++) {
      lx_begin();
      lx_compute(c);
      lx_dispatch(45, 1);
      if (apart)
         lx_order();
      lx_prepare(c);
      if (apart)
         lx_order();
      lx_dispatch(45, 1);
      lx_encoder_end();
      if (apart)
         LX_EXPECT(lx_run(c), "a prepare between barriers", 0, 1, 1);
      else
         LX_EXPECT(lx_run(c), "a prepare beside dispatches", KOSM_HOST_LENS_PASS_HELPER, 2);
   }
   lx_begin();
   lx_compute(c);
   lx_prepare(c);
   lx_dispatch(45, 1);
   lx_order();
   lx_dispatch(45, 1);
   lx_encoder_end();
   const struct lx_rows *r = lx_run(c);
   if (r->passes != 2 || r->pass[0].op != KOSM_HOST_LENS_PASS_HELPER || r->pass[1].op)
      fail("lensx: a prepare first in the encoder");
   lx_begin();
   lx_compute(c);
   lx_prepare(c);
   lx_encoder_end();
   r = lx_run(c);
   if (r->passes || r->commit.op || r->commit.b)
      fail("lensx: a row for the helper's own dispatches");
   ctx_close_at(LX_CTX, 742);
   puts("PASS lensx own: multi draws' dispatches apart, or marked");
}

/* The check of a scene's instances likewise. */
static void
lx_builds(void)
{
   if (!(H->dp->caps.features2 & KOSM_FEATURE2_RT_V2)) {
      puts("SKIP lensx builds: no RT v2");
      return;
   }
   rt_open(743);
   lens_objects(rt_ctx);
   const uint32_t size = rt_vertices(KOSM_AS_FORMAT_RGB32_FLOAT, RT_VERTICES, 16);
   const struct kosm_as_geometry g =
      rt_triangle(RT_VERTICES, KOSM_AS_FORMAT_RGB32_FLOAT, 16, size);
   rt_geometries(RT_GEOMETRY, &g, 1, false);
   rt_begin();
   rt_compute();
   rt_build(KOSM_AS2_BOTTOM, 101, 0, 0, 1, RT_GEOMETRY);
   rt_done("a bottom structure");
   rt_instance(0, 0, rt_token(101));
   kosm_host_lens_set(H, KOSM_HOST_LENS_DEEP, rt_ctx->pid);
   lx_read();
   const struct kosm_s_addr a = {.hdr = KOSM_HDR(KOSM_OP_S_ADDR, KOSM_WORDS(a), 0), .table = 32,
      .address = kosm_u64_make(kh_region_get(rt_ctx, 1)->gpu + LENS_OUTPUT)};
   const struct kosm_s_table t = {.hdr = KOSM_HDR(KOSM_OP_S_COMPUTE_TABLE, KOSM_WORDS(t), 0),
                                  .table = 32};
   const struct kosm_s_dispatch d = {.hdr = KOSM_HDR(KOSM_OP_S_DISPATCH, KOSM_WORDS(d), 0),
                                     .grid = {64, 1, 1}, .local = {64, 1, 1}};
   for (uint32_t apart = 0; apart < 2; apart++) {
      rt_begin();
      rt_compute();
      rt_put(&a, sizeof(a));
      rt_put(&t, sizeof(t));
      rt_word(KOSM_OP_S_COMPUTE_PIPELINE, 35);
      rt_put(&d, sizeof(d));
      if (apart)
         rt_barrier(KOSM_BARRIER_ENCODER_STAGES, MTL_STAGE_DISPATCH, RT_STAGE_AS);
      rt_build(KOSM_AS2_TOP, 102, 0, 0, 1, RT_INSTANCES);
      if (apart)
         rt_barrier(KOSM_BARRIER_ENCODER_STAGES, RT_STAGE_AS, MTL_STAGE_DISPATCH);
      rt_word(KOSM_OP_S_COMPUTE_PIPELINE, 35);
      rt_put(&d, sizeof(d));
      rt_done("a top structure");
      if (apart)
         LX_EXPECT(lx_read(), "a build between barriers", 0, 1, 1);
      else
         LX_EXPECT(lx_read(), "a build beside dispatches", KOSM_HOST_LENS_PASS_HELPER, 2);
   }
   ctx_close_at(RT_CTX, 743);
   puts("PASS lensx builds: the check of instances apart, or marked");
}

static void
lx_put_back(struct kh_lens_counters *p)
{
   atomic_fetch_sub_explicit(&p->refs, 1, memory_order_release);
}

/* A heap that Metal refuses is asked for again, now and then, and hides none
 * there is. */
static void
lx_heaps(void)
{
   enum { MOST = 64 };
   struct kh_ctx *c = lx_open(LX_CTX, 160ull << 20, 744);
   void *all[MOST];
   uint32_t n = 0;
   while (n < MOST && (all[n] = kh_x_new_counter_heap(H->device, 8)))
      n++;
   if (!n || n == MOST) {
      printf("SKIP lensx heaps: Metal refused none of %u\n", n);
      while (n)
         mtl_release(all[--n]);
      return;
   }
   lx_begin();
   lx_compute(c);
   lx_dispatch(35, 1);
   lx_encoder_end();
   kosm_host_lens_set(H, KOSM_HOST_LENS_DEEP, c->pid);
   const struct lx_rows *r = lx_run(c);
   if (r->passes || r->commit.op != 1)
      fail("lensx: a heap although Metal has none");
   if (H->lens.heap_wait != 16)
      fail("lensx: not sixteen commits to the next attempt");
   /* its time has not come, then it has */
   for (uint32_t i = 0; i < 2000; i++)
      if (kh_lens_take(H))
         fail("lensx: a heap although Metal has none");
   if (H->lens.heap_step < 1024 || H->lens.heap_step > 2048)
      fail("lensx: too many or too few attempts");
   for (uint32_t i = 0; i < n; i++)
      mtl_release(all[i]);
   uint32_t takes = 1;
   struct kh_lens_counters *p[KH_LENS_HEAP_SLOTS], *q;
   while (!(p[0] = kh_lens_take(H)) && takes <= 2048)
      takes++;
   if (!p[0] || H->lens.heap_step || H->lens.heap_wait)
      fail("lensx: no heap although Metal has some again");
   /* That one serves four more commits, and no sixth: another is refused.
    * Then one is idle, behind empty slots. */
   for (n = 0; n < MOST && (all[n] = kh_x_new_counter_heap(H->device, 8)); n++)
      ;
   for (uint32_t i = 1; i < KH_LENS_HEAP_SLOTS; i++)
      if (!(p[i] = kh_lens_take(H)) || p[i]->heap != p[0]->heap || p[i]->base == p[0]->base)
         fail("lensx: a heap is not shared");
   if (kh_lens_take(H))
      fail("lensx: a second heap although Metal has none");
   os_unfair_lock_lock(&H->lens.lock);
   if (H->lens.pool[0] != p[0] || H->lens.pool[KH_LENS_HEAP_SLOTS])
      fail("lensx: a refused slot stays taken");
   H->lens.pool[0] = NULL;
   H->lens.pool[KH_LENS_SLOTS - 1] = p[0];
   os_unfair_lock_unlock(&H->lens.lock);
   lx_put_back(p[0]);
   if ((q = kh_lens_take(H)) != p[0])
      fail("lensx: the idle slot is not found");
   lx_put_back(q);
   if (lx_run(c)->passes != 1)
      fail("lensx: the idle heap is not used");
   while (n)
      mtl_release(all[--n]);
   for (uint32_t i = 1; i < KH_LENS_HEAP_SLOTS; i++)
      lx_put_back(p[i]);
   ctx_close_at(LX_CTX, 744);
   printf("PASS lensx heaps: refused ones asked for again (after %u), idle ones found\n", takes);
}

/* Many threads at once, each with a commit: never more than four heaps, also
 * with those a deep before still has, and no counter twice. */
enum { LX_CROWD = 24 };
static pthread_mutex_t lx_gate = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t lx_opened = PTHREAD_COND_INITIALIZER;
static bool lx_go;

static void *
lx_taker(void *out)
{
   pthread_mutex_lock(&lx_gate);
   while (!lx_go)
      pthread_cond_wait(&lx_opened, &lx_gate);
   pthread_mutex_unlock(&lx_gate);
   *(struct kh_lens_counters **)out = kh_lens_take(H);
   return NULL;
}

static uint32_t
lx_rush(struct kh_lens_counters **got)
{
   pthread_t t[LX_CROWD];
   lx_go = false;
   for (uint32_t i = 0; i < LX_CROWD; i++)
      if (pthread_create(&t[i], NULL, lx_taker, &got[i]))
         fail("lensx: threads");
   usleep(1000);
   pthread_mutex_lock(&lx_gate);
   lx_go = true;
   pthread_cond_broadcast(&lx_opened);
   pthread_mutex_unlock(&lx_gate);
   uint32_t n = 0;
   for (uint32_t i = 0; i < LX_CROWD; i++) {
      pthread_join(t[i], NULL);
      n += got[i] != NULL;
   }
   return n;
}

static void
lx_crowd(void)
{
   uint32_t most = 0, taken = 0;
   for (uint32_t round = 0; round < 50; round++) {
      struct kh_lens_counters *got[2 * LX_CROWD] = {0};
      struct kh_lens_heap *heaps[2 * LX_CROWD];
      uint32_t n = 0;
      kosm_host_lens_set(H, KOSM_HOST_LENS_DEEP, 0);
      taken += lx_rush(got);
      kosm_host_lens_set(H, KOSM_HOST_LENS_OFF, 0);
      kosm_host_lens_set(H, KOSM_HOST_LENS_DEEP, 0);
      taken += lx_rush(got + LX_CROWD);
      for (uint32_t i = 0; i < 2 * LX_CROWD; i++) {
         if (!got[i])
            continue;
         uint32_t k = 0;
         while (k < n && heaps[k] != got[i]->heap)
            k++;
         if (k == n)
            heaps[n++] = got[i]->heap;
         for (uint32_t j = 0; j < i; j++)
            if (got[j] && got[j]->heap == got[i]->heap && got[j]->base == got[i]->base)
               fail("lensx: two commits with the same counters");
      }
      if (n > most)
         most = n;
      if (n > 4)
         fail("lensx: more than four heaps");
      for (uint32_t i = 0; i < 2 * LX_CROWD; i++)
         kh_lens_put(got[i]);
      kosm_host_lens_set(H, KOSM_HOST_LENS_OFF, 0);
   }
   if (!most || taken < 50)
      fail("lensx: no heaps");
   printf("PASS lensx crowd: %u threads at once, at most %u heaps\n", LX_CROWD, most);
}

static void
lx_queue_event(uint32_t ctx, uint32_t queue, uint32_t event)
{
   const struct kosm_queue_event w = {
      KOSM_HDR(KOSM_OP_QUEUE_WAIT, KOSM_WORDS(w), queue), event, kosm_u64_make(1)};
   rstage(ctx, &w, sizeof(w));
}

static void
lx_commit(uint32_t ctx, uint32_t queue, uint64_t no)
{
   const uint32_t rec[6] = {KOSM_HDR(KOSM_OP_COMMIT, 6, queue), 0, (uint32_t)no, 0, 1, 0};
   rstage(ctx, rec, sizeof(rec));
}

static void *
lx_event(struct kh_ctx *c, uint32_t id)
{
   const struct kosm_create_sync e = {
      KOSM_HDR(KOSM_OP_CREATE_SYNC, KOSM_WORDS(e), KOSM_SYNC_SHARED_EVENT), id, 0, 0};
   rput(c->index, &e, sizeof(e));
   ctx_consumed(c->index);
   return mtl_retain(kh_obj_get(c, id, KH_SHARED_EVENT)->mtl);
}

static bool
lx_detached(uint32_t ctx)
{
   pthread_mutex_lock(&H->ctx_lock);
   const bool gone = !H->ctx[ctx];
   pthread_mutex_unlock(&H->ctx_lock);
   return gone;
}

/* A close with work running is nothing to report. One that waited in vain
 * says what hangs, and who closes many at once gets one list a second. */
static void
lx_close(void)
{
   kosm_host_lens_set(H, KOSM_HOST_LENS_LIGHT, 0);
   lx_begin();
   for (uint32_t i = 0; i < 5; i++) {
      struct kh_ctx *c = ctx_open_at(LX_CTX, 160ull << 20, 750 + i, 8u << 20);
      lx_write(c, 0);
      void *event = lx_event(c, 1);
      lx_queue_event(LX_CTX, 0, 1);
      lx_commit(LX_CTX, 0, 1);
      rflush_head(LX_CTX);
      WAIT("lensx submitted", atomic_load(&c->q[0].submitted_seq) == 1);
      x_close_pub(LX_CTX, 750 + i);
      kosm_host_kick(H);
      WAIT("lensx detached", lx_detached(LX_CTX));
      usleep(5000);
      kh_x_signal_event_cpu(event, 1);
      WAIT("lensx closed", ld32(&kb->ctx[LX_CTX].closed) == 750 + i);
      mtl_release(event);
      lx_n = 0;
      lx_begin();
   }
   if (atomic_load(&lens_lines))
      fail("lensx: a healthy close was reported");

   /* queue 1 first with 16 that end in time, then 0 with 3 that hang, and 2
    * more of 1 that do too */
   struct kh_ctx *c[2];
   void *event[2][2];
   for (uint32_t i = 0; i < 2; i++) {
      const uint32_t at = LX_CTX + i;
      c[i] = ctx_open_at(at, (160ull + 32 * i) << 20, 760, 8u << 20);
      lx_begin();
      lx_write(c[i], 0);
      event[i][0] = lx_event(c[i], 1);
      event[i][1] = lx_event(c[i], 2);
      lx_queue_event(at, 1, 2);
      for (uint32_t no = 1; no <= 16; no++)
         lx_commit(at, 1, no);
      rflush_head(at);
      WAIT("lensx submitted", atomic_load(&c[i]->q[1].submitted_seq) == 16);
      lx_queue_event(at, 0, 1);
      for (uint32_t no = 1; no <= 3; no++)
         lx_commit(at, 0, no);
      rflush_head(at);
      WAIT("lensx submitted", atomic_load(&c[i]->q[0].submitted_seq) == 3);
      lx_queue_event(at, 1, 1);
      lx_commit(at, 1, 17);
      lx_commit(at, 1, 18);
      rflush_head(at);
      WAIT("lensx submitted", atomic_load(&c[i]->q[1].submitted_seq) == 18);
   }
   for (uint32_t i = 0; i < 2; i++)
      x_close_pub(LX_CTX + i, 760);
   kosm_host_kick(H);
   usleep(50000);
   for (uint32_t i = 0; i < 2; i++)
      kh_x_signal_event_cpu(event[i][1], 1);
   for (uint32_t i = 0; i < 2; i++)
      WAIT("lensx closed in vain", ld32(&kb->ctx[LX_CTX + i].closed) == 760);
   const uint32_t ctx = atomic_load(&lens_order[0]) >> 24;
   static const uint32_t want[] = {1, 2, 3, 1u << 16 | 17, 1u << 16 | 18};
   if (atomic_load(&lens_lines) != 5 || (ctx != LX_CTX && ctx != LX_CTX + 1))
      fail("lensx: not one list of what hangs");
   for (uint32_t i = 0; i < 5; i++)
      if (atomic_load(&lens_order[i]) != (ctx << 24 | want[i]))
         fail("lensx: not what hangs first, the oldest first");
   for (uint32_t i = 0; i < 2; i++) {
      kh_x_signal_event_cpu(event[i][0], 1);
      for (uint32_t k = 0; k < 1000 && (ld(&c[i]->q[0].done_upto) < 3 || ld(&c[i]->q[1].done_upto) < 18 ||
                                        atomic_load(&c[i]->callbacks)); k++)
         usleep(5000);
      if (ld(&c[i]->q[0].done_upto) != 3 || ld(&c[i]->q[1].done_upto) != 18)
         fail("lensx: the work that hung did not end");
      mtl_release(event[i][0]);
      mtl_release(event[i][1]);
   }
   puts("PASS lensx close: healthy ones silent, the queue that hangs first, one list a second");
}

static bool
lx_listed(struct kh_ctx *c, uint64_t no)
{
   os_unfair_lock_lock(&c->lens_lock);
   const bool listed = c->lens_newest && c->lens_newest->summary.no == no;
   os_unfair_lock_unlock(&c->lens_lock);
   return listed;
}

/* A commit is watched as it was begun. The encode thread is held by a build
 * of a pipeline while the level changes. */
static void
lx_switch(void)
{
   struct kh_ctx *c = lx_open(LX_CTX, 160ull << 20, 745);
   void *event = lx_event(c, 1);
   uint64_t no = 0;
   /* level at the begin; at the submission; at the completion; rows */
   static const struct { uint32_t begin, held, run; bool deep; } cases[] = {
      {KOSM_HOST_LENS_LIGHT, KOSM_HOST_LENS_OFF, KOSM_HOST_LENS_LIGHT, false},
      {KOSM_HOST_LENS_LIGHT, KOSM_HOST_LENS_OFF, KOSM_HOST_LENS_OFF, false},
      {KOSM_HOST_LENS_LIGHT, KOSM_HOST_LENS_DEEP, KOSM_HOST_LENS_DEEP, false},
      {KOSM_HOST_LENS_DEEP, KOSM_HOST_LENS_LIGHT, KOSM_HOST_LENS_LIGHT, false},
      {KOSM_HOST_LENS_DEEP, KOSM_HOST_LENS_DEEP, KOSM_HOST_LENS_LIGHT, true},
      {KOSM_HOST_LENS_DEEP, KOSM_HOST_LENS_DEEP, KOSM_HOST_LENS_OFF, true},
      {KOSM_HOST_LENS_DEEP, KOSM_HOST_LENS_DEEP, KOSM_HOST_LENS_DEEP, true},
   };
   for (uint32_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
      kosm_host_lens_set(H, KOSM_HOST_LENS_OFF, 0);
      lx_read();
      kosm_host_pipeline_test_hold_ms = 150;
      pipe_submit_compute(LX_CTX, 60 + i, 34);
      lx_begin();
      lx_compute(c);
      lx_dispatch(60 + i, 1);
      lx_order();
      lx_dispatch(60 + i, 1);
      lx_encoder_end();
      lx_write(c, 0);
      kosm_host_lens_set(H, cases[i].begin, c->pid);
      parts_wait_event(LX_CTX, ++no);
      parts_commit(LX_CTX, no, 0);
      rflush_head(LX_CTX);
      usleep(75000);
      if (atomic_load(&c->q[0].submitted_seq) >= no)
         fail("lensx: the encode thread was not held");
      kosm_host_lens_set(H, cases[i].held, c->pid);
      kosm_host_pipeline_test_hold_ms = 0;
      WAIT("lensx: a commit that runs in the list", lx_listed(c, no));
      /* the last one: to another process' depth */
      kosm_host_lens_set(H, cases[i].run, c->pid + 1);
      kh_x_signal_event_cpu(event, no);
      lens_wait_done(c, no);
      const struct lx_rows *r = lx_read();
      if (r->commits != 1 || r->commit.commit_no != no || !r->commit.t[0] || !r->commit.t[1] ||
          !r->commit.t[2] || !r->commit.t[3] || r->commit.b != 2)
         fail("lensx: a commit watched from its begin has no whole row");
      if (r->passes != (cases[i].deep ? 2 : 0) || r->commit.op) {
         fprintf(stderr, "lensx: case %u: %u rows, %u not measured\n", i, r->passes, r->commit.op);
         fail("lensx: wrong number of unmeasured passes after a switch");
      }
   }
   kosm_host_lens_set(H, KOSM_HOST_LENS_OFF, 0);
   parts_commit(LX_CTX, ++no, 0);
   rflush_head(LX_CTX);
   lens_wait_done(c, no);
   if (lx_read()->commits)
      fail("lensx: a row when off");
   mtl_release(event);
   ctx_close_at(LX_CTX, 745);
   puts("PASS lensx switch: whole rows and true counts across every change of level");
}

static _Atomic bool lx_stop;

static void *
lx_pusher(void *ctx)
{
   while (!atomic_load(&lx_stop))
      kh_lens_skip(ctx, 0, 0, 0, 0, 0, 1);
   return NULL;
}

/* A commit's rows are published in one go: no other thread's between them. */
static void
lx_whole(void)
{
   enum { N = 200, ROUNDS = 20 };
   struct kh_ctx *c = lx_open(LX_CTX, 160ull << 20, 746);
   lx_begin();
   lx_compute(c);
   for (uint32_t i = 0; i < N; i++) {
      lx_dispatch(35, 1);
      lx_order();
   }
   lx_encoder_end();
   lx_write(c, 0);
   kosm_host_lens_set(H, KOSM_HOST_LENS_DEEP, c->pid);
   pthread_t t;
   if (pthread_create(&t, NULL, lx_pusher, c))
      fail("lensx: pusher");
   static struct kosm_host_lens_row rows[4096];
   for (uint32_t no = 1; no <= ROUNDS; no++) {
      parts_commit(LX_CTX, no, 0);
      rflush_head(LX_CTX);
      uint32_t passes = 0;
      const uint64_t t0 = now_ns();
      for (bool done = false; !done;) {
         const uint32_t n = kosm_host_lens_read(H, rows, 4096, NULL);
         for (uint32_t i = 0; i < n; i++) {
            if (rows[i].kind == KOSM_HOST_LENS_PASS)
               passes++;
            else if (rows[i].kind == KOSM_HOST_LENS_COMMIT)
               done = true;
            else if (passes && !done)
               fail("lensx: another row among a commit's");
         }
         if (now_ns() - t0 > WAIT_NS)
            fail("lensx: no COMMIT row");
      }
      if (passes != N)
         fail("lensx: rows missing");
   }
   atomic_store(&lx_stop, true);
   pthread_join(t, NULL);
   ctx_close_at(LX_CTX, 746);
   printf("PASS lensx whole: %u times %u rows with no other between them\n", ROUNDS, N + 1);
}

static void
lx_show_wait(void *user, uint32_t mapping, uint32_t width, uint32_t height,
             uint32_t pitch, uint32_t format, uint64_t seq, void *event, uint64_t value)
{
   if (event)
      mtl_release(event);
   kosm_host_shown(H, seq, 1);
}

/* A K_SHOW that is turned away leaves only the answer, which knows no more
 * than its number. */
static void
lx_shows(void)
{
   struct kh_ctx *c = ctx_open_at(LX_CTX, 160ull << 20, 747, 8u << 20);
   kosm_host_lens_set(H, KOSM_HOST_LENS_LIGHT, 0);
   struct kosm_k_show_wait w = {
      .show = {KOSM_HDR(KOSM_OP_K_SHOW, KOSM_WORDS(w), KOSM_SHOW_WAIT_COMMIT),
               7, 64, 64, 256, KH_SHOW_BGRA8, {0}},
      .wait_ctx = LX_CTX, .wait_open_serial = c->open_serial, .wait_commit_no = kosm_u64_make(1),
   };
   for (uint32_t i = 0; i < 5; i++) {
      struct kosm_k_show_wait r = w;
      switch (i) {
      case 0: r.show.width = 0; break;
      case 1: r.show.pitch = 16; break;
      case 2: r.wait_ctx = KOSM_MAX_CONTEXTS; break;
      case 3: r.pad = 1; break;
      }
      r.show.seq = kosm_u64_make(++show_seq);
      kput_raw(&r, sizeof(r));
      WAIT("lensx answered", ld(&kb->shown_seq) >= show_seq);
      struct kosm_host_lens_row rows[8];
      const uint32_t n = kosm_host_lens_read(H, rows, 8, NULL);
      const bool good = i == 4;
      if (!n || n != (good ? 2u : 1u) || rows[n - 1].kind != KOSM_HOST_LENS_SHOWN ||
          rows[n - 1].a != show_seq || rows[n - 1].b != good ||
          rows[n - 1].pid != (good ? c->pid : 0) || rows[n - 1].commit_no != good) {
         fprintf(stderr, "lensx: show %u: %u rows, the last of kind %u, %llu, %llu, pid %u\n", i, n,
                 n ? rows[n - 1].kind : 0, n ? rows[n - 1].a : 0, n ? rows[n - 1].b : 0,
                 n ? rows[n - 1].pid : 0);
         fail("lensx: the answer to a show");
      }
      if (good && (rows[0].kind != KOSM_HOST_LENS_SHOW || rows[0].b != 7 || rows[0].pid != c->pid ||
                   !rows[0].t[0] || rows[0].t[0] > rows[1].t[0]))
         fail("lensx: an accepted show");
   }
   ctx_close_at(LX_CTX, 747);
   puts("PASS lensx shows: four turned away without a SHOW row, one accepted");
}

/* Two contexts share one of the guest's own surfaces. Use the real kernel
 * ring, region pins, texture creation, encoders and display callbacks. */
static void
lx_surface_new(uint32_t id)
{
   uint64_t table = (256ull + id) << 20;
   const struct kosm_region_piece piece = {
      .gpa = kosm_u64_make(table + KOSM_HOST_PAGE), .pages = 1,
   };
   memcpy(ram + table, &piece, sizeof(piece));
   const struct kosm_k_surface_new s = {
      .hdr = KOSM_HDR(KOSM_OP_K_SURFACE_NEW, KOSM_WORDS(s), 0),
      .surface = id, .width = 64, .height = 64, .pitch = 256,
      .format = KH_SHOW_BGRA8, .size = KOSM_HOST_PAGE,
      .pieces = 1, .table = kosm_u64_make(table),
   };
   kput_raw(&s, sizeof(s));
}

static void
lx_surface_texture(struct kh_ctx *c, uint32_t region, uint32_t id, bool imported)
{
   const struct kosm_k_region_new r = {
      .hdr = KOSM_HDR(KOSM_OP_K_REGION_NEW, KOSM_WORDS(r), c->index),
      .region = region, .serial = region, .kind = KOSM_REGION_SURFACE,
      .flags = imported ? KOSM_REGION_IMPORTED : 0, .size = KOSM_HOST_PAGE,
      .mapping_id = KOSM_SURFACE_OWN | id, .width = 64, .height = 64,
      .pitch = 256, .format = KH_SHOW_BGRA8,
   };
   kput_raw(&r, sizeof(r));
   if (!kh_region_get(c, region) || atomic_load(&c->regions_hi) <= region)
      fail("lensx: surface region");
   const struct kosm_create_texture t = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_TEXTURE, KOSM_WORDS(t), 0),
      .id = region + 34, .serial = 1, .type = MTL_TEXTURE_TYPE_2D,
      .pixel_format = KH_SHOW_BGRA8, .width = 64, .height = 64,
      .depth = 1, .layers = 1, .levels = 1, .samples = 1,
      /* Binding a sampleable import with ShaderWrite usage is still a read. */
      .usage = imported ? 7 : 5, .memory = {region, 0},
   };
   rput(c->index, &t, sizeof(t));
   ctx_consumed(c->index);
   if (ctx_dead(c) || !kh_obj_get(c, t.id, KH_TEXTURE))
      fail("lensx: surface texture");
}

static void
lx_surface_show(uint32_t id, const struct kh_ctx *producer, uint64_t no,
                const struct kh_ctx *wait_ctx, uint64_t wait_no)
{
   struct kosm_k_show_wait w = {
      .show = {.hdr = KOSM_HDR(KOSM_OP_K_SHOW, KOSM_WORDS(w.show), 0),
               .mapping_id = KOSM_SURFACE_OWN | id, .width = 64, .height = 64,
               .pitch = 256, .format = KH_SHOW_BGRA8, .seq = kosm_u64_make(++show_seq)},
   };
   if (wait_ctx) {
      w.show.hdr = KOSM_HDR(KOSM_OP_K_SHOW, KOSM_WORDS(w), KOSM_SHOW_WAIT_COMMIT);
      w.wait_ctx = wait_ctx->index;
      w.wait_open_serial = wait_ctx->open_serial;
      w.wait_commit_no = kosm_u64_make(wait_no);
   }
   kput_raw(&w, wait_ctx ? sizeof(w) : sizeof(w.show));
   WAIT("lensx surface shown", ld(&kb->shown_seq) == show_seq);
   struct kosm_host_lens_row rows[3];
   if (kosm_host_lens_read(H, rows, 3, NULL) != 2 ||
       rows[0].kind != KOSM_HOST_LENS_SHOW || rows[0].b != w.show.mapping_id ||
       rows[1].kind != KOSM_HOST_LENS_SHOWN || rows[1].b != 1)
      fail("lensx: missing accepted surface show");
   for (unsigned i = 0; i < 2; i++) {
      const struct kosm_host_lens_row *r = &rows[i];
      if (r->a != show_seq || r->commit_no != no || r->queue ||
          r->pid != (producer ? producer->pid : 0) ||
          r->ctx != (producer ? producer->index : 0) ||
          r->open_serial != (producer ? producer->open_serial : 0))
         fail("lensx: wrong surface producer on SHOW or SHOWN");
   }
}

/* Submit the stream just built, check every SURF row and return its write
 * generation. A second stream deliberately touches the same surfaces. */
static uint64_t
lx_surface_commit(struct kh_ctx *c, uint64_t no, uint32_t written, uint32_t write_flags,
                  uint64_t read_gen, bool inferred, bool twice)
{
   lx_write(c, 0);
   if (twice) {
      const uint32_t rec[8] = {KOSM_HDR(KOSM_OP_COMMIT, 8, 1u << 4), 0, (uint32_t)no, 0,
                               1, 0, 1, 0};
      rput(c->index, rec, sizeof(rec));
   } else {
      send_commit(c->index, 0, no, true);
   }
   lens_wait_done(c, no);
   struct kosm_host_lens_row r;
   uint64_t gen = 0;
   unsigned reads = 0, writes = 0;
   while (kosm_host_lens_read(H, &r, 1, NULL)) {
      if (!kh_lens_config(H))
         fail("lensx: rows with Lens off");
      if (r.kind != KOSM_HOST_LENS_SURF)
         continue;
      if (r.pid != c->pid || r.ctx != c->index || r.open_serial != c->open_serial ||
          r.queue || r.commit_no != no || !r.t[0] || !r.b)
         fail("lensx: SURF identity");
      if (r.what == KOSM_HOST_LENS_SURF_WRITE) {
         if (r.a != (KOSM_SURFACE_OWN | written) || r.op != write_flags)
            fail("lensx: SURF write");
         gen = r.b;
         writes++;
      } else if (r.what == KOSM_HOST_LENS_SURF_READ) {
         if (r.a != (KOSM_SURFACE_OWN | 11) || r.b != read_gen ||
             r.op != (KOSM_HOST_LENS_SURF_IMPORTED |
                      (inferred ? KOSM_HOST_LENS_SURF_INFERRED : 0)))
            fail("lensx: SURF read");
         reads++;
      } else {
         fail("lensx: SURF kind");
      }
   }
   if (writes != !!written || reads != !!read_gen)
      fail("lensx: missing or repeated SURF row");
   return gen;
}

static void
lx_surfaces(void)
{
   struct kh_ctx *a = ctx_open_at(LX_CTX, 160ull << 20, 781, 8u << 20);
   struct kh_ctx *b = ctx_open_at(LX_CTX + 1, 192ull << 20, 782, 8u << 20);
   if (ld32(&H->dp->lens_level))
      fail("lensx: initial level");
   lx_surface_new(11);
   lx_surface_new(12);
   lx_surface_texture(a, 2, 11, false);
   lx_surface_texture(b, 2, 12, false);
   lx_surface_texture(b, 3, 11, true);
   lx_surface_texture(b, 4, 11, true); /* another import of the same mapping */
   const struct kosm_create_view view = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_VIEW, KOSM_WORDS(view), 0),
      .id = 39, .serial = 1, .texture = 37, .view_type = VK_IMAGE_VIEW_TYPE_2D,
      .pixel_format = KH_SHOW_BGRA8, .samples = 1, .num_levels = 1, .num_layers = 1,
      .swizzle = {0, 1, 2, 3},
   };
   rput(b->index, &view, sizeof(view));
   ctx_consumed(b->index);
   if (ctx_dead(b) || !kh_obj_get(b, view.id, KH_TEXTURE))
      fail("lensx: imported surface view");
   lx_begin();
   lx_render(false);
   lx_surface_commit(a, 1, 0, 0, 0, false, false);
   send_wait_ctx(b->index, 0, a->index, 0, a->open_serial, 1, 0, true);
   ctx_read(b->index);
   struct kosm_host_lens_row row;
   if (H->lens.surf_gen || a->q[0].lens_slots || b->q[0].thread_started ||
       kosm_host_lens_read(H, &row, 1, NULL))
      fail("lensx: state or work with Lens off");

   kosm_host_lens_set(H, KOSM_HOST_LENS_LIGHT, 0);
   if (ld32(&H->dp->lens_level) != KOSM_HOST_LENS_LIGHT)
      fail("lensx: light hint");
   lx_begin();
   lx_render(false);
   lx_render(false);
   lx_surface_commit(a, 2, 0, 0, 0, false, true);
   if (H->lens.surf_gen != 1)
      fail("lensx: light did not remember one write");
   lx_surface_show(11, a, 2, NULL, 0);

   kosm_host_lens_set(H, KOSM_HOST_LENS_DEEP, 0);
   if (ld32(&H->dp->lens_level) != KOSM_HOST_LENS_DEEP)
      fail("lensx: deep hint");
   struct kh_region unmapped = {0};
   struct kh_lens_commit empty = {.deep = true};
   kh_lens_surface(&a->q[0], &empty, &unmapped, KOSM_HOST_LENS_SURF_WRITE, false);
   if (empty.wrote_output || empty.access_count || H->lens.surf_gen != 1)
      fail("lensx: zero mapping recorded as a writer");
   send_wait_ctx(b->index, 0, a->index, 0, a->open_serial, 2, 0, true);
   ctx_read(b->index);
   if (b->q[0].thread_started || atomic_load(&a->q[0].show_wait_max) ||
       !kosm_host_lens_read(H, &row, 1, NULL) || row.kind != KOSM_HOST_LENS_WAIT ||
       row.a != ((uint64_t)a->index << 48 | a->open_serial) || row.b != 2 ||
       row.ctx != b->index || row.pid != b->pid || row.open_serial != b->open_serial ||
       row.commit_no != 1 || row.queue || !row.t[0] || kosm_host_lens_read(H, &row, 1, NULL))
      fail("lensx: completed producer must give one WAIT and no Metal work");

   const struct kosm_s_copy_texture copy = {
      .hdr = KOSM_HDR(KOSM_OP_S_COPY_TEXTURE, KOSM_WORDS(copy), 0),
      .src = 37, .dst = 36, .size = {64, 64, 1},
   };
   lx_begin();
   lx_word(KOSM_OP_S_COMPUTE_BEGIN, 0);
   lx_put(&copy, sizeof(copy));
   lx_encoder_end();
   if (lx_surface_commit(b, 1, 12, 0, 1, false, true) != 2)
      fail("lensx: copy generation");
   lx_surface_show(12, b, 1, NULL, 0);
   lx_surface_show(12, b, 1, a, 0); /* a zero wait still needs the last writer */
   lx_surface_show(12, a, 2, a, 2); /* the kernel's wait wins */
   lx_begin();
   lx_render(false);
   lx_surface_commit(b, 2, 12, 0, 0, false, false); /* already read explicitly */

   struct kosm_s_copy_buffer_texture upload = {
      .hdr = KOSM_HDR(KOSM_OP_S_COPY_BUFFER_TEXTURE, KOSM_WORDS(upload), 0),
      .buffer = {1, LX_COPY}, .stride = 256, .texture = 36, .size = {64, 64, 1},
   };
   lx_begin();
   lx_word(KOSM_OP_S_COMPUTE_BEGIN, 0);
   lx_put(&upload, sizeof(upload));
   lx_encoder_end();
   uint64_t gen = lx_surface_commit(a, 3, 11, 0, 0, false, false);
   if (gen != 4)
      fail("lensx: upload generation");
   /* An inferred read from a consumer commit read BEFORE the producer's commit
    * must be skipped without advancing last_seen_gen, leaving gen for the real
    * later consumer commit. */
   struct kh_region *imp11 = kh_region_get(b, 3);
   if (!imp11 || imp11->mapping_id != (KOSM_SURFACE_OWN | 11))
      fail("lensx: imported region 11");
   uint64_t prev_seen = imp11->last_seen_gen;
   struct kh_lens_commit early_read = {.no = 900, .read = 1, .deep = true};
   kh_lens_surface(&b->q[0], &early_read, imp11, KOSM_HOST_LENS_SURF_READ, true);
   if (imp11->last_seen_gen != prev_seen || early_read.access_count != 0 ||
       kosm_host_lens_read(H, &row, 1, NULL))
      fail("lensx: pre-producer inferred read must be skipped without advancing last_seen_gen");
   for (uint32_t i = 0; i < 2; i++) {
      lx_begin();
      lx_render(false);
      lx_surface_commit(b, 3 + i, 12, 0, i == 0 ? gen : 0, true, false);
   }

   const struct kosm_create_argument_table table = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_ARGUMENT_TABLE, KOSM_WORDS(table), 1),
      .id = 32, .max_buffers = 1,
   };
   rput(b->index, &table, sizeof(table));
   const struct kosm_s_texture bind = {
      .hdr = KOSM_HDR(KOSM_OP_S_TEXTURE, KOSM_WORDS(bind), 0), .table = 32, .texture = view.id,
   };
   lx_begin();
   lx_put(&bind, sizeof(bind));
   lx_put(&bind, sizeof(bind));
   lx_render(false);
   lx_surface_commit(b, 5, 12, 0, gen, false, false); /* explicit reads may repeat */
   upload.texture = 37;
   lx_begin();
   lx_word(KOSM_OP_S_COMPUTE_BEGIN, 0);
   lx_put(&upload, sizeof(upload));
   lx_encoder_end();
   lx_surface_commit(b, 6, 11, KOSM_HOST_LENS_SURF_IMPORTED, 0, false, false);
   lx_begin();
   lx_put(&bind, sizeof(bind));
   lx_render(false);
   lx_surface_commit(b, 7, 12, 0, 0, false, false); /* own PID */

   const struct kosm_k_unshow u = {
      .hdr = KOSM_HDR(KOSM_OP_K_UNSHOW, KOSM_WORDS(u), 0), .mapping_id = KOSM_SURFACE_OWN | 12,
   };
   kput_raw(&u, sizeof(u));
   lx_surface_show(12, NULL, 0, NULL, 0);
   lx_surface_show(11, b, 6, NULL, 0);
   ctx_close_at(a->index, 781);
   ctx_close_at(b->index, 782);
   const struct kosm_k_surface_free f = {
      .hdr = KOSM_HDR(KOSM_OP_K_SURFACE_FREE, KOSM_WORDS(f), 0),
      .surface = 11, .free_seq = kosm_u64_make(1),
   };
   kput_raw(&f, sizeof(f));
   WAIT("lensx: surface released", ld(&H->ks->free_done) == 1);
   lx_surface_new(11);
   lx_surface_show(11, NULL, 0, NULL, 0); /* no writer across id reuse */
   kosm_host_lens_set(H, KOSM_HOST_LENS_LIGHT, 1);
   if (ld32(&H->dp->lens_level) != KOSM_HOST_LENS_LIGHT)
      fail("lensx: deep to light");
   kosm_host_lens_set(H, KOSM_HOST_LENS_DEEP + 1, 1);
   if (ld32(&H->dp->lens_level) || kh_lens_config(H))
      fail("lensx: invalid level");
   kosm_host_lens_set(H, KOSM_HOST_LENS_DEEP, 0);
   puts("PASS lensx surfaces: hints, completed WAIT, writes, reads, inference, SHOW and reuse");
}

/* A context refused with more commits handed than the feedback window holds. */
static void
lx_window(void)
{
   enum { LAST = KH_WINDOW + 60 };
   struct kh_ctx *c = lx_open(LX_CTX, 160ull << 20, 748);
   void *event = lx_event(c, 1);
   kosm_host_lens_set(H, KOSM_HOST_LENS_DEEP, c->pid);
   lx_read();
   lx_begin();
   lx_compute(c);
   lx_dispatch(35, 1);
   lx_encoder_end();
   lx_write(c, 0);
   const uint32_t bad = 0xdeadbeef;
   region_write(LX_CTX, 1, 4096, &bad, sizeof(bad));
   lx_queue_event(LX_CTX, 0, 1);
   parts_commit(LX_CTX, 1, 0);
   const struct kosm_queue_event gate = {
      .hdr = KOSM_HDR(KOSM_OP_QUEUE_WAIT_GATE, KOSM_WORDS(gate), 0), .event = 5,
      .value = kosm_u64_make(1)};
   rstage(LX_CTX, &gate, sizeof(gate));
   for (uint32_t no = 2; no <= LAST; no++)
      parts_commit(LX_CTX, no, no == 2 ? 4096 : 0);
   rflush_head(LX_CTX);
   WAIT("lensx all handed", atomic_load(&c->q[0].handed) == LAST);
   WAIT("lensx submitted", atomic_load(&c->q[0].submitted_seq) == 1);
   atomic_store_explicit((_Atomic uint64_t *)(c->block + c->events_offset) + 5, 1,
                         memory_order_release);
   kosm_host_kick(H);
   kh_gate_wake(c);
   WAIT("lensx refused", ctx_dead(c));
   usleep(100000);
   if (ld(&c->q[0].done_upto))
      fail("lensx: the first commit did not wait");
   kh_x_signal_event_cpu(event, 1);
   WAIT("lensx all done", ld(&c->q[0].done_upto) == LAST);
   static bool seen[LAST + 1];
   uint32_t passes = 0, commits = 0;
   struct kosm_host_lens_row r;
   while (kosm_host_lens_read(H, &r, 1, NULL)) {
      passes += r.kind == KOSM_HOST_LENS_PASS;
      if (r.kind != KOSM_HOST_LENS_COMMIT)
         continue;
      if (!r.commit_no || r.commit_no > LAST || seen[r.commit_no] || (r.commit_no == 1) != !r.a)
         fail("lensx: a skipped commit's row");
      seen[r.commit_no] = true;
      commits++;
   }
   if (commits != LAST || passes != 1 || c->lens_newest)
      fail("lensx: not one row for each commit of a refused context");
   mtl_release(event);
   ctx_close_at(LX_CTX, 748);
   printf("PASS lensx window: %u commits of a refused context, a row each\n", commits);
}

/* One commit of three command buffers, the second with a clear only. */
static void
lx_streams(void)
{
   struct kh_ctx *c = lx_open(LX_CTX, 160ull << 20, 749);
   kosm_host_lens_set(H, KOSM_HOST_LENS_DEEP, c->pid);
   lx_read();
   for (uint32_t i = 0; i < 3; i++) {
      lx_begin();
      if (i == 1) {
         lx_render(false);
      } else {
         lx_compute(c);
         lx_dispatch(i ? 45 : 35, 1);
         lx_encoder_end();
      }
      lx_write(c, 4096 * i);
   }
   const uint32_t rec[10] = {KOSM_HDR(KOSM_OP_COMMIT, 10, KOSM_COMMIT_FEEDBACK << 8 | 2u << 4), 0,
                             1, 0, 1, 0, 1, 4096, 1, 8192};
   rput(LX_CTX, rec, sizeof(rec));
   lens_wait_done(c, 1);
   const struct lx_rows *r = lx_read();
   if (r->commits != 1 || r->commit.op || r->commit.b != (1ull << 32 | 2) || r->passes != 3 ||
       r->pass[0].a != LENS_SHADER || r->pass[1].what != (256 | KOSM_HOST_LENS_RENDER) ||
       r->pass[1].b != (64ull << 48 | 64ull << 32) || r->pass[1].a || r->pass[1].op ||
       r->pass[2].a != LX_SLOW)
      fail("lensx: the rows of a commit of three command buffers");
   ctx_close_at(LX_CTX, 749);
   puts("PASS lensx streams: three command buffers in one commit");
}

static void
lx_clear(void)
{
   struct kh_ctx *c = lx_open(LX_CTX, 160ull << 20, 770);
   kosm_host_lens_set(H, KOSM_HOST_LENS_DEEP, c->pid);
   lx_begin();
   lx_render(false);
   const struct lx_rows *r = lx_run(c);
   if (r->passes != 1 || r->commit.op || r->commit.b != 1ull << 32 ||
       r->pass[0].what != KOSM_HOST_LENS_RENDER || r->pass[0].a || r->pass[0].op ||
       r->pass[0].b != (64ull << 48 | 64ull << 32) || !r->pass[0].t[0] ||
       r->pass[0].t[2] < r->pass[0].t[0])
      fail("lensx: a pass that only clears");
   ctx_close_at(LX_CTX, 770);
   puts("PASS lensx clear: a pass without a draw");
}

/* Two processes with the same kernel: the helper builds it once, for the
 * first. The second waits for it, and what it runs is its own. */
static void
lx_shared(void)
{
   const char *src = "#include <metal_stdlib>\nusing namespace metal;\n"
      "kernel void both(device uint *out [[buffer(0)]], uint i [[thread_position_in_grid]]) { out[i] = i; }";
   struct kh_ctx *c[2];
   for (uint32_t i = 0; i < 2; i++)
      c[i] = lx_open(LX_CTX + i, (160ull + 32 * i) << 20, 771);
   kosm_host_lens_set(H, KOSM_HOST_LENS_DEEP, 0);
   lx_read();
   kosm_host_pipeline_test_hold_ms = 100;
   for (uint32_t i = 0; i < 2; i++) {
      pipe_submit_msl_hash(LX_CTX + i, 65536, 50, 51, "both", src, LENS_SHADER + 5);
      pipe_submit_compute(LX_CTX + i, 70 + i, 51);
      ctx_consumed(LX_CTX + i);
   }
   for (uint32_t i = 2; i--;) {
      lx_begin();
      lx_compute(c[i]);
      lx_dispatch(70 + i, 1);
      lx_encoder_end();
      lx_write(c[i], 0);
      parts_commit(LX_CTX + i, 1, 0);
      rflush_head(LX_CTX + i);
   }
   for (uint32_t i = 0; i < 2; i++)
      lens_wait_done(c[i], 1);
   kosm_host_pipeline_test_hold_ms = 0;
   uint32_t builds[2] = {0}, waits[2] = {0}, passes[2] = {0};
   struct kosm_host_lens_row r;
   while (kosm_host_lens_read(H, &r, 1, NULL)) {
      const uint32_t i = r.ctx - LX_CTX;
      if (i > 1 || r.pid != c[i]->pid || r.open_serial != 771)
         fail("lensx: a row of nobody's");
      if (r.kind == KOSM_HOST_LENS_PIPE) {
         if (r.a != LENS_SHADER + 5 || r.b != 70 + i)
            fail("lensx: another's pipeline");
         *(r.what & KOSM_HOST_LENS_PIPE_WAIT ? &waits[i] : &builds[i]) += 1;
      }
      if (r.kind == KOSM_HOST_LENS_PASS)
         passes[i] += r.a == LENS_SHADER + 5 && r.b == 1;
   }
   if (builds[0] != 1 || builds[1] || !waits[1] || passes[0] != 1 || passes[1] != 1)
      fail("lensx: the same pipeline in two processes");
   for (uint32_t i = 0; i < 2; i++)
      ctx_close_at(LX_CTX + i, 771);
   puts("PASS lensx shared: one build, and waits and passes of both processes");
}

/* The guest's own timestamps: what it reads is what it reads without Lens.
 * 46 is its heap, LX_TIMES where it has them resolved to. */
#define LX_TIMES  (3u << 20)
#define LX_STAMPS 64u

static void
lx_heap(uint32_t ctx, uint32_t id, uint32_t count)
{
   const struct kosm_create_counter_heap h = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_COUNTER_HEAP, KOSM_WORDS(h), 0), .id = id, .count = count};
   rput(ctx, &h, sizeof(h));
}

static void
lx_stamp(uint32_t op, uint32_t arg, uint32_t index)
{
   const struct kosm_s_timestamp t = {
      .hdr = KOSM_HDR(op, KOSM_WORDS(t), arg), .heap = 46, .index = index};
   lx_put(&t, sizeof(t));
}

static void
lx_resolve(struct kh_ctx *c, uint32_t count)
{
   const struct kosm_s_resolve_counters r = {
      .hdr = KOSM_HDR(KOSM_OP_S_RESOLVE_COUNTERS, KOSM_WORDS(r), 0), .heap = 46, .count = count,
      .dst_address = kosm_u64_make(kh_region_get(c, 1)->gpu + LX_TIMES),
      .dst_length = kosm_u64_make(count * 8)};
   lx_put(&r, sizeof(r));
}

/* An encoder behind all there was, as the guests' are. */
static void
lx_compute_behind(struct kh_ctx *c)
{
   lx_compute(c);
   lx_barrier(KOSM_BARRIER_QUEUE_STAGES, MTL_STAGE_DISPATCH | MTL_STAGE_BLIT | MTL_STAGE_FRAGMENT,
              MTL_STAGE_DISPATCH | MTL_STAGE_BLIT);
}

/* A letter each: E e an encoder, D a slow dispatch, i an indirect one, n one
 * without groups, b a barrier, B one for
 * copies too, C a copy, m a prepare, g the guest's precise sample, h its
 * relaxed one, c one of the command buffer's, ( T ) a render pass with a
 * draw, [ the same behind all there was, F its sample. Returns the number of
 * samples. */
static uint32_t
lx_program(struct kh_ctx *c, const char *p)
{
   const uint32_t all = MTL_STAGE_DISPATCH | MTL_STAGE_BLIT;
   uint32_t n = 0;
   lx_begin();
   for (; *p; p++)
      switch (*p) {
      case 'E': lx_compute_behind(c); break;
      case 'e': lx_encoder_end(); break;
      case 'D': lx_dispatch(45, 1); break;
      case 'n': lx_nothing(c, 45); break;
      case 'i': lx_indirect(c, 45); break;
      case 'b': lx_order(); break;
      case 'B': lx_barrier(KOSM_BARRIER_ENCODER_STAGES, all, all); break;
      case 'C': lx_copy(); break;
      case 'm': lx_prepare(c); break;
      case 'g': lx_stamp(KOSM_OP_S_COMPUTE_TIMESTAMP, 1u << 8, n++); break;
      case 'h': lx_stamp(KOSM_OP_S_COMPUTE_TIMESTAMP, 0, n++); break;
      case 'c': lx_stamp(KOSM_OP_S_CB_TIMESTAMP, 0, n++); break;
      case 'F': lx_stamp(KOSM_OP_S_RENDER_TIMESTAMP, 1u << 8 | MTL_RENDER_STAGE_FRAGMENT, n++); break;
      case '(': lx_render_begin(); break;
      case '[':
         lx_render_begin();
         lx_barrier(KOSM_BARRIER_QUEUE_STAGES, all | MTL_STAGE_FRAGMENT,
                    MTL_STAGE_VERTEX | MTL_STAGE_FRAGMENT);
         break;
      case 'T': lx_draw(); break;
      case ')': lx_encoder_end(); break;
      default: fail("lensx: a program's letter");
      }
   return n;
}

enum { LX_TIMED = 9 };

/* How long after the one before each sample is, in ns, for so many runs;
 * LX_LOST: not written, whatever the heap still has there. */
#define LX_LOST INT64_MIN
static void
lx_times(struct kh_ctx *c, uint32_t level, uint32_t n, int64_t (*out)[LX_TIMED],
         struct lx_rows *rows)
{
   const uint64_t *at = (const uint64_t *)(kh_region_get(c, 1)->ptr + LX_TIMES);
   const uint64_t hz = H->dp->caps.timestamp_frequency;
   const uint32_t words = lx_n;
   kosm_host_lens_set(H, level, c->pid);
   for (uint32_t i = 0; i < LX_TIMED; i++) {
      /* each run is the first its context samples in */
      atomic_store(&c->samples, false);
      const uint64_t no = ld(&c->q[0].done_upto) + 1, since = mach_absolute_time();
      if (level) {
         *rows = *lx_run(c);
      } else {
         lx_write(c, 0);
         parts_commit(c->index, no, 0);
         rflush_head(c->index);
         lens_wait_done(c, no);
      }
      lx_n = words;
      for (uint32_t k = 0; k < n; k++)
         out[k][i] = at[k] < since ? LX_LOST :
                     !k || at[k - 1] < since ? 0 :
                     (int64_t)(at[k] - at[k - 1]) * 1000000000 / (int64_t)hz;
   }
   for (uint32_t k = 0; k < n; k++)
      qsort(out[k], LX_TIMED, 8, lx_by_size);
}

static uint32_t lx_measured;

/* What deep gives lies within what off and light do: the same samples
 * written, each as long after the one before. Some of it is a matter of luck
 * without Lens, and the GPU's clock may change between the runs: again then.
 * A sample that is lost never is. */
static void
lx_same(struct kh_ctx *c, const char *program)
{
   static const uint32_t levels[] = {KOSM_HOST_LENS_OFF, KOSM_HOST_LENS_LIGHT, KOSM_HOST_LENS_DEEP};
   static int64_t t[3][LX_STAMPS][LX_TIMED];
   static struct lx_rows rows;
   for (uint32_t tries = 0;; tries++) {
      const uint32_t n = lx_program(c, program), mid = LX_TIMED / 2, end = LX_TIMED - 1;
      lx_resolve(c, LX_STAMPS);
      for (uint32_t i = 0; i < 3; i++)
         lx_times(c, levels[i], n, t[i], &rows);
      bool lost = false, other = false;
      for (uint32_t k = 0; k < n; k++) {
         lost |= t[2][k][0] == LX_LOST && t[0][k][0] != LX_LOST && t[1][k][0] != LX_LOST;
         if (t[2][k][mid] == LX_LOST || t[0][k][mid] == LX_LOST || t[1][k][mid] == LX_LOST)
            continue;
         const int64_t a = t[0][k][0] < t[1][k][0] ? t[0][k][0] : t[1][k][0];
         const int64_t b = t[0][k][end] > t[1][k][end] ? t[0][k][end] : t[1][k][end];
         const int64_t slack = 3000 + (b > 0 ? b / 20 : 0);
         other |= t[2][k][mid] < a - slack || t[2][k][mid] > b + slack;
      }
      if (!lost && !other) {
         lx_measured += rows.passes;
         return;
      }
      if (!lost && tries < 4)
         continue;
      fprintf(stderr, "lensx: %s, each sample after the one before, least, median and most\n", program);
      for (uint32_t i = 0; i < 3; i++) {
         fprintf(stderr, "  level %u:", levels[i]);
         for (uint32_t k = 0; k < n; k++)
            if (t[i][k][0] == LX_LOST)
               fprintf(stderr, " lost");
            else
               fprintf(stderr, " %.1f/%.1f/%.1f", t[i][k][0] / 1e3, t[i][k][mid] / 1e3, t[i][k][end] / 1e3);
         fprintf(stderr, "\n");
      }
      fail(lost ? "lensx: a timestamp of the guest's is lost" : "lensx: the guest's timestamps changed");
   }
}

/* Whether the work still runs in the guest's order, told by the data: each
 * dispatch reads one word, takes its time and writes a word made of it and of
 * its own number. Every encoder is behind the last by a queue barrier, every
 * dispatch by one in the encoder, so the word at the end is known. */
#define LX_WORD (LENS_OUTPUT + 8192)

static void *
lx_sampler(void *ctx)
{
   struct kh_ctx *c = ctx;
   while (!atomic_load(&lx_stop)) {
      atomic_store(&c->samples, true);
      usleep(5);
      atomic_store(&c->samples, false);
      usleep(5);
   }
   return NULL;
}

static void
lx_order_data(void)
{
   struct kh_ctx *c = lx_open(LX_CTX, 160ull << 20, 777);
   pipe_submit_msl_hash(LX_CTX, 49152, 47, 48, "one",
      "#include <metal_stdlib>\nusing namespace metal;\n"
      "kernel void one(device uint *o [[buffer(0)]], uint t [[thread_position_in_grid]]) {"
      " uint v = o[2048], x = v; for (int i = 0; i < 1500; ++i) x = (x ^ (x >> 5)) * 0x9e3779b9u;"
      " if (t == 0) o[2048] = v * 31 + 1 + (x == 12345 && v == 54321 ? 1 : 0); }", LENS_SHADER + 6);
   pipe_submit_msl_hash(LX_CTX, 53248, 49, 50, "two",
      "#include <metal_stdlib>\nusing namespace metal;\n"
      "kernel void two(device uint *o [[buffer(0)]], uint t [[thread_position_in_grid]]) {"
      " uint v = o[2048], x = v; for (int i = 0; i < 1500; ++i) x = (x ^ (x >> 5)) * 0x9e3779b9u;"
      " if (t == 0) o[2048] = v * 31 + 2 + (x == 12345 && v == 54321 ? 1 : 0); }", LENS_SHADER + 7);
   pipe_submit_compute(LX_CTX, 51, 48);
   pipe_submit_compute(LX_CTX, 52, 50);
   ctx_consumed(LX_CTX);
   uint32_t *word = (uint32_t *)(kh_region_get(c, 1)->ptr + LX_WORD);
   const char *rounds = getenv("LENSX_ORDER");
   const uint32_t most = rounds ? (uint32_t)atoi(rounds) : 300;
   static const uint32_t masks[][2] = {
      {MTL_STAGE_DISPATCH | MTL_STAGE_BLIT | MTL_STAGE_FRAGMENT, MTL_STAGE_DISPATCH | MTL_STAGE_BLIT},
      {MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH}, {MTL_STAGE_ALL, MTL_STAGE_ALL}};
   lx_heap(LX_CTX, 46, LX_STAMPS);
   ctx_consumed(LX_CTX);
   uint64_t seed = 11, no = 0;
   uint32_t rows = 0, steps = 0;
   pthread_t other;
   for (uint32_t i = 0; i < 2 * most; i++) {
      /* then also while another queue finds out about the guest's samples, more
       * often than one can: each command buffer must be of one mind */
      if (i == most && pthread_create(&other, NULL, lx_sampler, c))
         fail("lensx: threads");
      const uint32_t level = i % 4 ? KOSM_HOST_LENS_DEEP : KOSM_HOST_LENS_LIGHT;
      uint32_t want = *word = i;
      kosm_host_lens_set(H, level, c->pid);
      const uint32_t commits = 1 + below(&seed, 4);
      for (uint32_t k = 0; k < commits; k++) {
         lx_begin();
         for (uint32_t e = 1 + below(&seed, 4); e--;) {
            const uint32_t *m = masks[below(&seed, 3)];
            if (!below(&seed, 4)) {
               lx_render_begin();
               lx_barrier(KOSM_BARRIER_QUEUE_STAGES, MTL_STAGE_ALL, MTL_STAGE_ALL);
               lx_draw();
               lx_encoder_end();
            }
            lx_compute(c);
            /* as guests have it: taken here, or given by the last encoder */
            lx_barrier(KOSM_BARRIER_QUEUE_STAGES, m[0], m[1]);
            for (uint32_t d = 1 + below(&seed, 4); d; d--) {
               const uint32_t which = below(&seed, 2);
               lx_dispatch(51 + which, 1);
               want = want * 31 + 1 + which;
               steps++;
               if (d > 1)
                  lx_order();
            }
            if (!below(&seed, 2))
               lx_barrier(KOSM_BARRIER_STAGES, MTL_STAGE_ALL, MTL_STAGE_ALL);
            lx_encoder_end();
         }
         lx_write(c, 32768 + 65536 * k);
         parts_commit(LX_CTX, ++no, 32768 + 65536 * k);
      }
      rflush_head(LX_CTX);
      lens_wait_done(c, no);
      struct kosm_host_lens_row r;
      while (kosm_host_lens_read(H, &r, 1, NULL))
         rows += r.kind == KOSM_HOST_LENS_PASS;
      if (*word != want) {
         fprintf(stderr, "lensx: level %u, round %u: %#x, not %#x\n", level, i, *word, want);
         fail("lensx: the work did not run in the guest's order");
      }
   }
   atomic_store(&lx_stop, true);
   pthread_join(other, NULL);
   if (rows < steps / 2)
      fail("lensx: the order was not measured beside");
   /* a light commit with the guest's first sample, while a deep one runs */
   for (uint32_t i = 0; i < 20; i++) {
      uint32_t want = *word = i;
      atomic_store(&c->samples, false);
      kosm_host_lens_set(H, KOSM_HOST_LENS_DEEP, c->pid);
      for (uint32_t k = 0; k < 2; k++) {
         lx_begin();
         lx_compute_behind(c);
         for (uint32_t d = 0; d < (k ? 2u : 64u); d++) {
            if (d)
               lx_order();
            lx_dispatch(51 + d % 2, 1);
            if (k && !d)
               lx_stamp(KOSM_OP_S_COMPUTE_TIMESTAMP, 1u << 8, 0);
            want = want * 31 + 1 + d % 2;
         }
         lx_encoder_end();
         lx_write(c, 32768 + 65536 * k);
         parts_commit(LX_CTX, ++no, 32768 + 65536 * k);
         rflush_head(LX_CTX);
         WAIT("lensx submitted", atomic_load(&c->q[0].submitted_seq) == no);
         kosm_host_lens_set(H, KOSM_HOST_LENS_LIGHT, c->pid);
      }
      lens_wait_done(c, no);
      if (*word != want)
         fail("lensx: the guest's samples behind ours undid its order");
      lx_discard();
   }
   ctx_close_at(LX_CTX, 777);
   printf("PASS lensx order: %u dispatches in the guest's order, %u rows beside them\n", steps, rows);
}

static void
lx_stamps(void)
{
   struct kh_ctx *c = lx_open(LX_CTX, 160ull << 20, 773);
   lx_heap(LX_CTX, 46, LX_STAMPS);
   /* as a ray tracer does it: each dispatch in its own two, with and without
    * a barrier on either side */
   static const char *const programs[] = {
      "EgDge", "EgDbDge", "EgDgbgDge", "EgDbgbgDbge", "EgDgDgDge", "EgDbge", "EgDDbDDge", "EgmDge",
      "EgDbmbDge", "EgBCBge", "EgDBCBDge", "EgDBCge", "EhDhe", "EhDbhDhe", "EhDbDhDbDhe",
      "EDbDhDbDbDe", "EhDbgDbhDe", "cEDecEDec", "cEDbDecEgDbgDec", "cEecEDec", "[FTF)", "[FTF)EgDge[FTF)c",
      "c[T)c[T)c", "EgDge[T)EgDge", "[T)EgDge[T)EgDge", "[T)EgDgbgDge", "EgDgeEgDge", "EDgDeEDgDe",
      "cEDecEDgDec", "[FTF)EDbDgDe", "EngDge", "EgngDge", "EDgngDge", "EDngDge", "EgnbDge", "EgDbnge",
      "EibngbDge", "EgibibngiDge", "EngnbDbngDngne", "EnbngeEgibnbDge",
   };
   /* the first sample ends the precise ones of ours, which may still run */
   kosm_host_lens_set(H, KOSM_HOST_LENS_DEEP, c->pid);
   lx_program(c, "EDbDbDeEDbDe");
   LX_EXPECT(lx_run(c), "before the guest's first timestamp", 0, 1, 1, 1, 1, 1);
   lx_program(c, "EDe");
   lx_run(c);
   for (uint32_t i = 0; i < sizeof(programs) / sizeof(programs[0]); i++)
      lx_same(c, programs[i]);
   /* and Lens still has its rows: the three dispatches, each by itself */
   lx_program(c, "EgDgbgDgbgDge");
   kosm_host_lens_set(H, KOSM_HOST_LENS_DEEP, c->pid);
   LX_EXPECT(lx_run(c), "dispatches between the guest's timestamps", 0, 1, 1, 1);
   lx_program(c, "EgDge");
   LX_EXPECT(lx_run(c), "a dispatch between the guest's timestamps", 0, 1);
   /* no barrier splits an encoder of this context any more */
   lx_program(c, "EDbDhDbDe");
   LX_EXPECT(lx_run(c), "a relaxed timestamp of the guest's", 0, 4);
   /* any order there is */
   uint64_t seed = 7;
   const char *rounds = getenv("LENSX_STAMPS");
   const uint32_t most = rounds ? (uint32_t)atoi(rounds) : 40;
   for (uint32_t i = 0; i < most; i++) {
      char p[64];
      uint32_t n = 0;
      for (uint32_t e = 1 + below(&seed, 2); e--;) {
         if (!below(&seed, 3))
            p[n++] = 'c';
         if (!below(&seed, 4)) {
            memcpy(p + n, "[T)", 3);
            n += 3;
         }
         p[n++] = 'E';
         for (uint32_t k = 1 + below(&seed, 9); k--;)
            p[n++] = "DDDbbgggBCnnim"[below(&seed, H->dp->caps.features & KOSM_FEATURE_MULTI_DRAW ? 14 : 13)];
         p[n++] = 'e';
      }
      p[n] = 0;
      lx_same(c, p);
   }
   ctx_close_at(LX_CTX, 773);
   printf("PASS lensx stamps: %u programs, off, light and deep alike; %u rows beside them\n",
          (uint32_t)(sizeof(programs) / sizeof(programs[0])) + most, lx_measured);
}

/* The guest gets as many counter heaps as without Lens when Lens' are idle,
 * and deep makes none then until it begins again. */
static void
lx_limit(void)
{
   enum { MOST = 64, FIRST = 100 };
   struct kh_ctx *c = lx_open(LX_CTX, 160ull << 20, 774);
   void *all[MOST];
   uint32_t n = 0;
   while (n < MOST && (all[n] = kh_x_new_counter_heap(H->device, 8)))
      n++;
   for (uint32_t i = 0; i < n; i++)
      mtl_release(all[i]);
   if (n < 8 || n == MOST) {
      printf("SKIP lensx limit: Metal has %u counter heaps\n", n);
      ctx_close_at(LX_CTX, 774);
      return;
   }
   kosm_host_lens_set(H, KOSM_HOST_LENS_DEEP, c->pid);
   struct kh_lens_counters *p[KH_LENS_SLOTS];
   for (uint32_t i = 0; i < KH_LENS_SLOTS; i++)
      if (!(p[i] = kh_lens_take(H)))
         fail("lensx: Lens lacks a heap");
   for (uint32_t i = 0; i < KH_LENS_SLOTS; i++)
      lx_put_back(p[i]);
   lx_begin();
   lx_compute(c);
   lx_dispatch(45, 1);
   lx_encoder_end();
   if (lx_run(c)->passes != 1)
      fail("lensx: deep does not measure");
   for (uint32_t i = 0; i < n; i++)
      lx_heap(LX_CTX, FIRST + i, 8);
   ctx_consumed(LX_CTX);
   if (ctx_dead(c))
      fail("lensx: the guest was refused a counter heap");
   /* its last one works */
   lx_begin();
   lx_compute(c);
   lx_stamp(KOSM_OP_S_COMPUTE_TIMESTAMP, 1u << 8, 0);
   lx_w[lx_n - 2] = FIRST + n - 1;
   lx_dispatch(45, 1);
   lx_encoder_end();
   const struct lx_rows *r = lx_run(c);
   if (r->passes || r->commit.op != 1)
      fail("lensx: a measurement without a heap");
   for (uint32_t i = 0; i < n; i++) {
      const uint32_t rec[2] = {KOSM_HDR(KOSM_OP_DESTROY, 2, 1), FIRST + i};
      rput(LX_CTX, rec, sizeof(rec));
   }
   ctx_consumed(LX_CTX);
   WAIT("lensx heaps back", (all[0] = kh_x_new_counter_heap(H->device, 8)) != NULL);
   mtl_release(all[0]);
   for (uint32_t i = 0; i < 5000; i++)
      if (kh_lens_take(H))
         fail("lensx: a new heap before deep begins again");
   kosm_host_lens_set(H, KOSM_HOST_LENS_LIGHT, c->pid);
   kosm_host_lens_set(H, KOSM_HOST_LENS_DEEP, c->pid);
   lx_begin();
   lx_compute(c);
   lx_dispatch(45, 1);
   lx_encoder_end();
   if (lx_run(c)->passes != 1)
      fail("lensx: deep does not begin again");
   ctx_close_at(LX_CTX, 774);
   printf("PASS lensx limit: all %u counter heaps for the guest\n", n);
}

/* Lens' heap is in a commit that waits for what the guest writes behind the
 * heap it asks for. The ring thread must not wait for that commit: the guest
 * hears Metal's no at once, and everybody else is served. Off, Lens does
 * nothing about a refusal. */
static void
lx_refusal(void)
{
   enum { MOST = 64, FIRST = 100 };
   struct kh_ctx *c = lx_open(LX_CTX, 160ull << 20, 778), *b = ctx_open_at(LX_CTX + 1, 192ull << 20, 778, 8u << 20);
   void *event = lx_event(c, 1);
   kosm_host_lens_set(H, KOSM_HOST_LENS_DEEP, c->pid);
   lx_begin();
   lx_compute(c);
   lx_dispatch(45, 1);
   lx_encoder_end();
   lx_write(c, 0);
   parts_wait_event(LX_CTX, 1);
   parts_commit(LX_CTX, 1, 0);
   rflush_head(LX_CTX);
   WAIT("lensx submitted", atomic_load(&c->q[0].submitted_seq) == 1);
   void *all[MOST];
   uint32_t n = 0;
   while (n < MOST && (all[n] = kh_x_new_counter_heap(H->device, 8)))
      n++;
   if (n == MOST) {
      puts("SKIP lensx refusal: Metal refuses no counter heap");
      kosm_host_lens_set(H, KOSM_HOST_LENS_OFF, 0);
   } else {
      const uint64_t t0 = now_ns();
      lx_heap(LX_CTX + 1, FIRST, 8);
      WAIT("lensx refused", ctx_dead(b));
      if (!sentinel_ok())
         fail("lensx: the sentinel");
      const double ms = (now_ns() - t0) / 1e6;
      if (ms > 250)
         fail("lensx: a refused counter heap holds up the ring thread");
      if (H->lens.heap_wait != KH_LENS_HEAP_NEVER)
         fail("lensx: deep goes on asking for heaps");
      kosm_host_lens_set(H, KOSM_HOST_LENS_OFF, 0);
      ctx_close_at(LX_CTX + 1, 778);
      b = ctx_open_at(LX_CTX + 1, 192ull << 20, 779, 8u << 20);
      lx_heap(LX_CTX + 1, FIRST, 8);
      WAIT("lensx refused", ctx_dead(b));
      if (H->lens.heap_wait)
         fail("lensx: something happened with Lens off");
      printf("PASS lensx refusal: %.1f ms to the answer and a commit of another context\n", ms);
   }
   while (n)
      mtl_release(all[--n]);
   kh_x_signal_event_cpu(event, 1);
   lens_wait_done(c, 1);
   mtl_release(event);
   ctx_close_at(LX_CTX, 778);
   ctx_close_at(LX_CTX + 1, b->open_serial);
}

/* A command buffer with nothing but a compute encoder without work and a
 * timestamp behind it: Metal gives no start for the whole commit. */
static void
lx_commit_two(uint64_t no)
{
   const uint32_t rec[8] = {KOSM_HDR(KOSM_OP_COMMIT, 8, 1u << 4), 0, (uint32_t)no, 0,
                            1, 0, 1, 65536};
   rstage(LX_CTX, rec, sizeof(rec));
}

static size_t
lx_history(struct kh_gpu_interval *last)
{
   pthread_mutex_lock(&H->gpu_history.lock);
   const size_t n = H->gpu_history.count;
   if (last && n)
      *last = H->gpu_history.intervals[n - 1];
   pthread_mutex_unlock(&H->gpu_history.lock);
   return n;
}

static void
lx_begins(void)
{
   struct kh_ctx *c = lx_open(LX_CTX, 160ull << 20, 775);
   lx_heap(LX_CTX, 46, LX_STAMPS);
   lx_program(c, "EDbDe");
   lx_write(c, 0);
   lx_program(c, "Eec");
   lx_write(c, 65536);
   struct kosm_host_lens_row r;
   struct kh_gpu_interval last;
   uint64_t no = 0;
   for (uint32_t i = 0; i < 40; i++) {
      const uint32_t level = i % 4 == 3 ? KOSM_HOST_LENS_OFF : i % 2 ? KOSM_HOST_LENS_DEEP : KOSM_HOST_LENS_LIGHT;
      kosm_host_lens_set(H, level, c->pid);
      lx_read();
      const size_t before = lx_history(NULL);
      const uint32_t n = 1 + i % 3;    /* behind one another, or in one submission */
      for (uint32_t k = 0; k < n; k++)
         lx_commit_two(++no);
      rflush_head(LX_CTX);
      lens_wait_done(c, no);
      WAIT("lensx feedback", !atomic_load(&c->callbacks));
      uint64_t pass = 0, end = 0;
      uint32_t commits = 0, submissions = 0;
      while (kosm_host_lens_read(H, &r, 1, NULL)) {
         if (r.kind == KOSM_HOST_LENS_PASS && !pass)
            pass = r.t[0];
         if (r.kind != KOSM_HOST_LENS_COMMIT)
            continue;
         if (r.what != KOSM_HOST_LENS_START_ESTIMATED || r.a || r.op || !r.t[2] ||
             r.t[3] < r.t[2] || r.t[3] >= r.t[4] || r.t[4] - r.t[3] > 50000000)
            fail("lensx: a commit whose start Metal does not know");
         if (r.t[4] != end && r.t[3] + 1 < end)
            fail("lensx: an estimated start before the end of the work before");
         if (level == KOSM_HOST_LENS_DEEP && !commits && llabs((int64_t)(pass - r.t[3])) > 1)
            fail("lensx: not the start of the first pass");
         commits++;
         submissions += r.t[4] != end;
         end = r.t[4];
      }
      /* the busy history takes a pass' start, and no guess */
      const size_t added = lx_history(&last) - before;
      if (commits != (level ? n : 0) || added != (level == KOSM_HOST_LENS_DEEP ? submissions : 0) ||
          (added && !(last.start > 0 && last.end > last.start && last.end - last.start < 0.05)))
         fail("lensx: the busy history");
   }
   /* An event holds such a commit up for a while. */
   void *event = lx_event(c, 1);
   for (uint32_t deep = 0; deep < 2; deep++) {
      kosm_host_lens_set(H, deep ? KOSM_HOST_LENS_DEEP : KOSM_HOST_LENS_LIGHT, c->pid);
      const size_t before = lx_history(NULL);
      parts_wait_event(LX_CTX, 1 + deep);
      lx_commit_two(++no);
      rflush_head(LX_CTX);
      WAIT("lensx submitted", atomic_load(&c->q[0].submitted_seq) == no);
      usleep(300000);
      kh_x_signal_event_cpu(event, 1 + deep);
      lens_wait_done(c, no);
      WAIT("lensx feedback", !atomic_load(&c->callbacks));
      const size_t added = lx_history(&last) - before;
      if (added != deep || (deep && last.end - last.start > 0.1))
         fail("lensx: a wait for an event counts as work");
      const struct lx_rows *w = lx_read();
      if (w->commits != 1 || !(w->commit.what & KOSM_HOST_LENS_START_ESTIMATED) ||
          (w->commit.t[4] - w->commit.t[3] > 100000000) == deep)
         fail("lensx: the row of a commit behind an event");
   }
   mtl_release(event);
   ctx_close_at(LX_CTX, 775);
   puts("PASS lensx begins: starts Metal does not give, estimated and marked, no guess in the history");
}

/* The same for an early part, whose first command buffer is such a one. */
static void
lx_begins_parts(void)
{
   struct kh_ctx *c = lx_open(LX_CTX, 160ull << 20, 776);
   lx_heap(LX_CTX, 46, LX_STAMPS);
   kosm_host_lens_set(H, KOSM_HOST_LENS_LIGHT, 0);
   lx_program(c, "Eec");
   lx_write(c, 0);
   lx_begin();
   for (uint32_t i = 0; i < 40; i++) {
      lx_compute_behind(c);
      lx_dispatch(45, 1);
      lx_encoder_end();
   }
   lx_write(c, 65536);
   lx_read();
   const size_t before = lx_history(NULL);
   lx_commit_two(1);
   rflush_head(LX_CTX);
   lens_wait_done(c, 1);
   struct kosm_host_lens_row r;
   uint32_t parts = 0, commits = 0;
   while (kosm_host_lens_read(H, &r, 1, NULL)) {
      if (r.kind == KOSM_HOST_LENS_PART) {
         parts++;
         if (r.what != (KOSM_HOST_LENS_START_ESTIMATED | 1) || r.t[3] < r.t[2] || r.t[3] >= r.t[4])
            fail("lensx: a part whose start Metal does not know");
      } else if (r.kind == KOSM_HOST_LENS_COMMIT) {
         commits++;
         if (r.what != 1 || !r.t[3])
            fail("lensx: the rest of a commit in parts");
      }
   }
   WAIT("lensx feedback", !atomic_load(&c->callbacks));
   if (parts != 1 || commits != 1 || lx_history(NULL) != before + 1)
      fail("lensx: the rows of a commit in parts");
   /* Now the rest has no start. It is submitted while its part still runs,
    * and must not begin with the part's first pass, also in deep. */
   kosm_host_lens_set(H, KOSM_HOST_LENS_DEEP, c->pid);
   lx_begin();
   for (uint32_t i = 0; i < 40; i++) {
      lx_compute_behind(c);
      for (uint32_t k = 0; k < 4; k++) {
         if (k)
            lx_order();
         lx_dispatch(45, 1);
      }
      lx_encoder_end();
   }
   lx_write(c, 0);
   lx_program(c, "Eec");
   lx_write(c, 65536);
   for (uint32_t no = 2; no < 7; no++) {
      const size_t had = lx_history(NULL);
      lx_commit_two(no);
      rflush_head(LX_CTX);
      lens_wait_done(c, no);
      WAIT("lensx feedback", !atomic_load(&c->callbacks));
      uint64_t first = 0, part = 0, start = 0, submit = 0, what = 0;
      while (kosm_host_lens_read(H, &r, 1, NULL)) {
         if (r.kind == KOSM_HOST_LENS_PART)
            part = r.t[4];
         if (r.kind == KOSM_HOST_LENS_PASS && !first)
            first = r.t[0];
         if (r.kind == KOSM_HOST_LENS_COMMIT) {
            submit = r.t[2];
            start = r.t[3];
            what = r.what;
         }
      }
      if (!part || submit >= part || first >= part)
         fail("lensx: the part did not run beside the encoder");
      if (what != (KOSM_HOST_LENS_START_ESTIMATED | 1) || start + 1000 < part)
         fail("lensx: the rest of a commit begins with its part");
      struct kh_gpu_interval last;
      if (lx_history(&last) != had + 2)
         fail("lensx: the busy history of a commit in parts");
   }
   /* And the other way round: the part is long done when the rest is submitted,
    * which waits for a pipeline. Its passes lie in its own submission. */
   lx_begin();
   for (uint32_t i = 0; i < 33; i++) {
      lx_compute_behind(c);
      lx_dispatch(45, 1);
      if (i == 32)
         lx_dispatch(90, 1);
      lx_encoder_end();
   }
   lx_write(c, 0);
   kosm_host_pipeline_test_hold_ms = 100;
   pipe_submit_compute(LX_CTX, 90, 34);
   parts_commit(LX_CTX, 7, 0);
   rflush_head(LX_CTX);
   lens_wait_done(c, 7);
   kosm_host_pipeline_test_hold_ms = 0;
   uint32_t dispatches = 0, earlier = 0;
   uint64_t first = 0, given = 0, part_end = 0;
   static struct kosm_host_lens_row pass[KH_LENS_PASSES];
   uint32_t n = 0;
   while (kosm_host_lens_read(H, &r, 1, NULL)) {
      if (r.kind == KOSM_HOST_LENS_PART) {
         first = r.t[2];
         part_end = r.t[4];
      }
      if (r.kind == KOSM_HOST_LENS_PASS)
         pass[n++] = r;
      if (r.kind == KOSM_HOST_LENS_COMMIT) {
         given = r.t[2];
         if (r.op)
            fail("lensx: passes of a part are lost");
      }
   }
   for (uint32_t i = 0; i < n; i++) {
      dispatches += (uint32_t)pass[i].b;
      earlier += pass[i].t[2] < given;
      if (pass[i].t[0] < first)
         fail("lensx: a pass before its part");
   }
   if (!given || part_end >= given || earlier != 32 || dispatches != 34)
      fail("lensx: the passes of a part long done");
   ctx_close_at(LX_CTX, 776);
   puts("PASS lensx begins-parts: a part without a start, and the rest without one");
}

static void *
lx_switcher(void *pid)
{
   for (uint32_t i = 0; !atomic_load(&lx_stop); i++) {
      kosm_host_lens_set(H, i % 3, i % 5 ? (uint32_t)(uintptr_t)pid + i % 2 : 0);
      usleep(100 + i % 7 * 50);
   }
   return NULL;
}

/* Levels and pids change while two processes commit and another thread reads:
 * whatever a commit was begun as, its rows add up. */
#define LX_STORM 1500u
static _Atomic bool lx_storm_over;

static void *
lx_storm_reader(void *unused)
{
   static uint8_t seen[2][LX_STORM + 1];
   static struct kosm_host_lens_row rows[512];
   uint32_t passes = 0, sum = 0, deep = 0, light = 0;
   for (;;) {
      const bool last = atomic_load(&lx_storm_over);
      const uint32_t n = kosm_host_lens_read(H, rows, 512, NULL);
      for (uint32_t i = 0; i < n; i++) {
         const struct kosm_host_lens_row *r = &rows[i];
         const bool render = (r->what & 0xff) == KOSM_HOST_LENS_RENDER;
         if (r->kind == KOSM_HOST_LENS_PASS) {
            if (r->what >> 8 != passes++)
               fail("lensx: a PASS row out of order");
            sum += render ? 1 : (uint32_t)r->b;
         }
         if (r->kind != KOSM_HOST_LENS_COMMIT)
            continue;
         const uint32_t all = (uint32_t)(r->b >> 32) + (uint32_t)r->b;
         if (r->a || !r->t[0] || !r->t[1] || !r->t[2] || !r->t[3] || all != 4 ||
             r->ctx - LX_CTX > 1 || r->commit_no > LX_STORM || seen[r->ctx - LX_CTX][r->commit_no]++)
            fail("lensx: half a COMMIT row, or two");
         if (passes || r->op ? sum + r->op != all : sum)
            fail("lensx: a commit's passes do not add up");
         deep += passes != 0;
         light += !passes;
         passes = sum = 0;
      }
      if (!n && last)
         break;
      if (!n)
         usleep(50);
   }
   if (!deep || !light)
      fail("lensx: the storm had only one level");
   printf("PASS lensx storm: %u commits with PASS rows, %u without, of %u\n", deep, light,
          2 * LX_STORM);
   return NULL;
}

static void
lx_storm(void)
{
   struct kh_ctx *c[2];
   for (uint32_t i = 0; i < 2; i++) {
      c[i] = lx_open(LX_CTX + i, (160ull + 32 * i) << 20, 772);
      lx_begin();
      lx_compute(c[i]);
      lx_dispatch(35, 1);
      lx_dispatch(45, 1);
      lx_order();
      lx_dispatch(35, 2);
      lx_encoder_end();
      lx_render(true);
      lx_write(c[i], 0);
   }
   lx_read();
   pthread_t t[2];
   if (pthread_create(&t[0], NULL, lx_switcher, (void *)(uintptr_t)c[0]->pid) ||
       pthread_create(&t[1], NULL, lx_storm_reader, NULL))
      fail("lensx: threads");
   for (uint32_t no = 1; no <= LX_STORM; no++) {
      for (uint32_t i = 0; i < 2; i++)
         parts_commit(LX_CTX + i, no, 0);
      if (no % 8 && no != LX_STORM)
         continue;
      for (uint32_t i = 0; i < 2; i++)
         rflush_head(LX_CTX + i);
      for (uint32_t i = 0; no > 64 && i < 2; i++)
         lens_wait_done(c[i], no - 64);
   }
   for (uint32_t i = 0; i < 2; i++)
      lens_wait_done(c[i], LX_STORM);
   atomic_store(&lx_stop, true);
   pthread_join(t[0], NULL);
   atomic_store(&lx_storm_over, true);
   pthread_join(t[1], NULL);
   for (uint32_t i = 0; i < 2; i++)
      ctx_close_at(LX_CTX + i, 772);
}

static int
test_lensx(int argc, char **argv)
{
   static const struct { const char *name; void (*run)(void); } cases[] = {
      {"points", lx_points}, {"reuse", lx_reuse}, {"own", lx_own}, {"builds", lx_builds}, {"heaps", lx_heaps}, {"crowd", lx_crowd},
      {"close", lx_close}, {"switch", lx_switch}, {"whole", lx_whole}, {"shows", lx_shows},
      {"window", lx_window}, {"streams", lx_streams}, {"clear", lx_clear}, {"shared", lx_shared},
      {"storm", lx_storm}, {"order", lx_order_data}, {"stamps", lx_stamps}, {"limit", lx_limit}, {"refusal", lx_refusal}, {"begins", lx_begins},
      {"begins-parts", lx_begins_parts}, {"surfaces", lx_surfaces},
   };
   if (argc == 0) {
      for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
         fflush(stdout);
         pid_t pid = fork();
         if (pid == 0) {
            execl(self, self, "lensx", cases[i].name, (char *)NULL);
            _exit(127);
         }
         int st = 0;
         if (pid < 0 || waitpid(pid, &st, 0) != pid || !WIFEXITED(st) || WEXITSTATUS(st))
            fail(cases[i].name);
      }
      return 0;
   }
   for (unsigned i = 0; argc == 1 && i < sizeof(cases) / sizeof(cases[0]); i++)
      if (!strcmp(argv[0], cases[i].name)) {
         setenv("GUESTHOUSE_KOSM_COALESCE", "4", 1);
         if (!strcmp(argv[0], "shared"))
            setenv("GUESTHOUSE_KOSM_REUSE_COMPUTE", "1", 1);
         if (!strcmp(argv[0], "begins-parts"))
            setenv("GUESTHOUSE_KOSM_SPLIT_ENCODERS", "32", 1);
         if (!strcmp(argv[0], "shows") || !strcmp(argv[0], "surfaces"))
            test_show_wait = lx_show_wait;
         start_helper(true);
         cases[i].run();
         if (!sentinel_ok())
            fail("lensx: the sentinel");
         struct kosm_device_page *dp = H->dp;
         kosm_host_stop(H);
         if (ld32(&dp->lens_level))
            fail("lensx: level left on after stop");
         return 0;
      }
   fail("lensx points|reuse|own|builds|heaps|crowd|close|switch|whole|shows|window|streams|clear|shared|storm|"
        "order|stamps|limit|refusal|begins|begins-parts|surfaces");
   return 1;
}

/* The GPU time of the same commit, light and deep in turn. */
static int
test_lens_gpu(int argc, char **argv)
{
   const int rounds = argc ? atoi(argv[0]) : 100;
   if (rounds < 4)
      fail("lens-gpu [rounds, 4 or more]");
   start_helper(true);
   struct kh_ctx *c = lx_open(LX_CTX, 160ull << 20, 780);
   uint64_t *t[2] = {malloc(rounds * 8), malloc(rounds * 8)};
   static const struct { const char *name; uint32_t dispatches, pipeline, groups, encoders, renders; bool order; } cases[] = {
      {"4 dispatches side by side", 4, 45, 1, 1, 0, false},
      {"16 dispatches side by side", 16, 45, 1, 1, 0, false},
      {"16 wide ones side by side", 16, 35, 1024, 1, 0, false},
      {"8 encoders of 4 side by side", 4, 45, 1, 8, 0, false},
      {"chain of 4", 4, 45, 1, 1, 0, true},
      {"chain of 16", 16, 45, 1, 1, 0, true},
      {"chain of 16 wide ones", 16, 35, 1024, 1, 0, true},
      {"chain of 64 tiny ones", 64, 35, 1, 1, 0, true},
      {"8 render passes", 0, 0, 0, 0, 8, false},
   };
   for (uint32_t k = 0; k < sizeof(cases) / sizeof(cases[0]); k++) {
      lx_begin();
      for (uint32_t e = 0; e < cases[k].encoders; e++) {
         lx_compute(c);
         for (uint32_t i = 0; i < cases[k].dispatches; i++) {
            if (i && cases[k].order)
               lx_order();
            lx_dispatch(cases[k].pipeline, cases[k].groups);
         }
         lx_encoder_end();
      }
      for (uint32_t i = 0; i < cases[k].renders; i++)
         lx_render(true);
      lx_word(KOSM_OP_S_END, 0);
      lx_n--;
      uint32_t rows = 0;
      for (int i = -4; i < rounds; i++)
         for (uint32_t j = 0; j < 2; j++) {
            const uint32_t deep = (i & 1) ^ j;
            kosm_host_lens_set(H, deep ? KOSM_HOST_LENS_DEEP : KOSM_HOST_LENS_LIGHT, c->pid);
            const uint32_t n = lx_n;
            const struct lx_rows *r = lx_run(c);
            lx_n = n;
            if (i >= 0)
               t[deep][i] = r->commit.t[4] - r->commit.t[3];
            if (deep)
               rows = r->passes;
         }
      for (uint32_t j = 0; j < 2; j++)
         qsort(t[j], rounds, 8, lx_by_time);
      printf("lens gpu: %-30s light %8.1f [%.1f, %.1f] deep %8.1f [%.1f, %.1f] us, %+.2f%%, %u rows\n",
             cases[k].name, t[0][rounds / 2] / 1e3, t[0][rounds / 4] / 1e3, t[0][rounds * 3 / 4] / 1e3,
             t[1][rounds / 2] / 1e3, t[1][rounds / 4] / 1e3, t[1][rounds * 3 / 4] / 1e3,
             ((double)t[1][rounds / 2] / t[0][rounds / 2] - 1) * 100, rows);
      fflush(stdout);
   }
   free(t[0]);
   free(t[1]);
   ctx_close_at(LX_CTX, 780);
   kosm_host_stop(H);
   return 0;
}
