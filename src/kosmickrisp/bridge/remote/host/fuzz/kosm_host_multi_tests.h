/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Multi draws (KOSM_FEATURE_MULTI_DRAW): the images of S_MULTI_DRAW against
 * those of one indirect draw after another, what the helper refuses, and what
 * both cost. Part of kosm_host_fuzz.c.
 */

#define MD_CTX     50u
#define MD_GPA     (512ull << 20)
#define MD_BYTES   (160u << 20)
#define MD_ARGS    (80u << 20)        /* the stream is below it */
#define MD_INDEX   (120u << 20)
#define MD_VERTS   (121u << 20)
#define MD_COUNTS  (122u << 20)
#define MD_OUT     (124u << 20)       /* images read back */
#define MD_SIDE    256u
#define MD_IMAGE   (MD_SIDE * MD_SIDE * 4u)
#define MD_STAGES  0x7c00001fu
#define MD_INDICES 600u

static uint8_t *md_stream;            /* written here, then into the region */
static uint32_t md_at;
static uint64_t md_commits, md_gpu;
static struct kh_ctx *md_ctx;

static void
md_put(const void *rec, uint32_t len)
{
   if (md_at + len > MD_ARGS)
      fail("multi: the stream is too long");
   memcpy(md_stream + md_at, rec, len);
   md_at += len;
}

static void
md_word(uint32_t op, uint32_t arg)
{
   const uint32_t w = KOSM_HDR(op, 1, arg);
   md_put(&w, 4);
}

static void
md_begin(void)
{
   const struct kosm_s_begin b = {KOSM_HDR(KOSM_OP_S_BEGIN, 2, 0), 0};
   md_at = 0;
   md_put(&b, sizeof(b));
}

static void
md_barrier(void)
{
   const struct kosm_s_barrier b = {
      KOSM_HDR(KOSM_OP_S_BARRIER, KOSM_WORDS(b), KOSM_BARRIER_QUEUE_STAGES), MD_STAGES, MD_STAGES};
   md_put(&b, sizeof(b));
}

static void
md_compute(void)
{
   md_word(KOSM_OP_S_COMPUTE_BEGIN, 0);
   md_barrier();
}

static void
md_render(uint32_t texture, uint32_t pipeline)
{
   struct {
      struct kosm_s_render_begin b;
      struct kosm_attachment a;
      float clear[4];
   } r = {
      .b = {.hdr = KOSM_HDR(KOSM_OP_S_RENDER_BEGIN, sizeof(r) / 4, 1),
            .width = MD_SIDE, .height = MD_SIDE, .layers = 1, .samples = 1},
      .a = {.texture = texture,
            .actions = 2u << KOSM_ATT_LOAD_SHIFT | 1u << KOSM_ATT_STORE_SHIFT | KOSM_ATT_CLEAR},
      .clear = {0.25f, 0.5f, 0.75f, 1.0f},
   };
   md_put(&r, sizeof(r));
   md_barrier();
   if (!pipeline)
      return;
   const struct kosm_s_table t = {
      KOSM_HDR(KOSM_OP_S_RENDER_TABLE, KOSM_WORDS(t), 3), 60};
   md_put(&t, sizeof(t));
   md_word(KOSM_OP_S_RENDER_PIPELINE, pipeline);
}

static void
md_read_back(uint32_t texture, uint32_t image)
{
   md_compute();
   const struct kosm_s_copy_buffer_texture c = {
      .hdr = KOSM_HDR(KOSM_OP_S_COPY_TEXTURE_BUFFER, KOSM_WORDS(c), 0),
      .buffer = {1, MD_OUT + image * MD_IMAGE},
      .stride = MD_SIDE * 4,
      .texture = texture,
      .size = {MD_SIDE, MD_SIDE, 1},
   };
   md_put(&c, sizeof(c));
   md_word(KOSM_OP_S_END_ENCODER, 0);
}

/* The stream at offset at of the region, handed over; not waited for. */
static void
md_commit(uint32_t at)
{
   md_word(KOSM_OP_S_END, 0);
   region_write(MD_CTX, 1, at, md_stream, md_at);
   md_commits++;
   const uint32_t rec[6] = {KOSM_OP_COMMIT | 6u << 8, 0, (uint32_t)md_commits,
                            (uint32_t)(md_commits >> 32), 1, at};
   rput(MD_CTX, rec, sizeof(rec));
}

static void
md_wait(void)
{
   WAIT("a multi draw commit",
        ctx_dead(md_ctx) || ld(&md_ctx->hdr->completed[0]) >= md_commits);
   if (ctx_dead(md_ctx))
      fail("multi: the context was refused");
}

static uint32_t
md_hash(uint32_t x)
{
   x = (x ^ 61) ^ (x >> 16);
   x *= 9;
   x ^= x >> 4;
   x *= 0x27d4eb2d;
   return x ^ x >> 15;
}

struct md_case {
   uint32_t primitive, index32;
   bool indexed;
   uint32_t stride, lead;             /* lead: bytes before the arguments in a command */
   uint32_t max;
   int count;                         /* -1: none */
   uint32_t first;
   uint32_t args, count_at;           /* offsets in the region */
};

static uint32_t
md_live(const struct md_case *k)
{
   if (k->count < 0)
      return k->max;
   const uint32_t n = (uint32_t)k->count > k->first ? (uint32_t)k->count - k->first : 0;
   return n < k->max ? n : k->max;
}

/* Arguments of every kind: empty ones, starts at and past the indices' end,
 * base vertices below zero. */
static void
md_fill_args(const struct md_case *k, uint32_t seed)
{
   const uint32_t bytes = k->max * k->stride;
   uint8_t *p = calloc(1, bytes);
   for (uint32_t i = 0; i < k->max; i++) {
      uint32_t *a = (uint32_t *)(p + i * k->stride + k->lead);
      const uint32_t h = md_hash(i * 31 + seed);
      a[0] = h % 13 == 0 ? 0 : 3 * (1 + h % 5);
      a[1] = h % 7 == 0 ? 0 : 1 + (h >> 8) % 3;
      a[2] = (h >> 12) % 64;
      if (k->indexed) {
         a[3] = (uint32_t)((int)((h >> 20) % 16) - 4);
         a[4] = i * 4 + seed;
         if (h % 17 == 0)
            a[2] = MD_INDICES + h % 3;
         if (h % 19 == 0)
            a[2] = 0xfffffff0u;
      } else {
         a[3] = i * 4 + seed;
      }
   }
   region_write(MD_CTX, 1, k->args, p, bytes);
   free(p);
   const uint32_t c = k->count < 0 ? 0 : (uint32_t)k->count;
   region_write(MD_CTX, 1, k->count_at, &c, 4);
}

static uint64_t
md_index_at(const struct md_case *k)
{
   return md_gpu + MD_INDEX + (k->index32 ? 65536 : 0);
}

static void
md_prepare(const struct md_case *k, uint32_t slot)
{
   const struct kosm_s_multi_prepare p = {
      .hdr = KOSM_HDR(KOSM_OP_S_MULTI_PREPARE, KOSM_WORDS(p), slot),
      .flags = KOSM_DRAW_ARG(k->primitive, k->index32, 0) | (k->indexed ? KOSM_MULTI_INDEXED : 0),
      .args = kosm_u64_make(md_gpu + k->args + k->lead),
      .count = kosm_u64_make(k->count < 0 ? 0 : md_gpu + k->count_at),
      .stride = k->stride,
      .max_count = k->max,
      .first = k->first,
      .index_address = kosm_u64_make(k->indexed ? md_index_at(k) : 0),
      .index_length = kosm_u64_make(k->indexed ? MD_INDICES * (k->index32 ? 4 : 2) : 0),
   };
   md_put(&p, sizeof(p));
}

static void
md_one_by_one(const struct md_case *k)
{
   const uint32_t n = md_live(k);
   for (uint32_t i = 0; i < n; i++) {
      const struct kosm_u64 at = kosm_u64_make(md_gpu + k->args + k->lead + (uint64_t)i * k->stride);
      if (k->indexed) {
         const struct kosm_s_draw_indexed_indirect d = {
            KOSM_HDR(KOSM_OP_S_DRAW_INDEXED_INDIRECT, KOSM_WORDS(d),
                     KOSM_DRAW_ARG(k->primitive, k->index32, 0)),
            kosm_u64_make(md_index_at(k)), kosm_u64_make(MD_INDICES * (k->index32 ? 4 : 2)), at};
         md_put(&d, sizeof(d));
      } else {
         const struct kosm_s_indirect d = {
            KOSM_HDR(KOSM_OP_S_DRAW_INDIRECT, KOSM_WORDS(d), k->primitive), at};
         md_put(&d, sizeof(d));
      }
   }
}

static const char *const md_msl =
   "#include <metal_stdlib>\nusing namespace metal;\n"
   "struct V { float4 p [[position]]; float size [[point_size]]; float4 c; };\n"
   "vertex V vs_main(uint v [[vertex_id]], uint i [[instance_id]], uint b [[base_instance]],\n"
   "                 device const float2 *at [[buffer(0)]]) {\n"
   "  const uint h = i * 2654435761u; V o;\n"
   "  o.p = float4(float2(h & 1023, h >> 10 & 1023) / 512 - 1 + at[v & 255] * 0.05, 0.5, 1);\n"
   "  o.size = 3; o.c = float4(i & 255, i >> 8 & 255, (v & 15) * 16 + (b & 15), 255) / 255; return o; }\n"
   "fragment float4 fs_main(V v [[stage_in]], texture2d<float> t [[texture(0)]]) {\n"
   "  return v.c + t.read(uint2(1, 1)) * float4(0, 0.125, 0, 0); }\n"
   "fragment float4 fs_plain(V v [[stage_in]]) { return v.c + float4(0, 0.0625, 0, 0); }\n"
   "kernel void cs_main(device uint *out [[buffer(1)]], uint i [[thread_position_in_grid]]) {\n"
   "  out[i] = i + 7; }\n";

static void
md_open(uint32_t serial)
{
   md_ctx = ctx_open_at(MD_CTX, MD_GPA, serial, MD_BYTES);
   md_gpu = kh_region_get(md_ctx, 1)->gpu;
   md_commits = 0;
   if (!md_stream)
      md_stream = malloc(MD_ARGS);
   for (uint32_t t = 10; t < 13; t++) {
      const struct kosm_create_texture rt = {
         .hdr = KOSM_HDR(KOSM_OP_CREATE_TEXTURE, KOSM_WORDS(rt), 0),
         .id = t, .serial = t, .type = MTL_TEXTURE_TYPE_2D, .pixel_format = KH_SHOW_BGRA8,
         .width = MD_SIDE, .height = MD_SIDE, .depth = 1, .layers = 1, .levels = 1, .samples = 1,
         .usage = 0x05 /* read, render target */, .memory = {KOSM_REGION_PRIVATE, 0},
      };
      rput(MD_CTX, &rt, sizeof(rt));
   }
   pipe_submit_msl(MD_CTX, 4096, 20, 21, "vs_main", md_msl);
   pipe_submit_msl(MD_CTX, 4096, 22, 23, "fs_main", md_msl);
   pipe_submit_msl(MD_CTX, 4096, 24, 25, "cs_main", md_msl);
   pipe_submit_msl(MD_CTX, 4096, 26, 27, "fs_plain", md_msl);
   /* 30, 31: a function with a texture bound, which Metal takes for no
    * indirect command buffer; 33, 34: one without; 35: amplified */
   static const uint8_t pipelines[5][4] = {
      {30, 23, 0, 1}, {31, 23, 1, 1}, {33, 27, 0, 1}, {34, 27, 1, 1}, {35, 27, 1, 2}};
   for (uint32_t i = 0; i < 5; i++) {
      const struct kosm_create_render_pipeline rp = {
         .hdr = KOSM_HDR(KOSM_OP_CREATE_RENDER_PIPELINE, KOSM_WORDS(rp),
                         pipelines[i][2] ? KOSM_PL_MULTI_DRAW : 0),
         .id = pipelines[i][0], .vertex = 21, .fragment = pipelines[i][1], .raster_samples = 1, .rasterization = 1,
         .max_amplification = pipelines[i][3], .color_format = {KH_SHOW_BGRA8},
      };
      rput(MD_CTX, &rp, sizeof(rp));
   }
   pipe_submit_compute(MD_CTX, 32, 25);
   for (uint32_t t = 60; t < 62; t++) {
      const struct kosm_create_argument_table tb = {
         KOSM_HDR(KOSM_OP_CREATE_ARGUMENT_TABLE, KOSM_WORDS(tb), 4), t, 31};
      rput(MD_CTX, &tb, sizeof(tb));
   }
   ctx_consumed(MD_CTX);
   if (ctx_dead(md_ctx))
      fail("multi: the objects were refused");

   uint16_t i16[MD_INDICES];
   uint32_t i32[MD_INDICES];
   for (uint32_t i = 0; i < MD_INDICES; i++)
      i32[i] = i16[i] = (uint16_t)(4 + md_hash(i) % 200);
   region_write(MD_CTX, 1, MD_INDEX, i16, sizeof(i16));
   region_write(MD_CTX, 1, MD_INDEX + 65536, i32, sizeof(i32));
   float at[256][2];
   for (uint32_t i = 0; i < 256; i++) {
      at[i][0] = (float)(md_hash(i * 2) & 1023) / 512.0f - 1.0f;
      at[i][1] = (float)(md_hash(i * 2 + 1) & 1023) / 512.0f - 1.0f;
   }
   region_write(MD_CTX, 1, MD_VERTS, at, sizeof(at));
}

static void
md_bind(void)
{
   const struct kosm_s_addr a = {KOSM_HDR(KOSM_OP_S_ADDR, KOSM_WORDS(a), 0), 60,
                                 kosm_u64_make(md_gpu + MD_VERTS)};
   const struct kosm_s_texture t = {KOSM_HDR(KOSM_OP_S_TEXTURE, KOSM_WORDS(t), 0), 60, 12};
   md_put(&a, sizeof(a));
   md_put(&t, sizeof(t));
}

/* the texture the fragment function reads: one clear */
static void
md_clear_texture(void)
{
   md_render(12, 0);
   md_word(KOSM_OP_S_END_ENCODER, 0);
}

static void
md_compare(uint32_t a, uint32_t b, const char *what)
{
   const uint8_t *p = kh_region_get(md_ctx, 1)->ptr;
   const uint32_t *x = (const uint32_t *)(p + MD_OUT + a * MD_IMAGE);
   const uint32_t *y = (const uint32_t *)(p + MD_OUT + b * MD_IMAGE);
   uint32_t bad = 0;
   for (uint32_t i = 0; i < MD_SIDE * MD_SIDE; i++)
      bad += x[i] != y[i];
   if (bad) {
      fprintf(stderr, "multi: %s: %u of %u pixels differ\n", what, bad, MD_SIDE * MD_SIDE);
      exit(1);
   }
}

static uint32_t
md_drawn(uint32_t image)
{
   const uint32_t *x =
      (const uint32_t *)(kh_region_get(md_ctx, 1)->ptr + MD_OUT + image * MD_IMAGE);
   uint32_t n = 0;
   for (uint32_t i = 0; i < MD_SIDE * MD_SIDE; i++)
      n += (x[i] & 0xffffffu) != 0x4080bfu;
   return n;
}

static void
md_look(void)
{
   static const struct md_case cases[] = {
      {MTL_PRIMITIVE_TYPE_TRIANGLE, 0, true, 20, 0, 700, -1, 0, 0, 0},
      {MTL_PRIMITIVE_TYPE_TRIANGLE, 1, true, 32, 8, 700, 300, 0, 0, 0},
      {MTL_PRIMITIVE_TYPE_TRIANGLE, 0, false, 16, 0, 700, 5000, 0, 0, 0},
      {MTL_PRIMITIVE_TYPE_TRIANGLE_STRIP, 0, true, 24, 4, 500, 499, 0, 0, 0},
      {MTL_PRIMITIVE_TYPE_LINE, 1, true, 20, 0, 500, 800, 400, 0, 0},
      {MTL_PRIMITIVE_TYPE_LINE_STRIP, 0, false, 64, 48, 500, 1, 0, 0, 0},
      {MTL_PRIMITIVE_TYPE_POINT, 0, false, 16, 0, 500, 0, 0, 0, 0},
      {MTL_PRIMITIVE_TYPE_TRIANGLE, 0, true, 20, 0, 40000, 33000, 100, 0, 0},
      {MTL_PRIMITIVE_TYPE_TRIANGLE, 0, true, 20, 0, 1, -1, 0, 0, 0},
      {MTL_PRIMITIVE_TYPE_TRIANGLE, 0, true, 20, 0, 100, 5, 5, 0, 0},
   };
   const uint32_t n = sizeof(cases) / sizeof(cases[0]);
   /* each case in a pass of its own, both ways; then all in one pass, their
    * prepares in one encoder; again over the same slabs, and amplified */
   struct md_case k[sizeof(cases) / sizeof(cases[0])];
   for (uint32_t round = 0; round < 4; round++) {
      uint32_t at = MD_ARGS;
      for (uint32_t i = 0; i < n; i++) {
         k[i] = cases[i];
         k[i].args = at;
         k[i].count_at = MD_COUNTS + i * 8;
         at += k[i].max * k[i].stride;
         md_fill_args(&k[i], i * 1000 + round * 77);
      }
      const uint32_t plain = round ? 33 : 30, multi = round == 3 ? 35 : plain + 1;
      md_begin();
      md_bind();
      md_clear_texture();
      for (uint32_t i = 0; i < n; i++) {
         md_render(10, plain);
         md_one_by_one(&k[i]);
         md_word(KOSM_OP_S_END_ENCODER, 0);
         md_compute();
         md_prepare(&k[i], i);
         md_word(KOSM_OP_S_END_ENCODER, 0);
         md_render(11, multi);
         md_word(KOSM_OP_S_MULTI_DRAW, i);
         md_word(KOSM_OP_S_END_ENCODER, 0);
         md_read_back(10, 2 * i);
         md_read_back(11, 2 * i + 1);
      }
      md_render(10, plain);
      for (uint32_t i = 0; i < n; i++)
         md_one_by_one(&k[i]);
      md_word(KOSM_OP_S_END_ENCODER, 0);
      md_compute();
      for (uint32_t i = 0; i < n; i++)
         md_prepare(&k[i], 1023 - i);
      md_word(KOSM_OP_S_END_ENCODER, 0);
      md_render(11, multi);
      for (uint32_t i = 0; i < n; i++)
         md_word(KOSM_OP_S_MULTI_DRAW, 1023 - i);
      md_word(KOSM_OP_S_END_ENCODER, 0);
      md_read_back(10, 2 * n);
      md_read_back(11, 2 * n + 1);
      md_commit(0);
      md_wait();
      for (uint32_t i = 0; i <= n; i++) {
         char what[64];
         snprintf(what, sizeof(what), "round %u, case %u of %u", round, i, n);
         md_compare(2 * i, 2 * i + 1, what);
      }
      /* most cases must draw something, or this compares nothing */
      if (md_drawn(1) < 1000 || md_drawn(3) < 1000 || md_drawn(5) < 1000 ||
          md_drawn(15) < 1000 || md_drawn(2 * n + 1) < 10000)
         fail("multi: the images are empty");
      if (md_drawn(13) || md_drawn(19))
         fail("multi: a count of none drew");
   }
   if (atomic_load(&H->st.refusals))
      fail("multi: draws were left out");
   if (kosm_host_pipeline_multi(kh_obj_get(md_ctx, 31, KH_RENDER_PIPELINE)->pl))
      puts("multi: Metal now takes bound textures under an indirect command buffer");
   if (!kosm_host_pipeline_multi(kh_obj_get(md_ctx, 34, KH_RENDER_PIPELINE)->pl))
      fail("multi: no pipeline for indirect command buffers");
}

/* Commits in flight one behind the other, each with arguments of its own, all
 * from the same slab. */
static void
md_flight(void)
{
   struct md_case k[12];
   const uint32_t n = sizeof(k) / sizeof(k[0]);
   for (uint32_t i = 0; i < n; i++) {
      k[i] = (struct md_case){MTL_PRIMITIVE_TYPE_TRIANGLE, 0, true, 20, 0, 9000, 8000 - (int)i * 500,
                              0, MD_ARGS + i * 180000, MD_COUNTS + i * 8};
      md_fill_args(&k[i], 100000 + i);
   }
   for (uint32_t i = 0; i < n; i++) {
      md_begin();
      md_bind();
      md_compute();
      md_prepare(&k[i], 0);
      md_word(KOSM_OP_S_END_ENCODER, 0);
      md_render(11, 34);
      md_word(KOSM_OP_S_MULTI_DRAW, 0);
      md_word(KOSM_OP_S_END_ENCODER, 0);
      md_read_back(11, i);
      md_commit(i * 65536);
   }
   md_wait();
   const struct kh_multi *m = md_ctx->q[0].multi;
   const uint64_t commands = kh_multi_commands(m);
   for (uint32_t i = 0; i < n; i++) {
      md_begin();
      md_bind();
      md_render(10, 33);
      md_one_by_one(&k[i]);
      md_word(KOSM_OP_S_END_ENCODER, 0);
      md_read_back(10, n);
      md_commit(0);
      md_wait();
      md_compare(n, i, "commits in flight");
   }
   if (commands > 100000)
      fail("multi: the slabs were not used again");
}

/* What may wait in a commit fits, however it is split: n slots of max commands
 * in one encoder, drawn in one pass, against the same draws one by one. */
static void
md_quota(uint32_t n, uint32_t max)
{
   struct md_case *k = calloc(n, sizeof(*k));
   for (uint32_t i = 0; i < n; i++) {
      k[i] = (struct md_case){MTL_PRIMITIVE_TYPE_TRIANGLE, 0, true, 20, 0, max,
                              i % 3 ? (int)(max - i % max) : -1, 0,
                              MD_ARGS + i * max * 20, MD_COUNTS + i * 8};
      md_fill_args(&k[i], i * 977);
   }
   md_begin();
   md_bind();
   md_compute();
   for (uint32_t i = 0; i < n; i++)
      md_prepare(&k[i], i);
   md_word(KOSM_OP_S_END_ENCODER, 0);
   md_render(11, 34);
   for (uint32_t i = 0; i < n; i++)
      md_word(KOSM_OP_S_MULTI_DRAW, i);
   md_word(KOSM_OP_S_END_ENCODER, 0);
   md_render(10, 33);
   for (uint32_t i = 0; i < n; i++)
      md_one_by_one(&k[i]);
   md_word(KOSM_OP_S_END_ENCODER, 0);
   md_read_back(10, 0);
   md_read_back(11, 1);
   md_commit(0);
   md_wait();
   char what[64];
   snprintf(what, sizeof(what), "%u slots of %u", n, max);
   if (atomic_load(&H->st.refusals)) {
      fprintf(stderr, "multi: %s: draws were left out\n", what);
      exit(1);
   }
   md_compare(0, 1, what);
   if (md_drawn(1) < 10000 || kh_multi_commands(md_ctx->q[0].multi) > 3u << 19)
      fail("multi: too little drawn, or too large slabs");
   free(k);
}

/* A slot prepared again before its draw: the last one draws and counts, in the
 * same encoder and in the next. */
static void
md_again(void)
{
   struct md_case k[2];
   for (uint32_t i = 0; i < 2; i++) {
      k[i] = (struct md_case){MTL_PRIMITIVE_TYPE_TRIANGLE, 0, true, 20, 0,
                              i ? 9000 : KOSM_MULTI_COUNT_MOST, -1, 0,
                              MD_ARGS + i * KOSM_MULTI_COUNT_MOST * 20, MD_COUNTS + i * 8};
      md_fill_args(&k[i], 5000 + i);
   }
   md_begin();
   md_bind();
   md_compute();
   for (uint32_t i = 0; i < 9; i++) {
      md_prepare(&k[0], 5);
      if (i == 6) {
         md_word(KOSM_OP_S_END_ENCODER, 0);
         md_compute();
      }
   }
   md_prepare(&k[1], 5);
   md_prepare(&k[0], 6);
   md_word(KOSM_OP_S_END_ENCODER, 0);
   for (uint32_t i = 0; i < 2; i++) {
      md_render(11, 34);
      md_word(KOSM_OP_S_MULTI_DRAW, 5 + i);
      md_word(KOSM_OP_S_END_ENCODER, 0);
      md_read_back(11, 2 * i);
      md_render(10, 33);
      md_one_by_one(&k[1 - i]);
      md_word(KOSM_OP_S_END_ENCODER, 0);
      md_read_back(10, 2 * i + 1);
   }
   md_commit(0);
   md_wait();
   md_compare(0, 1, "a slot prepared again");
   md_compare(2, 3, "a slot beside one prepared again");
}

/* Arguments and a count that the commit itself writes, ordered by the guest as
 * PROTOCOL.md asks: by a barrier in the prepare's encoder, or by one for the
 * encoders before. */
static void
md_written(void)
{
   const struct md_case k = {MTL_PRIMITIVE_TYPE_TRIANGLE, 0, true, 20, 0, 60000, 50000, 0,
                             MD_ARGS, MD_COUNTS};
   struct md_case from = k, stale = k;
   from.args = MD_ARGS + 2000000;
   from.count_at = MD_COUNTS + 8;
   stale.count = 300;
   for (uint32_t way = 0; way < 2; way++) {
      md_fill_args(&stale, 1 + way);
      md_fill_args(&from, 9000 + way);
      md_begin();
      md_bind();
      md_compute();
      const struct kosm_s_copy_buffer c[2] = {
         {KOSM_HDR(KOSM_OP_S_COPY_BUFFER, KOSM_WORDS(c[0]), 0), {1, from.args}, {1, k.args},
          k.max * k.stride},
         {KOSM_HDR(KOSM_OP_S_COPY_BUFFER, KOSM_WORDS(c[0]), 0), {1, from.count_at}, {1, k.count_at}, 4}};
      md_put(c, sizeof(c));
      if (way) {
         md_word(KOSM_OP_S_END_ENCODER, 0);
         md_word(KOSM_OP_S_COMPUTE_BEGIN, 0);
      }
      const struct kosm_s_barrier b = {
         KOSM_HDR(KOSM_OP_S_BARRIER, KOSM_WORDS(b),
                  way ? KOSM_BARRIER_QUEUE_STAGES : KOSM_BARRIER_ENCODER_STAGES),
         MTL_STAGE_BLIT, MTL_STAGE_DISPATCH};
      md_put(&b, sizeof(b));
      md_prepare(&k, 0);
      md_word(KOSM_OP_S_END_ENCODER, 0);
      md_render(11, 34);
      md_word(KOSM_OP_S_MULTI_DRAW, 0);
      md_word(KOSM_OP_S_END_ENCODER, 0);
      md_render(10, 33);
      md_one_by_one(&from);
      md_word(KOSM_OP_S_END_ENCODER, 0);
      md_read_back(10, 0);
      md_read_back(11, 1);
      md_commit(0);
      md_wait();
      md_compare(0, 1, way ? "arguments of an encoder before" : "arguments of the same encoder");
   }
}

/* A dispatch behind a prepare has the guest's own table and pipeline. */
static void
md_dispatch_after(void)
{
   const struct md_case k = {MTL_PRIMITIVE_TYPE_TRIANGLE, 0, true, 20, 0, 100, -1, 0,
                             MD_ARGS, MD_COUNTS};
   const uint32_t zero = 0;
   region_write(MD_CTX, 1, MD_COUNTS + 4096, &zero, 4);
   md_begin();
   md_compute();
   const struct kosm_s_addr a = {KOSM_HDR(KOSM_OP_S_ADDR, KOSM_WORDS(a), 1), 61,
                                 kosm_u64_make(md_gpu + MD_COUNTS + 4096)};
   const struct kosm_s_table t = {KOSM_HDR(KOSM_OP_S_COMPUTE_TABLE, KOSM_WORDS(t), 0), 61};
   md_put(&a, sizeof(a));
   md_put(&t, sizeof(t));
   md_prepare(&k, 3);
   md_word(KOSM_OP_S_COMPUTE_PIPELINE, 32);
   const struct kosm_s_dispatch d = {
      .hdr = KOSM_HDR(KOSM_OP_S_DISPATCH, KOSM_WORDS(d), 0), .grid = {1, 1, 1}, .local = {1, 1, 1}};
   md_put(&d, sizeof(d));
   md_word(KOSM_OP_S_END_ENCODER, 0);
   md_commit(0);
   md_wait();
   uint32_t got;
   memcpy(&got, kh_region_get(md_ctx, 1)->ptr + MD_COUNTS + 4096, 4);
   if (got != 7)
      fail("multi: a dispatch after a prepare lost its table");
}

static void
md_refused(const char *what, uint32_t want, void (*change)(struct kosm_s_multi_prepare *),
           uint32_t draw_slot, uint32_t pipeline, uint32_t times)
{
   static uint32_t serial = 9000;
   md_open(++serial);
   const struct md_case k = {MTL_PRIMITIVE_TYPE_TRIANGLE, 0, true, 20, 0, 64, 8, 0,
                             MD_ARGS, MD_COUNTS};
   md_fill_args(&k, 1);
   md_begin();
   md_bind();
   md_compute();
   for (uint32_t i = 0; i < times; i++)
      md_prepare(&k, i % KOSM_MULTI_SLOTS);
   if (change)
      change((struct kosm_s_multi_prepare *)(md_stream + md_at - sizeof(struct kosm_s_multi_prepare)));
   md_word(KOSM_OP_S_END_ENCODER, 0);
   md_render(11, pipeline);
   md_word(KOSM_OP_S_MULTI_DRAW, draw_slot);
   md_word(KOSM_OP_S_END_ENCODER, 0);
   md_commit(0);
   WAIT("a multi draw commit", ctx_dead(md_ctx) || ld(&md_ctx->hdr->completed[0]) >= 1);
   ctx_consumed(MD_CTX);
   const uint32_t got = ctx_dead(md_ctx) ? md_ctx->hdr->error : 0;
   if (got != want) {
      fprintf(stderr, "multi: %s: error %u, wanted %u\n", what, got, want);
      exit(1);
   }
   ctx_close_at(MD_CTX, serial);
}

#define MD_CHANGE(name, body)                                                 \
   static void name(struct kosm_s_multi_prepare *p) { body; }
MD_CHANGE(mc_pad, p->pad = 1)
MD_CHANGE(mc_flag, p->flags |= 1u << 5)
MD_CHANGE(mc_first, p->count = kosm_u64_make(0); p->first = 1)
MD_CHANGE(mc_plain_index, p->flags &= ~KOSM_MULTI_INDEXED)
MD_CHANGE(mc_primitive, p->flags = KOSM_MULTI_INDEXED | 5)
MD_CHANGE(mc_none, p->max_count = 0)
MD_CHANGE(mc_many, p->max_count = KOSM_MULTI_COUNT_MOST + 1)
MD_CHANGE(mc_stride, p->stride = 18)
MD_CHANGE(mc_short, p->stride = 16)
MD_CHANGE(mc_long, p->stride = KOSM_MULTI_STRIDE_MOST + 4)
MD_CHANGE(mc_odd_index, p->index_address.lo += 1)
MD_CHANGE(mc_index_all, p->index_length = kosm_u64_make(UINT64_MAX))
MD_CHANGE(mc_index_past, p->index_length = kosm_u64_make(MD_BYTES))
MD_CHANGE(mc_args_odd, p->args.lo += 2)
MD_CHANGE(mc_args_past, p->max_count = 262144; p->stride = 4096)
MD_CHANGE(mc_args_out, p->args = kosm_u64_make(UINT64_MAX - 63))
MD_CHANGE(mc_args_tail, p->args = kosm_u64_make(md_gpu + MD_BYTES - 64 * 20 + 4))
MD_CHANGE(mc_args_end, p->args = kosm_u64_make(md_gpu + MD_BYTES - 64 * 20))
MD_CHANGE(mc_count_out, p->count = kosm_u64_make(md_gpu + MD_BYTES))
MD_CHANGE(mc_count_odd, p->count.lo += 1)
MD_CHANGE(mc_big, p->max_count = KOSM_MULTI_COUNT_MOST)

static void
md_refusals(void)
{
   md_refused("nothing changed", 0, NULL, 0, 34, 1);
   md_refused("args to the region's end", 0, mc_args_end, 0, 34, 1);
   md_refused("pad", KOSM_ERR_OP, mc_pad, 0, 34, 1);
   md_refused("unknown flag", KOSM_ERR_OP, mc_flag, 0, 34, 1);
   md_refused("first without a count", KOSM_ERR_OP, mc_first, 0, 34, 1);
   md_refused("indices of a plain draw", KOSM_ERR_OP, mc_plain_index, 0, 34, 1);
   md_refused("primitive", KOSM_ERR_RANGE, mc_primitive, 0, 34, 1);
   md_refused("no commands", KOSM_ERR_RANGE, mc_none, 0, 34, 1);
   md_refused("too many commands", KOSM_ERR_RANGE, mc_many, 0, 34, 1);
   md_refused("odd stride", KOSM_ERR_RANGE, mc_stride, 0, 34, 1);
   md_refused("short stride", KOSM_ERR_RANGE, mc_short, 0, 34, 1);
   md_refused("long stride", KOSM_ERR_RANGE, mc_long, 0, 34, 1);
   md_refused("odd index address", KOSM_ERR_RANGE, mc_odd_index, 0, 34, 1);
   md_refused("index length of everything", KOSM_ERR_RANGE, mc_index_all, 0, 34, 1);
   md_refused("indices past the region", KOSM_ERR_REGION, mc_index_past, 0, 34, 1);
   md_refused("odd arguments", KOSM_ERR_RANGE, mc_args_odd, 0, 34, 1);
   md_refused("arguments past the region", KOSM_ERR_REGION, mc_args_past, 0, 34, 1);
   md_refused("arguments nowhere", KOSM_ERR_REGION, mc_args_out, 0, 34, 1);
   md_refused("arguments over the end", KOSM_ERR_REGION, mc_args_tail, 0, 34, 1);
   md_refused("count outside", KOSM_ERR_REGION, mc_count_out, 0, 34, 1);
   md_refused("odd count address", KOSM_ERR_RANGE, mc_count_odd, 0, 34, 1);
   md_refused("a slot not prepared", KOSM_ERR_STREAM, NULL, 1, 34, 1);
   md_refused("a slot past the last", KOSM_ERR_RANGE, NULL, KOSM_MULTI_SLOTS, 34, 1);
   md_refused("a pipeline not made for it", KOSM_ERR_STREAM, NULL, 0, 33, 1);
   md_refused("a slot prepared again and again", 0, NULL, 0, 34, 2 * KOSM_MULTI_SLOTS);

   /* a slot of the commit before */
   md_open(8000);
   const struct md_case k = {MTL_PRIMITIVE_TYPE_TRIANGLE, 0, true, 20, 0, 64, -1, 0,
                             MD_ARGS, MD_COUNTS};
   md_fill_args(&k, 1);
   md_begin();
   md_compute();
   md_prepare(&k, 0);
   md_word(KOSM_OP_S_END_ENCODER, 0);
   md_commit(0);
   md_wait();
   md_begin();
   md_bind();
   md_render(11, 31);
   md_word(KOSM_OP_S_MULTI_DRAW, 0);
   md_word(KOSM_OP_S_END_ENCODER, 0);
   md_commit(0);
   WAIT("a multi draw commit", ctx_dead(md_ctx) || ld(&md_ctx->hdr->completed[0]) >= 2);
   ctx_consumed(MD_CTX);
   if (!ctx_dead(md_ctx) || md_ctx->hdr->error != KOSM_ERR_STREAM)
      fail("multi: a slot outlived its commit");
   ctx_close_at(MD_CTX, 8000);

   /* more in one commit than there may be */
   md_open(8001);
   md_begin();
   md_compute();
   for (uint32_t i = 0; i < 5; i++) {
      md_prepare(&k, i);
      mc_big((struct kosm_s_multi_prepare *)(md_stream + md_at -
                                             sizeof(struct kosm_s_multi_prepare)));
   }
   md_word(KOSM_OP_S_END_ENCODER, 0);
   md_commit(0);
   WAIT("a multi draw commit", ctx_dead(md_ctx) || ld(&md_ctx->hdr->completed[0]) >= 1);
   ctx_consumed(MD_CTX);
   if (!ctx_dead(md_ctx) || md_ctx->hdr->error != KOSM_ERR_LIMIT)
      fail("multi: a commit took more than its limit");
   ctx_close_at(MD_CTX, 8001);
}

/* multi cost [MAX] [LIVE] [PASSES]: a commit's time both ways */
static void
md_cost(uint32_t max, uint32_t live, uint32_t passes)
{
   if ((uint64_t)max * 20 > MD_INDEX - MD_ARGS || max > KOSM_MULTI_COUNT_MOST)
      fail("multi: too many commands");
   const struct md_case k = {MTL_PRIMITIVE_TYPE_TRIANGLE, 0, true, 20, 0, max, (int)live, 0,
                             MD_ARGS, MD_COUNTS};
   md_fill_args(&k, 5);
   /* as a guest without the records must: every command there can be, those
    * past the count without instances */
   struct md_case all = k;
   all.count = -1;
   uint8_t *zero = calloc(1, (max - live) * 20 + 4);
   for (uint32_t way = 0; way < 2; way++) {
      if (!way)
         region_write(MD_CTX, 1, MD_ARGS + live * 20, zero, (max - live) * 20);
      md_begin();
      md_bind();
      for (uint32_t p = 0; p < passes; p++) {
         if (way) {
            md_compute();
            md_prepare(&k, 0);
            md_word(KOSM_OP_S_END_ENCODER, 0);
         }
         md_render(10 + way, 33 + way);
         if (way)
            md_word(KOSM_OP_S_MULTI_DRAW, 0);
         else
            md_one_by_one(&all);
         md_word(KOSM_OP_S_END_ENCODER, 0);
      }
      md_read_back(10 + way, way);
      const uint32_t bytes = md_at;
      for (uint32_t i = 0; i < 4; i++) {
         md_at = bytes;
         md_commits++;
         md_word(KOSM_OP_S_END, 0);
         region_write(MD_CTX, 1, 0, md_stream, md_at);
         const uint32_t rec[6] = {KOSM_OP_COMMIT | 6u << 8, 0, (uint32_t)md_commits, 0, 1, 0};
         struct rusage a, b;
         getrusage(RUSAGE_SELF, &a);
         const uint64_t t0 = now_ns();
         rput(MD_CTX, rec, sizeof(rec));
         md_wait();
         const uint64_t t1 = now_ns();
         getrusage(RUSAGE_SELF, &b);
#define MD_MS(f) ((b.f.tv_sec - a.f.tv_sec) * 1e3 + (b.f.tv_usec - a.f.tv_usec) / 1e3)
         printf("%-14s %u x %u commands, %u live: %8.2f ms, CPU %8.2f ms, stream %u bytes\n",
                way ? "multi draw" : "one by one", passes, max, live, (t1 - t0) / 1e6,
                MD_MS(ru_utime) + MD_MS(ru_stime), md_at);
#undef MD_MS
      }
   }
   free(zero);
   md_compare(0, 1, "cost");
}

static int
test_multi(int argc, char **argv)
{
   const char *what = argc ? argv[0] : "";
   start_helper(true);
   if (!(H->dp->caps.features & KOSM_FEATURE_MULTI_DRAW)) {
      puts("SKIP multi: the helper does not offer it");
      return 0;
   }
   if (strcmp(what, "refuse")) {
      md_open(700);
      if (!strcmp(what, "cost")) {
         md_cost(argc > 1 ? (uint32_t)atoi(argv[1]) : 240000,
                 argc > 2 ? (uint32_t)atoi(argv[2]) : 100000, argc > 3 ? (uint32_t)atoi(argv[3]) : 7);
         return 0;
      }
      md_look();
      md_flight();
      md_written();
      md_again();
      md_quota(65, 8193);
      md_quota(63, 16385);
      md_quota(KOSM_MULTI_SLOTS, KOSM_MULTI_COMMIT_MOST / KOSM_MULTI_SLOTS);
      md_dispatch_after();
      ctx_close_at(MD_CTX, 700);
      puts("PASS multi: ten kinds of draws alone and in one pass, commits in flight, arguments the "
           "commit writes, slots prepared again, all a commit may have waiting, a dispatch after");
   }
   if (strcmp(what, "look")) {
      md_refusals();
      puts("PASS multi: what the helper refuses");
   }
   if (!sentinel_ok())
      fail("sentinel lost after the multi draw test");
   kosm_host_stop(H);
   return 0;
}
