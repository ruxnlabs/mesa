/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * What VK_KHR_ray_tracing_pipeline asks of the helper. Part of kosm_host_fuzz.c,
 * with the streams of kosm_host_rt_tests.h. A guest makes one kernel of all of a
 * pipeline's shaders: a loop around a switch, ray queries, a shader binding
 * table and a stack behind addresses in a buffer. rt-pipeline runs each of
 *   trace    structures of triangles and boxes, traced in the same commit by a
 *            dispatch and by two whose size another dispatch writes, with the
 *            barrier between them in each of its forms: every ray is checked
 *   queues   the scene built on one queue and traced on the other, in turn
 *   indirect what may lie in the arguments of an indirect dispatch: nothing,
 *            much, nonsense, and what changes while the GPU reads it
 *   refused  every indirect address and group size once
 *   teardown pipelines, structures and arguments destroyed and contexts closed
 *            while dispatches with them run, or wait for a build
 *   blobs    libraries of many MiB: how much of them waits, a kernel of many
 *            cases, and a metallib that is none
 *   storm    [SEED [SECONDS]] all of it at random on two queues
 * and with "save DIR" writes the inputs of regress/ made from it.
 */

#define RP_FIRST    (32u << 20)        /* of the data region: outputs and stacks (0xff poisoned) */
#define RP_ARGS     (20u << 20)        /* struct rp_args arena, never 0xff poisoned */
#define RP_INDIRECT (24u << 20)        /* indirect argument arena, never 0xff poisoned */
#define RP_COUNTS   (12u << 20)        /* 64 counters, a page */
#define RP_STATIC   (13u << 20)        /* the shader binding table, boxes */
#define RP_JUNK     (RP_STATIC + 8192u)/* live-mutated indirect args, never aliased by 0xff poison */
#define RP_SCENE  110u
#define RP_RAYS   9u                   /* eight instances, then a miss */
#define RP_BUFFER 60u                  /* a CREATE_BUFFER buffer */

enum { RP_MAIN = 44, RP_PREP, RP_COUNT, RP_SMALL }; /* pipelines; their functions + 10 */

struct rp_args {
   uint64_t scene, sbt, stack, out, indirect;
   uint32_t width, height, tag, pad;
};

/* One dispatch's memory, and what it is to do. */
struct rp_slot {
   uint32_t args, out, width, height, tag;
   uint64_t indirect;                  /* 12 bytes of groups, and 24 of threads at + 16 */
   bool swapped;                       /* the scene: boxes first */
};

static uint32_t rp_at, rp_args_at, rp_ind_at, rp_tag, rp_table = 30u;

static const char *const rp_msl =
   "#include <metal_stdlib>\n#include <metal_raytracing>\n"
   "using namespace metal; using namespace metal::raytracing;\n"
   "struct args { instance_acceleration_structure as; device const uint *sbt; device uint *stack; device uint4 *out;\n"
   "   device uint *indirect; uint width, height, tag, pad; };\n"
   "enum { EXIT, RAYGEN, RAYGEN_1, TRACE, MISS, HIT, HIT_1, HIT_BOX };\n"
   "kernel void rp_main(constant args &a [[buffer(0)]], uint3 at [[thread_position_in_grid]]) {\n"
   "  if (at.x >= a.width || at.y >= a.height) return;\n"
   "  const uint id = at.y * a.width + at.x;\n"
   "  device uint *stack = a.stack + id * 16;\n"
   "  uint sp = 0, state = RAYGEN, value = 0, instance = 0, depth = 0; float3 from = 0;\n"
   "  stack[sp++] = EXIT;\n"
   "  for (uint n = 0; n < 64 && state != EXIT; n++) switch (state) {\n"
   "  case RAYGEN: stack[sp++] = RAYGEN_1; from = float3(10 * (id % 9) + 0.25, 0.25, 1); state = TRACE; break;\n"
   "  case RAYGEN_1: a.out[id] = uint4(value, instance, depth, a.tag); state = stack[--sp]; break;\n"
   "  case TRACE: {\n"
   "    depth++;\n"
   "    ray r(from, float3(0, 0, -1), 0, 100); intersection_params p;\n"
   "    intersection_query<triangle_data, instancing> q(r, a.as, 0xff, p);\n"
   "    while (q.next()) {\n"
   "      if (q.get_candidate_intersection_type() == intersection_type::bounding_box) q.commit_bounding_box_intersection(1.0);\n"
   "      else q.commit_triangle_intersection();\n"
   "    }\n"
   "    const intersection_type t = q.get_committed_intersection_type();\n"
   "    if (t != intersection_type::none) instance = q.get_committed_instance_id();\n"
   "    state = a.sbt[t == intersection_type::none ? 0 : t == intersection_type::bounding_box ? 16 : 8];\n"
   "    break; }\n"
   "  case MISS: value = depth > 1 ? value + 1 : 7; state = stack[--sp]; break;\n"
   "  case HIT: value = 1000 + instance; stack[sp++] = instance; stack[sp++] = HIT_1; from.y = 50; state = TRACE; break;\n"
   "  case HIT_1: instance = stack[--sp]; state = stack[--sp]; break;\n"
   "  case HIT_BOX: value = 2000 + instance; state = stack[--sp]; break;\n"
   "  default: state = EXIT; }\n"
   "}\n"
   /* slow enough that who does not wait for it reads what was there */
   "kernel void rp_prep(constant args &a [[buffer(0)]], uint3 at [[thread_position_in_grid]]) {\n"
   "  uint x = at.x + a.tag;\n"
   "  for (uint i = 0; i < 20000; i++) x = x * 1664525 + 1013904223;\n"
   "  const uint w = min(a.width, 512u) + (x == 0x12345678 && a.pad), h = min(a.height, 512u);\n"
   "  const uint v[10] = {w / 8, h / 8, 1, 0, w, h, 1, 8, 8, 1};\n"
   "  for (uint i = 0; i < 10; i++) a.indirect[i] = v[i];\n"
   "}\n"
   "kernel void rp_count(device atomic_uint *n [[buffer(0)]], uint3 at [[thread_position_in_grid]]) {\n"
   "  atomic_fetch_add_explicit(n, 1, memory_order_relaxed);\n"
   "}\n";

static void
rp_pipeline(uint32_t id, uint32_t function, uint32_t max_threads)
{
   const struct kosm_create_compute_pipeline p = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_COMPUTE_PIPELINE, KOSM_WORDS(p), 0), .id = id, .function = function,
      .max_threads = max_threads};
   rput(RT_CTX, &p, sizeof(p));
}

static void
rp_function(uint32_t library, uint32_t id, const char *name)
{
   uint32_t rec[16] = {0};
   struct kosm_create_function *f = (void *)rec;
   const uint32_t n = (uint32_t)strlen(name) + 1, words = KOSM_WORDS(*f) + (n + 3) / 4;
   *f = (struct kosm_create_function){.hdr = KOSM_HDR(KOSM_OP_CREATE_FUNCTION, words, 0), .id = id,
                                      .library = library, .name_bytes = n};
   memcpy(f + 1, name, n);
   rput(RT_CTX, rec, words * 4);
}

/* A context with the pipelines, a table, an event and a buffer for arguments. */
static void
rp_open(uint32_t serial)
{
   rt_open(serial);
   pipe_submit_msl(RT_CTX, 4u << 20, 31, RP_MAIN + 10, "rp_main", rp_msl);
   rp_function(31, RP_PREP + 10, "rp_prep");
   rp_function(31, RP_COUNT + 10, "rp_count");
   for (uint32_t i = RP_MAIN; i <= RP_COUNT; i++)
      rp_pipeline(i, i + 10, 64);
   rp_pipeline(RP_SMALL, RP_COUNT + 10, 32);
   const struct kosm_create_argument_table tb0 = {
      KOSM_HDR(KOSM_OP_CREATE_ARGUMENT_TABLE, KOSM_WORDS(tb0), 0), 30, 31};
   const struct kosm_create_argument_table tb1 = {
      KOSM_HDR(KOSM_OP_CREATE_ARGUMENT_TABLE, KOSM_WORDS(tb1), 0), 32, 31};
   rput(RT_CTX, &tb0, sizeof(tb0));
   rput(RT_CTX, &tb1, sizeof(tb1));
   rp_table = 30u;
   const struct kosm_create_buffer b = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_BUFFER, KOSM_WORDS(b), 0), .id = RP_BUFFER, .serial = 1,
      .size = {65536, 0}};
   rput(RT_CTX, &b, sizeof(b));
   rt_event_make();
   rp_at = RP_FIRST; rp_args_at = RP_ARGS; rp_ind_at = RP_INDIRECT;
   uint32_t *sbt = (uint32_t *)(rt_ptr + RP_STATIC);
   sbt[0] = 4;                         /* records of 32 bytes: miss, triangles, boxes */
   sbt[8] = 5;
   sbt[16] = 7;
   const float box[6] = {0, 0, -1, 1, 1, 0};
   memcpy(rt_ptr + RP_STATIC + 4096, box, sizeof(box));
   memset(rt_ptr + RP_JUNK, 0, 64);
   memset(rt_ptr + RP_COUNTS, 0, 4096);
}

static uint64_t
rp_buffer(void)
{
   const uint64_t at = rt_value(RP_BUFFER)->value;
   if (!at)
      fail("rt-pipeline: no buffer");
   return at;
}

static uint32_t
rp_room(uint32_t bytes)
{
   const uint32_t at = rp_at;
   rp_at += (bytes + 255u) & ~255u;
   if (rp_at > RT_BYTES)
      fail("rt-pipeline: no room for a dispatch");
   return at;
}

static uint32_t
rp_args_room(uint32_t bytes)
{
   const uint32_t at = rp_args_at;
   rp_args_at += (bytes + 255u) & ~255u;
   if (rp_args_at > RP_INDIRECT)
      fail("rt-pipeline: no room for args");
   return at;
}

static uint32_t
rp_ind_room(uint32_t bytes)
{
   const uint32_t at = rp_ind_at;
   rp_ind_at += (bytes + 255u) & ~255u;
   if (rp_ind_at > RP_FIRST)
      fail("rt-pipeline: no room for indirect args");
   return at;
}

/* Bottom structures 100, a triangle, and 101, a box, into the stream. */
static void
rp_bottoms(void)
{
   rt_bottom_of(100, 0, 0);
   const struct kosm_as_geometry g = {
      .type = KOSM_AS_BOXES, .flags = KOSM_AS_GEOMETRY_OPAQUE, .primitives = 1, .stride = 24,
      .input = kosm_u64_make(rt_gpu + RP_STATIC + 4096)};
   rt_geometries(RT_GEOMETRY + 8192, &g, 1, false);
   rt_build(KOSM_AS2_BOTTOM, 101, 0, 0, 1, RT_GEOMETRY + 8192);
}

/* The scene of eight, of the i'th place for instances. */
static void
rp_scene(uint32_t i, bool swapped)
{
   for (uint32_t k = 0; k < 8; k++)
      rt_instance(i * 8 + k, 10.0f * k, rt_token(100 + ((k & 1) ^ swapped)));
   rt_build(KOSM_AS2_TOP, RP_SCENE, 0, 0, 8, RT_INSTANCES + i * 8 * 72);
}

static struct rp_slot
rp_slot(uint32_t width, uint32_t height, bool swapped, uint64_t indirect)
{
   const uint32_t rays = width * height;
   struct rp_slot s = {.args = rp_args_room(sizeof(struct rp_args)), .width = width, .height = height,
                       .tag = ++rp_tag, .swapped = swapped, .out = rp_room((rays + 1) * 16)};
   const uint32_t stack = rp_room(rays * 64 + 64);
   if (!indirect) {
      const uint32_t at = rp_ind_room(64);
      /* what is there before a dispatch writes it would trace nothing right */
      const uint32_t old[10] = {1, 1, 1, 0, 8, 8, 1, 8, 8, 1};
      memcpy(rt_ptr + at, old, sizeof(old));
      indirect = rt_gpu + at;
   }
   s.indirect = indirect;
   memset(rt_ptr + s.out, 0xff, (rays + 1) * 16);
   const struct rp_args a = {.scene = rt_value(RP_SCENE)->value, .sbt = rt_gpu + RP_STATIC,
                             .stack = rt_gpu + stack, .out = rt_gpu + s.out, .indirect = indirect,
                             .width = width, .height = height, .tag = s.tag};
   memcpy(rt_ptr + s.args, &a, sizeof(a));
   return s;
}

static void
rp_use(uint32_t pipeline, uint64_t address)
{
   const struct kosm_s_table t = {KOSM_HDR(KOSM_OP_S_COMPUTE_TABLE, KOSM_WORDS(t), 0), rp_table};
   rt_put(&t, sizeof(t));
   const struct kosm_s_addr a = {KOSM_HDR(KOSM_OP_S_ADDR, KOSM_WORDS(a), 0), rp_table, kosm_u64_make(address)};
   rt_put(&a, sizeof(a));
   rt_word(KOSM_OP_S_COMPUTE_PIPELINE, pipeline);
}

static void
rp_dispatch(uint32_t op, uint32_t x, uint32_t y, uint32_t z, uint32_t local_x, uint32_t local_y)
{
   const struct kosm_s_dispatch d = {KOSM_HDR(op, KOSM_WORDS(d), 0), {x, y, z},
                                     {(uint16_t)local_x, (uint16_t)local_y, 1}, 0};
   rt_put(&d, sizeof(d));
}

static struct kosm_s_dispatch_indirect
rp_groups(uint64_t at, uint32_t local_x, uint32_t local_y)
{
   return (struct kosm_s_dispatch_indirect){
      .hdr = KOSM_HDR(KOSM_OP_S_DISPATCH_INDIRECT, KOSM_WORDS(struct kosm_s_dispatch_indirect), 0),
      .indirect = kosm_u64_make(at), .local = {(uint16_t)local_x, (uint16_t)local_y, 1}};
}

static struct kosm_s_indirect
rp_threads(uint64_t at)
{
   return (struct kosm_s_indirect){
      KOSM_HDR(KOSM_OP_S_DISPATCH_THREADS_INDIRECT, KOSM_WORDS(struct kosm_s_indirect), 0), kosm_u64_make(at)};
}

/* What follows waits for the stages before it: in the encoder, or in the next
 * by a barrier at this one's end or that one's begin. */
static void
rp_then(uint32_t way, uint32_t after)
{
   if (way % 3 == 0) {
      rt_barrier(KOSM_BARRIER_ENCODER_STAGES, after, MTL_STAGE_DISPATCH);
      return;
   }
   if (way % 3 == 1)
      rt_barrier(KOSM_BARRIER_STAGES, after, MTL_STAGE_DISPATCH);
   rt_word(KOSM_OP_S_END_ENCODER, 0);
   rt_word(KOSM_OP_S_COMPUTE_BEGIN, 0);
   if (way % 3 == 2)
      rt_barrier(KOSM_BARRIER_QUEUE_STAGES, after, MTL_STAGE_DISPATCH);
}

enum { RP_DIRECT, RP_BY_GROUPS, RP_BY_THREADS };

/* The dispatch that writes the arguments, if there is one, and the trace. */
static void
rp_trace(const struct rp_slot *s, uint32_t kind, uint32_t way)
{
   if (kind != RP_DIRECT) {
      rp_use(RP_PREP, rt_gpu + s->args);
      rp_dispatch(KOSM_OP_S_DISPATCH, 1, 1, 1, 1, 1);
      rp_then(way, MTL_STAGE_DISPATCH);
   }
   rp_use(RP_MAIN, rt_gpu + s->args);
   if (kind == RP_BY_GROUPS) {
      const struct kosm_s_dispatch_indirect d = rp_groups(s->indirect, 8, 8);
      rt_put(&d, sizeof(d));
   } else if (kind == RP_BY_THREADS) {
      const struct kosm_s_indirect d = rp_threads(s->indirect + 16);
      rt_put(&d, sizeof(d));
   } else {
      rp_dispatch(KOSM_OP_S_DISPATCH, s->width, s->height, 1, 8, 8);
   }
}

static void
rp_check(const struct rp_slot *s, const char *what)
{
   const uint32_t rays = s->width * s->height;
   const uint32_t (*out)[4] = (const void *)(rt_ptr + s->out);
   for (uint32_t i = 0; i <= rays; i++) {
      const uint32_t k = i % RP_RAYS;
      uint32_t want[4] = {7, 0, 1, s->tag};
      if (i == rays) {
         memset(want, 0xff, sizeof(want)); /* nobody's */
      } else if (k < 8) {
         const bool box = (k & 1) ^ s->swapped;
         want[0] = box ? 2000 + k : 1001 + k;
         want[1] = k;
         want[2] = box ? 1 : 2;
      }
      if (!memcmp(out[i], want, sizeof(want)))
         continue;
      fprintf(stderr, "rt-pipeline: %s: ray %u of %u x %u: %u %u %u %u, expected %u %u %u %u\n", what, i,
              s->width, s->height, out[i][0], out[i][1], out[i][2], out[i][3], want[0], want[1], want[2],
              want[3]);
      fail("rt-pipeline: a ray went wrong");
   }
}

static uint32_t
rp_counted(uint32_t i)
{
   return atomic_load((_Atomic uint32_t *)(rt_ptr + RP_COUNTS) + i);
}

static void
rp_end(uint32_t queue, uint32_t flags)
{
   rt_word(KOSM_OP_S_END_ENCODER, 0);
   rt_commit_as(queue, flags);
}

static void
rp_destroy_all(void)
{
   for (uint32_t i = RP_MAIN; i <= RP_SMALL; i++)
      rt_destroy(i);
   for (uint32_t i = RP_MAIN; i <= RP_COUNT; i++)
      rt_destroy(i + 10);
   rt_destroy(31);
   rt_destroy(RP_BUFFER);
   rt_destroy(100);
   rt_destroy(101);
   rt_destroy(RP_SCENE);
}

/* The context's end, all of its streams encoded: closed, or another opened in
 * its place and that one closed. How long it took, in ns. */
static uint64_t
rp_close(uint32_t *serial, bool reopen)
{
   const uint64_t unmaps0 =
      atomic_load_explicit(&fuzz_ctx_unmaps[RT_CTX], memory_order_acquire);
   const uint64_t t0 = now_ns();
   if (reopen) {
      hc[RT_CTX].dirty = false;
      ctx_open_at(RT_CTX, RT_GPA + (512ull << 20), ++*serial, 8u << 20);
   }
   ctx_close_at(RT_CTX, *serial);
   const uint64_t took = now_ns() - t0;
   /* the limit of a close with work that stands is 2 s: none of this does */
   if (took > 1500000000ull)
      fail("rt-pipeline: a close waited for more than the work there was");
   /* Wait until closer_main has finished draining & unmapping the old context
    * before reusing shared rt_ptr memory for the next round. */
   const uint64_t want = unmaps0 + (reopen ? 2ull : 1ull);
   WAIT("reopened context drained",
        atomic_load_explicit(&fuzz_ctx_unmaps[RT_CTX], memory_order_acquire) >= want);
   return took;
}

static void
rp_trace_test(void)
{
   static const uint32_t sides[][2] = {{256, 256}, {8, 8}, {0, 8}, {64, 40}, {8, 0}, {8, 512}, {0, 0}, {136, 24}};
   enum { SIDES = sizeof(sides) / sizeof(sides[0]) };
   uint64_t rays = 0;
   rp_open(1);
   for (uint32_t round = 0; round < 48; round++) {
      const uint32_t w = sides[round % SIDES][0], h = sides[round % SIDES][1], way = round / SIDES;
      const bool swapped = round & 1;
      rp_at = RP_FIRST; rp_args_at = RP_ARGS; rp_ind_at = RP_INDIRECT;
      rt_begin();
      rt_compute();
      if (!round)
         rp_bottoms();
      rt_order();
      rp_scene(0, swapped);
      struct rp_slot s[3];
      for (uint32_t k = 0; k < 3; k++) {
         s[k] = rp_slot(w, h, swapped, k == 1 && way >= 3 ? rp_buffer() + 256 : 0);
         rp_then(way + k, RT_STAGE_AS);
         rp_trace(&s[k], (k + round) % 3, way);
      }
      rp_end(0, KOSM_COMMIT_AS);
      rt_wait("a build and its traces");
      for (uint32_t k = 0; k < 3; k++) {
         rp_check(&s[k], (k + round) % 3 == RP_DIRECT ? "a dispatch" : "an indirect dispatch");
         rays += w * h;
      }
   }
   if (ld(&rt_ctx->hdr->refusals))
      fail("rt-pipeline trace: something was left out");
   ctx_consumed(RT_CTX);
   rp_destroy_all();
   rt_empty_close("every structure traced");
   printf("PASS rt-pipeline trace: 48 commits, %llu rays\n", (unsigned long long)rays);
}

static void
rp_queues_test(void)
{
   enum { ROUNDS = 12, TURNS = 6 };
   rp_open(1);
   rt_begin();
   rt_compute();
   rp_bottoms();
   rt_order();
   rp_scene(0, false);
   rp_end(0, KOSM_COMMIT_AS);
   for (uint32_t turn = 0; turn < TURNS; turn++) {
      struct rp_slot s[ROUNDS][2];
      rp_at = RP_FIRST; rp_args_at = RP_ARGS; rp_ind_at = RP_INDIRECT;
      for (uint32_t i = 0; i < ROUNDS; i++) {
         const bool swapped = (i ^ turn) & 1;
         rt_begin();
         rt_compute();
         rp_scene(i, swapped);
         rp_end(0, KOSM_COMMIT_AS);
         rt_then(0, 1);
         /* no barrier: the event is the order between queues */
         rt_begin();
         rt_word(KOSM_OP_S_COMPUTE_BEGIN, 0);
         for (uint32_t k = 0; k < 2; k++) {
            s[i][k] = rp_slot(128, 64, swapped, 0);
            rp_trace(&s[i][k], (k + i) % 3, turn);
         }
         rp_end(1, 0);
         rt_then(1, 0);
      }
      rt_wait("two queues in turn");
      for (uint32_t i = 0; i < ROUNDS; i++)
         for (uint32_t k = 0; k < 2; k++)
            rp_check(&s[i][k], "a scene of the other queue");
   }
   ctx_consumed(RT_CTX);
   rp_destroy_all();
   rt_empty_close("every structure of two queues");
   printf("PASS rt-pipeline queues: %u scenes handed over\n", ROUNDS * TURNS);
}

static void
rp_indirect_test(void)
{
   /* the arguments as they lie there, and the threads that come of them */
   static const struct {
      bool threads;
      uint32_t w[6], local, want;
   } cases[] = {
      {false, {4, 2, 1}, 64, 512}, {false, {0, 1, 1}, 64, 0}, {false, {1, 0, 1}, 64, 0}, {false, {1, 1, 0}, 64, 0},
      {false, {0, UINT32_MAX, UINT32_MAX}, 64, 0}, {false, {1u << 18, 1, 1}, 64, 1u << 24},
      {false, {1, 65535, 1}, 32, 65535 * 32}, {false, {3, 5, 7}, 1, 105},
      {true, {100, 3, 1, 32, 1, 1}, 0, 300}, {true, {0, 3, 1, 32, 1, 1}, 0, 0}, {true, {64, 1, 1, 0, 1, 1}, 0, 0},
      {true, {64, 1, 1, 8, 0, 8}, 0, 0}, {true, {4096, 1, 1, 2048, 1, 1}, 0, 0},
      {true, {64, 64, 1, UINT32_MAX, UINT32_MAX, 1}, 0, 0}, {true, {1u << 22, 1, 1, 64, 1, 1}, 0, 1u << 22},
   };
   enum { CASES = sizeof(cases) / sizeof(cases[0]) };
   rp_open(1);
   const uint32_t at = rp_room(CASES * 64);
   rt_begin();
   rt_compute();
   for (uint32_t i = 0; i < CASES; i++) {
      memcpy(rt_ptr + at + i * 64, cases[i].w, sizeof(cases[i].w));
      rp_use(RP_COUNT, rt_gpu + RP_COUNTS + i * 4);
      if (cases[i].threads) {
         const struct kosm_s_indirect d = rp_threads(rt_gpu + at + i * 64);
         rt_put(&d, sizeof(d));
      } else {
         const struct kosm_s_dispatch_indirect d = rp_groups(rt_gpu + at + i * 64, cases[i].local, 1);
         rt_put(&d, sizeof(d));
      }
   }
   rp_end(0, 0);
   rt_wait("arguments of all kinds");
   for (uint32_t i = 0; i < CASES; i++)
      if (rp_counted(i) != cases[i].want) {
         fprintf(stderr, "rt-pipeline indirect: case %u: %u threads, expected %u\n", i, rp_counted(i),
                 cases[i].want);
         fail("rt-pipeline indirect: another number of threads");
      }

   /* Changed all the while: any of the sizes there were, and no harm. */
   uint64_t s = 0x6b6f736d, flips = 0;
   const uint32_t live = rp_room(256);
   _Atomic uint32_t *w = (_Atomic uint32_t *)(rt_ptr + live);
   memset(rt_ptr + live, 0, 256);
   for (uint32_t round = 0; round < 24; round++) {
      memset(rt_ptr + RP_COUNTS, 0, 4096);
      rt_begin();
      rt_compute();
      for (uint32_t i = 0; i < 64; i++) {
         rp_use(RP_COUNT, rt_gpu + RP_COUNTS + i * 4);
         const struct kosm_s_dispatch_indirect g = rp_groups(rt_gpu + live, 8, 8);
         const struct kosm_s_indirect t = rp_threads(rt_gpu + live + 16);
         if (i & 1)
            rt_put(&t, sizeof(t));
         else
            rt_put(&g, sizeof(g));
         rt_barrier(KOSM_BARRIER_ENCODER_STAGES, MTL_STAGE_DISPATCH, MTL_STAGE_DISPATCH);
      }
      rp_end(round & 1, 0);
      while (!rt_all_done() && !ctx_dead(rt_ctx)) {
         /* the group's size is anything */
         const uint32_t k = below(&s, 10);
         atomic_store_explicit(&w[k], k < 7 ? below(&s, 33) : below(&s, 4) ? below(&s, 9) : (uint32_t)rnd(&s),
                               memory_order_relaxed);
         flips++;
      }
      rt_wait("arguments that change");
      for (uint32_t i = 0; i < 64; i++)
         if (rp_counted(i) > 32 * 32 * 32 * (i & 1 ? 1 : 64))
            fail("rt-pipeline indirect: more threads than any arguments asked for");
   }
   if (ld(&rt_ctx->hdr->refusals) || !sentinel_ok())
      fail("rt-pipeline indirect: something was left out, or the sentinel is lost");
   ctx_close_at(RT_CTX, 1);
   printf("PASS rt-pipeline indirect: %u kinds of arguments, %llu changes under the GPU\n", CASES,
          (unsigned long long)flips);
}

/* The error of a stream with this one record behind a pipeline, or without. */
static uint32_t
rp_try(const void *rec, uint32_t bytes, uint32_t pipeline)
{
   rt_begin();
   rt_word(KOSM_OP_S_COMPUTE_BEGIN, 0);
   if (pipeline)
      rp_use(pipeline, rt_gpu + RP_COUNTS);
   rt_put(rec, bytes);
   rp_end(0, 0);
   ctx_consumed(RT_CTX);
   return ctx_dead(rt_ctx) ? rt_ctx->hdr->error : KOSM_ERR_NONE;
}

static void
rp_refused_test(void)
{
   uint32_t serial = 0, n = 0;
   rp_open(++serial);
   const uint64_t end = rt_gpu + RT_BYTES, others = kh_region_get(H->ctx[SENT], 1)->gpu;
   ctx_close_at(RT_CTX, serial);
   enum { HERE, BUFFER };
   const struct {
      const char *name;
      bool threads, buffer;            /* from the region's end, or the buffer's begin */
      int64_t at;
      uint32_t want;
   } cases[] = {
      {"groups in the last 12 bytes", false, false, -12, 0},
      {"groups in the last 8", false, false, -8, KOSM_ERR_REGION},
      {"groups at the end", false, false, 0, KOSM_ERR_REGION},
      {"groups at 2 bytes", false, false, -14, KOSM_ERR_RANGE},
      {"groups at 1 byte", false, false, -4095, KOSM_ERR_RANGE},
      {"threads in the last 24 bytes", true, false, -24, 0},
      {"threads in the last 20", true, false, -20, KOSM_ERR_REGION},
      {"threads in the last 12", true, false, -12, KOSM_ERR_REGION},
      {"threads at 2 bytes", true, false, -26, KOSM_ERR_RANGE},
      {"groups in a buffer's last 12 bytes", false, true, 65536 - 12, 0},
      {"groups over a buffer's end", false, true, 65536 - 8, KOSM_ERR_REGION},
      {"threads in a buffer's last 24 bytes", true, true, 65536 - 24, 0},
      {"threads over a buffer's end", true, true, 65536 - 12, KOSM_ERR_REGION},
   };
   const uint64_t nowhere[] = {0, 4, others, end + (1ull << 40), UINT64_MAX - 3, UINT64_MAX - 11, UINT64_MAX - 23,
                               1ull << 63};
   for (uint32_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++, n++) {
      rp_open(++serial);
      const uint64_t at = (cases[i].buffer ? rp_buffer() : rt_gpu + RT_BYTES) + (uint64_t)cases[i].at;
      const struct kosm_s_dispatch_indirect g = rp_groups(at, 8, 8);
      const struct kosm_s_indirect t = rp_threads(at);
      const uint32_t got = cases[i].threads ? rp_try(&t, sizeof(t), RP_COUNT) : rp_try(&g, sizeof(g), RP_COUNT);
      if (got != cases[i].want) {
         fprintf(stderr, "rt-pipeline refused: %s: error %u, expected %u\n", cases[i].name, got, cases[i].want);
         fail("rt-pipeline refused");
      }
      ctx_close_at(RT_CTX, serial);
   }
   for (uint32_t i = 0; i < 2 * sizeof(nowhere) / sizeof(nowhere[0]); i++, n++) {
      rp_open(++serial);
      const struct kosm_s_dispatch_indirect g = rp_groups(nowhere[i / 2], 8, 8);
      const struct kosm_s_indirect t = rp_threads(nowhere[i / 2]);
      if ((i & 1 ? rp_try(&t, sizeof(t), RP_COUNT) : rp_try(&g, sizeof(g), RP_COUNT)) != KOSM_ERR_REGION)
         fail("rt-pipeline refused: arguments at an address of nobody's");
      ctx_close_at(RT_CTX, serial);
   }
   /* a buffer and a region that were there */
   for (uint32_t i = 0; i < 2; i++, n++) {
      rp_open(++serial);
      const struct kosm_s_dispatch_indirect g = rp_groups(i ? rt_gpu : rp_buffer(), 8, 8);
      if (i) {
         const struct kosm_k_region_free f = {
            .hdr = KOSM_OP_K_REGION_FREE | KOSM_WORDS(f) << 8 | RT_CTX << 16, .region = RT_DATA,
            .serial = kh_region_get(rt_ctx, RT_DATA)->serial, .free_seq = 1};
         kput_raw(&f, sizeof(f));
      } else {
         ctx_consumed(RT_CTX);
         rt_destroy(RP_BUFFER);
         WAIT("the buffer gone", !atomic_load(&rt_ctx->has_graves));
      }
      rt_begin();
      rt_word(KOSM_OP_S_COMPUTE_BEGIN, 0);
      rt_word(KOSM_OP_S_COMPUTE_PIPELINE, RP_COUNT);
      rt_put(&g, sizeof(g));
      rp_end(0, 0);
      ctx_consumed(RT_CTX);
      if (!ctx_dead(rt_ctx) || rt_ctx->hdr->error != KOSM_ERR_REGION)
         fail("rt-pipeline refused: arguments in memory that is gone");
      ctx_close_at(RT_CTX, serial);
   }
   /* the groups */
   struct kosm_s_dispatch d[2];
   struct kosm_s_dispatch_indirect g;
   static const uint16_t local[][3] = {{0, 1, 1}, {8, 0, 8}, {1025, 1, 1}, {33, 32, 1}, {65535, 65535, 65535}};
   for (uint32_t i = 0; i < 3 * sizeof(local) / sizeof(local[0]); i++, n++) {
      rp_open(++serial);
      g = rp_groups(rt_gpu + rp_room(64), 1, 1);
      d[0] = (struct kosm_s_dispatch){KOSM_HDR(i % 3 ? KOSM_OP_S_DISPATCH_GROUPS : KOSM_OP_S_DISPATCH,
                                               KOSM_WORDS(d[0]), 0), {1, 1, 1}, {0}, 0};
      memcpy(d[0].local, local[i / 3], 6);
      memcpy(g.local, local[i / 3], 6);
      if ((i % 3 == 2 ? rp_try(&g, sizeof(g), RP_COUNT) : rp_try(&d[0], sizeof(d[0]), RP_COUNT)) !=
          KOSM_ERR_RANGE)
         fail("rt-pipeline refused: a group of no size");
      ctx_close_at(RT_CTX, serial);
   }
   rp_open(++serial);
   g = rp_groups(rt_gpu + rp_room(64), 1, 1);
   if (rp_try(&g, sizeof(g), 0) != KOSM_ERR_STREAM)
      fail("rt-pipeline refused: a dispatch without a pipeline");
   ctx_close_at(RT_CTX, serial);

   /* More threads than the pipeline takes: left out and counted where the guest
    * sees it, on two queues at once, and what comes behind it runs. */
   enum { EACH = 200 };
   rp_open(++serial);
   const uint32_t one = rp_room(64);
   const uint32_t ones[3] = {1, 1, 1};
   memcpy(rt_ptr + one, ones, sizeof(ones));
   const uint64_t before = atomic_load(&H->st.refusals);
   for (uint32_t q = 0; q < 2; q++) {
      rp_table = q ? 32u : 30u;
      for (uint32_t k = 0; k < 4; k++) {
         rt_begin();
         rt_word(KOSM_OP_S_COMPUTE_BEGIN, 0);
         rp_use(RP_SMALL, rt_gpu + RP_COUNTS);
         for (uint32_t i = 0; i < EACH; i++) {
            if (i % 3 == 0) {
               rp_dispatch(KOSM_OP_S_DISPATCH, 64, 1, 1, 64, 1);
            } else if (i % 3 == 1) {
               rp_dispatch(KOSM_OP_S_DISPATCH_GROUPS, 1, 1, 1, 33, 1);
            } else {
               g = rp_groups(rt_gpu + one, 8, 8);
               rt_put(&g, sizeof(g));
            }
         }
         rp_dispatch(KOSM_OP_S_DISPATCH, 100, 1, 1, 32, 1);
         rp_dispatch(KOSM_OP_S_DISPATCH_GROUPS, 0, 1, 1, 32, 1);
         rp_end(q, 0);
      }
   }
   rp_table = 30u;
   rt_wait("groups too large");
   if (ld(&rt_ctx->hdr->refusals) != 8 * EACH || atomic_load(&H->st.refusals) - before != 8 * EACH ||
       rp_counted(0) != 800) {
      fprintf(stderr, "rt-pipeline refused: %llu counted, %u threads\n",
              (unsigned long long)ld(&rt_ctx->hdr->refusals), rp_counted(0));
      fail("rt-pipeline refused: not each dispatch left out was counted");
   }
   ctx_close_at(RT_CTX, serial);
   if (!sentinel_ok())
      fail("rt-pipeline refused: the sentinel is lost");
   printf("PASS rt-pipeline refused: %u records, %u groups too large counted\n", n + 1, 8 * EACH);
}

static void
rp_teardown_test(void)
{
   uint32_t serial = 0;
   uint64_t slowest = 0;
   for (uint32_t round = 0; round < 24; round++) {
      const uint32_t end = round % 4; /* 0 to the end, 1 closed, 2 reopened, 3 while it builds */
      kosm_host_pipeline_test_hold_ms = end == 3 ? 150 : 0;
      rp_open(++serial);
      rt_begin();
      rt_compute();
      rp_bottoms();
      rt_order();
      rp_scene(0, false);
      rp_end(0, KOSM_COMMIT_AS);
      rt_then(0, 1);
      struct rp_slot s[4];
      for (uint32_t i = 0; i < 4; i++) {
         s[i] = rp_slot(128, 128, false, i & 1 ? rp_buffer() + i * 256 : 0);
         rt_begin();
         rt_compute();
         rp_trace(&s[i], 1 + (i + round) % 2, i);
         rp_end(1, 0);
      }
      ctx_read(RT_CTX);
      if (end != 3) {
         /* read by the helper, and still to run or running */
         ctx_consumed(RT_CTX);
         rp_destroy_all();
      }
      if (!end) {
         rt_wait("dispatches of what is destroyed");
         for (uint32_t i = 0; i < 4; i++)
            rp_check(&s[i], "a dispatch of what is destroyed");
         rt_empty_close("every structure destroyed under a dispatch");
         continue;
      }
      if (end == 3)
         usleep(round * 2000);
      const uint64_t took = rp_close(&serial, end == 2);
      slowest = took > slowest ? took : slowest;
      if (!sentinel_ok())
         fail("rt-pipeline teardown: the sentinel is lost");
   }
   kosm_host_pipeline_test_hold_ms = 0;
   printf("PASS rt-pipeline teardown: 24 contexts, slowest end %.1f ms\n", slowest / 1e6);
}

static void
rp_blob(uint32_t i, uint32_t bytes)
{
   char *text = (char *)rt_ptr;
   snprintf(text, 128, "kernel void b%u(device uint *o [[buffer(0)]]) { o[0] = %u; }\n", i, i);
   const struct kosm_create_library l = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_LIBRARY, KOSM_WORDS(l), KOSM_LIBRARY_MSL), .id = 1000 + i,
      .blob = {RT_DATA, 0}, .size = bytes};
   rput(RT_CTX, &l, sizeof(l));
   ctx_read(RT_CTX);
}

static void
rp_blobs_test(void)
{
   enum { BLOBS = 14, CASES = 400 };
   const uint32_t bytes = 60u << 20;
   if (!H->pipe_async)
      fail("rt-pipeline blobs: no workers");
   /* what waits is bounded, and what does not fit is made all the same */
   rt_open(1);
   memset(rt_ptr, 0, bytes);
   uint64_t most = 0, jobs;
   kh_pipe_async_test_hold_ms = 240;
   for (uint32_t i = 0; i < BLOBS; i++) {
      rp_blob(i, bytes);
      const uint64_t now = kh_pipe_blob_bytes(H, &jobs);
      most = now > most ? now : most;
   }
   kh_pipe_async_test_hold_ms = 0;
   WAIT("large libraries", !atomic_load(&rt_ctx->pending_compiles));
   for (uint32_t i = 0; i < BLOBS; i++) {
      const struct kh_obj *o = kh_obj_get(rt_ctx, 1000 + i, KH_LIBRARY);
      if (!o || !o->mtl)
         fail("rt-pipeline blobs: a large library was not made");
   }
   if (most > KH_PIPE_BLOBS_MOST || most < KH_PIPE_BLOBS_MOST / 2 || kh_pipe_blob_bytes(H, &jobs) ||
       jobs == BLOBS)
      fail("rt-pipeline blobs: the copies that wait have no bound (or the test is too small)");
   /* nor does the cache keep them all: the first is made again */
   struct kosm_host_pipeline_stats was, is;
   kosm_host_pipelines_stats(H->pipelines, &was);
   const uint32_t gone[2] = {KOSM_HDR(KOSM_OP_DESTROY, 2, 1), 1000};
   rput(RT_CTX, gone, sizeof(gone));
   rp_blob(0, bytes);
   WAIT("a large library again", !atomic_load(&rt_ctx->pending_compiles));
   kosm_host_pipelines_stats(H->pipelines, &is);
   if (is.libraries != was.libraries + 1)
      fail("rt-pipeline blobs: 840 MiB of libraries kept");
   ctx_close_at(RT_CTX, 1);

   /* a metallib in name only, as large */
   rt_open(2);
   memset(rt_ptr, 0, bytes);
   memcpy(rt_ptr, "MTLB", 4);
   memcpy(rt_ptr + 16, &bytes, 4);
   const struct kosm_create_library l = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_LIBRARY, KOSM_WORDS(l), KOSM_LIBRARY_METALLIB), .id = 1,
      .blob = {RT_DATA, 0}, .size = bytes};
   rput(RT_CTX, &l, sizeof(l));
   ctx_consumed(RT_CTX);
   if (!ctx_dead(rt_ctx) || rt_ctx->hdr->error != KOSM_ERR_RANGE)
      fail("rt-pipeline blobs: a metallib that is none");
   ctx_close_at(RT_CTX, 2);

   /* a kernel of as many cases as a game's pipeline has shaders */
   rp_open(3);
   const size_t room = CASES * 160 + 1024;
   char *msl = malloc(room);
   uint32_t n = (uint32_t)snprintf(msl, room, "#include <metal_stdlib>\nusing namespace metal;\n"
      "kernel void rp_large(device uint *o [[buffer(0)]], uint3 at [[thread_position_in_grid]]) {\n"
      "  uint state = at.x, x = at.x;\n  for (uint n = 0; n < 8; n++) switch (state %% %u) {\n", CASES);
   for (uint32_t i = 0; i < CASES; i++)
      n += (uint32_t)snprintf(msl + n, room - n, "  case %u: x = x * %uu + %uu; state = x >> 7; break;\n", i, 2 * i + 3, i * 7919);
   snprintf(msl + n, room - n, "  }\n  o[at.x] = x;\n}\n");
   pipe_submit_msl(RT_CTX, 5u << 20, 70, 71, "rp_large", msl);
   free(msl);
   rp_pipeline(72, 71, 32);
   const uint32_t out = rp_room(4096 * 4);
   rt_begin();
   rt_compute();
   rp_use(72, rt_gpu + out);
   rp_dispatch(KOSM_OP_S_DISPATCH, 4096, 1, 1, 32, 1);
   rp_end(0, 0);
   rt_wait("a kernel of many cases");
   for (uint32_t i = 0; i < 4096; i++) {
      uint32_t x = i, state = i;
      for (uint32_t k = 0; k < 8; k++) {
         const uint32_t c = state % CASES;
         x = x * (2 * c + 3) + c * 7919;
         state = x >> 7;
      }
      if (((const uint32_t *)(rt_ptr + out))[i] != x)
         fail("rt-pipeline blobs: a case went wrong");
   }
   ctx_close_at(RT_CTX, 3);
   if (!sentinel_ok())
      fail("rt-pipeline blobs: the sentinel is lost");
   printf("PASS rt-pipeline blobs: %u MiB of %u waited at most, %u cases\n", (uint32_t)(most >> 20),
          BLOBS * 60, CASES);
}

/* A record the helper refuses the context for. */
static void
rp_bad(uint64_t *s)
{
   const uint64_t end = rt_gpu + RT_BYTES;
   const uint64_t at = below(s, 2) ? end - 4 * below(s, 3) : below(s, 2) ? rnd(s) | 1ull << 63 : rt_gpu + 1 + below(s, 3);
   if (below(s, 2)) {
      const struct kosm_s_indirect d = rp_threads(at);
      rt_put(&d, sizeof(d));
   } else {
      const struct kosm_s_dispatch_indirect d = rp_groups(at, 8, 8);
      rt_put(&d, sizeof(d));
   }
}

static void
rp_storm_test(uint64_t seed, double seconds)
{
   enum { CALM, CLOSE, REOPEN, BAD, ENDS, COMMITS = 12 };
   uint64_t s = seed * 0x2545f4914f6cdd1dull, commits = 0, checked = 0, slowest = 0;
   uint32_t lives = 0, serial = 0, ends[ENDS] = {0};
   log_level = KOSM_HOST_LOG_ERROR - 1;
   const uint64_t t0 = now_ns();
   for (; (now_ns() - t0) / 1e9 < seconds || lives < ENDS; lives++) {
      struct rp_slot slot[COMMITS * 3];
      uint32_t slots = 0, left_out = 0, last = 0;
      rp_open(++serial);
      const uint32_t junk = RP_JUNK;
      memset(rt_ptr + junk, 0, 64);
      bool swapped = below(&s, 2);
      rt_begin();
      rt_compute();
      rp_bottoms();
      rt_order();
      rp_scene(0, swapped);
      rp_end(0, KOSM_COMMIT_AS);
      const uint32_t count = 1 + below(&s, COMMITS);
      for (uint32_t i = 1; i <= count; i++, commits++) {
         const uint32_t queue = below(&s, 2);
         const bool build = below(&s, 2);
         rp_table = queue ? 32u : 30u;
         rt_then(last, queue);
         last = queue;
         rt_begin();
         rt_compute();
         if (build) {
            swapped = below(&s, 2);
            rp_scene(i, swapped);
            rp_then(below(&s, 3), RT_STAGE_AS);
         }
         for (uint32_t k = below(&s, 4); k; k--) {
            const uint32_t what = below(&s, 6), way = below(&s, 3);
            if (what < 4) {
               slot[slots] = rp_slot(8 * below(&s, 9), 8 * below(&s, 9), swapped,
                                     below(&s, 2) ? rp_buffer() + slots * 64 : 0);
               rp_trace(&slot[slots++], what % 3, way);
            } else if (what == 4) {
               rp_use(RP_SMALL, rt_gpu + RP_COUNTS);
               rp_dispatch(below(&s, 2) ? KOSM_OP_S_DISPATCH : KOSM_OP_S_DISPATCH_GROUPS, below(&s, 2), 1, 1,
                           33 + below(&s, 900), 1);
               left_out++;
            } else {
               /* arguments that change while they are read, none of them much */
               rp_use(RP_COUNT, rt_gpu + RP_COUNTS + 4);
               const struct kosm_s_indirect d = rp_threads(rt_gpu + junk);
               rt_put(&d, sizeof(d));
            }
            if (below(&s, 2))
               rp_then(way, MTL_STAGE_DISPATCH);
         }
         rp_end(queue, build ? KOSM_COMMIT_AS : 0);
         for (uint32_t k = 0; k < 6; k++)
            atomic_store_explicit((_Atomic uint32_t *)(rt_ptr + junk) + k, k < 3 ? below(&s, 64) : (uint32_t)rnd(&s),
                                  memory_order_relaxed);
      }
      const uint32_t end = below(&s, ENDS);
      ends[end]++;
      if (end == BAD) {
         rp_table = last ? 32u : 30u;
         rt_begin();
         rt_compute();
         rp_use(RP_COUNT, rt_gpu + RP_COUNTS);
         rp_bad(&s);
         rp_end(last, 0);
         ctx_consumed(RT_CTX);
         if (!ctx_dead(rt_ctx))
            fail("rt-pipeline storm: bad arguments were taken");
      } else {
         ctx_consumed(RT_CTX);
         if (below(&s, 2))
            rp_destroy_all();
         if (ctx_dead(rt_ctx))
            fail("rt-pipeline storm: refused with nothing wrong");
      }
      if (end == CALM) {
         rt_wait("the end of a storm");
         for (uint32_t i = 0; i < slots; i++, checked++)
            rp_check(&slot[i], "a storm");
         if (ld(&rt_ctx->hdr->refusals) != left_out)
            fail("rt-pipeline storm: another number of dispatches left out");
      }
      const uint64_t took = rp_close(&serial, end == REOPEN);
      slowest = took > slowest ? took : slowest;
      if (!sentinel_ok())
         fail("rt-pipeline storm: the sentinel is lost");
   }
   printf("PASS rt-pipeline storm: seed %llu, %u contexts (%u to the end, %u closed, %u reopened, %u refused), "
          "%llu commits, %llu dispatches checked, slowest end %.1f ms\n", (unsigned long long)seed, lives,
          ends[CALM], ends[CLOSE], ends[REOPEN], ends[BAD], (unsigned long long)commits,
          (unsigned long long)checked, slowest / 1e6);
}

/* ------------------------------------------------------------------------
 * Inputs of regress/
 * ------------------------------------------------------------------------ */

static struct sb *
rp_input(void)
{
   struct sb *b = sb_new();
   sb_functions_of(b, "#include <metal_stdlib>\nusing namespace metal;\n"
                      "kernel void cs(device uint *o [[buffer(0)]], uint3 i [[thread_position_in_grid]]) { o[i.x & 63] = i.x; }\n",
                   30, (const char *const[]){"cs", NULL}, 34);
   for (uint32_t i = 0; i < 2; i++) {
      const struct kosm_create_compute_pipeline c = {
         .hdr = KOSM_HDR(KOSM_OP_CREATE_COMPUTE_PIPELINE, KOSM_WORDS(c), 0), .id = 42 + i, .function = 34,
         .max_threads = i ? 32 : 64};
      SB_RING(b, c);
   }
   const struct kosm_create_argument_table t = {
      KOSM_HDR(KOSM_OP_CREATE_ARGUMENT_TABLE, KOSM_WORDS(t), 0), 44, 1};
   SB_RING(b, t);
   return b;
}

static void
rp_input_use(struct sb *b, uint32_t pipeline)
{
   const struct kosm_s_table use = {KOSM_HDR(KOSM_OP_S_COMPUTE_TABLE, KOSM_WORDS(use), 0), 44};
   SB_PUT(b, use);
   const struct kosm_s_addr a = {KOSM_HDR(KOSM_OP_S_ADDR, KOSM_WORDS(a), 0), 44, mark_address(SB_DATA, SD_RESULTS)};
   SB_PUT(b, a);
   sb_word(b, KOSM_OP_S_COMPUTE_PIPELINE, pipeline);
}

static struct kosm_s_dispatch_indirect
rp_input_groups(uint32_t offset)
{
   return (struct kosm_s_dispatch_indirect){
      .hdr = KOSM_HDR(KOSM_OP_S_DISPATCH_INDIRECT, KOSM_WORDS(struct kosm_s_dispatch_indirect), 0),
      .indirect = mark_address(SB_DATA, offset), .local = {8, 8, 1}};
}

/* A structure of each kind and a scene, and dispatches behind them in every
 * form, with the barriers a guest writes. */
static struct sb *
rp_input_whole(void)
{
   struct sb *b = rp_input();
   const float shapes[2][9] = {{0, 0, 0, 1, 0, 0, 0, 1, 0}, {0, 0, -1, 1, 1, 0}};
   sb_data(b, SD_VERTICES, shapes, sizeof(shapes));
   const struct kosm_as_geometry g[2] = {
      {.type = KOSM_AS_TRIANGLES, .flags = KOSM_AS_GEOMETRY_OPAQUE, .primitives = 1,
       .vertex_format = KOSM_AS_FORMAT_RGB32_FLOAT, .stride = 12, .input = mark_address(SB_DATA, SD_VERTICES),
       .input_bytes = {36, 0}},
      {.type = KOSM_AS_BOXES, .primitives = 1, .stride = 24, .input = mark_address(SB_DATA, SD_VERTICES + 36)}};
   sb_data(b, SD_GEOMETRY, g, sizeof(g));
   for (uint32_t i = 0; i < 3; i++) {
      const struct kosm_create_as2 r = {
         .hdr = KOSM_HDR(KOSM_OP_CREATE_AS2, KOSM_WORDS(r), 0), .id = SA_FIRST + i, .serial = 1 + i,
         .token_slot = SA_TOKEN + SA_FIRST + i, .size = {SA_SIZE, 0},
         .type = i < 2 ? KOSM_AS2_BOTTOM : KOSM_AS2_TOP};
      SB_RING(b, r);
   }
   struct kosm_as_instance n[2];
   for (uint32_t i = 0; i < 2; i++)
      n[i] = (struct kosm_as_instance){.transform = {1, 0, 0, 0, 1, 0, 0, 0, 1, 10.0f * i, 0, 0}, .mask = 255,
                                       .user_id = i, .token = mark_token(SA_TOKEN + SA_FIRST + i, 0)};
   sb_data(b, SD_INSTANCES, n, sizeof(n));
   const uint32_t sizes[16] = {2, 1, 1, 0, 0, 1, 1, 0, 100, 1, 1, 32, 1, 1};
   sb_data(b, SD_ARGUMENTS, sizes, sizeof(sizes));
   sb_begin(b);
   sb_word(b, KOSM_OP_S_COMPUTE_BEGIN, 0);
   for (uint32_t i = 0; i < 3; i++) {
      struct kosm_s_build_as2 r = {
         .hdr = KOSM_HDR(KOSM_OP_S_BUILD_AS2, KOSM_WORDS(r), KOSM_AS2_BUILD), .dst = SA_FIRST + i,
         .type = i < 2 ? KOSM_AS2_BOTTOM : KOSM_AS2_TOP, .count = i < 2 ? 1 : 2,
         .scratch = mark_address(SB_DATA, SD_SCRATCH + i * SD_ROOM), .scratch_bytes = {SD_ROOM, 0}};
      if (i < 2)
         r.geometries = (struct kosm_ref){SB_DATA, SD_GEOMETRY + i * 80};
      else
         r.instances = mark_address(SB_DATA, SD_INSTANCES);
      if (i == 2) {
         const struct kosm_s_barrier e = {KOSM_HDR(KOSM_OP_S_BARRIER, KOSM_WORDS(e), KOSM_BARRIER_ENCODER_STAGES),
                                          RT_STAGE_AS, RT_STAGE_AS};
         SB_PUT(b, e);
      }
      SB_PUT(b, r);
   }
   struct kosm_s_barrier then = {KOSM_HDR(KOSM_OP_S_BARRIER, KOSM_WORDS(then), KOSM_BARRIER_ENCODER_STAGES),
                                 RT_STAGE_AS, MTL_STAGE_DISPATCH};
   SB_PUT(b, then);
   rp_input_use(b, 42);
   const struct kosm_s_dispatch d = {KOSM_HDR(KOSM_OP_S_DISPATCH, KOSM_WORDS(d), 0), {64, 64, 1}, {8, 8, 1}, 0};
   SB_PUT(b, d);
   then.after = MTL_STAGE_DISPATCH;
   SB_PUT(b, then);
   for (uint32_t i = 0; i < 2; i++) {
      const struct kosm_s_dispatch_indirect by = rp_input_groups(SD_ARGUMENTS + i * 16);
      SB_PUT(b, by);
   }
   const struct kosm_s_indirect threads = {
      KOSM_HDR(KOSM_OP_S_DISPATCH_THREADS_INDIRECT, KOSM_WORDS(threads), 0),
      mark_address(SB_DATA, SD_ARGUMENTS + 32)};
   SB_PUT(b, threads);
   then.hdr = KOSM_HDR(KOSM_OP_S_BARRIER, KOSM_WORDS(then), KOSM_BARRIER_STAGES);
   SB_PUT(b, then);
   sb_word(b, KOSM_OP_S_END_ENCODER, 0);
   sb_commit(b, 0, KOSM_COMMIT_AS);
   /* the other queue goes on with it */
   sb_begin(b);
   sb_word(b, KOSM_OP_S_COMPUTE_BEGIN, 0);
   rp_input_use(b, 42);
   SB_PUT(b, threads);
   /* and one with more threads than its pipeline takes, left out */
   rp_input_use(b, 43);
   SB_PUT(b, d);
   sb_word(b, KOSM_OP_S_END_ENCODER, 0);
   sb_commit(b, 1, 0);
   return b;
}

static int
rp_save(const char *dir)
{
   struct sb *b = rp_input_whole();
   dr_save(dir, "37-rt-pipeline-dispatches", b);
   sb_free(b);
   const struct {
      const char *file;
      bool threads;
      uint32_t at;
   } bad[] = {
      {"38-threads-indirect-over-end-refused", true, SB_BYTES - 12}, /* the grid would fit */
      {"39-groups-indirect-over-end-refused", false, SB_BYTES - 8},
      {"40-groups-indirect-unaligned-refused", false, SD_ARGUMENTS + 2},
   };
   for (uint32_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
      b = rp_input();
      sb_begin(b);
      sb_word(b, KOSM_OP_S_COMPUTE_BEGIN, 0);
      rp_input_use(b, 42);
      const struct kosm_s_dispatch_indirect g = rp_input_groups(bad[i].at);
      const struct kosm_s_indirect t = {
         KOSM_HDR(KOSM_OP_S_DISPATCH_THREADS_INDIRECT, KOSM_WORDS(t), 0), g.indirect};
      if (bad[i].threads)
         SB_PUT(b, t);
      else
         SB_PUT(b, g);
      sb_word(b, KOSM_OP_S_END_ENCODER, 0);
      sb_commit(b, 0, 0);
      dr_save(dir, bad[i].file, b);
      sb_free(b);
   }
   return 0;
}

static int
test_rt_pipeline(int argc, char **argv)
{
   static const char *const names[] = {"trace", "queues", "indirect", "refused", "teardown", "blobs", "storm"};
   const char *what = argc ? argv[0] : "";
   if (!strcmp(what, "save") && argc == 2)
      return rp_save(argv[1]);
   rt_environment(true);
   if (!argc) {
      children_run("rt-pipeline", names, sizeof(names) / sizeof(names[0]));
      puts("PASS rt-pipeline");
      return 0;
   }
   start_helper(true);
   if (!(H->dp->caps.features2 & KOSM_FEATURE2_RT_V2))
      fail("rt-pipeline: RT v2 is not offered");
   if (!strcmp(what, "trace"))
      rp_trace_test();
   else if (!strcmp(what, "queues"))
      rp_queues_test();
   else if (!strcmp(what, "indirect"))
      rp_indirect_test();
   else if (!strcmp(what, "refused"))
      rp_refused_test();
   else if (!strcmp(what, "teardown"))
      rp_teardown_test();
   else if (!strcmp(what, "blobs"))
      rp_blobs_test();
   else if (!strcmp(what, "storm"))
      rp_storm_test(argc > 1 ? strtoull(argv[1], NULL, 0) : 1, argc > 2 ? atof(argv[2]) : 4);
   else
      fail("rt-pipeline trace|queues|indirect|refused|teardown|blobs|storm|save DIR");
   kosm_host_stop(H);
   return 0;
}
