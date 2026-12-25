/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Render pipelines against the pass they draw in (pass_fits): a mismatch must
 * refuse the context before Metal sees the pipeline, whose validation layer
 * ends the process on it, and what Metal takes must go on. So this is to run
 * with MTL_DEBUG_LAYER=1. Then bindings left out. Those of regress/ are written
 * from here: kosm_host_fuzz draw-formats DIR, unbound DIR. Part of
 * kosm_host_fuzz.c.
 */

enum { DR_VERTEX, DR_VOID, DR_MESH, DR_MESH_DARK, DR_LOGIC, DR_LOGIC_MESH };
enum { DR_TAKEN, DR_SKIPPED, DR_REFUSED };

#define DR_SWITCH 1u                   /* a pipeline that fits draws before it */
#define DR_MERGE  2u                   /* and the pass ends and goes on */

struct dr_case {
   const char *name;
   uint8_t end, kind;                  /* DR_TAKEN..., DR_VERTEX... */
   uint16_t pl[KOSM_MAX_COLOR], pl_depth, pl_stencil;
   uint16_t rp[KOSM_MAX_COLOR], depth, stencil;
   uint8_t pl_samples, samples;        /* 0: 1 */
   uint32_t op, how;                   /* op 0: S_DRAW, S_DRAW_MESH */
   uint32_t width_bits, group;         /* mesh: arg bits 1 and 2; threads, 0: 3 */
   const char *file;                   /* of regress/, if it has one */
};

#define BG  80                         /* BGRA8Unorm */
#define SR  81                         /* BGRA8Unorm_sRGB */
#define HF  115                        /* RGBA16Float */
#define Z32 252
#define S8  253
#define ZS  260
static const struct dr_case dr_cases[] = {
   {"the same", DR_TAKEN, DR_VERTEX, {BG}, 0, 0, {BG}},
   {"eight the same", DR_TAKEN, DR_VERTEX, {BG, SR, HF, BG, SR, HF, BG, SR}, 0, 0,
    {BG, SR, HF, BG, SR, HF, BG, SR}},
   {"colours 1 and 6", DR_TAKEN, DR_VERTEX, {0, BG, 0, 0, 0, 0, HF}, 0, 0, {0, BG, 0, 0, 0, 0, HF}},
   {"no colour at all", DR_TAKEN, DR_VERTEX, {0}, 0, 0, {0}, Z32},
   {"a pass with depth beside", DR_TAKEN, DR_VERTEX, {BG}, 0, 0, {BG}, Z32},
   {"a pass with stencil beside", DR_TAKEN, DR_VERTEX, {BG}, 0, 0, {BG}, 0, S8},
   {"a pass with both beside", DR_TAKEN, DR_VERTEX, {BG}, 0, 0, {BG}, ZS, ZS},
   {"depth named, none there", DR_TAKEN, DR_VERTEX, {BG}, Z32, S8, {BG}},
   {"another depth named", DR_TAKEN, DR_VERTEX, {BG}, 250, 0, {BG}, ZS, ZS},
   {"four samples", DR_TAKEN, DR_VERTEX, {BG}, 0, 0, {BG}, 0, 0, 4, 4},
   {"after one that fits", DR_TAKEN, DR_VERTEX, {BG}, 0, 0, {BG}, 0, 0, 0, 0, 0, DR_SWITCH},
   {"in a pass that goes on", DR_TAKEN, DR_VERTEX, {BG}, 0, 0, {BG}, 0, 0, 0, 0, 0, DR_MERGE},
   {"mesh, the same", DR_TAKEN, DR_MESH, {BG}, 0, 0, {BG}},
   {"mesh, depth beside", DR_TAKEN, DR_MESH, {BG}, 0, 0, {BG}, ZS, ZS},
   {"logic, the same", DR_TAKEN, DR_LOGIC, {BG}, 0, 0, {BG}},
   {"logic, depth", DR_TAKEN, DR_LOGIC, {BG}, Z32, 0, {BG}, Z32},
   {"logic, stencil", DR_TAKEN, DR_LOGIC, {BG}, 0, S8, {BG}, 0, S8},
   {"logic, both as one texture", DR_TAKEN, DR_LOGIC, {BG}, Z32, S8, {BG}, ZS, ZS},
   {"logic mesh, the same", DR_TAKEN, DR_LOGIC_MESH, {BG}, Z32, 0, {BG}, Z32},
   {"logic mesh, depth beside", DR_TAKEN, DR_LOGIC_MESH, {BG}, 0, 0, {BG}, Z32},
   {"logic mesh, a multiple of the width", DR_TAKEN, DR_LOGIC_MESH, {BG}, 0, 0, {BG}, .width_bits = 4, .group = 32},
   {"mesh, a multiple of the width", DR_TAKEN, DR_MESH, {BG}, 0, 0, {BG}, .width_bits = 4, .group = 32},
   /* rasterizer discard: Metal asks for nothing, nor does Vulkan */
   {"discard, another colour", DR_TAKEN, DR_VOID, {SR}, 0, 0, {BG}},
   {"discard, a colour not there", DR_TAKEN, DR_VOID, {BG, BG}, 0, 0, {BG}},
   {"discard, a colour not named", DR_TAKEN, DR_VOID, {0}, 0, 0, {BG}},
   {"mesh discard, another colour", DR_TAKEN, DR_MESH_DARK, {SR}, 0, 0, {BG}},
   {"discard, one sample in a pass of four", DR_TAKEN, DR_VOID, {0}, 0, 0, {BG}, 0, 0, 1, 4},
   {"discard, four samples in a pass of one", DR_TAKEN, DR_VOID, {BG}, 0, 0, {BG}, 0, 0, 4, 1},
   {"mesh discard, one sample in a pass of four", DR_TAKEN, DR_MESH_DARK, {0}, 0, 0, {BG}, 0, 0, 1, 4},
   {"depth alone", DR_TAKEN, DR_VERTEX, {0}, Z32, 0, {0}, Z32},
   {"stencil alone", DR_TAKEN, DR_VERTEX, {0}, 0, S8, {0}, 0, S8},
   {"nothing named, only depth there", DR_TAKEN, DR_VERTEX, {0}, 0, 0, {0}, ZS, ZS},

   /* a static rasterizerDiscardEnable with a position: a Vulkan driver has no
    * formats and no samples for it, and the draw is valid */
   {"nothing named", DR_SKIPPED, DR_VERTEX, {0}, 0, 0, {BG}, .file = "35-draw-nothing-named"},
   {"nothing named, depth there too", DR_SKIPPED, DR_VERTEX, {0}, 0, 0, {BG}, ZS, ZS},
   {"nothing named, four samples there", DR_SKIPPED, DR_VERTEX, {0}, 0, 0, {BG}, 0, 0, 1, 4},
   {"nothing named, colour 6 there", DR_SKIPPED, DR_VERTEX, {0}, 0, 0, {0, 0, 0, 0, 0, 0, HF}},
   {"mesh, nothing named", DR_SKIPPED, DR_MESH, {0}, 0, 0, {BG}},
   {"logic mesh, nothing named", DR_SKIPPED, DR_LOGIC_MESH, {0}, 0, 0, {BG}},
   {"nothing named, after one that fits", DR_SKIPPED, DR_VERTEX, {0}, 0, 0, {BG}, 0, 0, 0, 0, 0, DR_SWITCH},

   /* as ever: left out, and the context goes on */
   {"four samples in a pass of one", DR_SKIPPED, DR_VERTEX, {BG}, 0, 0, {BG}, 0, 0, 4, 1},
   {"one sample in a pass of four", DR_SKIPPED, DR_VERTEX, {BG}, 0, 0, {BG}, 0, 0, 1, 4},
   {"logic mesh, no multiple of the width", DR_SKIPPED, DR_LOGIC_MESH, {BG}, 0, 0, {BG}, .width_bits = 4,
    .file = "28-logic-mesh-group-left-out"},
   {"logic mesh, more threads than it takes", DR_SKIPPED, DR_LOGIC_MESH, {BG}, 0, 0, {BG}, .group = 128},
   {"mesh, no multiple of the width", DR_SKIPPED, DR_MESH, {BG}, 0, 0, {BG}, .width_bits = 4},
   {"mesh, more threads than it takes", DR_SKIPPED, DR_MESH, {BG}, 0, 0, {BG}, .group = 128},
   {"mesh, four samples in a pass of one", DR_SKIPPED, DR_MESH, {BG}, 0, 0, {BG}, 0, 0, 4, 1},

   {"sRGB for linear", DR_REFUSED, DR_VERTEX, {SR}, 0, 0, {BG}},
   {"linear for sRGB", DR_REFUSED, DR_VERTEX, {BG}, 0, 0, {SR}},
   {"samples and format", DR_REFUSED, DR_VERTEX, {SR}, 0, 0, {BG}, 0, 0, 4, 1},
   {"only depth named, a colour there", DR_REFUSED, DR_VERTEX, {0}, Z32, 0, {BG}, Z32},
   {"a colour, and only depth there", DR_REFUSED, DR_VERTEX, {BG}, 0, 0, {0}, Z32},
   {"two colours the wrong way round", DR_REFUSED, DR_VERTEX, {BG, SR}, 0, 0, {SR, BG}},
   {"another after one that fits", DR_REFUSED, DR_VERTEX, {SR}, 0, 0, {BG}, 0, 0, 0, 0, 0, DR_SWITCH},
   {"another in a pass that goes on", DR_REFUSED, DR_VERTEX, {SR}, 0, 0, {BG}, 0, 0, 0, 0, 0, DR_MERGE},
   {"mesh, sRGB for linear", DR_REFUSED, DR_MESH, {SR}, 0, 0, {BG}},
   {"mesh, a colour not there", DR_REFUSED, DR_MESH, {BG, BG}, 0, 0, {BG}},
   {"mesh, a colour not named", DR_REFUSED, DR_MESH, {0, BG}, 0, 0, {BG, BG}},
   {"mesh, a group wrapped round to one thread", DR_REFUSED, DR_MESH, {BG}, 0, 0, {BG}, .group = UINT32_MAX,
    .file = "36-mesh-group-wrapped-refused"},
   {"mesh, an object group wrapped round", DR_REFUSED, DR_MESH, {BG}, 0, 0, {BG}, .group = UINT32_MAX,
    .op = KOSM_OP_S_DRAW_MESH_INDIRECT},
   {"logic, sRGB for linear", DR_REFUSED, DR_LOGIC, {SR}, 0, 0, {BG}},
   {"logic, depth not there", DR_REFUSED, DR_LOGIC, {BG}, Z32, 0, {BG}},
   {"logic, depth not named", DR_REFUSED, DR_LOGIC, {BG}, 0, 0, {BG}, Z32},
   {"logic, another depth", DR_REFUSED, DR_LOGIC, {BG}, 250, 0, {BG}, Z32},
   {"logic, stencil not there", DR_REFUSED, DR_LOGIC, {BG}, 0, S8, {BG}},
   {"logic, stencil not named", DR_REFUSED, DR_LOGIC, {BG}, 0, 0, {BG}, 0, S8},
   {"logic, one texture for two", DR_REFUSED, DR_LOGIC, {BG}, Z32, 0, {BG}, ZS, ZS},
   {"logic, two textures for one", DR_REFUSED, DR_LOGIC, {BG}, Z32, S8, {BG}, Z32, S8},
   {"logic mesh, sRGB for linear", DR_REFUSED, DR_LOGIC_MESH, {SR}, 0, 0, {BG}},
   /* every other draw there is */
   {"a short draw", DR_REFUSED, DR_VERTEX, {SR}, 0, 0, {BG}, 0, 0, 0, 0, KOSM_OP_S_DRAW_SHORT},
   {"an indexed draw", DR_REFUSED, DR_VERTEX, {SR}, 0, 0, {BG}, 0, 0, 0, 0, KOSM_OP_S_DRAW_INDEXED},
   {"a short indexed draw", DR_REFUSED, DR_VERTEX, {SR}, 0, 0, {BG}, 0, 0, 0, 0,
    KOSM_OP_S_DRAW_INDEXED_SHORT},
   {"an indirect draw", DR_REFUSED, DR_VERTEX, {SR}, 0, 0, {BG}, 0, 0, 0, 0, KOSM_OP_S_DRAW_INDIRECT},
   {"an indexed indirect draw", DR_REFUSED, DR_VERTEX, {SR}, 0, 0, {BG}, 0, 0, 0, 0,
    KOSM_OP_S_DRAW_INDEXED_INDIRECT},
   {"a multi draw", DR_REFUSED, DR_VERTEX, {SR}, 0, 0, {BG}, 0, 0, 0, 0, KOSM_OP_S_MULTI_DRAW},
   {"an indirect mesh draw", DR_REFUSED, DR_MESH, {SR}, 0, 0, {BG}, 0, 0, 0, 0,
    KOSM_OP_S_DRAW_MESH_INDIRECT},
};

/* The sides of a group whose threads are 1 in 64 bits, and 2^65 + 1. */
#define DR_WRAPPED UINT32_MAX
#define WRAPPED {7623851, 1229673, 3935371}

static const char *const dr_msl =
   "#include <metal_stdlib>\nusing namespace metal;\nstruct V { float4 p [[position]]; };\n"
   "vertex V vs(uint i [[vertex_id]]) { return V{float4(i & 1, i >> 1, 0, 1)}; }\n"
   "vertex void vd(uint i [[vertex_id]]) {}\n"
   "[[mesh, max_total_threads_per_threadgroup(64)]] void mo(mesh<V, void, 3, 1, topology::triangle> m, uint i [[thread_index_in_threadgroup]]) {\n"
   "   m.set_primitive_count(1); if (i < 3) { m.set_vertex(i, V{float4(i & 1, i >> 1, 0, 1)}); m.set_index(i, i); } }\n"
   "fragment void fs() {}\n";

static void
dr_pipeline(struct sb *b, uint32_t id, const struct dr_case *k, bool fits)
{
   const uint16_t *color = fits ? k->rp : k->pl;
   const uint8_t samples = fits ? k->samples : k->pl_samples;
   const bool logic = k->kind == DR_LOGIC || k->kind == DR_LOGIC_MESH;
   const uint32_t arg = logic ? KOSM_PL_LOGIC_ENABLE | 6u << KOSM_PL_LOGIC_SHIFT : 0;
   if (k->kind == DR_MESH || k->kind == DR_MESH_DARK || k->kind == DR_LOGIC_MESH) {
      struct kosm_create_mesh_pipeline p = {
         .hdr = KOSM_HDR(KOSM_OP_CREATE_MESH_PIPELINE, KOSM_WORDS(p), arg | k->width_bits), .id = id, .mesh_fn = 33,
         .fragment_fn = 34, .raster_samples = samples, .rasterization = k->kind != DR_MESH_DARK,
         .max_amplification = 1, .logic_depth = (uint8_t)k->pl_depth, .logic_stencil = (uint8_t)k->pl_stencil};
      memcpy(p.color_format, color, sizeof(p.color_format));
      SB_RING(b, p);
      return;
   }
   struct kosm_create_render_pipeline p = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_RENDER_PIPELINE, KOSM_WORDS(p),
                      arg | (k->op == KOSM_OP_S_MULTI_DRAW ? KOSM_PL_MULTI_DRAW : 0)),
      .id = id, .vertex = k->kind == DR_VOID ? 32 : 31, .fragment = k->kind == DR_VOID ? 0 : 34,
      .topology_class = MTL_PRIMITIVE_TOPOLOGY_CLASS_TRIANGLE, .raster_samples = samples,
      .rasterization = 1, .max_amplification = 1, .depth_format = k->pl_depth,
      .stencil_format = k->pl_stencil};
   memcpy(p.color_format, color, sizeof(p.color_format));
   SB_RING(b, p);
}

static void
dr_pass(struct sb *b, const struct dr_case *k)
{
   struct {
      struct kosm_s_render_begin b;
      struct kosm_attachment a[10];
   } r = {.b = {.width = 64, .height = 64, .layers = 1, .samples = k->samples ? k->samples : 1}};
   uint32_t n = 0, mask = 0;
   for (uint32_t i = 0; i < KOSM_MAX_COLOR + 2; i++) {
      if (!(i < KOSM_MAX_COLOR ? k->rp[i] : i == KOSM_MAX_COLOR ? k->depth : k->stencil))
         continue;
      const bool one = i > KOSM_MAX_COLOR && k->depth == ZS;
      r.a[n++] = (struct kosm_attachment){
         .texture = 10 + (one ? KOSM_MAX_COLOR : i),
         .actions = 1u << KOSM_ATT_LOAD_SHIFT | 1u << KOSM_ATT_STORE_SHIFT};
      mask |= 1u << i;
   }
   const uint32_t bytes = sizeof(r.b) + n * sizeof(r.a[0]);
   r.b.hdr = KOSM_HDR(KOSM_OP_S_RENDER_BEGIN, bytes / 4, mask);
   sb_put(b, &r, bytes);
}

static void
dr_draw(struct sb *b, uint32_t op, uint32_t group)
{
   const struct kosm_u64 at = mark_address(SB_DATA, 0);
   const struct kosm_u64 indices = mark_address(SB_DATA, 256), room = {12, 0};
   switch (op) {
   case KOSM_OP_S_DRAW_SHORT: {
      const struct kosm_s_draw_short r = {KOSM_HDR(op, KOSM_WORDS(r), 3), 0, 3};
      SB_PUT(b, r);
      break;
   }
   case KOSM_OP_S_DRAW_INDEXED: {
      const struct kosm_s_draw_indexed r = {KOSM_HDR(op, KOSM_WORDS(r), 3), 3, 1, 0, 0, indices, room};
      SB_PUT(b, r);
      break;
   }
   case KOSM_OP_S_DRAW_INDEXED_SHORT: {
      const struct kosm_s_index_base i = {
         .hdr = KOSM_HDR(KOSM_OP_S_INDEX_BASE, KOSM_WORDS(i), 0), .address = indices, .length = room};
      const struct kosm_s_draw_indexed_short r = {KOSM_HDR(op, KOSM_WORDS(r), 3), 3, 0, 0};
      SB_PUT(b, i);
      SB_PUT(b, r);
      break;
   }
   case KOSM_OP_S_DRAW_INDIRECT: {
      const struct kosm_s_indirect r = {KOSM_HDR(op, KOSM_WORDS(r), 3), at};
      SB_PUT(b, r);
      break;
   }
   case KOSM_OP_S_DRAW_INDEXED_INDIRECT: {
      const struct kosm_s_draw_indexed_indirect r = {KOSM_HDR(op, KOSM_WORDS(r), 3), indices, room, at};
      SB_PUT(b, r);
      break;
   }
   case KOSM_OP_S_MULTI_DRAW:
      sb_word(b, op, 0);
      break;
   case KOSM_OP_S_DRAW_MESH: {
      struct kosm_s_draw_mesh r = {KOSM_HDR(op, KOSM_WORDS(r), 0), {1, 1, 1}, {0, 0, 0},
                                   {group ? group : 3, 1, 1}};
      if (group == DR_WRAPPED)
         memcpy(r.mesh_tg, (const uint32_t[3])WRAPPED, sizeof(r.mesh_tg));
      SB_PUT(b, r);
      break;
   }
   case KOSM_OP_S_DRAW_MESH_INDIRECT: {
      struct kosm_s_draw_mesh_indirect r = {KOSM_HDR(op, KOSM_WORDS(r), 0), at, {0, 0, 0},
                                            {group ? group : 3, 1, 1}};
      if (group == DR_WRAPPED) {
         memcpy(r.object_tg, (const uint32_t[3])WRAPPED, sizeof(r.object_tg));
         r.mesh_tg[0] = 3;
      }
      SB_PUT(b, r);
      break;
   }
   default: {
      const struct kosm_s_draw r = {KOSM_HDR(KOSM_OP_S_DRAW, KOSM_WORDS(r), 3), 0, 3, 1, 0};
      SB_PUT(b, r);
   }
   }
}

static struct sb *
dr_input(const struct dr_case *k)
{
   struct sb *b = sb_new();
   const uint8_t samples = k->samples ? k->samples : 1;
   for (uint32_t i = 0; i < KOSM_MAX_COLOR + 2; i++) {
      const uint32_t f = i < KOSM_MAX_COLOR ? k->rp[i] : i == KOSM_MAX_COLOR ? k->depth : k->stencil;
      if (f)
         sb_texture(b, 10 + i, f, samples, 1, 5);
   }
   sb_functions_of(b, dr_msl, 30, (const char *const[]){"vs", "vd", "mo", "fs", NULL}, 31);
   dr_pipeline(b, 40, k, false);
   if (k->how)
      dr_pipeline(b, 41, k, true);
   const bool mesh = k->kind == DR_MESH || k->kind == DR_MESH_DARK || k->kind == DR_LOGIC_MESH;
   const uint32_t draw = mesh ? KOSM_OP_S_DRAW_MESH : KOSM_OP_S_DRAW;
   sb_begin(b);
   dr_pass(b, k);
   if (k->how) {
      sb_word(b, KOSM_OP_S_RENDER_PIPELINE, 41);
      dr_draw(b, draw, k->group);
   }
   if (k->how & DR_MERGE) {
      sb_word(b, KOSM_OP_S_END_ENCODER, 0);
      dr_pass(b, k);
   }
   sb_word(b, KOSM_OP_S_RENDER_PIPELINE, 40);
   dr_draw(b, k->op ? k->op : draw, k->group);
   dr_draw(b, k->op ? k->op : draw, k->group);
   sb_word(b, KOSM_OP_S_END_ENCODER, 0);
   sb_commit(b, 0, 0);
   return b;
}

static void
dr_save(const char *dir, const char *file, const struct sb *b)
{
   char path[1024];
   snprintf(path, sizeof(path), "%s/%s.kdmp", dir, file);
   if (!save(path, &b->in, 0, b->in.n))
      fail("cannot write there");
}

static uint32_t
dr_run(const struct dr_case *k, uint32_t slot)
{
   static const char *const ends[] = {"taken", "left out", "refused"};
   struct sb *b = dr_input(k);
   const uint64_t before = atomic_load(&H->st.refusals);
   const struct outcome o = play(&b->in, 0, b->in.n);
   const uint64_t left = atomic_load(&H->st.refusals) - before;
   sb_free(b);
   const uint32_t end = o.refused ? DR_REFUSED : left ? DR_SKIPPED : DR_TAKEN;
   if (o.sentinel && end == k->end && (end != DR_SKIPPED || left == 2))
      return 0;
   fprintf(stderr, "draw-formats: %s (colour %u): %s, %llu left out\n", k->name, slot,
           o.sentinel ? ends[end] : "the helper is lost", (unsigned long long)left);
   return 1;
}

static int
test_draw_formats(const char *dir)
{
   for (uint32_t i = 0; dir && i < sizeof(dr_cases) / sizeof(dr_cases[0]); i++)
      if (dr_cases[i].file) {
         struct sb *b = dr_input(&dr_cases[i]);
         dr_save(dir, dr_cases[i].file, b);
         sb_free(b);
      }
   if (dir)
      return 0;
   start_helper(false);
   const uint32_t features = H->dp->caps.features;
   uint32_t bad = 0, ran = 0;
   for (uint32_t i = 0; i < sizeof(dr_cases) / sizeof(dr_cases[0]); i++) {
      const struct dr_case *k = &dr_cases[i];
      if (((k->kind == DR_LOGIC || k->kind == DR_LOGIC_MESH) && !(features & KOSM_FEATURE_LOGIC_OP)) ||
          (k->op == KOSM_OP_S_MULTI_DRAW && !(features & KOSM_FEATURE_MULTI_DRAW))) {
         printf("draw-formats: %s: not on this Mac\n", k->name);
         continue;
      }
      bad += dr_run(k, 0);
      ran++;
   }
   /* and each slot by itself, the other seven as they should be */
   for (uint32_t i = 0; i < KOSM_MAX_COLOR; i++)
      for (uint32_t way = 0; way < 6; way++) {
         struct dr_case k = {.name = way % 3 == 0 ? "another format" : way % 3 == 1 ? "not in the pass" : "not named",
                             .end = DR_REFUSED, .kind = way < 3 ? DR_VERTEX : DR_MESH,
                             .pl = {BG, BG, BG, BG, BG, BG, BG, BG}, .rp = {BG, BG, BG, BG, BG, BG, BG, BG}};
         if (way % 3 == 0)
            k.pl[i] = SR;
         else if (way % 3 == 1)
            k.rp[i] = 0;
         else
            k.pl[i] = 0;
         bad += dr_run(&k, i);
         ran++;
      }
   kosm_host_stop(H);
   if (bad)
      fail("draw-formats");
   printf("PASS draw-formats: %u pipelines against their pass\n", ran);
   return 0;
}
#undef BG
#undef SR
#undef HF
#undef Z32
#undef S8
#undef ZS

/* Functions that read and write what nobody bound, on the GPU: Metal's
 * validation layer would end the process on each; the commits are to complete
 * without an error. And draws of no instance and dispatches of no thread,
 * which Vulkan allows and Metal does not. */
static const char *const ub_msl =
   "#include <metal_stdlib>\nusing namespace metal;\nstruct V { float4 p [[position]]; };\n"
   "vertex V vs(uint i [[vertex_id]], device float *b [[buffer(0)]]) { return V{float4(i & 1, i >> 1, b[i], 1)}; }\n"
   "fragment void fs(device float *b [[buffer(2)]]) { b[0] = 1; }\n"
   "[[mesh]] void mo(mesh<V, void, 3, 1, topology::triangle> m, device float *b [[buffer(1)]], uint i [[thread_index_in_threadgroup]]) {\n"
   "   m.set_primitive_count(1); if (i < 3) { m.set_vertex(i, V{float4(i & 1, i >> 1, b[i], 1)}); m.set_index(i, i); } }\n"
   "kernel void cs(device uint *b [[buffer(0)]], device uint *to [[buffer(1)]], uint3 i [[thread_position_in_grid]]) { to[i.x] = b[i.x] + 1; }\n";

enum { UB_NO_TABLE, UB_NEVER_SET, UB_NULL, UB_SOME_STAGES, UB_EMPTY, UB_SMALL, UB_WAYS };

static struct sb *
ub_input(uint32_t way, uint32_t what)
{
   struct sb *b = sb_new();
   sb_texture(b, 10, 252, 1, 1, 5);
   sb_functions_of(b, ub_msl, 30, (const char *const[]){"vs", "fs", "mo", "cs", NULL}, 31);
   const struct kosm_create_render_pipeline p = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_RENDER_PIPELINE, KOSM_WORDS(p), 0), .id = 40, .vertex = 31, .fragment = 32,
      .topology_class = MTL_PRIMITIVE_TOPOLOGY_CLASS_TRIANGLE, .raster_samples = 1, .rasterization = 1,
      .max_amplification = 1};
   SB_RING(b, p);
   const struct kosm_create_mesh_pipeline m = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_MESH_PIPELINE, KOSM_WORDS(m), 0), .id = 41, .mesh_fn = 33,
      .fragment_fn = 32, .raster_samples = 1, .rasterization = 1, .max_amplification = 1};
   SB_RING(b, m);
   const struct kosm_create_compute_pipeline c = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_COMPUTE_PIPELINE, KOSM_WORDS(c), 0), .id = 42, .function = 34,
      .max_threads = 64};
   SB_RING(b, c);
   const struct kosm_create_argument_table t = {
      KOSM_HDR(KOSM_OP_CREATE_ARGUMENT_TABLE, KOSM_WORDS(t), 0), 43, way == UB_SMALL ? 1 : 3};
   SB_RING(b, t);
   sb_begin(b);
   if (way == UB_NULL)
      for (uint32_t i = 0; i < 3; i++) {
         const struct kosm_s_addr a = {KOSM_HDR(KOSM_OP_S_ADDR, KOSM_WORDS(a), i), 43, {0, 0}};
         SB_PUT(b, a);
      }
   struct kosm_s_table use = {.table = 43};
   if (what == 2) {
      sb_word(b, KOSM_OP_S_COMPUTE_BEGIN, 0);
      use.hdr = KOSM_HDR(KOSM_OP_S_COMPUTE_TABLE, KOSM_WORDS(use), 0);
      if (way == UB_NEVER_SET || way == UB_NULL || way >= UB_EMPTY)
         SB_PUT(b, use);
      sb_word(b, KOSM_OP_S_COMPUTE_PIPELINE, 42);
      const struct kosm_s_dispatch d = {KOSM_HDR(KOSM_OP_S_DISPATCH, KOSM_WORDS(d), 0), {64, 1, 1}, {8, 1, 1}, 0};
      if (way != UB_EMPTY) {
         /* of no group, as the memory has it */
         const struct kosm_s_dispatch_indirect i = {
            .hdr = KOSM_HDR(KOSM_OP_S_DISPATCH_INDIRECT, KOSM_WORDS(i), 0), .local = {8, 1, 1},
            .indirect = mark_address(SB_DATA, 0)};
         SB_PUT(b, i);
         SB_PUT(b, d);
      }
      for (uint32_t i = 0; way == UB_EMPTY && i < 6; i++) {
         struct kosm_s_dispatch none = d;
         none.hdr = KOSM_HDR(i & 1 ? KOSM_OP_S_DISPATCH_GROUPS : KOSM_OP_S_DISPATCH, KOSM_WORDS(none), 0);
         none.grid[i / 2] = 0;
         SB_PUT(b, none);
      }
   } else {
      const struct {
         struct kosm_s_render_begin b;
         struct kosm_attachment a;
      } r = {.b = {.hdr = KOSM_HDR(KOSM_OP_S_RENDER_BEGIN, KOSM_WORDS(r), 1u << 8), .width = 64, .height = 64,
                   .layers = 1, .samples = 1},
             .a = {.texture = 10, .actions = 1u << KOSM_ATT_STORE_SHIFT}};
      SB_PUT(b, r);
      use.hdr = KOSM_HDR(KOSM_OP_S_RENDER_TABLE, KOSM_WORDS(use), way == UB_SOME_STAGES ? 2 : 0x1f);
      if (way != UB_NO_TABLE)
         SB_PUT(b, use);
      sb_word(b, KOSM_OP_S_RENDER_PIPELINE, 40 + what);
      if (way != UB_EMPTY) {
         dr_draw(b, what ? KOSM_OP_S_DRAW_MESH : KOSM_OP_S_DRAW, 0);
      } else if (what) {
         const struct kosm_s_draw_mesh none = {KOSM_HDR(KOSM_OP_S_DRAW_MESH, KOSM_WORDS(none), 0), {4, 0, 1},
                                               {0, 0, 0}, {3, 1, 1}};
         SB_PUT(b, none);
      } else {
         const struct kosm_s_draw none = {KOSM_HDR(KOSM_OP_S_DRAW, KOSM_WORDS(none), 3), 0, 3, 0, 0};
         SB_PUT(b, none);
         const struct kosm_s_draw_indexed no_index = {
            KOSM_HDR(KOSM_OP_S_DRAW_INDEXED, KOSM_WORDS(no_index), 3), 3, 0, 0, 0, mark_address(SB_DATA, 0), {12, 0}};
         SB_PUT(b, no_index);
      }
   }
   sb_word(b, KOSM_OP_S_END_ENCODER, 0);
   sb_commit(b, 0, 0);
   return b;
}

/* One record of a compute encoder. */
static struct sb *
one_input(const void *rec, uint32_t bytes)
{
   struct sb *b = sb_new();
   sb_texture(b, 10, 80, 1, 1, 5);
   sb_texture(b, 11, 115, 1, 1, 5);
   sb_functions_of(b, ub_msl, 30, (const char *const[]){"cs", NULL}, 34);
   const struct kosm_create_compute_pipeline c = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_COMPUTE_PIPELINE, KOSM_WORDS(c), 0), .id = 42, .function = 34,
      .max_threads = 64};
   SB_RING(b, c);
   sb_begin(b);
   sb_word(b, KOSM_OP_S_COMPUTE_BEGIN, 0);
   sb_word(b, KOSM_OP_S_COMPUTE_PIPELINE, 42);
   sb_put(b, rec, bytes);
   sb_word(b, KOSM_OP_S_END_ENCODER, 0);
   sb_commit(b, 0, 0);
   return b;
}

#define TG(index, length_) .tg = {KOSM_HDR(KOSM_OP_S_THREADGROUP_MEMORY, 2, index), length_}
#define THREADS(op, x, local_) .d = {KOSM_HDR(op, KOSM_WORDS(struct kosm_s_dispatch), 0), {x, 1, 1}, {local_, 1, 1}, 0}
#define COPY(op, texture_, bytes, at)                                                              \
   .c = {.hdr = KOSM_HDR(op, KOSM_WORDS(struct kosm_s_copy_buffer_texture), 0), .buffer = {SB_DATA, at}, \
         .texture = texture_, .stride = 64 * (bytes), .size = {64, 64, 1}}
static const struct one_case {
   const char *name;
   bool refused;
   union {
      struct kosm_s_tg_mem tg;
      struct kosm_s_dispatch d;
      struct kosm_s_copy_buffer_texture c;
   };
   const char *file;                   /* of regress/, if it has one */
} one_cases[] = {
   {"16 bytes of threadgroup memory", false, TG(0, 16)},
   {"as much as there is, at the last index", false, TG(30, 32768)},
   {"none", false, TG(1, 0)},
   {"past the last index", true, TG(31, 16)},
   {"24 bytes", true, TG(0, 24)},
   {"more than there is", true, TG(0, 262144), .file = "32-threadgroup-length-refused"},
   {"near 2^32 bytes", true, TG(0, UINT32_MAX - 15)},
   {"2^32 threads in whole groups", true, THREADS(KOSM_OP_S_DISPATCH, UINT32_MAX, 8),
    .file = "33-dispatch-past-32-bits-refused"},
   {"2^32 threads of groups", true, THREADS(KOSM_OP_S_DISPATCH_GROUPS, 1u << 29, 8)},
   {"texels from a texel on", false, COPY(KOSM_OP_S_COPY_TEXTURE_BUFFER, 10, 4, 4)},
   {"texels to a texture from a texel on", false, COPY(KOSM_OP_S_COPY_BUFFER_TEXTURE, 11, 8, 8)},
   {"texels from half a texel on", true, COPY(KOSM_OP_S_COPY_TEXTURE_BUFFER, 10, 4, 2),
    .file = "34-copy-offset-refused"},
   {"texels to a texture from half a texel on", true, COPY(KOSM_OP_S_COPY_BUFFER_TEXTURE, 11, 8, 4)},
};
#undef TG
#undef THREADS
#undef COPY

static struct sb *
one_case_input(const struct one_case *k)
{
   return one_input(&k->tg, kosm_hdr_words(k->tg.hdr) * 4);
}

static int
test_unbound(const char *dir)
{
   static const char *const files[UB_WAYS][3] = {
      {"23-draw-no-table", NULL, "24-dispatch-no-table"}, {"25-draw-never-set", NULL, "26-dispatch-never-set"},
      [UB_EMPTY] = {"29-draw-no-instances", NULL, "30-dispatch-nothing"},
      [UB_SMALL] = {"31-draw-small-table"}};

   static const char *const ways[UB_WAYS] = {"no table", "a table never set", "address 0", "some stages", "nothing to do",
                                        "a table of one buffer"};
   static const char *const whats[] = {"draw", "mesh draw", "dispatch"};
   for (uint32_t i = 0; dir && i < UB_WAYS * 3; i++)
      if (files[i / 3][i % 3]) {
         struct sb *b = ub_input(i / 3, i % 3);
         dr_save(dir, files[i / 3][i % 3], b);
         sb_free(b);
      }
   if (dir) {
      for (uint32_t i = 0; i < sizeof(one_cases) / sizeof(one_cases[0]); i++)
         if (one_cases[i].file) {
            struct sb *b = one_case_input(&one_cases[i]);
            dr_save(dir, one_cases[i].file, b);
            sb_free(b);
         }
      return 0;
   }
   start_helper(true);
   uint32_t bad = 0;
   for (uint32_t way = 0; way < UB_WAYS; way++)
      for (uint32_t what = 0; what < 3; what++) {
         struct sb *b = ub_input(way, what);
         const uint64_t refusals = atomic_load(&H->st.refusals), done = atomic_load(&H->st.completed);
         const struct outcome o = play(&b->in, 0, b->in.n);
         if (o.refused || !o.sentinel || atomic_load(&H->st.refusals) != refusals ||
             atomic_load(&H->st.completed) == done ||
             ld32(&kb->ctx[SB_CTX].state) != KOSM_STATE_OK) {
            fprintf(stderr, "unbound: a %s with %s: not as any other\n", whats[what], ways[way]);
            bad++;
         }
         sb_free(b);
      }
   for (uint32_t i = 0; i < sizeof(one_cases) / sizeof(one_cases[0]); i++) {
      struct sb *b = one_case_input(&one_cases[i]);
      const struct outcome o = play(&b->in, 0, b->in.n);
      if (o.refused != one_cases[i].refused || !o.sentinel || ld32(&kb->ctx[SB_CTX].state) == KOSM_STATE_LOST) {
         fprintf(stderr, "unbound: %s: %s\n", one_cases[i].name, o.refused ? "refused" : "taken");
         bad++;
      }
      sb_free(b);
   }
   kosm_host_stop(H);
   if (bad)
      fail("unbound");
   printf("PASS unbound: %u draws and dispatches ran, %zu records as they should be\n", UB_WAYS * 3,
          sizeof(one_cases) / sizeof(one_cases[0]));
   return 0;
}
