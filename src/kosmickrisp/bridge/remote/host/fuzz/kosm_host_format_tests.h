/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * The colour formats of render and mesh pipelines against Metal, which asserts
 * on one it cannot render to, blend, or cover by alpha: what this Mac's Metal
 * takes the helper must build, what it asserts on the helper must refuse.
 * Part of kosm_host_fuzz.c.
 */

#define PF_CTX   60u
#define PF_FIRST 100u                 /* pipeline ids */

enum pf_how { PF_PLAIN, PF_BLEND, PF_COVERAGE, PF_HOWS };
enum pf_kind { PF_RENDER, PF_MESH, PF_LOGIC, PF_LOGIC_MESH, PF_KINDS };

static const char *const pf_how_names[] = {"plain", "blended", "alpha to coverage"};
static const char *const pf_kind_names[] = {"render", "mesh", "logic", "logic mesh"};

static const char *const pf_msl =
   "#include <metal_stdlib>\nusing namespace metal;\n"
   "struct V { float4 p [[position]]; };\n"
   "vertex V f_v(uint i [[vertex_id]]) { V v; v.p = float4(i, i, 0, 1); return v; }\n"
   "[[mesh]] void f_m(mesh<V, void, 3, 1, topology::triangle> m) { m.set_primitive_count(0); }\n"
   "fragment float4 f_f() { return 0.5; }\n"
   "fragment uint4 f_u() { return 7; }\n"
   "fragment int4 f_i() { return 7; }\n";
/* function ids; the fragment function of a class: KH_FMT_FLOAT, UINT, SINT */
enum { PF_VERTEX = 11, PF_MESH_FN = 13, PF_FRAGMENT = 15 };

static sigjmp_buf pf_no;
static pthread_t pf_thread;

/* Metal checks the classic descriptor on the thread that hands it over, and
 * abort() raises its signal on the thread that calls it. So an abort elsewhere
 * is none of Metal's answers: it ends the process, as without the handler. */
static void
pf_abort(int sig)
{
   if (pthread_equal(pthread_self(), pf_thread))
      siglongjmp(pf_no, 1);
   signal(sig, SIG_DFL);
   raise(sig);
}

/* Metal's own word: its assertion (a SIGABRT) is a no. The classic
 * descriptor is checked by the same code as Metal 4's, but on this thread. */
static bool
pf_metal_takes(id dev, id vertex, uint32_t format, uint32_t slot, enum pf_how how)
{
   id (*send)(id, SEL) = (id (*)(id, SEL))objc_msgSend;
   void (*set)(id, SEL, uint64_t) = (void (*)(id, SEL, uint64_t))objc_msgSend;
   id (*at)(id, SEL, uint64_t) = (id (*)(id, SEL, uint64_t))objc_msgSend;
   id (*make)(id, SEL, id, void *) = (id (*)(id, SEL, id, void *))objc_msgSend;
   id d = send(send((id)objc_getClass("MTLRenderPipelineDescriptor"), sel_registerName("new")),
               sel_registerName("autorelease"));
   ((void (*)(id, SEL, id))objc_msgSend)(d, sel_registerName("setVertexFunction:"), vertex);
   id c = at(send(d, sel_registerName("colorAttachments")),
             sel_registerName("objectAtIndexedSubscript:"), slot);
   set(c, sel_registerName("setPixelFormat:"), format);
   ((void (*)(id, SEL, BOOL))objc_msgSend)(c, sel_registerName("setBlendingEnabled:"),
                                           how == PF_BLEND);
   ((void (*)(id, SEL, BOOL))objc_msgSend)(d, sel_registerName("setAlphaToCoverageEnabled:"),
                                           how == PF_COVERAGE);
   if (sigsetjmp(pf_no, 1))
      return false;
   id p = make(dev, sel_registerName("newRenderPipelineStateWithDescriptor:error:"), d, NULL);
   if (!p)
      fail("pipeline-formats: Metal gives an error where it should take or assert");
   mtl_release((void *)p);
   return true;
}

static void
pf_open(uint32_t serial)
{
   static const struct { uint32_t id; const char *name; } fns[] = {
      {PF_VERTEX, "f_v"}, {PF_MESH_FN, "f_m"}, {PF_FRAGMENT + KH_FMT_FLOAT, "f_f"},
      {PF_FRAGMENT + KH_FMT_UINT, "f_u"}, {PF_FRAGMENT + KH_FMT_SINT, "f_i"}};
   ctx_open_at(PF_CTX, 512ull << 20, serial, 64u << 10);
   for (uint32_t i = 0; i < 5; i++)
      pipe_submit_msl(PF_CTX, 8192, 1 + i, fns[i].id, fns[i].name, pf_msl);
}

static void
pf_submit(enum pf_kind kind, uint32_t id, uint32_t format, uint32_t slot, enum pf_how how)
{
   const struct kh_format *f = kh_format(format);
   const uint32_t fragment = PF_FRAGMENT + (f->cls <= KH_FMT_SINT ? f->cls : KH_FMT_FLOAT);
   uint32_t arg = KOSM_PL_WRITE_MASK | (how == PF_COVERAGE ? KOSM_PL_ALPHA_TO_COVERAGE : 0);
   if (kind == PF_LOGIC || kind == PF_LOGIC_MESH)
      arg |= KOSM_PL_LOGIC_ENABLE | 6u << KOSM_PL_LOGIC_SHIFT;
   const struct kosm_blend blend = {
      .enabled = how == PF_BLEND, .src_rgb = 1, .dst_rgb = 1, .src_alpha = 1, .dst_alpha = 1,
      .pad = 0xf};
   if (kind == PF_MESH || kind == PF_LOGIC_MESH) {
      struct kosm_create_mesh_pipeline p = {
         .hdr = KOSM_HDR(KOSM_OP_CREATE_MESH_PIPELINE, KOSM_WORDS(p), arg),
         .id = id, .mesh_fn = PF_MESH_FN, .fragment_fn = fragment, .raster_samples = 1,
         .rasterization = 1, .max_amplification = 1};
      p.color_format[slot] = (uint16_t)format;
      p.blend[slot] = blend;
      rput(PF_CTX, &p, sizeof(p));
   } else {
      struct kosm_create_render_pipeline p = {
         .hdr = KOSM_HDR(KOSM_OP_CREATE_RENDER_PIPELINE, KOSM_WORDS(p), arg),
         .id = id, .vertex = PF_VERTEX, .fragment = slot ? 0 : fragment, .raster_samples = 1,
         .topology_class = MTL_PRIMITIVE_TOPOLOGY_CLASS_TRIANGLE, .rasterization = 1,
         .max_amplification = 1};
      p.color_format[slot] = (uint16_t)format;
      p.blend[slot] = blend;
      rput(PF_CTX, &p, sizeof(p));
   }
}

/* The records there are: render pipelines have alpha to coverage only with a
 * logic operation, and that excludes blending. */
static bool
pf_there(enum pf_kind kind, enum pf_how how)
{
   if (kind >= PF_LOGIC)
      return how != PF_BLEND && (H->dp->caps.features & KOSM_FEATURE_LOGIC_OP);
   return kind == PF_MESH || how != PF_COVERAGE;
}

static int
test_pipeline_formats(void)
{
   start_helper(false);
   void *pool = kh_x_pool_push();
   id dev = (id)H->device;
   void *lib = kh_x_library(H->device, KOSM_LIBRARY_MSL, pf_msl, strlen(pf_msl));
   if (!lib)
      fail("pipeline-formats: no library");
   id name = ((id (*)(id, SEL, const char *))objc_msgSend)(
      (id)objc_getClass("NSString"), sel_registerName("stringWithUTF8String:"), "f_v");
   id vertex = ((id (*)(id, SEL, id))objc_msgSend)((id)lib, sel_registerName("newFunctionWithName:"),
                                                   name);

   /* slot 0 of every format, and slot 3: alpha to coverage looks at slot 0 */
   static bool takes[KOSM_PIXEL_FORMATS][PF_HOWS][2];
   volatile uint32_t yes = 0, no = 0;
   pf_thread = pthread_self();
   void (*was)(int) = signal(SIGABRT, pf_abort);
   const int err = dup(2), null = open("/dev/null", O_WRONLY);
   dup2(null, 2); /* a line of Metal's for each no */
   for (volatile uint32_t f = 0; f < KOSM_PIXEL_FORMATS; f++)
      for (volatile uint32_t w = 0; w < PF_HOWS && kh_format(f); w++)
         for (volatile uint32_t s = 0; s < 2; s++) {
            takes[f][w][s] = pf_metal_takes(dev, vertex, f, s * 3, w);
            takes[f][w][s] ? yes++ : no++;
         }
   dup2(err, 2);
   close(err);
   close(null);
   signal(SIGABRT, was);
   if (!yes || !no)
      fail("pipeline-formats: Metal takes everything or nothing");

   /* All Metal takes, in one context: none refused, every one built. */
   uint32_t serial = 600, id = PF_FIRST;
   pf_open(++serial);
   struct kh_ctx *c = H->ctx[PF_CTX];
   for (uint32_t f = 0; f < KOSM_PIXEL_FORMATS; f++)
      for (uint32_t k = 0; k < PF_KINDS && kh_format(f); k++)
         for (uint32_t w = 0; w < PF_HOWS; w++)
            for (uint32_t s = 0; s < 2; s++) {
               if (!pf_there(k, w) || !takes[f][w][s] || (s && w != PF_COVERAGE))
                  continue;
               pf_submit(k, id++, f, s * 3, w);
               ctx_read(PF_CTX);
               if (ctx_dead(c)) {
                  fprintf(stderr, "pipeline-formats: Metal takes format %u (%s, %s, slot %u), the helper refuses it: %s\n",
                          f, pf_kind_names[k], pf_how_names[w], s * 3, c->why);
                  exit(1);
               }
            }
   for (uint32_t i = PF_FIRST; i < id; i++) {
      struct kh_obj *o = kh_obj_get(c, i, KH_RENDER_PIPELINE);
      if (!o || !kh_obj_wait(c, o) || !kosm_host_pipeline_get(o->pl))
         fail("pipeline-formats: a pipeline Metal takes was not built");
   }
   ctx_close_at(PF_CTX, serial);

   /* What Metal asserts on, each in a context of its own, refused there. */
   uint32_t refused = 0;
   for (uint32_t f = 0; f < KOSM_PIXEL_FORMATS; f++)
      for (uint32_t k = 0; k < PF_KINDS && kh_format(f); k++)
         for (uint32_t w = 0; w < PF_HOWS; w++) {
            if (!pf_there(k, w) || takes[f][w][0])
               continue;
            pf_open(++serial);
            c = H->ctx[PF_CTX];
            pf_submit(k, PF_FIRST, f, 0, w);
            ctx_consumed(PF_CTX);
            if (!ctx_dead(c) || c->hdr->error != KOSM_ERR_RANGE) {
               /* its build ends this process, as it would the helper */
               struct kh_obj *o = kh_obj_get(c, PF_FIRST, KH_RENDER_PIPELINE);
               if (o && kh_obj_wait(c, o))
                  kosm_host_pipeline_get(o->pl);
               fprintf(stderr, "pipeline-formats: Metal asserts on format %u (%s, %s), the helper takes it\n",
                       f, pf_kind_names[k], pf_how_names[w]);
               exit(1);
            }
            ctx_close_at(PF_CTX, serial);
            refused++;
         }
   mtl_release((void *)vertex);
   mtl_release(lib);
   kh_x_pool_drain(&pool);
   if (!sentinel_ok())
      fail("sentinel lost after pipeline-formats");
   kosm_host_stop(H);
   printf("PASS pipeline-formats: %u pipelines Metal takes built, %u it asserts on refused\n",
          id - PF_FIRST, refused);
   return 0;
}
