/*
 * SPDX-License-Identifier: MIT
 *
 * From the Mesa root on a Metal 4 Mac:
 * H=src/kosmickrisp/bridge/remote/host
 * xcrun clang -fobjc-arc -fsanitize=address -Iinclude -Isrc -Isrc/kosmickrisp \
 *   -Isrc/kosmickrisp/bridge -I$H $H/kosm_host_pipeline.m $H/tests/render_reuse.m \
 *   -framework Foundation -framework Metal -o render_reuse
 * ./render_reuse
 */
#import <Metal/Metal.h>
#include "kosm_host_pipeline.h"
#include <assert.h>
#include <stdio.h>

static MTL4LibraryFunctionDescriptor *
function(id<MTLLibrary> lib, NSString *name)
{
   MTL4LibraryFunctionDescriptor *f = [MTL4LibraryFunctionDescriptor new];
   f.library = lib;
   f.name = name;
   return f;
}

static struct kosm_host_pipeline *
render(struct kosm_host_pipelines *p, struct kosm_create_render_pipeline r,
       id<MTLLibrary> lib, NSString *name)
{
   return kosm_host_pipeline_render(p, &r, (__bridge void *)function(lib, @"vs"),
                                    (__bridge void *)function(lib, name));
}

static struct kosm_host_pipeline *
compute(struct kosm_host_pipelines *p, id<MTLLibrary> lib, NSString *name,
        uint32_t id_num, uint32_t limit)
{
   struct kosm_create_compute_pipeline r = {
      .id = id_num, .function = id_num + 1, .max_threads = limit,
   };
   return kosm_host_pipeline_compute(p, &r, (__bridge void *)function(lib, name));
}

static void
check_compute(id<MTLDevice> device, id<MTLLibrary> lib, id<MTLLibrary> other, bool reuse)
{
   setenv("GUESTHOUSE_KOSM_REUSE_COMPUTE", reuse ? "1" : "0", 1);
   struct kosm_host_pipelines *p = kosm_host_pipelines_create((__bridge void *)device, "");
   assert(p);
   struct kosm_host_pipeline *a = compute(p, lib, @"copy1", 1, 64);
   struct kosm_host_pipeline *b = compute(p, lib, @"copy1", 3, 64);
   assert((a == b) == reuse);
   assert(kosm_host_pipeline_get(a)); /* built below: it counts */
   kosm_host_pipeline_release(a);
   assert(kosm_host_pipeline_get(b) && kosm_host_pipeline_max_threads(b));
   kosm_host_pipeline_release(b);
   a = compute(p, lib, @"copy1", 5, 64);
   assert(kosm_host_pipeline_get(a));
   struct kosm_host_pipeline_stats st;
   kosm_host_pipelines_stats(p, &st);
   assert(st.queued == (reuse ? 1 : 3) && st.queued == st.built);
   struct kosm_host_pipeline *variants[] = {
      compute(p, lib, @"copy2", 5, 64),
      compute(p, other, @"copy1", 5, 64),
      compute(p, lib, @"copy1", 5, 0),
   };
   for (unsigned i = 0; i < 3; i++) {
      assert(variants[i] != a && kosm_host_pipeline_get(variants[i]));
      kosm_host_pipeline_release(variants[i]);
   }
   for (unsigned i = 1; i <= 16; i++) {
      b = compute(p, lib, @"copy1", 5, 32 * (i + 2));
      assert(b != a && kosm_host_pipeline_get(b));
      kosm_host_pipeline_release(b);
   }
   b = compute(p, lib, @"copy1", 5, 64);
   assert(b != a && kosm_host_pipeline_get(b));
   kosm_host_pipeline_release(b);
   kosm_host_pipelines_stats(p, &st);
   assert(!st.refused && st.queued == st.built && st.built == (reuse ? 21 : 23));
   kosm_host_pipelines_destroy(p);
   assert(kosm_host_pipeline_get(a));
   kosm_host_pipeline_release(a);
   printf("compute reuse %d built %llu PASS\n", reuse, (unsigned long long)st.built);
}

static void
check(id<MTLDevice> device, id<MTLLibrary> lib, id<MTLLibrary> other, bool reuse)
{
   setenv("GUESTHOUSE_KOSM_REUSE_RENDER", reuse ? "1" : "0", 1);
   struct kosm_host_pipelines *p = kosm_host_pipelines_create((__bridge void *)device, "");
   assert(p);
   struct kosm_create_render_pipeline r = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_RENDER_PIPELINE, 26, 0),
      .id = 1, .vertex = 2, .fragment = 3,
      .raster_samples = 1, .rasterization = 1,
      .color_format = {MTLPixelFormatRGBA8Unorm},
   };
   struct kosm_host_pipeline *a = render(p, r, lib, @"fs");
   r.id += 3;
   r.vertex += 3;
   r.fragment += 3;
   struct kosm_host_pipeline *b = render(p, r, lib, @"fs");
   assert((a == b) == reuse);
   assert(kosm_host_pipeline_get(a)); /* built below: it counts */
   kosm_host_pipeline_release(a);
   assert(kosm_host_pipeline_get(b));
   kosm_host_pipeline_release(b);
   a = render(p, r, lib, @"fs");
   assert(kosm_host_pipeline_get(a));
   struct kosm_host_pipeline_stats st;
   kosm_host_pipelines_stats(p, &st);
   assert(st.queued == (reuse ? 1 : 3) && st.built == st.queued);

   struct kosm_create_render_pipeline mask = r;
   mask.hdr = KOSM_HDR(KOSM_OP_CREATE_RENDER_PIPELINE, 26, 1);
   struct kosm_host_pipeline *variants[] = {
      render(p, mask, lib, @"fs"),
      render(p, r, lib, @"green"),
      render(p, r, other, @"fs"),
   };
   for (unsigned i = 0; i < 3; i++) {
      assert(variants[i] != a && kosm_host_pipeline_get(variants[i]));
      kosm_host_pipeline_release(variants[i]);
   }
   /* Force eviction while the caller still owns a. */
   for (unsigned i = 0; i < 64; i++) {
      mask.blend[0].pad = i % 16;
      mask.color_format[0] = (uint16_t[]){MTLPixelFormatRGBA8Unorm, MTLPixelFormatBGRA8Unorm,
                                         MTLPixelFormatRGBA16Float, MTLPixelFormatRGBA32Float}[i / 16];
      b = render(p, mask, lib, @"fs");
      assert(b != a && kosm_host_pipeline_get(b));
      kosm_host_pipeline_release(b);
   }
   b = render(p, r, lib, @"fs");
   assert(b != a && kosm_host_pipeline_get(b));
   kosm_host_pipeline_release(b);
   kosm_host_pipelines_stats(p, &st);
   assert(!st.refused && st.queued == st.built && st.built == (reuse ? 68 : 71));
   kosm_host_pipelines_destroy(p);
   assert(kosm_host_pipeline_get(a));
   kosm_host_pipeline_release(a);
   printf("reuse %d built %llu PASS\n", reuse, (unsigned long long)st.built);
}

int
main(void)
{
   @autoreleasepool {
      id<MTLDevice> device = MTLCreateSystemDefaultDevice();
      NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
                       "kernel void copy1(device uint *v [[buffer(0)]]) {v[0]=1;}"
                       "kernel void copy2(device uint *v [[buffer(0)]]) {v[0]=2;}"
                       "vertex float4 vs(uint x [[vertex_id]]) {return float4(x,0,0,1);}"
                       "fragment float4 fs() {return float4(1,0,0,1);}"
                       "fragment float4 green() {return float4(0,1,0,1);}";
      NSString *alt = [src stringByReplacingOccurrencesOfString:@"1,0,0,1" withString:@"0,0,1,1"];
      id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:nil];
      id<MTLLibrary> other = [device newLibraryWithSource:alt options:nil error:nil];
      assert(lib && other);
      check(device, lib, other, false);
      check(device, lib, other, true);
      check_compute(device, lib, other, false);
      check_compute(device, lib, other, true);
   }
   return 0;
}
