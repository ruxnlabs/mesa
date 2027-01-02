/*
 * SPDX-License-Identifier: MIT
 *
 * What Metal refuses reaches the helper's log, with Metal's reason, and is counted.
 * From the Mesa root on a Metal 4 Mac:
 * H=src/kosmickrisp/bridge/remote/host
 * xcrun clang -std=gnu11 -Wall -fobjc-arc -fsanitize=address -Wno-unguarded-availability-new \
 *   -Iinclude -Isrc -Isrc/kosmickrisp -Isrc/kosmickrisp/bridge -I$H $H/kosm_host_pipeline.m \
 *   $H/tests/refused.m -framework Foundation -framework Metal -o refused
 * ./refused "$(mktemp -d)"
 * Run it with -fsanitize=thread, too.
 */
#import <Metal/Metal.h>
#include "kosm_host.h"
#include "kosm_host_pipeline.h"
#include <assert.h>
#include <os/lock.h>
#include <stdio.h>

static os_unfair_lock lock = OS_UNFAIR_LOCK_INIT;
static NSMutableArray<NSString *> *lines;
static char user;

static void
take(void *u, int level, const char *line)
{
   assert(u == &user);
   os_unfair_lock_lock(&lock);
   [lines addObject:[NSString stringWithFormat:@"%d %s", level, line]];
   os_unfair_lock_unlock(&lock);
}

static unsigned
heard(NSString *what)
{
   unsigned n = 0;
   os_unfair_lock_lock(&lock);
   for (NSString *line in lines)
      n += [line containsString:what];
   os_unfair_lock_unlock(&lock);
   return n;
}

static MTL4LibraryFunctionDescriptor *
function(id<MTLLibrary> lib, NSString *name)
{
   MTL4LibraryFunctionDescriptor *f = [MTL4LibraryFunctionDescriptor new];
   f.library = lib;
   f.name = name;
   return f;
}

static bool
mesh(struct kosm_host_pipelines *p, id<MTLLibrary> lib, NSString *fragment)
{
   struct kosm_create_mesh_pipeline r = {.raster_samples = 1, .rasterization = 1, .max_amplification = 1};
   r.color_format[0] = MTLPixelFormatBGRA8Unorm;
   struct kosm_host_pipeline *pl =
      kosm_host_pipeline_mesh(p, &r, NULL, (__bridge void *)function(lib, @"ms"),
                              (__bridge void *)function(lib, fragment));
   bool built = kosm_host_pipeline_get(pl) != NULL;
   kosm_host_pipeline_release(pl);
   return built;
}

int
main(int argc, char **argv)
{
   assert(argc == 2);
   @autoreleasepool {
      lines = [NSMutableArray array];
      id<MTLDevice> device = MTLCreateSystemDefaultDevice();
      if (![device supportsFamily:MTLGPUFamilyMetal4])
         return 77;
      NSError *e = nil;
      id<MTLLibrary> lib = [device newLibraryWithSource:@
         "#include <metal_stdlib>\nusing namespace metal;\n"
         "struct V { float4 p [[position]]; float4 a [[user(reg1)]]; };\n"
         "struct F { float4 a [[user(reg1)]]; };\n"
         "struct G { float4 a [[user(reg0_0)]]; };\n"
         "using M = mesh<V, void, 3, 1, topology::triangle>;\n"
         "[[mesh, max_total_threads_per_threadgroup(1)]] void ms(M m) {\n"
         "  m.set_primitive_count(1);\n"
         "  for (uint i = 0; i < 3; i++) { m.set_vertex(i, V{float4(0), float4(0)}); m.set_index(i, i); }\n"
         "}\n"
         "fragment float4 fits(F f [[stage_in]]) { return f.a; }\n"
         "fragment float4 not_there(G f [[stage_in]]) { return f.a; }\n"
         options:nil error:&e];
      if (!lib) {
         fprintf(stderr, "%s\n", e.localizedDescription.UTF8String);
         return 1;
      }
      NSString *store = [@(argv[1]) stringByAppendingPathComponent:@"store.mtl4archive"];
      struct kosm_host_pipelines *p = kosm_host_pipelines_create_logged(
         (__bridge void *)device, store.UTF8String, take, &user);
      assert(p);
      /* The helper asks at any time, also while the store is still being opened. */
      struct kosm_host_pipeline_stats st;
      do
         kosm_host_pipelines_stats(p, &st);
      while (!st.archive_open_ns);
      assert(mesh(p, lib, @"fits"));
      assert(!mesh(p, lib, @"not_there"));
      struct kosm_create_library bad = {.hdr = KOSM_HDR(0, 0, KOSM_LIBRARY_MSL), .id = 7, .size = 9};
      assert(!kosm_host_library_get(p, &bad, "not MSL;"));

      kosm_host_pipelines_stats(p, &st);
      kosm_host_pipelines_destroy(p);
      for (NSString *line in lines)
         printf("%s\n", line.UTF8String);
      assert(st.queued == 2 && st.built == 1 && st.refused == 1 && st.library_refused == 1);
      assert(heard(@"1 mesh pipeline refused: ") == 1 && heard(@"reg0_0") == 1);
      assert(heard(@"1 library 7 (9 bytes, kind ") == 1);
      assert(heard(@"2 pipeline store ") == 1 && heard(@"open after ") == 1);
      assert(!heard(@"\n"));
      puts("PASS");
   }
   return 0;
}
