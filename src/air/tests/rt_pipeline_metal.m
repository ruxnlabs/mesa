// SPDX-License-Identifier: MIT

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct rt_test_root {
   uint64_t reserved;
   uint64_t query_sbt;
   uint64_t params;
};

struct rt_test_params {
   uint64_t tlas;
   uint64_t sbt_base;
   uint64_t stack_base;
   uint64_t out_addr;
   uint32_t stack_stride;
   uint32_t max_workers;
   uint32_t width;
   uint32_t height;
   uint32_t depth;
   uint32_t max_rec;
   uint32_t ray_mode;
   uint32_t pad;
};

struct rt_prep_args {
   uint64_t dims_addr;
   uint64_t out_addr;
   uint64_t cond_addr;
   uint32_t max_groups;
   uint32_t local_size;
   uint32_t cond_enabled;
   uint32_t cond_inverted;
};

static id<MTLFunction>
load_function(id<MTLDevice> device, const char *path)
{
   NSError *error = nil;
   NSData *file = [NSData dataWithContentsOfFile:@(path)];
   if (!file) {
      fprintf(stderr, "Cannot read %s\n", path);
      exit(1);
   }
   dispatch_data_t data = dispatch_data_create(
      file.bytes, file.length, NULL, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
   id<MTLLibrary> library = [device newLibraryWithData:data error:&error];
   id<MTLFunction> fn = [library newFunctionWithName:@"main0"];
   if (!fn) {
      NSLog(@"%s %@", path, error);
      exit(1);
   }
   return fn;
}

static void
submit(id<MTLCommandBuffer> cmd)
{
   [cmd commit];
   [cmd waitUntilCompleted];
   if (cmd.error) {
      NSLog(@"%@", cmd.error);
      exit(1);
   }
}

static id<MTLAccelerationStructure>
build_as(id<MTLCommandQueue> queue, MTLAccelerationStructureDescriptor *desc)
{
   id<MTLDevice> device = queue.device;
   MTLAccelerationStructureSizes sizes =
      [device accelerationStructureSizesWithDescriptor:desc];
   id<MTLAccelerationStructure> result =
      [device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
   id<MTLBuffer> scratch =
      [device newBufferWithLength:sizes.buildScratchBufferSize
                          options:MTLResourceStorageModePrivate];
   id<MTLCommandBuffer> cmd = [queue commandBuffer];
   id<MTLAccelerationStructureCommandEncoder> enc =
      [cmd accelerationStructureCommandEncoder];
   [enc buildAccelerationStructure:result
                        descriptor:desc
                     scratchBuffer:scratch
               scratchBufferOffset:0];
   [enc endEncoding];
   submit(cmd);
   return result;
}

struct scene {
   id<MTLCommandQueue> queue;
   id<MTLAccelerationStructure> blas, tlas;
};

static struct scene
build_scene(id<MTLDevice> device, bool boxes)
{
   id<MTLCommandQueue> queue = [device newCommandQueue];
   MTLResourceOptions shared = MTLResourceStorageModeShared;
   MTLAccelerationStructureGeometryDescriptor *geometry;
   if (boxes) {
      float box[] = {0, 0, -1, 1, 1, 1};
      MTLAccelerationStructureBoundingBoxGeometryDescriptor *desc =
         [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
      desc.boundingBoxBuffer =
         [device newBufferWithBytes:box length:sizeof(box) options:shared];
      desc.boundingBoxCount = 1;
      geometry = desc;
   } else {
      float vertices[] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
      MTLAccelerationStructureTriangleGeometryDescriptor *desc =
         [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
      desc.vertexBuffer = [device newBufferWithBytes:vertices
                                              length:sizeof(vertices)
                                             options:shared];
      desc.vertexStride = 12;
      desc.triangleCount = 1;
      geometry = desc;
   }
   geometry.opaque = NO;
   MTLPrimitiveAccelerationStructureDescriptor *bottom =
      [MTLPrimitiveAccelerationStructureDescriptor descriptor];
   bottom.geometryDescriptors = @[geometry];
   id<MTLAccelerationStructure> blas = build_as(queue, bottom);

   MTLAccelerationStructureUserIDInstanceDescriptor instance = {
      .mask = 0xff,
      .userID = 43,
      .intersectionFunctionTableOffset = 777,
   };
   float transform[] = {2, 0, 0, 0, 4, 0, 0, 0, 0.5, 3, 4, 7};
   memcpy(&instance.transformationMatrix, transform, sizeof(transform));
   MTLInstanceAccelerationStructureDescriptor *top =
      [MTLInstanceAccelerationStructureDescriptor descriptor];
   top.instanceDescriptorType =
      MTLAccelerationStructureInstanceDescriptorTypeUserID;
   top.instanceDescriptorStride = sizeof(instance);
   top.instanceDescriptorBuffer = [device newBufferWithBytes:&instance
                                                      length:sizeof(instance)
                                                     options:shared];
   top.instanceCount = 1;
   top.instancedAccelerationStructures = @[blas];
   return (struct scene){queue, blas, build_as(queue, top)};
}

static void
run_uber_case(id<MTLDevice> device, id<MTLComputePipelineState> pso, bool boxes)
{
   struct scene scene = build_scene(device, boxes);
   MTLResourceOptions shared = MTLResourceStorageModeShared;

   uint32_t sbt_offsets[] = {777};
   id<MTLBuffer> offsets = [device newBufferWithBytes:sbt_offsets
                                               length:sizeof(sbt_offsets)
                                              options:shared];
   uint64_t dir[] = {1, scene.tlas.gpuResourceID._impl, offsets.gpuAddress};
   id<MTLBuffer> table = [device newBufferWithBytes:dir
                                             length:sizeof(dir)
                                            options:shared];

   /* 4 SBT entries * 64 bytes:
    *   0: raygen  (id=2, rec=10)
    *   1: miss    (id=5, rec=100)
    *   2: chit    (id=4, rec=200)
    *   3: call    (id=7, rec=1000)
    */
   uint32_t sbt_data[4 * 16] = {0};
   sbt_data[0 * 16 + 0] = 0x4b4b5254u;
   sbt_data[0 * 16 + 1] = 2u;
   sbt_data[0 * 16 + 8] = 10u;

   sbt_data[1 * 16 + 0] = 0x4b4b5254u;
   sbt_data[1 * 16 + 1] = 5u;
   sbt_data[1 * 16 + 8] = 100u;

   sbt_data[2 * 16 + 0] = 0x4b4b5254u;
   sbt_data[2 * 16 + 1] = 4u;
   sbt_data[2 * 16 + 8] = 200u;

   sbt_data[3 * 16 + 0] = 0x4b4b5254u;
   sbt_data[3 * 16 + 1] = 7u;
   sbt_data[3 * 16 + 8] = 1000u;

   id<MTLBuffer> sbt_buf = [device newBufferWithBytes:sbt_data
                                               length:sizeof(sbt_data)
                                              options:shared];

   /* 128 invocations across only 64 workers -> forces 2 grid-stride iterations! */
   const uint32_t width = 8, height = 8, depth = 2;
   const uint32_t total = width * height * depth;
   const uint32_t max_workers = 64;
   const uint32_t stack_stride = 512;

   id<MTLBuffer> stack_buf = [device newBufferWithLength:max_workers * stack_stride
                                                 options:shared];
   id<MTLBuffer> out_buf = [device newBufferWithLength:total * 16
                                               options:shared];
   memset(out_buf.contents, 0, total * 16);

   struct rt_test_params params = {
      .tlas = scene.tlas.gpuResourceID._impl,
      .sbt_base = sbt_buf.gpuAddress,
      .stack_base = stack_buf.gpuAddress,
      .out_addr = out_buf.gpuAddress,
      .stack_stride = stack_stride,
      .max_workers = max_workers,
      .width = width,
      .height = height,
      .depth = depth,
      .max_rec = 2,
      .ray_mode = boxes ? 1u : 0u,
   };
   id<MTLBuffer> params_buf = [device newBufferWithBytes:&params
                                                  length:sizeof(params)
                                                 options:shared];

   struct rt_test_root root = {
      .reserved = 0,
      .query_sbt = table.gpuAddress,
      .params = params_buf.gpuAddress,
   };

   id<MTLCommandBuffer> cmd = [scene.queue commandBuffer];
   id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
   [enc setComputePipelineState:pso];
   [enc setBytes:&root length:sizeof(root) atIndex:0];
   [enc useResource:scene.tlas usage:MTLResourceUsageRead];
   [enc useResource:scene.blas usage:MTLResourceUsageRead];
   [enc useResource:table usage:MTLResourceUsageRead];
   [enc useResource:offsets usage:MTLResourceUsageRead];
   [enc useResource:sbt_buf usage:MTLResourceUsageRead];
   [enc useResource:params_buf usage:MTLResourceUsageRead];
   [enc useResource:stack_buf usage:MTLResourceUsageRead | MTLResourceUsageWrite];
   [enc useResource:out_buf usage:MTLResourceUsageWrite];
   [enc dispatchThreads:MTLSizeMake(max_workers, 1, 1)
       threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
   [enc endEncoding];
   submit(cmd);

   const uint32_t *out = out_buf.contents;
   for (uint32_t i = 0; i < total; i++) {
      uint32_t x = i % width;
      bool want_hit = (x & 1u) == 0u;
      const uint32_t *v = out + i * 4;
      if (!want_hit) {
         /* Miss (0xDEAD0001) + callable (+1000) -> v[3] = 100 + 1000 = 1100 */
         if (v[0] != 0xDEAD0001u || v[1] != 1u || v[3] != 1100u) {
            fprintf(stderr, "%s miss [%u]: got (%#x, %u, %u, %u)\n",
                    boxes ? "AABB" : "tri", i, v[0], v[1], v[2], v[3]);
            exit(1);
         }
      } else if (!boxes) {
         /* Triangle hit + recursive miss + callable:
          * v[0] = spilled parent sbt_index (777)
          * v[1] = child miss marker (0xDEAD0001)
          * v[2] = float bits of otw col3.x (3.0f)
          * v[3] = parent chit rec (200) + child miss rec (100) + callable rec (1000) = 1300
          */
         float otw3x = 0.0f;
         memcpy(&otw3x, &v[2], 4);
         if (v[0] != 777u || v[1] != 0xDEAD0001u || fabsf(otw3x - 3.0f) > 0.001f ||
             v[3] != 1300u) {
            fprintf(stderr, "tri hit [%u]: got (%u, %#x, %g, %u)\n",
                    i, v[0], v[1], otw3x, v[3]);
            exit(1);
         }
      } else {
         /* Procedural AABB hit + callable:
          * v[0] = sbt_index (777)
          * v[1] = custom hit_kind (0x5A)
          * v[2] = float bits of generated hit_t (3.25f)
          * v[3] = chit rec (200) + callable rec (1000) = 1200
          */
         float t = 0.0f;
         memcpy(&t, &v[2], 4);
         if (v[0] != 777u || v[1] != 0x5Au || fabsf(t - 3.25f) > 0.001f ||
             v[3] != 1200u) {
            fprintf(stderr, "AABB hit [%u]: got (%u, %#x, %g, %u)\n",
                    i, v[0], v[1], t, v[3]);
            exit(1);
         }
      }
   }
   printf("rt_uber (%s, 128 invocations / 64 workers, recursion+callable) OK\n",
          boxes ? "procedural AABB" : "triangle");
}

static void
run_null_sbt_case(id<MTLDevice> device, id<MTLComputePipelineState> pso)
{
   struct scene scene = build_scene(device, false);
   MTLResourceOptions shared = MTLResourceStorageModeShared;
   id<MTLBuffer> out_buf = [device newBufferWithLength:16 options:shared];
   *(uint32_t *)out_buf.contents = 0x12345678u;

   uint64_t root[3] = {
      scene.tlas.gpuResourceID._impl,
      0ull, /* NULL query_sbt table! */
      out_buf.gpuAddress,
   };

   id<MTLCommandBuffer> cmd = [scene.queue commandBuffer];
   id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
   [enc setComputePipelineState:pso];
   [enc setBytes:root length:sizeof(root) atIndex:0];
   [enc useResource:scene.tlas usage:MTLResourceUsageRead];
   [enc useResource:scene.blas usage:MTLResourceUsageRead];
   [enc useResource:out_buf usage:MTLResourceUsageWrite];
   [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
   [enc endEncoding];
   submit(cmd);

   uint32_t got = *(uint32_t *)out_buf.contents;
   if (got != 0u) {
      fprintf(stderr, "null query_sbt: got %u, expected 0\n", got);
      exit(1);
   }
   puts("rt_null_sbt guard OK");
}

static void
run_indirect_prep_case(id<MTLDevice> device, id<MTLComputePipelineState> pso)
{
   id<MTLCommandQueue> queue = [device newCommandQueue];
   MTLResourceOptions shared = MTLResourceStorageModeShared;
   id<MTLBuffer> dims_buf = [device newBufferWithLength:16 options:shared];
   id<MTLBuffer> out_buf = [device newBufferWithLength:16 options:shared];
   id<MTLBuffer> cond_buf = [device newBufferWithLength:16 options:shared];

   const struct {
      uint32_t w, h, d;
      uint32_t cond_en, cond_inv, cond_val;
      uint32_t exp_x, exp_y, exp_z;
   } cases[] = {
      {130, 1, 1, 0, 0, 0, 3, 1, 1},          /* ceil(130/64) = 3 */
      {0, 10, 1, 0, 0, 0, 0, 0, 0},           /* zero dim -> 0,0,0 */
      {100000, 100000, 10, 0, 0, 0, 16, 1, 1},/* saturated to max_groups=16 */
      {64, 1, 1, 1, 0, 0, 0, 0, 0},           /* cond=0 -> culled */
      {64, 1, 1, 1, 1, 0, 1, 1, 1},           /* inverted cond=0 -> runs */
   };

   for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
      uint32_t *dims = dims_buf.contents;
      dims[0] = cases[i].w;
      dims[1] = cases[i].h;
      dims[2] = cases[i].d;
      *(uint32_t *)cond_buf.contents = cases[i].cond_val;
      memset(out_buf.contents, 0xaa, 16);

      struct rt_prep_args args = {
         .dims_addr = dims_buf.gpuAddress,
         .out_addr = out_buf.gpuAddress,
         .cond_addr = cond_buf.gpuAddress,
         .max_groups = 16,
         .local_size = 64,
         .cond_enabled = cases[i].cond_en,
         .cond_inverted = cases[i].cond_inv,
      };
      id<MTLCommandBuffer> cmd = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:pso];
      [enc setBytes:&args length:sizeof(args) atIndex:0];
      [enc useResource:dims_buf usage:MTLResourceUsageRead];
      [enc useResource:cond_buf usage:MTLResourceUsageRead];
      [enc useResource:out_buf usage:MTLResourceUsageWrite];
      [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
      [enc endEncoding];
      submit(cmd);

      const uint32_t *out = out_buf.contents;
      if (out[0] != cases[i].exp_x || out[1] != cases[i].exp_y ||
          out[2] != cases[i].exp_z) {
         fprintf(stderr, "indirect_prep[%u]: got (%u,%u,%u), expected (%u,%u,%u)\n",
                 i, out[0], out[1], out[2],
                 cases[i].exp_x, cases[i].exp_y, cases[i].exp_z);
         exit(1);
      }
   }
   puts("rt_indirect_prep (direct, zero-dim, saturation, predication) OK");
}

int
main(int argc, const char **argv)
{
   if (argc != 4)
      return 1;
   @autoreleasepool {
      NSOperatingSystemVersion target = {27, 2, 0};
      if (![NSProcessInfo.processInfo isOperatingSystemAtLeastVersion:target])
         return 77;
      id<MTLDevice> device = MTLCreateSystemDefaultDevice();
      if (!device || !device.supportsRaytracing)
         return 77;

      NSError *error = nil;
      id<MTLComputePipelineState> uber_pso =
         [device newComputePipelineStateWithFunction:load_function(device, argv[1])
                                               error:&error];
      if (!uber_pso) {
         NSLog(@"uber_pso %@", error);
         return 1;
      }
      id<MTLComputePipelineState> null_sbt_pso =
         [device newComputePipelineStateWithFunction:load_function(device, argv[2])
                                               error:&error];
      if (!null_sbt_pso) {
         NSLog(@"null_sbt_pso %@", error);
         return 1;
      }
      id<MTLComputePipelineState> prep_pso =
         [device newComputePipelineStateWithFunction:load_function(device, argv[3])
                                               error:&error];
      if (!prep_pso) {
         NSLog(@"prep_pso %@", error);
         return 1;
      }

      run_uber_case(device, uber_pso, false);
      run_uber_case(device, uber_pso, true);
      run_null_sbt_case(device, null_sbt_pso);
      run_indirect_prep_case(device, prep_pso);
   }
   return 0;
}
