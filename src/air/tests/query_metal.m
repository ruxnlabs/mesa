// SPDX-License-Identifier: MIT

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static id<MTLFunction>
load_function(id<MTLDevice> device, const char *path)
{
   NSError *error = nil;
   NSData *file = [NSData dataWithContentsOfFile:@(path)];
   if (!file) {
      fprintf(stderr, "Cannot read %s\n", path);
      exit(1);
   }
   dispatch_data_t data = dispatch_data_create(file.bytes, file.length, NULL,
                                                DISPATCH_DATA_DESTRUCTOR_DEFAULT);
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
build(id<MTLCommandQueue> queue, MTLAccelerationStructureDescriptor *desc)
{
   id<MTLDevice> device = queue.device;
   MTLAccelerationStructureSizes sizes =
      [device accelerationStructureSizesWithDescriptor:desc];
   id<MTLAccelerationStructure> result =
      [device newAccelerationStructureWithSize:sizes.accelerationStructureSize];
   id<MTLBuffer> scratch = [device newBufferWithLength:sizes.buildScratchBufferSize
                                              options:MTLResourceStorageModePrivate];
   id<MTLCommandBuffer> cmd = [queue commandBuffer];
   id<MTLAccelerationStructureCommandEncoder> enc = [cmd accelerationStructureCommandEncoder];
   [enc buildAccelerationStructure:result descriptor:desc scratchBuffer:scratch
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
build_scene(id<MTLDevice> device, bool boxes, bool positions)
{
   id<MTLCommandQueue> queue = [device newCommandQueue];
   MTLResourceOptions shared = MTLResourceStorageModeShared;
   MTLAccelerationStructureGeometryDescriptor *geometry;
   if (boxes) {
      float box[] = {0, 0, -1, 1, 1, 1};
      MTLAccelerationStructureBoundingBoxGeometryDescriptor *desc =
         [MTLAccelerationStructureBoundingBoxGeometryDescriptor descriptor];
      desc.boundingBoxBuffer = [device newBufferWithBytes:box length:sizeof(box) options:shared];
      desc.boundingBoxCount = 1;
      geometry = desc;
   } else {
      float vertices[] = {0, 0, 0, 1, 0, 0, 0, 1, 0};
      MTLAccelerationStructureTriangleGeometryDescriptor *desc =
         [MTLAccelerationStructureTriangleGeometryDescriptor descriptor];
      desc.vertexBuffer = [device newBufferWithBytes:vertices length:sizeof(vertices) options:shared];
      desc.vertexStride = 12;
      desc.triangleCount = 1;
      if (positions) {
         desc.primitiveDataBuffer = desc.vertexBuffer;
         desc.primitiveDataElementSize = sizeof(vertices);
         desc.primitiveDataStride = sizeof(vertices);
      }
      geometry = desc;
   }
   geometry.opaque = NO;
   MTLPrimitiveAccelerationStructureDescriptor *bottom =
      [MTLPrimitiveAccelerationStructureDescriptor descriptor];
   bottom.geometryDescriptors = @[geometry];
   id<MTLAccelerationStructure> blas = build(queue, bottom);

   MTLAccelerationStructureUserIDInstanceDescriptor instance = {
      .mask = 1, .userID = 43, .intersectionFunctionTableOffset = 12345,
   };
   float transform[] = {2, 0, 0, 0, 4, 0, 0, 0, 0.5, 3, 4, 7};
   memcpy(&instance.transformationMatrix, transform, sizeof(transform));
   MTLInstanceAccelerationStructureDescriptor *top =
      [MTLInstanceAccelerationStructureDescriptor descriptor];
   top.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeUserID;
   top.instanceDescriptorStride = sizeof(instance);
   MTLAccelerationStructureUserIDInstanceDescriptor instances[] = {instance, instance};
   instances[0].mask = 0;
   instances[0].intersectionFunctionTableOffset = 123;
   top.instanceDescriptorBuffer = [device newBufferWithBytes:instances length:sizeof(instances)
                                                     options:shared];
   top.instanceCount = 2;
   top.instancedAccelerationStructures = @[blas];
   return (struct scene){queue, blas, build(queue, top)};
}

static void
run_queries(struct scene scene, id<MTLComputePipelineState> pipeline, bool boxes, bool root)
{
   id<MTLDevice> device = pipeline.device;
   id<MTLCommandQueue> queue = scene.queue;
   id<MTLAccelerationStructure> blas = scene.blas, tlas = scene.tlas;
   MTLResourceOptions shared = MTLResourceStorageModeShared;
   uint32_t words[] = {123, 12345};
   id<MTLBuffer> offsets = [device newBufferWithBytes:words length:sizeof(words) options:shared];
   uint64_t directory[] = {3, 0, 0, 1, 0, tlas.gpuResourceID._impl, offsets.gpuAddress};
   id<MTLBuffer> table = [device newBufferWithBytes:directory length:sizeof(directory) options:shared];
   struct results {
      uint32_t index, flags, mask;
      float data[55];
   };
   id<MTLBuffer> buffer = [device newBufferWithLength:sizeof(struct results) options:shared];
   if (root) {
      /* No primitive data. Both the scene and table are indirect. */
      uint64_t args[] = {tlas.gpuResourceID._impl, table.gpuAddress, buffer.gpuAddress, 1};
      id<MTLCommandBuffer> cmd = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:pipeline];
      [enc setBytes:args length:sizeof(args) atIndex:0];
      [enc useResource:tlas usage:MTLResourceUsageRead];
      [enc useResource:blas usage:MTLResourceUsageRead];
      [enc useResource:table usage:MTLResourceUsageRead];
      [enc useResource:offsets usage:MTLResourceUsageRead];
      [enc useResource:buffer usage:MTLResourceUsageWrite];
      [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
      [enc endEncoding];
      submit(cmd);
      if (*(uint32_t *)buffer.contents != 12345) {
         fprintf(stderr, "Wrong SBT offset through root buffer: %u\n", *(uint32_t *)buffer.contents);
         exit(1);
      }
      puts("root buffer + triangle without primitive data OK");
      return;
   }
   struct results *out = buffer.contents;
   for (int bit = -1; bit <= 10; bit++) {
      out->index = 1 + (bit + 1) % 3;
      out->flags = bit < 0 || bit == 10 ? 0 : 1 << bit;
      out->mask = bit == 10 ? 0x100 : 0x101;
      for (unsigned i = 0; i < 55; i++)
         out->data[i] = -99;
      id<MTLCommandBuffer> cmd = [queue commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
      [enc setComputePipelineState:pipeline];
      [enc setAccelerationStructure:tlas atBufferIndex:0];
      [enc setBuffer:buffer offset:0 atIndex:1];
      [enc setBuffer:table offset:0 atIndex:2];
      [enc useResource:blas usage:MTLResourceUsageRead];
      [enc useResource:offsets usage:MTLResourceUsageRead];
      [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
      [enc endEncoding];
      submit(cmd);
      /* The triangle is back-facing. Both geometries are non-opaque.
       * A forced opaque triangle is committed without a candidate. */
      bool hit = bit != 10 && bit != 7 &&
                 (boxes ? bit != 9 : bit != 4 && bit != 8);
      bool candidate = hit && (boxes || bit != 0);
      float expected[55];
      for (unsigned k = 0; k < 55; k++)
         expected[k] = -99;
      expected[0] = 1;
      expected[1] = out->flags;
      expected[2] = 0.25;
      expected[3] = 3.5;
      expected[4] = 2;
      if (candidate)
         expected[5] = boxes;
      if (candidate && boxes)
         expected[6] = bit == 0;
      expected[7] = hit ? (boxes ? 2 : 1) : 0;
      const float triangle[] = {
         3, 43, 1, 12345, 0, 0, 0.25, 0.25, 0, 0.25, 4,
         2, 4, 0.5, 3, 0.5, 0.25, 2, -1.5, 0, 1, 1, 0,
      };
      if (candidate && !boxes)
         memcpy(expected + 8, triangle, sizeof(triangle));
      if (hit && !boxes)
         memcpy(expected + 32, triangle, sizeof(triangle));
      for (unsigned k = 0; k < 55; k++) {
         if (!(fabsf(out->data[k] - expected[k]) < 0.0001f)) {
            fprintf(stderr, "%s bit %d data[%u]: got %g, expected %g\n",
                    boxes ? "AABB" : "triangle", bit, k, out->data[k], expected[k]);
            exit(1);
         }
      }
   }
}

static void
draw(struct scene scene, id<MTLRenderPipelineState> pipeline, bool mesh)
{
   MTLTextureDescriptor *desc =
      [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                        width:8 height:8 mipmapped:NO];
   desc.usage = MTLTextureUsageRenderTarget;
   desc.storageMode = MTLStorageModeShared;
   id<MTLTexture> target = [pipeline.device newTextureWithDescriptor:desc];
   MTLRenderPassDescriptor *pass = [MTLRenderPassDescriptor renderPassDescriptor];
   pass.colorAttachments[0].texture = target;
   pass.colorAttachments[0].loadAction = MTLLoadActionClear;
   pass.colorAttachments[0].storeAction = MTLStoreActionStore;
   id<MTLCommandBuffer> cmd = [scene.queue commandBuffer];
   id<MTLRenderCommandEncoder> enc = [cmd renderCommandEncoderWithDescriptor:pass];
   [enc setRenderPipelineState:pipeline];
   [enc setFragmentAccelerationStructure:scene.tlas atBufferIndex:0];
   MTLRenderStages stages = mesh ? MTLRenderStageObject | MTLRenderStageMesh
                                 : MTLRenderStageVertex;
   [enc useResource:scene.blas usage:MTLResourceUsageRead stages:stages | MTLRenderStageFragment];
   if (mesh) {
      MTLResourceID rid = scene.tlas.gpuResourceID;
      [enc useResource:scene.tlas usage:MTLResourceUsageRead stages:stages];
      [enc setObjectBytes:&rid length:sizeof(rid) atIndex:0];
      [enc setMeshBytes:&rid length:sizeof(rid) atIndex:0];
      MTLSize one = MTLSizeMake(1, 1, 1);
      [enc drawMeshThreadgroups:one threadsPerObjectThreadgroup:one threadsPerMeshThreadgroup:one];
   } else {
      [enc setVertexAccelerationStructure:scene.tlas atBufferIndex:0];
      [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
   }
   [enc endEncoding];
   submit(cmd);
   uint8_t pixel[4] = {0};
   [target getBytes:pixel bytesPerRow:4 fromRegion:MTLRegionMake2D(3, 5, 1, 1) mipmapLevel:0];
   if (pixel[0] != 255 || pixel[3] != 255) {
      fprintf(stderr, "%s draw got red %u, alpha %u\n", mesh ? "mesh" : "vertex",
              pixel[0], pixel[3]);
      exit(1);
   }
}

int
main(int argc, const char **argv)
{
   if (argc != 7)
      return 1;
   @autoreleasepool {
      /* The default AIR target is macOS 27.2. */
      NSOperatingSystemVersion target = {27, 2, 0};
      if (![NSProcessInfo.processInfo isOperatingSystemAtLeastVersion:target])
         return 77;
      id<MTLDevice> device = MTLCreateSystemDefaultDevice();
      if (!device.supportsRaytracing || !device.supportsRaytracingFromRender)
         return 77;
      NSLog(@"%@ supports ray tracing from render", device.name);
      NSError *error = nil;
      id<MTLComputePipelineState> compute =
         [device newComputePipelineStateWithFunction:load_function(device, argv[1])
                                              error:&error];
      if (!compute) {
         NSLog(@"compute %@", error);
         return 1;
      }
      puts("compute pipeline OK");
      run_queries(build_scene(device, false, true), compute, false, false);
      run_queries(build_scene(device, true, false), compute, true, false);
      puts("triangle + AABB, flags, mask, array and position readback OK");
      id<MTLComputePipelineState> root =
         [device newComputePipelineStateWithFunction:load_function(device, argv[6])
                                              error:&error];
      if (!root) {
         NSLog(@"root %@", error);
         return 1;
      }
      struct scene scene = build_scene(device, false, false);
      run_queries(scene, root, false, true);

      MTLRenderPipelineDescriptor *render = [MTLRenderPipelineDescriptor new];
      render.vertexFunction = load_function(device, argv[2]);
      render.fragmentFunction = load_function(device, argv[3]);
      render.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
      id<MTLRenderPipelineState> vs =
         [device newRenderPipelineStateWithDescriptor:render error:&error];
      if (!vs) {
         NSLog(@"render %@", error);
         return 1;
      }
      draw(scene, vs, false);
      puts("vertex + fragment pipeline and draw OK");

      MTLMeshRenderPipelineDescriptor *mesh = [MTLMeshRenderPipelineDescriptor new];
      mesh.objectFunction = load_function(device, argv[4]);
      mesh.meshFunction = load_function(device, argv[5]);
      mesh.fragmentFunction = render.fragmentFunction;
      mesh.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
      mesh.maxTotalThreadgroupsPerMeshGrid = 1;
      id<MTLRenderPipelineState> ms =
         [device newRenderPipelineStateWithMeshDescriptor:mesh options:0
                                               reflection:nil error:&error];
      if (!ms) {
         NSLog(@"mesh %@", error);
         return 1;
      }
      draw(scene, ms, true);
      puts("object + mesh + fragment pipeline and draw OK");
   }
   return 0;
}
