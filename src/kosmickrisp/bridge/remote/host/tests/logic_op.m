/*
 * SPDX-License-Identifier: MIT
 *
 * Compile and run as described in README.md. One row per D3D logic
 * operation, one column per Metal write mask, in a single Metal 4 pass.
 */
#import <Metal/Metal.h>
#include "kosm_host_pipeline.h"
#include <stdio.h>

enum { SIDE = 16 };

static unsigned
check_pixels(id<MTLTexture> tex, uint32_t src, uint32_t dst)
{
   uint32_t pixels[SIDE][SIDE];
   [tex getBytes:pixels bytesPerRow:sizeof(pixels[0])
      fromRegion:MTLRegionMake2D(0, 0, SIDE, SIDE) mipmapLevel:0];
   const uint32_t result[] = {
      0, ~0u, src, ~src, dst, ~dst, src & dst, ~(src & dst),
      src | dst, ~(src | dst), src ^ dst, ~(src ^ dst),
      src & ~dst, ~src & dst, src | ~dst, ~src | dst,
   };
   unsigned failures = 0;
   for (unsigned op = 0; op < SIDE; op++) {
      for (unsigned mask = 0; mask < SIDE; mask++) {
         uint32_t bits = 0;
         for (unsigned c = 0; c < 4; c++)
            if (mask & (MTLColorWriteMaskRed >> c))
               bits |= 0xffu << (8 * c);
         uint32_t expected = (result[op] & bits) | (dst & ~bits);
         if (pixels[op][mask] != expected) {
            fprintf(stderr, "op %u mask %x: %08x, expected %08x\n",
                    op, mask, pixels[op][mask], expected);
            failures++;
         }
      }
   }
   return failures;
}

static int
draw(id<MTLDevice> device, struct kosm_host_pipelines *pipes, bool integer, bool packed)
{
   NSString *src = @"#include <metal_stdlib>\nusing namespace metal;\n"
      "vertex float4 vs(uint i [[vertex_id]]) {"
      "  return float4(i == 1 ? 3. : -1., i == 2 ? 3. : -1., 0., 1.); }"
      "fragment uint4 ui(constant uint4 &c [[buffer(0)]]) {return c;}"
      "fragment float4 un(constant uint4 &c [[buffer(0)]]) {return float4(c) / 255.;}";
   NSError *error = nil;
   id<MTLLibrary> lib = [device newLibraryWithSource:src options:nil error:&error];
   if (!lib) {
      fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
      return 1;
   }
   MTL4LibraryFunctionDescriptor *vs = [MTL4LibraryFunctionDescriptor new];
   MTL4LibraryFunctionDescriptor *fs = [MTL4LibraryFunctionDescriptor new];
   vs.library = fs.library = lib;
   vs.name = @"vs";
   fs.name = integer ? @"ui" : @"un";
   MTLPixelFormat format = integer ? MTLPixelFormatRGBA8Uint : MTLPixelFormatRGBA8Unorm;
   MTLTextureDescriptor *td = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                  width:SIDE height:SIDE mipmapped:NO];
   td.usage = MTLTextureUsageRenderTarget;
   td.storageMode = MTLStorageModeShared;
   id<MTLTexture> tex = [device newTextureWithDescriptor:td];
   id<MTLTexture> ds = nil;
   if (packed) {
      td.pixelFormat = MTLPixelFormatDepth32Float_Stencil8;
      td.storageMode = MTLStorageModePrivate;
      ds = [device newTextureWithDescriptor:td];
      if (!ds)
         return 1;
   }
   const uint32_t color[] = {165, 90, 204, 51};
   id<MTLBuffer> buf = [device newBufferWithBytes:color length:sizeof(color)
                                        options:MTLResourceStorageModeShared];
   MTL4ArgumentTableDescriptor *desc = [MTL4ArgumentTableDescriptor new];
   desc.maxBufferBindCount = 1;
   id<MTL4ArgumentTable> table = [device newArgumentTableWithDescriptor:desc error:&error];
   if (!buf || !table)
      return 1;
   [table setAddress:buf.gpuAddress atIndex:0];
   const uint32_t dst = 0x5ac30ff0;
   uint32_t pixels[SIDE][SIDE];
   for (unsigned y = 0; y < SIDE; y++)
      for (unsigned x = 0; x < SIDE; x++)
         pixels[y][x] = dst;
   [tex replaceRegion:MTLRegionMake2D(0, 0, SIDE, SIDE) mipmapLevel:0
            withBytes:pixels bytesPerRow:sizeof(pixels[0])];

   id<MTL4CommandQueue> queue = [device newMTL4CommandQueue];
   id<MTL4CommandAllocator> alloc = [device newCommandAllocator];
   id<MTL4CommandBuffer> cb = [device newCommandBuffer];
   id<MTLResidencySet> set = [device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new]
                                                           error:&error];
   if (!tex || !queue || !alloc || !cb || !set)
      return 1;
   [set addAllocation:tex];
   [set addAllocation:buf];
   if (ds)
      [set addAllocation:ds];
   [set commit];
   [cb beginCommandBufferWithAllocator:alloc];
   [cb useResidencySet:set];
   MTL4RenderPassDescriptor *pass = [MTL4RenderPassDescriptor new];
   pass.renderTargetWidth = pass.renderTargetHeight = SIDE;
   pass.defaultRasterSampleCount = 1;
   pass.colorAttachments[0].texture = tex;
   pass.colorAttachments[0].loadAction = MTLLoadActionLoad;
   pass.colorAttachments[0].storeAction = MTLStoreActionStore;
   if (ds) {
      pass.depthAttachment.texture = ds;
      pass.stencilAttachment.texture = ds;
      pass.depthAttachment.loadAction = pass.stencilAttachment.loadAction = MTLLoadActionClear;
      pass.depthAttachment.storeAction = pass.stencilAttachment.storeAction = MTLStoreActionDontCare;
   }
   id<MTL4RenderCommandEncoder> enc = [cb renderCommandEncoderWithDescriptor:pass];
   [enc setArgumentTable:table atStages:MTLRenderStageFragment];
   NSMutableArray *states = [NSMutableArray array];
   for (unsigned op = 0; op < SIDE; op++) {
      for (unsigned mask = 0; mask < SIDE; mask++) {
         uint32_t arg = KOSM_PL_WRITE_MASK | KOSM_PL_LOGIC_ENABLE | (op << KOSM_PL_LOGIC_SHIFT);
         struct kosm_create_render_pipeline rec = {
            .hdr = KOSM_HDR(KOSM_OP_CREATE_RENDER_PIPELINE,
                            KOSM_WORDS(struct kosm_create_render_pipeline), arg),
            .topology_class = MTLPrimitiveTopologyClassTriangle,
            .raster_samples = 1, .rasterization = 1,
            .depth_format = packed ? MTLPixelFormatDepth32Float : 0,
            .stencil_format = packed ? MTLPixelFormatStencil8 : 0,
            .color_format = {format}, .blend = {{.pad = mask}},
         };
         struct kosm_host_pipeline *pl =
            kosm_host_pipeline_render(pipes, &rec, (__bridge void *)vs, (__bridge void *)fs);
         id<MTLRenderPipelineState> state = (__bridge id)kosm_host_pipeline_get(pl);
         kosm_host_pipeline_release(pl);
         if (!state)
            return 1;
         [states addObject:state];
         [enc setRenderPipelineState:state];
         [enc setScissorRect:(MTLScissorRect){mask, op, 1, 1}];
         [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
      }
   }
   [enc endEncoding];
   [cb endCommandBuffer];
   id<MTLSharedEvent> done = [device newSharedEvent];
   [queue commit:&cb count:1];
   [queue signalEvent:done value:1];
   if (![done waitUntilSignaledValue:1 timeoutMS:5000])
      return 1;
   unsigned failures = check_pixels(tex, 0x33cc5aa5, dst);
   printf("RGBA8%s %s: %u mismatches in %lu cases\n", integer ? "Uint" : "Unorm",
          packed ? "D32S8" : "color", failures, (unsigned long)states.count);
   return failures != 0;
}

int
main(void)
{
   @autoreleasepool {
      id<MTLDevice> device = MTLCreateSystemDefaultDevice();
      if (![device supportsFamily:MTLGPUFamilyMetal4] || !kosm_host_logic_supported())
         return 77;
      struct kosm_host_pipelines *pipes = kosm_host_pipelines_create((__bridge void *)device, "");
      if (!pipes)
         return 1;
      int result = draw(device, pipes, true, false);
      result |= draw(device, pipes, false, false);
      result |= draw(device, pipes, true, true);
      result |= draw(device, pipes, false, true);
      kosm_host_pipelines_destroy(pipes);
      return result;
   }
}
