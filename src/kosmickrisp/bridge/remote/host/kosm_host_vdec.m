/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * libkosm_host: zero-copy decoded video IOSurface registry and Metal plane
 * binding (NV12 8-bit and P010 10-bit bi-planar IOSurfaces, plus on-demand
 * Metal compute conversion to BGRA8Unorm for direct scanout).
 *
 * Builds cleanly with or without Objective-C ARC.
 */
#include "kosm_host_vdec.h"
#include "kosm_host_priv.h"

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>

#if __has_feature(objc_arc)
#define VDEC_BRIDGE_RETAIN(obj) ((__bridge_retained void *)(obj))
#define VDEC_OBJ_RELEASE(ptr)   do { if (ptr) { CFRelease(ptr); (ptr) = NULL; } } while (0)
#define VDEC_RETAIN_PTR(ptr)    ((ptr) ? (void *)CFRetain(ptr) : NULL)
#else
#define VDEC_BRIDGE_RETAIN(obj) ((void *)(obj))
#define VDEC_OBJ_RELEASE(ptr)   do { if (ptr) { [(id)(ptr) release]; (ptr) = NULL; } } while (0)
#define VDEC_RETAIN_PTR(ptr)    ((ptr) ? (void *)[(id)(ptr) retain] : NULL)
#endif

struct kh_vdec_entry {
   bool live;
   uint32_t surface_id;       /* with KOSM_SURFACE_OWN */
   uint32_t width;
   uint32_t height;
   uint32_t fourcc;
   uint32_t y_stride;
   uint32_t uv_stride;
   uint32_t iosurface_id;
   uint64_t pts;
   IOSurfaceRef iosurface;    /* +1 CF retained, +1 IOSurfaceIncrementUseCount */
   void *tex_y;               /* id<MTLTexture> (+1), plane 0 */
   void *tex_uv;              /* id<MTLTexture> (+1), plane 1 */
   void *tex_bgra;            /* id<MTLTexture> (+1), lazily converted BGRA8Unorm */
};

static pthread_mutex_t g_vdec_lock = PTHREAD_MUTEX_INITIALIZER;
static struct kh_vdec_entry g_vdec_slots[KOSM_VDEC_SURFACE_SLOTS];
static uint32_t g_vdec_live_count;
static void *g_vdec_device;         /* id<MTLDevice> (+1) */
static void *g_vdec_queue;          /* id<MTLCommandQueue> (+1) */
static void *g_vdec_pipe_yuv_bgra;  /* id<MTLComputePipelineState> (+1) */

/* Embedded BT.709 video-range YCbCr (NV12 R8+RG8 or P010 R16+RG16) -> BGRA8Unorm
 * compute kernel, compiled lazily only if a caller requests KOSM_VDEC_PLANE_BGRA. */
static NSString *const kVdecYuvToBgraSource = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"kernel void kh_vdec_yuv_to_bgra(\n"
"    texture2d<float, access::read> yTex [[texture(0)]],\n"
"    texture2d<float, access::read> uvTex [[texture(1)]],\n"
"    texture2d<float, access::write> outTex [[texture(2)]],\n"
"    uint2 gid [[thread_position_in_grid]])\n"
"{\n"
"    if (gid.x >= outTex.get_width() || gid.y >= outTex.get_height()) return;\n"
"    float y_raw = yTex.read(gid).r;\n"
"    float2 uv_raw = uvTex.read(gid >> 1).rg;\n"
"    float y = (y_raw - (16.0f / 255.0f)) * (255.0f / 219.0f);\n"
"    float cb = (uv_raw.x - (128.0f / 255.0f)) * (255.0f / 224.0f);\n"
"    float cr = (uv_raw.y - (128.0f / 255.0f)) * (255.0f / 224.0f);\n"
"    float r = clamp(y + 1.5748f * cr, 0.0f, 1.0f);\n"
"    float g = clamp(y - 0.1873f * cb - 0.4681f * cr, 0.0f, 1.0f);\n"
"    float b = clamp(y + 1.8556f * cb, 0.0f, 1.0f);\n"
"    outTex.write(float4(r, g, b, 1.0f), gid);\n"
"}\n";

static int
slot_index_of(uint32_t surface_id)
{
   const uint32_t raw = surface_id & ~KOSM_SURFACE_OWN;
   if (raw < KOSM_VDEC_SURFACE_BASE ||
       raw >= KOSM_VDEC_SURFACE_BASE + KOSM_VDEC_SURFACE_SLOTS)
      return -1;
   return (int)(raw - KOSM_VDEC_SURFACE_BASE);
}

static id<MTLDevice>
ensure_device_locked(struct kosm_host *host)
{
   if (host && host->device)
      return (__bridge id<MTLDevice>)host->device;
   if (!g_vdec_device) {
      id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
      if (dev)
         g_vdec_device = VDEC_BRIDGE_RETAIN(dev);
   }
   return (__bridge id<MTLDevice>)g_vdec_device;
}

static bool
ensure_bgra_converter_locked(id<MTLDevice> device)
{
   if (g_vdec_pipe_yuv_bgra && g_vdec_queue)
      return true;
   @autoreleasepool {
      if (!g_vdec_queue) {
         id<MTLCommandQueue> q = [device newCommandQueue];
         if (!q)
            return false;
         g_vdec_queue = VDEC_BRIDGE_RETAIN(q);
      }
      if (!g_vdec_pipe_yuv_bgra) {
         NSError *err = nil;
         id<MTLLibrary> lib = [device newLibraryWithSource:kVdecYuvToBgraSource
                                                   options:nil
                                                     error:&err];
         if (!lib)
            return false;
         id<MTLFunction> fn = [lib newFunctionWithName:@"kh_vdec_yuv_to_bgra"];
         if (!fn) {
#if !__has_feature(objc_arc)
            [lib release];
#endif
            return false;
         }
         id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
#if !__has_feature(objc_arc)
         [fn release];
         [lib release];
#endif
         if (!pso)
            return false;
         g_vdec_pipe_yuv_bgra = VDEC_BRIDGE_RETAIN(pso);
      }
   }
   return true;
}

static void
entry_clear_locked(struct kh_vdec_entry *e)
{
   if (!e->live)
      return;
   VDEC_OBJ_RELEASE(e->tex_bgra);
   VDEC_OBJ_RELEASE(e->tex_uv);
   VDEC_OBJ_RELEASE(e->tex_y);
   if (e->iosurface) {
      IOSurfaceDecrementUseCount(e->iosurface);
      CFRelease(e->iosurface);
      e->iosurface = NULL;
   }
   e->live = false;
   if (g_vdec_live_count > 0)
      g_vdec_live_count--;
   memset(e, 0, sizeof(*e));
}

bool
kh_vdec_is_surface(uint32_t mapping_id)
{
   return (mapping_id & KOSM_SURFACE_OWN) != 0 && slot_index_of(mapping_id) >= 0;
}

void *
kh_vdec_retain_iosurface(uint32_t mapping_id, uint32_t *width,
                         uint32_t *height, uint32_t *fourcc)
{
   const int idx = slot_index_of(mapping_id);
   if (idx < 0)
      return NULL;
   IOSurfaceRef out = NULL;
   pthread_mutex_lock(&g_vdec_lock);
   const struct kh_vdec_entry *e = &g_vdec_slots[idx];
   if (e->live && e->iosurface) {
      out = (IOSurfaceRef)CFRetain(e->iosurface);
      if (width) *width = e->width;
      if (height) *height = e->height;
      if (fourcc) *fourcc = e->fourcc;
   }
   pthread_mutex_unlock(&g_vdec_lock);
   return (void *)out;
}

bool
kh_vdec_shows(uint32_t mapping_id, uint32_t width, uint32_t height)
{
   const int idx = slot_index_of(mapping_id);
   if (idx < 0)
      return false;
   bool ok = false;
   pthread_mutex_lock(&g_vdec_lock);
   const struct kh_vdec_entry *e = &g_vdec_slots[idx];
   ok = e->live && e->width == width && e->height == height;
   pthread_mutex_unlock(&g_vdec_lock);
   return ok;
}

static void *
ensure_bgra_texture_locked(id<MTLDevice> device, struct kh_vdec_entry *e)
{
   if (e->tex_bgra)
      return e->tex_bgra;
   if (!e->tex_y || !e->tex_uv || !ensure_bgra_converter_locked(device))
      return NULL;
   @autoreleasepool {
      MTLTextureDescriptor *desc =
         [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                            width:e->width
                                                           height:e->height
                                                        mipmapped:NO];
      desc.storageMode = MTLStorageModePrivate;
      desc.usage = MTLTextureUsageShaderWrite | MTLTextureUsageShaderRead;
      id<MTLTexture> dst = [device newTextureWithDescriptor:desc];
      if (!dst)
         return NULL;
      id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)g_vdec_queue;
      id<MTLComputePipelineState> pso = (__bridge id<MTLComputePipelineState>)g_vdec_pipe_yuv_bgra;
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
      if (!cb || !enc) {
#if !__has_feature(objc_arc)
         [dst release];
#endif
         return NULL;
      }
      [enc setComputePipelineState:pso];
      [enc setTexture:(__bridge id<MTLTexture>)e->tex_y atIndex:0];
      [enc setTexture:(__bridge id<MTLTexture>)e->tex_uv atIndex:1];
      [enc setTexture:dst atIndex:2];
      MTLSize tg = MTLSizeMake(16, 16, 1);
      MTLSize grid = MTLSizeMake(e->width, e->height, 1);
      [enc dispatchThreads:grid threadsPerThreadgroup:tg];
      [enc endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
#if !__has_feature(objc_arc)
         [dst release];
#endif
         return NULL;
      }
      e->tex_bgra = VDEC_BRIDGE_RETAIN(dst);
   }
   return e->tex_bgra;
}

void *
kh_vdec_retain_plane_texture(struct kosm_host *host, uint32_t surface_id,
                             uint32_t plane, uint32_t *width,
                             uint32_t *height, uint32_t *mtl_format)
{
   const int idx = slot_index_of(surface_id);
   if (idx < 0 || plane > KOSM_VDEC_PLANE_BGRA)
      return NULL;
   void *out = NULL;
   pthread_mutex_lock(&g_vdec_lock);
   struct kh_vdec_entry *e = &g_vdec_slots[idx];
   if (e->live) {
      const bool p010 = (e->fourcc == KOSM_VDEC_FMT_P010);
      if (plane == KOSM_VDEC_PLANE_Y && e->tex_y) {
         out = VDEC_RETAIN_PTR(e->tex_y);
         if (width) *width = e->width;
         if (height) *height = e->height;
         if (mtl_format) *mtl_format = p010 ? MTLPixelFormatR16Unorm : MTLPixelFormatR8Unorm;
      } else if (plane == KOSM_VDEC_PLANE_UV && e->tex_uv) {
         out = VDEC_RETAIN_PTR(e->tex_uv);
         if (width) *width = (e->width + 1u) / 2u;
         if (height) *height = (e->height + 1u) / 2u;
         if (mtl_format) *mtl_format = p010 ? MTLPixelFormatRG16Unorm : MTLPixelFormatRG8Unorm;
      } else if (plane == KOSM_VDEC_PLANE_BGRA) {
         id<MTLDevice> dev = ensure_device_locked(host);
         if (dev && ensure_bgra_texture_locked(dev, e)) {
            out = VDEC_RETAIN_PTR(e->tex_bgra);
            if (width) *width = e->width;
            if (height) *height = e->height;
            if (mtl_format) *mtl_format = MTLPixelFormatBGRA8Unorm;
         }
      }
   }
   pthread_mutex_unlock(&g_vdec_lock);
   return out;
}

__attribute__((visibility("default"))) int
kosm_host_vdec_bind_iosurface(struct kosm_host *host, uint32_t surface_id,
                              void *iosurface_ref, uint32_t width,
                              uint32_t height, uint32_t fourcc, uint64_t pts)
{
   const int idx = slot_index_of(surface_id);
   if (idx < 0 || !iosurface_ref || !width || !height || width > 8192 || height > 8192)
      return -EINVAL;
   if (fourcc != KOSM_VDEC_FMT_NV12 && fourcc != KOSM_VDEC_FMT_P010)
      return -EINVAL;

   IOSurfaceRef surf = (IOSurfaceRef)iosurface_ref;
   if (IOSurfaceGetPlaneCount(surf) != 2)
      return -EINVAL;
   const size_t y_w = IOSurfaceGetWidthOfPlane(surf, 0);
   const size_t y_h = IOSurfaceGetHeightOfPlane(surf, 0);
   const size_t uv_w = IOSurfaceGetWidthOfPlane(surf, 1);
   const size_t uv_h = IOSurfaceGetHeightOfPlane(surf, 1);
   const size_t y_bpe = IOSurfaceGetBytesPerElementOfPlane(surf, 0);
   const size_t uv_bpe = IOSurfaceGetBytesPerElementOfPlane(surf, 1);
   const bool p010 = (fourcc == KOSM_VDEC_FMT_P010);
   const size_t want_y_bpe = p010 ? 2 : 1;
   const size_t want_uv_bpe = p010 ? 4 : 2;
   if (y_w < width || y_h < height || uv_w < (width + 1u) / 2u || uv_h < (height + 1u) / 2u ||
       y_bpe != want_y_bpe || uv_bpe != want_uv_bpe)
      return -EINVAL;

   pthread_mutex_lock(&g_vdec_lock);
   id<MTLDevice> device = ensure_device_locked(host);
   if (!device) {
      pthread_mutex_unlock(&g_vdec_lock);
      return -ENODEV;
   }

   void *tex_y_ptr = NULL;
   void *tex_uv_ptr = NULL;
   @autoreleasepool {
      MTLTextureDescriptor *yDesc =
         [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(p010 ? MTLPixelFormatR16Unorm
                                                                        : MTLPixelFormatR8Unorm)
                                                            width:width
                                                           height:height
                                                        mipmapped:NO];
      yDesc.storageMode = MTLStorageModeShared;
      yDesc.usage = MTLTextureUsageShaderRead;

      MTLTextureDescriptor *uvDesc =
         [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(p010 ? MTLPixelFormatRG16Unorm
                                                                        : MTLPixelFormatRG8Unorm)
                                                            width:(width + 1u) / 2u
                                                           height:(height + 1u) / 2u
                                                        mipmapped:NO];
      uvDesc.storageMode = MTLStorageModeShared;
      uvDesc.usage = MTLTextureUsageShaderRead;

      id<MTLTexture> ty = nil;
      id<MTLTexture> tuv = nil;
      @try {
         ty = [device newTextureWithDescriptor:yDesc iosurface:surf plane:0];
         tuv = [device newTextureWithDescriptor:uvDesc iosurface:surf plane:1];
      } @catch (id thrown) {
         ty = nil;
         tuv = nil;
      }
      if (!ty || !tuv) {
#if !__has_feature(objc_arc)
         [ty release];
         [tuv release];
#endif
         pthread_mutex_unlock(&g_vdec_lock);
         return -ENOMEM;
      }
      tex_y_ptr = VDEC_BRIDGE_RETAIN(ty);
      tex_uv_ptr = VDEC_BRIDGE_RETAIN(tuv);
   }

   struct kh_vdec_entry *e = &g_vdec_slots[idx];
   if (e->live)
      entry_clear_locked(e);

   CFRetain(surf);
   IOSurfaceIncrementUseCount(surf);
   e->live = true;
   e->surface_id = (surface_id & ~KOSM_SURFACE_OWN) | KOSM_SURFACE_OWN;
   e->width = width;
   e->height = height;
   e->fourcc = fourcc;
   e->y_stride = (uint32_t)IOSurfaceGetBytesPerRowOfPlane(surf, 0);
   e->uv_stride = (uint32_t)IOSurfaceGetBytesPerRowOfPlane(surf, 1);
   e->iosurface_id = IOSurfaceGetID(surf);
   e->pts = pts;
   e->iosurface = surf;
   e->tex_y = tex_y_ptr;
   e->tex_uv = tex_uv_ptr;
   e->tex_bgra = NULL;
   g_vdec_live_count++;
   pthread_mutex_unlock(&g_vdec_lock);
   return 0;
}

__attribute__((visibility("default"))) int
kosm_host_vdec_unbind_iosurface(struct kosm_host *host, uint32_t surface_id)
{
   (void)host;
   const int idx = slot_index_of(surface_id);
   if (idx < 0)
      return -EINVAL;
   int rc = -ENOENT;
   pthread_mutex_lock(&g_vdec_lock);
   if (g_vdec_slots[idx].live) {
      entry_clear_locked(&g_vdec_slots[idx]);
      rc = 0;
   }
   pthread_mutex_unlock(&g_vdec_lock);
   return rc;
}

__attribute__((visibility("default"))) void *
kosm_host_vdec_plane_texture(struct kosm_host *host, uint32_t surface_id,
                             uint32_t plane)
{
   return kh_vdec_retain_plane_texture(host, surface_id, plane, NULL, NULL, NULL);
}

__attribute__((visibility("default"))) int
kosm_host_vdec_query(struct kosm_host *host, uint32_t surface_id,
                     struct kosm_host_vdec_info *out)
{
   (void)host;
   const int idx = slot_index_of(surface_id);
   if (idx < 0 || !out)
      return -EINVAL;
   memset(out, 0, sizeof(*out));
   int rc = -ENOENT;
   pthread_mutex_lock(&g_vdec_lock);
   const struct kh_vdec_entry *e = &g_vdec_slots[idx];
   if (e->live) {
      out->surface_id = e->surface_id;
      out->width = e->width;
      out->height = e->height;
      out->fourcc = e->fourcc;
      out->plane_count = 2;
      out->y_stride = e->y_stride;
      out->uv_stride = e->uv_stride;
      out->iosurface_id = e->iosurface_id;
      out->pts = e->pts;
      rc = 0;
   }
   pthread_mutex_unlock(&g_vdec_lock);
   return rc;
}

__attribute__((visibility("default"))) uint32_t
kosm_host_vdec_count(struct kosm_host *host)
{
   (void)host;
   pthread_mutex_lock(&g_vdec_lock);
   uint32_t count = g_vdec_live_count;
   pthread_mutex_unlock(&g_vdec_lock);
   return count;
}
