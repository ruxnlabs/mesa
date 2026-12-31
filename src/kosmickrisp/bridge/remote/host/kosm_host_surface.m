/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom helper: textures over the guest's surfaces. See kosm_host_surface.h.
 *
 * Builds with and without ARC (the IOSurface is held as a CF reference, the
 * texture handed out with +1 either way).
 */
#include "kosm_host_surface.h"

#include <stdarg.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>

#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>

struct kosm_host_surface {
   IOSurfaceRef iosurface;      /* +1, released at close; NULL with a buffer */
   void *buffer;                /* id<MTLBuffer> over the pages, the caller's:
                                   a surface of the helper's own keeping */
   uint32_t mapping_id;
   uint32_t width, height, pitch;
   uint32_t format;             /* MTLPixelFormat */
   uint32_t vdec_fourcc;        /* 0 for single-plane surfaces; NV12/P010 for vdec */
   _Atomic uint32_t textures;
};

static _Atomic uint32_t open_surfaces;

static void
say(char *why, size_t room, const char *format, ...)
{
   if (!why || !room)
      return;
   va_list args;
   va_start(args, format);
   vsnprintf(why, room, format, args);
   va_end(args);
}

/* Bytes an element for a surface or surface texture format; 0 if unknown. */
static uint32_t
format_bpp(uint32_t format)
{
   switch (format) {
   case MTLPixelFormatA8Unorm:
   case MTLPixelFormatR8Unorm:
      return 1u;
   case MTLPixelFormatRG8Unorm:
   case MTLPixelFormatR16Unorm:
      return 2u;
   case MTLPixelFormatRG16Unorm:
   case MTLPixelFormatBGRA8Unorm:
   case MTLPixelFormatBGRA8Unorm_sRGB:
   case MTLPixelFormatRGBA8Unorm:
   case MTLPixelFormatRGBA8Unorm_sRGB:
   case MTLPixelFormatBGR10A2Unorm:
   case MTLPixelFormatRGB10A2Unorm:
      return 4u;
   case MTLPixelFormatRGBA16Float:
      return 8u;
   default:
      return 0u;
   }
}

static bool
is_one_byte(uint32_t format)
{
   return format == MTLPixelFormatA8Unorm || format == MTLPixelFormatR8Unorm;
}

/* The format a texture over a surface of format `surface` may take: the
 * surface's own, its sRGB or unorm twin, RGBA8 over BGRA8 and the other
 * way round (KOSM_FEATURE_SURFACE_RGBA8), and 1-byte alpha/red formats (A8,
 * R8) over a 4-byte BGRA/RGBA surface of a quarter width (DirectComposition
 * glyph masks). Metal lays a linear texture over an IOSurface at
 * y * pitch + x * bpp matching the guest's layout. */
static bool
is_rgba8_or_bgra8(uint32_t format)
{
   return format == MTLPixelFormatBGRA8Unorm || format == MTLPixelFormatBGRA8Unorm_sRGB ||
          format == MTLPixelFormatRGBA8Unorm || format == MTLPixelFormatRGBA8Unorm_sRGB;
}

static bool
texture_format_fits(uint32_t surface, uint32_t texture)
{
   if (surface == texture)
      return true;
   if (is_rgba8_or_bgra8(surface) && is_rgba8_or_bgra8(texture))
      return true;
   return is_one_byte(texture) && (is_one_byte(surface) || is_rgba8_or_bgra8(surface));
}

struct kosm_host_surface *
kosm_host_surface_open(const struct kosm_k_region_new *rec,
                      kosm_host_surface_retain_fn retain, void *user,
                      char *why, size_t why_room)
{
   /* One copy of the record's fields; the caller's copy is not read again. */
   const uint32_t kind = rec->kind, mapping_id = rec->mapping_id;
   const uint32_t width = rec->width, height = rec->height;
   const uint32_t pitch = rec->pitch, format = rec->format;
   const uint64_t size = rec->size;

   if (kind != KOSM_REGION_SURFACE) {
      say(why, why_room, "region kind %u is not a surface", kind);
      return NULL;
   }
   if (!retain) {
      say(why, why_room, "no way to the mapper's surfaces");
      return NULL;
   }
   if (!mapping_id || !width || !height || width > 16384 || height > 16384) {
      say(why, why_room, "surface %u: size %ux%u out of range", mapping_id, width, height);
      return NULL;
   }
   const uint32_t bpp = format_bpp(format);
   if (!bpp) {
      say(why, why_room, "surface %u: format %u not known", mapping_id, format);
      return NULL;
   }
   if (pitch < (uint64_t)width * bpp || (uint64_t)pitch * height > size) {
      say(why, why_room, "surface %u: pitch %u for %ux%u does not fit %llu bytes", mapping_id, pitch,
          width, height, (unsigned long long)size);
      return NULL;
   }

   IOSurfaceRef iosurface = (IOSurfaceRef)retain(user, mapping_id);
   if (!iosurface) {
      say(why, why_room, "surface %u: the mapper has none", mapping_id);
      return NULL;
   }
   const size_t s_width = IOSurfaceGetWidth(iosurface), s_height = IOSurfaceGetHeight(iosurface);
   const size_t s_pitch = IOSurfaceGetBytesPerRow(iosurface);
   const size_t s_element = IOSurfaceGetBytesPerElement(iosurface);
   const size_t s_alloc = IOSurfaceGetAllocSize(iosurface);
   const size_t s_planes = IOSurfaceGetPlaneCount(iosurface);
   if (s_width != width || s_height != height || s_pitch != pitch || s_element != bpp || s_planes > 1 ||
       (uint64_t)pitch * height > s_alloc) {
      say(why, why_room,
          "surface %u: the record says %ux%u pitch %u, the IOSurface %zux%zu pitch %zu, %zu bytes an "
          "element, %zu planes, %zu bytes",
          mapping_id, width, height, pitch, s_width, s_height, s_pitch, s_element, s_planes, s_alloc);
      CFRelease(iosurface);
      return NULL;
   }

   struct kosm_host_surface *surface = calloc(1, sizeof(*surface));
   if (!surface) {
      CFRelease(iosurface);
      say(why, why_room, "out of memory");
      return NULL;
   }
   surface->iosurface = iosurface;
   surface->mapping_id = mapping_id;
   surface->width = width;
   surface->height = height;
   surface->pitch = pitch;
   surface->format = format;
   atomic_fetch_add_explicit(&open_surfaces, 1, memory_order_relaxed);
   return surface;
}

/* The words of a region's record that say what its surface is, checked by
 * themselves. */
static bool
record_fits(uint32_t mapping_id, uint32_t width, uint32_t height, uint32_t pitch,
            uint32_t format, uint64_t size, char *why, size_t why_room)
{
   if (!mapping_id || !width || !height || width > 16384 || height > 16384) {
      say(why, why_room, "surface %u: size %ux%u out of range", mapping_id, width, height);
      return false;
   }
   const uint32_t bpp = format_bpp(format);
   if (!bpp) {
      say(why, why_room, "surface %u: format %u not known", mapping_id, format);
      return false;
   }
   if (pitch < (uint64_t)width * bpp || (uint64_t)pitch * height > size) {
      say(why, why_room, "surface %u: pitch %u for %ux%u does not fit %llu bytes", mapping_id, pitch,
          width, height, (unsigned long long)size);
      return false;
   }
   return true;
}

struct kosm_host_surface *
kosm_host_surface_open_over(const struct kosm_k_region_new *rec, void *buffer,
                           char *why, size_t why_room)
{
   /* One copy of the record's fields; the caller's copy is not read again. */
   const uint32_t kind = rec->kind, mapping_id = rec->mapping_id;
   const uint32_t width = rec->width, height = rec->height;
   const uint32_t pitch = rec->pitch, format = rec->format;
   const uint64_t size = rec->size;

   if (kind != KOSM_REGION_SURFACE || !(mapping_id & KOSM_SURFACE_OWN) || !buffer) {
      say(why, why_room, "region kind %u, id %#x: not a surface of the helper's own", kind, mapping_id);
      return NULL;
   }
   if (!record_fits(mapping_id, width, height, pitch, format, size, why, why_room))
      return NULL;
   if ((uint64_t)pitch * height > [(id<MTLBuffer>)buffer length]) {
      say(why, why_room, "surface %#x: %u rows of %u bytes do not fit its buffer", mapping_id, height,
          pitch);
      return NULL;
   }
   struct kosm_host_surface *surface = calloc(1, sizeof(*surface));
   if (!surface) {
      say(why, why_room, "out of memory");
      return NULL;
   }
   surface->buffer = buffer;
   surface->mapping_id = mapping_id;
   surface->width = width;
   surface->height = height;
   surface->pitch = pitch;
   surface->format = format;
   atomic_fetch_add_explicit(&open_surfaces, 1, memory_order_relaxed);
   return surface;
}

static bool
scanout_iosurface_spec(uint32_t format, uint32_t *fourcc_out, uint32_t *bpp_out)
{
   switch (format) {
   case MTLPixelFormatBGRA8Unorm:
      *fourcc_out = 0x42475241u; /* 'BGRA' */
      *bpp_out = 4u;
      return true;
   case MTLPixelFormatRGBA16Float:
      *fourcc_out = 0x52476841u; /* 'RGhA' */
      *bpp_out = 8u;
      return true;
   case MTLPixelFormatBGR10A2Unorm:
      *fourcc_out = 0x6c313072u; /* 'l10r' */
      *bpp_out = 4u;
      return true;
   case MTLPixelFormatRGB10A2Unorm: /* what Windows' HDR10 swapchains hold */
      *fourcc_out = 0x6c313062u; /* 'l10b' */
      *bpp_out = 4u;
      return true;
   default:
      return false;
   }
}

bool
kosm_host_surface_validate_iosurface(void *opaque, uint32_t width,
                                     uint32_t height, uint32_t pitch,
                                     uint32_t format, uint64_t size,
                                     void **base_out, uint64_t *alloc_out)
{
   IOSurfaceRef iosurface = (IOSurfaceRef)opaque;
   uint32_t want_fourcc = 0, bpp = 0;
   if (!iosurface || !width || !height || !scanout_iosurface_spec(format, &want_fourcc, &bpp))
      return false;
   if (IOSurfaceGetWidth(iosurface) != width ||
       IOSurfaceGetHeight(iosurface) != height ||
       IOSurfaceGetBytesPerRow(iosurface) != pitch ||
       IOSurfaceGetBytesPerElement(iosurface) != bpp ||
       IOSurfaceGetPixelFormat(iosurface) != want_fourcc ||
       IOSurfaceGetPlaneCount(iosurface) > 1)
      return false;
   const size_t alloc = IOSurfaceGetAllocSize(iosurface);
   if (alloc < size || (uint64_t)pitch * height > alloc || (alloc & (KOSM_HOST_PAGE - 1)))
      return false;
   void *base = IOSurfaceGetBaseAddress(iosurface);
   if (!base || ((uintptr_t)base & (KOSM_HOST_PAGE - 1)))
      return false;
   if (base_out)
      *base_out = base;
   if (alloc_out)
      *alloc_out = (uint64_t)alloc;
   return true;
}

void *
kosm_host_surface_alloc_iosurface(uint32_t width, uint32_t height,
                                  uint32_t pitch, uint32_t format,
                                  uint64_t size)
{
   uint32_t fourcc = 0, bpp = 0;
   if (!width || !height || width > 16384 || height > 16384 ||
       !scanout_iosurface_spec(format, &fourcc, &bpp))
      return NULL;
   if (pitch < (uint64_t)width * bpp || (uint64_t)pitch * height > size)
      return NULL;
   const size_t alloc_size =
      (size_t)((size + KOSM_HOST_PAGE - 1) & ~(uint64_t)(KOSM_HOST_PAGE - 1));
   IOSurfaceRef iosurface = NULL;
   @autoreleasepool {
      NSDictionary *props = @{
         (id)kIOSurfaceWidth : @(width),
         (id)kIOSurfaceHeight : @(height),
         (id)kIOSurfaceBytesPerElement : @(bpp),
         (id)kIOSurfaceBytesPerRow : @(pitch),
         (id)kIOSurfaceAllocSize : @(alloc_size),
         (id)kIOSurfacePixelFormat : @(fourcc),
      };
      iosurface = IOSurfaceCreate((__bridge CFDictionaryRef)props);
   }
   if (!iosurface)
      return NULL;
   if (!kosm_host_surface_validate_iosurface(iosurface, width, height, pitch,
                                             format, size, NULL, NULL)) {
      CFRelease(iosurface);
      return NULL;
   }
   return (void *)iosurface;
}

void *
kosm_host_surface_retain_cf(void *iosurface)
{
   return iosurface ? (void *)CFRetain((IOSurfaceRef)iosurface) : NULL;
}

void
kosm_host_surface_release_cf(void *iosurface)
{
   if (iosurface)
      CFRelease((IOSurfaceRef)iosurface);
}

struct kosm_host_surface *
kosm_host_surface_open_iosurface(const struct kosm_k_region_new *rec,
                                 void *opaque_iosurface, char *why,
                                 size_t why_room)
{
   const uint32_t kind = rec->kind, mapping_id = rec->mapping_id;
   const uint32_t width = rec->width, height = rec->height;
   const uint32_t pitch = rec->pitch, format = rec->format;
   const uint64_t size = rec->size;

   if (kind != KOSM_REGION_SURFACE || !(mapping_id & KOSM_SURFACE_OWN) ||
       !opaque_iosurface) {
      say(why, why_room, "region kind %u, id %#x: no IOSurface backing", kind, mapping_id);
      return NULL;
   }
   if (!record_fits(mapping_id, width, height, pitch, format, size, why, why_room))
      return NULL;
   if (!kosm_host_surface_validate_iosurface(opaque_iosurface, width, height,
                                             pitch, format, size, NULL, NULL)) {
      say(why, why_room, "surface %#x: IOSurface layout does not match %ux%u pitch %u format %u",
          mapping_id, width, height, pitch, format);
      return NULL;
   }
   struct kosm_host_surface *surface = calloc(1, sizeof(*surface));
   if (!surface) {
      say(why, why_room, "out of memory");
      return NULL;
   }
   surface->iosurface = (IOSurfaceRef)CFRetain((IOSurfaceRef)opaque_iosurface);
   surface->mapping_id = mapping_id;
   surface->width = width;
   surface->height = height;
   surface->pitch = pitch;
   surface->format = format;
   atomic_fetch_add_explicit(&open_surfaces, 1, memory_order_relaxed);
   return surface;
}

struct kosm_host_surface *
kosm_host_surface_open_vdec(const struct kosm_k_region_new *rec,
                           void *iosurface_ref, uint32_t fourcc,
                           char *why, size_t why_room)
{
   IOSurfaceRef iosurface = (IOSurfaceRef)iosurface_ref;
   if (!rec || !iosurface || rec->kind != KOSM_REGION_SURFACE) {
      if (iosurface)
         CFRelease(iosurface);
      say(why, why_room, "vdec surface: invalid arguments");
      return NULL;
   }
   const size_t planes = IOSurfaceGetPlaneCount(iosurface);
   const size_t s_width = IOSurfaceGetWidthOfPlane(iosurface, 0);
   const size_t s_height = IOSurfaceGetHeightOfPlane(iosurface, 0);
   if (planes != 2 || !s_width || !s_height || s_width > 8192 || s_height > 8192) {
      say(why, why_room, "vdec surface %#x: bad IOSurface %zux%zu planes %zu",
          rec->mapping_id, s_width, s_height, planes);
      CFRelease(iosurface);
      return NULL;
   }
   struct kosm_host_surface *surface = calloc(1, sizeof(*surface));
   if (!surface) {
      CFRelease(iosurface);
      say(why, why_room, "out of memory");
      return NULL;
   }
   surface->iosurface = iosurface;
   surface->mapping_id = rec->mapping_id;
   surface->width = (uint32_t)s_width;
   surface->height = (uint32_t)s_height;
   surface->pitch = (uint32_t)IOSurfaceGetBytesPerRowOfPlane(iosurface, 0);
   surface->format = rec->format;
   surface->vdec_fourcc = fourcc;
   atomic_fetch_add_explicit(&open_surfaces, 1, memory_order_relaxed);
   return surface;
}

void *
kosm_host_surface_read_iosurface_texture(void *device, void *opaque_iosurface,
                                         uint32_t format, uint32_t width,
                                         uint32_t height)
{
   IOSurfaceRef iosurface = (IOSurfaceRef)opaque_iosurface;
   id<MTLTexture> texture = nil;
   if (!device || !iosurface || !width || !height || !format_bpp(format))
      return NULL;
   @autoreleasepool {
      @try {
         MTLTextureDescriptor *d =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)format
                                                               width:width
                                                              height:height
                                                           mipmapped:NO];
         d.usage = MTLTextureUsageShaderRead;
         d.storageMode = MTLStorageModeShared;
         texture = [(__bridge id<MTLDevice>)device newTextureWithDescriptor:d
                                                                  iosurface:iosurface
                                                                      plane:0];
      } @catch (id thrown) {
         texture = nil;
      }
   }
#if __has_feature(objc_arc)
   return (__bridge_retained void *)texture;
#else
   return (void *)texture;
#endif
}

void *
kosm_host_surface_read_texture(void *buffer, uint32_t format, uint32_t width,
                              uint32_t height, uint32_t pitch)
{
   const uint32_t bpp = format_bpp(format);
   id<MTLTexture> texture = nil;
   if (!buffer || !bpp || !width || !height || pitch < (uint64_t)width * bpp ||
       (uint64_t)pitch * height > [(id<MTLBuffer>)buffer length])
      return NULL;
   @autoreleasepool {
      @try {
         MTLTextureDescriptor *d =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)format
                                                               width:width
                                                              height:height
                                                           mipmapped:NO];
         d.usage = MTLTextureUsageShaderRead;
         d.storageMode = MTLStorageModeShared;
         texture = [(id<MTLBuffer>)buffer newTextureWithDescriptor:d offset:0 bytesPerRow:pitch];
      } @catch (id thrown) {
         texture = nil;
      }
   }
#if __has_feature(objc_arc)
   return (__bridge_retained void *)texture;
#else
   return (void *)texture;
#endif
}

mtl_texture *
kosm_host_surface_texture(struct kosm_host_surface *surface, mtl_device *device,
                         const struct kosm_create_texture *rec,
                         char *why, size_t why_room)
{
   if (!surface || !device || !rec) {
      say(why, why_room, "no surface");
      return NULL;
   }
   /* One copy of what is read. */
   const uint32_t offset = rec->memory.offset;
   const uint32_t width = rec->width, height = rec->height;
   const uint32_t depth = rec->depth, layers = rec->layers;
   const uint32_t pixel_format = rec->pixel_format, type = rec->type;
   const uint32_t samples = rec->samples, levels = rec->levels;
   const uint32_t flags = rec->flags, usage = rec->usage;

   /* The texture may be smaller than the surface: the guest rounds a
    * surface's rows to 16 bytes (a 1x1 image lies in a 4x1 surface), and
    * Metal takes a texture of fewer texels over an IOSurface (probed on the
    * M5, also under MTL_DEBUG_LAYER); texel (x, y) is at y x the IOSurface's
    * pitch + x x 4 either way, as the guest's image layout says. The caps
    * say so (KOSM_FEATURE_SURFACE_TEXTURE_WIDTH), and a guest that reads the
    * bit makes the texture as wide as its image: a sample counts in the
    * texture's width, so over the whole of a wider surface it reads the
    * image up to three pixels right of its place. */
   const uint32_t tbpp = format_bpp(pixel_format);
   if (surface->vdec_fourcc) {
      /* Read-only bi-planar VideoToolbox IOSurface: plane 0 (Y) for R8/R16,
       * plane 1 (UV) for RG8/RG16. */
      const bool p010 = (surface->vdec_fourcc == 0x30313050u); /* 'P010' */
      const uint32_t y_fmt = p010 ? MTLPixelFormatR16Unorm : MTLPixelFormatR8Unorm;
      const uint32_t uv_fmt = p010 ? MTLPixelFormatRG16Unorm : MTLPixelFormatRG8Unorm;
      uint32_t plane = 0;
      if (pixel_format == y_fmt) {
         plane = 0;
      } else if (pixel_format == uv_fmt) {
         plane = 1;
      } else {
         say(why, why_room, "vdec surface %#x: format %u does not match %s",
             surface->mapping_id, pixel_format, p010 ? "P010" : "NV12");
         return NULL;
      }
      const size_t pw = IOSurfaceGetWidthOfPlane(surface->iosurface, plane);
      const size_t ph = IOSurfaceGetHeightOfPlane(surface->iosurface, plane);
      if (offset || !width || !height || width > pw || height > ph ||
          depth > 1 || layers > 1 || samples > 1 || levels > 1 ||
          type != MTLTextureType2D || (flags & KOSM_TEXTURE_LINEAR)) {
         say(why, why_room, "vdec surface %#x plane %u: %ux%u out of range %zux%zu",
             surface->mapping_id, plane, width, height, pw, ph);
         return NULL;
      }
      id<MTLTexture> texture = nil;
      @autoreleasepool {
         MTLTextureDescriptor *d =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)pixel_format
                                                               width:width
                                                              height:height
                                                           mipmapped:NO];
         d.usage = MTLTextureUsageShaderRead;
         d.storageMode = MTLStorageModeShared;
         texture = [(__bridge id<MTLDevice>)device newTextureWithDescriptor:d
                                                                  iosurface:surface->iosurface
                                                                      plane:plane];
      }
      if (!texture) {
         say(why, why_room, "vdec surface %#x plane %u: Metal made no texture",
             surface->mapping_id, plane);
         return NULL;
      }
      atomic_fetch_add_explicit(&surface->textures, 1, memory_order_relaxed);
#if __has_feature(objc_arc)
      return (__bridge_retained mtl_texture *)texture;
#else
      return (mtl_texture *)texture;
#endif
   }
   if (offset || !width || !height || !tbpp || (uint64_t)width * tbpp > surface->pitch ||
       height > surface->height || depth > 1 || layers > 1 ||
       samples > 1 || levels > 1 || type != MTLTextureType2D || (flags & KOSM_TEXTURE_LINEAR) ||
       !texture_format_fits(surface->format, pixel_format)) {
      say(why, why_room,
          "surface %u (%ux%u format %u): texture offset %u %ux%ux%u layers %u type %u samples %u "
          "levels %u flags %#x format %u does not fit",
          surface->mapping_id, surface->width, surface->height, surface->format, offset, width, height,
          depth, layers, type, samples, levels, flags, pixel_format);
      return NULL;
   }

   id<MTLTexture> texture = nil;
   @autoreleasepool {
      MTLTextureDescriptor *d =
         [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)pixel_format
                                                            width:width
                                                           height:height
                                                        mipmapped:NO];
      d.usage = (usage & (MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
                          MTLTextureUsageRenderTarget | MTLTextureUsagePixelFormatView)) |
                MTLTextureUsageRenderTarget;
      d.storageMode = MTLStorageModeShared;
      if (surface->buffer) {
         /* A surface of the helper's own: a linear texture over its pages.
          * Texel (x, y) is at y x pitch + x x tbpp, as over an IOSurface. A
          * narrower texture keeps the surface's pitch. */
         @try {
            texture = [(__bridge id<MTLBuffer>)surface->buffer newTextureWithDescriptor:d
                                                                                   offset:0
                                                                              bytesPerRow:surface->pitch];
         } @catch (id thrown) {
            texture = nil;
         }
      } else {
         texture = [(__bridge id<MTLDevice>)device newTextureWithDescriptor:d iosurface:surface->iosurface plane:0];
      }
   }
   if (!texture) {
      if (surface->buffer)
         say(why, why_room, "surface %#x: Metal made no texture over its pages", surface->mapping_id);
      else
         say(why, why_room, "surface %u: Metal made no texture over IOSurface %u", surface->mapping_id,
             IOSurfaceGetID(surface->iosurface));
      return NULL;
   }
   atomic_fetch_add_explicit(&surface->textures, 1, memory_order_relaxed);
#if __has_feature(objc_arc)
   return (__bridge_retained mtl_texture *)texture;
#else
   return (mtl_texture *)texture;
#endif
}

void
kosm_host_surface_close(struct kosm_host_surface *surface)
{
   if (!surface)
      return;
   if (surface->iosurface)
      CFRelease(surface->iosurface);
   free(surface);
   atomic_fetch_sub_explicit(&open_surfaces, 1, memory_order_relaxed);
}

void
kosm_host_surface_get_info(const struct kosm_host_surface *surface,
                          struct kosm_host_surface_info *out)
{
   *out = (struct kosm_host_surface_info){0};
   if (!surface)
      return;
   out->mapping_id = surface->mapping_id;
   out->iosurface_id = surface->iosurface ? IOSurfaceGetID(surface->iosurface) : 0;
   out->width = surface->width;
   out->height = surface->height;
   out->pitch = surface->pitch;
   out->format = surface->format;
   out->textures = atomic_load_explicit(&((struct kosm_host_surface *)surface)->textures,
                                        memory_order_relaxed);
}

uint32_t
kosm_host_surface_count(void)
{
   return atomic_load_explicit(&open_surfaces, memory_order_relaxed);
}
