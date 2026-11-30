/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * mtl_compiler.h: KosmicKrisp hands Metal's shading language to Metal's
 * compiler, which a guest does not have. That way in is replaced by a Metal
 * library that our compiler (src/air) makes from NIR, one function to a
 * library, as an object of kind 6. Until the driver uses src/air, a library
 * from source text has no code: its functions and pipelines are there as
 * handles, with no object on the host, and a command that names one is not
 * written. Pipelines are operation 14 and 11 as state objects, kind 7.
 */

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/mtl_compiler.h"

#include "pvg_private.h"

#include "util/u_atomic.h"
#include "util/u_math.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

struct pvg_compiler {
   struct pvg_object base;
   struct pvg_device *dev;
};

/* A library is its file's bytes in a buffer object of its own, a page or
 * more. An object of kind 6 names that memory by its place in the task, so
 * the library has no object of kind 1, takes no object number and is in no
 * submit's list or useResource: the helper reads the bytes when it makes
 * the function and its pipelines, and no shader reaches them. */
#define PVG_LIB_CHUNK_BYTES (4u << 20)
#define PVG_LIB_ALIGN       256u

struct pvg_lib_chunk {
   uint32_t handle;
   void *cpu;
   uint64_t size;
   uint64_t used;
};

struct pvg_library {
   struct pvg_object base;
   struct pvg_device *dev;
   uint32_t handle; /* 0 for a library of source text */
   void *cpu;
   uint64_t offset;
   uint64_t size, bytes;
   bool pooled;
   int dumped; /* its number under KK_PVG_DUMP, or -1 */
};

void
pvg_compiler_destroy_pools(struct pvg_device *dev)
{
   simple_mtx_lock(&dev->lib_lock);
   util_dynarray_foreach(&dev->lib_chunks, struct pvg_lib_chunk, c) {
      if (c->handle) {
         pvg_platform_bo_destroy(dev->plat, c->handle, c->cpu, c->size, false);
         p_atomic_add(&dev->allocated, -(int64_t)c->size);
      }
   }
   util_dynarray_fini(&dev->lib_chunks);
   simple_mtx_unlock(&dev->lib_lock);
}

struct pvg_function_object {
   struct pvg_function f;
   struct pvg_library *library;
};

struct pvg_render_pipeline_descriptor {
   struct pvg_object base;
   struct pvg_function *vertex, *fragment;
   struct pvg_wire_render_pipeline wire;
};

static void
compiler_destroy(struct pvg_object *object)
{
   mtl_release(((struct pvg_compiler *)object)->dev);
}

mtl_compiler *
mtl_new_compiler(mtl_device *device)
{
   /* Falls away: there is nothing to make on the host. */
   struct pvg_compiler *compiler =
      pvg_object_new(sizeof(*compiler), PVG_TYPE_COMPILER, compiler_destroy);
   if (compiler)
      compiler->dev = mtl_retain(device);
   return compiler;
}

mtl_library *
mtl_new_library(mtl_compiler *compiler, const char *src,
                enum mtl_language_version msl_version,
                enum mtl_math_mode math_mode,
                enum mtl_math_floating_point_functions math_fp_fns)
{
   /* Replaced by src/air. Until then a library of source text has no code. */
   pvg_warn_once("Metal's shading language is not compiled in the guest; "
                 "shaders have no code until the driver uses src/air");
   struct pvg_library *library =
      pvg_object_new(sizeof(*library), PVG_TYPE_LIBRARY, NULL);
   if (library)
      library->dev = ((struct pvg_compiler *)compiler)->dev;
   return library;
}

static void
library_destroy(struct pvg_object *object)
{
   struct pvg_library *library = (struct pvg_library *)object;
   if (library->handle && !library->pooled) {
      pvg_platform_bo_destroy(library->dev->plat, library->handle,
                              library->cpu, library->bytes, false);
      p_atomic_add(&library->dev->allocated, -(int64_t)library->bytes);
   }
}

mtl_library *
mtl_new_library_with_data(mtl_compiler *compiler, const void *data,
                          size_t size)
{
   struct pvg_device *dev = ((struct pvg_compiler *)compiler)->dev;
   struct pvg_library *library =
      pvg_object_new(sizeof(*library), PVG_TYPE_LIBRARY, library_destroy);
   if (library == NULL)
      return NULL;
   library->dev = dev;
   library->size = size;

   uint64_t aligned = align64(MAX2(size, 1), PVG_LIB_ALIGN);
   if (aligned <= PVG_LIB_CHUNK_BYTES / 2) {
      simple_mtx_lock(&dev->lib_lock);
      struct pvg_lib_chunk *chunk = NULL;
      util_dynarray_foreach(&dev->lib_chunks, struct pvg_lib_chunk, c) {
         if (c->used + aligned <= c->size) {
            chunk = c;
            break;
         }
      }
      if (chunk == NULL) {
         struct pvg_bo_info bo = {0};
         int ret = pvg_platform_bo_create(dev->plat, PVG_LIB_CHUNK_BYTES, &bo);
         if (ret || bo.cpu == NULL) {
            simple_mtx_unlock(&dev->lib_lock);
            pvg_log("a library pool of %u bytes: %s\n", PVG_LIB_CHUNK_BYTES,
                    strerror(ret ? -ret : ENOMEM));
            if (bo.handle)
               pvg_platform_bo_destroy(dev->plat, bo.handle, bo.cpu, bo.size,
                                       false);
            mtl_release(library);
            return NULL;
         }
         p_atomic_add(&dev->allocated, bo.size);
         util_dynarray_append(&dev->lib_chunks, ((struct pvg_lib_chunk){
                                                   .handle = bo.handle,
                                                   .cpu = bo.cpu,
                                                   .size = bo.size,
                                                   .used = 0,
                                                }));
         chunk = util_dynarray_element(
            &dev->lib_chunks, struct pvg_lib_chunk,
            util_dynarray_num_elements(&dev->lib_chunks,
                                       struct pvg_lib_chunk) -
               1);
      }
      library->handle = chunk->handle;
      library->offset = chunk->used;
      library->bytes = aligned;
      library->cpu = (uint8_t *)chunk->cpu + chunk->used;
      library->pooled = true;
      chunk->used += aligned;
      simple_mtx_unlock(&dev->lib_lock);
   } else {
      struct pvg_bo_info bo = {0};
      int ret =
         pvg_platform_bo_create(dev->plat, align64(size, PVG_WIRE_PAGE), &bo);
      if (ret || bo.cpu == NULL) {
         pvg_log("a library's buffer object of %zu bytes: %s\n", size,
                 strerror(ret ? -ret : ENOMEM));
         if (bo.handle)
            pvg_platform_bo_destroy(dev->plat, bo.handle, bo.cpu, bo.size,
                                    false);
         mtl_release(library);
         return NULL;
      }
      library->handle = bo.handle;
      library->bytes = bo.size;
      p_atomic_add(&dev->allocated, bo.size);
      library->cpu = bo.cpu;
   }
   if (size)
      memcpy(library->cpu, data, size);

   /* KK_PVG_DUMP=FOLDER keeps each library as FOLDER/library-N.metallib,
    * for holding it against Metal on the Mac. */
   const char *dump = getenv("KK_PVG_DUMP");
   library->dumped = -1;
   if (dump) {
      static unsigned count;
      char path[512];
      library->dumped = count;
      snprintf(path, sizeof(path), "%s/library-%u.metallib", dump, count++);
      FILE *file = fopen(path, "wb");
      if (file) {
         fwrite(data, 1, size, file);
         fclose(file);
      }
      pvg_log("library %s: %zu bytes\n", path, size);
   }
   return library;
}

static void
function_destroy(struct pvg_object *object)
{
   struct pvg_function_object *function = (struct pvg_function_object *)object;
   pvg_device_destroy_object(function->f.dev, function->f.id);
   mtl_release(function->library);
}

/* An object of kind 6: the library's memory, and the serializer's operation
 * 15 behind the head the kernel writes. One function to a library, so the
 * entry point's name is the library's business. */
mtl_function_descriptor *
mtl_new_library_function_descriptor(mtl_library *library,
                                    const char *entry_point)
{
   struct pvg_library *l = library;
   struct pvg_device *dev = l->dev;
   struct pvg_function_object *function =
      pvg_object_new(sizeof(*function), PVG_TYPE_FUNCTION, NULL);
   if (function == NULL)
      return NULL;
   function->f.dev = dev;
   if (l->handle == 0)
      return function; /* id 0: no code */

   uint8_t description[64];
   uint32_t id = pvg_device_new_id(dev);
   size_t length = id ? pvg_wire_function(description, sizeof(description), id,
                                          0, l->size)
                      : 0;
   if (length <= PVG_WIRE_HEAD_FUNCTION) {
      pvg_device_free_id(dev, id);
      return function;
   }
   int ret = pvg_platform_object_create(
      dev->plat, id, PVG_OBJECT_FUNCTION, l->handle, 0, l->offset, l->size,
      description + PVG_WIRE_HEAD_FUNCTION,
      (uint32_t)(length - PVG_WIRE_HEAD_FUNCTION));
   if (ret) {
      pvg_log("object %u of kind 6: %s\n", id, strerror(-ret));
      pvg_device_free_id(dev, id);
      return function;
   }
   function->f.id = id;
   function->library = mtl_retain(l);
   function->f.base.destroy = function_destroy;
   pvg_log("function %u: a library of %llu bytes, library-%d\n", id,
           (unsigned long long)l->size, l->dumped);
   return function;
}

static void
pipeline_destroy(struct pvg_object *object)
{
   struct pvg_pipeline *pipeline = (struct pvg_pipeline *)object;
   pvg_device_destroy_object(pipeline->dev, pipeline->id);
   mtl_release(pipeline->functions[0]);
   mtl_release(pipeline->functions[1]);
}

static struct pvg_pipeline *
new_pipeline(struct pvg_device *dev, uint32_t id, const void *operation,
             size_t length, struct pvg_function *first,
             struct pvg_function *second)
{
   struct pvg_pipeline *pipeline =
      pvg_object_new(sizeof(*pipeline), PVG_TYPE_PIPELINE, NULL);
   if (pipeline == NULL)
      return NULL;
   pipeline->dev = dev;
   if (id && length && pvg_device_new_state(dev, operation, length) == id) {
      pipeline->id = id;
      pipeline->functions[0] = mtl_retain(first);
      pipeline->functions[1] = mtl_retain(second);
      pipeline->base.destroy = pipeline_destroy;
   } else {
      pvg_device_free_id(dev, id);
   }
   return pipeline;
}

/* Compute pipeline */
mtl_compute_pipeline_state *
mtl_new_compute_pipeline_state(mtl_compiler *compiler,
                               mtl_function_descriptor *function,
                               uint64_t max_total_threads_per_threadgroup)
{
   struct pvg_device *dev = ((struct pvg_compiler *)compiler)->dev;
   struct pvg_function *f = function;
   uint8_t operation[64];
   uint32_t id = 0;
   size_t length = 0;

   /* A function with no code gives a pipeline with no object. */
   if (f && f->id) {
      id = pvg_device_new_id(dev);
      if (id)
         length = pvg_wire_compute_pipeline(operation, sizeof(operation), id,
                                            f->id);
   }
   return new_pipeline(dev, id, operation, length, f, NULL);
}

static void
render_pipeline_descriptor_destroy(struct pvg_object *object)
{
   struct pvg_render_pipeline_descriptor *desc =
      (struct pvg_render_pipeline_descriptor *)object;
   mtl_release(desc->vertex);
   mtl_release(desc->fragment);
}

/* Render pipeline descriptor: the descriptor's keyed list. */
mtl_render_pipeline_descriptor *
mtl_new_render_pipeline_descriptor(void)
{
   struct pvg_render_pipeline_descriptor *desc =
      pvg_object_new(sizeof(*desc), PVG_TYPE_RENDER_PIPELINE_DESCRIPTOR,
                     render_pipeline_descriptor_destroy);
   if (desc)
      pvg_wire_render_pipeline_init(&desc->wire);
   return desc;
}

void
mtl_render_pipeline_descriptor_set_vertex_shader(
   mtl_render_pipeline_descriptor *descriptor, mtl_function_descriptor *shader)
{
   struct pvg_render_pipeline_descriptor *desc = descriptor;
   mtl_release(desc->vertex);
   desc->vertex = mtl_retain(shader);
}

void
mtl_render_pipeline_descriptor_set_fragment_shader(
   mtl_render_pipeline_descriptor *descriptor, mtl_function_descriptor *shader)
{
   struct pvg_render_pipeline_descriptor *desc = descriptor;
   mtl_release(desc->fragment);
   desc->fragment = mtl_retain(shader);
}

void
mtl_render_pipeline_descriptor_set_input_primitive_topology(
   mtl_render_pipeline_descriptor *descriptor,
   enum mtl_primitive_topology_class topology_class)
{
   /* Key 11 of the descriptor. Metal refuses a pipeline whose vertex
    * function writes the render target's slice without it (N's finding,
    * G10); held against the helper by tools/pvg-wire's scene topology. */
   ((struct pvg_render_pipeline_descriptor *)descriptor)->wire.topology =
      topology_class;
}

void
mtl_render_pipeline_descriptor_set_color_attachment_format(
   mtl_render_pipeline_descriptor *descriptor, uint8_t index,
   enum mtl_pixel_format format)
{
   struct pvg_render_pipeline_descriptor *desc = descriptor;
   if (index < PVG_WIRE_MOST_COLOURS)
      desc->wire.colours[index].format = format;
}

/* Keys 2 to 8 of a colour attachment in the library: blending on and its
 * factors and operations, as the scene `blend` of tools/pvg-wire/test sent
 * them to the helper. The write mask stays all four channels, its default. */
void
mtl_render_pipeline_descriptor_set_color_attachment_blend(
   mtl_render_pipeline_descriptor *descriptor, uint8_t index,
   uint32_t source_rgb, uint32_t destination_rgb, uint32_t rgb_operation,
   uint32_t source_alpha, uint32_t destination_alpha, uint32_t alpha_operation)
{
   struct pvg_render_pipeline_descriptor *desc = descriptor;
   if (index >= PVG_WIRE_MOST_COLOURS)
      return;
   struct pvg_wire_colour *colour = &desc->wire.colours[index];
   colour->blending = true;
   colour->source_rgb = source_rgb;
   colour->destination_rgb = destination_rgb;
   colour->rgb_operation = rgb_operation;
   colour->source_alpha = source_alpha;
   colour->destination_alpha = destination_alpha;
   colour->alpha_operation = alpha_operation;
}

/* Keys of the descriptor in the library: what the pass attaches for depth
 * and stencil, as the cube's pipeline names its depth. */
void
mtl_render_pipeline_descriptor_set_depth_attachment_format(
   mtl_render_pipeline_descriptor *descriptor, enum mtl_pixel_format format)
{
   /* Depth32Float_Stencil8 is two textures here (mtl_heap.c). */
   if (format == MTL_PIXEL_FORMAT_Z32_FLOAT_S8X24_UINT)
      format = MTL_PIXEL_FORMAT_Z32_FLOAT;
   ((struct pvg_render_pipeline_descriptor *)descriptor)->wire.depth_format =
      format;
}

void
mtl_render_pipeline_descriptor_set_stencil_attachment_format(
   mtl_render_pipeline_descriptor *descriptor, enum mtl_pixel_format format)
{
   /* Depth32Float_Stencil8 is two textures here (mtl_heap.c). */
   if (format == MTL_PIXEL_FORMAT_Z32_FLOAT_S8X24_UINT)
      format = MTL_PIXEL_FORMAT_S8_UINT;
   ((struct pvg_render_pipeline_descriptor *)descriptor)->wire.stencil_format =
      format;
}

void
mtl_render_pipeline_descriptor_set_raster_sample_count(
   mtl_render_pipeline_descriptor *descriptor, uint32_t sample_count)
{
   /* Key 4 of the descriptor; mtl_device_supports_sample_count says which. */
   ((struct pvg_render_pipeline_descriptor *)descriptor)->wire.samples =
      sample_count;
}

void
mtl_render_pipeline_descriptor_set_rasterization_enabled(
   mtl_render_pipeline_descriptor *descriptor, bool enabled)
{
   if (!enabled)
      pvg_warn_once("a pipeline with no rasterization is not written yet");
}

void
mtl_render_pipeline_descriptor_set_max_vertex_amplification_count(
   mtl_render_pipeline_descriptor *descriptor, uint32_t count)
{
   /* No counterpart for amplification; multiview is not offered. */
}

/* Render pipeline */
mtl_render_pipeline_state *
mtl_new_render_pipeline(mtl_compiler *compiler,
                        mtl_render_pass_descriptor *descriptor)
{
   struct pvg_device *dev = ((struct pvg_compiler *)compiler)->dev;
   struct pvg_render_pipeline_descriptor *desc = descriptor;
   uint8_t operation[1024];
   uint32_t id = 0;
   size_t length = 0;

   if (desc->vertex && desc->vertex->id &&
       (!desc->fragment || desc->fragment->id)) {
      desc->wire.vertex_function = desc->vertex->id;
      desc->wire.fragment_function = desc->fragment ? desc->fragment->id : 0;
      id = pvg_device_new_id(dev);
      if (id)
         length = pvg_wire_render_pipeline(operation, sizeof(operation), id,
                                           &desc->wire);
      if (pvg_debug) {
         pvg_log("render pipeline %u: functions %u and %u, depth %u, stencil "
                 "%u, colours",
                 id, desc->wire.vertex_function, desc->wire.fragment_function,
                 desc->wire.depth_format, desc->wire.stencil_format);
         for (unsigned i = 0; i < PVG_WIRE_MOST_COLOURS; i++) {
            const struct pvg_wire_colour *c = &desc->wire.colours[i];
            if (c->format)
               fprintf(stderr, " %u:%u/%u", i, c->format, c->write_mask);
         }
         fprintf(stderr, "\n");
      }
   }
   return new_pipeline(dev, id, operation, length, desc->vertex,
                       desc->fragment);
}
