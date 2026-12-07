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
#include "pvg_render.h"

#include "util/os_time.h"
#include "util/u_math.h"

#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

struct pvg_compiler {
   struct pvg_object base;
   struct pvg_device *dev;
};

/* A library is its file's bytes in a buffer object of its own, a page or
 * more. An object of kind 6 names that memory by its place in the task, so
 * the library has no object of kind 1, takes no object number and is in no
 * submit's list or useResource: the helper reads the bytes when it makes
 * the function and its pipelines, and no shader reaches them. */
struct pvg_library {
   struct pvg_object base;
   struct pvg_device *dev;
   uint32_t handle; /* 0 for a library of source text */
   void *cpu;
   uint64_t size, bytes;
   int dumped; /* its number under KK_PVG_DUMP, or -1 */
};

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
   pvg_fault(((struct pvg_compiler *)compiler)->dev, PVG_E_shading_language,
             PVG_NUMS(0),
             "Metal's shading language is not compiled in the guest; "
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
   if (library->cpu)
      munmap(library->cpu, library->bytes);
   if (library->handle) {
      struct drm_gem_close close_bo = {.handle = library->handle};
      pvg_ioctl(library->dev->fd, DRM_IOCTL_GEM_CLOSE, &close_bo);
      pvg_stats_bo(library->dev, -(int64_t)library->bytes);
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
   struct drm_pvg_bo_create bo = {.size = align64(size, PVG_WIRE_PAGE)};
   int ret = pvg_ioctl(dev->fd, DRM_IOCTL_PVG_BO_CREATE, &bo);
   if (ret) {
      pvg_log("a library's buffer object of %zu bytes: %s\n", size,
              strerror(-ret));
      pvg_count(dev, bo_refused, 1);
      pvg_scope_event(dev, PVG_E_bo_refused, PVG_NUMS(bo.size, -ret, 3));
      mtl_release(library);
      return NULL;
   }
   library->handle = bo.handle;
   library->bytes = bo.size;
   pvg_stats_bo(dev, bo.size);
   library->cpu =
      mmap(NULL, bo.size, PROT_READ | PROT_WRITE, MAP_SHARED, dev->fd, bo.offset);
   if (library->cpu == MAP_FAILED) {
      library->cpu = NULL;
      mtl_release(library);
      return NULL;
   }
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
   uint32_t id = pvg_device_new_id(dev, PVG_ID_FUNCTION);
   size_t length = id ? pvg_wire_function(description, sizeof(description), id,
                                          0, l->size)
                      : 0;
   if (length <= PVG_WIRE_HEAD_FUNCTION) {
      pvg_device_free_id(dev, id);
      return function;
   }
   struct drm_pvg_object_create create = {
      .id = id,
      .kind = PVG_OBJECT_FUNCTION,
      .handle = l->handle,
      .offset = 0,
      .size = l->size,
      .data = (uintptr_t)(description + PVG_WIRE_HEAD_FUNCTION),
      .data_size = length - PVG_WIRE_HEAD_FUNCTION,
   };
   int ret = pvg_ioctl(dev->fd, DRM_IOCTL_PVG_OBJECT_CREATE, &create);
   if (ret) {
      pvg_log("object %u of kind 6: %s\n", id, strerror(-ret));
      pvg_scope_event(dev, PVG_E_object_refused,
                      PVG_NUMS(id, PVG_OBJECT_FUNCTION, -ret));
      pvg_device_free_id(dev, id);
      return function;
   }
   function->f.id = id;
   pvg_count(dev, functions, 1);
   function->library = mtl_retain(l);
   function->f.base.destroy = function_destroy;
   pvg_log("function %u: a library of %llu bytes, library-%d\n", id,
           (unsigned long long)l->size, l->dumped);
   return function;
}

/*
 * Letting a pipeline's functions go. The notes have it that the host makes
 * a pipeline when a command first names it and refuses the draw ("Failed
 * to get function") when a function was deleted before that; of the time
 * after they say nothing. Metal itself needs no function once a pipeline
 * state is made. So, as a try behind KK_PVG_FUNCTIONS_GO=1: the command
 * buffer that first names a render pipeline keeps it, the commit says which
 * submit carried it, and the next command that names the pipeline once that
 * submit is done lets the two functions go, each an object number of the
 * task's. Not a compute pipeline: none was tried.
 */
void
pvg_pipeline_named(struct pvg_command_buffer *cmd, struct pvg_pipeline *p)
{
   struct pvg_device *dev = p->dev;
   if (!dev->functions_go || !p->render)
      return;
   int state = p_atomic_read(&p->state);
   if (state == PVG_PIPELINE_FRESH) {
      if (p_atomic_cmpxchg(&p->state, PVG_PIPELINE_FRESH,
                           PVG_PIPELINE_NAMED) == PVG_PIPELINE_FRESH)
         util_dynarray_append(&cmd->pipelines, mtl_retain(p));
   } else if (state == PVG_PIPELINE_SENT && p->sent <= dev->done) {
      if (p_atomic_cmpxchg(&p->state, PVG_PIPELINE_SENT,
                           PVG_PIPELINE_ALONE) == PVG_PIPELINE_SENT) {
         for (unsigned i = 0; i < 2; i++) {
            if (p->functions[i])
               pvg_count(dev, functions_let_go, 1);
            mtl_release(p->functions[i]);
            p->functions[i] = NULL;
         }
         pvg_log("pipeline %u: its functions are let go, submit %llu is "
                 "done\n",
                 p->id, (unsigned long long)p->sent);
      }
   }
}

void
pvg_command_buffer_pipelines_sent(struct pvg_command_buffer *cmd,
                                  uint64_t stamp)
{
   util_dynarray_foreach(&cmd->pipelines, struct pvg_pipeline *, p) {
      (*p)->sent = stamp;
      p_atomic_set(&(*p)->state,
                   stamp ? PVG_PIPELINE_SENT : PVG_PIPELINE_FRESH);
      mtl_release(*p);
   }
   util_dynarray_clear(&cmd->pipelines);
}

static void
pipeline_destroy(struct pvg_object *object)
{
   struct pvg_pipeline *pipeline = (struct pvg_pipeline *)object;
   pvg_device_destroy_object(pipeline->dev, pipeline->id);
   mtl_release(pipeline->functions[0]);
   mtl_release(pipeline->functions[1]);
}

/* `kind` is for the scope's record: 1 a render pipeline, 2 a compute one. */
static struct pvg_pipeline *
new_pipeline(struct pvg_device *dev, uint32_t id, const void *operation,
             size_t length, struct pvg_function *first,
             struct pvg_function *second, uint32_t kind)
{
   struct pvg_pipeline *pipeline =
      pvg_object_new(sizeof(*pipeline), PVG_TYPE_PIPELINE, NULL);
   if (pipeline == NULL)
      return NULL;
   pipeline->dev = dev;
   uint64_t start = os_time_get_nano();
   if (id && length && pvg_device_new_state(dev, operation, length) == id) {
      uint64_t taken = os_time_get_nano() - start;
      pipeline->id = id;
      pipeline->render = kind == 1;
      pipeline->functions[0] = mtl_retain(first);
      pipeline->functions[1] = mtl_retain(second);
      pipeline->base.destroy = pipeline_destroy;
      pvg_count(dev, pipelines, 1);
      pvg_count(dev, pipeline_ns, taken);
      pvg_scope_event(dev, PVG_E_pipeline, PVG_NUMS(id, taken, kind));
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
      id = pvg_device_new_id(dev, PVG_ID_PIPELINE);
      if (id)
         length = pvg_wire_compute_pipeline(operation, sizeof(operation), id,
                                            f->id);
   }
   return new_pipeline(dev, id, operation, length, f, NULL, 2);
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
      pvg_fault(NULL, PVG_E_no_rasterization, PVG_NUMS(0),
                "a pipeline with no rasterization is not written yet");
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
      /* A pipeline that has a fragment function and nothing to draw into
       * is for a pass with nothing attached, which draws into the device's
       * stand-in (pvg_device_stand_in): the pipeline names that format, as
       * Metal asks of a pipeline and its pass, and writes none of it. */
      bool draws_into = desc->wire.depth_format || desc->wire.stencil_format;
      for (unsigned i = 0; i < PVG_WIRE_MOST_COLOURS; i++)
         draws_into |= desc->wire.colours[i].format != 0;
      if (desc->fragment && !draws_into) {
         desc->wire.colours[0].format = PVG_STAND_IN_FORMAT;
         desc->wire.colours[0].write_mask = 0;
      }
      id = pvg_device_new_id(dev, PVG_ID_PIPELINE);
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
                       desc->fragment, 1);
}
