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

#include <stdlib.h>
#include <string.h>

struct pvg_compiler {
   struct pvg_object base;
   struct pvg_device *dev;
};

struct pvg_library {
   struct pvg_object base;
   struct pvg_device *dev;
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

mtl_function_descriptor *
mtl_new_library_function_descriptor(mtl_library *library,
                                    const char *entry_point)
{
   struct pvg_function *function =
      pvg_object_new(sizeof(*function), PVG_TYPE_FUNCTION, NULL);
   if (function)
      function->dev = ((struct pvg_library *)library)->dev;
   /* id 0: no object of kind 6 behind it. */
   return function;
}

static void
pipeline_destroy(struct pvg_object *object)
{
   struct pvg_pipeline *pipeline = (struct pvg_pipeline *)object;
   pvg_device_destroy_object(pipeline->dev, pipeline->id);
}

static struct pvg_pipeline *
new_pipeline(struct pvg_device *dev, uint32_t id, const void *operation,
             size_t length)
{
   struct pvg_pipeline *pipeline =
      pvg_object_new(sizeof(*pipeline), PVG_TYPE_PIPELINE, NULL);
   if (pipeline == NULL)
      return NULL;
   pipeline->dev = dev;
   if (id && length && pvg_device_new_state(dev, operation, length) == id) {
      pipeline->id = id;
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
   return new_pipeline(dev, id, operation, length);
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
   /* Key 26 is in the notes and not in the library. Metal does without it
    * for everything but layered rendering. */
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

void
mtl_render_pipeline_descriptor_set_raster_sample_count(
   mtl_render_pipeline_descriptor *descriptor, uint32_t sample_count)
{
   /* One sample is all the device offers here. */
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
   }
   return new_pipeline(dev, id, operation, length);
}
