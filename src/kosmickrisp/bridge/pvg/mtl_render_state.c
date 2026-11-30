/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * mtl_render_state.h: a render pass descriptor is the fields of render
 * command 26, which the render encoder writes when it begins. A depth and
 * stencil state is the serializer's operation 4 as a state object.
 */

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/mtl_render_state.h"
#include "kosmickrisp/bridge/vk_to_mtl_map.h"

#include "vulkan/vulkan_core.h"

#include "pvg_private.h"
#include "pvg_render.h"

#include "util/u_atomic.h"

#include <stdlib.h>
#include <string.h>

static void
pass_destroy(struct pvg_object *object)
{
   struct pvg_render_pass *pass = (struct pvg_render_pass *)object;
   for (unsigned i = 0; i < PVG_PASS_ATTACHMENTS; i++) {
      mtl_release(pass->attachments[i].texture);
      mtl_release(pass->attachments[i].resolve);
   }
   mtl_release(pass->visibility);
}

mtl_render_pass_descriptor *
mtl_new_render_pass_descriptor(void)
{
   struct pvg_render_pass *pass = pvg_object_new(
      sizeof(*pass), PVG_TYPE_RENDER_PASS_DESCRIPTOR, pass_destroy);
   if (pass == NULL)
      return NULL;
   struct pvg_wire_pass wire;
   pvg_wire_pass_init(&wire);
   for (unsigned i = 0; i < PVG_WIRE_MOST_COLOURS; i++)
      pass->attachments[PVG_PASS_COLOUR + i].wire = wire.colours[i];
   pass->attachments[PVG_PASS_DEPTH].wire = wire.depth;
   pass->attachments[PVG_PASS_STENCIL].wire = wire.stencil;
   pass->array_length = wire.array_length;
   pass->width = wire.width;
   pass->height = wire.height;
   return pass;
}

mtl_render_pass_attachment_descriptor *
mtl_render_pass_descriptor_get_color_attachment(
   mtl_render_pass_descriptor *descriptor, uint32_t index)
{
   struct pvg_render_pass *pass = descriptor;
   if (index >= PVG_WIRE_MOST_COLOURS)
      return NULL;
   return &pass->attachments[PVG_PASS_COLOUR + index];
}

mtl_render_pass_attachment_descriptor *
mtl_render_pass_descriptor_get_depth_attachment(
   mtl_render_pass_descriptor *descriptor)
{
   return &((struct pvg_render_pass *)descriptor)->attachments[PVG_PASS_DEPTH];
}

mtl_render_pass_attachment_descriptor *
mtl_render_pass_descriptor_get_stencil_attachment(
   mtl_render_pass_descriptor *descriptor)
{
   return &((struct pvg_render_pass *)descriptor)
              ->attachments[PVG_PASS_STENCIL];
}

void
mtl_render_pass_attachment_descriptor_set_texture(
   mtl_render_pass_attachment_descriptor *descriptor, mtl_texture *texture)
{
   struct pvg_pass_attachment *a = descriptor;
   /* A view that waited for its number has it before a pass names it. */
   pvg_view_need(texture);
   mtl_release(a->texture);
   a->texture = mtl_retain(texture);
}

void
mtl_render_pass_attachment_descriptor_set_level(
   mtl_render_pass_attachment_descriptor *descriptor, uint32_t level)
{
   ((struct pvg_pass_attachment *)descriptor)->wire.level = level;
}

void
mtl_render_pass_attachment_descriptor_set_slice(
   mtl_render_pass_attachment_descriptor *descriptor, uint32_t slice)
{
   ((struct pvg_pass_attachment *)descriptor)->wire.slice = slice;
}

void
mtl_render_pass_attachment_descriptor_set_load_action(
   mtl_render_pass_attachment_descriptor *descriptor,
   enum mtl_load_action action)
{
   ((struct pvg_pass_attachment *)descriptor)->wire.load = action;
}

void
mtl_render_pass_attachment_descriptor_set_store_action(
   mtl_render_pass_attachment_descriptor *descriptor,
   enum mtl_store_action action)
{
   ((struct pvg_pass_attachment *)descriptor)->wire.store = action;
}

void
mtl_render_pass_attachment_descriptor_set_clear_color(
   mtl_render_pass_attachment_descriptor *descriptor,
   struct mtl_clear_color clear_color)
{
   struct pvg_pass_attachment *a = descriptor;
   for (unsigned i = 0; i < 4; i++)
      a->wire.clear[i] = clear_color.channel[i];
}

void
mtl_render_pass_attachment_descriptor_set_clear_depth(
   mtl_render_pass_attachment_descriptor *descriptor, double depth)
{
   ((struct pvg_pass_attachment *)descriptor)->wire.clear_depth = depth;
}

void
mtl_render_pass_attachment_descriptor_set_clear_stencil(
   mtl_render_pass_attachment_descriptor *descriptor, uint32_t stencil)
{
   ((struct pvg_pass_attachment *)descriptor)->wire.clear_stencil = stencil;
}

void
mtl_render_pass_attachment_descriptor_set_depth_resolve_filter(
   mtl_render_pass_attachment_descriptor *descriptor,
   enum mtl_depth_resolve_filter filter)
{
   ((struct pvg_pass_attachment *)descriptor)->wire.resolve_filter = filter;
}

void
mtl_render_pass_attachment_descriptor_set_stencil_resolve_filter(
   mtl_render_pass_attachment_descriptor *descriptor,
   enum mtl_stencil_resolve_filter filter)
{
   ((struct pvg_pass_attachment *)descriptor)->wire.resolve_filter = filter;
}

void
mtl_render_pass_attachment_descriptor_set_resolve_texture(
   mtl_render_pass_attachment_descriptor *descriptor,
   mtl_texture *resolve_texture)
{
   struct pvg_pass_attachment *a = descriptor;
   pvg_view_need(resolve_texture);
   mtl_release(a->resolve);
   a->resolve = mtl_retain(resolve_texture);
}

void
mtl_render_pass_attachment_descriptor_set_resolve_level(
   mtl_render_pass_attachment_descriptor *descriptor, uint32_t resolve_level)
{
   ((struct pvg_pass_attachment *)descriptor)->wire.resolve_level =
      resolve_level;
}

void
mtl_render_pass_attachment_descriptor_set_resolve_slice(
   mtl_render_pass_attachment_descriptor *descriptor, uint32_t resolve_slice)
{
   ((struct pvg_pass_attachment *)descriptor)->wire.resolve_slice =
      resolve_slice;
}

void
mtl_render_pass_attachment_descriptor_set_resolve_depth_plane(
   mtl_render_pass_attachment_descriptor *descriptor,
   uint32_t resolve_depth_plane)
{
   ((struct pvg_pass_attachment *)descriptor)->wire.resolve_depth_plane =
      resolve_depth_plane;
}

void
mtl_render_pass_descriptor_set_render_target_array_length(
   mtl_render_pass_descriptor *descriptor, uint32_t length)
{
   ((struct pvg_render_pass *)descriptor)->array_length = length;
}

void
mtl_render_pass_descriptor_set_render_target_width(
   mtl_render_pass_descriptor *descriptor, uint32_t width)
{
   ((struct pvg_render_pass *)descriptor)->width = width;
}

void
mtl_render_pass_descriptor_set_render_target_height(
   mtl_render_pass_descriptor *descriptor, uint32_t height)
{
   ((struct pvg_render_pass *)descriptor)->height = height;
}

void
mtl_render_pass_descriptor_set_default_raster_sample_count(
   mtl_render_pass_descriptor *descriptor, uint32_t sample_count)
{
   /* No field found. Only one sample is offered. */
}

void
mtl_render_pass_descriptor_set_sample_positions(
   mtl_render_pass_descriptor *descriptor,
   const struct mtl_sample_position *positions, uint32_t count)
{
   /* No counterpart. */
}

void
mtl_render_pass_descriptor_set_visibility_buffer(
   mtl_render_pass_descriptor *descriptor, mtl_buffer *visibility_buffer)
{
   struct pvg_render_pass *pass = descriptor;
   mtl_release(pass->visibility);
   pass->visibility = mtl_retain(visibility_buffer);
}

/* Stencil descriptor. Vulkan's stencil operations are numbered as Metal's. */

struct pvg_stencil_descriptor {
   struct pvg_object base;
   struct pvg_wire_stencil wire;
};

mtl_stencil_descriptor *
mtl_new_stencil_descriptor(void)
{
   struct pvg_stencil_descriptor *desc =
      pvg_object_new(sizeof(*desc), PVG_TYPE_STENCIL_DESCRIPTOR, NULL);
   if (desc == NULL)
      return NULL;
   struct pvg_wire_depth_stencil defaults;
   pvg_wire_depth_stencil_init(&defaults);
   desc->wire = defaults.front;
   return desc;
}

void
mtl_stencil_descriptor_set_stencil_failure_operation(
   mtl_stencil_descriptor *descriptor, enum VkStencilOp op)
{
   ((struct pvg_stencil_descriptor *)descriptor)->wire.stencil_fail = op;
}

void
mtl_stencil_descriptor_set_depth_failure_operation(
   mtl_stencil_descriptor *descriptor, enum VkStencilOp op)
{
   ((struct pvg_stencil_descriptor *)descriptor)->wire.depth_fail = op;
}

void
mtl_stencil_descriptor_set_depth_stencil_pass_operation(
   mtl_stencil_descriptor *descriptor, enum VkStencilOp op)
{
   ((struct pvg_stencil_descriptor *)descriptor)->wire.pass = op;
}

void
mtl_stencil_descriptor_set_stencil_compare_function(
   mtl_stencil_descriptor *descriptor, enum VkCompareOp op)
{
   ((struct pvg_stencil_descriptor *)descriptor)->wire.compare =
      vk_compare_op_to_mtl_compare_function(op);
}

void
mtl_stencil_descriptor_set_read_mask(mtl_stencil_descriptor *descriptor,
                                     uint32_t mask)
{
   ((struct pvg_stencil_descriptor *)descriptor)->wire.read_mask = mask;
}

void
mtl_stencil_descriptor_set_write_mask(mtl_stencil_descriptor *descriptor,
                                      uint32_t mask)
{
   ((struct pvg_stencil_descriptor *)descriptor)->wire.write_mask = mask;
}

/* Depth stencil descriptor */

struct pvg_depth_stencil_descriptor {
   struct pvg_object base;
   struct pvg_wire_depth_stencil wire;
};

mtl_depth_stencil_descriptor *
mtl_new_depth_stencil_descriptor(void)
{
   struct pvg_depth_stencil_descriptor *desc =
      pvg_object_new(sizeof(*desc), PVG_TYPE_DEPTH_STENCIL_DESCRIPTOR, NULL);
   if (desc == NULL)
      return NULL;
   pvg_wire_depth_stencil_init(&desc->wire);
   return desc;
}

void
mtl_depth_stencil_descriptor_set_depth_compare_function(
   mtl_depth_stencil_descriptor *descriptor, enum VkCompareOp op)
{
   ((struct pvg_depth_stencil_descriptor *)descriptor)->wire.compare =
      vk_compare_op_to_mtl_compare_function(op);
}

void
mtl_depth_stencil_descriptor_set_depth_write_enabled(
   mtl_depth_stencil_descriptor *descriptor, bool enable_write)
{
   ((struct pvg_depth_stencil_descriptor *)descriptor)->wire.write =
      enable_write;
}

void
mtl_depth_stencil_descriptor_set_back_face_stencil(
   mtl_depth_stencil_descriptor *descriptor,
   mtl_stencil_descriptor *stencil_descriptor)
{
   struct pvg_depth_stencil_descriptor *desc = descriptor;
   desc->wire.has_back = stencil_descriptor != NULL;
   if (stencil_descriptor)
      desc->wire.back =
         ((struct pvg_stencil_descriptor *)stencil_descriptor)->wire;
}

void
mtl_depth_stencil_descriptor_set_front_face_stencil(
   mtl_depth_stencil_descriptor *descriptor,
   mtl_stencil_descriptor *stencil_descriptor)
{
   struct pvg_depth_stencil_descriptor *desc = descriptor;
   desc->wire.has_front = stencil_descriptor != NULL;
   if (stencil_descriptor)
      desc->wire.front =
         ((struct pvg_stencil_descriptor *)stencil_descriptor)->wire;
}

static void
depth_stencil_destroy(struct pvg_object *object)
{
   struct pvg_depth_stencil *state = (struct pvg_depth_stencil *)object;
   pvg_device_destroy_object(state->dev, state->id);
}

mtl_depth_stencil_state *
mtl_new_depth_stencil_state(mtl_device *device,
                            mtl_depth_stencil_descriptor *descriptor)
{
   struct pvg_device *dev = device;
   struct pvg_depth_stencil_descriptor *desc = descriptor;
   uint8_t operation[128];

   struct pvg_depth_stencil *unused[PVG_KEPT_DEPTH_STENCILS];
   uint32_t unused_count = 0;
   simple_mtx_lock(&dev->lock);
   util_dynarray_foreach(&dev->depth_stencils, struct pvg_depth_stencil *, s) {
      if (!memcmp(&(*s)->wire, &desc->wire, sizeof(desc->wire))) {
         struct pvg_depth_stencil *found = mtl_retain(*s);
         simple_mtx_unlock(&dev->lock);
         return found;
      }
   }
   /* A device that lives long, as the conformance tests' does, makes more
    * states than a task has object numbers: past PVG_KEPT_DEPTH_STENCILS
    * the states no one else holds are let go. Only this function hands
    * out a kept state, under the lock, so one held by the list alone stays
    * so. */
   uint32_t kept =
      util_dynarray_num_elements(&dev->depth_stencils, struct pvg_depth_stencil *);
   if (kept >= PVG_KEPT_DEPTH_STENCILS) {
      struct pvg_depth_stencil **all = dev->depth_stencils.data;
      uint32_t n = 0;
      for (uint32_t i = 0; i < kept; i++) {
         if (p_atomic_read(&all[i]->base.refs) == 1 &&
             unused_count < ARRAY_SIZE(unused))
            unused[unused_count++] = all[i];
         else
            all[n++] = all[i];
      }
      dev->depth_stencils.size = n * sizeof(*all);
   }
   simple_mtx_unlock(&dev->lock);
   for (uint32_t i = 0; i < unused_count; i++)
      mtl_release(unused[i]);

   struct pvg_depth_stencil *state =
      pvg_object_new(sizeof(*state), PVG_TYPE_DEPTH_STENCIL, NULL);
   if (state == NULL)
      return NULL;
   state->dev = dev;
   uint32_t id = pvg_device_new_id(dev, PVG_ID_DEPTH_STENCIL);
   size_t length = id ? pvg_wire_depth_stencil(operation, sizeof(operation),
                                               id, &desc->wire)
                      : 0;
   if (length == 0 || pvg_device_new_state(dev, operation, length) != id) {
      pvg_device_free_id(dev, id);
      free(state);
      return NULL;
   }
   state->id = id;
   state->wire = desc->wire;
   state->base.destroy = depth_stencil_destroy;
   /* The device keeps one reference. */
   simple_mtx_lock(&dev->lock);
   util_dynarray_append(&dev->depth_stencils, mtl_retain(state));
   simple_mtx_unlock(&dev->lock);
   return state;
}
