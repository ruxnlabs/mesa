/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * mtl_sampler.h: a sampler is the serializer's operation 3 as a state
 * object, kind 7. Its resource id is the first word of its placement, there
 * once a command has named it.
 */

#include "kosmickrisp/bridge/mtl_bridge.h"
#include "kosmickrisp/bridge/mtl_sampler.h"

#include "pvg_private.h"

#include <stdlib.h>

struct pvg_sampler_descriptor {
   struct pvg_object base;
   struct pvg_wire_sampler wire;
};

mtl_sampler_descriptor *
mtl_new_sampler_descriptor(void)
{
   struct pvg_sampler_descriptor *desc = pvg_object_new(
      sizeof(*desc), PVG_TYPE_SAMPLER_DESCRIPTOR, NULL);
   if (desc == NULL)
      return NULL;
   pvg_wire_sampler_init(&desc->wire);
   /* As KosmicKrisp's own bridge sets them. */
   desc->wire.lod_average = false;
   desc->wire.argument_buffers = true;
   return desc;
}

void
mtl_sampler_descriptor_set_normalized_coordinates(
   mtl_sampler_descriptor *descriptor, bool normalized_coordinates)
{
   ((struct pvg_sampler_descriptor *)descriptor)->wire.normalized =
      normalized_coordinates;
}

void
mtl_sampler_descriptor_set_address_mode(
   mtl_sampler_descriptor *descriptor,
   enum mtl_sampler_address_mode address_mode_u,
   enum mtl_sampler_address_mode address_mode_v,
   enum mtl_sampler_address_mode address_mode_w)
{
   struct pvg_sampler_descriptor *desc = descriptor;
   desc->wire.address_s = address_mode_u;
   desc->wire.address_t = address_mode_v;
   desc->wire.address_r = address_mode_w;
}

void
mtl_sampler_descriptor_set_border_color(mtl_sampler_descriptor *descriptor,
                                        enum mtl_sampler_border_color color)
{
   ((struct pvg_sampler_descriptor *)descriptor)->wire.border_colour = color;
}

void
mtl_sampler_descriptor_set_filters(mtl_sampler_descriptor *descriptor,
                                   enum mtl_sampler_min_mag_filter min_filter,
                                   enum mtl_sampler_min_mag_filter mag_filter,
                                   enum mtl_sampler_mip_filter mip_filter)
{
   struct pvg_sampler_descriptor *desc = descriptor;
   desc->wire.min_filter = min_filter;
   desc->wire.mag_filter = mag_filter;
   desc->wire.mip_filter = mip_filter;
}

void
mtl_sampler_descriptor_set_lod_clamp(mtl_sampler_descriptor *descriptor,
                                     float min, float max)
{
   struct pvg_sampler_descriptor *desc = descriptor;
   desc->wire.lod_min = min;
   desc->wire.lod_max = max;
}

void
mtl_sampler_descriptor_set_max_anisotropy(mtl_sampler_descriptor *descriptor,
                                          uint64_t max)
{
   ((struct pvg_sampler_descriptor *)descriptor)->wire.max_anisotropy =
      max ? max : 1u;
}

void
mtl_sampler_descriptor_set_compare_function(mtl_sampler_descriptor *descriptor,
                                            enum mtl_compare_function function)
{
   ((struct pvg_sampler_descriptor *)descriptor)->wire.compare = function;
}

void
mtl_sampler_descriptor_set_lod_bias(mtl_sampler_descriptor *descriptor,
                                    float lod_bias)
{
   /* Operation 3 has no field for it that was found. */
   if (lod_bias != 0.0f)
      pvg_fault(NULL, PVG_E_sampler_lod_bias, PVG_NUMS(0),
                "a sampler's bias on the level of detail is not written");
}

void
mtl_sampler_descriptor_set_reduction_mode(mtl_sampler_descriptor *descriptor,
                                          enum mtl_sampler_reduction_mode mode)
{
   if (mode != MTL_SAMPLER_REDUCTION_MODE_WEIGHTED_AVERAGE)
      pvg_fault(NULL, PVG_E_sampler_reduction, PVG_NUMS(mode),
                "a sampler's reduction mode is not written");
}

static void
sampler_destroy(struct pvg_object *object)
{
   struct pvg_sampler *sampler = (struct pvg_sampler *)object;
   pvg_device_destroy_object(sampler->dev, sampler->id);
}

mtl_sampler *
mtl_new_sampler(mtl_device *device, mtl_sampler_descriptor *descriptor)
{
   struct pvg_device *dev = device;
   struct pvg_sampler_descriptor *desc = descriptor;
   uint8_t operation[64];

   struct pvg_sampler *sampler =
      pvg_object_new(sizeof(*sampler), PVG_TYPE_SAMPLER, NULL);
   if (sampler == NULL)
      return NULL;
   sampler->dev = dev;
   uint32_t id = pvg_device_new_id(dev, PVG_ID_SAMPLER);
   size_t length =
      id ? pvg_wire_sampler(operation, sizeof(operation), id, &desc->wire) : 0;
   if (length == 0 || pvg_device_new_state(dev, operation, length) != id) {
      pvg_device_free_id(dev, id);
      free(sampler);
      return NULL;
   }
   sampler->id = id;
   sampler->base.destroy = sampler_destroy;

   /* A new sampler is named once before its number is read. */
   uint64_t word = 0;
   if (pvg_device_place(dev, NULL, 0, &id, 1, NULL, 0, &word)) {
      /* Said by the placing. With no resource id it is no sampler. */
      mtl_release(sampler);
      return NULL;
   }
   sampler->resource_id = word;
   return sampler;
}

uint64_t
mtl_sampler_get_gpu_resource_id(mtl_sampler *sampler)
{
   /* No sampler, when it got no object number or was not placed. */
   if (sampler == NULL)
      return 0;
   return ((struct pvg_sampler *)sampler)->resource_id;
}
