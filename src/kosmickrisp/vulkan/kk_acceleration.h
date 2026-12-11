/* SPDX-License-Identifier: MIT */
#ifndef KK_ACCELERATION_H
#define KK_ACCELERATION_H
#include "kosmickrisp/bridge/mtl_types.h"
#include "vulkan/vulkan.h"
#include <stdbool.h>

bool kk_has_ray_query(mtl_device *device);
uint64_t kk_as_resource_id(VkAccelerationStructureKHR handle);
#endif
