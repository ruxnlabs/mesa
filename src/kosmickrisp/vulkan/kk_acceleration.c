/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */
#include "kk_acceleration.h"
#include "kk_cmd_buffer.h"
#include "kk_device.h"
#include "kk_entrypoints.h"
#include "vk_acceleration_structure.h"
#include "kosmickrisp/bridge/remote/kosm_guest.h"
#include "kosmickrisp/bridge/remote/kosm_records.h"

struct kk_as {
   struct vk_acceleration_structure vk;
   struct kosm_named *host;
   uint64_t resource, token;
};

bool
kk_has_ray_query(mtl_device *device)
{
   struct kosm_device *dev = device;
   const char *enable = getenv("KK_KOSM_RAY_QUERY");
   return enable && !strcmp(enable, "1") &&
          (dev->caps->features & KOSM_FEATURE_RAY_QUERY);
}

static struct kk_as *
get_as(VkAccelerationStructureKHR handle)
{
   return (struct kk_as *)vk_acceleration_structure_from_handle(handle);
}

uint64_t
kk_as_resource_id(VkAccelerationStructureKHR handle)
{
   return handle ? get_as(handle)->resource : 0;
}

static void
release_value_slot(struct kosm_device *dev, uint32_t slot)
{
   pthread_mutex_lock(&dev->id_lock);
   util_dynarray_append(&dev->free_value_ids, slot);
   pthread_mutex_unlock(&dev->id_lock);
}

VKAPI_ATTR VkResult VKAPI_CALL
kk_CreateAccelerationStructureKHR(VkDevice device,
                                  const VkAccelerationStructureCreateInfoKHR *info,
                                  const VkAllocationCallbacks *allocator,
                                  VkAccelerationStructureKHR *out)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   VK_FROM_HANDLE(vk_buffer, buffer, info->buffer);
   if (!dev->vk.enabled_features.accelerationStructure || info->deviceAddress ||
       info->createFlags)
      return VK_ERROR_FEATURE_NOT_PRESENT;
   if (info->size > UINT32_MAX || !info->size)
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   struct kk_as *as = vk_object_zalloc(&dev->vk, allocator, sizeof(*as),
                                       VK_OBJECT_TYPE_ACCELERATION_STRUCTURE_KHR);
   if (!as)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   as->vk.buffer = buffer;
   as->vk.offset = info->offset;
   as->vk.size = info->size;
   struct kosm_device *bridge = dev->mtl_handle;
   uint32_t slot = kosm_new_id(bridge, true);
   uint32_t as_id = slot ? kosm_new_id(bridge, true) : 0;
   as->host = as_id ? kosm_as_new(bridge, as_id) : NULL;
   if (!as->host && as_id)
      release_value_slot(bridge, as_id);
   if (as->host) {
      struct kosm_create_as_storage r = {
         .hdr = KOSM_HDR(KOSM_OP_CREATE_AS, KOSM_WORDS(r), 0),
         .id = as->host->h.id,
         .serial = kosm_next_serial(bridge),
         .bytes = info->size,
         .token_slot = slot,
      };
      kosm_ring_write(bridge, &r, sizeof(r), true);
      as->resource = kosm_value_wait(bridge, r.id, r.serial);
      as->token = kosm_value_wait(bridge, slot, r.serial);
   }
   if (slot)
      release_value_slot(bridge, slot);
   if (!as->resource || !as->token) {
      mtl_release(as->host);
      vk_object_free(&dev->vk, allocator, as);
      return VK_ERROR_OUT_OF_DEVICE_MEMORY;
   }
   *out = vk_acceleration_structure_to_handle(&as->vk);
   return VK_SUCCESS;
}

VKAPI_ATTR VkDeviceAddress VKAPI_CALL
kk_GetAccelerationStructureDeviceAddressKHR(
    VkDevice device, const VkAccelerationStructureDeviceAddressInfoKHR *info)
{
   return vk_acceleration_structure_get_va(&get_as(info->accelerationStructure)->vk);
}

VKAPI_ATTR void VKAPI_CALL
kk_DestroyAccelerationStructureKHR(VkDevice device, VkAccelerationStructureKHR handle,
                                   const VkAllocationCallbacks *allocator)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   if (!handle)
      return;
   struct kk_as *as = get_as(handle);
   mtl_release(as->host);
   vk_object_free(&dev->vk, allocator, as);
}

static const VkAccelerationStructureGeometryKHR *
geometry(const VkAccelerationStructureBuildGeometryInfoKHR *info, uint32_t *shape)
{
   if (info->geometryCount != 1)
      return NULL;
   const VkAccelerationStructureGeometryKHR *g =
       info->pGeometries ? info->pGeometries : info->ppGeometries[0];
   switch (g->geometryType) {
   case VK_GEOMETRY_TYPE_TRIANGLES_KHR:
      if (g->geometry.triangles.vertexFormat != VK_FORMAT_R32G32B32_SFLOAT ||
          (g->geometry.triangles.indexType != VK_INDEX_TYPE_NONE_KHR &&
           g->geometry.triangles.indexType != VK_INDEX_TYPE_UINT16 &&
           g->geometry.triangles.indexType != VK_INDEX_TYPE_UINT32))
         return NULL;
      *shape = KOSM_AS_TRIANGLES;
      break;
   case VK_GEOMETRY_TYPE_INSTANCES_KHR:
      *shape = KOSM_AS_INSTANCES;
      break;
   case VK_GEOMETRY_TYPE_AABBS_KHR:
      *shape = KOSM_AS_BOXES;
      break;
   default:
      return NULL;
   }
   return g;
}

static uint32_t
input_bytes(uint32_t count, uint32_t shape)
{
   return align(MAX2(1u, count) * kosm_as_stride(shape), 256);
}

VKAPI_ATTR void VKAPI_CALL
kk_GetAccelerationStructureBuildSizesKHR(
    VkDevice device, VkAccelerationStructureBuildTypeKHR type,
    const VkAccelerationStructureBuildGeometryInfoKHR *info, const uint32_t *counts,
    VkAccelerationStructureBuildSizesInfoKHR *sizes)
{
   VK_FROM_HANDLE(kk_device, dev, device);
   struct kosm_device *bridge = dev->mtl_handle;
   uint32_t shape;
   sizes->accelerationStructureSize = sizes->buildScratchSize =
       sizes->updateScratchSize = 0;
   if (!dev->vk.enabled_features.accelerationStructure ||
       type == VK_ACCELERATION_STRUCTURE_BUILD_TYPE_HOST_KHR ||
       !geometry(info, &shape) || counts[0] > KOSM_AS_MAX_COUNT)
      return;
   uint32_t slot = kosm_new_id(bridge, true);
   if (!slot)
      return;
   struct kosm_query_geometry_sizes r = {
       KOSM_HDR(KOSM_OP_QUERY_AS_SIZES, KOSM_WORDS(struct kosm_query_geometry_sizes),
                shape),
       slot,
       kosm_next_serial(bridge),
       counts[0],
   };
   kosm_ring_write(bridge, &r, sizeof(r), true);
   uint64_t answer = kosm_value_wait(bridge, slot, r.serial);
   release_value_slot(bridge, slot);
   if (answer) {
      sizes->accelerationStructureSize = (uint32_t)answer;
      sizes->buildScratchSize = input_bytes(counts[0], shape) + (answer >> 32);
   }
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdBuildAccelerationStructuresKHR(
    VkCommandBuffer commandBuffer, uint32_t count,
    const VkAccelerationStructureBuildGeometryInfoKHR *infos,
    const VkAccelerationStructureBuildRangeInfoKHR *const *ranges)
{
   VK_FROM_HANDLE(kk_cmd_buffer, cmd, commandBuffer);
   for (uint32_t i = 0; i < count; i++) {
      const VkAccelerationStructureBuildGeometryInfoKHR *info = &infos[i];
      const VkAccelerationStructureBuildRangeInfoKHR *range = ranges[i];
      uint32_t shape;
      const VkAccelerationStructureGeometryKHR *g = geometry(info, &shape);
      if (!g || !range || range->primitiveCount > KOSM_AS_MAX_COUNT ||
          info->mode != VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR) {
         vk_command_buffer_set_error(&cmd->vk, VK_ERROR_FEATURE_NOT_PRESENT);
         return;
      }
      uint32_t n = range->primitiveCount;
      struct kk_as *as = get_as(info->dstAccelerationStructure);
      uint64_t header = vk_acceleration_structure_get_va(&as->vk);
      uint64_t scratch = info->scratchData.deviceAddress;
      struct kk_grid grid = kk_grid_1d(MAX2(n, 1u));
      struct kk_device *dev = kk_cmd_buffer_device(cmd);
      enum mtl_stages enabled_stages = kk_enabled_stages(dev);
      mtl_compute_encoder *enc = cs_get_compute(cmd);
      enum mtl_stages chained_as =
         cmd->barrier.chained_stages[mtl_stage_to_index(
            MTL_STAGE_ACCELERATION_STRUCTURE)] &
         enabled_stages;
      if (chained_as) {
         mtl_barrier_after_queue_stages(enc, chained_as, MTL_STAGE_DISPATCH,
                                        MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
         enum mtl_stages used_stages = mtl_compute_used_stages(enc);
         if (chained_as & used_stages)
            mtl_barrier_after_encoder_stages(enc, chained_as & used_stages,
                                             MTL_STAGE_DISPATCH,
                                             MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      }
      const enum mtl_stages compute =
          (MTL_STAGE_DISPATCH | MTL_STAGE_BLIT |
           MTL_STAGE_ACCELERATION_STRUCTURE) &
          enabled_stages;
      mtl_barrier_after_encoder_stages(enc, compute, MTL_STAGE_DISPATCH,
                                       MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      if (shape == KOSM_AS_INSTANCES) {
         const VkAccelerationStructureGeometryInstancesDataKHR *in =
             &g->geometry.instances;
         libkk_as_instances(cmd, grid, false, scratch,
                            in->data.deviceAddress + range->primitiveOffset,
                            in->arrayOfPointers, n, header, as->token);
      } else {
         uint64_t input, stride, indices = 0, matrix = 0;
         uint32_t index_bytes = 0;
         if (shape == KOSM_AS_BOXES) {
            input = g->geometry.aabbs.data.deviceAddress + range->primitiveOffset;
            stride = g->geometry.aabbs.stride;
         } else {
            const VkAccelerationStructureGeometryTrianglesDataKHR *t =
                &g->geometry.triangles;
            input = t->vertexData.deviceAddress;
            stride = t->vertexStride;
            if (t->indexType == VK_INDEX_TYPE_NONE_KHR)
               input += range->primitiveOffset;
            else {
               indices = t->indexData.deviceAddress + range->primitiveOffset;
               index_bytes = t->indexType == VK_INDEX_TYPE_UINT16 ? 2 : 4;
            }
            if (t->transformData.deviceAddress)
               matrix = t->transformData.deviceAddress + range->transformOffset;
         }
         libkk_as_geometry(cmd, grid, false, scratch, input, indices, index_bytes,
                           stride, range->firstVertex, matrix, shape == KOSM_AS_BOXES,
                           n, header, as->token);
      }
      if (cmd->metal.compute) {
         mtl_barrier_after_stages(
            cmd->metal.compute, MTL_STAGE_DISPATCH,
            (MTL_STAGE_ACCELERATION_STRUCTURE | MTL_STAGE_DISPATCH) &
               enabled_stages,
            MTL_VISIBILITY_OPTION_RESOURCE_ALIAS);
      }
      cs_end(cmd);
      kosm_build_geometry(cmd->metal.cmd_buf, as->host, shape, n,
                          (g->flags & VK_GEOMETRY_OPAQUE_BIT_KHR) != 0, scratch,
                          scratch + input_bytes(n, shape));
      kk_cmd_barrier_chain_clear_stage(cmd, MTL_STAGE_ACCELERATION_STRUCTURE);
   }
}
