/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#include "kk_device.h"
#include "kk_physical_device.h"
#include "kk_shader.h"

#include "kosmickrisp/clc/kk_precompiled_shader.h"

#include "libkk_shaders.h"

#include "kosmickrisp/bridge/mtl_bridge.h"

#include "nir/nir.h"
#include "nir/nir_builder.h"

static VkResult
build_precompiled_shaders(struct kk_device *dev)
{
   UNUSED struct kk_physical_device *pdev = kk_device_physical(dev);

   uint32_t i = 0u;
   for (; i < LIBKK_NUM_PROGRAMS; ++i) {
      const uint32_t *bin = libkk_AppleSilicon[i];
      const struct kk_precompiled_info *info = (void *)bin;
      struct kk_precompiled_shader *shader = &dev->precompiled_cache.shaders[i];

#if KK_AIR
      /* kk_clc --air wrote a Metal library: after the workgroup size, two
       * bytes of padding, its size as a u32, and its bytes. A kernel that
       * src/air could not take has none, and a dispatch of it fails. */
      uint32_t size;
      memcpy(&size, (const uint8_t *)bin + sizeof(*info) + 2, sizeof(size));
      memcpy(&shader->info, info, sizeof(*info));
      shader->pipeline = NULL;
      if (size == 0)
         continue;
      mtl_library *library = mtl_new_library_with_data(
         dev->mtl_compiler_handle, (const uint8_t *)bin + sizeof(*info) + 6,
         size);
#else
      const char *msl = (const char *)bin + sizeof(*info);

      mtl_library *library = mtl_new_library(
         dev->mtl_compiler_handle, msl, pdev->info.msl_version,
         MTL_MATH_MODE_FAST, MTL_MATH_FLOATING_POINT_FUNCTIONS_FAST);
#endif
      if (library == NULL)
         goto fail;

      /* TODO_KOSMICKRISP Do not hardcode the entrypoint */
      mtl_function_descriptor *function =
         mtl_new_library_function_descriptor(library, "main_entrypoint");
      uint32_t local_size_threads = info->workgroup_size[0] *
                                    info->workgroup_size[1] *
                                    info->workgroup_size[2];
      shader->pipeline = mtl_new_compute_pipeline_state(
         dev->mtl_compiler_handle, function, local_size_threads);
      mtl_release(function);
      mtl_release(library);

      if (!shader->pipeline)
         goto fail;

      memcpy(&shader->info, info, sizeof(*info));
   }

   return VK_SUCCESS;

fail:
   for (uint32_t j = 0u; j < i; ++j) {
      if (dev->precompiled_cache.shaders[j].pipeline)
         mtl_release(dev->precompiled_cache.shaders[j].pipeline);
   }
   return vk_error(dev, VK_ERROR_INVALID_SHADER_NV);
}

VkResult
kk_device_init_lib(struct kk_device *dev)
{
   return build_precompiled_shaders(dev);
}

void
kk_device_finish_lib(struct kk_device *dev)
{
   for (uint32_t i = 0; i < LIBKK_NUM_PROGRAMS; ++i) {
      if (dev->precompiled_cache.shaders[i].pipeline)
         mtl_release(dev->precompiled_cache.shaders[i].pipeline);
   }
}
