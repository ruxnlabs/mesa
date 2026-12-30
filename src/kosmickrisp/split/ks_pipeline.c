/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#include "ks_private.h"

#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------------
 * Shader Modules
 * ------------------------------------------------------------------------ */

VKAPI_ATTR VkResult VKAPI_CALL
ks_CreateShaderModule(VkDevice _device,
                      const VkShaderModuleCreateInfo *pCreateInfo,
                      const VkAllocationCallbacks *pAllocator,
                      VkShaderModule *pShaderModule)
{
   KS_FROM_HANDLE(ks_device, dev, _device);

   struct ks_shader_module *mod =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*mod),
                       VK_OBJECT_TYPE_SHADER_MODULE);
   if (!mod)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   mod->id = ks_alloc_id(dev->ctx);
   if (mod->id == KVK_ID_NONE) {
      vk_object_free(&dev->vk, pAllocator, mod);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   if (pCreateInfo->codeSize >
       UINT32_MAX - sizeof(struct kvk_op_create_shader_module) - 3u) {
      ks_free_id(dev->ctx, mod->id);
      vk_object_free(&dev->vk, pAllocator, mod);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   uint32_t code_size = (uint32_t)pCreateInfo->codeSize;
   uint32_t padded_code = align(code_size, 4);
   uint32_t total_size = (uint32_t)sizeof(struct kvk_op_create_shader_module) + padded_code;

   uint8_t stack_buf[4096];
   uint8_t *buf = (total_size <= sizeof(stack_buf)) ? stack_buf : malloc(total_size);
   if (!buf) {
      ks_free_id(dev->ctx, mod->id);
      vk_object_free(&dev->vk, pAllocator, mod);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   struct kvk_op_create_shader_module op = {
      .hdr = { .op = KVK_OP_CREATE_SHADER_MODULE, .flags = 0, .size = total_size },
      .dev_id = dev->id,
      .mod_id = mod->id,
      .flags = pCreateInfo->flags,
      .code_size = code_size,
   };
   memcpy(buf, &op, sizeof(op));
   if (code_size > 0)
      memcpy(buf + sizeof(op), pCreateInfo->pCode, code_size);
   if (padded_code > code_size)
      memset(buf + sizeof(op) + code_size, 0, padded_code - code_size);

   ks_call_async(dev->ctx, buf, total_size, false);
   if (buf != stack_buf)
      free(buf);

   *pShaderModule = ks_shader_module_to_handle(mod);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ks_DestroyShaderModule(VkDevice _device,
                       VkShaderModule _shaderModule,
                       const VkAllocationCallbacks *pAllocator)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_shader_module, mod, _shaderModule);
   if (!mod)
      return;

   ks_send_destroy(dev->ctx, KVK_OP_DESTROY_SHADER_MODULE, dev->id, mod->id);
   ks_free_id(dev->ctx, mod->id);
   vk_object_free(&dev->vk, pAllocator, mod);
}

/* ------------------------------------------------------------------------
 * Pipeline Caches
 * ------------------------------------------------------------------------ */

static VkResult
ks_get_pipeline_cache_data_fallback(struct ks_device *dev,
                                    size_t *pDataSize,
                                    void *pData)
{
   VkPipelineCacheHeaderVersionOne hdr = {
      .headerSize = sizeof(VkPipelineCacheHeaderVersionOne),
      .headerVersion = VK_PIPELINE_CACHE_HEADER_VERSION_ONE,
      .vendorID = dev->pdev->props.vendorID,
      .deviceID = dev->pdev->props.deviceID,
   };
   memcpy(hdr.pipelineCacheUUID, dev->pdev->props.pipelineCacheUUID, VK_UUID_SIZE);

   if (!pData) {
      *pDataSize = sizeof(hdr);
      return VK_SUCCESS;
   }
   if (*pDataSize < sizeof(hdr)) {
      *pDataSize = 0;
      return VK_INCOMPLETE;
   }
   memcpy(pData, &hdr, sizeof(hdr));
   *pDataSize = sizeof(hdr);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_CreatePipelineCache(VkDevice _device,
                       const VkPipelineCacheCreateInfo *pCreateInfo,
                       const VkAllocationCallbacks *pAllocator,
                       VkPipelineCache *pPipelineCache)
{
   KS_FROM_HANDLE(ks_device, dev, _device);

   struct ks_pipeline_cache *cache =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*cache),
                       VK_OBJECT_TYPE_PIPELINE_CACHE);
   if (!cache)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   cache->id = ks_alloc_id(dev->ctx);
   if (cache->id == KVK_ID_NONE) {
      vk_object_free(&dev->vk, pAllocator, cache);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   uint32_t init_size = (pCreateInfo->pInitialData && pCreateInfo->initialDataSize > 0)
                           ? (uint32_t)pCreateInfo->initialDataSize
                           : 0u;
   uint8_t inline_buf[1024];
   struct ks_buf_builder bb;
   ks_bb_init(&bb, inline_buf, sizeof(inline_buf));

   struct kvk_op_create_pipeline_cache op = {
      .hdr = { .op = KVK_OP_CREATE_PIPELINE_CACHE, .flags = 0, .size = 0 },
      .dev_id = dev->id,
      .cache_id = cache->id,
      .flags = pCreateInfo->flags,
      .initial_data_size = init_size,
   };
   ks_bb_append(&bb, &op, sizeof(op), inline_buf);
   if (init_size > 0) {
      ks_bb_append(&bb, pCreateInfo->pInitialData, init_size, inline_buf);
      ks_bb_pad4(&bb, inline_buf);
   }

   if (bb.oom) {
      ks_bb_fini(&bb, inline_buf);
      ks_free_id(dev->ctx, cache->id);
      vk_object_free(&dev->vk, pAllocator, cache);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   ((struct kvk_rec_hdr *)bb.data)->size = bb.size;
   ks_call_async(dev->ctx, bb.data, bb.size, false);
   ks_bb_fini(&bb, inline_buf);

   *pPipelineCache = ks_pipeline_cache_to_handle(cache);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ks_DestroyPipelineCache(VkDevice _device,
                        VkPipelineCache _pipelineCache,
                        const VkAllocationCallbacks *pAllocator)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_pipeline_cache, cache, _pipelineCache);
   if (!cache)
      return;

   ks_send_destroy(dev->ctx, KVK_OP_DESTROY_PIPELINE_CACHE, dev->id, cache->id);
   ks_free_id(dev->ctx, cache->id);
   vk_object_free(&dev->vk, pAllocator, cache);
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_GetPipelineCacheData(VkDevice _device,
                        VkPipelineCache _pipelineCache,
                        size_t *pDataSize,
                        void *pData)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_pipeline_cache, cache, _pipelineCache);
   if (!cache)
      return ks_get_pipeline_cache_data_fallback(dev, pDataSize, pData);

   if (!pData) {
      struct kvk_op_get_pipeline_cache_data op = {
         .hdr = { .op = KVK_OP_GET_PIPELINE_CACHE_DATA, .flags = 0, .size = sizeof(op) },
         .dev_id = dev->id,
         .cache_id = cache->id,
         .max_bytes = 0,
         .pad = 0,
      };
      struct kvk_reply_u64 rep = {0};
      uint32_t written = 0;
      VkResult res = ks_call_sync(dev->ctx, &op, sizeof(op),
                                  &rep, sizeof(rep), &written);
      if (res != VK_SUCCESS)
         return ks_get_pipeline_cache_data_fallback(dev, pDataSize, pData);
      if (written >= sizeof(struct kvk_reply_u64))
         *pDataSize = (size_t)kosm_u64_get(rep.value);
      else
         *pDataSize = (size_t)rep.hdr.payload_bytes;
      return VK_SUCCESS;
   }

   uint32_t max_reply = KS_REPLY_REGION_SIZE - (uint32_t)sizeof(struct kvk_reply_hdr) - 64u;
   uint32_t req_bytes = (uint32_t)MIN2(*pDataSize, (size_t)max_reply);
   struct kvk_op_get_pipeline_cache_data op = {
      .hdr = { .op = KVK_OP_GET_PIPELINE_CACHE_DATA, .flags = 0, .size = sizeof(op) },
      .dev_id = dev->id,
      .cache_id = cache->id,
      .max_bytes = req_bytes,
      .pad = 0,
   };

   uint32_t reply_cap = (uint32_t)sizeof(struct kvk_reply_hdr) + req_bytes;
   uint8_t *reply_buf = malloc(reply_cap);
   if (!reply_buf)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   uint32_t written = 0;
   VkResult res = ks_call_sync(dev->ctx, &op, sizeof(op),
                               reply_buf, reply_cap, &written);
   if (res == VK_SUCCESS || res == VK_INCOMPLETE) {
      uint32_t avail = (written > sizeof(struct kvk_reply_hdr))
                          ? (written - (uint32_t)sizeof(struct kvk_reply_hdr))
                          : 0u;
      uint32_t copy_n = (uint32_t)MIN2(*pDataSize, (size_t)avail);
      if (copy_n > 0)
         memcpy(pData, reply_buf + sizeof(struct kvk_reply_hdr), copy_n);
      *pDataSize = copy_n;
      free(reply_buf);
      return res;
   }

   free(reply_buf);
   return ks_get_pipeline_cache_data_fallback(dev, pDataSize, pData);
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_MergePipelineCaches(VkDevice _device,
                       VkPipelineCache dstCache,
                       uint32_t srcCacheCount,
                       const VkPipelineCache *pSrcCaches)
{
   return VK_SUCCESS;
}

/* ------------------------------------------------------------------------
 * Graphics & Compute Pipelines
 * ------------------------------------------------------------------------ */

static void
ks_append_shader_stage(struct ks_buf_builder *bb, const uint8_t *inline_buf,
                       const VkPipelineShaderStageCreateInfo *st,
                       uint32_t module_id)
{
   const char *name = st->pName ? st->pName : "main";
   uint32_t name_len = (uint32_t)strlen(name) + 1u;
   uint32_t name_padded = align(name_len, 4);

   uint32_t spec_entry_count = 0;
   uint32_t spec_data_bytes = 0;
   if (st->pSpecializationInfo) {
      spec_entry_count = st->pSpecializationInfo->mapEntryCount;
      spec_data_bytes = (uint32_t)st->pSpecializationInfo->dataSize;
   }

   struct kvk_shader_stage ks = {
      .flags = st->flags,
      .stage = st->stage,
      .module_id = module_id,
      .name_padded_bytes = name_padded,
      .spec_entry_count = spec_entry_count,
      .spec_data_bytes = spec_data_bytes,
   };
   ks_bb_append(bb, &ks, sizeof(ks), inline_buf);

   ks_bb_append(bb, name, name_len, inline_buf);
   if (name_padded > name_len) {
      uint32_t zero = 0;
      ks_bb_append(bb, &zero, name_padded - name_len, inline_buf);
   }

   if (st->pSpecializationInfo) {
      for (uint32_t i = 0; i < spec_entry_count; i++) {
         const VkSpecializationMapEntry *e = &st->pSpecializationInfo->pMapEntries[i];
         struct kvk_spec_entry ke = {
            .constant_id = e->constantID,
            .offset = e->offset,
            .size = (uint32_t)e->size,
         };
         ks_bb_append(bb, &ke, sizeof(ke), inline_buf);
      }
      if (spec_data_bytes > 0 && st->pSpecializationInfo->pData) {
         ks_bb_append(bb, st->pSpecializationInfo->pData, spec_data_bytes, inline_buf);
         ks_bb_pad4(bb, inline_buf);
      }
   }
}

static struct kvk_stencil_op_state
ks_pack_stencil_op(const VkStencilOpState *s)
{
   return (struct kvk_stencil_op_state){
      .fail_op = s->failOp,
      .pass_op = s->passOp,
      .depth_fail_op = s->depthFailOp,
      .compare_op = s->compareOp,
      .compare_mask = s->compareMask,
      .write_mask = s->writeMask,
      .reference = s->reference,
   };
}

static uint32_t
ks_resolve_stage_module(VkDevice _device,
                        const VkPipelineShaderStageCreateInfo *st,
                        VkShaderModule *temp_mod_out)
{
   *temp_mod_out = VK_NULL_HANDLE;
   if (st->module != VK_NULL_HANDLE) {
      KS_FROM_HANDLE(ks_shader_module, mod, st->module);
      return mod ? mod->id : KVK_ID_NONE;
   }

   /* VK_KHR_maintenance5: inline VkShaderModuleCreateInfo in pNext */
   vk_foreach_struct_const(sType, ext, st->pNext) {
      if (sType == VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO) {
         const VkShaderModuleCreateInfo *smci = ext;
         VkShaderModule tmp = VK_NULL_HANDLE;
         if (ks_CreateShaderModule(_device, smci, NULL, &tmp) == VK_SUCCESS) {
            *temp_mod_out = tmp;
            KS_FROM_HANDLE(ks_shader_module, mod, tmp);
            return mod ? mod->id : KVK_ID_NONE;
         }
         break;
      }
   }
   return KVK_ID_NONE;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_CreateGraphicsPipelines(VkDevice _device,
                           VkPipelineCache pipelineCache,
                           uint32_t createInfoCount,
                           const VkGraphicsPipelineCreateInfo *pCreateInfos,
                           const VkAllocationCallbacks *pAllocator,
                           VkPipeline *pPipelines)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_pipeline_cache, cache, pipelineCache);

   for (uint32_t i = 0; i < createInfoCount; i++)
      pPipelines[i] = VK_NULL_HANDLE;

   for (uint32_t i = 0; i < createInfoCount; i++) {
      const VkGraphicsPipelineCreateInfo *ci = &pCreateInfos[i];

      struct ks_pipeline *pipe =
         vk_object_zalloc(&dev->vk, pAllocator, sizeof(*pipe),
                          VK_OBJECT_TYPE_PIPELINE);
      if (!pipe)
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

      pipe->id = ks_alloc_id(dev->ctx);
      if (pipe->id == KVK_ID_NONE) {
         vk_object_free(&dev->vk, pAllocator, pipe);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      KS_FROM_HANDLE(ks_pipeline_layout, layout, ci->layout);
      KS_FROM_HANDLE(ks_render_pass, rp, ci->renderPass);

      const VkPipelineRenderingCreateInfo *dyn_ren = NULL;
      bool has_flags2 = false;
      VkPipelineCreateFlags2 flags2 = 0;
      vk_foreach_struct_const(sType, ext, ci->pNext) {
         if (sType == VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO) {
            if (ci->renderPass == VK_NULL_HANDLE)
               dyn_ren = ext;
         } else if (sType == VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO) {
            const VkPipelineCreateFlags2CreateInfo *f2 = ext;
            has_flags2 = true;
            flags2 = f2->flags & ~(VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT |
                                   VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT);
         }
      }

      bool dyn_vp = false, dyn_sc = false;
      if (ci->pDynamicState && ci->pDynamicState->pDynamicStates) {
         for (uint32_t d = 0; d < ci->pDynamicState->dynamicStateCount; d++) {
            VkDynamicState ds = ci->pDynamicState->pDynamicStates[d];
            if (ds == VK_DYNAMIC_STATE_VIEWPORT || ds == VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT)
               dyn_vp = true;
            if (ds == VK_DYNAMIC_STATE_SCISSOR || ds == VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT)
               dyn_sc = true;
         }
      }

      const VkPipelineVertexInputDivisorStateCreateInfo *vi_div = NULL;
      if (ci->pVertexInputState) {
         vk_foreach_struct_const(sType, ext, ci->pVertexInputState->pNext) {
            if (sType == VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO) {
               vi_div = ext;
               break;
            }
         }
      }

      uint8_t inline_buf[1024];
      struct ks_buf_builder bb;
      ks_bb_init(&bb, inline_buf, sizeof(inline_buf));

      struct kvk_op_create_graphics_pipeline op;
      memset(&op, 0, sizeof(op));
      op.hdr.op = KVK_OP_CREATE_GRAPHICS_PIPELINE;
      op.dev_id = dev->id;
      op.pipe_id = pipe->id;
      op.flags = ci->flags & ~(VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT |
                               VK_PIPELINE_CREATE_EARLY_RETURN_ON_FAILURE_BIT);
      op.has_flags2 = has_flags2 ? 1u : 0u;
      op.flags2 = kosm_u64_make(flags2);
      op.layout_id = layout ? layout->id : KVK_ID_NONE;
      op.rp_id = rp ? rp->id : KVK_ID_NONE;
      op.subpass = ci->subpass;
      op.stage_count = ci->stageCount;
      op.pipe_cache_id = cache ? cache->id : KVK_ID_NONE;

      if (ci->pVertexInputState) {
         op.vi_binding_count = ci->pVertexInputState->vertexBindingDescriptionCount;
         op.vi_attr_count = ci->pVertexInputState->vertexAttributeDescriptionCount;
      }

      if (ci->pInputAssemblyState) {
         op.topology = ci->pInputAssemblyState->topology;
         op.primitive_restart_enable = ci->pInputAssemblyState->primitiveRestartEnable;
      }

      if (ci->pTessellationState) {
         op.patch_control_points = ci->pTessellationState->patchControlPoints;
      }

      if (ci->pViewportState) {
         op.has_viewport_state = 1;
         op.viewport_count = ci->pViewportState->viewportCount;
         op.has_viewports = (!dyn_vp && ci->pViewportState->pViewports != NULL &&
                             ci->pViewportState->viewportCount > 0) ? 1u : 0u;
         op.scissor_count = ci->pViewportState->scissorCount;
         op.has_scissors = (!dyn_sc && ci->pViewportState->pScissors != NULL &&
                            ci->pViewportState->scissorCount > 0) ? 1u : 0u;

         vk_foreach_struct_const(sType, ext, ci->pViewportState->pNext) {
            if (sType ==
                VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT) {
               const VkPipelineViewportDepthClipControlCreateInfoEXT *dcc = ext;
               op.has_depth_clip_neg1 = 1u;
               op.negative_one_to_one = dcc->negativeOneToOne ? 1u : 0u;
            }
         }
      }

      if (ci->pRasterizationState) {
         const VkPipelineRasterizationStateCreateInfo *rs = ci->pRasterizationState;
         op.depth_clamp_enable = rs->depthClampEnable;
         op.rasterizer_discard_enable = rs->rasterizerDiscardEnable;
         op.polygon_mode = rs->polygonMode;
         op.cull_mode = rs->cullMode;
         op.front_face = rs->frontFace;
         op.depth_bias_enable = rs->depthBiasEnable;
         op.depth_bias_constant = rs->depthBiasConstantFactor;
         op.depth_bias_clamp = rs->depthBiasClamp;
         op.depth_bias_slope = rs->depthBiasSlopeFactor;
         op.line_width = rs->lineWidth;

         vk_foreach_struct_const(sType, ext, rs->pNext) {
            switch (sType) {
            case VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT: {
               const VkPipelineRasterizationProvokingVertexStateCreateInfoEXT *pv = ext;
               op.has_provoking_vertex = 1u;
               op.provoking_vertex_mode = (uint32_t)pv->provokingVertexMode;
               break;
            }
            case VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT: {
               const VkPipelineRasterizationDepthClipStateCreateInfoEXT *dc = ext;
               op.has_depth_clip_enable = 1u;
               op.depth_clip_enable = dc->depthClipEnable ? 1u : 0u;
               break;
            }
            case VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO: {
               const VkPipelineRasterizationLineStateCreateInfo *ls = ext;
               op.has_line_raster = 1u;
               op.line_raster_mode = (uint32_t)ls->lineRasterizationMode;
               op.stippled_line_enable = ls->stippledLineEnable ? 1u : 0u;
               op.line_stipple_factor = ls->lineStippleFactor;
               op.line_stipple_pattern = ls->lineStipplePattern;
               break;
            }
            case VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_STREAM_CREATE_INFO_EXT: {
               const VkPipelineRasterizationStateStreamCreateInfoEXT *st_info = ext;
               op.has_raster_stream = 1u;
               op.rasterization_stream = st_info->rasterizationStream;
               break;
            }
            default:
               break;
            }
         }
      } else {
         op.line_width = 1.0f;
      }

      if (ci->pMultisampleState) {
         const VkPipelineMultisampleStateCreateInfo *ms = ci->pMultisampleState;
         op.has_multisample_state = 1;
         op.rasterization_samples = ms->rasterizationSamples;
         op.sample_shading_enable = ms->sampleShadingEnable;
         op.min_sample_shading = ms->minSampleShading;
         op.has_sample_mask = (ms->pSampleMask != NULL) ? 1u : 0u;
         op.sample_mask = ms->pSampleMask ? ms->pSampleMask[0] : 0xffffffffu;
         op.alpha_to_coverage = ms->alphaToCoverageEnable;
         op.alpha_to_one = ms->alphaToOneEnable;
      }

      if (ci->pDepthStencilState) {
         const VkPipelineDepthStencilStateCreateInfo *ds = ci->pDepthStencilState;
         op.has_depth_stencil_state = 1;
         op.depth_test_enable = ds->depthTestEnable;
         op.depth_write_enable = ds->depthWriteEnable;
         op.depth_compare_op = ds->depthCompareOp;
         op.depth_bounds_test_enable = ds->depthBoundsTestEnable;
         op.stencil_test_enable = ds->stencilTestEnable;
         op.front = ks_pack_stencil_op(&ds->front);
         op.back = ks_pack_stencil_op(&ds->back);
         op.min_depth_bounds = ds->minDepthBounds;
         op.max_depth_bounds = ds->maxDepthBounds;
      }

      if (ci->pColorBlendState) {
         const VkPipelineColorBlendStateCreateInfo *cb = ci->pColorBlendState;
         op.has_color_blend_state = 1;
         op.logic_op_enable = cb->logicOpEnable;
         op.logic_op = cb->logicOp;
         op.blend_att_count = cb->attachmentCount;
         memcpy(op.blend_constants, cb->blendConstants, sizeof(op.blend_constants));

         vk_foreach_struct_const(sType, ext, cb->pNext) {
            if (sType == VK_STRUCTURE_TYPE_PIPELINE_COLOR_WRITE_CREATE_INFO_EXT) {
               const VkPipelineColorWriteCreateInfoEXT *cw = ext;
               op.has_color_write_enable = 1u;
               op.color_write_enable_count = MIN2(cw->attachmentCount, 32u);
               uint32_t mask = 0;
               for (uint32_t k = 0; k < op.color_write_enable_count; k++) {
                  if (cw->pColorWriteEnables && cw->pColorWriteEnables[k])
                     mask |= 1u << k;
               }
               op.color_write_enable_mask = mask;
               break;
            }
         }
      }

      if (ci->pDynamicState) {
         op.dyn_state_count = ci->pDynamicState->dynamicStateCount;
      }

      if (dyn_ren) {
         op.dyn_view_mask = dyn_ren->viewMask;
         op.dyn_color_att_count = dyn_ren->colorAttachmentCount;
         op.dyn_depth_format = dyn_ren->depthAttachmentFormat;
         op.dyn_stencil_format = dyn_ren->stencilAttachmentFormat;
      }

      ks_bb_append(&bb, &op, sizeof(op), inline_buf);

      /* 1. Shader stages (resolving inline VkShaderModuleCreateInfo if needed) */
      VkShaderModule stack_temp_mods[16];
      VkShaderModule *temp_mods = stack_temp_mods;
      if (ci->stageCount > ARRAY_SIZE(stack_temp_mods)) {
         temp_mods = calloc(ci->stageCount, sizeof(*temp_mods));
         if (!temp_mods) {
            ks_bb_fini(&bb, inline_buf);
            ks_free_id(dev->ctx, pipe->id);
            vk_object_free(&dev->vk, pAllocator, pipe);
            return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
         }
      } else {
         memset(stack_temp_mods, 0, sizeof(stack_temp_mods));
      }

      for (uint32_t s = 0; s < ci->stageCount; s++) {
         uint32_t mod_id =
            ks_resolve_stage_module(_device, &ci->pStages[s], &temp_mods[s]);
         ks_append_shader_stage(&bb, inline_buf, &ci->pStages[s], mod_id);
      }

      /* 2. Vertex input bindings */
      if (ci->pVertexInputState) {
         for (uint32_t b = 0; b < op.vi_binding_count; b++) {
            const VkVertexInputBindingDescription *vb =
               &ci->pVertexInputState->pVertexBindingDescriptions[b];
            uint32_t divisor = 1u;
            if (vi_div && vi_div->pVertexBindingDivisors) {
               for (uint32_t d = 0; d < vi_div->vertexBindingDivisorCount; d++) {
                  if (vi_div->pVertexBindingDivisors[d].binding == vb->binding) {
                     divisor = vi_div->pVertexBindingDivisors[d].divisor;
                     break;
                  }
               }
            }
            struct kvk_vi_binding kvb = {
               .binding = vb->binding,
               .stride = vb->stride,
               .input_rate = vb->inputRate,
               .divisor = divisor,
            };
            ks_bb_append(&bb, &kvb, sizeof(kvb), inline_buf);
         }
         /* 3. Vertex input attributes */
         for (uint32_t a = 0; a < op.vi_attr_count; a++) {
            const VkVertexInputAttributeDescription *va =
               &ci->pVertexInputState->pVertexAttributeDescriptions[a];
            struct kvk_vi_attr kva = {
               .location = va->location,
               .binding = va->binding,
               .format = va->format,
               .offset = va->offset,
            };
            ks_bb_append(&bb, &kva, sizeof(kva), inline_buf);
         }
      }

      /* 4. Static viewports */
      if (op.has_viewports) {
         for (uint32_t v = 0; v < op.viewport_count; v++) {
            const VkViewport *vp = &ci->pViewportState->pViewports[v];
            struct kvk_viewport kvp = {
               .x = vp->x, .y = vp->y,
               .width = vp->width, .height = vp->height,
               .min_depth = vp->minDepth, .max_depth = vp->maxDepth,
            };
            ks_bb_append(&bb, &kvp, sizeof(kvp), inline_buf);
         }
      }

      /* 5. Static scissors */
      if (op.has_scissors) {
         for (uint32_t sc = 0; sc < op.scissor_count; sc++) {
            const VkRect2D *r = &ci->pViewportState->pScissors[sc];
            struct kvk_rect2d kr = {
               .x = r->offset.x, .y = r->offset.y,
               .width = r->extent.width, .height = r->extent.height,
            };
            ks_bb_append(&bb, &kr, sizeof(kr), inline_buf);
         }
      }

      /* 6. Color blend attachments */
      if (ci->pColorBlendState && op.blend_att_count > 0) {
         for (uint32_t a = 0; a < op.blend_att_count; a++) {
            const VkPipelineColorBlendAttachmentState *ba =
               &ci->pColorBlendState->pAttachments[a];
            struct kvk_blend_att kba = {
               .blend_enable = ba->blendEnable,
               .src_color = ba->srcColorBlendFactor,
               .dst_color = ba->dstColorBlendFactor,
               .color_op = ba->colorBlendOp,
               .src_alpha = ba->srcAlphaBlendFactor,
               .dst_alpha = ba->dstAlphaBlendFactor,
               .alpha_op = ba->alphaBlendOp,
               .color_write_mask = ba->colorWriteMask,
            };
            ks_bb_append(&bb, &kba, sizeof(kba), inline_buf);
         }
      }

      /* 7. Dynamic states */
      if (ci->pDynamicState && op.dyn_state_count > 0) {
         for (uint32_t d = 0; d < op.dyn_state_count; d++) {
            uint32_t ds = (uint32_t)ci->pDynamicState->pDynamicStates[d];
            ks_bb_append(&bb, &ds, sizeof(ds), inline_buf);
         }
      }

      /* 8. Dynamic rendering color formats */
      if (dyn_ren && op.dyn_color_att_count > 0) {
         for (uint32_t c = 0; c < op.dyn_color_att_count; c++) {
            uint32_t fmt = (uint32_t)dyn_ren->pColorAttachmentFormats[c];
            ks_bb_append(&bb, &fmt, sizeof(fmt), inline_buf);
         }
      }

      if (bb.oom) {
         for (uint32_t s = 0; s < ci->stageCount; s++) {
            if (temp_mods[s] != VK_NULL_HANDLE)
               ks_DestroyShaderModule(_device, temp_mods[s], NULL);
         }
         if (temp_mods != stack_temp_mods)
            free(temp_mods);
         ks_bb_fini(&bb, inline_buf);
         ks_free_id(dev->ctx, pipe->id);
         vk_object_free(&dev->vk, pAllocator, pipe);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      ((struct kvk_rec_hdr *)bb.data)->size = bb.size;
      ks_call_async(dev->ctx, bb.data, bb.size, false);
      ks_bb_fini(&bb, inline_buf);

      for (uint32_t s = 0; s < ci->stageCount; s++) {
         if (temp_mods[s] != VK_NULL_HANDLE)
            ks_DestroyShaderModule(_device, temp_mods[s], NULL);
      }
      if (temp_mods != stack_temp_mods)
         free(temp_mods);

      pPipelines[i] = ks_pipeline_to_handle(pipe);
   }

   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_CreateComputePipelines(VkDevice _device,
                          VkPipelineCache pipelineCache,
                          uint32_t createInfoCount,
                          const VkComputePipelineCreateInfo *pCreateInfos,
                          const VkAllocationCallbacks *pAllocator,
                          VkPipeline *pPipelines)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_pipeline_cache, cache, pipelineCache);

   for (uint32_t i = 0; i < createInfoCount; i++)
      pPipelines[i] = VK_NULL_HANDLE;

   for (uint32_t i = 0; i < createInfoCount; i++) {
      const VkComputePipelineCreateInfo *ci = &pCreateInfos[i];

      struct ks_pipeline *pipe =
         vk_object_zalloc(&dev->vk, pAllocator, sizeof(*pipe),
                          VK_OBJECT_TYPE_PIPELINE);
      if (!pipe)
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

      pipe->id = ks_alloc_id(dev->ctx);
      if (pipe->id == KVK_ID_NONE) {
         vk_object_free(&dev->vk, pAllocator, pipe);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      KS_FROM_HANDLE(ks_pipeline_layout, layout, ci->layout);

      bool has_flags2 = false;
      VkPipelineCreateFlags2 flags2 = 0;
      vk_foreach_struct_const(sType, ext, ci->pNext) {
         if (sType == VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO) {
            const VkPipelineCreateFlags2CreateInfo *f2 = ext;
            has_flags2 = true;
            flags2 = f2->flags & ~(VK_PIPELINE_CREATE_2_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT |
                                   VK_PIPELINE_CREATE_2_EARLY_RETURN_ON_FAILURE_BIT);
            break;
         }
      }

      uint8_t inline_buf[512];
      struct ks_buf_builder bb;
      ks_bb_init(&bb, inline_buf, sizeof(inline_buf));

      struct kvk_op_create_compute_pipeline op = {
         .hdr = { .op = KVK_OP_CREATE_COMPUTE_PIPELINE, .flags = 0, .size = 0 },
         .dev_id = dev->id,
         .pipe_id = pipe->id,
         .flags = ci->flags & ~(VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT |
                                VK_PIPELINE_CREATE_EARLY_RETURN_ON_FAILURE_BIT),
         .layout_id = layout ? layout->id : KVK_ID_NONE,
         .pipe_cache_id = cache ? cache->id : KVK_ID_NONE,
         .has_flags2 = has_flags2 ? 1u : 0u,
         .flags2 = kosm_u64_make(flags2),
      };
      ks_bb_append(&bb, &op, sizeof(op), inline_buf);
      VkShaderModule temp_mod = VK_NULL_HANDLE;
      uint32_t mod_id = ks_resolve_stage_module(_device, &ci->stage, &temp_mod);
      ks_append_shader_stage(&bb, inline_buf, &ci->stage, mod_id);

      if (bb.oom) {
         if (temp_mod != VK_NULL_HANDLE)
            ks_DestroyShaderModule(_device, temp_mod, NULL);
         ks_bb_fini(&bb, inline_buf);
         ks_free_id(dev->ctx, pipe->id);
         vk_object_free(&dev->vk, pAllocator, pipe);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      ((struct kvk_rec_hdr *)bb.data)->size = bb.size;
      ks_call_async(dev->ctx, bb.data, bb.size, false);
      ks_bb_fini(&bb, inline_buf);

      if (temp_mod != VK_NULL_HANDLE)
         ks_DestroyShaderModule(_device, temp_mod, NULL);

      pPipelines[i] = ks_pipeline_to_handle(pipe);
   }

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ks_DestroyPipeline(VkDevice _device,
                   VkPipeline _pipeline,
                   const VkAllocationCallbacks *pAllocator)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_pipeline, pipe, _pipeline);
   if (!pipe)
      return;

   ks_send_destroy(dev->ctx, KVK_OP_DESTROY_PIPELINE, dev->id, pipe->id);
   ks_free_id(dev->ctx, pipe->id);
   vk_object_free(&dev->vk, pAllocator, pipe);
}
