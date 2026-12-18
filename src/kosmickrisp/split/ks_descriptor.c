/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#include "ks_private.h"

#include <stdlib.h>
#include <string.h>

#define KS_KK_MIN_CBUF_ALIGN 16u

/* Mirror native macOS KosmicKrisp's kk_descriptor_stride_align_for_type() so
 * the guest can track descriptor pool heap occupancy in bytes and keep
 * vkAllocateDescriptorSets asynchronous until the pool is genuinely near
 * exhaustion (even when apps like Source 2 allocate past maxSets until
 * VK_ERROR_OUT_OF_POOL_MEMORY). */
static bool
ks_kk_desc_stride_align(VkDescriptorType type,
                        uint32_t *stride_out,
                        uint32_t *align_out)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
      *stride_out = *align_out = 64u;
      return true;
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
      *stride_out = *align_out = 16u;
      return true;
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR:
      *stride_out = *align_out = 8u;
      return true;
   case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
   case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
      *stride_out = *align_out = 0u;
      return true;
   case VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK:
      *stride_out = 1u;
      *align_out = KS_KK_MIN_CBUF_ALIGN;
      return true;
   default:
      *stride_out = *align_out = 0u;
      return false;
   }
}

struct ks_dsl_sort_binding {
   uint32_t binding;
   uint32_t count;
   uint32_t flags;
   VkDescriptorType type;
};

static int
ks_dsl_sort_cmp(const void *a, const void *b)
{
   uint32_t ba = ((const struct ks_dsl_sort_binding *)a)->binding;
   uint32_t bb = ((const struct ks_dsl_sort_binding *)b)->binding;
   return (ba > bb) - (ba < bb);
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_CreateDescriptorSetLayout(VkDevice _device,
                             const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
                             const VkAllocationCallbacks *pAllocator,
                             VkDescriptorSetLayout *pSetLayout)
{
   KS_FROM_HANDLE(ks_device, dev, _device);

   struct ks_descriptor_set_layout *dsl =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*dsl),
                       VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT);
   if (!dsl)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   dsl->id = ks_alloc_id(dev->ctx);
   if (dsl->id == KVK_ID_NONE) {
      vk_object_free(&dev->vk, pAllocator, dsl);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   uint32_t imm_total = 0;
   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *b = &pCreateInfo->pBindings[i];
      if (b->pImmutableSamplers && b->descriptorCount > 0 &&
          (b->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER ||
           b->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)) {
         imm_total += b->descriptorCount;
      }
   }

   uint8_t inline_buf[1024];
   struct ks_buf_builder bb;
   ks_bb_init(&bb, inline_buf, sizeof(inline_buf));

   struct kvk_op_create_dsl op = {
      .hdr = { .op = KVK_OP_CREATE_DESC_SET_LAYOUT, .flags = 0, .size = 0 },
      .dev_id = dev->id,
      .dsl_id = dsl->id,
      .flags = pCreateInfo->flags,
      .binding_count = pCreateInfo->bindingCount,
      .immutable_sampler_count = imm_total,
      .pad = 0,
   };
   ks_bb_append(&bb, &op, sizeof(op), inline_buf);

   const VkDescriptorSetLayoutBindingFlagsCreateInfo *bf_info = NULL;
   vk_foreach_struct_const(sType, ext, pCreateInfo->pNext) {
      if (sType == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO) {
         bf_info = ext;
         break;
      }
   }

   uint32_t imm_cursor = 0;
   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *b = &pCreateInfo->pBindings[i];
      bool has_imm = b->pImmutableSamplers && b->descriptorCount > 0 &&
                     (b->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER ||
                      b->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
      uint32_t bflags =
         (bf_info && i < bf_info->bindingCount && bf_info->pBindingFlags)
            ? (uint32_t)bf_info->pBindingFlags[i]
            : 0u;
      struct kvk_dsl_binding kb = {
         .binding = b->binding,
         .descriptor_type = b->descriptorType,
         .descriptor_count = b->descriptorCount,
         .stage_flags = b->stageFlags,
         .immutable_sampler_offset = has_imm ? imm_cursor : 0xffffffffu,
         .binding_flags = bflags,
      };
      if (has_imm) {
         imm_cursor += b->descriptorCount;
         ks_imm_mask_set(dsl->imm_sampler_mask, b->binding);
      }
      if (!(bflags & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT))
         dsl->total_descs += b->descriptorCount;
      ks_bb_append(&bb, &kb, sizeof(kb), inline_buf);
   }

   for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
      const VkDescriptorSetLayoutBinding *b = &pCreateInfo->pBindings[i];
      if (b->pImmutableSamplers && b->descriptorCount > 0 &&
          (b->descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER ||
           b->descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER)) {
         for (uint32_t j = 0; j < b->descriptorCount; j++) {
            KS_FROM_HANDLE(ks_sampler, s, b->pImmutableSamplers[j]);
            uint32_t sid = s ? s->id : KVK_ID_NONE;
            ks_bb_append(&bb, &sid, sizeof(sid), inline_buf);
         }
      }
   }

   if (pCreateInfo->bindingCount > 0) {
      struct ks_dsl_sort_binding stack_sb[64];
      struct ks_dsl_sort_binding *sb = stack_sb;
      if (pCreateInfo->bindingCount > ARRAY_SIZE(stack_sb)) {
         sb = malloc(sizeof(*sb) * pCreateInfo->bindingCount);
      }
      if (!sb) {
         dsl->has_mutable = true;
      } else {
         for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
            const VkDescriptorSetLayoutBinding *b = &pCreateInfo->pBindings[i];
            sb[i].binding = b->binding;
            sb[i].count = b->descriptorCount;
            sb[i].type = b->descriptorType;
            sb[i].flags =
               (bf_info && i < bf_info->bindingCount && bf_info->pBindingFlags)
                  ? (uint32_t)bf_info->pBindingFlags[i]
                  : 0u;
         }
         qsort(sb, pCreateInfo->bindingCount, sizeof(*sb), ks_dsl_sort_cmp);
         uint64_t buf_sz = 0;
         for (uint32_t i = 0; i < pCreateInfo->bindingCount; i++) {
            if (sb[i].count == 0)
               continue;
            uint32_t stride = 0, alignment = 0;
            if (!ks_kk_desc_stride_align(sb[i].type, &stride, &alignment)) {
               dsl->has_mutable = true;
               break;
            }
            if (stride > 0) {
               buf_sz = align64(buf_sz, alignment);
               if (sb[i].flags & VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT) {
                  dsl->var_stride = stride;
               } else {
                  buf_sz += (uint64_t)stride * sb[i].count;
               }
            }
         }
         dsl->non_var_bytes = buf_sz;
         if (sb != stack_sb)
            free(sb);
      }
   }

   if (bb.oom) {
      ks_bb_fini(&bb, inline_buf);
      ks_free_id(dev->ctx, dsl->id);
      vk_object_free(&dev->vk, pAllocator, dsl);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   ((struct kvk_rec_hdr *)bb.data)->size = bb.size;
   ks_call_async(dev->ctx, bb.data, bb.size, false);
   ks_bb_fini(&bb, inline_buf);

   *pSetLayout = ks_descriptor_set_layout_to_handle(dsl);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ks_DestroyDescriptorSetLayout(VkDevice _device,
                              VkDescriptorSetLayout _setLayout,
                              const VkAllocationCallbacks *pAllocator)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_descriptor_set_layout, dsl, _setLayout);
   if (!dsl)
      return;

   ks_send_destroy(dev->ctx, KVK_OP_DESTROY_DESC_SET_LAYOUT, dev->id, dsl->id);
   ks_free_id(dev->ctx, dsl->id);
   vk_object_free(&dev->vk, pAllocator, dsl);
}

VKAPI_ATTR void VKAPI_CALL
ks_GetDescriptorSetLayoutSupport(VkDevice _device,
                                 const VkDescriptorSetLayoutCreateInfo *pCreateInfo,
                                 VkDescriptorSetLayoutSupport *pSupport)
{
   pSupport->supported = VK_TRUE;

   vk_foreach_struct(sType, ext, pSupport->pNext) {
      if (sType == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_LAYOUT_SUPPORT) {
         VkDescriptorSetVariableDescriptorCountLayoutSupport *var = ext;
         var->maxVariableDescriptorCount = 500000u;
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_CreatePipelineLayout(VkDevice _device,
                        const VkPipelineLayoutCreateInfo *pCreateInfo,
                        const VkAllocationCallbacks *pAllocator,
                        VkPipelineLayout *pPipelineLayout)
{
   KS_FROM_HANDLE(ks_device, dev, _device);

   struct ks_pipeline_layout *layout =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*layout),
                       VK_OBJECT_TYPE_PIPELINE_LAYOUT);
   if (!layout)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   layout->id = ks_alloc_id(dev->ctx);
   if (layout->id == KVK_ID_NONE) {
      vk_object_free(&dev->vk, pAllocator, layout);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   uint8_t inline_buf[512];
   struct ks_buf_builder bb;
   ks_bb_init(&bb, inline_buf, sizeof(inline_buf));

   struct kvk_op_create_pipeline_layout op = {
      .hdr = { .op = KVK_OP_CREATE_PIPELINE_LAYOUT, .flags = 0, .size = 0 },
      .dev_id = dev->id,
      .layout_id = layout->id,
      .flags = pCreateInfo->flags,
      .set_layout_count = pCreateInfo->setLayoutCount,
      .push_const_count = pCreateInfo->pushConstantRangeCount,
      .pad = 0,
   };
   ks_bb_append(&bb, &op, sizeof(op), inline_buf);

   layout->set_count = pCreateInfo->setLayoutCount;
   for (uint32_t i = 0; i < pCreateInfo->setLayoutCount; i++) {
      KS_FROM_HANDLE(ks_descriptor_set_layout, dsl, pCreateInfo->pSetLayouts[i]);
      uint32_t dsl_id = dsl ? dsl->id : KVK_ID_NONE;
      if (dsl && i < 32u)
         memcpy(layout->set_imm_masks[i], dsl->imm_sampler_mask,
                sizeof(dsl->imm_sampler_mask));
      ks_bb_append(&bb, &dsl_id, sizeof(dsl_id), inline_buf);
   }

   for (uint32_t i = 0; i < pCreateInfo->pushConstantRangeCount; i++) {
      const VkPushConstantRange *r = &pCreateInfo->pPushConstantRanges[i];
      struct kvk_push_const_range kr = {
         .stage_flags = r->stageFlags,
         .offset = r->offset,
         .size = r->size,
      };
      ks_bb_append(&bb, &kr, sizeof(kr), inline_buf);
   }

   if (bb.oom) {
      ks_bb_fini(&bb, inline_buf);
      ks_free_id(dev->ctx, layout->id);
      vk_object_free(&dev->vk, pAllocator, layout);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   ((struct kvk_rec_hdr *)bb.data)->size = bb.size;
   ks_call_async(dev->ctx, bb.data, bb.size, false);
   ks_bb_fini(&bb, inline_buf);

   *pPipelineLayout = ks_pipeline_layout_to_handle(layout);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ks_DestroyPipelineLayout(VkDevice _device,
                         VkPipelineLayout _pipelineLayout,
                         const VkAllocationCallbacks *pAllocator)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_pipeline_layout, layout, _pipelineLayout);
   if (!layout)
      return;

   ks_send_destroy(dev->ctx, KVK_OP_DESTROY_PIPELINE_LAYOUT, dev->id, layout->id);
   ks_free_id(dev->ctx, layout->id);
   vk_object_free(&dev->vk, pAllocator, layout);
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_CreateDescriptorPool(VkDevice _device,
                        const VkDescriptorPoolCreateInfo *pCreateInfo,
                        const VkAllocationCallbacks *pAllocator,
                        VkDescriptorPool *pDescriptorPool)
{
   KS_FROM_HANDLE(ks_device, dev, _device);

   struct ks_descriptor_pool *pool =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*pool),
                       VK_OBJECT_TYPE_DESCRIPTOR_POOL);
   if (!pool)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   pool->id = ks_alloc_id(dev->ctx);
   if (pool->id == KVK_ID_NONE) {
      vk_object_free(&dev->vk, pAllocator, pool);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   pool->flags = pCreateInfo->flags;
   pool->max_sets = pCreateInfo->maxSets;
   pool->alloc_sets = 0;
   pool->total_descs = 0;
   pool->used_descs = 0;
   pool->capacity_bytes = 0;
   pool->used_bytes = 0;
   pool->has_mutable = false;
   list_inithead(&pool->sets);

   uint32_t max_align = 0;
   for (uint32_t i = 0; i < pCreateInfo->poolSizeCount; i++) {
      uint32_t stride = 0, alignment = 0;
      if (!ks_kk_desc_stride_align(pCreateInfo->pPoolSizes[i].type,
                                   &stride, &alignment)) {
         pool->has_mutable = true;
         break;
      }
      if (alignment > max_align)
         max_align = alignment;
   }
   if (!pool->has_mutable) {
      uint64_t cap = 0;
      for (uint32_t i = 0; i < pCreateInfo->poolSizeCount; i++) {
         uint32_t stride = 0, alignment = 0;
         ks_kk_desc_stride_align(pCreateInfo->pPoolSizes[i].type,
                                 &stride, &alignment);
         uint32_t elem = stride > max_align ? stride : max_align;
         cap += (uint64_t)elem * pCreateInfo->pPoolSizes[i].descriptorCount;
      }
      cap += (uint64_t)KS_KK_MIN_CBUF_ALIGN * pCreateInfo->maxSets;
      pool->capacity_bytes = cap;
   }

   uint8_t inline_buf[512];
   struct ks_buf_builder bb;
   ks_bb_init(&bb, inline_buf, sizeof(inline_buf));

   struct kvk_op_create_desc_pool op = {
      .hdr = { .op = KVK_OP_CREATE_DESC_POOL, .flags = 0, .size = 0 },
      .dev_id = dev->id,
      .pool_id = pool->id,
      .flags = pCreateInfo->flags,
      .max_sets = pCreateInfo->maxSets,
      .pool_size_count = pCreateInfo->poolSizeCount,
      .pad = 0,
   };
   ks_bb_append(&bb, &op, sizeof(op), inline_buf);

   for (uint32_t i = 0; i < pCreateInfo->poolSizeCount; i++) {
      struct kvk_desc_pool_size ps = {
         .type = pCreateInfo->pPoolSizes[i].type,
         .count = pCreateInfo->pPoolSizes[i].descriptorCount,
      };
      pool->total_descs += ps.count;
      ks_bb_append(&bb, &ps, sizeof(ps), inline_buf);
   }

   if (bb.oom) {
      ks_bb_fini(&bb, inline_buf);
      ks_free_id(dev->ctx, pool->id);
      vk_object_free(&dev->vk, pAllocator, pool);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   ((struct kvk_rec_hdr *)bb.data)->size = bb.size;
   ks_call_async(dev->ctx, bb.data, bb.size, false);
   ks_bb_fini(&bb, inline_buf);

   *pDescriptorPool = ks_descriptor_pool_to_handle(pool);
   return VK_SUCCESS;
}

static void
ks_descriptor_pool_free_local_sets(struct ks_device *dev,
                                   struct ks_descriptor_pool *pool)
{
   list_for_each_entry_safe(struct ks_descriptor_set, set, &pool->sets, pool_link) {
      list_del(&set->pool_link);
      ks_free_id(dev->ctx, set->id);
      vk_object_free(&dev->vk, NULL, set);
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_DestroyDescriptorPool(VkDevice _device,
                         VkDescriptorPool _descriptorPool,
                         const VkAllocationCallbacks *pAllocator)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_descriptor_pool, pool, _descriptorPool);
   if (!pool)
      return;

   /* Enqueue host destroy BEFORE releasing any set/pool IDs to prevent
    * multi-threaded ID recycle from clobbering newly created objects. */
   ks_send_destroy(dev->ctx, KVK_OP_DESTROY_DESC_POOL, dev->id, pool->id);
   ks_descriptor_pool_free_local_sets(dev, pool);
   ks_free_id(dev->ctx, pool->id);
   vk_object_free(&dev->vk, pAllocator, pool);
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_ResetDescriptorPool(VkDevice _device,
                       VkDescriptorPool _descriptorPool,
                       VkDescriptorPoolResetFlags flags)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_descriptor_pool, pool, _descriptorPool);

   struct kvk_op_reset_desc_pool op = {
      .hdr = { .op = KVK_OP_RESET_DESC_POOL, .flags = 0, .size = sizeof(op) },
      .dev_id = dev->id,
      .pool_id = pool->id,
      .flags = flags,
      .pad = 0,
   };
   ks_call_async(dev->ctx, &op, sizeof(op), false);
   ks_descriptor_pool_free_local_sets(dev, pool);
   pool->alloc_sets = 0;
   pool->ever_freed_sets = 0;
   pool->used_descs = 0;
   pool->used_bytes = 0;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_AllocateDescriptorSets(VkDevice _device,
                          const VkDescriptorSetAllocateInfo *pAllocateInfo,
                          VkDescriptorSet *pDescriptorSets)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_descriptor_pool, pool, pAllocateInfo->descriptorPool);

   uint32_t count = pAllocateInfo->descriptorSetCount;
   if (count == 0)
      return VK_SUCCESS;

   const VkDescriptorSetVariableDescriptorCountAllocateInfo *var_info = NULL;
   vk_foreach_struct_const(sType, ext, pAllocateInfo->pNext) {
      if (sType == VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO) {
         var_info = ext;
         break;
      }
   }
   bool has_var_counts = (var_info && var_info->descriptorSetCount >= count &&
                          var_info->pDescriptorCounts != NULL);

   uint8_t inline_buf[512];
   struct ks_buf_builder bb;
   ks_bb_init(&bb, inline_buf, sizeof(inline_buf));

   struct kvk_op_alloc_desc_sets op = {
      .hdr = { .op = KVK_OP_ALLOC_DESC_SETS, .flags = 0, .size = 0 },
      .dev_id = dev->id,
      .pool_id = pool->id,
      .count = count,
      .has_var_counts = has_var_counts ? 1u : 0u,
   };
   ks_bb_append(&bb, &op, sizeof(op), inline_buf);

   uint32_t added_descs = 0;
   uint64_t added_bytes = 0;
   bool any_mutable = pool->has_mutable;
   for (uint32_t i = 0; i < count; i++) {
      KS_FROM_HANDLE(ks_descriptor_set_layout, dsl, pAllocateInfo->pSetLayouts[i]);
      uint32_t dsl_id = dsl ? dsl->id : KVK_ID_NONE;
      if (dsl) {
         added_descs += dsl->total_descs;
         if (dsl->has_mutable)
            any_mutable = true;
      }
      ks_bb_append(&bb, &dsl_id, sizeof(dsl_id), inline_buf);
   }

   for (uint32_t i = 0; i < count; i++) {
      struct ks_descriptor_set *set =
         vk_object_zalloc(&dev->vk, NULL, sizeof(*set),
                          VK_OBJECT_TYPE_DESCRIPTOR_SET);
      if (!set) {
         for (uint32_t j = 0; j < i; j++) {
            KS_FROM_HANDLE(ks_descriptor_set, prev, pDescriptorSets[j]);
            list_del(&prev->pool_link);
            ks_free_id(dev->ctx, prev->id);
            vk_object_free(&dev->vk, NULL, prev);
            pDescriptorSets[j] = VK_NULL_HANDLE;
         }
         ks_bb_fini(&bb, inline_buf);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      set->id = ks_alloc_id(dev->ctx);
      if (set->id == KVK_ID_NONE) {
         vk_object_free(&dev->vk, NULL, set);
         for (uint32_t j = 0; j < i; j++) {
            KS_FROM_HANDLE(ks_descriptor_set, prev, pDescriptorSets[j]);
            list_del(&prev->pool_link);
            ks_free_id(dev->ctx, prev->id);
            vk_object_free(&dev->vk, NULL, prev);
            pDescriptorSets[j] = VK_NULL_HANDLE;
         }
         ks_bb_fini(&bb, inline_buf);
         return vk_error(dev, VK_ERROR_OUT_OF_POOL_MEMORY);
      }

      KS_FROM_HANDLE(ks_descriptor_set_layout, dsl_i, pAllocateInfo->pSetLayouts[i]);
      set->desc_count = dsl_i ? dsl_i->total_descs : 0;
      uint64_t set_bytes = dsl_i ? dsl_i->non_var_bytes : 0;
      if (has_var_counts) {
         uint32_t vc = var_info->pDescriptorCounts[i];
         set->desc_count += vc;
         if (dsl_i && dsl_i->var_stride > 0)
            set_bytes += (uint64_t)dsl_i->var_stride * vc;
      }
      set->size_bytes = align64(set_bytes, KS_KK_MIN_CBUF_ALIGN);
      added_bytes += set->size_bytes;
      if (dsl_i)
         memcpy(set->imm_sampler_mask, dsl_i->imm_sampler_mask,
                sizeof(dsl_i->imm_sampler_mask));
      list_addtail(&set->pool_link, &pool->sets);
      pDescriptorSets[i] = ks_descriptor_set_to_handle(set);
      ks_bb_append(&bb, &set->id, sizeof(set->id), inline_buf);
   }

   if (has_var_counts) {
      for (uint32_t i = 0; i < count; i++) {
         uint32_t vc = var_info->pDescriptorCounts[i];
         added_descs += vc;
         ks_bb_append(&bb, &vc, sizeof(vc), inline_buf);
      }
   }

   if (bb.oom) {
      for (uint32_t i = 0; i < count; i++) {
         KS_FROM_HANDLE(ks_descriptor_set, s, pDescriptorSets[i]);
         list_del(&s->pool_link);
         ks_free_id(dev->ctx, s->id);
         vk_object_free(&dev->vk, NULL, s);
         pDescriptorSets[i] = VK_NULL_HANDLE;
      }
      ks_bb_fini(&bb, inline_buf);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   ((struct kvk_rec_hdr *)bb.data)->size = bb.size;

   /* Fall back to synchronous allocation only when KosmicKrisp's host pool
    * heap could actually exhaust or fragment. Fresh/reset pools behave as a
    * monotone bump allocator up to pool->capacity_bytes (<= host BO size);
    * pools with individual frees keep 15% headroom against fragmentation. */
   const bool need_sync =
      any_mutable ||
      (added_bytes > 0 &&
       ((pool->used_bytes + added_bytes > pool->capacity_bytes) ||
        (pool->ever_freed_sets > 0 &&
         ((pool->used_bytes + added_bytes > (pool->capacity_bytes * 85u) / 100u) ||
          (added_bytes > pool->capacity_bytes / 4u)))));

   if (need_sync) {
      struct kvk_reply_hdr rep = {0};
      uint32_t rep_bytes = 0;
      VkResult res = ks_call_sync(dev->ctx, bb.data, bb.size,
                                  &rep, sizeof(rep), &rep_bytes);
      ks_bb_fini(&bb, inline_buf);
      if (res != VK_SUCCESS) {
         for (uint32_t i = 0; i < count; i++) {
            KS_FROM_HANDLE(ks_descriptor_set, s, pDescriptorSets[i]);
            list_del(&s->pool_link);
            ks_free_id(dev->ctx, s->id);
            vk_object_free(&dev->vk, NULL, s);
            pDescriptorSets[i] = VK_NULL_HANDLE;
         }
         return res;
      }
      pool->alloc_sets += count;
      pool->used_descs += added_descs;
      pool->used_bytes += added_bytes;
      return VK_SUCCESS;
   }

   ks_call_async(dev->ctx, bb.data, bb.size, false);
   ks_bb_fini(&bb, inline_buf);
   pool->alloc_sets += count;
   pool->used_descs += added_descs;
   pool->used_bytes += added_bytes;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_FreeDescriptorSets(VkDevice _device,
                      VkDescriptorPool _descriptorPool,
                      uint32_t descriptorSetCount,
                      const VkDescriptorSet *pDescriptorSets)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_descriptor_pool, pool, _descriptorPool);

   if (descriptorSetCount == 0)
      return VK_SUCCESS;

   uint8_t inline_buf[256];
   struct ks_buf_builder bb;
   ks_bb_init(&bb, inline_buf, sizeof(inline_buf));

   struct kvk_op_free_desc_sets op = {
      .hdr = { .op = KVK_OP_FREE_DESC_SETS, .flags = 0, .size = 0 },
      .dev_id = dev->id,
      .pool_id = pool->id,
      .count = 0,
      .pad = 0,
   };
   ks_bb_append(&bb, &op, sizeof(op), inline_buf);

   uint32_t actual = 0;
   for (uint32_t i = 0; i < descriptorSetCount; i++) {
      KS_FROM_HANDLE(ks_descriptor_set, set, pDescriptorSets[i]);
      if (!set)
         continue;
      ks_bb_append(&bb, &set->id, sizeof(set->id), inline_buf);
      actual++;
   }

   /* Enqueue host free BEFORE freeing set IDs to avoid multi-threaded ID reuse races. */
   if (actual > 0 && !bb.oom) {
      struct kvk_op_free_desc_sets *hdr = (struct kvk_op_free_desc_sets *)bb.data;
      hdr->count = actual;
      hdr->hdr.size = bb.size;
      ks_call_async(dev->ctx, bb.data, bb.size, false);
   }
   ks_bb_fini(&bb, inline_buf);

   for (uint32_t i = 0; i < descriptorSetCount; i++) {
      KS_FROM_HANDLE(ks_descriptor_set, set, pDescriptorSets[i]);
      if (!set)
         continue;
      list_del(&set->pool_link);
      ks_free_id(dev->ctx, set->id);
      vk_object_free(&dev->vk, NULL, set);
      if (pool->alloc_sets > 0)
         pool->alloc_sets--;
      pool->used_descs = (pool->used_descs > set->desc_count)
                            ? (pool->used_descs - set->desc_count)
                            : 0;
      pool->used_bytes = (pool->used_bytes > set->size_bytes)
                            ? (pool->used_bytes - set->size_bytes)
                            : 0;
      pool->ever_freed_sets++;
   }
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ks_UpdateDescriptorSets(VkDevice _device,
                        uint32_t descriptorWriteCount,
                        const VkWriteDescriptorSet *pDescriptorWrites,
                        uint32_t descriptorCopyCount,
                        const VkCopyDescriptorSet *pDescriptorCopies)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   if (descriptorWriteCount == 0 && descriptorCopyCount == 0)
      return;

   uint8_t inline_buf[1024];
   struct ks_buf_builder bb;
   ks_bb_init(&bb, inline_buf, sizeof(inline_buf));

   struct kvk_op_update_desc_sets op = {
      .hdr = { .op = KVK_OP_UPDATE_DESC_SETS, .flags = 0, .size = 0 },
      .dev_id = dev->id,
      .write_count = descriptorWriteCount,
      .copy_count = descriptorCopyCount,
      .pad = 0,
   };
   ks_bb_append(&bb, &op, sizeof(op), inline_buf);

   for (uint32_t i = 0; i < descriptorWriteCount; i++) {
      const VkWriteDescriptorSet *w = &pDescriptorWrites[i];
      KS_FROM_HANDLE(ks_descriptor_set, dst, w->dstSet);
      uint32_t kind = ks_descriptor_payload_kind(w->descriptorType);

      struct kvk_write_desc_set kw = {
         .dst_set = dst ? dst->id : KVK_ID_NONE,
         .dst_binding = w->dstBinding,
         .dst_array_element = w->dstArrayElement,
         .descriptor_count = w->descriptorCount,
         .descriptor_type = w->descriptorType,
         .payload_kind = kind,
      };
      ks_bb_append(&bb, &kw, sizeof(kw), inline_buf);

      if (kind == 0) {
         bool imm_samp = dst && ks_imm_mask_test(dst->imm_sampler_mask, w->dstBinding);
         for (uint32_t j = 0; j < w->descriptorCount; j++) {
            struct kvk_desc_img_info kii =
               ks_pack_desc_img_info(w->descriptorType,
                                     w->pImageInfo ? &w->pImageInfo[j] : NULL,
                                     imm_samp);
            ks_bb_append(&bb, &kii, sizeof(kii), inline_buf);
         }
      } else if (kind == 1) {
         for (uint32_t j = 0; j < w->descriptorCount; j++) {
            struct kvk_desc_buf_info kbi = {0};
            if (w->pBufferInfo) {
               const VkDescriptorBufferInfo *bi = &w->pBufferInfo[j];
               KS_FROM_HANDLE(ks_buffer, buf, bi->buffer);
               kbi.buffer_id = buf ? buf->id : KVK_ID_NONE;
               kbi.offset = kosm_u64_make(bi->offset);
               kbi.range = kosm_u64_make(bi->range);
            }
            ks_bb_append(&bb, &kbi, sizeof(kbi), inline_buf);
         }
      } else {
         for (uint32_t j = 0; j < w->descriptorCount; j++) {
            uint32_t bv_id = KVK_ID_NONE;
            if (w->pTexelBufferView) {
               KS_FROM_HANDLE(ks_buffer_view, bv, w->pTexelBufferView[j]);
               bv_id = bv ? bv->id : KVK_ID_NONE;
            }
            ks_bb_append(&bb, &bv_id, sizeof(bv_id), inline_buf);
         }
      }
   }

   for (uint32_t i = 0; i < descriptorCopyCount; i++) {
      const VkCopyDescriptorSet *c = &pDescriptorCopies[i];
      KS_FROM_HANDLE(ks_descriptor_set, src, c->srcSet);
      KS_FROM_HANDLE(ks_descriptor_set, dst, c->dstSet);
      struct kvk_copy_desc_set kc = {
         .src_set = src ? src->id : KVK_ID_NONE,
         .src_binding = c->srcBinding,
         .src_array_element = c->srcArrayElement,
         .dst_set = dst ? dst->id : KVK_ID_NONE,
         .dst_binding = c->dstBinding,
         .dst_array_element = c->dstArrayElement,
         .descriptor_count = c->descriptorCount,
         .pad = 0,
      };
      ks_bb_append(&bb, &kc, sizeof(kc), inline_buf);
   }

   if (!bb.oom) {
      ((struct kvk_rec_hdr *)bb.data)->size = bb.size;
      ks_call_async(dev->ctx, bb.data, bb.size, false);
   }
   ks_bb_fini(&bb, inline_buf);
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_CreateDescriptorUpdateTemplate(
   VkDevice _device,
   const VkDescriptorUpdateTemplateCreateInfo *pCreateInfo,
   const VkAllocationCallbacks *pAllocator,
   VkDescriptorUpdateTemplate *pDescriptorUpdateTemplate)
{
   KS_FROM_HANDLE(ks_device, dev, _device);

   struct ks_descriptor_update_template *templ =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*templ),
                       VK_OBJECT_TYPE_DESCRIPTOR_UPDATE_TEMPLATE);
   if (!templ)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   templ->id = ks_alloc_id(dev->ctx);
   if (templ->id == KVK_ID_NONE) {
      vk_object_free(&dev->vk, pAllocator, templ);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   if (pCreateInfo->descriptorUpdateEntryCount > 0) {
      size_t sz = sizeof(VkDescriptorUpdateTemplateEntry) *
                  pCreateInfo->descriptorUpdateEntryCount;
      templ->entries = vk_alloc2(&dev->vk.alloc, pAllocator, sz, 8,
                                 VK_SYSTEM_ALLOCATION_SCOPE_OBJECT);
      if (!templ->entries) {
         ks_free_id(dev->ctx, templ->id);
         vk_object_free(&dev->vk, pAllocator, templ);
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }
      memcpy(templ->entries, pCreateInfo->pDescriptorUpdateEntries, sz);
      templ->entry_count = pCreateInfo->descriptorUpdateEntryCount;
   }

   templ->bind_point = pCreateInfo->pipelineBindPoint;

   uint32_t dsl_id = KVK_ID_NONE;
   if (pCreateInfo->templateType ==
       VK_DESCRIPTOR_UPDATE_TEMPLATE_TYPE_PUSH_DESCRIPTORS) {
      if (pCreateInfo->pipelineLayout != VK_NULL_HANDLE) {
         KS_FROM_HANDLE(ks_pipeline_layout, pl, pCreateInfo->pipelineLayout);
         if (pl && pCreateInfo->set < 32u)
            memcpy(templ->imm_sampler_mask, pl->set_imm_masks[pCreateInfo->set],
                   sizeof(templ->imm_sampler_mask));
      }
   } else {
      KS_FROM_HANDLE(ks_descriptor_set_layout, dsl, pCreateInfo->descriptorSetLayout);
      if (dsl) {
         dsl_id = dsl->id;
         memcpy(templ->imm_sampler_mask, dsl->imm_sampler_mask,
                sizeof(dsl->imm_sampler_mask));
      }
   }

   uint8_t inline_buf[1024];
   struct ks_buf_builder bb;
   ks_bb_init(&bb, inline_buf, sizeof(inline_buf));

   struct kvk_op_create_desc_template op = {
      .hdr = { .op = KVK_OP_CREATE_DESC_TEMPLATE,
               .flags = (uint16_t)pCreateInfo->pipelineBindPoint,
               .size = 0 },
      .dev_id = dev->id,
      .tmpl_id = templ->id,
      .dsl_id = dsl_id,
      .entry_count = templ->entry_count,
   };
   ks_bb_append(&bb, &op, sizeof(op), inline_buf);

   for (uint32_t i = 0; i < templ->entry_count; i++) {
      const VkDescriptorUpdateTemplateEntry *e = &templ->entries[i];
      struct kvk_desc_template_entry ke = {
         .dst_binding = e->dstBinding,
         .dst_array_element = e->dstArrayElement,
         .descriptor_count = e->descriptorCount,
         .descriptor_type = e->descriptorType,
         .payload_kind = ks_descriptor_payload_kind(e->descriptorType),
         .pad = 0,
      };
      ks_bb_append(&bb, &ke, sizeof(ke), inline_buf);
   }

   if (bb.oom) {
      ks_bb_fini(&bb, inline_buf);
      vk_free2(&dev->vk.alloc, pAllocator, templ->entries);
      ks_free_id(dev->ctx, templ->id);
      vk_object_free(&dev->vk, pAllocator, templ);
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
   }

   ((struct kvk_rec_hdr *)bb.data)->size = bb.size;
   ks_call_async(dev->ctx, bb.data, bb.size, false);
   ks_bb_fini(&bb, inline_buf);

   *pDescriptorUpdateTemplate = ks_descriptor_update_template_to_handle(templ);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ks_DestroyDescriptorUpdateTemplate(
   VkDevice _device,
   VkDescriptorUpdateTemplate _descriptorUpdateTemplate,
   const VkAllocationCallbacks *pAllocator)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_descriptor_update_template, templ, _descriptorUpdateTemplate);
   if (!templ)
      return;

   ks_send_destroy(dev->ctx, KVK_OP_DESTROY_DESC_TEMPLATE, dev->id, templ->id);
   ks_free_id(dev->ctx, templ->id);
   vk_free2(&dev->vk.alloc, pAllocator, templ->entries);
   vk_object_free(&dev->vk, pAllocator, templ);
}

VKAPI_ATTR void VKAPI_CALL
ks_UpdateDescriptorSetWithTemplate(
   VkDevice _device,
   VkDescriptorSet _descriptorSet,
   VkDescriptorUpdateTemplate _descriptorUpdateTemplate,
   const void *pData)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_descriptor_set, dst, _descriptorSet);
   KS_FROM_HANDLE(ks_descriptor_update_template, templ, _descriptorUpdateTemplate);
   if (!templ || templ->entry_count == 0)
      return;

   const uint8_t *src_bytes = (const uint8_t *)pData;
   uint8_t inline_buf[1024];
   struct ks_buf_builder bb;
   ks_bb_init(&bb, inline_buf, sizeof(inline_buf));

   struct kvk_op_update_desc_template op = {
      .hdr = { .op = KVK_OP_UPDATE_DESC_TEMPLATE, .flags = 0, .size = 0 },
      .dev_id = dev->id,
      .dst_set = dst ? dst->id : KVK_ID_NONE,
      .tmpl_id = templ->id,
      .pad = 0,
   };
   ks_bb_append(&bb, &op, sizeof(op), inline_buf);

   for (uint32_t i = 0; i < templ->entry_count; i++) {
      const VkDescriptorUpdateTemplateEntry *e = &templ->entries[i];
      uint32_t kind = ks_descriptor_payload_kind(e->descriptorType);

      bool imm_samp = ks_imm_mask_test(templ->imm_sampler_mask, e->dstBinding) ||
                      (dst && ks_imm_mask_test(dst->imm_sampler_mask, e->dstBinding));
      for (uint32_t j = 0; j < e->descriptorCount; j++) {
         const uint8_t *elem = src_bytes + e->offset + (size_t)j * e->stride;
         if (kind == 0) {
            struct kvk_desc_img_info kii = ks_pack_desc_img_info(
               e->descriptorType, (const VkDescriptorImageInfo *)elem, imm_samp);
            ks_bb_append(&bb, &kii, sizeof(kii), inline_buf);
         } else if (kind == 1) {
            const VkDescriptorBufferInfo *bi = (const VkDescriptorBufferInfo *)elem;
            KS_FROM_HANDLE(ks_buffer, buf, bi->buffer);
            struct kvk_desc_buf_info kbi = {
               .buffer_id = buf ? buf->id : KVK_ID_NONE,
               .pad = 0,
               .offset = kosm_u64_make(bi->offset),
               .range = kosm_u64_make(bi->range),
            };
            ks_bb_append(&bb, &kbi, sizeof(kbi), inline_buf);
         } else {
            const VkBufferView *bv_ptr = (const VkBufferView *)elem;
            KS_FROM_HANDLE(ks_buffer_view, bv, *bv_ptr);
            uint32_t bv_id = bv ? bv->id : KVK_ID_NONE;
            ks_bb_append(&bb, &bv_id, sizeof(bv_id), inline_buf);
         }
      }
   }

   if (!bb.oom) {
      ((struct kvk_rec_hdr *)bb.data)->size = bb.size;
      ks_call_async(dev->ctx, bb.data, bb.size, false);
   }
   ks_bb_fini(&bb, inline_buf);
}
