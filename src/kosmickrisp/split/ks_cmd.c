/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#include "ks_private.h"

#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------------
 * Lock-free chunk writer helpers
 * ------------------------------------------------------------------------ */

static void
ks_cb_note_query_op(struct ks_command_buffer *cb, struct ks_query_pool *qp,
                    uint32_t first_query, uint32_t query_count, uint8_t is_reset)
{
   if (!qp || !qp->shadow || query_count == 0)
      return;
   unsigned n = util_dynarray_num_elements(&cb->query_ops, struct ks_cb_query_op);
   if (n > 0) {
      struct ks_cb_query_op *last =
         util_dynarray_element(&cb->query_ops, struct ks_cb_query_op, n - 1);
      if (last->pool == qp && last->is_reset == is_reset &&
          last->first_query + last->query_count == first_query) {
         last->query_count += query_count;
         return;
      }
   }
   struct ks_cb_query_op op = {
      .pool = qp,
      .first_query = first_query,
      .query_count = query_count,
      .is_reset = is_reset,
   };
   util_dynarray_append(&cb->query_ops, op);
}

static void
ks_cb_release_chunks(struct ks_command_buffer *cb, bool keep_first)
{
   struct ks_ctx *ctx = cb->dev->ctx;
   if (cb->chunk_count == 0)
      return;

   uint64_t wait_pos = cb->last_submit_pos;
   if (cb->used_in_primary) {
      uint64_t head = KS_LOAD_ACQ(&ctx->head);
      if (head > wait_pos)
         wait_pos = head;
   }

   bool host_done = (wait_pos == 0) ||
                    (KS_LOAD_ACQ(&ctx->hdr->consumed) >= wait_pos);

   if (keep_first && host_done) {
      for (uint32_t i = 1; i < cb->chunk_count; i++)
         ks_chunk_free(ctx, &cb->chunks[i], 0);
      cb->chunk_count = 1;
      cb->cur = (uint32_t *)cb->chunks[0].cpu;
      cb->end = (uint32_t *)(cb->chunks[0].cpu + cb->chunks[0].size - KS_CHUNK_TAIL_RESERVE);
      cb->last_submit_pos = 0;
      cb->used_in_primary = false;
      return;
   }

   uint64_t retire_pos = host_done ? 0 : wait_pos;
   for (uint32_t i = 0; i < cb->chunk_count; i++)
      ks_chunk_free(ctx, &cb->chunks[i], retire_pos);
   cb->chunk_count = 0;
   cb->cur = NULL;
   cb->end = NULL;
   cb->last_submit_pos = 0;
   cb->used_in_primary = false;
}

static bool
ks_cb_append_chunk(struct ks_command_buffer *cb, bool small,
                   struct ks_chunk_ref *out_ref)
{
   if (cb->chunk_count >= cb->chunk_cap) {
      uint32_t new_cap = cb->chunk_cap ? cb->chunk_cap * 2 : 4;
      struct ks_chunk_ref *nc = realloc(cb->chunks, sizeof(*nc) * new_cap);
      if (!nc) {
         cb->oom = true;
         return false;
      }
      cb->chunks = nc;
      cb->chunk_cap = new_cap;
   }

   struct ks_chunk_ref ref;
   int ret = small ? ks_chunk_alloc_small(cb->dev->ctx, &ref)
                   : ks_chunk_alloc(cb->dev->ctx, &ref);
   if (ret != 0) {
      cb->oom = true;
      return false;
   }

   cb->chunks[cb->chunk_count++] = ref;
   if (out_ref)
      *out_ref = ref;
   return true;
}

static uint32_t *
ks_cmd_grow(struct ks_command_buffer *cb, uint32_t words)
{
   if (cb->oom)
      return NULL;
   if (words > (KS_CHUNK_SIZE - KS_CHUNK_TAIL_RESERVE) / 4u) {
      cb->oom = true;
      return NULL;
   }

   struct ks_chunk_ref next;
   if (!ks_cb_append_chunk(cb, false, &next))
      return NULL;

   if (cb->cur) {
      struct kvk_cmd_jump jmp = {
         .hdr = KVK_CMD_HDR(KVK_CMD_JUMP, 3, 0),
         .next = { .region = next.region_id, .offset = next.offset },
      };
      memcpy(cb->cur, &jmp, sizeof(jmp));
   }

   cb->cur = (uint32_t *)next.cpu;
   cb->end = (uint32_t *)(next.cpu + next.size - KS_CHUNK_TAIL_RESERVE);

   uint32_t *p = cb->cur;
   cb->cur += words;
   return p;
}

static inline uint32_t *
ks_cmd_reserve(struct ks_command_buffer *cb, uint32_t words)
{
   if (likely(cb->cur && (size_t)(cb->end - cb->cur) >= (size_t)words)) {
      uint32_t *p = cb->cur;
      cb->cur += words;
      return p;
   }
   return ks_cmd_grow(cb, words);
}

/* Reserve a command packet of `logical_words` (including its 1-word header).
 * Automatically emits an extended-length header (words=0 + ext_words) when
 * logical_words > 4095 so 12-bit KVK_CMD_WORDS can never wrap around.
 * Writes p[0] (and p[1] if extended) and returns pointer to payload word 1
 * (the field immediately following hdr in the wire struct). */
static inline uint32_t *
ks_cmd_reserve_hdr(struct ks_command_buffer *cb, uint32_t op,
                   uint32_t logical_words, uint32_t arg)
{
   if (likely(logical_words <= 4095u)) {
      uint32_t *p = ks_cmd_reserve(cb, logical_words);
      if (!p)
         return NULL;
      p[0] = KVK_CMD_HDR(op, logical_words, arg);
      return p + 1;
   }
   uint32_t ext_words = logical_words + 1u;
   uint32_t *p = ks_cmd_reserve(cb, ext_words);
   if (!p)
      return NULL;
   p[0] = KVK_CMD_HDR(op, 0u, arg);
   p[1] = ext_words;
   return p + 2;
}

static inline uint32_t
ks_f2u(float f)
{
   uint32_t u;
   memcpy(&u, &f, sizeof(u));
   return u;
}

/* ------------------------------------------------------------------------
 * Command Pool & Command Buffer Lifecycle
 * ------------------------------------------------------------------------ */

VKAPI_ATTR VkResult VKAPI_CALL
ks_CreateCommandPool(VkDevice _device,
                     const VkCommandPoolCreateInfo *pCreateInfo,
                     const VkAllocationCallbacks *pAllocator,
                     VkCommandPool *pCommandPool)
{
   KS_FROM_HANDLE(ks_device, dev, _device);

   struct ks_command_pool *pool =
      vk_object_zalloc(&dev->vk, pAllocator, sizeof(*pool),
                       VK_OBJECT_TYPE_COMMAND_POOL);
   if (!pool)
      return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);

   pool->flags = pCreateInfo->flags;
   list_inithead(&pool->cmd_buffers);

   *pCommandPool = ks_command_pool_to_handle(pool);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ks_DestroyCommandPool(VkDevice _device,
                      VkCommandPool _commandPool,
                      const VkAllocationCallbacks *pAllocator)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_command_pool, pool, _commandPool);
   if (!pool)
      return;

   list_for_each_entry_safe(struct ks_command_buffer, cb, &pool->cmd_buffers, pool_link) {
      ks_cb_release_chunks(cb, false);
      util_dynarray_fini(&cb->query_ops);
      free(cb->chunks);
      list_del(&cb->pool_link);
      vk_object_free(&dev->vk, NULL, cb);
   }

   vk_object_free(&dev->vk, pAllocator, pool);
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_ResetCommandPool(VkDevice _device,
                    VkCommandPool _commandPool,
                    VkCommandPoolResetFlags flags)
{
   KS_FROM_HANDLE(ks_command_pool, pool, _commandPool);
   bool release = (flags & VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT) != 0;

   list_for_each_entry(struct ks_command_buffer, cb, &pool->cmd_buffers, pool_link) {
      ks_cb_release_chunks(cb, !release);
      util_dynarray_clear(&cb->query_ops);
      cb->cur_view_count = 1u;
      cb->recording = false;
      cb->ended = false;
      cb->oom = false;
   }
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ks_TrimCommandPool(VkDevice _device,
                   VkCommandPool _commandPool,
                   VkCommandPoolTrimFlags flags)
{
   KS_FROM_HANDLE(ks_command_pool, pool, _commandPool);
   list_for_each_entry(struct ks_command_buffer, cb, &pool->cmd_buffers, pool_link) {
      if (!cb->recording && !cb->ended)
         ks_cb_release_chunks(cb, false);
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_AllocateCommandBuffers(VkDevice _device,
                          const VkCommandBufferAllocateInfo *pAllocateInfo,
                          VkCommandBuffer *pCommandBuffers)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   KS_FROM_HANDLE(ks_command_pool, pool, pAllocateInfo->commandPool);

   uint32_t count = pAllocateInfo->commandBufferCount;
   for (uint32_t i = 0; i < count; i++) {
      struct ks_command_buffer *cb =
         vk_object_zalloc(&dev->vk, NULL, sizeof(*cb),
                          VK_OBJECT_TYPE_COMMAND_BUFFER);
      if (!cb) {
         for (uint32_t j = 0; j < i; j++) {
            KS_FROM_HANDLE(ks_command_buffer, prev, pCommandBuffers[j]);
            list_del(&prev->pool_link);
            vk_object_free(&dev->vk, NULL, prev);
            pCommandBuffers[j] = VK_NULL_HANDLE;
         }
         return vk_error(dev, VK_ERROR_OUT_OF_HOST_MEMORY);
      }

      cb->dev = dev;
      cb->pool = pool;
      cb->level = pAllocateInfo->level;
      cb->query_ops = UTIL_DYNARRAY_INIT;
      cb->cur_view_count = 1u;
      list_addtail(&cb->pool_link, &pool->cmd_buffers);
      pCommandBuffers[i] = ks_command_buffer_to_handle(cb);
   }

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ks_FreeCommandBuffers(VkDevice _device,
                      VkCommandPool _commandPool,
                      uint32_t commandBufferCount,
                      const VkCommandBuffer *pCommandBuffers)
{
   KS_FROM_HANDLE(ks_device, dev, _device);
   for (uint32_t i = 0; i < commandBufferCount; i++) {
      KS_FROM_HANDLE(ks_command_buffer, cb, pCommandBuffers[i]);
      if (!cb)
         continue;
      ks_cb_release_chunks(cb, false);
      util_dynarray_fini(&cb->query_ops);
      free(cb->chunks);
      list_del(&cb->pool_link);
      vk_object_free(&dev->vk, NULL, cb);
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_BeginCommandBuffer(VkCommandBuffer _commandBuffer,
                      const VkCommandBufferBeginInfo *pBeginInfo)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);

   ks_cb_release_chunks(cb, true);
   util_dynarray_clear(&cb->query_ops);
   cb->cur_view_count = 1u;
   cb->oom = false;
   cb->ended = false;
   cb->usage_flags = pBeginInfo ? pBeginInfo->flags : 0;

   if (cb->chunk_count == 0) {
      struct ks_chunk_ref first;
      if (!ks_cb_append_chunk(cb, true, &first))
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      cb->cur = (uint32_t *)first.cpu;
      cb->end = (uint32_t *)(first.cpu + first.size - KS_CHUNK_TAIL_RESERVE);
   }

   cb->recording = true;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_EndCommandBuffer(VkCommandBuffer _commandBuffer)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);

   if (!cb->oom && cb->cur) {
      *cb->cur++ = KVK_CMD_HDR(KVK_CMD_END, 1, 0);
   }
   cb->recording = false;
   cb->ended = true;
   return cb->oom ? VK_ERROR_OUT_OF_HOST_MEMORY : VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_ResetCommandBuffer(VkCommandBuffer _commandBuffer,
                      VkCommandBufferResetFlags flags)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   bool release = (flags & VK_COMMAND_BUFFER_RESET_RELEASE_RESOURCES_BIT) != 0;

   ks_cb_release_chunks(cb, !release);
   util_dynarray_clear(&cb->query_ops);
   cb->cur_view_count = 1u;
   cb->recording = false;
   cb->ended = false;
   cb->oom = false;
   return VK_SUCCESS;
}

/* ------------------------------------------------------------------------
 * Secondary Command Buffers
 * ------------------------------------------------------------------------ */

VKAPI_ATTR void VKAPI_CALL
ks_CmdExecuteCommands(VkCommandBuffer _commandBuffer,
                      uint32_t commandBufferCount,
                      const VkCommandBuffer *pCommandBuffers)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);

   for (uint32_t i = 0; i < commandBufferCount; i++) {
      KS_FROM_HANDLE(ks_command_buffer, sec, pCommandBuffers[i]);
      if (!sec || sec->chunk_count == 0)
         continue;
      uint32_t *p = ks_cmd_reserve(cb, 3);
      if (!p)
         return;
      struct kvk_cmd_jump call = {
         .hdr = KVK_CMD_HDR(KVK_CMD_CALL_SECONDARY, 3, 0),
         .next = { .region = sec->chunks[0].region_id, .offset = sec->chunks[0].offset },
      };
      memcpy(p, &call, sizeof(call));
      sec->used_in_primary = true;
      util_dynarray_foreach(&sec->query_ops, struct ks_cb_query_op, qop)
         ks_cb_note_query_op(cb, qop->pool, qop->first_query, qop->query_count, qop->is_reset);
   }
}

/* ------------------------------------------------------------------------
 * Binding & State Commands
 * ------------------------------------------------------------------------ */

VKAPI_ATTR void VKAPI_CALL
ks_CmdBindPipeline(VkCommandBuffer _commandBuffer,
                   VkPipelineBindPoint pipelineBindPoint,
                   VkPipeline _pipeline)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_pipeline, pipe, _pipeline);

   uint32_t *p = ks_cmd_reserve(cb, 2);
   if (!p)
      return;
   struct kvk_cmd_bind_pipeline cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_BIND_PIPELINE, 2, (uint32_t)pipelineBindPoint),
      .pipe_id = pipe ? pipe->id : KVK_ID_NONE,
   };
   memcpy(p, &cmd, sizeof(cmd));
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdBindDescriptorSets(VkCommandBuffer _commandBuffer,
                         VkPipelineBindPoint pipelineBindPoint,
                         VkPipelineLayout _layout,
                         uint32_t firstSet,
                         uint32_t descriptorSetCount,
                         const VkDescriptorSet *pDescriptorSets,
                         uint32_t dynamicOffsetCount,
                         const uint32_t *pDynamicOffsets)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_pipeline_layout, layout, _layout);

   uint32_t words = 3u + descriptorSetCount + dynamicOffsetCount;
   uint32_t *p = ks_cmd_reserve(cb, words);
   if (!p)
      return;

   struct kvk_cmd_bind_ds cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_BIND_DESC_SETS, words, (uint32_t)pipelineBindPoint),
      .layout_id = layout ? layout->id : KVK_ID_NONE,
      .first_set = (uint8_t)firstSet,
      .set_count = (uint8_t)descriptorSetCount,
      .dyn_count = (uint16_t)dynamicOffsetCount,
   };
   memcpy(p, &cmd, sizeof(cmd));
   uint32_t *out = p + 3;
   for (uint32_t i = 0; i < descriptorSetCount; i++) {
      KS_FROM_HANDLE(ks_descriptor_set, set, pDescriptorSets[i]);
      *out++ = set ? set->id : KVK_ID_NONE;
   }
   if (dynamicOffsetCount > 0)
      memcpy(out, pDynamicOffsets, dynamicOffsetCount * sizeof(uint32_t));
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdBindVertexBuffers(VkCommandBuffer _commandBuffer,
                        uint32_t firstBinding,
                        uint32_t bindingCount,
                        const VkBuffer *pBuffers,
                        const VkDeviceSize *pOffsets)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);

   uint32_t done = 0;
   while (done < bindingCount) {
      uint32_t first = firstBinding + done;
      uint32_t n = MIN2(bindingCount - done, 31u);
      uint32_t words = 1u + n * 3u;
      uint32_t *p = ks_cmd_reserve(cb, words);
      if (!p)
         return;

      uint32_t arg = (first & 0x1fu) | ((n & 0x1fu) << 5);
      p[0] = KVK_CMD_HDR(KVK_CMD_BIND_VERTEX_BUFFERS, words, arg);

      struct kvk_cmd_vb_entry *entries = (struct kvk_cmd_vb_entry *)(p + 1);
      for (uint32_t i = 0; i < n; i++) {
         KS_FROM_HANDLE(ks_buffer, buf, pBuffers[done + i]);
         entries[i].buf_id = buf ? buf->id : KVK_ID_NONE;
         entries[i].offset = kosm_u64_make(pOffsets[done + i]);
      }
      done += n;
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdBindVertexBuffers2(VkCommandBuffer _commandBuffer,
                         uint32_t firstBinding,
                         uint32_t bindingCount,
                         const VkBuffer *pBuffers,
                         const VkDeviceSize *pOffsets,
                         const VkDeviceSize *pSizes,
                         const VkDeviceSize *pStrides)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);

   uint32_t done = 0;
   while (done < bindingCount) {
      uint32_t first = firstBinding + done;
      uint32_t n = MIN2(bindingCount - done, 31u);
      uint32_t words = 1u + n * (uint32_t)(sizeof(struct kvk_cmd_vb2_entry) / 4u);
      uint32_t *p = ks_cmd_reserve(cb, words);
      if (!p)
         return;

      uint32_t arg = (first & 0x1fu) | ((n & 0x1fu) << 5);
      p[0] = KVK_CMD_HDR(KVK_CMD_BIND_VERTEX_BUFFERS2, words, arg);

      struct kvk_cmd_vb2_entry *entries = (struct kvk_cmd_vb2_entry *)(p + 1);
      uint32_t flags = (pSizes ? 1u : 0u) | (pStrides ? 2u : 0u);
      for (uint32_t i = 0; i < n; i++) {
         KS_FROM_HANDLE(ks_buffer, buf, pBuffers[done + i]);
         entries[i].buf_id = buf ? buf->id : KVK_ID_NONE;
         entries[i].flags = flags;
         entries[i].offset = kosm_u64_make(pOffsets[done + i]);
         entries[i].size = kosm_u64_make(pSizes ? pSizes[done + i] : 0ull);
         entries[i].stride = kosm_u64_make(pStrides ? pStrides[done + i] : 0ull);
      }
      done += n;
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdBindIndexBuffer(VkCommandBuffer _commandBuffer,
                      VkBuffer _buffer,
                      VkDeviceSize offset,
                      VkIndexType indexType)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_buffer, buf, _buffer);

   uint32_t *p = ks_cmd_reserve(cb, 4);
   if (!p)
      return;
   struct kvk_cmd_bind_ib cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_BIND_INDEX_BUFFER, 4, (uint32_t)indexType),
      .buf_id = buf ? buf->id : KVK_ID_NONE,
      .offset = kosm_u64_make(offset),
   };
   memcpy(p, &cmd, sizeof(cmd));
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdBindIndexBuffer2(VkCommandBuffer _commandBuffer,
                       VkBuffer _buffer,
                       VkDeviceSize offset,
                       VkDeviceSize size,
                       VkIndexType indexType)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_buffer, buf, _buffer);

   uint32_t *p = ks_cmd_reserve(cb, 7);
   if (!p)
      return;
   struct kvk_cmd_bind_ib2 cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_BIND_INDEX_BUFFER2, 7, 0),
      .buf_id = buf ? buf->id : KVK_ID_NONE,
      .index_type = (uint32_t)indexType,
      .offset = kosm_u64_make(offset),
      .size = kosm_u64_make(size),
   };
   memcpy(p, &cmd, sizeof(cmd));
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetViewport(VkCommandBuffer _commandBuffer,
                  uint32_t firstViewport,
                  uint32_t viewportCount,
                  const VkViewport *pViewports)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);

   uint32_t done = 0;
   while (done < viewportCount) {
      uint32_t first = firstViewport + done;
      uint32_t n = MIN2(viewportCount - done, 16u);
      uint32_t words = 1u + n * 6u;
      uint32_t *p = ks_cmd_reserve(cb, words);
      if (!p)
         return;

      uint32_t arg = (first & 0x1fu) | ((n & 0x1fu) << 5);
      p[0] = KVK_CMD_HDR(KVK_CMD_SET_VIEWPORT, words, arg);

      struct kvk_viewport *vps = (struct kvk_viewport *)(p + 1);
      for (uint32_t i = 0; i < n; i++) {
         const VkViewport *v = &pViewports[done + i];
         vps[i] = (struct kvk_viewport){
            .x = v->x, .y = v->y,
            .width = v->width, .height = v->height,
            .min_depth = v->minDepth, .max_depth = v->maxDepth,
         };
      }
      done += n;
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetViewportWithCount(VkCommandBuffer _commandBuffer,
                           uint32_t viewportCount,
                           const VkViewport *pViewports)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);

   uint32_t n = MIN2(viewportCount, 32u);
   uint32_t words = 1u + n * 6u;
   uint32_t *p = ks_cmd_reserve(cb, words);
   if (!p)
      return;

   p[0] = KVK_CMD_HDR(KVK_CMD_SET_VIEWPORT_WITH_COUNT, words, n);
   struct kvk_viewport *vps = (struct kvk_viewport *)(p + 1);
   for (uint32_t i = 0; i < n; i++) {
      const VkViewport *v = &pViewports[i];
      vps[i] = (struct kvk_viewport){
         .x = v->x, .y = v->y,
         .width = v->width, .height = v->height,
         .min_depth = v->minDepth, .max_depth = v->maxDepth,
      };
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetScissor(VkCommandBuffer _commandBuffer,
                 uint32_t firstScissor,
                 uint32_t scissorCount,
                 const VkRect2D *pScissors)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);

   uint32_t done = 0;
   while (done < scissorCount) {
      uint32_t first = firstScissor + done;
      uint32_t n = MIN2(scissorCount - done, 16u);
      uint32_t words = 1u + n * 4u;
      uint32_t *p = ks_cmd_reserve(cb, words);
      if (!p)
         return;

      uint32_t arg = (first & 0x1fu) | ((n & 0x1fu) << 5);
      p[0] = KVK_CMD_HDR(KVK_CMD_SET_SCISSOR, words, arg);

      struct kvk_rect2d *rects = (struct kvk_rect2d *)(p + 1);
      for (uint32_t i = 0; i < n; i++) {
         const VkRect2D *r = &pScissors[done + i];
         rects[i] = (struct kvk_rect2d){
            .x = r->offset.x, .y = r->offset.y,
            .width = r->extent.width, .height = r->extent.height,
         };
      }
      done += n;
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetScissorWithCount(VkCommandBuffer _commandBuffer,
                          uint32_t scissorCount,
                          const VkRect2D *pScissors)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);

   uint32_t n = MIN2(scissorCount, 32u);
   uint32_t words = 1u + n * 4u;
   uint32_t *p = ks_cmd_reserve(cb, words);
   if (!p)
      return;

   p[0] = KVK_CMD_HDR(KVK_CMD_SET_SCISSOR_WITH_COUNT, words, n);
   struct kvk_rect2d *rects = (struct kvk_rect2d *)(p + 1);
   for (uint32_t i = 0; i < n; i++) {
      const VkRect2D *r = &pScissors[i];
      rects[i] = (struct kvk_rect2d){
         .x = r->offset.x, .y = r->offset.y,
         .width = r->extent.width, .height = r->extent.height,
      };
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdPushConstants(VkCommandBuffer _commandBuffer,
                    VkPipelineLayout _layout,
                    VkShaderStageFlags stageFlags,
                    uint32_t offset,
                    uint32_t size,
                    const void *pValues)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_pipeline_layout, layout, _layout);

   uint32_t data_words = (size + 3u) / 4u;
   uint32_t words = 4u + data_words;
   uint32_t *p = ks_cmd_reserve(cb, words);
   if (!p)
      return;

   struct kvk_cmd_push_constants cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_PUSH_CONSTANTS, words, 0),
      .layout_id = layout ? layout->id : KVK_ID_NONE,
      .stage_flags = stageFlags,
      .offset = (uint16_t)offset,
      .size = (uint16_t)size,
   };
   memcpy(p, &cmd, sizeof(cmd));
   if (size > 0) {
      p[4 + data_words - 1] = 0;
      memcpy(p + 4, pValues, size);
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetLineWidth(VkCommandBuffer _commandBuffer, float lineWidth)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   uint32_t *p = ks_cmd_reserve(cb, 2);
   if (!p)
      return;
   p[0] = KVK_CMD_HDR(KVK_CMD_SET_LINE_WIDTH, 2, 0);
   p[1] = ks_f2u(lineWidth);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetDepthBias(VkCommandBuffer _commandBuffer,
                   float depthBiasConstantFactor,
                   float depthBiasClamp,
                   float depthBiasSlopeFactor)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   uint32_t *p = ks_cmd_reserve(cb, 4);
   if (!p)
      return;
   p[0] = KVK_CMD_HDR(KVK_CMD_SET_DEPTH_BIAS, 4, 0);
   p[1] = ks_f2u(depthBiasConstantFactor);
   p[2] = ks_f2u(depthBiasClamp);
   p[3] = ks_f2u(depthBiasSlopeFactor);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetBlendConstants(VkCommandBuffer _commandBuffer,
                        const float blendConstants[4])
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   uint32_t *p = ks_cmd_reserve(cb, 5);
   if (!p)
      return;
   p[0] = KVK_CMD_HDR(KVK_CMD_SET_BLEND_CONSTANTS, 5, 0);
   memcpy(p + 1, blendConstants, 16);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetDepthBounds(VkCommandBuffer _commandBuffer,
                     float minDepthBounds,
                     float maxDepthBounds)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   uint32_t *p = ks_cmd_reserve(cb, 3);
   if (!p)
      return;
   p[0] = KVK_CMD_HDR(KVK_CMD_SET_DEPTH_BOUNDS, 3, 0);
   p[1] = ks_f2u(minDepthBounds);
   p[2] = ks_f2u(maxDepthBounds);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetStencilCompareMask(VkCommandBuffer _commandBuffer,
                            VkStencilFaceFlags faceMask,
                            uint32_t compareMask)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   uint32_t *p = ks_cmd_reserve(cb, 2);
   if (!p)
      return;
   p[0] = KVK_CMD_HDR(KVK_CMD_SET_STENCIL_COMPARE_MASK, 2, faceMask);
   p[1] = compareMask;
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetStencilWriteMask(VkCommandBuffer _commandBuffer,
                          VkStencilFaceFlags faceMask,
                          uint32_t writeMask)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   uint32_t *p = ks_cmd_reserve(cb, 2);
   if (!p)
      return;
   p[0] = KVK_CMD_HDR(KVK_CMD_SET_STENCIL_WRITE_MASK, 2, faceMask);
   p[1] = writeMask;
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetStencilReference(VkCommandBuffer _commandBuffer,
                          VkStencilFaceFlags faceMask,
                          uint32_t reference)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   uint32_t *p = ks_cmd_reserve(cb, 2);
   if (!p)
      return;
   p[0] = KVK_CMD_HDR(KVK_CMD_SET_STENCIL_REFERENCE, 2, faceMask);
   p[1] = reference;
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetCullMode(VkCommandBuffer _commandBuffer, VkCullModeFlags cullMode)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   uint32_t *p = ks_cmd_reserve(cb, 1);
   if (!p)
      return;
   p[0] = KVK_CMD_HDR(KVK_CMD_SET_CULL_MODE, 1, cullMode);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetFrontFace(VkCommandBuffer _commandBuffer, VkFrontFace frontFace)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   uint32_t *p = ks_cmd_reserve(cb, 1);
   if (!p)
      return;
   p[0] = KVK_CMD_HDR(KVK_CMD_SET_FRONT_FACE, 1, (uint32_t)frontFace);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetPrimitiveTopology(VkCommandBuffer _commandBuffer,
                           VkPrimitiveTopology primitiveTopology)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   uint32_t *p = ks_cmd_reserve(cb, 1);
   if (!p)
      return;
   p[0] = KVK_CMD_HDR(KVK_CMD_SET_PRIMITIVE_TOPOLOGY, 1, (uint32_t)primitiveTopology);
}

static inline void
ks_emit_cmd_u32(struct ks_command_buffer *cb, uint32_t op, uint32_t val)
{
   uint32_t *p = ks_cmd_reserve(cb, 2);
   if (!p)
      return;
   p[0] = KVK_CMD_HDR(op, 2, val & 0x3ffu);
   p[1] = val;
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetDepthTestEnable(VkCommandBuffer _commandBuffer, VkBool32 depthTestEnable)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   ks_emit_cmd_u32(cb, KVK_CMD_SET_DEPTH_TEST_ENABLE, depthTestEnable ? 1u : 0u);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetDepthWriteEnable(VkCommandBuffer _commandBuffer, VkBool32 depthWriteEnable)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   ks_emit_cmd_u32(cb, KVK_CMD_SET_DEPTH_WRITE_ENABLE, depthWriteEnable ? 1u : 0u);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetDepthCompareOp(VkCommandBuffer _commandBuffer, VkCompareOp depthCompareOp)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   ks_emit_cmd_u32(cb, KVK_CMD_SET_DEPTH_COMPARE_OP, (uint32_t)depthCompareOp);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetDepthBoundsTestEnable(VkCommandBuffer _commandBuffer,
                               VkBool32 depthBoundsTestEnable)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   ks_emit_cmd_u32(cb, KVK_CMD_SET_DEPTH_BOUNDS_TEST_ENABLE,
                   depthBoundsTestEnable ? 1u : 0u);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetStencilTestEnable(VkCommandBuffer _commandBuffer, VkBool32 stencilTestEnable)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   ks_emit_cmd_u32(cb, KVK_CMD_SET_STENCIL_TEST_ENABLE, stencilTestEnable ? 1u : 0u);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetStencilOp(VkCommandBuffer _commandBuffer,
                   VkStencilFaceFlags faceMask,
                   VkStencilOp failOp,
                   VkStencilOp passOp,
                   VkStencilOp depthFailOp,
                   VkCompareOp compareOp)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   uint32_t *p = ks_cmd_reserve(cb, 6);
   if (!p)
      return;
   struct kvk_cmd_set_stencil_op cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_SET_STENCIL_OP, 6, faceMask & 0x3ffu),
      .fail_op = (uint32_t)failOp,
      .pass_op = (uint32_t)passOp,
      .depth_fail_op = (uint32_t)depthFailOp,
      .compare_op = (uint32_t)compareOp,
      .pad = 0,
   };
   memcpy(p, &cmd, sizeof(cmd));
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetRasterizerDiscardEnable(VkCommandBuffer _commandBuffer,
                                 VkBool32 rasterizerDiscardEnable)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   ks_emit_cmd_u32(cb, KVK_CMD_SET_RASTERIZER_DISCARD_ENABLE,
                   rasterizerDiscardEnable ? 1u : 0u);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetDepthBiasEnable(VkCommandBuffer _commandBuffer, VkBool32 depthBiasEnable)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   ks_emit_cmd_u32(cb, KVK_CMD_SET_DEPTH_BIAS_ENABLE, depthBiasEnable ? 1u : 0u);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetPrimitiveRestartEnable(VkCommandBuffer _commandBuffer,
                                VkBool32 primitiveRestartEnable)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   ks_emit_cmd_u32(cb, KVK_CMD_SET_PRIMITIVE_RESTART_ENABLE,
                   primitiveRestartEnable ? 1u : 0u);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetPatchControlPointsEXT(VkCommandBuffer _commandBuffer,
                               uint32_t patchControlPoints)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   ks_emit_cmd_u32(cb, KVK_CMD_SET_PATCH_CONTROL_POINTS, patchControlPoints);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetLogicOpEXT(VkCommandBuffer _commandBuffer, VkLogicOp logicOp)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   ks_emit_cmd_u32(cb, KVK_CMD_SET_LOGIC_OP, (uint32_t)logicOp);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetColorWriteEnableEXT(VkCommandBuffer _commandBuffer,
                             uint32_t attachmentCount,
                             const VkBool32 *pColorWriteEnables)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   uint32_t n = MIN2(attachmentCount, 32u);
   uint32_t words = 1u + n;
   uint32_t *p = ks_cmd_reserve(cb, words);
   if (!p)
      return;
   p[0] = KVK_CMD_HDR(KVK_CMD_SET_COLOR_WRITE_ENABLE, words, n);
   for (uint32_t i = 0; i < n; i++)
      p[1 + i] = pColorWriteEnables[i] ? 1u : 0u;
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetPolygonModeEXT(VkCommandBuffer _commandBuffer, VkPolygonMode polygonMode)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   ks_emit_cmd_u32(cb, KVK_CMD_SET_POLYGON_MODE, (uint32_t)polygonMode);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetDepthClampEnableEXT(VkCommandBuffer _commandBuffer, VkBool32 depthClampEnable)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   ks_emit_cmd_u32(cb, KVK_CMD_SET_DEPTH_CLAMP_ENABLE, depthClampEnable ? 1u : 0u);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetColorBlendEnableEXT(VkCommandBuffer _commandBuffer,
                             uint32_t firstAttachment,
                             uint32_t attachmentCount,
                             const VkBool32 *pColorBlendEnables)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   uint32_t done = 0;
   while (done < attachmentCount) {
      uint32_t first = firstAttachment + done;
      uint32_t n = MIN2(attachmentCount - done, 31u);
      uint32_t words = 1u + n;
      uint32_t *p = ks_cmd_reserve(cb, words);
      if (!p)
         return;
      uint32_t arg = (first & 0x1fu) | ((n & 0x1fu) << 5);
      p[0] = KVK_CMD_HDR(KVK_CMD_SET_COLOR_BLEND_ENABLE, words, arg);
      for (uint32_t i = 0; i < n; i++)
         p[1 + i] = pColorBlendEnables[done + i] ? 1u : 0u;
      done += n;
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetColorBlendEquationEXT(VkCommandBuffer _commandBuffer,
                               uint32_t firstAttachment,
                               uint32_t attachmentCount,
                               const VkColorBlendEquationEXT *pColorBlendEquations)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   uint32_t done = 0;
   while (done < attachmentCount) {
      uint32_t first = firstAttachment + done;
      uint32_t n = MIN2(attachmentCount - done, 31u);
      uint32_t words = 1u + n * (uint32_t)(sizeof(struct kvk_color_blend_eq) / 4u);
      uint32_t *p = ks_cmd_reserve(cb, words);
      if (!p)
         return;
      uint32_t arg = (first & 0x1fu) | ((n & 0x1fu) << 5);
      p[0] = KVK_CMD_HDR(KVK_CMD_SET_COLOR_BLEND_EQUATION, words, arg);
      struct kvk_color_blend_eq *out = (struct kvk_color_blend_eq *)(p + 1);
      for (uint32_t i = 0; i < n; i++) {
         const VkColorBlendEquationEXT *eq = &pColorBlendEquations[done + i];
         out[i] = (struct kvk_color_blend_eq){
            .src_color = eq->srcColorBlendFactor,
            .dst_color = eq->dstColorBlendFactor,
            .color_op = eq->colorBlendOp,
            .src_alpha = eq->srcAlphaBlendFactor,
            .dst_alpha = eq->dstAlphaBlendFactor,
            .alpha_op = eq->alphaBlendOp,
         };
      }
      done += n;
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetColorWriteMaskEXT(VkCommandBuffer _commandBuffer,
                           uint32_t firstAttachment,
                           uint32_t attachmentCount,
                           const VkColorComponentFlags *pColorWriteMasks)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   uint32_t done = 0;
   while (done < attachmentCount) {
      uint32_t first = firstAttachment + done;
      uint32_t n = MIN2(attachmentCount - done, 31u);
      uint32_t words = 1u + n;
      uint32_t *p = ks_cmd_reserve(cb, words);
      if (!p)
         return;
      uint32_t arg = (first & 0x1fu) | ((n & 0x1fu) << 5);
      p[0] = KVK_CMD_HDR(KVK_CMD_SET_COLOR_WRITE_MASK, words, arg);
      for (uint32_t i = 0; i < n; i++)
         p[1 + i] = (uint32_t)pColorWriteMasks[done + i];
      done += n;
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetLogicOpEnableEXT(VkCommandBuffer _commandBuffer, VkBool32 logicOpEnable)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   ks_emit_cmd_u32(cb, KVK_CMD_SET_LOGIC_OP_ENABLE, logicOpEnable ? 1u : 0u);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetProvokingVertexModeEXT(VkCommandBuffer _commandBuffer,
                                VkProvokingVertexModeEXT provokingVertexMode)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   ks_emit_cmd_u32(cb, KVK_CMD_SET_PROVOKING_VERTEX_MODE,
                   (uint32_t)provokingVertexMode);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetLineStipple(VkCommandBuffer _commandBuffer,
                     uint32_t lineStippleFactor,
                     uint16_t lineStipplePattern)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   uint32_t *p = ks_cmd_reserve(cb, 3);
   if (!p)
      return;
   struct kvk_cmd_set_line_stipple cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_SET_LINE_STIPPLE, 3, 0),
      .factor = lineStippleFactor,
      .pattern = lineStipplePattern,
   };
   memcpy(p, &cmd, sizeof(cmd));
}

/* ------------------------------------------------------------------------
 * Push Descriptors
 * ------------------------------------------------------------------------ */

static uint32_t
ks_write_desc_words(const VkWriteDescriptorSet *w)
{
   uint32_t kind = ks_descriptor_payload_kind(w->descriptorType);
   uint32_t item_words = (kind == 0) ? 4u : ((kind == 1) ? 6u : 1u);
   return 6u + w->descriptorCount * item_words;
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdPushDescriptorSet(VkCommandBuffer _commandBuffer,
                        VkPipelineBindPoint pipelineBindPoint,
                        VkPipelineLayout _layout,
                        uint32_t set,
                        uint32_t descriptorWriteCount,
                        const VkWriteDescriptorSet *pDescriptorWrites)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_pipeline_layout, layout, _layout);
   if (descriptorWriteCount == 0)
      return;

   uint32_t done = 0;
   while (done < descriptorWriteCount) {
      uint32_t batch_words = 4u;
      uint32_t n = 0;
      while (done + n < descriptorWriteCount) {
         uint32_t w_words = ks_write_desc_words(&pDescriptorWrites[done + n]);
         if (n > 0 && batch_words + w_words > 4095u)
            break;
         batch_words += w_words;
         n++;
      }
      if (batch_words > 4095u) {
         cb->oom = true;
         return;
      }

      uint32_t *p = ks_cmd_reserve(cb, batch_words);
      if (!p)
         return;

      struct kvk_cmd_push_desc_set cmd = {
         .hdr = KVK_CMD_HDR(KVK_CMD_PUSH_DESCRIPTOR_SET, batch_words,
                            (uint32_t)pipelineBindPoint),
         .layout_id = layout ? layout->id : KVK_ID_NONE,
         .set = set,
         .write_count = n,
      };
      memcpy(p, &cmd, sizeof(cmd));

      uint8_t *out = (uint8_t *)(p + 4);
      for (uint32_t i = 0; i < n; i++) {
         const VkWriteDescriptorSet *w = &pDescriptorWrites[done + i];
         uint32_t kind = ks_descriptor_payload_kind(w->descriptorType);
         struct kvk_write_desc_set kw = {
            .dst_set = KVK_ID_NONE,
            .dst_binding = w->dstBinding,
            .dst_array_element = w->dstArrayElement,
            .descriptor_count = w->descriptorCount,
            .descriptor_type = w->descriptorType,
            .payload_kind = kind,
         };
         memcpy(out, &kw, sizeof(kw));
         out += sizeof(kw);

         if (kind == 0) {
            bool imm_samp = layout && set < 32u &&
                            ks_imm_mask_test(layout->set_imm_masks[set], w->dstBinding);
            for (uint32_t j = 0; j < w->descriptorCount; j++) {
               struct kvk_desc_img_info kii =
                  ks_pack_desc_img_info(w->descriptorType,
                                        w->pImageInfo ? &w->pImageInfo[j] : NULL,
                                        imm_samp);
               memcpy(out, &kii, sizeof(kii));
               out += sizeof(kii);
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
               memcpy(out, &kbi, sizeof(kbi));
               out += sizeof(kbi);
            }
         } else {
            for (uint32_t j = 0; j < w->descriptorCount; j++) {
               uint32_t bv_id = KVK_ID_NONE;
               if (w->pTexelBufferView) {
                  KS_FROM_HANDLE(ks_buffer_view, bv, w->pTexelBufferView[j]);
                  bv_id = bv ? bv->id : KVK_ID_NONE;
               }
               memcpy(out, &bv_id, sizeof(bv_id));
               out += sizeof(bv_id);
            }
         }
      }
      done += n;
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdPushDescriptorSetWithTemplate(
   VkCommandBuffer _commandBuffer,
   VkDescriptorUpdateTemplate _descriptorUpdateTemplate,
   VkPipelineLayout _layout,
   uint32_t set,
   const void *pData)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_descriptor_update_template, templ, _descriptorUpdateTemplate);
   KS_FROM_HANDLE(ks_pipeline_layout, layout, _layout);
   if (!templ || templ->entry_count == 0)
      return;

   uint32_t words = 4u;
   for (uint32_t i = 0; i < templ->entry_count; i++) {
      const VkDescriptorUpdateTemplateEntry *e = &templ->entries[i];
      uint32_t kind = ks_descriptor_payload_kind(e->descriptorType);
      uint32_t item_words = (kind == 0) ? 4u : ((kind == 1) ? 6u : 1u);
      words += e->descriptorCount * item_words;
   }
   if (words > 4095u) {
      cb->oom = true;
      return;
   }

   uint32_t *p = ks_cmd_reserve(cb, words);
   if (!p)
      return;

   struct kvk_cmd_push_desc_template cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_PUSH_DESCRIPTOR_SET_WITH_TEMPLATE, words,
                         (uint32_t)templ->bind_point),
      .tmpl_id = templ->id,
      .layout_id = layout ? layout->id : KVK_ID_NONE,
      .set = set,
   };
   memcpy(p, &cmd, sizeof(cmd));

   const uint8_t *src_bytes = (const uint8_t *)pData;
   uint8_t *out = (uint8_t *)(p + 4);
   for (uint32_t i = 0; i < templ->entry_count; i++) {
      const VkDescriptorUpdateTemplateEntry *e = &templ->entries[i];
      uint32_t kind = ks_descriptor_payload_kind(e->descriptorType);

      bool imm_samp = ks_imm_mask_test(templ->imm_sampler_mask, e->dstBinding) ||
                      (layout && set < 32u &&
                       ks_imm_mask_test(layout->set_imm_masks[set], e->dstBinding));
      for (uint32_t j = 0; j < e->descriptorCount; j++) {
         const uint8_t *elem = src_bytes + e->offset + (size_t)j * e->stride;
         if (kind == 0) {
            struct kvk_desc_img_info kii = ks_pack_desc_img_info(
               e->descriptorType, (const VkDescriptorImageInfo *)elem, imm_samp);
            memcpy(out, &kii, sizeof(kii));
            out += sizeof(kii);
         } else if (kind == 1) {
            const VkDescriptorBufferInfo *bi = (const VkDescriptorBufferInfo *)elem;
            KS_FROM_HANDLE(ks_buffer, buf, bi->buffer);
            struct kvk_desc_buf_info kbi = {
               .buffer_id = buf ? buf->id : KVK_ID_NONE,
               .pad = 0,
               .offset = kosm_u64_make(bi->offset),
               .range = kosm_u64_make(bi->range),
            };
            memcpy(out, &kbi, sizeof(kbi));
            out += sizeof(kbi);
         } else {
            const VkBufferView *bv_ptr = (const VkBufferView *)elem;
            KS_FROM_HANDLE(ks_buffer_view, bv, *bv_ptr);
            uint32_t bv_id = bv ? bv->id : KVK_ID_NONE;
            memcpy(out, &bv_id, sizeof(bv_id));
            out += sizeof(bv_id);
         }
      }
   }
}

/* ------------------------------------------------------------------------
 * Transform Feedback
 * ------------------------------------------------------------------------ */

VKAPI_ATTR void VKAPI_CALL
ks_CmdBindTransformFeedbackBuffersEXT(VkCommandBuffer _commandBuffer,
                                      uint32_t firstBinding,
                                      uint32_t bindingCount,
                                      const VkBuffer *pBuffers,
                                      const VkDeviceSize *pOffsets,
                                      const VkDeviceSize *pSizes)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);

   uint32_t done = 0;
   while (done < bindingCount) {
      uint32_t first = firstBinding + done;
      uint32_t n = MIN2(bindingCount - done, 31u);
      uint32_t words = 1u + n * (uint32_t)(sizeof(struct kvk_xfb_buf) / 4u);
      uint32_t *p = ks_cmd_reserve(cb, words);
      if (!p)
         return;

      uint32_t arg = (first & 0x1fu) | ((n & 0x1fu) << 5);
      p[0] = KVK_CMD_HDR(KVK_CMD_BIND_XFB_BUFFERS, words, arg);

      struct kvk_xfb_buf *out = (struct kvk_xfb_buf *)(p + 1);
      for (uint32_t i = 0; i < n; i++) {
         KS_FROM_HANDLE(ks_buffer, buf, pBuffers[done + i]);
         out[i].buf_id = buf ? buf->id : KVK_ID_NONE;
         out[i].has_size = pSizes ? 1u : 0u;
         out[i].offset = kosm_u64_make(pOffsets[done + i]);
         out[i].size = kosm_u64_make(pSizes ? pSizes[done + i] : 0ull);
      }
      done += n;
   }
}

static void
ks_emit_xfb_begin_end(struct ks_command_buffer *cb, uint32_t op,
                      uint32_t firstCounterBuffer,
                      uint32_t counterBufferCount,
                      const VkBuffer *pCounterBuffers,
                      const VkDeviceSize *pCounterBufferOffsets)
{
   uint32_t n = MIN2(counterBufferCount, 31u);
   uint32_t words = 1u + n * (uint32_t)(sizeof(struct kvk_xfb_counter) / 4u);
   uint32_t *p = ks_cmd_reserve(cb, words);
   if (!p)
      return;

   uint32_t arg = (firstCounterBuffer & 0x1fu) | ((n & 0x1fu) << 5);
   p[0] = KVK_CMD_HDR(op, words, arg);

   struct kvk_xfb_counter *out = (struct kvk_xfb_counter *)(p + 1);
   for (uint32_t i = 0; i < n; i++) {
      struct ks_buffer *buf =
         pCounterBuffers ? ks_buffer_from_handle(pCounterBuffers[i]) : NULL;
      out[i].buf_id = buf ? buf->id : KVK_ID_NONE;
      out[i].pad = 0;
      out[i].offset = kosm_u64_make(pCounterBufferOffsets ? pCounterBufferOffsets[i] : 0ull);
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdBeginTransformFeedbackEXT(VkCommandBuffer _commandBuffer,
                                uint32_t firstCounterBuffer,
                                uint32_t counterBufferCount,
                                const VkBuffer *pCounterBuffers,
                                const VkDeviceSize *pCounterBufferOffsets)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   ks_emit_xfb_begin_end(cb, KVK_CMD_BEGIN_XFB, firstCounterBuffer,
                         counterBufferCount, pCounterBuffers, pCounterBufferOffsets);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdEndTransformFeedbackEXT(VkCommandBuffer _commandBuffer,
                              uint32_t firstCounterBuffer,
                              uint32_t counterBufferCount,
                              const VkBuffer *pCounterBuffers,
                              const VkDeviceSize *pCounterBufferOffsets)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   ks_emit_xfb_begin_end(cb, KVK_CMD_END_XFB, firstCounterBuffer,
                         counterBufferCount, pCounterBuffers, pCounterBufferOffsets);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdDrawIndirectByteCountEXT(VkCommandBuffer _commandBuffer,
                               uint32_t instanceCount,
                               uint32_t firstInstance,
                               VkBuffer _counterBuffer,
                               VkDeviceSize counterBufferOffset,
                               uint32_t counterOffset,
                               uint32_t vertexStride)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_buffer, buf, _counterBuffer);
   uint32_t words = (uint32_t)(sizeof(struct kvk_cmd_draw_indirect_byte_count) / 4u);
   uint32_t *p = ks_cmd_reserve(cb, words);
   if (!p)
      return;
   struct kvk_cmd_draw_indirect_byte_count cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_DRAW_INDIRECT_BYTE_COUNT, words, 0),
      .instance_count = instanceCount,
      .first_instance = firstInstance,
      .counter_buf_id = buf ? buf->id : KVK_ID_NONE,
      .counter_offset = kosm_u64_make(counterBufferOffset),
      .counter_offset_sub = counterOffset,
      .vertex_stride = vertexStride,
   };
   memcpy(p, &cmd, sizeof(cmd));
}

/* ------------------------------------------------------------------------
 * Render Passes & Dynamic Rendering
 * ------------------------------------------------------------------------ */

VKAPI_ATTR void VKAPI_CALL
ks_CmdBeginRenderPass(VkCommandBuffer _commandBuffer,
                      const VkRenderPassBeginInfo *pRenderPassBegin,
                      VkSubpassContents contents)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_render_pass, rp, pRenderPassBegin->renderPass);
   KS_FROM_HANDLE(ks_framebuffer, fb, pRenderPassBegin->framebuffer);

   const VkRenderPassAttachmentBeginInfo *att_begin = NULL;
   vk_foreach_struct_const(sType, ext, pRenderPassBegin->pNext) {
      if (sType == VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO) {
         att_begin = ext;
         break;
      }
   }

   uint32_t clear_count = pRenderPassBegin->clearValueCount;
   uint32_t view_count =
      (att_begin && att_begin->attachmentCount > 0 && att_begin->pAttachments)
         ? att_begin->attachmentCount
         : 0u;

   if (view_count > 0) {
      uint32_t words = 9u + clear_count * 4u + view_count;
      uint32_t *body = ks_cmd_reserve_hdr(cb, KVK_CMD_BEGIN_RENDER_PASS_EXT,
                                          words, (uint32_t)contents);
      if (!body)
         return;
      struct kvk_cmd_begin_rp_ext cmd = {
         .hdr = 0,
         .rp_id = rp ? rp->id : KVK_ID_NONE,
         .fb_id = fb ? fb->id : KVK_ID_NONE,
         .area = {
            .x = pRenderPassBegin->renderArea.offset.x,
            .y = pRenderPassBegin->renderArea.offset.y,
            .width = pRenderPassBegin->renderArea.extent.width,
            .height = pRenderPassBegin->renderArea.extent.height,
         },
         .clear_count = clear_count,
         .attachment_view_count = view_count,
      };
      memcpy(body, (const uint8_t *)&cmd + 4u, sizeof(cmd) - 4u);
      uint8_t *out = (uint8_t *)(body + 8);
      if (clear_count > 0 && pRenderPassBegin->pClearValues) {
         for (uint32_t i = 0; i < clear_count; i++) {
            memcpy(out, &pRenderPassBegin->pClearValues[i], sizeof(struct kvk_clear_value));
            out += sizeof(struct kvk_clear_value);
         }
      }
      for (uint32_t i = 0; i < view_count; i++) {
         KS_FROM_HANDLE(ks_image_view, iv, att_begin->pAttachments[i]);
         uint32_t vid = iv ? iv->id : KVK_ID_NONE;
         memcpy(out, &vid, 4);
         out += 4;
      }
      return;
   }

   uint32_t words = 8u + clear_count * 4u;
   uint32_t *body = ks_cmd_reserve_hdr(cb, KVK_CMD_BEGIN_RENDER_PASS,
                                       words, (uint32_t)contents);
   if (!body)
      return;

   struct kvk_cmd_begin_rp cmd = {
      .hdr = 0,
      .rp_id = rp ? rp->id : KVK_ID_NONE,
      .fb_id = fb ? fb->id : KVK_ID_NONE,
      .area = {
         .x = pRenderPassBegin->renderArea.offset.x,
         .y = pRenderPassBegin->renderArea.offset.y,
         .width = pRenderPassBegin->renderArea.extent.width,
         .height = pRenderPassBegin->renderArea.extent.height,
      },
      .clear_count = clear_count,
   };
   memcpy(body, (const uint8_t *)&cmd + 4u, sizeof(cmd) - 4u);

   if (clear_count > 0 && pRenderPassBegin->pClearValues) {
      struct kvk_clear_value *dst = (struct kvk_clear_value *)(body + 7);
      for (uint32_t i = 0; i < clear_count; i++)
         memcpy(&dst[i], &pRenderPassBegin->pClearValues[i], sizeof(struct kvk_clear_value));
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdBeginRenderPass2(VkCommandBuffer _commandBuffer,
                       const VkRenderPassBeginInfo *pRenderPassBegin,
                       const VkSubpassBeginInfo *pSubpassBeginInfo)
{
   ks_CmdBeginRenderPass(_commandBuffer, pRenderPassBegin,
                         pSubpassBeginInfo ? pSubpassBeginInfo->contents
                                           : VK_SUBPASS_CONTENTS_INLINE);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdNextSubpass(VkCommandBuffer _commandBuffer, VkSubpassContents contents)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   uint32_t *p = ks_cmd_reserve(cb, 1);
   if (!p)
      return;
   p[0] = KVK_CMD_HDR(KVK_CMD_NEXT_SUBPASS, 1, (uint32_t)contents);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdNextSubpass2(VkCommandBuffer _commandBuffer,
                   const VkSubpassBeginInfo *pSubpassBeginInfo,
                   const VkSubpassEndInfo *pSubpassEndInfo)
{
   ks_CmdNextSubpass(_commandBuffer,
                     pSubpassBeginInfo ? pSubpassBeginInfo->contents
                                       : VK_SUBPASS_CONTENTS_INLINE);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdEndRenderPass(VkCommandBuffer _commandBuffer)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   uint32_t *p = ks_cmd_reserve(cb, 1);
   if (!p)
      return;
   p[0] = KVK_CMD_HDR(KVK_CMD_END_RENDER_PASS, 1, 0);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdEndRenderPass2(VkCommandBuffer _commandBuffer,
                     const VkSubpassEndInfo *pSubpassEndInfo)
{
   ks_CmdEndRenderPass(_commandBuffer);
}

static void
ks_pack_rendering_att(struct kvk_rendering_att *dst,
                      const VkRenderingAttachmentInfo *src)
{
   KS_FROM_HANDLE(ks_image_view, iv, src->imageView);
   KS_FROM_HANDLE(ks_image_view, rv, src->resolveImageView);

   dst->image_view_id = iv ? iv->id : KVK_ID_NONE;
   dst->image_layout = src->imageLayout;
   dst->resolve_mode = src->resolveMode;
   dst->resolve_view_id = rv ? rv->id : KVK_ID_NONE;
   dst->resolve_layout = src->resolveImageLayout;
   dst->load_op = src->loadOp;
   dst->store_op = src->storeOp;
   memcpy(&dst->clear_value, &src->clearValue, sizeof(dst->clear_value));
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdBeginRendering(VkCommandBuffer _commandBuffer,
                     const VkRenderingInfo *pRenderingInfo)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);

   uint32_t color_count = pRenderingInfo->colorAttachmentCount;
   uint32_t has_depth = (pRenderingInfo->pDepthAttachment != NULL &&
                         pRenderingInfo->pDepthAttachment->imageView != VK_NULL_HANDLE) ? 1u : 0u;
   uint32_t has_stencil = (pRenderingInfo->pStencilAttachment != NULL &&
                           pRenderingInfo->pStencilAttachment->imageView != VK_NULL_HANDLE) ? 1u : 0u;
   uint32_t att_total = color_count + has_depth + has_stencil;
   uint32_t words = 9u + att_total * 11u;

   uint32_t *p = ks_cmd_reserve(cb, words);
   if (!p)
      return;

   struct kvk_cmd_begin_rendering cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_BEGIN_RENDERING, words, pRenderingInfo->flags & 0x3ffu),
      .flags = pRenderingInfo->flags,
      .area = {
         .x = pRenderingInfo->renderArea.offset.x,
         .y = pRenderingInfo->renderArea.offset.y,
         .width = pRenderingInfo->renderArea.extent.width,
         .height = pRenderingInfo->renderArea.extent.height,
      },
      .layer_count = pRenderingInfo->layerCount,
      .view_mask = pRenderingInfo->viewMask,
      .color_count = (uint8_t)color_count,
      .has_depth = (uint8_t)has_depth,
      .has_stencil = (uint8_t)has_stencil,
      .pad = 0,
   };
   memcpy(p, &cmd, sizeof(cmd));

   struct kvk_rendering_att *dst = (struct kvk_rendering_att *)(p + 9);
   for (uint32_t i = 0; i < color_count; i++)
      ks_pack_rendering_att(dst++, &pRenderingInfo->pColorAttachments[i]);
   if (has_depth)
      ks_pack_rendering_att(dst++, pRenderingInfo->pDepthAttachment);
   if (has_stencil)
      ks_pack_rendering_att(dst++, pRenderingInfo->pStencilAttachment);
   cb->cur_view_count = pRenderingInfo->viewMask ? (uint32_t)util_bitcount(pRenderingInfo->viewMask) : 1u;
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdEndRendering(VkCommandBuffer _commandBuffer)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   uint32_t *p = ks_cmd_reserve(cb, 1);
   if (!p)
      return;
   p[0] = KVK_CMD_HDR(KVK_CMD_END_RENDERING, 1, 0);
   cb->cur_view_count = 1u;
}

/* ------------------------------------------------------------------------
 * Draws & Dispatches
 * ------------------------------------------------------------------------ */

VKAPI_ATTR void VKAPI_CALL
ks_CmdDraw(VkCommandBuffer _commandBuffer,
           uint32_t vertexCount,
           uint32_t instanceCount,
           uint32_t firstVertex,
           uint32_t firstInstance)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   uint32_t *p = ks_cmd_reserve(cb, 5);
   if (!p)
      return;
   struct kvk_cmd_draw cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_DRAW, 5, 0),
      .vertex_count = vertexCount,
      .instance_count = instanceCount,
      .first_vertex = firstVertex,
      .first_instance = firstInstance,
   };
   memcpy(p, &cmd, sizeof(cmd));
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdDrawIndexed(VkCommandBuffer _commandBuffer,
                  uint32_t indexCount,
                  uint32_t instanceCount,
                  uint32_t firstIndex,
                  int32_t vertexOffset,
                  uint32_t firstInstance)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   uint32_t *p = ks_cmd_reserve(cb, 6);
   if (!p)
      return;
   struct kvk_cmd_draw_indexed cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_DRAW_INDEXED, 6, 0),
      .index_count = indexCount,
      .instance_count = instanceCount,
      .first_index = firstIndex,
      .vertex_offset = vertexOffset,
      .first_instance = firstInstance,
   };
   memcpy(p, &cmd, sizeof(cmd));
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdDrawIndirect(VkCommandBuffer _commandBuffer,
                   VkBuffer _buffer,
                   VkDeviceSize offset,
                   uint32_t drawCount,
                   uint32_t stride)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_buffer, buf, _buffer);
   uint32_t *p = ks_cmd_reserve(cb, 6);
   if (!p)
      return;
   struct kvk_cmd_draw_indirect cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_DRAW_INDIRECT, 6, 0),
      .buf_id = buf ? buf->id : KVK_ID_NONE,
      .offset = kosm_u64_make(offset),
      .draw_count = drawCount,
      .stride = stride,
   };
   memcpy(p, &cmd, sizeof(cmd));
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdDrawIndexedIndirect(VkCommandBuffer _commandBuffer,
                          VkBuffer _buffer,
                          VkDeviceSize offset,
                          uint32_t drawCount,
                          uint32_t stride)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_buffer, buf, _buffer);
   uint32_t *p = ks_cmd_reserve(cb, 6);
   if (!p)
      return;
   struct kvk_cmd_draw_indirect cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_DRAW_INDEXED_INDIRECT, 6, 0),
      .buf_id = buf ? buf->id : KVK_ID_NONE,
      .offset = kosm_u64_make(offset),
      .draw_count = drawCount,
      .stride = stride,
   };
   memcpy(p, &cmd, sizeof(cmd));
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdDrawIndirectCount(VkCommandBuffer _commandBuffer,
                        VkBuffer _buffer,
                        VkDeviceSize offset,
                        VkBuffer _countBuffer,
                        VkDeviceSize countBufferOffset,
                        uint32_t maxDrawCount,
                        uint32_t stride)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_buffer, buf, _buffer);
   KS_FROM_HANDLE(ks_buffer, cbuf, _countBuffer);
   uint32_t *p = ks_cmd_reserve(cb, 9);
   if (!p)
      return;
   struct kvk_cmd_draw_indirect_count cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_DRAW_INDIRECT_COUNT, 9, 0),
      .buf_id = buf ? buf->id : KVK_ID_NONE,
      .offset = kosm_u64_make(offset),
      .count_buf_id = cbuf ? cbuf->id : KVK_ID_NONE,
      .count_offset = kosm_u64_make(countBufferOffset),
      .max_draw_count = maxDrawCount,
      .stride = stride,
   };
   memcpy(p, &cmd, sizeof(cmd));
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdDrawIndexedIndirectCount(VkCommandBuffer _commandBuffer,
                               VkBuffer _buffer,
                               VkDeviceSize offset,
                               VkBuffer _countBuffer,
                               VkDeviceSize countBufferOffset,
                               uint32_t maxDrawCount,
                               uint32_t stride)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_buffer, buf, _buffer);
   KS_FROM_HANDLE(ks_buffer, cbuf, _countBuffer);
   uint32_t *p = ks_cmd_reserve(cb, 9);
   if (!p)
      return;
   struct kvk_cmd_draw_indirect_count cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_DRAW_INDEXED_INDIRECT_COUNT, 9, 0),
      .buf_id = buf ? buf->id : KVK_ID_NONE,
      .offset = kosm_u64_make(offset),
      .count_buf_id = cbuf ? cbuf->id : KVK_ID_NONE,
      .count_offset = kosm_u64_make(countBufferOffset),
      .max_draw_count = maxDrawCount,
      .stride = stride,
   };
   memcpy(p, &cmd, sizeof(cmd));
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdDrawMultiEXT(VkCommandBuffer _commandBuffer,
                   uint32_t drawCount,
                   const VkMultiDrawInfoEXT *pVertexInfo,
                   uint32_t instanceCount,
                   uint32_t firstInstance,
                   uint32_t stride)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   if (drawCount == 0)
      return;

   const uint8_t *base = (const uint8_t *)pVertexInfo;
   uint32_t done = 0;
   while (done < drawCount) {
      uint32_t n = MIN2(drawCount - done, 16000u);
      uint32_t words = 4u + n * 2u;
      uint32_t *body = ks_cmd_reserve_hdr(cb, KVK_CMD_DRAW_MULTI_EXT, words, 0);
      if (!body)
         return;

      struct kvk_cmd_draw_multi cmd = {
         .hdr = 0,
         .draw_count = n,
         .instance_count = instanceCount,
         .first_instance = firstInstance,
      };
      memcpy(body, (const uint8_t *)&cmd + 4u, sizeof(cmd) - 4u);

      struct kvk_multi_draw_info *out = (struct kvk_multi_draw_info *)(body + 3);
      for (uint32_t i = 0; i < n; i++) {
         const VkMultiDrawInfoEXT *info =
            (const VkMultiDrawInfoEXT *)(base + (size_t)(done + i) * stride);
         out[i].first_vertex = info->firstVertex;
         out[i].vertex_count = info->vertexCount;
      }
      done += n;
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdDrawMultiIndexedEXT(VkCommandBuffer _commandBuffer,
                          uint32_t drawCount,
                          const VkMultiDrawIndexedInfoEXT *pIndexInfo,
                          uint32_t instanceCount,
                          uint32_t firstInstance,
                          uint32_t stride,
                          const int32_t *pVertexOffset)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   if (drawCount == 0)
      return;

   const uint8_t *base = (const uint8_t *)pIndexInfo;
   uint32_t has_common = (pVertexOffset != NULL) ? 1u : 0u;
   int32_t common_voff = pVertexOffset ? *pVertexOffset : 0;

   uint32_t done = 0;
   while (done < drawCount) {
      uint32_t n = MIN2(drawCount - done, 10000u);
      uint32_t words = 5u + n * 3u;
      uint32_t *body = ks_cmd_reserve_hdr(cb, KVK_CMD_DRAW_MULTI_INDEXED_EXT,
                                          words, has_common);
      if (!body)
         return;

      struct kvk_cmd_draw_multi_indexed cmd = {
         .hdr = 0,
         .draw_count = n,
         .instance_count = instanceCount,
         .first_instance = firstInstance,
         .common_vertex_offset = common_voff,
      };
      memcpy(body, (const uint8_t *)&cmd + 4u, sizeof(cmd) - 4u);

      struct kvk_multi_draw_indexed_info *out =
         (struct kvk_multi_draw_indexed_info *)(body + 4);
      for (uint32_t i = 0; i < n; i++) {
         const VkMultiDrawIndexedInfoEXT *info =
            (const VkMultiDrawIndexedInfoEXT *)(base + (size_t)(done + i) * stride);
         out[i].first_index = info->firstIndex;
         out[i].index_count = info->indexCount;
         out[i].vertex_offset = has_common ? common_voff : info->vertexOffset;
      }
      done += n;
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdDispatch(VkCommandBuffer _commandBuffer,
               uint32_t groupCountX,
               uint32_t groupCountY,
               uint32_t groupCountZ)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   uint32_t *p = ks_cmd_reserve(cb, 4);
   if (!p)
      return;
   struct kvk_cmd_dispatch cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_DISPATCH, 4, 0),
      .x = groupCountX,
      .y = groupCountY,
      .z = groupCountZ,
   };
   memcpy(p, &cmd, sizeof(cmd));
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdDispatchIndirect(VkCommandBuffer _commandBuffer,
                       VkBuffer _buffer,
                       VkDeviceSize offset)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_buffer, buf, _buffer);
   uint32_t *p = ks_cmd_reserve(cb, 4);
   if (!p)
      return;
   struct kvk_cmd_dispatch_indirect cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_DISPATCH_INDIRECT, 4, 0),
      .buf_id = buf ? buf->id : KVK_ID_NONE,
      .offset = kosm_u64_make(offset),
   };
   memcpy(p, &cmd, sizeof(cmd));
}

/* ------------------------------------------------------------------------
 * Transfers, Clears & Resolves
 * ------------------------------------------------------------------------ */

static inline struct kvk_img_subres_layers
ks_pack_subres_layers(const VkImageSubresourceLayers *s)
{
   return (struct kvk_img_subres_layers){
      .aspect_mask = s->aspectMask,
      .mip_level = s->mipLevel,
      .base_array_layer = s->baseArrayLayer,
      .layer_count = s->layerCount,
   };
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdCopyBuffer(VkCommandBuffer _commandBuffer,
                 VkBuffer _srcBuffer,
                 VkBuffer _dstBuffer,
                 uint32_t regionCount,
                 const VkBufferCopy *pRegions)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_buffer, src, _srcBuffer);
   KS_FROM_HANDLE(ks_buffer, dst, _dstBuffer);

   uint32_t done = 0;
   while (done < regionCount) {
      uint32_t n = MIN2(regionCount - done, 512u);
      uint32_t words = 4u + n * 6u;
      uint32_t *p = ks_cmd_reserve(cb, words);
      if (!p)
         return;

      struct kvk_cmd_copy_buffer cmd = {
         .hdr = KVK_CMD_HDR(KVK_CMD_COPY_BUFFER, words, n & 0x3ffu),
         .src_buf = src ? src->id : KVK_ID_NONE,
         .dst_buf = dst ? dst->id : KVK_ID_NONE,
         .count = n,
      };
      memcpy(p, &cmd, sizeof(cmd));

      struct kvk_buf_copy *out = (struct kvk_buf_copy *)(p + 4);
      for (uint32_t i = 0; i < n; i++) {
         const VkBufferCopy *r = &pRegions[done + i];
         out[i].src_offset = kosm_u64_make(r->srcOffset);
         out[i].dst_offset = kosm_u64_make(r->dstOffset);
         out[i].size = kosm_u64_make(r->size);
      }
      done += n;
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdCopyBuffer2(VkCommandBuffer _commandBuffer,
                  const VkCopyBufferInfo2 *pCopyBufferInfo)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_buffer, src, pCopyBufferInfo->srcBuffer);
   KS_FROM_HANDLE(ks_buffer, dst, pCopyBufferInfo->dstBuffer);

   uint32_t regionCount = pCopyBufferInfo->regionCount;
   uint32_t done = 0;
   while (done < regionCount) {
      uint32_t n = MIN2(regionCount - done, 512u);
      uint32_t words = 4u + n * 6u;
      uint32_t *p = ks_cmd_reserve(cb, words);
      if (!p)
         return;

      struct kvk_cmd_copy_buffer cmd = {
         .hdr = KVK_CMD_HDR(KVK_CMD_COPY_BUFFER, words, n & 0x3ffu),
         .src_buf = src ? src->id : KVK_ID_NONE,
         .dst_buf = dst ? dst->id : KVK_ID_NONE,
         .count = n,
      };
      memcpy(p, &cmd, sizeof(cmd));

      struct kvk_buf_copy *out = (struct kvk_buf_copy *)(p + 4);
      for (uint32_t i = 0; i < n; i++) {
         const VkBufferCopy2 *r = &pCopyBufferInfo->pRegions[done + i];
         out[i].src_offset = kosm_u64_make(r->srcOffset);
         out[i].dst_offset = kosm_u64_make(r->dstOffset);
         out[i].size = kosm_u64_make(r->size);
      }
      done += n;
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdCopyImage(VkCommandBuffer _commandBuffer,
                VkImage _srcImage,
                VkImageLayout srcImageLayout,
                VkImage _dstImage,
                VkImageLayout dstImageLayout,
                uint32_t regionCount,
                const VkImageCopy *pRegions)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_image, src, _srcImage);
   KS_FROM_HANDLE(ks_image, dst, _dstImage);

   uint32_t done = 0;
   while (done < regionCount) {
      uint32_t n = MIN2(regionCount - done, 200u);
      uint32_t words = 6u + n * 17u;
      uint32_t *p = ks_cmd_reserve(cb, words);
      if (!p)
         return;

      struct kvk_cmd_copy_image cmd = {
         .hdr = KVK_CMD_HDR(KVK_CMD_COPY_IMAGE, words, n & 0x3ffu),
         .src_img = src ? src->id : KVK_ID_NONE,
         .src_layout = srcImageLayout,
         .dst_img = dst ? dst->id : KVK_ID_NONE,
         .dst_layout = dstImageLayout,
         .count = n,
      };
      memcpy(p, &cmd, sizeof(cmd));

      struct kvk_img_copy *out = (struct kvk_img_copy *)(p + 6);
      for (uint32_t i = 0; i < n; i++) {
         const VkImageCopy *r = &pRegions[done + i];
         out[i] = (struct kvk_img_copy){
            .src_subresource = ks_pack_subres_layers(&r->srcSubresource),
            .src_x = r->srcOffset.x, .src_y = r->srcOffset.y, .src_z = r->srcOffset.z,
            .dst_subresource = ks_pack_subres_layers(&r->dstSubresource),
            .dst_x = r->dstOffset.x, .dst_y = r->dstOffset.y, .dst_z = r->dstOffset.z,
            .extent_w = r->extent.width, .extent_h = r->extent.height, .extent_d = r->extent.depth,
         };
      }
      done += n;
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdCopyImage2(VkCommandBuffer _commandBuffer,
                 const VkCopyImageInfo2 *pCopyImageInfo)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_image, src, pCopyImageInfo->srcImage);
   KS_FROM_HANDLE(ks_image, dst, pCopyImageInfo->dstImage);

   uint32_t regionCount = pCopyImageInfo->regionCount;
   uint32_t done = 0;
   while (done < regionCount) {
      uint32_t n = MIN2(regionCount - done, 200u);
      uint32_t words = 6u + n * 17u;
      uint32_t *p = ks_cmd_reserve(cb, words);
      if (!p)
         return;

      struct kvk_cmd_copy_image cmd = {
         .hdr = KVK_CMD_HDR(KVK_CMD_COPY_IMAGE, words, n & 0x3ffu),
         .src_img = src ? src->id : KVK_ID_NONE,
         .src_layout = pCopyImageInfo->srcImageLayout,
         .dst_img = dst ? dst->id : KVK_ID_NONE,
         .dst_layout = pCopyImageInfo->dstImageLayout,
         .count = n,
      };
      memcpy(p, &cmd, sizeof(cmd));

      struct kvk_img_copy *out = (struct kvk_img_copy *)(p + 6);
      for (uint32_t i = 0; i < n; i++) {
         const VkImageCopy2 *r = &pCopyImageInfo->pRegions[done + i];
         out[i] = (struct kvk_img_copy){
            .src_subresource = ks_pack_subres_layers(&r->srcSubresource),
            .src_x = r->srcOffset.x, .src_y = r->srcOffset.y, .src_z = r->srcOffset.z,
            .dst_subresource = ks_pack_subres_layers(&r->dstSubresource),
            .dst_x = r->dstOffset.x, .dst_y = r->dstOffset.y, .dst_z = r->dstOffset.z,
            .extent_w = r->extent.width, .extent_h = r->extent.height, .extent_d = r->extent.depth,
         };
      }
      done += n;
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdBlitImage(VkCommandBuffer _commandBuffer,
                VkImage _srcImage,
                VkImageLayout srcImageLayout,
                VkImage _dstImage,
                VkImageLayout dstImageLayout,
                uint32_t regionCount,
                const VkImageBlit *pRegions,
                VkFilter filter)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_image, src, _srcImage);
   KS_FROM_HANDLE(ks_image, dst, _dstImage);

   uint32_t done = 0;
   while (done < regionCount) {
      uint32_t n = MIN2(regionCount - done, 180u);
      uint32_t words = 6u + n * 20u;
      uint32_t *p = ks_cmd_reserve(cb, words);
      if (!p)
         return;

      struct kvk_cmd_blit_image cmd = {
         .hdr = KVK_CMD_HDR(KVK_CMD_BLIT_IMAGE, words, (uint32_t)filter),
         .src_img = src ? src->id : KVK_ID_NONE,
         .src_layout = srcImageLayout,
         .dst_img = dst ? dst->id : KVK_ID_NONE,
         .dst_layout = dstImageLayout,
         .count = n,
      };
      memcpy(p, &cmd, sizeof(cmd));

      struct kvk_img_blit *out = (struct kvk_img_blit *)(p + 6);
      for (uint32_t i = 0; i < n; i++) {
         const VkImageBlit *r = &pRegions[done + i];
         out[i].src_subresource = ks_pack_subres_layers(&r->srcSubresource);
         out[i].src_off[0][0] = r->srcOffsets[0].x;
         out[i].src_off[0][1] = r->srcOffsets[0].y;
         out[i].src_off[0][2] = r->srcOffsets[0].z;
         out[i].src_off[1][0] = r->srcOffsets[1].x;
         out[i].src_off[1][1] = r->srcOffsets[1].y;
         out[i].src_off[1][2] = r->srcOffsets[1].z;
         out[i].dst_subresource = ks_pack_subres_layers(&r->dstSubresource);
         out[i].dst_off[0][0] = r->dstOffsets[0].x;
         out[i].dst_off[0][1] = r->dstOffsets[0].y;
         out[i].dst_off[0][2] = r->dstOffsets[0].z;
         out[i].dst_off[1][0] = r->dstOffsets[1].x;
         out[i].dst_off[1][1] = r->dstOffsets[1].y;
         out[i].dst_off[1][2] = r->dstOffsets[1].z;
      }
      done += n;
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdBlitImage2(VkCommandBuffer _commandBuffer,
                 const VkBlitImageInfo2 *pBlitImageInfo)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_image, src, pBlitImageInfo->srcImage);
   KS_FROM_HANDLE(ks_image, dst, pBlitImageInfo->dstImage);

   uint32_t regionCount = pBlitImageInfo->regionCount;
   uint32_t done = 0;
   while (done < regionCount) {
      uint32_t n = MIN2(regionCount - done, 180u);
      uint32_t words = 6u + n * 20u;
      uint32_t *p = ks_cmd_reserve(cb, words);
      if (!p)
         return;

      struct kvk_cmd_blit_image cmd = {
         .hdr = KVK_CMD_HDR(KVK_CMD_BLIT_IMAGE, words, (uint32_t)pBlitImageInfo->filter),
         .src_img = src ? src->id : KVK_ID_NONE,
         .src_layout = pBlitImageInfo->srcImageLayout,
         .dst_img = dst ? dst->id : KVK_ID_NONE,
         .dst_layout = pBlitImageInfo->dstImageLayout,
         .count = n,
      };
      memcpy(p, &cmd, sizeof(cmd));

      struct kvk_img_blit *out = (struct kvk_img_blit *)(p + 6);
      for (uint32_t i = 0; i < n; i++) {
         const VkImageBlit2 *r = &pBlitImageInfo->pRegions[done + i];
         out[i].src_subresource = ks_pack_subres_layers(&r->srcSubresource);
         out[i].src_off[0][0] = r->srcOffsets[0].x;
         out[i].src_off[0][1] = r->srcOffsets[0].y;
         out[i].src_off[0][2] = r->srcOffsets[0].z;
         out[i].src_off[1][0] = r->srcOffsets[1].x;
         out[i].src_off[1][1] = r->srcOffsets[1].y;
         out[i].src_off[1][2] = r->srcOffsets[1].z;
         out[i].dst_subresource = ks_pack_subres_layers(&r->dstSubresource);
         out[i].dst_off[0][0] = r->dstOffsets[0].x;
         out[i].dst_off[0][1] = r->dstOffsets[0].y;
         out[i].dst_off[0][2] = r->dstOffsets[0].z;
         out[i].dst_off[1][0] = r->dstOffsets[1].x;
         out[i].dst_off[1][1] = r->dstOffsets[1].y;
         out[i].dst_off[1][2] = r->dstOffsets[1].z;
      }
      done += n;
   }
}

static void
ks_emit_copy_buf_img(struct ks_command_buffer *cb, uint32_t op,
                     uint32_t buf_id, uint32_t img_id, VkImageLayout layout,
                     uint32_t regionCount, const VkBufferImageCopy *pRegions)
{
   uint32_t done = 0;
   while (done < regionCount) {
      uint32_t n = MIN2(regionCount - done, 250u);
      uint32_t words = 5u + n * 14u;
      uint32_t *p = ks_cmd_reserve(cb, words);
      if (!p)
         return;

      struct kvk_cmd_copy_buf_img cmd = {
         .hdr = KVK_CMD_HDR(op, words, n & 0x3ffu),
         .buf_id = buf_id,
         .img_id = img_id,
         .img_layout = layout,
         .count = n,
      };
      memcpy(p, &cmd, sizeof(cmd));

      struct kvk_buf_img_copy *out = (struct kvk_buf_img_copy *)(p + 5);
      for (uint32_t i = 0; i < n; i++) {
         const VkBufferImageCopy *r = &pRegions[done + i];
         out[i] = (struct kvk_buf_img_copy){
            .buffer_offset = kosm_u64_make(r->bufferOffset),
            .buffer_row_length = r->bufferRowLength,
            .buffer_image_height = r->bufferImageHeight,
            .subresource = ks_pack_subres_layers(&r->imageSubresource),
            .offset_x = r->imageOffset.x,
            .offset_y = r->imageOffset.y,
            .offset_z = r->imageOffset.z,
            .extent_w = r->imageExtent.width,
            .extent_h = r->imageExtent.height,
            .extent_d = r->imageExtent.depth,
         };
      }
      done += n;
   }
}

static void
ks_emit_copy_buf_img2(struct ks_command_buffer *cb, uint32_t op,
                      uint32_t buf_id, uint32_t img_id, VkImageLayout layout,
                      uint32_t regionCount, const VkBufferImageCopy2 *pRegions)
{
   uint32_t done = 0;
   while (done < regionCount) {
      uint32_t n = MIN2(regionCount - done, 250u);
      uint32_t words = 5u + n * 14u;
      uint32_t *p = ks_cmd_reserve(cb, words);
      if (!p)
         return;

      struct kvk_cmd_copy_buf_img cmd = {
         .hdr = KVK_CMD_HDR(op, words, n & 0x3ffu),
         .buf_id = buf_id,
         .img_id = img_id,
         .img_layout = layout,
         .count = n,
      };
      memcpy(p, &cmd, sizeof(cmd));

      struct kvk_buf_img_copy *out = (struct kvk_buf_img_copy *)(p + 5);
      for (uint32_t i = 0; i < n; i++) {
         const VkBufferImageCopy2 *r = &pRegions[done + i];
         out[i] = (struct kvk_buf_img_copy){
            .buffer_offset = kosm_u64_make(r->bufferOffset),
            .buffer_row_length = r->bufferRowLength,
            .buffer_image_height = r->bufferImageHeight,
            .subresource = ks_pack_subres_layers(&r->imageSubresource),
            .offset_x = r->imageOffset.x,
            .offset_y = r->imageOffset.y,
            .offset_z = r->imageOffset.z,
            .extent_w = r->imageExtent.width,
            .extent_h = r->imageExtent.height,
            .extent_d = r->imageExtent.depth,
         };
      }
      done += n;
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdCopyBufferToImage(VkCommandBuffer _commandBuffer,
                        VkBuffer _srcBuffer,
                        VkImage _dstImage,
                        VkImageLayout dstImageLayout,
                        uint32_t regionCount,
                        const VkBufferImageCopy *pRegions)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_buffer, buf, _srcBuffer);
   KS_FROM_HANDLE(ks_image, img, _dstImage);
   ks_emit_copy_buf_img(cb, KVK_CMD_COPY_BUFFER_TO_IMAGE,
                        buf ? buf->id : KVK_ID_NONE,
                        img ? img->id : KVK_ID_NONE,
                        dstImageLayout, regionCount, pRegions);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdCopyBufferToImage2(VkCommandBuffer _commandBuffer,
                         const VkCopyBufferToImageInfo2 *pInfo)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_buffer, buf, pInfo->srcBuffer);
   KS_FROM_HANDLE(ks_image, img, pInfo->dstImage);
   ks_emit_copy_buf_img2(cb, KVK_CMD_COPY_BUFFER_TO_IMAGE,
                         buf ? buf->id : KVK_ID_NONE,
                         img ? img->id : KVK_ID_NONE,
                         pInfo->dstImageLayout, pInfo->regionCount, pInfo->pRegions);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdCopyImageToBuffer(VkCommandBuffer _commandBuffer,
                        VkImage _srcImage,
                        VkImageLayout srcImageLayout,
                        VkBuffer _dstBuffer,
                        uint32_t regionCount,
                        const VkBufferImageCopy *pRegions)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_buffer, buf, _dstBuffer);
   KS_FROM_HANDLE(ks_image, img, _srcImage);
   ks_emit_copy_buf_img(cb, KVK_CMD_COPY_IMAGE_TO_BUFFER,
                        buf ? buf->id : KVK_ID_NONE,
                        img ? img->id : KVK_ID_NONE,
                        srcImageLayout, regionCount, pRegions);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdCopyImageToBuffer2(VkCommandBuffer _commandBuffer,
                         const VkCopyImageToBufferInfo2 *pInfo)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_buffer, buf, pInfo->dstBuffer);
   KS_FROM_HANDLE(ks_image, img, pInfo->srcImage);
   ks_emit_copy_buf_img2(cb, KVK_CMD_COPY_IMAGE_TO_BUFFER,
                         buf ? buf->id : KVK_ID_NONE,
                         img ? img->id : KVK_ID_NONE,
                         pInfo->srcImageLayout, pInfo->regionCount, pInfo->pRegions);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdClearColorImage(VkCommandBuffer _commandBuffer,
                      VkImage _image,
                      VkImageLayout imageLayout,
                      const VkClearColorValue *pColor,
                      uint32_t rangeCount,
                      const VkImageSubresourceRange *pRanges)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_image, img, _image);

   uint32_t done = 0;
   while (done < rangeCount) {
      uint32_t n = MIN2(rangeCount - done, 512u);
      uint32_t words = 8u + n * 5u;
      uint32_t *p = ks_cmd_reserve(cb, words);
      if (!p)
         return;

      struct kvk_cmd_clear_color cmd = {
         .hdr = KVK_CMD_HDR(KVK_CMD_CLEAR_COLOR_IMAGE, words, n & 0x3ffu),
         .img_id = img ? img->id : KVK_ID_NONE,
         .img_layout = imageLayout,
         .range_count = n,
      };
      memcpy(&cmd.color, pColor, sizeof(cmd.color));
      memcpy(p, &cmd, sizeof(cmd));

      struct kvk_subres_range *out = (struct kvk_subres_range *)(p + 8);
      for (uint32_t i = 0; i < n; i++) {
         const VkImageSubresourceRange *r = &pRanges[done + i];
         out[i] = (struct kvk_subres_range){
            .aspect_mask = r->aspectMask,
            .base_mip_level = r->baseMipLevel,
            .level_count = r->levelCount,
            .base_array_layer = r->baseArrayLayer,
            .layer_count = r->layerCount,
         };
      }
      done += n;
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdClearDepthStencilImage(VkCommandBuffer _commandBuffer,
                             VkImage _image,
                             VkImageLayout imageLayout,
                             const VkClearDepthStencilValue *pDepthStencil,
                             uint32_t rangeCount,
                             const VkImageSubresourceRange *pRanges)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_image, img, _image);

   uint32_t done = 0;
   while (done < rangeCount) {
      uint32_t n = MIN2(rangeCount - done, 512u);
      uint32_t words = 8u + n * 5u;
      uint32_t *p = ks_cmd_reserve(cb, words);
      if (!p)
         return;

      struct kvk_cmd_clear_color cmd = {
         .hdr = KVK_CMD_HDR(KVK_CMD_CLEAR_DEPTH_STENCIL, words, n & 0x3ffu),
         .img_id = img ? img->id : KVK_ID_NONE,
         .img_layout = imageLayout,
         .color = { .u32 = { ks_f2u(pDepthStencil->depth), pDepthStencil->stencil, 0, 0 } },
         .range_count = n,
      };
      memcpy(p, &cmd, sizeof(cmd));

      struct kvk_subres_range *out = (struct kvk_subres_range *)(p + 8);
      for (uint32_t i = 0; i < n; i++) {
         const VkImageSubresourceRange *r = &pRanges[done + i];
         out[i] = (struct kvk_subres_range){
            .aspect_mask = r->aspectMask,
            .base_mip_level = r->baseMipLevel,
            .level_count = r->levelCount,
            .base_array_layer = r->baseArrayLayer,
            .layer_count = r->layerCount,
         };
      }
      done += n;
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdClearAttachments(VkCommandBuffer _commandBuffer,
                       uint32_t attachmentCount,
                       const VkClearAttachment *pAttachments,
                       uint32_t rectCount,
                       const VkClearRect *pRects)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   if (attachmentCount == 0 || rectCount == 0)
      return;

   uint32_t att_words = attachmentCount * 6u;
   if (4u + att_words + 6u > 4095u) {
      cb->oom = true;
      return;
   }
   uint32_t max_rects = (4095u - 4u - att_words) / 6u;

   uint32_t done = 0;
   while (done < rectCount) {
      uint32_t rn = MIN2(rectCount - done, max_rects);
      uint32_t words = 4u + att_words + rn * 6u;
      uint32_t *p = ks_cmd_reserve(cb, words);
      if (!p)
         return;

      struct kvk_cmd_clear_attachments cmd = {
         .hdr = KVK_CMD_HDR(KVK_CMD_CLEAR_ATTACHMENTS, words, 0),
         .att_count = attachmentCount,
         .rect_count = rn,
         .pad = 0,
      };
      memcpy(p, &cmd, sizeof(cmd));

      uint8_t *out = (uint8_t *)(p + 4);
      for (uint32_t i = 0; i < attachmentCount; i++) {
         struct kvk_clear_att ka = {
            .aspect_mask = pAttachments[i].aspectMask,
            .color_attachment = pAttachments[i].colorAttachment,
         };
         memcpy(&ka.clear_value, &pAttachments[i].clearValue, sizeof(ka.clear_value));
         memcpy(out, &ka, sizeof(ka));
         out += sizeof(ka);
      }
      for (uint32_t i = 0; i < rn; i++) {
         const VkClearRect *r = &pRects[done + i];
         struct kvk_clear_rect kr = {
            .rect = {
               .x = r->rect.offset.x,
               .y = r->rect.offset.y,
               .width = r->rect.extent.width,
               .height = r->rect.extent.height,
            },
            .base_array_layer = r->baseArrayLayer,
            .layer_count = r->layerCount,
         };
         memcpy(out, &kr, sizeof(kr));
         out += sizeof(kr);
      }
      done += rn;
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdFillBuffer(VkCommandBuffer _commandBuffer,
                 VkBuffer _dstBuffer,
                 VkDeviceSize dstOffset,
                 VkDeviceSize size,
                 uint32_t data)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_buffer, buf, _dstBuffer);

   uint32_t *p = ks_cmd_reserve(cb, 7);
   if (!p)
      return;
   struct kvk_cmd_fill_buffer cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_FILL_BUFFER, 7, 0),
      .buf_id = buf ? buf->id : KVK_ID_NONE,
      .offset = kosm_u64_make(dstOffset),
      .size = kosm_u64_make(size),
      .data = data,
   };
   memcpy(p, &cmd, sizeof(cmd));
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdUpdateBuffer(VkCommandBuffer _commandBuffer,
                   VkBuffer _dstBuffer,
                   VkDeviceSize dstOffset,
                   VkDeviceSize dataSize,
                   const void *pData)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_buffer, buf, _dstBuffer);

   const uint8_t *src = (const uint8_t *)pData;
   uint64_t done = 0;
   /* Split into <= 16000 B slices so words stays within 12-bit KVK_CMD_WORDS */
   while (done < dataSize) {
      uint32_t slice = (uint32_t)MIN2(dataSize - done, 16000ull);
      uint32_t data_words = (slice + 3u) / 4u;
      uint32_t words = 5u + data_words;
      uint32_t *p = ks_cmd_reserve(cb, words);
      if (!p)
         return;

      struct kvk_cmd_update_buffer cmd = {
         .hdr = KVK_CMD_HDR(KVK_CMD_UPDATE_BUFFER, words, 0),
         .buf_id = buf ? buf->id : KVK_ID_NONE,
         .offset = kosm_u64_make(dstOffset + done),
         .data_size = slice,
      };
      memcpy(p, &cmd, sizeof(cmd));
      p[5 + data_words - 1] = 0;
      memcpy(p + 5, src + done, slice);
      done += slice;
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdResolveImage(VkCommandBuffer _commandBuffer,
                   VkImage _srcImage,
                   VkImageLayout srcImageLayout,
                   VkImage _dstImage,
                   VkImageLayout dstImageLayout,
                   uint32_t regionCount,
                   const VkImageResolve *pRegions)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_image, src, _srcImage);
   KS_FROM_HANDLE(ks_image, dst, _dstImage);

   uint32_t done = 0;
   while (done < regionCount) {
      uint32_t n = MIN2(regionCount - done, 200u);
      uint32_t words = 6u + n * 17u;
      uint32_t *p = ks_cmd_reserve(cb, words);
      if (!p)
         return;

      struct kvk_cmd_copy_image cmd = {
         .hdr = KVK_CMD_HDR(KVK_CMD_RESOLVE_IMAGE, words, n & 0x3ffu),
         .src_img = src ? src->id : KVK_ID_NONE,
         .src_layout = srcImageLayout,
         .dst_img = dst ? dst->id : KVK_ID_NONE,
         .dst_layout = dstImageLayout,
         .count = n,
      };
      memcpy(p, &cmd, sizeof(cmd));

      struct kvk_img_copy *out = (struct kvk_img_copy *)(p + 6);
      for (uint32_t i = 0; i < n; i++) {
         const VkImageResolve *r = &pRegions[done + i];
         out[i] = (struct kvk_img_copy){
            .src_subresource = ks_pack_subres_layers(&r->srcSubresource),
            .src_x = r->srcOffset.x, .src_y = r->srcOffset.y, .src_z = r->srcOffset.z,
            .dst_subresource = ks_pack_subres_layers(&r->dstSubresource),
            .dst_x = r->dstOffset.x, .dst_y = r->dstOffset.y, .dst_z = r->dstOffset.z,
            .extent_w = r->extent.width, .extent_h = r->extent.height, .extent_d = r->extent.depth,
         };
      }
      done += n;
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdResolveImage2(VkCommandBuffer _commandBuffer,
                    const VkResolveImageInfo2 *pInfo)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_image, src, pInfo->srcImage);
   KS_FROM_HANDLE(ks_image, dst, pInfo->dstImage);

   uint32_t regionCount = pInfo->regionCount;
   uint32_t done = 0;
   while (done < regionCount) {
      uint32_t n = MIN2(regionCount - done, 200u);
      uint32_t words = 6u + n * 17u;
      uint32_t *p = ks_cmd_reserve(cb, words);
      if (!p)
         return;

      struct kvk_cmd_copy_image cmd = {
         .hdr = KVK_CMD_HDR(KVK_CMD_RESOLVE_IMAGE, words, n & 0x3ffu),
         .src_img = src ? src->id : KVK_ID_NONE,
         .src_layout = pInfo->srcImageLayout,
         .dst_img = dst ? dst->id : KVK_ID_NONE,
         .dst_layout = pInfo->dstImageLayout,
         .count = n,
      };
      memcpy(p, &cmd, sizeof(cmd));

      struct kvk_img_copy *out = (struct kvk_img_copy *)(p + 6);
      for (uint32_t i = 0; i < n; i++) {
         const VkImageResolve2 *r = &pInfo->pRegions[done + i];
         out[i] = (struct kvk_img_copy){
            .src_subresource = ks_pack_subres_layers(&r->srcSubresource),
            .src_x = r->srcOffset.x, .src_y = r->srcOffset.y, .src_z = r->srcOffset.z,
            .dst_subresource = ks_pack_subres_layers(&r->dstSubresource),
            .dst_x = r->dstOffset.x, .dst_y = r->dstOffset.y, .dst_z = r->dstOffset.z,
            .extent_w = r->extent.width, .extent_h = r->extent.height, .extent_d = r->extent.depth,
         };
      }
      done += n;
   }
}

/* ------------------------------------------------------------------------
 * Barriers
 * ------------------------------------------------------------------------ */

VKAPI_ATTR void VKAPI_CALL
ks_CmdPipelineBarrier(VkCommandBuffer _commandBuffer,
                      VkPipelineStageFlags srcStageMask,
                      VkPipelineStageFlags dstStageMask,
                      VkDependencyFlags dependencyFlags,
                      uint32_t memoryBarrierCount,
                      const VkMemoryBarrier *pMemoryBarriers,
                      uint32_t bufferMemoryBarrierCount,
                      const VkBufferMemoryBarrier *pBufferMemoryBarriers,
                      uint32_t imageMemoryBarrierCount,
                      const VkImageMemoryBarrier *pImageMemoryBarriers)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);

   uint64_t words64 = 6ull + (uint64_t)memoryBarrierCount * 2ull +
                      (uint64_t)bufferMemoryBarrierCount * 9ull +
                      (uint64_t)imageMemoryBarrierCount * 12ull;
   uint32_t max_words = (KS_CHUNK_SIZE - KS_CHUNK_TAIL_RESERVE) / 4u - 2u;
   if (words64 > max_words || memoryBarrierCount > 0xffffu ||
       bufferMemoryBarrierCount > 0xffffu || imageMemoryBarrierCount > 0xffffu) {
      /* Split huge barrier calls cleanly without overflowing chunk or uint16 counts. */
      for (uint32_t off = 0; off < memoryBarrierCount; off += 1024u) {
         uint32_t n = MIN2(1024u, memoryBarrierCount - off);
         ks_CmdPipelineBarrier(_commandBuffer, srcStageMask, dstStageMask, dependencyFlags,
                               n, pMemoryBarriers + off, 0, NULL, 0, NULL);
      }
      for (uint32_t off = 0; off < bufferMemoryBarrierCount; off += 256u) {
         uint32_t n = MIN2(256u, bufferMemoryBarrierCount - off);
         ks_CmdPipelineBarrier(_commandBuffer, srcStageMask, dstStageMask, dependencyFlags,
                               0, NULL, n, pBufferMemoryBarriers + off, 0, NULL);
      }
      for (uint32_t off = 0; off < imageMemoryBarrierCount; off += 256u) {
         uint32_t n = MIN2(256u, imageMemoryBarrierCount - off);
         ks_CmdPipelineBarrier(_commandBuffer, srcStageMask, dstStageMask, dependencyFlags,
                               0, NULL, 0, NULL, n, pImageMemoryBarriers + off);
      }
      return;
   }

   uint32_t words = (uint32_t)words64;
   uint32_t *body = ks_cmd_reserve_hdr(cb, KVK_CMD_PIPELINE_BARRIER, words, 0);
   if (!body)
      return;

   struct kvk_cmd_pipeline_barrier cmd = {
      .hdr = 0,
      .src_stage_mask = srcStageMask,
      .dst_stage_mask = dstStageMask,
      .dep_flags = dependencyFlags,
      .mem_count = (uint16_t)memoryBarrierCount,
      .buf_count = (uint16_t)bufferMemoryBarrierCount,
      .img_count = (uint16_t)imageMemoryBarrierCount,
      .pad = 0,
   };
   memcpy(body, (const uint8_t *)&cmd + 4u, sizeof(cmd) - 4u);

   uint8_t *out = (uint8_t *)(body + 5);
   for (uint32_t i = 0; i < memoryBarrierCount; i++) {
      struct kvk_mem_barrier mb = {
         .src_access = pMemoryBarriers[i].srcAccessMask,
         .dst_access = pMemoryBarriers[i].dstAccessMask,
      };
      memcpy(out, &mb, sizeof(mb));
      out += sizeof(mb);
   }
   for (uint32_t i = 0; i < bufferMemoryBarrierCount; i++) {
      const VkBufferMemoryBarrier *b = &pBufferMemoryBarriers[i];
      KS_FROM_HANDLE(ks_buffer, buf, b->buffer);
      struct kvk_buf_barrier bb = {
         .src_access = b->srcAccessMask,
         .dst_access = b->dstAccessMask,
         .src_queue_family = b->srcQueueFamilyIndex,
         .dst_queue_family = b->dstQueueFamilyIndex,
         .buf_id = buf ? buf->id : KVK_ID_NONE,
         .offset = kosm_u64_make(b->offset),
         .size = kosm_u64_make(b->size),
      };
      memcpy(out, &bb, sizeof(bb));
      out += sizeof(bb);
   }
   for (uint32_t i = 0; i < imageMemoryBarrierCount; i++) {
      const VkImageMemoryBarrier *im = &pImageMemoryBarriers[i];
      KS_FROM_HANDLE(ks_image, img, im->image);
      struct kvk_img_barrier ib = {
         .src_access = im->srcAccessMask,
         .dst_access = im->dstAccessMask,
         .old_layout = im->oldLayout,
         .new_layout = im->newLayout,
         .src_queue_family = im->srcQueueFamilyIndex,
         .dst_queue_family = im->dstQueueFamilyIndex,
         .img_id = img ? img->id : KVK_ID_NONE,
         .aspect_mask = im->subresourceRange.aspectMask,
         .base_mip_level = im->subresourceRange.baseMipLevel,
         .level_count = im->subresourceRange.levelCount,
         .base_array_layer = im->subresourceRange.baseArrayLayer,
         .layer_count = im->subresourceRange.layerCount,
      };
      memcpy(out, &ib, sizeof(ib));
      out += sizeof(ib);
   }
}

static void
ks_emit_pipeline_barrier2_slice(struct ks_command_buffer *cb,
                                VkDependencyFlags dep_flags,
                                uint32_t mem_n, const VkMemoryBarrier2 *mems,
                                uint32_t buf_n, const VkBufferMemoryBarrier2 *bufs,
                                uint32_t img_n, const VkImageMemoryBarrier2 *imgs)
{
   uint32_t words = 4u + mem_n * 8u + buf_n * 16u + img_n * 18u;
   uint32_t *p = ks_cmd_reserve(cb, words);
   if (!p)
      return;

   struct kvk_cmd_pipeline_barrier2 cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_PIPELINE_BARRIER2, words, 0),
      .dep_flags = dep_flags,
      .mem_count = (uint16_t)mem_n,
      .buf_count = (uint16_t)buf_n,
      .img_count = (uint16_t)img_n,
      .pad = 0,
   };
   memcpy(p, &cmd, sizeof(cmd));

   uint8_t *out = (uint8_t *)(p + 4);
   for (uint32_t i = 0; i < mem_n; i++) {
      struct kvk_mem_barrier2 mb = {
         .src_stage = kosm_u64_make(mems[i].srcStageMask),
         .src_access = kosm_u64_make(mems[i].srcAccessMask),
         .dst_stage = kosm_u64_make(mems[i].dstStageMask),
         .dst_access = kosm_u64_make(mems[i].dstAccessMask),
      };
      memcpy(out, &mb, sizeof(mb));
      out += sizeof(mb);
   }
   for (uint32_t i = 0; i < buf_n; i++) {
      const VkBufferMemoryBarrier2 *b = &bufs[i];
      KS_FROM_HANDLE(ks_buffer, buf, b->buffer);
      struct kvk_buf_barrier2 bb = {
         .src_stage = kosm_u64_make(b->srcStageMask),
         .src_access = kosm_u64_make(b->srcAccessMask),
         .dst_stage = kosm_u64_make(b->dstStageMask),
         .dst_access = kosm_u64_make(b->dstAccessMask),
         .src_queue_family = b->srcQueueFamilyIndex,
         .dst_queue_family = b->dstQueueFamilyIndex,
         .buf_id = buf ? buf->id : KVK_ID_NONE,
         .pad = 0,
         .offset = kosm_u64_make(b->offset),
         .size = kosm_u64_make(b->size),
      };
      memcpy(out, &bb, sizeof(bb));
      out += sizeof(bb);
   }
   for (uint32_t i = 0; i < img_n; i++) {
      const VkImageMemoryBarrier2 *im = &imgs[i];
      KS_FROM_HANDLE(ks_image, img, im->image);
      struct kvk_img_barrier2 ib = {
         .src_stage = kosm_u64_make(im->srcStageMask),
         .src_access = kosm_u64_make(im->srcAccessMask),
         .dst_stage = kosm_u64_make(im->dstStageMask),
         .dst_access = kosm_u64_make(im->dstAccessMask),
         .old_layout = im->oldLayout,
         .new_layout = im->newLayout,
         .src_queue_family = im->srcQueueFamilyIndex,
         .dst_queue_family = im->dstQueueFamilyIndex,
         .img_id = img ? img->id : KVK_ID_NONE,
         .aspect_mask = im->subresourceRange.aspectMask,
         .base_mip_level = im->subresourceRange.baseMipLevel,
         .level_count = im->subresourceRange.levelCount,
         .base_array_layer = im->subresourceRange.baseArrayLayer,
         .layer_count = im->subresourceRange.layerCount,
      };
      memcpy(out, &ib, sizeof(ib));
      out += sizeof(ib);
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdPipelineBarrier2(VkCommandBuffer _commandBuffer,
                       const VkDependencyInfo *pDependencyInfo)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);

   uint32_t mem_n = pDependencyInfo->memoryBarrierCount;
   uint32_t buf_n = pDependencyInfo->bufferMemoryBarrierCount;
   uint32_t img_n = pDependencyInfo->imageMemoryBarrierCount;

   uint64_t total_words = 4ull + (uint64_t)mem_n * 8ull +
                          (uint64_t)buf_n * 16ull + (uint64_t)img_n * 18ull;
   if (likely(total_words <= 4095ull)) {
      ks_emit_pipeline_barrier2_slice(cb, pDependencyInfo->dependencyFlags,
                                      mem_n, pDependencyInfo->pMemoryBarriers,
                                      buf_n, pDependencyInfo->pBufferMemoryBarriers,
                                      img_n, pDependencyInfo->pImageMemoryBarriers);
      return;
   }

   for (uint32_t done = 0; done < mem_n;) {
      uint32_t n = MIN2(mem_n - done, 500u);
      ks_emit_pipeline_barrier2_slice(cb, pDependencyInfo->dependencyFlags,
                                      n, pDependencyInfo->pMemoryBarriers + done,
                                      0, NULL, 0, NULL);
      done += n;
   }
   for (uint32_t done = 0; done < buf_n;) {
      uint32_t n = MIN2(buf_n - done, 250u);
      ks_emit_pipeline_barrier2_slice(cb, pDependencyInfo->dependencyFlags,
                                      0, NULL,
                                      n, pDependencyInfo->pBufferMemoryBarriers + done,
                                      0, NULL);
      done += n;
   }
   for (uint32_t done = 0; done < img_n;) {
      uint32_t n = MIN2(img_n - done, 220u);
      ks_emit_pipeline_barrier2_slice(cb, pDependencyInfo->dependencyFlags,
                                      0, NULL, 0, NULL,
                                      n, pDependencyInfo->pImageMemoryBarriers + done);
      done += n;
   }
}

/* ------------------------------------------------------------------------
 * Query Commands
 * ------------------------------------------------------------------------ */

VKAPI_ATTR void VKAPI_CALL
ks_CmdResetQueryPool(VkCommandBuffer _commandBuffer,
                     VkQueryPool _queryPool,
                     uint32_t firstQuery,
                     uint32_t queryCount)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_query_pool, qp, _queryPool);
   uint32_t *p = ks_cmd_reserve(cb, 4);
   if (!p)
      return;
   struct kvk_cmd_query cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_RESET_QUERY_POOL, 4, 0),
      .pool_id = qp ? qp->id : KVK_ID_NONE,
      .first_query = firstQuery,
      .count_or_stage = queryCount,
   };
   memcpy(p, &cmd, sizeof(cmd));
   ks_cb_note_query_op(cb, qp, firstQuery, queryCount, 1u);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdBeginQuery(VkCommandBuffer _commandBuffer,
                 VkQueryPool _queryPool,
                 uint32_t query,
                 VkQueryControlFlags flags)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_query_pool, qp, _queryPool);
   uint32_t *p = ks_cmd_reserve(cb, 4);
   if (!p)
      return;
   struct kvk_cmd_query cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_BEGIN_QUERY, 4, flags & 0x3ffu),
      .pool_id = qp ? qp->id : KVK_ID_NONE,
      .first_query = query,
      .count_or_stage = flags,
   };
   memcpy(p, &cmd, sizeof(cmd));
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdEndQuery(VkCommandBuffer _commandBuffer,
               VkQueryPool _queryPool,
               uint32_t query)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_query_pool, qp, _queryPool);
   uint32_t *p = ks_cmd_reserve(cb, 4);
   if (!p)
      return;
   struct kvk_cmd_query cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_END_QUERY, 4, 0),
      .pool_id = qp ? qp->id : KVK_ID_NONE,
      .first_query = query,
      .count_or_stage = 0,
   };
   memcpy(p, &cmd, sizeof(cmd));
   ks_cb_note_query_op(cb, qp, query, cb->cur_view_count ? cb->cur_view_count : 1u, 0u);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdWriteTimestamp(VkCommandBuffer _commandBuffer,
                     VkPipelineStageFlagBits pipelineStage,
                     VkQueryPool _queryPool,
                     uint32_t query)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_query_pool, qp, _queryPool);
   uint32_t *p = ks_cmd_reserve(cb, 4);
   if (!p)
      return;
   struct kvk_cmd_query cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_WRITE_TIMESTAMP, 4, 0),
      .pool_id = qp ? qp->id : KVK_ID_NONE,
      .first_query = query,
      .count_or_stage = (uint32_t)pipelineStage,
   };
   memcpy(p, &cmd, sizeof(cmd));
   ks_cb_note_query_op(cb, qp, query, cb->cur_view_count ? cb->cur_view_count : 1u, 0u);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdWriteTimestamp2(VkCommandBuffer _commandBuffer,
                      VkPipelineStageFlags2 stage,
                      VkQueryPool _queryPool,
                      uint32_t query)
{
   ks_CmdWriteTimestamp(_commandBuffer,
                        (VkPipelineStageFlagBits)ks_stage2_to_stage1(stage),
                        _queryPool, query);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdBeginQueryIndexedEXT(VkCommandBuffer _commandBuffer,
                           VkQueryPool _queryPool,
                           uint32_t query,
                           VkQueryControlFlags flags,
                           uint32_t index)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_query_pool, qp, _queryPool);
   uint32_t *p = ks_cmd_reserve(cb, 5);
   if (!p)
      return;
   struct kvk_cmd_query_indexed cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_BEGIN_QUERY_INDEXED, 5, flags & 0x3ffu),
      .pool_id = qp ? qp->id : KVK_ID_NONE,
      .query = query,
      .index = index,
      .pad = 0,
   };
   memcpy(p, &cmd, sizeof(cmd));
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdEndQueryIndexedEXT(VkCommandBuffer _commandBuffer,
                         VkQueryPool _queryPool,
                         uint32_t query,
                         uint32_t index)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_query_pool, qp, _queryPool);
   uint32_t *p = ks_cmd_reserve(cb, 5);
   if (!p)
      return;
   struct kvk_cmd_query_indexed cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_END_QUERY_INDEXED, 5, 0),
      .pool_id = qp ? qp->id : KVK_ID_NONE,
      .query = query,
      .index = index,
      .pad = 0,
   };
   memcpy(p, &cmd, sizeof(cmd));
   ks_cb_note_query_op(cb, qp, query, cb->cur_view_count ? cb->cur_view_count : 1u, 0u);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdCopyQueryPoolResults(VkCommandBuffer _commandBuffer,
                           VkQueryPool _queryPool,
                           uint32_t firstQuery,
                           uint32_t queryCount,
                           VkBuffer _dstBuffer,
                           VkDeviceSize dstOffset,
                           VkDeviceSize stride,
                           VkQueryResultFlags flags)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_query_pool, qp, _queryPool);
   KS_FROM_HANDLE(ks_buffer, buf, _dstBuffer);
   uint32_t *p = ks_cmd_reserve(cb, 9);
   if (!p)
      return;
   struct kvk_cmd_copy_query_results cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_COPY_QUERY_POOL_RESULTS, 9, flags & 0x3ffu),
      .pool_id = qp ? qp->id : KVK_ID_NONE,
      .first_query = firstQuery,
      .query_count = queryCount,
      .dst_buf_id = buf ? buf->id : KVK_ID_NONE,
      .dst_offset = kosm_u64_make(dstOffset),
      .stride = kosm_u64_make(stride),
   };
   memcpy(p, &cmd, sizeof(cmd));
}

/* ------------------------------------------------------------------------
 * Event Commands
 * ------------------------------------------------------------------------ */

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetEvent(VkCommandBuffer _commandBuffer,
               VkEvent _event,
               VkPipelineStageFlags stageMask)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_event, ev, _event);
   uint32_t *p = ks_cmd_reserve(cb, 3);
   if (!p)
      return;
   struct kvk_cmd_event cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_SET_EVENT, 3, 0),
      .event_id = ev ? ev->id : KVK_ID_NONE,
      .stage_mask = stageMask,
   };
   memcpy(p, &cmd, sizeof(cmd));
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdResetEvent(VkCommandBuffer _commandBuffer,
                 VkEvent _event,
                 VkPipelineStageFlags stageMask)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   KS_FROM_HANDLE(ks_event, ev, _event);
   uint32_t *p = ks_cmd_reserve(cb, 3);
   if (!p)
      return;
   struct kvk_cmd_event cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_RESET_EVENT, 3, 0),
      .event_id = ev ? ev->id : KVK_ID_NONE,
      .stage_mask = stageMask,
   };
   memcpy(p, &cmd, sizeof(cmd));
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdWaitEvents(VkCommandBuffer _commandBuffer,
                 uint32_t eventCount,
                 const VkEvent *pEvents,
                 VkPipelineStageFlags srcStageMask,
                 VkPipelineStageFlags dstStageMask,
                 uint32_t memoryBarrierCount,
                 const VkMemoryBarrier *pMemoryBarriers,
                 uint32_t bufferMemoryBarrierCount,
                 const VkBufferMemoryBarrier *pBufferMemoryBarriers,
                 uint32_t imageMemoryBarrierCount,
                 const VkImageMemoryBarrier *pImageMemoryBarriers)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   if (eventCount == 0)
      return;

   uint32_t words = 5u + eventCount +
                    memoryBarrierCount * 2u +
                    bufferMemoryBarrierCount * 9u +
                    imageMemoryBarrierCount * 12u;
   if (words > 4095u) {
      /* Emit event wait without barriers, followed by pipeline barrier */
      ks_CmdWaitEvents(_commandBuffer, eventCount, pEvents,
                       srcStageMask, dstStageMask,
                       0, NULL, 0, NULL, 0, NULL);
      ks_CmdPipelineBarrier(_commandBuffer, srcStageMask, dstStageMask, 0,
                            memoryBarrierCount, pMemoryBarriers,
                            bufferMemoryBarrierCount, pBufferMemoryBarriers,
                            imageMemoryBarrierCount, pImageMemoryBarriers);
      return;
   }

   uint32_t *p = ks_cmd_reserve(cb, words);
   if (!p)
      return;

   struct kvk_cmd_wait_events cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_WAIT_EVENTS, words, 0),
      .src_stage_mask = srcStageMask,
      .dst_stage_mask = dstStageMask,
      .event_count = (uint16_t)eventCount,
      .mem_count = (uint16_t)memoryBarrierCount,
      .buf_count = (uint16_t)bufferMemoryBarrierCount,
      .img_count = (uint16_t)imageMemoryBarrierCount,
   };
   memcpy(p, &cmd, sizeof(cmd));

   uint8_t *out = (uint8_t *)(p + 5);
   for (uint32_t i = 0; i < eventCount; i++) {
      KS_FROM_HANDLE(ks_event, ev, pEvents[i]);
      uint32_t eid = ev ? ev->id : KVK_ID_NONE;
      memcpy(out, &eid, sizeof(eid));
      out += sizeof(eid);
   }
   for (uint32_t i = 0; i < memoryBarrierCount; i++) {
      struct kvk_mem_barrier mb = {
         .src_access = pMemoryBarriers[i].srcAccessMask,
         .dst_access = pMemoryBarriers[i].dstAccessMask,
      };
      memcpy(out, &mb, sizeof(mb));
      out += sizeof(mb);
   }
   for (uint32_t i = 0; i < bufferMemoryBarrierCount; i++) {
      const VkBufferMemoryBarrier *b = &pBufferMemoryBarriers[i];
      KS_FROM_HANDLE(ks_buffer, buf, b->buffer);
      struct kvk_buf_barrier bb = {
         .src_access = b->srcAccessMask,
         .dst_access = b->dstAccessMask,
         .src_queue_family = b->srcQueueFamilyIndex,
         .dst_queue_family = b->dstQueueFamilyIndex,
         .buf_id = buf ? buf->id : KVK_ID_NONE,
         .offset = kosm_u64_make(b->offset),
         .size = kosm_u64_make(b->size),
      };
      memcpy(out, &bb, sizeof(bb));
      out += sizeof(bb);
   }
   for (uint32_t i = 0; i < imageMemoryBarrierCount; i++) {
      const VkImageMemoryBarrier *im = &pImageMemoryBarriers[i];
      KS_FROM_HANDLE(ks_image, img, im->image);
      struct kvk_img_barrier ib = {
         .src_access = im->srcAccessMask,
         .dst_access = im->dstAccessMask,
         .old_layout = im->oldLayout,
         .new_layout = im->newLayout,
         .src_queue_family = im->srcQueueFamilyIndex,
         .dst_queue_family = im->dstQueueFamilyIndex,
         .img_id = img ? img->id : KVK_ID_NONE,
         .aspect_mask = im->subresourceRange.aspectMask,
         .base_mip_level = im->subresourceRange.baseMipLevel,
         .level_count = im->subresourceRange.levelCount,
         .base_array_layer = im->subresourceRange.baseArrayLayer,
         .layer_count = im->subresourceRange.layerCount,
      };
      memcpy(out, &ib, sizeof(ib));
      out += sizeof(ib);
   }
}

static VkPipelineStageFlags
ks_dep_info_stages(const VkDependencyInfo *di, bool is_src)
{
   VkPipelineStageFlags2 acc = 0;
   for (uint32_t i = 0; i < di->memoryBarrierCount; i++)
      acc |= is_src ? di->pMemoryBarriers[i].srcStageMask
                    : di->pMemoryBarriers[i].dstStageMask;
   for (uint32_t i = 0; i < di->bufferMemoryBarrierCount; i++)
      acc |= is_src ? di->pBufferMemoryBarriers[i].srcStageMask
                    : di->pBufferMemoryBarriers[i].dstStageMask;
   for (uint32_t i = 0; i < di->imageMemoryBarrierCount; i++)
      acc |= is_src ? di->pImageMemoryBarriers[i].srcStageMask
                    : di->pImageMemoryBarriers[i].dstStageMask;
   return ks_stage2_to_stage1(acc ? acc : VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetEvent2(VkCommandBuffer _commandBuffer,
                VkEvent _event,
                const VkDependencyInfo *pDependencyInfo)
{
   VkPipelineStageFlags stage = pDependencyInfo
                                   ? ks_dep_info_stages(pDependencyInfo, true)
                                   : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
   ks_CmdSetEvent(_commandBuffer, _event, stage);
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdResetEvent2(VkCommandBuffer _commandBuffer,
                  VkEvent _event,
                  VkPipelineStageFlags2 stageMask)
{
   ks_CmdResetEvent(_commandBuffer, _event, ks_stage2_to_stage1(stageMask));
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdWaitEvents2(VkCommandBuffer _commandBuffer,
                  uint32_t eventCount,
                  const VkEvent *pEvents,
                  const VkDependencyInfo *pDependencyInfos)
{
   if (eventCount == 0)
      return;

   VkPipelineStageFlags src_stage = 0;
   VkPipelineStageFlags dst_stage = 0;
   for (uint32_t i = 0; i < eventCount; i++) {
      src_stage |= ks_dep_info_stages(&pDependencyInfos[i], true);
      dst_stage |= ks_dep_info_stages(&pDependencyInfos[i], false);
   }
   ks_CmdWaitEvents(_commandBuffer, eventCount, pEvents,
                    src_stage ? src_stage : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    dst_stage ? dst_stage : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                    0, NULL, 0, NULL, 0, NULL);
   for (uint32_t i = 0; i < eventCount; i++)
      ks_CmdPipelineBarrier2(_commandBuffer, &pDependencyInfos[i]);
}

/* Safe overrides for vk_common_Cmd* entrypoints that otherwise cast
 * VkCommandBuffer to struct vk_command_buffer (ks_command_buffer embeds
 * struct vk_object_base only). */
VKAPI_ATTR void VKAPI_CALL
ks_CmdBeginDebugUtilsLabelEXT(VkCommandBuffer _commandBuffer,
                              const VkDebugUtilsLabelEXT *pLabelInfo)
{
   (void)_commandBuffer;
   (void)pLabelInfo;
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdEndDebugUtilsLabelEXT(VkCommandBuffer _commandBuffer)
{
   (void)_commandBuffer;
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdInsertDebugUtilsLabelEXT(VkCommandBuffer _commandBuffer,
                               const VkDebugUtilsLabelEXT *pLabelInfo)
{
   (void)_commandBuffer;
   (void)pLabelInfo;
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdDebugMarkerBeginEXT(VkCommandBuffer _commandBuffer,
                          const VkDebugMarkerMarkerInfoEXT *pMarkerInfo)
{
   (void)_commandBuffer;
   (void)pMarkerInfo;
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdDebugMarkerEndEXT(VkCommandBuffer _commandBuffer)
{
   (void)_commandBuffer;
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdDebugMarkerInsertEXT(VkCommandBuffer _commandBuffer,
                           const VkDebugMarkerMarkerInfoEXT *pMarkerInfo)
{
   (void)_commandBuffer;
   (void)pMarkerInfo;
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetDeviceMask(VkCommandBuffer _commandBuffer, uint32_t deviceMask)
{
   (void)_commandBuffer;
   (void)deviceMask;
}

VKAPI_ATTR void VKAPI_CALL
ks_CmdDispatchBase(VkCommandBuffer _commandBuffer,
                   uint32_t baseGroupX, uint32_t baseGroupY, uint32_t baseGroupZ,
                   uint32_t groupCountX, uint32_t groupCountY, uint32_t groupCountZ)
{
   KS_FROM_HANDLE(ks_command_buffer, cb, _commandBuffer);
   uint32_t *p = ks_cmd_reserve(cb, 7);
   if (!p)
      return;
   struct kvk_cmd_dispatch_base cmd = {
      .hdr = KVK_CMD_HDR(KVK_CMD_DISPATCH_BASE, 7, 0),
      .base_x = baseGroupX,
      .base_y = baseGroupY,
      .base_z = baseGroupZ,
      .count_x = groupCountX,
      .count_y = groupCountY,
      .count_z = groupCountZ,
   };
   memcpy(p, &cmd, sizeof(cmd));
}

/* Safe overrides for the 14 unadvertised VK_EXT_extended_dynamic_state3
 * setters so vkGetDeviceProcAddr never falls back to vk_common_CmdSet*EXT
 * (which casts VkCommandBuffer to struct vk_command_buffer and smashes heap). */
VKAPI_ATTR void VKAPI_CALL
ks_CmdSetTessellationDomainOriginEXT(VkCommandBuffer _cb, VkTessellationDomainOrigin o)
{ (void)_cb; (void)o; }

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetRasterizationSamplesEXT(VkCommandBuffer _cb, VkSampleCountFlagBits s)
{ (void)_cb; (void)s; }

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetSampleMaskEXT(VkCommandBuffer _cb, VkSampleCountFlagBits s, const VkSampleMask *m)
{ (void)_cb; (void)s; (void)m; }

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetAlphaToCoverageEnableEXT(VkCommandBuffer _cb, VkBool32 e)
{ (void)_cb; (void)e; }

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetAlphaToOneEnableEXT(VkCommandBuffer _cb, VkBool32 e)
{ (void)_cb; (void)e; }

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetDepthClipEnableEXT(VkCommandBuffer _cb, VkBool32 e)
{ (void)_cb; (void)e; }

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetColorBlendAdvancedEXT(VkCommandBuffer _cb, uint32_t f, uint32_t c,
                               const VkColorBlendAdvancedEXT *p)
{ (void)_cb; (void)f; (void)c; (void)p; }

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetRasterizationStreamEXT(VkCommandBuffer _cb, uint32_t s)
{ (void)_cb; (void)s; }

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetConservativeRasterizationModeEXT(VkCommandBuffer _cb,
                                          VkConservativeRasterizationModeEXT m)
{ (void)_cb; (void)m; }

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetExtraPrimitiveOverestimationSizeEXT(VkCommandBuffer _cb, float sz)
{ (void)_cb; (void)sz; }

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetDepthClipNegativeOneToOneEXT(VkCommandBuffer _cb, VkBool32 n)
{ (void)_cb; (void)n; }

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetLineRasterizationModeEXT(VkCommandBuffer _cb, VkLineRasterizationModeEXT m)
{ (void)_cb; (void)m; }

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetLineStippleEnableEXT(VkCommandBuffer _cb, VkBool32 e)
{ (void)_cb; (void)e; }

VKAPI_ATTR void VKAPI_CALL
ks_CmdSetSampleLocationsEnableEXT(VkCommandBuffer _cb, VkBool32 e)
{ (void)_cb; (void)e; }
