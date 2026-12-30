/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Host unit tests for Wave 3A Vulkan command buffer barriers, render-pass
 * joining, narrowed split conditions, multi-slice BLIT batching, small-draw
 * unroll, 16-byte upload alignment, and redundant root upload elimination.
 *
 * Links directly against the compiled kk_cmd_buffer.c, kk_cmd_draw.c, and
 * kk_cmd_copy.c (KK_REMOTE=1) with a spy mtl_* backend that records every
 * encoder open/close, barrier, store action, blit copy, draw, and address bind.
 */

#include "kk_bo.h"
#include "kk_buffer.h"
#include "kk_cmd_buffer.h"
#include "kk_cmd_pool.h"
#include "kk_descriptor_set.h"
#include "kk_descriptor_set_layout.h"
#include "kk_device.h"
#include "kk_entrypoints.h"
#include "kk_format.h"
#include "kk_image.h"
#include "kk_image_view.h"
#include "kk_instance.h"
#include "kk_physical_device.h"
#include "kk_shader.h"

#include "kosmickrisp/bridge/mtl_bridge.h"

#include "vulkan/runtime/vk_pipeline_layout.h"
#include "vulkan/runtime/vk_render_pass.h"
#include "vulkan/util/vk_format.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* --- spy event log ------------------------------------------------------- */

enum spy_op {
   SPY_RENDER_BEGIN = 1,
   SPY_COMPUTE_BEGIN,
   SPY_END_ENCODING,
   SPY_BARRIER_STAGES,
   SPY_BARRIER_QUEUE,
   SPY_BARRIER_ENCODER,
   SPY_COLOR_STORE,
   SPY_DEPTH_STORE,
   SPY_STENCIL_STORE,
   SPY_COPY_TEX_TO_BUF,
   SPY_COPY_BUF_TO_TEX,
   SPY_SET_ADDR,
   SPY_DRAW,
   SPY_DRAW_INDEXED,
   SPY_RESOLVE_TS,
};

struct spy_event {
   enum spy_op op;
   void *enc;
   uint32_t a;
   uint32_t b;
   uint64_t addr;
};

struct spy_copy {
   bool to_buf;
   size_t offset;
   size_t stride;
   size_t size_2d;
   size_t depth;
   size_t slice;
   enum mtl_blit_options options;
};

static struct spy_event g_log[2048];
static uint32_t g_log_len;
static struct spy_copy g_copies[256];
static uint32_t g_copy_len;
static uint32_t g_alloc_bo_calls;
static uint64_t g_last_alloc_bo_size;

static void
spy_clear(void)
{
   g_log_len = 0;
   g_copy_len = 0;
   g_alloc_bo_calls = 0;
   g_last_alloc_bo_size = 0;
}

static void
spy_push(enum spy_op op, void *enc, uint32_t a, uint32_t b, uint64_t addr)
{
   assert(g_log_len < ARRAY_SIZE(g_log));
   g_log[g_log_len++] = (struct spy_event){op, enc, a, b, addr};
}

static uint32_t
spy_count(enum spy_op op)
{
   uint32_t n = 0;
   for (uint32_t i = 0; i < g_log_len; i++)
      if (g_log[i].op == op)
         n++;
   return n;
}

struct spy_encoder {
   bool is_render;
   enum mtl_stages used_stages;
};

static uint32_t g_bo_next_id = 1;
static uint8_t g_upload_mem[16][KK_CMD_BO_SIZE];
static uint32_t g_upload_bo_idx;
static bool g_meta_resolve_called;

/* --- minimal mtl_* / kosm_* / kk_* spy backend --------------------------- */

void
mtl_release(void *obj)
{
   free(obj);
}

mtl_command_allocator *
kk_cmd_pool_get_allocator(struct kk_cmd_pool *pool)
{
   (void)pool;
   return calloc(1, 16);
}

void
kk_cmd_pool_return_allocator(struct kk_cmd_pool *pool,
                             mtl_command_allocator *allocator)
{
   (void)pool;
   free(allocator);
}

mtl_command_buffer *
kk_cmd_pool_get_cmd_buf(struct kk_cmd_pool *pool)
{
   (void)pool;
   return calloc(1, 16);
}

void
kk_cmd_pool_return_cmd_buf(struct kk_cmd_pool *pool, mtl_command_buffer *cb)
{
   (void)pool;
   free(cb);
}

VkResult
kk_cmd_pool_alloc_bo(struct kk_cmd_pool *pool, struct kk_cmd_bo **bo_out)
{
   (void)pool;
   struct kk_cmd_bo *cbo = calloc(1, sizeof(*cbo));
   struct kk_bo *bo = calloc(1, sizeof(*bo));
   uint32_t slot = g_upload_bo_idx++ & 15u;
   bo->cpu = g_upload_mem[slot];
   bo->gpu = 0x100000000ull + (uint64_t)(g_bo_next_id++) * 0x100000ull;
   bo->size_B = KK_CMD_BO_SIZE;
   bo->map = (mtl_buffer *)(uintptr_t)0xbeef0001ull;
   cbo->bo = bo;
   *bo_out = cbo;
   return VK_SUCCESS;
}

void
kk_cmd_pool_free_bo_list(struct kk_cmd_pool *pool, struct list_head *bos)
{
   (void)pool;
   list_for_each_entry_safe(struct kk_cmd_bo, cbo, bos, link) {
      list_del(&cbo->link);
      free(cbo->bo);
      free(cbo);
   }
}

VkResult
kk_alloc_bo(struct kk_device *dev, struct vk_object_base *log_obj,
            uint64_t size_B, uint64_t align_B, struct kk_bo **bo_out)
{
   (void)dev;
   (void)log_obj;
   (void)align_B;
   g_alloc_bo_calls++;
   g_last_alloc_bo_size = size_B;
   struct kk_bo *bo = calloc(1, sizeof(*bo));
   bo->cpu = calloc(1, size_B);
   bo->gpu = 0x200000000ull + (uint64_t)(g_bo_next_id++) * 0x1000000ull;
   bo->size_B = size_B;
   bo->map = (mtl_buffer *)(uintptr_t)0xbeef0002ull;
   *bo_out = bo;
   return VK_SUCCESS;
}

VkResult
kk_alloc_bo_private(struct kk_device *dev, struct vk_object_base *log_obj,
                    uint64_t size_B, uint64_t align_B, struct kk_bo **bo_out)
{
   return kk_alloc_bo(dev, log_obj, size_B, align_B, bo_out);
}

void
kk_destroy_bo(struct kk_device *dev, struct kk_bo *bo)
{
   (void)dev;
   if (!bo)
      return;
   free(bo->cpu);
   free(bo);
}

enum mtl_stages
kk_enabled_stages(struct kk_device *dev)
{
   enum mtl_stages s = MTL_STAGE_VERTEX | MTL_STAGE_FRAGMENT |
                       MTL_STAGE_DISPATCH | MTL_STAGE_BLIT;
   if (dev->vk.enabled_features.meshShader ||
       dev->vk.enabled_features.taskShader)
      s |= MTL_STAGE_OBJECTS | MTL_STAGE_MESH;
   return s;
}

mtl_compute_pipeline_state *
kk_device_lib_pipeline(struct kk_device *dev, enum libkk_program idx)
{
   (void)dev;
   return (mtl_compute_pipeline_state *)(uintptr_t)(0x1000 + idx);
}

mtl_compute_pipeline_state *
kk_device_xfb_kernel(struct kk_device *dev, enum kk_xfb_kernel kernel)
{
   (void)dev;
   return (mtl_compute_pipeline_state *)(uintptr_t)(0x2000 + kernel);
}

mtl_depth_stencil_state *
kk_compile_depth_stencil_state(struct kk_device *device,
                               const struct vk_depth_stencil_state *ds,
                               bool has_depth, bool has_stencil)
{
   (void)device;
   (void)ds;
   (void)has_depth;
   (void)has_stencil;
   return calloc(1, 16);
}

const struct kk_target_variant *
kk_shader_target_variant(struct kk_device *dev, struct kk_shader *shader,
                         const struct kk_rendering_state *render)
{
   (void)dev;
   (void)shader;
   (void)render;
   return NULL;
}

void
kk_meta_resolve_rendering(struct kk_cmd_buffer *cmd,
                          const VkRenderingInfo *pRenderingInfo)
{
   (void)cmd;
   (void)pRenderingInfo;
   g_meta_resolve_called = true;
}

void
kk_push_descriptor_set_update(struct kk_push_descriptor_set *push_set,
                              uint32_t write_count,
                              const VkWriteDescriptorSet *writes)
{
   (void)push_set;
   (void)write_count;
   (void)writes;
}

void
kk_push_descriptor_set_update_template(
   struct kk_push_descriptor_set *push_set,
   struct kk_descriptor_set_layout *layout,
   const struct vk_descriptor_update_template *template, const void *data)
{
   (void)push_set;
   (void)layout;
   (void)template;
   (void)data;
}

VKAPI_ATTR void VKAPI_CALL
kk_CmdClearAttachments(VkCommandBuffer commandBuffer, uint32_t attachmentCount,
                       const VkClearAttachment *pAttachments,
                       uint32_t rectCount, const VkClearRect *pRects)
{
   (void)commandBuffer;
   (void)attachmentCount;
   (void)pAttachments;
   (void)rectCount;
   (void)pRects;
}

/* Metal bridge spies */
void
mtl_begin_command_buffer(mtl_command_buffer *cb, mtl_command_allocator *a)
{
   (void)cb;
   (void)a;
}
void
mtl_end_command_buffer(mtl_command_buffer *cb)
{
   (void)cb;
}
void
kosm_cmdbuf_release_stream(mtl_command_buffer *cb)
{
   (void)cb;
}
void
kosm_render_pass_descriptor_reset(mtl_render_pass_descriptor *d)
{
   (void)d;
}
mtl_render_pass_descriptor *
mtl_new_render_pass_descriptor(void)
{
   return calloc(1, 64);
}
mtl_render_pass_attachment_descriptor *
mtl_render_pass_descriptor_get_color_attachment(mtl_render_pass_descriptor *d,
                                                uint32_t i)
{
   (void)i;
   return (mtl_render_pass_attachment_descriptor *)d;
}
mtl_render_pass_attachment_descriptor *
mtl_render_pass_descriptor_get_depth_attachment(mtl_render_pass_descriptor *d)
{
   return (mtl_render_pass_attachment_descriptor *)d;
}
mtl_render_pass_attachment_descriptor *
mtl_render_pass_descriptor_get_stencil_attachment(mtl_render_pass_descriptor *d)
{
   return (mtl_render_pass_attachment_descriptor *)d;
}
void mtl_render_pass_attachment_descriptor_set_texture(mtl_render_pass_attachment_descriptor *d, mtl_texture *t) { (void)d; (void)t; }
void mtl_render_pass_attachment_descriptor_set_level(mtl_render_pass_attachment_descriptor *d, uint32_t l) { (void)d; (void)l; }
void mtl_render_pass_attachment_descriptor_set_slice(mtl_render_pass_attachment_descriptor *d, uint32_t s) { (void)d; (void)s; }
void mtl_render_pass_attachment_descriptor_set_load_action(mtl_render_pass_attachment_descriptor *d, enum mtl_load_action a) { (void)d; (void)a; }
void mtl_render_pass_attachment_descriptor_set_store_action(mtl_render_pass_attachment_descriptor *d, enum mtl_store_action a) { (void)d; (void)a; }
void mtl_render_pass_attachment_descriptor_set_resolve_texture(mtl_render_pass_attachment_descriptor *d, mtl_texture *t) { (void)d; (void)t; }
void mtl_render_pass_attachment_descriptor_set_resolve_level(mtl_render_pass_attachment_descriptor *d, uint32_t l) { (void)d; (void)l; }
void mtl_render_pass_attachment_descriptor_set_resolve_slice(mtl_render_pass_attachment_descriptor *d, uint32_t s) { (void)d; (void)s; }
void mtl_render_pass_attachment_descriptor_set_clear_color(mtl_render_pass_attachment_descriptor *d, struct mtl_clear_color c) { (void)d; (void)c; }
void mtl_render_pass_attachment_descriptor_set_clear_depth(mtl_render_pass_attachment_descriptor *d, double v) { (void)d; (void)v; }
void mtl_render_pass_attachment_descriptor_set_clear_stencil(mtl_render_pass_attachment_descriptor *d, uint32_t v) { (void)d; (void)v; }
void mtl_render_pass_attachment_descriptor_set_depth_resolve_filter(mtl_render_pass_attachment_descriptor *d, enum mtl_depth_resolve_filter f) { (void)d; (void)f; }
void mtl_render_pass_attachment_descriptor_set_stencil_resolve_filter(mtl_render_pass_attachment_descriptor *d, enum mtl_stencil_resolve_filter f) { (void)d; (void)f; }
void mtl_render_pass_descriptor_set_render_target_width(mtl_render_pass_descriptor *d, uint32_t w) { (void)d; (void)w; }
void mtl_render_pass_descriptor_set_render_target_height(mtl_render_pass_descriptor *d, uint32_t h) { (void)d; (void)h; }
void mtl_render_pass_descriptor_set_render_target_array_length(mtl_render_pass_descriptor *d, uint32_t l) { (void)d; (void)l; }
void mtl_render_pass_descriptor_set_default_raster_sample_count(mtl_render_pass_descriptor *d, uint32_t s) { (void)d; (void)s; }
void mtl_render_pass_descriptor_set_visibility_buffer(mtl_render_pass_descriptor *d, mtl_buffer *b) { (void)d; (void)b; }
void mtl_render_pass_descriptor_set_sample_positions(mtl_render_pass_descriptor *d, const struct mtl_sample_position *p, uint32_t n) { (void)d; (void)p; (void)n; }

mtl_render_encoder *
mtl_new_render_command_encoder_with_descriptor(mtl_command_buffer *cb,
                                               mtl_render_pass_descriptor *d)
{
   (void)cb;
   (void)d;
   struct spy_encoder *e = calloc(1, sizeof(*e));
   e->is_render = true;
   spy_push(SPY_RENDER_BEGIN, e, 0, 0, 0);
   return e;
}

mtl_compute_encoder *
mtl_new_compute_command_encoder(mtl_command_buffer *cb)
{
   (void)cb;
   struct spy_encoder *e = calloc(1, sizeof(*e));
   e->is_render = false;
   spy_push(SPY_COMPUTE_BEGIN, e, 0, 0, 0);
   return e;
}

void
mtl_end_encoding(void *enc)
{
   spy_push(SPY_END_ENCODING, enc, 0, 0, 0);
}

void
mtl_barrier_after_stages(void *enc, enum mtl_stages after,
                         enum mtl_stages before,
                         enum mtl_visibility_options vis)
{
   (void)vis;
   spy_push(SPY_BARRIER_STAGES, enc, after, before, 0);
}

void
mtl_barrier_after_queue_stages(void *enc, enum mtl_stages after,
                               enum mtl_stages before,
                               enum mtl_visibility_options vis)
{
   (void)vis;
   spy_push(SPY_BARRIER_QUEUE, enc, after, before, 0);
}

void
mtl_barrier_after_encoder_stages(void *enc, enum mtl_stages after,
                                 enum mtl_stages before,
                                 enum mtl_visibility_options vis)
{
   (void)vis;
   spy_push(SPY_BARRIER_ENCODER, enc, after, before, 0);
}

void
mtl_render_set_color_store_action(mtl_render_encoder *enc,
                                  enum mtl_store_action action, uint32_t index)
{
   spy_push(SPY_COLOR_STORE, enc, index, action, 0);
}

void
mtl_render_set_depth_store_action(mtl_render_encoder *enc,
                                  enum mtl_store_action action)
{
   spy_push(SPY_DEPTH_STORE, enc, 0, action, 0);
}

void
mtl_render_set_stencil_store_action(mtl_render_encoder *enc,
                                    enum mtl_store_action action)
{
   spy_push(SPY_STENCIL_STORE, enc, 0, action, 0);
}

void
mtl_command_resolve_counter_heap(mtl_command_buffer *cb, mtl_counter_heap *h,
                                 uint32_t idx, uint32_t cnt, uint64_t dst)
{
   (void)cb;
   (void)h;
   spy_push(SPY_RESOLVE_TS, NULL, idx, cnt, dst);
}

enum mtl_stages
mtl_compute_used_stages(mtl_compute_encoder *enc)
{
   return ((struct spy_encoder *)enc)->used_stages;
}

void
mtl_copy_from_texture_to_buffer(mtl_compute_encoder *enc,
                                struct mtl_buffer_image_copy *d)
{
   ((struct spy_encoder *)enc)->used_stages |= MTL_STAGE_BLIT;
   if (g_copy_len < ARRAY_SIZE(g_copies)) {
      g_copies[g_copy_len++] = (struct spy_copy){
         .to_buf = true,
         .offset = d->buffer_offset_B,
         .stride = d->buffer_stride_B,
         .size_2d = d->buffer_2d_image_size_B,
         .depth = d->image_size.z,
         .slice = d->image_slice,
         .options = d->options,
      };
   }
   spy_push(SPY_COPY_TEX_TO_BUF, enc, (uint32_t)d->image_slice,
            (uint32_t)d->buffer_offset_B, 0);
}

void
mtl_copy_from_buffer_to_texture(mtl_compute_encoder *enc,
                                struct mtl_buffer_image_copy *d)
{
   ((struct spy_encoder *)enc)->used_stages |= MTL_STAGE_BLIT;
   if (g_copy_len < ARRAY_SIZE(g_copies)) {
      g_copies[g_copy_len++] = (struct spy_copy){
         .to_buf = false,
         .offset = d->buffer_offset_B,
         .stride = d->buffer_stride_B,
         .size_2d = d->buffer_2d_image_size_B,
         .depth = d->image_size.z,
         .slice = d->image_slice,
         .options = d->options,
      };
   }
   spy_push(SPY_COPY_BUF_TO_TEX, enc, (uint32_t)d->image_slice,
            (uint32_t)d->buffer_offset_B, 0);
}

void mtl_copy_from_buffer_to_buffer(mtl_compute_encoder *enc, mtl_buffer *s, size_t so, mtl_buffer *d, size_t doff, size_t sz) { ((struct spy_encoder *)enc)->used_stages |= MTL_STAGE_BLIT; (void)s; (void)so; (void)d; (void)doff; (void)sz; }
void mtl_copy_from_texture_to_texture(mtl_compute_encoder *enc, mtl_texture *s, size_t ss, size_t sl, struct mtl_origin so, struct mtl_size sz, mtl_texture *d, size_t ds, size_t dl, struct mtl_origin dor) { ((struct spy_encoder *)enc)->used_stages |= MTL_STAGE_BLIT; (void)s; (void)ss; (void)sl; (void)so; (void)sz; (void)d; (void)ds; (void)dl; (void)dor; }

mtl_argument_table_descriptor *mtl_new_argument_table_descriptor(void) { return calloc(1, 16); }
void mtl_set_max_buffer_binding_count(mtl_argument_table_descriptor *d, uint32_t c) { (void)d; (void)c; }
mtl_argument_table *mtl_new_argument_table(mtl_device *d, mtl_argument_table_descriptor *desc) { (void)d; (void)desc; return calloc(1, 16); }
void mtl_set_address(mtl_argument_table *t, uint64_t addr, uint32_t binding) { (void)t; spy_push(SPY_SET_ADDR, NULL, binding, 0, addr); }
void mtl_render_set_argument_table(mtl_render_encoder *e, mtl_argument_table *t, enum mtl_render_stages s) { (void)e; (void)t; (void)s; }
void mtl_compute_set_argument_table(mtl_compute_encoder *e, mtl_argument_table *t) { (void)e; (void)t; }
void mtl_compute_set_pipeline_state(mtl_compute_encoder *e, mtl_compute_pipeline_state *p) { (void)e; (void)p; }
void mtl_dispatch_threads(mtl_compute_encoder *e, struct mtl_size g, struct mtl_size l) { ((struct spy_encoder *)e)->used_stages |= MTL_STAGE_DISPATCH; (void)g; (void)l; }
void mtl_dispatch_threadgroups_with_indirect_buffer(mtl_compute_encoder *e, uint64_t a, struct mtl_size l) { ((struct spy_encoder *)e)->used_stages |= MTL_STAGE_DISPATCH; (void)a; (void)l; }
void mtl_dispatch_threads_with_indirect_buffer(mtl_compute_encoder *e, uint64_t a) { ((struct spy_encoder *)e)->used_stages |= MTL_STAGE_DISPATCH; (void)a; }
void mtl_set_threadgroup_memory_length(mtl_compute_encoder *e, uint32_t l, uint32_t i) { (void)e; (void)l; (void)i; }
void mtl_render_set_pipeline_state(mtl_render_encoder *e, mtl_render_pipeline_state *p) { (void)e; (void)p; }
void mtl_set_depth_stencil_state(mtl_render_encoder *e, mtl_depth_stencil_state *s) { (void)e; (void)s; }
void mtl_set_stencil_references(mtl_render_encoder *e, uint32_t f, uint32_t b) { (void)e; (void)f; (void)b; }
void mtl_set_front_face_winding(mtl_render_encoder *e, enum mtl_winding w) { (void)e; (void)w; }
void mtl_set_cull_mode(mtl_render_encoder *e, enum mtl_cull_mode m) { (void)e; (void)m; }
void mtl_set_triangle_fill_mode(mtl_render_encoder *e, enum mtl_triangle_fill_mode m) { (void)e; (void)m; }
void mtl_set_depth_clip_mode(mtl_render_encoder *e, enum mtl_depth_clip_mode m) { (void)e; (void)m; }
void mtl_set_depth_bias(mtl_render_encoder *e, float a, float b, float c) { (void)e; (void)a; (void)b; (void)c; }
void mtl_set_depth_test_bounds(mtl_render_encoder *e, float a, float b) { (void)e; (void)a; (void)b; }
void mtl_set_viewports(mtl_render_encoder *e, struct mtl_viewport *v, uint32_t c) { (void)e; (void)v; (void)c; }
void mtl_set_scissor_rects(mtl_render_encoder *e, struct mtl_scissor_rect *r, uint32_t c) { (void)e; (void)r; (void)c; }
void mtl_set_vertex_amplification_count(mtl_render_encoder *e, uint32_t *ids, uint32_t c) { (void)e; (void)ids; (void)c; }
void mtl_set_visibility_result_mode(mtl_render_encoder *e, enum mtl_visibility_result_mode m, size_t o) { (void)e; (void)m; (void)o; }
void mtl_draw_primitives(mtl_render_encoder *e, enum mtl_primitive_type p, uint32_t vs, uint32_t vc, uint32_t ic, uint32_t bi) { spy_push(SPY_DRAW, e, p, vc, 0); (void)vs; (void)ic; (void)bi; }
void mtl_draw_indexed_primitives(mtl_render_encoder *e, enum mtl_primitive_type p, uint32_t ic, enum mtl_index_type it, uint64_t addr, uint64_t len, uint32_t inst, int32_t bv, uint32_t bi) { spy_push(SPY_DRAW_INDEXED, e, p, ic, addr); (void)it; (void)len; (void)inst; (void)bv; (void)bi; }
void mtl_draw_primitives_indirect(mtl_render_encoder *e, enum mtl_primitive_type p, uint64_t a) { spy_push(SPY_DRAW, e, p, 0, a); }
void mtl_draw_indexed_primitives_indirect(mtl_render_encoder *e, enum mtl_primitive_type p, enum mtl_index_type it, uint64_t ia, uint64_t il, uint64_t a) { spy_push(SPY_DRAW_INDEXED, e, p, 0, a); (void)it; (void)ia; (void)il; }
void mtl_command_buffer_set_label(mtl_command_buffer *c, const char *l) { (void)c; (void)l; }
void mtl_command_buffer_push_debug_group(mtl_command_buffer *c, const char *l) { (void)c; (void)l; }
void mtl_command_buffer_pop_debug_group(mtl_command_buffer *c) { (void)c; }
void mtl_encoder_set_label(void *e, const char *l) { (void)e; (void)l; }
void mtl_encoder_insert_debug_signpost(void *e, const char *l) { (void)e; (void)l; }
void mtl_encoder_push_debug_group(void *e, const char *l) { (void)e; (void)l; }
void mtl_encoder_pop_debug_group(void *e) { (void)e; }
void mtl_start_gpu_capture(mtl_device *d, const char *p) { (void)d; (void)p; }
void mtl_stop_gpu_capture(void) {}
bool mtl_device_has_private_buffers(mtl_device *d) { (void)d; return false; }
mtl_shared_event *mtl_new_shared_event(mtl_device *d) { (void)d; return calloc(1, 16); }
bool kosm_hoist_dispatch(mtl_render_encoder *e, mtl_argument_table *t, uint64_t r, mtl_compute_pipeline_state *p, struct mtl_size g, struct mtl_size l) { (void)e; (void)t; (void)r; (void)p; (void)g; (void)l; return false; }
bool kosm_device_supports_multi_draw(mtl_device *d) { (void)d; return false; }
bool kosm_device_supports_mesh_range(mtl_device *d) { (void)d; return false; }
bool kosm_multi_draw_indirect(mtl_render_encoder *e, enum mtl_primitive_type p, bool i, enum mtl_index_type it, uint64_t ia, uint64_t ib, uint64_t aa, uint64_t ca, uint32_t s, uint32_t mc) { (void)e; (void)p; (void)i; (void)it; (void)ia; (void)ib; (void)aa; (void)ca; (void)s; (void)mc; return false; }
bool kosm_multi_draw_needs_split(mtl_render_encoder *e, uint32_t mc) { (void)e; (void)mc; return false; }
void kosm_mesh_range(mtl_command_buffer *c, uint64_t a) { (void)c; (void)a; }
void kosm_mesh_next(mtl_command_buffer *c) { (void)c; }
void kosm_draw_mesh(mtl_render_encoder *e, const uint32_t g[3], const uint32_t o[3], const uint32_t m[3]) { (void)e; (void)g; (void)o; (void)m; }
void kosm_draw_mesh_indirect(mtl_render_encoder *e, uint64_t a, const uint32_t o[3], const uint32_t m[3]) { (void)e; (void)a; (void)o; (void)m; }

/* --- test fixture -------------------------------------------------------- */

struct test_env {
   struct kk_instance inst;
   struct kk_physical_device pdev;
   struct kk_device dev;
   struct kk_cmd_pool pool;
   struct kk_bo sampler_bo;
   struct kk_bo occ_bo;
   struct kk_cmd_buffer *cmd;
};

static void
test_env_init(struct test_env *e)
{
   memset(e, 0, sizeof(*e));
   e->inst.vk.alloc = *vk_default_allocator();
   list_inithead(&e->inst.vk.debug_utils.instance_callbacks);
   list_inithead(&e->inst.vk.debug_utils.callbacks);
   mtx_init(&e->inst.vk.debug_utils.callbacks_mutex, mtx_plain);
   list_inithead(&e->inst.vk.debug_report.callbacks);
   mtx_init(&e->inst.vk.debug_report.callbacks_mutex, mtx_plain);
   e->pdev.vk.instance = &e->inst.vk;
   e->pdev.vk.properties.subPixelPrecisionBits = 8;
   e->pdev.info.gpu_apple_family = 9;
   e->dev.vk.physical = &e->pdev.vk;
   e->dev.vk.alloc = *vk_default_allocator();
   e->sampler_bo.gpu = 0x900000000ull;
   e->dev.samplers.table.bo = &e->sampler_bo;
   e->occ_bo.map = (mtl_buffer *)(uintptr_t)0xdead0001ull;
   e->dev.occlusion_queries.bo = &e->occ_bo;
   e->dev.occlusion_queries.pages[0] = &e->occ_bo;
   e->dev.occlusion_queries.page_queries = 1024;

   e->dev.vk.command_buffer_ops = &kk_cmd_buffer_ops;
   const VkCommandPoolCreateInfo pool_ci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
   };
   assert(vk_command_pool_init(&e->dev.vk, &e->pool.vk, &pool_ci, NULL) ==
          VK_SUCCESS);

   struct vk_command_buffer *vk_cmd = NULL;
   VkResult res = kk_cmd_buffer_ops.create(&e->pool.vk,
                                           VK_COMMAND_BUFFER_LEVEL_PRIMARY,
                                           &vk_cmd);
   assert(res == VK_SUCCESS);
   e->cmd = container_of(vk_cmd, struct kk_cmd_buffer, vk);
}

static void
test_env_begin(struct test_env *e)
{
   spy_clear();
   g_meta_resolve_called = false;
   const VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   };
   assert(kk_BeginCommandBuffer(kk_cmd_buffer_to_handle(e->cmd), &bi) ==
          VK_SUCCESS);
   assert(e->cmd->merge.enabled); /* KK_REMOTE=1 defaults merge ON */
}

static void
test_env_end(struct test_env *e)
{
   assert(kk_EndCommandBuffer(kk_cmd_buffer_to_handle(e->cmd)) == VK_SUCCESS);
}

static void
test_env_reset(struct test_env *e)
{
   kk_cmd_buffer_ops.reset(&e->cmd->vk, 0);
}

struct test_att {
   struct kk_image img;
   struct kk_image_view iview;
};

static void
init_test_att(struct test_att *a, VkFormat fmt, VkImageAspectFlags aspect,
              uint32_t w, uint32_t h, VkSampleCountFlagBits samples,
              VkImageCreateFlags create_flags, uintptr_t mtl_id)
{
   memset(a, 0, sizeof(*a));
   a->img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   a->img.vk.format = fmt;
   a->img.vk.image_type = VK_IMAGE_TYPE_2D;
   a->img.vk.extent = (VkExtent3D){w, h, 1};
   a->img.vk.mip_levels = 1;
   a->img.vk.array_layers = 1;
   a->img.vk.samples = samples;
   a->img.vk.tiling = VK_IMAGE_TILING_OPTIMAL;
   a->img.vk.aspects = aspect;
   a->img.vk.create_flags = create_flags;
   a->img.planes[0].layout.format.pipe = vk_format_to_pipe_format(fmt);
   a->img.planes[0].layout.width_px = w;
   a->img.planes[0].layout.height_px = h;
   a->img.planes[0].layout.depth_px = 1;
   a->img.planes[0].layout.sample_count_sa = samples;
   a->img.planes[0].mtl_handle = (mtl_texture *)mtl_id;

   a->iview.vk.base.type = VK_OBJECT_TYPE_IMAGE_VIEW;
   a->iview.vk.image = &a->img.vk;
   a->iview.vk.view_type = VK_IMAGE_VIEW_TYPE_2D;
   a->iview.vk.format = fmt;
   a->iview.vk.view_format = fmt;
   a->iview.vk.aspects = aspect;
   a->iview.vk.level_count = 1;
   a->iview.vk.layer_count = 1;
   a->iview.plane_count = 1;
   a->iview.planes[0].format = vk_format_to_pipe_format(fmt);
   a->iview.planes[0].mtl_handle_render = (mtl_texture *)mtl_id;
}

static VkRenderingAttachmentInfo
make_att_info(struct test_att *a, VkImageLayout layout,
              VkAttachmentLoadOp load, VkAttachmentStoreOp store)
{
   return (VkRenderingAttachmentInfo){
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = kk_image_view_to_handle(&a->iview),
      .imageLayout = layout,
      .loadOp = load,
      .storeOp = store,
   };
}

/* --- TEST 1: Per-stage pending barriers & no false Cartesian / leak ------ */
static void
test_per_stage_pending_barriers(struct test_env *e)
{
   test_env_begin(e);
   struct test_att color;
   init_test_att(&color, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                 256, 256, VK_SAMPLE_COUNT_1_BIT, 0, 0x101);

   /* Queue FRAGMENT -> DISPATCH (non-render before stage). */
   kk_cmd_barrier(e->cmd, MTL_STAGE_FRAGMENT, MTL_STAGE_DISPATCH);

   /* Open render pass: FRAGMENT -> DISPATCH must NOT flush onto render encoder! */
   VkRenderingAttachmentInfo ca =
      make_att_info(&color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE);
   VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {256, 256}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &ca,
   };
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ri);
   assert(spy_count(SPY_RENDER_BEGIN) == 1);
   assert(spy_count(SPY_BARRIER_QUEUE) == 0);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);

   /* Now open compute encoder -> FRAGMENT -> DISPATCH flushes cleanly here */
   (void)cs_get_compute(e->cmd);
   assert(spy_count(SPY_BARRIER_QUEUE) == 1);
   bool found = false;
   for (uint32_t i = 0; i < g_log_len; i++) {
      if (g_log[i].op == SPY_BARRIER_QUEUE) {
         assert(g_log[i].a == MTL_STAGE_FRAGMENT);
         assert(g_log[i].b == MTL_STAGE_DISPATCH);
         found = true;
      }
   }
   assert(found);
   test_env_end(e);
   test_env_reset(e);

   /* No Cartesian product: DISPATCH->VERTEX + BLIT->FRAGMENT => 2 exact barriers */
   test_env_begin(e);
   kk_cmd_barrier(e->cmd, MTL_STAGE_DISPATCH, MTL_STAGE_VERTEX);
   kk_cmd_barrier(e->cmd, MTL_STAGE_BLIT, MTL_STAGE_FRAGMENT);
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ri);
   assert(spy_count(SPY_BARRIER_QUEUE) == 2);
   bool got_v = false, got_f = false;
   for (uint32_t i = 0; i < g_log_len; i++) {
      if (g_log[i].op == SPY_BARRIER_QUEUE) {
         if (g_log[i].b == MTL_STAGE_VERTEX) {
            assert(g_log[i].a == MTL_STAGE_DISPATCH);
            got_v = true;
         } else if (g_log[i].b == MTL_STAGE_FRAGMENT) {
            assert(g_log[i].a == MTL_STAGE_BLIT);
            got_f = true;
         }
      }
   }
   assert(got_v && got_f);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);
   test_env_reset(e);

   /* Coalesced grouping: DISPATCH->VERTEX + DISPATCH->FRAGMENT => 1 barrier */
   test_env_begin(e);
   kk_cmd_barrier(e->cmd, MTL_STAGE_DISPATCH, MTL_STAGE_VERTEX);
   kk_cmd_barrier(e->cmd, MTL_STAGE_DISPATCH, MTL_STAGE_FRAGMENT);
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ri);
   assert(spy_count(SPY_BARRIER_QUEUE) == 1);
   for (uint32_t i = 0; i < g_log_len; i++) {
      if (g_log[i].op == SPY_BARRIER_QUEUE) {
         assert(g_log[i].a == MTL_STAGE_DISPATCH);
         assert(g_log[i].b == (MTL_STAGE_VERTEX | MTL_STAGE_FRAGMENT));
      }
   }
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);
   test_env_reset(e);
   printf("PASS: test_per_stage_pending_barriers\n");
}

/* --- TEST 2: encoder_producer coalescing & end_recording w/ parked RP ---- */
static void
test_encoder_producer_and_end_recording(struct test_env *e)
{
   test_env_begin(e);
   struct test_att color;
   init_test_att(&color, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                 128, 128, VK_SAMPLE_COUNT_1_BIT, 0, 0x201);

   /* Parked render pass + trailing pending barrier (FRAGMENT -> DISPATCH) at
    * end_recording() must NOT open an empty compute encoder; it must emit
    * store action, then ONE trailing barrierAfterStages right before
    * endEncoding (preserving host late_barrier() last-record invariant!). */
   VkRenderingAttachmentInfo ca =
      make_att_info(&color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE);
   VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {128, 128}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &ca,
   };
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ri);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   assert(e->cmd->merge.pending != NULL);

   /* Pending compute barrier queued while parked (e.g. runtime_rp TRANSFER) */
   kk_cmd_add_pending_barrier(e->cmd, MTL_STAGE_FRAGMENT, MTL_STAGE_BLIT);
   test_env_end(e);

   /* Zero empty compute encoders created! */
   assert(spy_count(SPY_COMPUTE_BEGIN) == 0);
   assert(spy_count(SPY_RENDER_BEGIN) == 1);
   assert(spy_count(SPY_BARRIER_STAGES) == 1);
   /* Verify exact sequence at end of encoder: STORE -> BARRIER_STAGES -> END */
   assert(g_log_len >= 3);
   assert(g_log[g_log_len - 3].op == SPY_COLOR_STORE);
   assert(g_log[g_log_len - 3].b == MTL_STORE_ACTION_STORE);
   assert(g_log[g_log_len - 2].op == SPY_BARRIER_STAGES);
   assert(g_log[g_log_len - 1].op == SPY_END_ENCODING);
   test_env_reset(e);

   /* Verify kk_cmd_barrier inside empty compute encoder defers VERTEX|FRAGMENT */
   test_env_begin(e);
   (void)cs_get_compute(e->cmd);
   kk_cmd_barrier(e->cmd, MTL_STAGE_FRAGMENT,
                  MTL_STAGE_DISPATCH | MTL_STAGE_VERTEX);
   assert(spy_count(SPY_BARRIER_QUEUE) == 1);
   assert(g_log[g_log_len - 1].op == SPY_BARRIER_QUEUE);
   assert(g_log[g_log_len - 1].a == MTL_STAGE_FRAGMENT);
   assert(g_log[g_log_len - 1].b == MTL_STAGE_DISPATCH);
   assert(kk_cmd_has_pending_barrier(e->cmd, MTL_STAGE_VERTEX));
   test_env_end(e);
   test_env_reset(e);

   /* Verify clear-only pass with STORE clears chained_stages[FRAGMENT], whereas
    * clear-only with DONT_CARE does NOT clear it. */
   test_env_begin(e);
   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   kk_CmdPipelineBarrier2(kk_cmd_buffer_to_handle(e->cmd), &dep);
   assert(e->cmd->barrier.chained_stages[mtl_stage_to_index(MTL_STAGE_FRAGMENT)] ==
          MTL_STAGE_BLIT);
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ri);
   assert(e->cmd->barrier.chained_stages[mtl_stage_to_index(MTL_STAGE_FRAGMENT)] == 0);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);
   /* No trailing cross-CB global wait needed! */
   assert(spy_count(SPY_BARRIER_STAGES) == 0);
   assert(spy_count(SPY_COMPUTE_BEGIN) == 0);
   test_env_reset(e);

   test_env_begin(e);
   kk_CmdPipelineBarrier2(kk_cmd_buffer_to_handle(e->cmd), &dep);
   ca.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ri);
   /* DONT_CARE clear might be elided by TBDR hardware -> chain stays intact */
   assert(e->cmd->barrier.chained_stages[mtl_stage_to_index(MTL_STAGE_FRAGMENT)] ==
          MTL_STAGE_BLIT);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);
   assert(spy_count(SPY_BARRIER_STAGES) == 1);
   test_env_reset(e);

   /* Verify framebufferless pass with non-zero offset emits ZERO partial barriers */
   test_env_begin(e);
   VkRenderingInfo nofb = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{16, 16}, {64, 64}},
      .layerCount = 1,
   };
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &nofb);
   assert(e->cmd->state.gfx.render.rendering_to_whole_framebuffer);
   assert(!kk_cmd_has_pending_barrier(e->cmd, MTL_STAGE_ALL));
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);
   assert(spy_count(SPY_BARRIER_STAGES) == 0);
   assert(spy_count(SPY_COMPUTE_BEGIN) == 0);
   test_env_reset(e);
   printf("PASS: test_encoder_producer_and_end_recording\n");
}

/* --- TEST 3: Broadened render-pass joining & hazard proofs --------------- */
static void
test_broadened_rp_joining(struct test_env *e)
{
   struct test_att c0, c1, c2, d0, ms, res, aliased;
   init_test_att(&c0, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
                 512, 512, VK_SAMPLE_COUNT_1_BIT,
                 VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, 0x301);
   init_test_att(&c1, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                 512, 512, VK_SAMPLE_COUNT_1_BIT, 0, 0x302);
   init_test_att(&c2, VK_FORMAT_R32_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT,
                 512, 512, VK_SAMPLE_COUNT_1_BIT, 0, 0x303);
   init_test_att(&d0, VK_FORMAT_D32_SFLOAT_S8_UINT,
                 VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
                 512, 512, VK_SAMPLE_COUNT_1_BIT, 0, 0x304);
   init_test_att(&ms, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                 512, 512, VK_SAMPLE_COUNT_4_BIT, 0, 0x305);
   init_test_att(&res, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                 512, 512, VK_SAMPLE_COUNT_1_BIT, 0, 0x306);
   init_test_att(&aliased, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                 512, 512, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_CREATE_ALIAS_BIT,
                 0x307);

   /* 3A. Dynamic rendering MRT (3 color + depth + stencil) + explicit
    * attachment-only barrier between Pass 1 and Pass 2 -> JOINED with 0
    * barriers between passes, and emits exact store actions for all 5 atts! */
   test_env_begin(e);
   VkRenderingAttachmentInfo mrt1[3] = {
      make_att_info(&c0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE),
      make_att_info(&c1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE),
      make_att_info(&c2, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE),
   };
   VkRenderingAttachmentInfo da1 =
      make_att_info(&d0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE);
   VkRenderingInfo ri1 = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {512, 512}},
      .layerCount = 1,
      .colorAttachmentCount = 3,
      .pColorAttachments = mrt1,
      .pDepthAttachment = &da1,
      .pStencilAttachment = &da1,
   };
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ri1);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);

   VkMemoryBarrier2 att_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                      VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                      VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT,
   };
   VkDependencyInfo dep_att = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &att_bar,
   };
   kk_CmdPipelineBarrier2(kk_cmd_buffer_to_handle(e->cmd), &dep_att);

   VkRenderingAttachmentInfo mrt2[3] = {
      make_att_info(&c0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE),
      make_att_info(&c1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_DONT_CARE),
      make_att_info(&c2, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_STORE),
   };
   VkRenderingAttachmentInfo da2 =
      make_att_info(&d0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE);
   VkRenderingInfo ri2 = ri1;
   ri2.pColorAttachments = mrt2;
   ri2.pDepthAttachment = &da2;
   ri2.pStencilAttachment = &da2;
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ri2);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);

   assert(spy_count(SPY_RENDER_BEGIN) == 1);
   assert(e->cmd->merge.joins == 1);
   assert(spy_count(SPY_BARRIER_ENCODER) == 0);
   assert(spy_count(SPY_BARRIER_QUEUE) == 0);
   assert(spy_count(SPY_COLOR_STORE) == 3);
   assert(spy_count(SPY_DEPTH_STORE) == 1);
   assert(spy_count(SPY_STENCIL_STORE) == 1);
   /* Verify exact saved store action for c1 is DONT_CARE, c0 & c2 are STORE */
   for (uint32_t i = 0; i < g_log_len; i++) {
      if (g_log[i].op == SPY_COLOR_STORE) {
         if (g_log[i].a == 0 || g_log[i].a == 2)
            assert(g_log[i].b == MTL_STORE_ACTION_STORE);
         else if (g_log[i].a == 1)
            assert(g_log[i].b == MTL_STORE_ACTION_DONT_CARE);
      }
   }
   test_env_reset(e);

   /* 3B. Depth-only pass joining */
   test_env_begin(e);
   VkRenderingInfo dep_only1 = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {512, 512}},
      .layerCount = 1,
      .pDepthAttachment = &da1,
   };
   VkRenderingInfo dep_only2 = dep_only1;
   dep_only2.pDepthAttachment = &da2;
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &dep_only1);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &dep_only2);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);
   assert(spy_count(SPY_RENDER_BEGIN) == 1);
   assert(e->cmd->merge.joins == 1);
   test_env_reset(e);

   /* 3C. Depth writable -> Depth read-only MUST SPLIT (sampled depth hazard) */
   test_env_begin(e);
   VkRenderingAttachmentInfo da_ro =
      make_att_info(&d0, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                    VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_NONE);
   VkRenderingInfo dep_ro = dep_only1;
   dep_ro.pDepthAttachment = &da_ro;
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &dep_only1);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &dep_ro);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);
   assert(spy_count(SPY_RENDER_BEGIN) == 2);
   assert(e->cmd->merge.joins == 0);
   test_env_reset(e);

   /* 3D. MSAA 4x Pass 1 + Pass 2 (no resolve) -> JOINED; Pass 3 w/ renderpass
    * resolve -> SPLIT! */
   test_env_begin(e);
   VkRenderingAttachmentInfo ms1 =
      make_att_info(&ms, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE);
   VkRenderingAttachmentInfo ms2 =
      make_att_info(&ms, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE);
   VkRenderingAttachmentInfo ms3 = ms2;
   ms3.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
   ms3.resolveImageView = kk_image_view_to_handle(&res.iview);
   ms3.resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

   VkRenderingInfo mri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {512, 512}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &ms1,
   };
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &mri);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   mri.pColorAttachments = &ms2;
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &mri);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   mri.pColorAttachments = &ms3;
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &mri);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);
   assert(spy_count(SPY_RENDER_BEGIN) == 2);
   assert(e->cmd->merge.joins == 1);
   test_env_reset(e);

   /* 3E. Explicit SHADER_READ barrier between passes MUST SPLIT */
   test_env_begin(e);
   VkRenderingInfo cri1 = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {512, 512}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &mrt1[0],
   };
   VkRenderingInfo cri2 = cri1;
   cri2.pColorAttachments = &mrt2[0];
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &cri1);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   VkMemoryBarrier2 sr_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
   };
   VkDependencyInfo dep_sr = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &sr_bar,
   };
   kk_CmdPipelineBarrier2(kk_cmd_buffer_to_handle(e->cmd), &dep_sr);
   assert(e->cmd->merge.pending == NULL);
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &cri2);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);
   assert(spy_count(SPY_RENDER_BEGIN) == 2);
   assert(e->cmd->merge.joins == 0);
   test_env_reset(e);

   /* 3F. ALIAS_BIT image or GENERAL layout MUST NOT join */
   test_env_begin(e);
   VkRenderingAttachmentInfo al1 =
      make_att_info(&aliased, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE);
   VkRenderingAttachmentInfo al2 =
      make_att_info(&aliased, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE);
   VkRenderingInfo ari = cri1;
   ari.pColorAttachments = &al1;
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ari);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   ari.pColorAttachments = &al2;
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ari);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);
   assert(spy_count(SPY_RENDER_BEGIN) == 2);
   assert(e->cmd->merge.joins == 0);
   test_env_reset(e);

   test_env_begin(e);
   VkRenderingAttachmentInfo gen1 =
      make_att_info(&c1, VK_IMAGE_LAYOUT_GENERAL,
                    VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE);
   VkRenderingAttachmentInfo gen2 =
      make_att_info(&c1, VK_IMAGE_LAYOUT_GENERAL,
                    VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE);
   ari.pColorAttachments = &gen1;
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ari);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   ari.pColorAttachments = &gen2;
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ari);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);
   assert(spy_count(SPY_RENDER_BEGIN) == 2);
   assert(e->cmd->merge.joins == 0);
   test_env_reset(e);

   /* 3G. WAR guard: read-only Pass 1 (LOAD+NONE) -> writing Pass 2 (LOAD+STORE)
    * splits when Pass 1 didn't wait on prior FRAGMENT, joins when it did! */
   test_env_begin(e);
   VkRenderingAttachmentInfo ro_none =
      make_att_info(&c1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_NONE);
   VkRenderingAttachmentInfo rw_store =
      make_att_info(&c1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE);
   ari.pColorAttachments = &ro_none;
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ari);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   ari.pColorAttachments = &rw_store;
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ari);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);
   assert(spy_count(SPY_RENDER_BEGIN) == 2);
   assert(e->cmd->merge.joins == 0);
   test_env_reset(e);

   test_env_begin(e);
   kk_cmd_barrier(e->cmd, MTL_STAGE_FRAGMENT, MTL_STAGE_FRAGMENT);
   ari.pColorAttachments = &ro_none;
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ari);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   ari.pColorAttachments = &rw_store;
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ari);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);
   assert(spy_count(SPY_RENDER_BEGIN) == 1);
   assert(e->cmd->merge.joins == 1);
   test_env_reset(e);

   /* 3H. runtime_rp_barrier with TRANSFER_READ + TRANSFER_SRC_OPTIMAL keeps
    * merge parked AND preserves FRAGMENT->BLIT in pending_after[BLIT]. */
   test_env_begin(e);
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &cri1);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   VkImageMemoryBarrier2 rt_img = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = kk_image_to_handle(&c0.img),
   };
   VkDependencyInfo dep_rt = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &rt_img,
   };
   e->cmd->vk.runtime_rp_barrier = true;
   kk_CmdPipelineBarrier2(kk_cmd_buffer_to_handle(e->cmd), &dep_rt);
   e->cmd->vk.runtime_rp_barrier = false;
   assert(e->cmd->merge.pending != NULL);
   assert(kk_cmd_has_pending_barrier(e->cmd, MTL_STAGE_BLIT));
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &cri2);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);
   assert(spy_count(SPY_RENDER_BEGIN) == 1);
   assert(e->cmd->merge.joins == 1);
   /* FRAGMENT -> BLIT folded into trailing barrier at end_recording() */
   assert(spy_count(SPY_BARRIER_STAGES) == 1);
   test_env_reset(e);

   printf("PASS: test_broadened_rp_joining\n");
}

/* --- TEST 4: Narrowed MSAA, pre-raster buffer, and BLIT splits ----------- */
static void
test_narrowed_splits(struct test_env *e)
{
   struct test_att ms;
   init_test_att(&ms, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                 256, 256, VK_SAMPLE_COUNT_4_BIT, 0, 0x401);

   /* 4A. Intra-pass MSAA 4x: COLOR_ATTACHMENT_WRITE -> COLOR_ATTACHMENT_READ
    * does NOT split; COLOR_ATTACHMENT_WRITE -> INPUT_ATTACHMENT_READ DOES split */
   test_env_begin(e);
   VkRenderingAttachmentInfo mca =
      make_att_info(&ms, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE);
   VkRenderingInfo mri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {256, 256}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &mca,
   };
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &mri);
   assert(spy_count(SPY_RENDER_BEGIN) == 1);

   VkMemoryBarrier2 blend_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT,
   };
   VkDependencyInfo dep1 = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &blend_bar,
   };
   kk_CmdPipelineBarrier2(kk_cmd_buffer_to_handle(e->cmd), &dep1);
   assert(spy_count(SPY_RENDER_BEGIN) == 1); /* NO MSAA split! */

   VkMemoryBarrier2 input_bar = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
      .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_INPUT_ATTACHMENT_READ_BIT,
   };
   VkDependencyInfo dep2 = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &input_bar,
   };
   kk_CmdPipelineBarrier2(kk_cmd_buffer_to_handle(e->cmd), &dep2);
   assert(spy_count(SPY_RENDER_BEGIN) == 2); /* MSAA input attachment MUST split! */

   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);
   test_env_reset(e);

   /* 4B. Intra-pass pure pre-raster buffer barrier (VS->FS) does NOT split,
    * while FRAGMENT_SHADER->FRAGMENT_SHADER buffer barrier DOES split. */
   test_env_begin(e);
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &mri);
   VkBufferMemoryBarrier2 vs_fs = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   VkDependencyInfo dep_buf1 = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &vs_fs,
   };
   kk_CmdPipelineBarrier2(kk_cmd_buffer_to_handle(e->cmd), &dep_buf1);
   assert(spy_count(SPY_RENDER_BEGIN) == 1);
   assert(spy_count(SPY_BARRIER_ENCODER) == 1);
   assert(g_log[g_log_len - 1].op == SPY_BARRIER_ENCODER);
   assert(g_log[g_log_len - 1].a == MTL_STAGE_VERTEX);
   assert(g_log[g_log_len - 1].b == MTL_STAGE_FRAGMENT);

   VkBufferMemoryBarrier2 fs_fs = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
   };
   VkDependencyInfo dep_buf2 = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &fs_fs,
   };
   kk_CmdPipelineBarrier2(kk_cmd_buffer_to_handle(e->cmd), &dep_buf2);
   assert(spy_count(SPY_RENDER_BEGIN) == 2); /* FS->FS SSBO MUST split */
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);
   test_env_reset(e);

   /* 4C. Multi-slice kk_CmdCopyImage2 through staging buffer: 2 regions x 6
    * slices = 12 tex->buf, ONE BLIT->BLIT barrier, then 12 buf->tex! */
   test_env_begin(e);
   struct kk_image src_img = {0}, dst_img = {0};
   src_img.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   src_img.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   src_img.vk.image_type = VK_IMAGE_TYPE_2D;
   src_img.vk.extent = (VkExtent3D){32, 32, 1};
   src_img.vk.mip_levels = 1;
   src_img.vk.array_layers = 12;
   src_img.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   src_img.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   src_img.planes[0].layout.format.pipe = PIPE_FORMAT_R8G8B8A8_UNORM;
   src_img.planes[0].layout.width_px = 32;
   src_img.planes[0].layout.height_px = 32;
   src_img.planes[0].layout.depth_px = 1;
   src_img.planes[0].layout.sample_count_sa = 1;
   src_img.planes[0].mtl_handle = (mtl_texture *)0x501;

   dst_img = src_img;
   dst_img.vk.format = VK_FORMAT_R32_UINT;
   dst_img.planes[0].layout.format.pipe = PIPE_FORMAT_R32_UINT;
   dst_img.planes[0].mtl_handle = (mtl_texture *)0x502;

   VkImageCopy2 regs[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 6},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 6},
         .extent = {32, 32, 1},
      },
      {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 6, 6},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 6, 6},
         .extent = {32, 32, 1},
      },
   };
   VkCopyImageInfo2 ci = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
      .srcImage = kk_image_to_handle(&src_img),
      .dstImage = kk_image_to_handle(&dst_img),
      .regionCount = 2,
      .pRegions = regs,
   };
   kk_CmdCopyImage2(kk_cmd_buffer_to_handle(e->cmd), &ci);
   test_env_end(e);

   assert(spy_count(SPY_COPY_TEX_TO_BUF) == 12);
   assert(spy_count(SPY_COPY_BUF_TO_TEX) == 12);
   assert(spy_count(SPY_BARRIER_ENCODER) == 1);
   /* Verify ALL 12 tex->buf come strictly before the 1 barrier, and ALL 12
    * buf->tex come strictly after it with matching buffer offsets. */
   uint32_t t2b = 0, b2t = 0;
   bool seen_bar = false;
   uint32_t t2b_offs[12], b2t_offs[12];
   for (uint32_t i = 0; i < g_log_len; i++) {
      if (g_log[i].op == SPY_COPY_TEX_TO_BUF) {
         assert(!seen_bar);
         t2b_offs[t2b++] = g_log[i].b;
      } else if (g_log[i].op == SPY_BARRIER_ENCODER) {
         assert(g_log[i].a == MTL_STAGE_BLIT && g_log[i].b == MTL_STAGE_BLIT);
         assert(t2b == 12);
         seen_bar = true;
      } else if (g_log[i].op == SPY_COPY_BUF_TO_TEX) {
         assert(seen_bar);
         b2t_offs[b2t++] = g_log[i].b;
      }
   }
   assert(t2b == 12 && b2t == 12 && seen_bar);
   assert(memcmp(t2b_offs, b2t_offs, sizeof(t2b_offs)) == 0);
   test_env_reset(e);
   printf("PASS: test_narrowed_splits\n");
}

/* --- TEST 5: Small-draw no-split, 16B alignment, root_dirty dedup -------- */
static void
test_small_draw_alignment_and_root_dedup(struct test_env *e)
{
   struct test_att color, depth;
   init_test_att(&color, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                 256, 256, VK_SAMPLE_COUNT_1_BIT, 0, 0x601);
   init_test_att(&depth, VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT,
                 256, 256, VK_SAMPLE_COUNT_1_BIT, 0, 0x602);

   struct kk_shader vs = {0};
   vs.pipeline.gfx.render = (mtl_render_pipeline_state *)0x701;
   vs.info.uses_per_draw_data = true;

   /* 5A. Small direct TRIANGLE_FAN stays in render pass (0 compute splits!)
    * AND depth-only draw (fs == NULL, depth write ON) clears chained FRAGMENT */
   test_env_begin(e);
   e->cmd->small_draw_limit = 16;
   e->cmd->auto_draws = true;

   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   kk_CmdPipelineBarrier2(kk_cmd_buffer_to_handle(e->cmd), &dep);

   VkRenderingAttachmentInfo da =
      make_att_info(&depth, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                    VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE);
   VkRenderingInfo dri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {256, 256}},
      .layerCount = 1,
      .pDepthAttachment = &da,
   };
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &dri);

   e->cmd->state.shaders[MESA_SHADER_VERTEX] = &vs;
   e->cmd->state.shaders[MESA_SHADER_FRAGMENT] = NULL;
   e->cmd->vk.dynamic_graphics_state.ia.primitive_topology =
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
   e->cmd->vk.dynamic_graphics_state.ds.depth.test_enable = true;
   e->cmd->vk.dynamic_graphics_state.ds.depth.write_enable = true;
   e->cmd->vk.dynamic_graphics_state.vp.viewport_count = 1;
   e->cmd->vk.dynamic_graphics_state.vp.viewports[0] =
      (VkViewport){0, 0, 256, 256, 0.0f, 1.0f};
   e->cmd->vk.dynamic_graphics_state.vp.scissor_count = 1;
   e->cmd->vk.dynamic_graphics_state.vp.scissors[0] =
      (VkRect2D){{0, 0}, {256, 256}};
   e->cmd->vk.dynamic_graphics_state.rs.depth_clip_enable =
      VK_MESA_DEPTH_CLIP_ENABLE_TRUE;
   e->cmd->vk.dynamic_graphics_state.rs.depth_clamp_enable = false;

   /* Draw 1: 4-vertex fan -> small_draw_indices handles it without splitting! */
   kk_CmdDraw(kk_cmd_buffer_to_handle(e->cmd), 4, 1, 0, 0);
   assert(spy_count(SPY_COMPUTE_BEGIN) == 0);
   assert(spy_count(SPY_RENDER_BEGIN) == 1);
   assert(spy_count(SPY_DRAW_INDEXED) == 1);
   /* Depth-only draw cleared chained_stages[FRAGMENT]! */
   assert(e->cmd->barrier.chained_stages[mtl_stage_to_index(MTL_STAGE_FRAGMENT)] == 0);

   /* Verify root (binding 0) & per-draw (binding 2) are 16-byte aligned! */
   uint64_t root_addr1 = e->cmd->state.gfx.descriptors.root.addr;
   assert(root_addr1 != 0 && (root_addr1 & 15u) == 0);

   /* Draw 2: change viewport & cull mode NONE->BACK; root MUST NOT re-upload! */
   e->cmd->vk.dynamic_graphics_state.vp.viewports[0].width = 128;
   BITSET_SET(e->cmd->vk.dynamic_graphics_state.dirty,
              MESA_VK_DYNAMIC_VP_VIEWPORTS);
   e->cmd->vk.dynamic_graphics_state.rs.cull_mode = VK_CULL_MODE_BACK_BIT;
   BITSET_SET(e->cmd->vk.dynamic_graphics_state.dirty,
              MESA_VK_DYNAMIC_RS_CULL_MODE);
   /* Rebind identical push constants -> must not dirty root */
   uint32_t pc_zero[4] = {0, 0, 0, 0};
   VkPushConstantsInfoKHR pc_info = {
      .sType = VK_STRUCTURE_TYPE_PUSH_CONSTANTS_INFO_KHR,
      .stageFlags = VK_SHADER_STAGE_VERTEX_BIT,
      .offset = 0,
      .size = sizeof(pc_zero),
      .pValues = pc_zero,
   };
   kk_CmdPushConstants2KHR(kk_cmd_buffer_to_handle(e->cmd), &pc_info);
   assert(!e->cmd->state.gfx.descriptors.root_dirty);

   kk_CmdDraw(kk_cmd_buffer_to_handle(e->cmd), 4, 1, 0, 0);
   assert(e->cmd->state.gfx.descriptors.root.addr == root_addr1);

   /* Verify BOTH per-draw binding-2 addresses are 16-byte aligned and differ by
    * a multiple of 16 bytes (enabling S_ADDR_DELTA on binding 2)! */
   uint64_t b2_addrs[4];
   uint32_t b2_cnt = 0;
   uint32_t b0_cnt = 0;
   for (uint32_t i = 0; i < g_log_len; i++) {
      if (g_log[i].op == SPY_SET_ADDR) {
         if (g_log[i].a == 0)
            b0_cnt++;
         else if (g_log[i].a == 2 && b2_cnt < 4)
            b2_addrs[b2_cnt++] = g_log[i].addr;
      }
   }
   assert(b0_cnt == 1); /* root bound ONCE across both draws! */
   assert(b2_cnt == 2);
   assert((b2_addrs[0] & 15u) == 0 && (b2_addrs[1] & 15u) == 0);
   assert(b2_addrs[1] > b2_addrs[0] && ((b2_addrs[1] - b2_addrs[0]) & 15u) == 0);

   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);
   test_env_reset(e);
   printf("PASS: test_small_draw_alignment_and_root_dedup\n");
}

/* --- TEST 6: Wave 3A cross-review regressions ---------------------------- */
static void
test_wave3a_review_regressions(struct test_env *e)
{
   /* 6A. kk_CmdCopyImage2 multi-region 3D staging offsets: region 1 must start
    * past all of region 0's depth slices and total staging must cover every
    * depth slice of both regions. */
   test_env_begin(e);
   struct kk_image src_3d = {0}, dst_3d = {0};
   src_3d.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   src_3d.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   src_3d.vk.image_type = VK_IMAGE_TYPE_3D;
   src_3d.vk.extent = (VkExtent3D){64, 64, 10};
   src_3d.vk.mip_levels = 1;
   src_3d.vk.array_layers = 1;
   src_3d.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   src_3d.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   src_3d.planes[0].layout.format.pipe = PIPE_FORMAT_R8G8B8A8_UNORM;
   src_3d.planes[0].layout.width_px = 64;
   src_3d.planes[0].layout.height_px = 64;
   src_3d.planes[0].layout.depth_px = 10;
   src_3d.planes[0].layout.sample_count_sa = 1;
   src_3d.planes[0].mtl_handle = (mtl_texture *)0x801;

   dst_3d = src_3d;
   dst_3d.vk.format = VK_FORMAT_R32_UINT;
   dst_3d.planes[0].layout.format.pipe = PIPE_FORMAT_R32_UINT;
   dst_3d.planes[0].mtl_handle = (mtl_texture *)0x802;

   const size_t slice_64x64_B = 64u * 64u * 4u; /* 16384 B */
   VkImageCopy2 regs_3d[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .srcOffset = {0, 0, 0},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .dstOffset = {0, 0, 0},
         .extent = {64, 64, 6},
      },
      {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .srcOffset = {0, 0, 6},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .dstOffset = {0, 0, 6},
         .extent = {64, 64, 4},
      },
   };
   VkCopyImageInfo2 ci_3d = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
      .srcImage = kk_image_to_handle(&src_3d),
      .dstImage = kk_image_to_handle(&dst_3d),
      .regionCount = 2,
      .pRegions = regs_3d,
   };
   kk_CmdCopyImage2(kk_cmd_buffer_to_handle(e->cmd), &ci_3d);
   test_env_end(e);

   /* 10 slices * 16384 B = 163840 B > KK_CMD_BO_SIZE -> large BO alloc */
   assert(g_alloc_bo_calls == 1);
   assert(g_last_alloc_bo_size == 10u * slice_64x64_B);
   assert(spy_count(SPY_COPY_TEX_TO_BUF) == 2);
   assert(spy_count(SPY_BARRIER_ENCODER) == 1);
   assert(spy_count(SPY_COPY_BUF_TO_TEX) == 2);
   assert(g_copy_len == 4);
   /* Phase 1: tex->buf */
   assert(g_copies[0].to_buf && g_copies[0].offset == 0 &&
          g_copies[0].size_2d == slice_64x64_B && g_copies[0].depth == 6);
   assert(g_copies[1].to_buf && g_copies[1].offset == 6u * slice_64x64_B &&
          g_copies[1].size_2d == slice_64x64_B && g_copies[1].depth == 4);
   /* Phase 2: buf->tex matches Phase 1 offsets exactly */
   assert(!g_copies[2].to_buf && g_copies[2].offset == 0 &&
          g_copies[2].size_2d == slice_64x64_B && g_copies[2].depth == 6);
   assert(!g_copies[3].to_buf && g_copies[3].offset == 6u * slice_64x64_B &&
          g_copies[3].size_2d == slice_64x64_B && g_copies[3].depth == 4);
   test_env_reset(e);

   /* 6B. kk_CmdCopyImage2 depth/stencil aspect format narrowing in staging
    * size calculation (D32S8 = 8 B/px narrowed to Z32 = 4 B/px and S8 = 1 B/px). */
   test_env_begin(e);
   struct kk_image ds_src = {0}, r32_dst = {0}, r8_dst = {0};
   ds_src.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   ds_src.vk.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
   ds_src.vk.image_type = VK_IMAGE_TYPE_2D;
   ds_src.vk.extent = (VkExtent3D){256, 256, 1};
   ds_src.vk.mip_levels = 1;
   ds_src.vk.array_layers = 2;
   ds_src.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   ds_src.vk.aspects = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
   ds_src.planes[0].layout.format.pipe = PIPE_FORMAT_Z32_FLOAT_S8X24_UINT;
   ds_src.planes[0].layout.width_px = 256;
   ds_src.planes[0].layout.height_px = 256;
   ds_src.planes[0].layout.depth_px = 1;
   ds_src.planes[0].layout.sample_count_sa = 1;
   ds_src.planes[0].mtl_handle = (mtl_texture *)0x803;

   r32_dst = ds_src;
   r32_dst.vk.format = VK_FORMAT_R32_UINT;
   r32_dst.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   r32_dst.planes[0].layout.format.pipe = PIPE_FORMAT_R32_UINT;
   r32_dst.planes[0].mtl_handle = (mtl_texture *)0x804;

   VkImageCopy2 depth_reg = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 2},
      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 2},
      .extent = {256, 256, 1},
   };
   VkCopyImageInfo2 ci_depth = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
      .srcImage = kk_image_to_handle(&ds_src),
      .dstImage = kk_image_to_handle(&r32_dst),
      .regionCount = 1,
      .pRegions = &depth_reg,
   };
   kk_CmdCopyImage2(kk_cmd_buffer_to_handle(e->cmd), &ci_depth);
   test_env_end(e);

   /* Narrowed depth: 256 * 256 * 4 * 2 = 524288 B (not 1048576 B from D32S8) */
   assert(g_alloc_bo_calls == 1);
   assert(g_last_alloc_bo_size == 256u * 256u * 4u * 2u);
   assert(g_copy_len == 4);
   assert(g_copies[0].to_buf && g_copies[0].stride == 256u * 4u &&
          g_copies[0].offset == 0 &&
          g_copies[0].options == MTL_BLIT_OPTION_DEPTH_FROM_DEPTH_STENCIL);
   assert(g_copies[1].to_buf && g_copies[1].offset == 256u * 256u * 4u);
   assert(!g_copies[2].to_buf && g_copies[2].offset == 0);
   assert(!g_copies[3].to_buf && g_copies[3].offset == 256u * 256u * 4u);
   test_env_reset(e);

   /* Stencil aspect: 512 * 512 * 1 = 262144 B (not 2097152 B from D32S8) */
   test_env_begin(e);
   ds_src.vk.extent = (VkExtent3D){512, 512, 1};
   ds_src.vk.array_layers = 1;
   ds_src.planes[0].layout.width_px = 512;
   ds_src.planes[0].layout.height_px = 512;

   r8_dst = ds_src;
   r8_dst.vk.format = VK_FORMAT_R8_UINT;
   r8_dst.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   r8_dst.planes[0].layout.format.pipe = PIPE_FORMAT_R8_UINT;
   r8_dst.planes[0].mtl_handle = (mtl_texture *)0x805;

   VkImageCopy2 stencil_reg = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource = {VK_IMAGE_ASPECT_STENCIL_BIT, 0, 0, 1},
      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .extent = {512, 512, 1},
   };
   VkCopyImageInfo2 ci_stencil = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
      .srcImage = kk_image_to_handle(&ds_src),
      .dstImage = kk_image_to_handle(&r8_dst),
      .regionCount = 1,
      .pRegions = &stencil_reg,
   };
   kk_CmdCopyImage2(kk_cmd_buffer_to_handle(e->cmd), &ci_stencil);
   test_env_end(e);

   assert(g_alloc_bo_calls == 1);
   assert(g_last_alloc_bo_size == 512u * 512u * 1u);
   assert(g_copy_len == 2);
   assert(g_copies[0].to_buf && g_copies[0].stride == 512u &&
          g_copies[0].options == MTL_BLIT_OPTION_STENCIL_FROM_DEPTH_STENCIL);
   test_env_reset(e);

   /* 6C. kk_CmdCopyImage2 >4 GiB overflow guard (both 32-bit slice*layers wrap
    * and multi-region accumulation > UINT32_MAX must set CB error and allocate
    * nothing). */
   test_env_begin(e);
   struct kk_image ovf_src = {0}, ovf_dst = {0};
   ovf_src.vk.base.type = VK_OBJECT_TYPE_IMAGE;
   ovf_src.vk.format = VK_FORMAT_R8G8B8A8_UNORM;
   ovf_src.vk.image_type = VK_IMAGE_TYPE_2D;
   ovf_src.vk.extent = (VkExtent3D){2048, 2048, 1};
   ovf_src.vk.mip_levels = 1;
   ovf_src.vk.array_layers = 257;
   ovf_src.vk.samples = VK_SAMPLE_COUNT_1_BIT;
   ovf_src.vk.aspects = VK_IMAGE_ASPECT_COLOR_BIT;
   ovf_src.planes[0].layout.format.pipe = PIPE_FORMAT_R8G8B8A8_UNORM;
   ovf_src.planes[0].layout.width_px = 2048;
   ovf_src.planes[0].layout.height_px = 2048;
   ovf_src.planes[0].layout.depth_px = 1;
   ovf_src.planes[0].layout.sample_count_sa = 1;
   ovf_src.planes[0].mtl_handle = (mtl_texture *)0x806;

   ovf_dst = ovf_src;
   ovf_dst.vk.format = VK_FORMAT_R32_UINT;
   ovf_dst.planes[0].layout.format.pipe = PIPE_FORMAT_R32_UINT;
   ovf_dst.planes[0].mtl_handle = (mtl_texture *)0x807;

   /* 2048 * 2048 * 4 B * 257 layers = 4 GiB + 16 MiB (would wrap 32-bit!) */
   VkImageCopy2 ovf_reg = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
      .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 257},
      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 257},
      .extent = {2048, 2048, 1},
   };
   VkCopyImageInfo2 ci_ovf = {
      .sType = VK_STRUCTURE_TYPE_COPY_IMAGE_INFO_2,
      .srcImage = kk_image_to_handle(&ovf_src),
      .dstImage = kk_image_to_handle(&ovf_dst),
      .regionCount = 1,
      .pRegions = &ovf_reg,
   };
   kk_CmdCopyImage2(kk_cmd_buffer_to_handle(e->cmd), &ci_ovf);
   assert(g_alloc_bo_calls == 0);
   assert(spy_count(SPY_COPY_TEX_TO_BUF) == 0);
   assert(spy_count(SPY_COPY_BUF_TO_TEX) == 0);
   assert(e->cmd->vk.record_result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(kk_EndCommandBuffer(kk_cmd_buffer_to_handle(e->cmd)) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   test_env_reset(e);

   /* Multi-region accumulation exceeding UINT32_MAX: 2 x 160 layers x 16 MiB = 5 GiB */
   test_env_begin(e);
   ovf_src.vk.array_layers = 320;
   ovf_dst.vk.array_layers = 320;
   VkImageCopy2 ovf_regs2[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 160},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 160},
         .extent = {2048, 2048, 1},
      },
      {
         .sType = VK_STRUCTURE_TYPE_IMAGE_COPY_2,
         .srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 160, 160},
         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 160, 160},
         .extent = {2048, 2048, 1},
      },
   };
   ci_ovf.regionCount = 2;
   ci_ovf.pRegions = ovf_regs2;
   kk_CmdCopyImage2(kk_cmd_buffer_to_handle(e->cmd), &ci_ovf);
   assert(g_alloc_bo_calls == 0);
   assert(spy_count(SPY_COPY_TEX_TO_BUF) == 0);
   assert(e->cmd->vk.record_result == VK_ERROR_OUT_OF_DEVICE_MEMORY);
   assert(kk_EndCommandBuffer(kk_cmd_buffer_to_handle(e->cmd)) ==
          VK_ERROR_OUT_OF_DEVICE_MEMORY);
   test_env_reset(e);

   /* 6D. kk_draw_executes_fragment(): FS-less draw with depth.test_enable ==
    * false && depth.write_enable == true (and stencil.test_enable == false)
    * MUST NOT clear chained_stages[MTL_STAGE_FRAGMENT]; enabling depth test
    * DOES clear it. */
   test_env_begin(e);
   struct test_att depth;
   init_test_att(&depth, VK_FORMAT_D32_SFLOAT, VK_IMAGE_ASPECT_DEPTH_BIT,
                 128, 128, VK_SAMPLE_COUNT_1_BIT, 0, 0x808);
   struct kk_shader vs = {0};
   vs.pipeline.gfx.render = (mtl_render_pipeline_state *)0x809;

   VkMemoryBarrier2 mb_dep = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT,
   };
   VkDependencyInfo dep_d = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb_dep,
   };
   kk_CmdPipelineBarrier2(kk_cmd_buffer_to_handle(e->cmd), &dep_d);
   assert(e->cmd->barrier.chained_stages[mtl_stage_to_index(MTL_STAGE_FRAGMENT)] ==
          MTL_STAGE_BLIT);

   VkRenderingAttachmentInfo da =
      make_att_info(&depth, VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
                    VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE);
   VkRenderingInfo dri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {128, 128}},
      .layerCount = 1,
      .pDepthAttachment = &da,
   };
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &dri);

   e->cmd->state.shaders[MESA_SHADER_VERTEX] = &vs;
   e->cmd->state.shaders[MESA_SHADER_FRAGMENT] = NULL;
   e->cmd->vk.dynamic_graphics_state.ia.primitive_topology =
      VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
   e->cmd->vk.dynamic_graphics_state.ds.depth.test_enable = false;
   e->cmd->vk.dynamic_graphics_state.ds.depth.write_enable = true;
   e->cmd->vk.dynamic_graphics_state.ds.stencil.test_enable = false;
   e->cmd->vk.dynamic_graphics_state.vp.viewport_count = 1;
   e->cmd->vk.dynamic_graphics_state.vp.viewports[0] =
      (VkViewport){0, 0, 128, 128, 0.0f, 1.0f};
   e->cmd->vk.dynamic_graphics_state.vp.scissor_count = 1;
   e->cmd->vk.dynamic_graphics_state.vp.scissors[0] =
      (VkRect2D){{0, 0}, {128, 128}};
   e->cmd->vk.dynamic_graphics_state.rs.depth_clip_enable =
      VK_MESA_DEPTH_CLIP_ENABLE_TRUE;

   kk_CmdDraw(kk_cmd_buffer_to_handle(e->cmd), 3, 1, 0, 0);
   assert(e->cmd->barrier.chained_stages[mtl_stage_to_index(MTL_STAGE_FRAGMENT)] ==
          MTL_STAGE_BLIT);

   e->cmd->vk.dynamic_graphics_state.ds.depth.test_enable = true;
   BITSET_SET(e->cmd->vk.dynamic_graphics_state.dirty,
              MESA_VK_DYNAMIC_DS_DEPTH_TEST_ENABLE);
   kk_CmdDraw(kk_cmd_buffer_to_handle(e->cmd), 3, 1, 0, 0);
   assert(e->cmd->barrier.chained_stages[mtl_stage_to_index(MTL_STAGE_FRAGMENT)] ==
          0);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);
   test_env_reset(e);

   /* 6E. pure_preraster_buf with VK_ACCESS_2_MEMORY_READ_BIT MUST split! */
   test_env_begin(e);
   struct test_att color;
   init_test_att(&color, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT,
                 256, 256, VK_SAMPLE_COUNT_1_BIT, 0, 0x80a);
   VkRenderingAttachmentInfo ca =
      make_att_info(&color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE);
   VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = {{0, 0}, {256, 256}},
      .layerCount = 1,
      .colorAttachmentCount = 1,
      .pColorAttachments = &ca,
   };
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ri);
   assert(spy_count(SPY_RENDER_BEGIN) == 1);

   VkBufferMemoryBarrier2 vs_mem_read = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
      .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT,
   };
   VkDependencyInfo dep_mem = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .bufferMemoryBarrierCount = 1,
      .pBufferMemoryBarriers = &vs_mem_read,
   };
   kk_CmdPipelineBarrier2(kk_cmd_buffer_to_handle(e->cmd), &dep_mem);
   assert(spy_count(SPY_RENDER_BEGIN) == 2); /* MUST split, never bypassed! */
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);
   test_env_reset(e);

   /* 6F. Partial renderArea with LOAD_OP_CLEAR must NOT prematurely clear
    * chained_stages[MTL_STAGE_FRAGMENT] before kk_CmdClearAttachments runs,
    * and resolve_mode != NONE with NULL resolve_iview must not count as store. */
   test_env_begin(e);
   VkMemoryBarrier2 mb_blit_col = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
   };
   VkDependencyInfo dep_bc = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb_blit_col,
   };
   kk_CmdPipelineBarrier2(kk_cmd_buffer_to_handle(e->cmd), &dep_bc);
   assert(e->cmd->barrier.chained_stages[mtl_stage_to_index(MTL_STAGE_FRAGMENT)] ==
          MTL_STAGE_BLIT);

   VkRenderingInfo partial_ri = ri;
   partial_ri.renderArea = (VkRect2D){{0, 0}, {128, 128}};
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &partial_ri);
   assert(!e->cmd->state.gfx.render.rendering_to_whole_framebuffer);
   assert(e->cmd->barrier.chained_stages[mtl_stage_to_index(MTL_STAGE_FRAGMENT)] ==
          MTL_STAGE_BLIT);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);
   test_env_reset(e);

   /* Defensive resolve_iview == NULL check alongside resolve_mode != NONE */
   test_env_begin(e);
   kk_CmdPipelineBarrier2(kk_cmd_buffer_to_handle(e->cmd), &dep_bc);
   VkRenderingAttachmentInfo ca_null_res = ca;
   ca_null_res.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
   ca_null_res.resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
   ca_null_res.resolveImageView = VK_NULL_HANDLE;
   VkRenderingInfo ri_null_res = ri;
   ri_null_res.pColorAttachments = &ca_null_res;
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ri_null_res);
   assert(e->cmd->barrier.chained_stages[mtl_stage_to_index(MTL_STAGE_FRAGMENT)] ==
          MTL_STAGE_BLIT);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);
   test_env_reset(e);

   /* 6G. kk_barrier_compatible_with_merge() rejects non-ALL_COMMANDS
    * runtime_rp_barrier masks (both src!=ALL_COMMANDS->NONE and
    * NONE->dst!=ALL_COMMANDS), while allowing ALL_COMMANDS<->NONE. */
   VkRenderingAttachmentInfo ca_load =
      make_att_info(&color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE);
   VkRenderingInfo ri_load = ri;
   ri_load.pColorAttachments = &ca_load;

   /* Reject COMPUTE_SHADER -> NONE under runtime_rp_barrier */
   test_env_begin(e);
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ri);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   assert(e->cmd->merge.pending != NULL);
   VkMemoryBarrier2 rt_bad1 = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
      .srcAccessMask = VK_ACCESS_2_NONE,
      .dstStageMask = VK_PIPELINE_STAGE_2_NONE,
      .dstAccessMask = VK_ACCESS_2_NONE,
   };
   VkDependencyInfo dep_rt1 = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &rt_bad1,
   };
   e->cmd->vk.runtime_rp_barrier = true;
   kk_CmdPipelineBarrier2(kk_cmd_buffer_to_handle(e->cmd), &dep_rt1);
   e->cmd->vk.runtime_rp_barrier = false;
   assert(e->cmd->merge.pending == NULL);
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ri_load);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);
   assert(spy_count(SPY_RENDER_BEGIN) == 2);
   assert(e->cmd->merge.joins == 0);
   test_env_reset(e);

   /* Reject NONE -> FRAGMENT_SHADER under runtime_rp_barrier */
   test_env_begin(e);
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ri);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   assert(e->cmd->merge.pending != NULL);
   VkMemoryBarrier2 rt_bad2 = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
      .srcAccessMask = VK_ACCESS_2_NONE,
      .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
      .dstAccessMask = VK_ACCESS_2_NONE,
   };
   VkDependencyInfo dep_rt2 = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &rt_bad2,
   };
   e->cmd->vk.runtime_rp_barrier = true;
   kk_CmdPipelineBarrier2(kk_cmd_buffer_to_handle(e->cmd), &dep_rt2);
   e->cmd->vk.runtime_rp_barrier = false;
   assert(e->cmd->merge.pending == NULL);
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ri_load);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);
   assert(spy_count(SPY_RENDER_BEGIN) == 2);
   assert(e->cmd->merge.joins == 0);
   test_env_reset(e);

   /* Allow ALL_COMMANDS -> NONE and NONE -> ALL_COMMANDS under runtime_rp_barrier */
   test_env_begin(e);
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ri);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   assert(e->cmd->merge.pending != NULL);
   VkMemoryBarrier2 rt_ok[2] = {
      {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_NONE,
         .dstAccessMask = VK_ACCESS_2_NONE,
      },
      {
         .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
         .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
         .srcAccessMask = VK_ACCESS_2_NONE,
         .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .dstAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT,
      },
   };
   VkDependencyInfo dep_rt_ok = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 2,
      .pMemoryBarriers = rt_ok,
   };
   e->cmd->vk.runtime_rp_barrier = true;
   kk_CmdPipelineBarrier2(kk_cmd_buffer_to_handle(e->cmd), &dep_rt_ok);
   e->cmd->vk.runtime_rp_barrier = false;
   assert(e->cmd->merge.pending != NULL);
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ri_load);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);
   assert(spy_count(SPY_RENDER_BEGIN) == 1);
   assert(e->cmd->merge.joins == 1);
   test_env_reset(e);

   /* 6H. Pass 1 (CLEAR+STORE) -> Pass 2 (LOAD+STORE_OP_NONE): joins into 1
    * render encoder AND preserves Pass 1's stored contents by emitting
    * MTL_STORE_ACTION_STORE (not DONT_CARE). */
   test_env_begin(e);
   VkRenderingAttachmentInfo ca_load_none =
      make_att_info(&color, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                    VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_NONE);
   VkRenderingInfo ri_load_none = ri;
   ri_load_none.pColorAttachments = &ca_load_none;

   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ri);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   assert(e->cmd->merge.pending != NULL);
   kk_CmdBeginRendering(kk_cmd_buffer_to_handle(e->cmd), &ri_load_none);
   kk_CmdEndRendering2KHR(kk_cmd_buffer_to_handle(e->cmd), NULL);
   test_env_end(e);

   assert(spy_count(SPY_RENDER_BEGIN) == 1);
   assert(e->cmd->merge.joins == 1);
   assert(spy_count(SPY_COLOR_STORE) == 1);
   bool saw_store = false;
   for (uint32_t i = 0; i < g_log_len; i++) {
      if (g_log[i].op == SPY_COLOR_STORE) {
         assert(g_log[i].a == 0);
         assert(g_log[i].b == MTL_STORE_ACTION_STORE);
         saw_store = true;
      }
   }
   assert(saw_store);
   test_env_reset(e);

   printf("PASS: test_wave3a_review_regressions\n");
}

int
main(void)
{
   struct test_env env;
   test_env_init(&env);

   test_per_stage_pending_barriers(&env);
   test_encoder_producer_and_end_recording(&env);
   test_broadened_rp_joining(&env);
   test_narrowed_splits(&env);
   test_small_draw_alignment_and_root_dedup(&env);
   test_wave3a_review_regressions(&env);

   kk_cmd_buffer_ops.destroy(&env.cmd->vk);
   printf("ALL WAVE 3A VULKAN TESTS PASSED\n");
   return 0;
}
