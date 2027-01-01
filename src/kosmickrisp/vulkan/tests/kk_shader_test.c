/* SPDX-License-Identifier: MIT */

/* Exercise the driver's actual keys without a device or a Metal compiler. */
#include "kk_physical_device.h"
#include "kk_shader.h"
#include "vk_graphics_state.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x);               \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static void
test_linked_key(void)
{
   struct kk_physical_device pdev = {0};
   struct vk_features features = {0};
   struct vk_graphics_pipeline_all_state s = {
      .vi = {
         .bindings_valid = 1,
         .attributes_valid = 1,
         .attributes[0].format = VK_FORMAT_R32_SFLOAT,
      },
      .ia.primitive_topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
      .rp = {
         .color_attachment_count = 1,
         .color_attachment_formats[0] = VK_FORMAT_R8G8B8A8_UNORM,
         .depth_attachment_format = VK_FORMAT_D32_SFLOAT,
         .stencil_attachment_format = VK_FORMAT_S8_UINT,
      },
      .ial.color_attachment_count = 1,
      .cb.attachment_count = 1,
      .cb.attachments[0].write_mask = 0xf,
      .ms.rasterization_samples = VK_SAMPLE_COUNT_1_BIT,
   };
   struct vk_graphics_pipeline_state state = {
      .vi = &s.vi, .ia = &s.ia, .rp = &s.rp, .ial = &s.ial, .cal = &s.cal,
      .ds = &s.ds, .cb = &s.cb, .rs = &s.rs, .vp = &s.vp, .ms = &s.ms, .mv = &s.mv,
   };
   VkShaderStageFlags stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
   blake3_hash before, after;
#define HASH(key) kk_device_shader_ops.hash_state(&pdev.vk, &state, &features, stages, key)
#define CHANGE(field, value, same)                                             \
   do {                                                                        \
      HASH(before);                                                            \
      field = (value);                                                         \
      HASH(after);                                                             \
      CHECK((memcmp(before, after, sizeof(before)) == 0) == (same));            \
   } while (0)
#define SAME(field, value) CHANGE(field, value, true)
#define DIFFERENT(field, value) CHANGE(field, value, false)

   SAME(s.vi.bindings[0].stride, 32);
   SAME(s.vi.attributes[0].offset, 16);
   SAME(s.vi.bindings_valid, 3);
   SAME(s.vi.bindings[1].input_rate, VK_VERTEX_INPUT_RATE_INSTANCE);
   SAME(s.vi.bindings[0].divisor, 4);
   DIFFERENT(s.vi.attributes[0].format, VK_FORMAT_R32_UINT);
   DIFFERENT(s.vi.bindings[0].input_rate, VK_VERTEX_INPUT_RATE_INSTANCE);
   DIFFERENT(s.vi.bindings[0].divisor, 2);
   DIFFERENT(s.vi.attributes[0].binding, 1);
   /* Even with dynamic topology, a passthrough GS for transform feedback
    * depends on the input primitive. */
   BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_IA_PRIMITIVE_TOPOLOGY);
   DIFFERENT(s.ia.primitive_topology, VK_PRIMITIVE_TOPOLOGY_LINE_LIST);

   SAME(s.ds.depth.bounds_test.enable, true);
   SAME(s.ds.depth.compare_op, VK_COMPARE_OP_LESS);
   SAME(s.ds.stencil.front.write_mask, 0xff);
   DIFFERENT(s.ds.depth.test_enable, true);
   DIFFERENT(s.ds.depth.compare_op, VK_COMPARE_OP_ALWAYS);
   DIFFERENT(s.ds.depth.write_enable, true);
   DIFFERENT(s.ds.stencil.test_enable, true);
   DIFFERENT(s.ds.stencil.back.op.pass, VK_STENCIL_OP_ZERO);
   DIFFERENT(s.ds.stencil.front.write_mask, 0x7f);
   s.ds.depth.write_enable = false;
   DIFFERENT(s.ds.stencil.write_enable, true);
   HASH(before);
   BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_INPUT_ATTACHMENT_MAP);
   HASH(after);
   CHECK(memcmp(before, after, sizeof(before)));
   s.rp.stencil_attachment_format = VK_FORMAT_UNDEFINED;
   SAME(s.ds.stencil.front.write_mask, 0xf);
   SAME(s.ds.stencil.write_enable, false);
   SAME(s.ds.stencil.test_enable, false);
   s.rp.depth_attachment_format = VK_FORMAT_UNDEFINED;
   SAME(s.ds.depth.write_enable, true);
   SAME(s.ds.depth.test_enable, false);
   HASH(before);
   BITSET_CLEAR(state.dynamic, MESA_VK_DYNAMIC_INPUT_ATTACHMENT_MAP);
   HASH(after);
   CHECK(!memcmp(before, after, sizeof(before)));
   s.rp.depth_attachment_format = VK_FORMAT_D32_SFLOAT;
   s.rp.stencil_attachment_format = VK_FORMAT_S8_UINT;
   s.ds.depth.test_enable = true;
   s.ds.stencil.test_enable = true;
   HASH(before);
   BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_DS_DEPTH_COMPARE_OP);
   HASH(after);
   CHECK(memcmp(before, after, sizeof(before)));
   SAME(s.ds.depth.compare_op, VK_COMPARE_OP_LESS);
   SAME(s.ds.stencil.front.write_mask, 0);
   SAME(state.ds, NULL);

   SAME(s.cb.blend_constants[3], 0.5f);
   SAME(s.cb.color_write_enables, 1);
   SAME(s.cb.logic_op, VK_LOGIC_OP_XOR);
   SAME(s.cb.attachments[0].src_color_blend_factor, VK_BLEND_FACTOR_ONE);
   DIFFERENT(s.cb.attachments[0].blend_enable, true);
   DIFFERENT(s.cb.attachments[0].src_color_blend_factor, VK_BLEND_FACTOR_SRC_ALPHA);
   DIFFERENT(s.cb.attachments[0].write_mask, 7);
   DIFFERENT(s.cb.attachments[0].color_blend_op, VK_BLEND_OP_MULTIPLY_EXT);
   DIFFERENT(s.cb.attachments[0].src_premultiplied, true);
   SAME(s.cb.attachments[0].src_color_blend_factor, VK_BLEND_FACTOR_ZERO);
   DIFFERENT(s.cb.logic_op_enable, true);
   DIFFERENT(s.cb.logic_op, VK_LOGIC_OP_OR);
   SAME(s.ms.min_sample_shading, 0.5f);
   DIFFERENT(s.ms.rasterization_samples, VK_SAMPLE_COUNT_4_BIT);
   DIFFERENT(s.ms.sample_shading_enable, true);
   DIFFERENT(s.ms.sample_mask, 5);
   DIFFERENT(s.ms.alpha_to_coverage_enable, true);
   DIFFERENT(s.rp.color_attachment_formats[0], VK_FORMAT_R32_UINT);
   DIFFERENT(s.rp.depth_attachment_format, VK_FORMAT_UNDEFINED);
   DIFFERENT(s.rp.stencil_attachment_format, VK_FORMAT_UNDEFINED);
   DIFFERENT(s.cal.color_map[0], 1);
   SAME(s.ial.color_map[1], 7);
   DIFFERENT(s.ial.color_map[0], 1);
   DIFFERENT(s.ial.depth_att, MESA_VK_ATTACHMENT_NO_INDEX);
   DIFFERENT(s.ial.stencil_att, MESA_VK_ATTACHMENT_NO_INDEX);
   DIFFERENT(s.mv.view_mask, 3);

   DIFFERENT(s.rs.depth_clip_enable, VK_MESA_DEPTH_CLIP_ENABLE_TRUE);
   DIFFERENT(s.rs.conservative_mode, VK_CONSERVATIVE_RASTERIZATION_MODE_OVERESTIMATE_EXT);
   DIFFERENT(s.vp.depth_clip_negative_one_to_one, true);
   HASH(before);
   BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_RS_PROVOKING_VERTEX);
   HASH(after);
   CHECK(!memcmp(before, after, sizeof(before)));
   BITSET_CLEAR(state.dynamic, MESA_VK_DYNAMIC_RS_PROVOKING_VERTEX);
   DIFFERENT(s.rs.provoking_vertex, VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT);
   s.rs.provoking_vertex = VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT;
   BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_RS_POLYGON_MODE);
   BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_RS_DEPTH_CLAMP_ENABLE);
   BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_RS_DEPTH_CLIP_ENABLE);
   BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_VP_DEPTH_CLIP_NEGATIVE_ONE_TO_ONE);
   SAME(s.rs.polygon_mode, VK_POLYGON_MODE_LINE);
   SAME(s.rs.depth_clamp_enable, true);
   SAME(s.rs.depth_clip_enable, VK_MESA_DEPTH_CLIP_ENABLE_FALSE);
   SAME(s.vp.depth_clip_negative_one_to_one, false);
   s.rs.conservative_mode = VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT;
   stages = VK_SHADER_STAGE_MESH_BIT_EXT | VK_SHADER_STAGE_FRAGMENT_BIT;
   SAME(s.ia.primitive_topology, VK_PRIMITIVE_TOPOLOGY_POINT_LIST);
   SAME(s.vi.attributes[0].format, VK_FORMAT_R16_UNORM);
   SAME(state.vi, NULL);
   SAME(state.ia, NULL);
   BITSET_CLEAR(state.dynamic, MESA_VK_DYNAMIC_RS_DEPTH_CLAMP_ENABLE);
   BITSET_CLEAR(state.dynamic, MESA_VK_DYNAMIC_RS_DEPTH_CLIP_ENABLE);
   SAME(s.rs.depth_clamp_enable, false);
   s.rs.depth_clip_enable = VK_MESA_DEPTH_CLIP_ENABLE_TRUE;
   DIFFERENT(s.rs.depth_clamp_enable, true);
   DIFFERENT(s.rs.provoking_vertex, VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT);
   BITSET_SET(state.dynamic, MESA_VK_DYNAMIC_RS_PROVOKING_VERTEX);
   SAME(s.rs.provoking_vertex, VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT);
#undef SAME
#undef DIFFERENT
#undef CHANGE
#undef HASH
}

int
main(void)
{
   test_linked_key();
   puts("kk: linked shader keys passed");
   return 0;
}
