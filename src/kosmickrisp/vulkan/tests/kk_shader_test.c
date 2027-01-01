/* SPDX-License-Identifier: MIT */

/* Exercise the driver's actual keys without a device or a Metal compiler. */
#include "kk_air.h"
#include "kk_physical_device.h"
#include "kk_shader.h"
#include "kk_shader_stats.h"
#include "kosmickrisp/compiler/nir_to_msl.h"
#include "nir_builder.h"
#include "nir_xfb_info.h"
#include "util/disk_cache.h"
#include "util/u_thread.h"
#include "vk_graphics_state.h"
#include "vk_pipeline.h"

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

static nir_shader *
make_shader(mesa_shader_stage stage, unsigned value)
{
   nir_builder b = nir_builder_init_simple_shader(stage, &kk_nir_options, "stage");
   unsigned location = stage == MESA_SHADER_VERTEX ? VARYING_SLOT_POS : FRAG_RESULT_DATA0;
   nir_store_output(&b, nir_imm_vec4(&b, value, 0, 0, 1), nir_imm_int(&b, 0),
                    .io_semantics = {.location = location, .num_slots = 1},
                    .src_type = nir_type_float32, .write_mask = 0xf);
   b.shader->info.io_lowered = true;
   nir_shader_gather_info(b.shader, b.impl);
   return b.shader;
}

static void
free_data(struct msl_compile_data data)
{
   ralloc_free(data.code);
   ralloc_free(data.entrypoint_name);
}

static struct msl_compile_data
compile(struct kk_air_cache *cache, nir_shader *nir, unsigned groups, bool ray,
        enum kk_air_result expected)
{
   struct msl_compile_data data = {.later = true};
   enum kk_air_result result = kk_compile_air(cache, nir, &data, groups, ray);
   ralloc_free(nir);
   CHECK(result == expected);
   CHECK(data.later && !strcmp(data.entrypoint_name, "main_entrypoint"));
   CHECK(data.code_size > 88 && !memcmp(data.code, "MTLB", 4));
   return data;
}

static void
check_copy(struct msl_compile_data a, struct msl_compile_data b)
{
   CHECK(a.code != b.code && a.entrypoint_name != b.entrypoint_name);
   CHECK(a.code_size == b.code_size && !memcmp(a.code, b.code, a.code_size));
   CHECK(!strcmp(a.entrypoint_name, b.entrypoint_name));
}

static void
check_different(struct msl_compile_data a, struct msl_compile_data b)
{
   CHECK(a.code_size != b.code_size || memcmp(a.code, b.code, a.code_size));
}

static struct msl_compile_data
compile_fs(struct kk_air_cache *cache, const struct vk_graphics_pipeline_state *state,
           nir_shader *fs, enum kk_air_result expected)
{
   const struct kk_physical_device pdev = {0};
   kk_lower_fs(&pdev, fs, state);
   const struct vk_pipeline_robustness_state rs = {
      .storage_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
      .uniform_buffers = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
   };
   kk_nir_lower_descriptors(fs, &rs, 0, NULL, false, NULL);
   return compile(cache, fs, 1, false, expected);
}

static struct msl_compile_data
lower_fs(struct kk_air_cache *cache, const struct vk_graphics_pipeline_state *state,
         enum kk_air_result expected)
{
   return compile_fs(cache, state, make_shader(MESA_SHADER_FRAGMENT, 1), expected);
}

static struct msl_compile_data
lower_vs(struct kk_air_cache *cache, const struct vk_graphics_pipeline_state *state,
         enum kk_air_result expected)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_VERTEX, &kk_nir_options, "vbo");
   nir_def *input = nir_load_input(&b, 4, 32, nir_imm_int(&b, 0),
                                   .io_semantics = {.location = VERT_ATTRIB_GENERIC0, .num_slots = 1},
                                   .dest_type = nir_type_float32);
   nir_store_output(&b, input, nir_imm_int(&b, 0),
                    .io_semantics = {.location = VARYING_SLOT_POS, .num_slots = 1},
                    .src_type = nir_type_float32, .write_mask = 0xf);
   b.shader->info.io_lowered = true;
   nir_shader_gather_info(b.shader, b.impl);
   const struct vk_pipeline_robustness_state rs = {
      .vertex_inputs = VK_PIPELINE_ROBUSTNESS_BUFFER_BEHAVIOR_DISABLED,
   };
   kk_lower_vs_vbo(b.shader, state, &rs);
   return compile(cache, b.shader, 1, false, expected);
}

static void
test_lowering(void)
{
   struct kk_air_cache *cache = kk_air_cache_create(NULL, 1 << 20);
   CHECK(cache);
   struct vk_graphics_pipeline_all_state s = {
      .vi = {
         .bindings_valid = 1,
         .attributes_valid = 1,
         .attributes[0].format = VK_FORMAT_R32G32B32A32_SFLOAT,
      },
      .rp.color_attachment_count = 1,
      .rp.color_attachment_formats[0] = VK_FORMAT_R8G8B8A8_UNORM,
      .cb.attachment_count = 1,
      .cb.attachments[0] = {
         .blend_enable = true, .write_mask = 0xf,
         .src_color_blend_factor = VK_BLEND_FACTOR_ONE,
         .src_alpha_blend_factor = VK_BLEND_FACTOR_ONE,
      },
      .ms.rasterization_samples = VK_SAMPLE_COUNT_1_BIT,
      .ms.sample_mask = UINT16_MAX,
   };
   struct vk_graphics_pipeline_state state = {
      .vi = &s.vi, .rp = &s.rp, .cb = &s.cb, .ms = &s.ms,
   };
   struct msl_compile_data vs = lower_vs(cache, &state, KK_AIR_COMPILED);
   struct msl_compile_data fs = lower_fs(cache, &state, KK_AIR_COMPILED);
   s.vi.attributes[0].offset = 8;
   s.vi.bindings[0].stride = 32;
   free_data(lower_vs(cache, &state, KK_AIR_MEMORY_HIT));
   s.vi.attributes[0].format = VK_FORMAT_R8G8B8A8_UNORM;
   struct msl_compile_data other_vs = lower_vs(cache, &state, KK_AIR_COMPILED);
   check_different(vs, other_vs);
   free_data(other_vs);
   free_data(vs);

   /* Metal blends both variants. A constant factor moves blending into
    * the shader, where the value of the constant comes from the draw. */
   s.cb.attachments[0].src_color_blend_factor = VK_BLEND_FACTOR_DST_COLOR;
   struct msl_compile_data other_fs = lower_fs(cache, &state, KK_AIR_MEMORY_HIT);
   check_copy(fs, other_fs);
   free_data(other_fs);
   /* Two native formats give the same code. The packed format swaps
    * red and blue in kk_nir_swizzle_fragment_output. */
   s.rp.color_attachment_formats[0] = VK_FORMAT_R16G16B16A16_SFLOAT;
   free_data(lower_fs(cache, &state, KK_AIR_MEMORY_HIT));
   s.rp.color_attachment_formats[0] = VK_FORMAT_B4G4R4A4_UNORM_PACK16;
   other_fs = lower_fs(cache, &state, KK_AIR_COMPILED);
   check_different(fs, other_fs);
   free_data(other_fs);
   s.rp.color_attachment_formats[0] = VK_FORMAT_R8G8B8A8_UNORM;
   s.cb.attachments[0].src_color_blend_factor = VK_BLEND_FACTOR_CONSTANT_COLOR;
   other_fs = lower_fs(cache, &state, KK_AIR_COMPILED);
   check_different(fs, other_fs);
   free_data(other_fs);
   s.cb.blend_constants[0] = 0.75f;
   free_data(lower_fs(cache, &state, KK_AIR_MEMORY_HIT));
   s.ms.sample_mask = 1;
   free_data(lower_fs(cache, &state, KK_AIR_COMPILED));
   free_data(fs);
   kk_air_cache_destroy(cache);
}

static void
test_interfaces(void)
{
   struct kk_air_cache *cache = kk_air_cache_create(NULL, 1 << 20);
   CHECK(cache);
   struct vk_graphics_pipeline_all_state s = {
      .rp.color_attachment_count = 2,
      .rp.color_attachment_formats = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM},
      .ial.color_attachment_count = 2,
      .ial.depth_att = MESA_VK_ATTACHMENT_NO_INDEX,
      .ial.stencil_att = MESA_VK_ATTACHMENT_NO_INDEX,
      .ms.sample_mask = UINT16_MAX,
   };
   struct vk_graphics_pipeline_state state = {
      .rp = &s.rp, .ial = &s.ial, .ms = &s.ms,
   };
   struct msl_compile_data fetch[2], write[2], mesh[2];
   for (unsigned i = 0; i < 2; i++) {
      /* Map the same subpass input to two different color slots. */
      s.ial.color_map[0] = i;
      s.ial.color_map[1] = 1 - i;
      s.ms.rasterization_samples = VK_SAMPLE_COUNT_1_BIT;
      nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_FRAGMENT,
                                                      &kk_nir_options, "fetch");
      const struct glsl_type *type =
         glsl_image_type(GLSL_SAMPLER_DIM_SUBPASS, false, GLSL_TYPE_FLOAT);
      nir_variable *var = nir_variable_create(b.shader, nir_var_image, type, "input");
      nir_def *input = nir_image_deref_input_attachment_load(
         &b, 4, 32, &nir_build_deref_var(&b, var)->def, nir_imm_ivec2(&b, 0, 0),
         nir_imm_int(&b, 0), nir_imm_int(&b, 0), .image_dim = GLSL_SAMPLER_DIM_SUBPASS,
         .dest_type = nir_type_float32, .range = 1);
      nir_store_output(&b, input, nir_imm_int(&b, 0),
                       .io_semantics = {.location = FRAG_RESULT_DATA0, .num_slots = 1},
                       .src_type = nir_type_float32, .write_mask = 0xf);
      b.shader->info.io_lowered = true;
      msl_nir_lower_input_attachments(b.shader, &s.ial, NULL);
      nir_shader_gather_info(b.shader, b.impl);
      fetch[i] = compile_fs(cache, &state, b.shader, KK_AIR_COMPILED);

      /* Multisampling guards a global store to write once per pixel. */
      s.ms.rasterization_samples = i ? VK_SAMPLE_COUNT_4_BIT : VK_SAMPLE_COUNT_1_BIT;
      nir_shader *fs = make_shader(MESA_SHADER_FRAGMENT, 1);
      b = nir_builder_at(nir_after_impl(nir_shader_get_entrypoint(fs)));
      nir_def *root = nir_load_buffer_ptr_kk(&b, 1, 64, .binding = 0);
      nir_def *out = nir_load_global_constant(&b, 1, 64, root, .align_mul = 8);
      nir_store_global(&b, nir_imm_int(&b, 1), out, .align_mul = 4, .write_mask = 1);
      nir_shader_gather_info(fs, b.impl);
      write[i] = compile_fs(cache, &state, fs, KK_AIR_COMPILED);

      /* Changing only the maximum vertex count changes AIR mesh metadata. */
      b = nir_builder_init_simple_shader(MESA_SHADER_MESH, &kk_nir_options, "mesh");
      b.shader->info.mesh.primitive_type = MESA_PRIM_TRIANGLES;
      b.shader->info.mesh.max_vertices_out = 3 + i;
      b.shader->info.mesh.max_primitives_out = 1;
      for (unsigned j = 0; j < 3; j++)
         b.shader->info.workgroup_size[j] = 1;
      nir_set_vertex_and_primitive_count(&b, nir_imm_int(&b, 0), nir_imm_int(&b, 0),
                                         nir_undef(&b, 1, 32));
      b.shader->info.io_lowered = true;
      nir_shader_gather_info(b.shader, b.impl);
      mesh[i] = compile(cache, b.shader, 1, false, KK_AIR_COMPILED);
   }
   check_different(fetch[0], fetch[1]);
   check_different(write[0], write[1]);
   check_different(mesh[0], mesh[1]);
   for (unsigned i = 0; i < 2; i++) {
      free_data(fetch[i]);
      free_data(write[i]);
      free_data(mesh[i]);
   }
   kk_air_cache_destroy(cache);
}

static void
test_stages(void)
{
   struct kk_air_cache *cache = kk_air_cache_create(NULL, 1 << 20);
   CHECK(cache);
   struct msl_compile_data a = compile(cache, make_shader(MESA_SHADER_FRAGMENT, 1),
                                       1, false, KK_AIR_COMPILED);
   struct msl_compile_data b = compile(cache, make_shader(MESA_SHADER_FRAGMENT, 1),
                                       1, false, KK_AIR_MEMORY_HIT);
   check_copy(a, b);
   free_data(a);
   struct msl_compile_data c = compile(cache, make_shader(MESA_SHADER_FRAGMENT, 2),
                                       1, false, KK_AIR_COMPILED);
   check_different(b, c);
   free_data(c);
   free_data(compile(cache, make_shader(MESA_SHADER_FRAGMENT, 1), 2, false, KK_AIR_COMPILED));
   free_data(compile(cache, make_shader(MESA_SHADER_FRAGMENT, 1), 1, true, KK_AIR_COMPILED));
   free_data(compile(cache, make_shader(MESA_SHADER_VERTEX, 1), 1, false, KK_AIR_COMPILED));

   for (unsigned i = 0; i < 2; i++) {
      nir_shader *vs = make_shader(MESA_SHADER_VERTEX, 1);
      vs->xfb_info = rzalloc_size(vs, nir_xfb_info_size(1));
      vs->xfb_info->output_count = 1;
      vs->xfb_info->outputs[0].location = VARYING_SLOT_POS;
      vs->xfb_info->outputs[0].component_mask = 0xf;
      vs->xfb_info->buffers[0].stride = 16 + 4 * i;
      free_data(compile(cache, vs, 1, false, KK_AIR_COMPILED));

      nir_shader *fs = make_shader(MESA_SHADER_FRAGMENT, 1);
      fs->constant_data = ralloc_memdup(fs, &i, sizeof(i));
      fs->constant_data_size = sizeof(i);
      free_data(compile(cache, fs, 1, false, KK_AIR_COMPILED));
   }
   kk_air_cache_destroy(cache);

   /* Keep one library. Evicting it cannot invalidate the caller's copy. */
   cache = kk_air_cache_create(NULL, b.code_size);
   CHECK(cache);
   for (unsigned i = 0; i < 3; i++) {
      a = compile(cache, make_shader(MESA_SHADER_FRAGMENT, 1 + (i & 1)),
                  1, false, KK_AIR_COMPILED);
      if (i != 1)
         check_copy(a, b);
      free_data(a);
   }
   kk_air_cache_destroy(cache);
   free_data(b);
}

struct thread_args {
   struct kk_air_cache *cache;
   util_barrier *start;
   struct msl_compile_data data;
};

static int
compile_thread(void *arg)
{
   struct thread_args *t = arg;
   nir_shader *fs = make_shader(MESA_SHADER_FRAGMENT, 1);
   util_barrier_wait(t->start);
   enum kk_air_result result = kk_compile_air(t->cache, fs, &t->data, 1, false);
   ralloc_free(fs);
   return result;
}

static void
test_concurrent(void)
{
   struct kk_air_cache *cache = kk_air_cache_create(NULL, 1 << 20);
   CHECK(cache);
   thrd_t threads[8];
   struct thread_args args[ARRAY_SIZE(threads)];
   util_barrier start;
   util_barrier_init(&start, ARRAY_SIZE(threads));
   for (unsigned i = 0; i < ARRAY_SIZE(threads); i++) {
      args[i] = (struct thread_args){.cache = cache, .start = &start};
      CHECK(thrd_create(&threads[i], compile_thread, &args[i]) == thrd_success);
   }
   unsigned compiled = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(threads); i++) {
      int result;
      CHECK(thrd_join(threads[i], &result) == thrd_success);
      CHECK(result == KK_AIR_COMPILED || result == KK_AIR_MEMORY_HIT);
      compiled += result == KK_AIR_COMPILED;
      if (i)
         check_copy(args[0].data, args[i].data);
   }
   CHECK(compiled == 1);
   util_barrier_destroy(&start);
   kk_air_cache_destroy(cache);
   for (unsigned i = 0; i < ARRAY_SIZE(threads); i++)
      free_data(args[i].data);
}

static void
test_disk(bool warm)
{
   CHECK(getenv("MESA_SHADER_CACHE_DIR"));
   struct disk_cache *disk = disk_cache_create("kk-test", "air-stage", 0);
   CHECK(disk);
   struct kk_air_cache *cache = kk_air_cache_create(disk, 1 << 20);
   CHECK(cache);
   struct msl_compile_data a = compile(cache, make_shader(MESA_SHADER_FRAGMENT, 1),
                                       1, false, warm ? KK_AIR_DISK_HIT : KK_AIR_COMPILED);
   struct msl_compile_data b = compile(NULL, make_shader(MESA_SHADER_FRAGMENT, 1),
                                       1, false, KK_AIR_COMPILED);
   struct msl_compile_data c = compile(cache, make_shader(MESA_SHADER_FRAGMENT, 1),
                                       1, false, KK_AIR_MEMORY_HIT);
   check_copy(a, b);
   check_copy(a, c);
   free_data(a);
   free_data(b);
   free_data(c);
   kk_air_cache_destroy(cache);
   disk_cache_destroy(disk);
   puts(warm ? "kk: disk hit matches uncached library" : "kk: cold disk cache passed");
}

int
main(int argc, char **argv)
{
   kk_shader_stats_init();
   glsl_type_singleton_init_or_ref();
   if (argc > 1) {
      test_disk(!strcmp(argv[1], "warm"));
   } else {
      test_linked_key();
      puts("kk: linked shader keys passed");
      test_lowering();
      test_interfaces();
      puts("kk: vertex, blend, format, fetch, multisample and mesh library checks passed");
      test_stages();
      test_concurrent();
      puts("kk: stage keys, eviction and 8 callers sharing one compile passed");
   }
   glsl_type_singleton_decref();
   return 0;
}
