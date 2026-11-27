/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * The oracle's first half: SPIR-V to Metal source, through NIR and
 * KosmicKrisp's nir_to_msl. Apple's compiler turns what this prints into
 * LLVM text (xcrun metal -S -emit-llvm), and that text is what nir_to_air has
 * to write. For development on a Mac only.
 *
 * It does what kosmickrisp/kosmicomp.c does, with two differences. It links
 * the compiler's files alone, so that Mesa needs no Vulkan driver built. And
 * it lowers Vulkan's descriptors, which in KosmicKrisp is the driver's work:
 * here every descriptor is one 64-bit word of buffer 0, at 8 times a number
 * given in the order the shader names them. That is enough for the Metal
 * compiler to take the source. Nothing can run with it.
 *
 * Usage: air_oracle [--stage vert|frag|comp] [--entry NAME] [--nir]
 *                   [--triangle-merge] FILE.spv
 * --triangle-merge runs the driver's msl_disable_triangle_merge on a
 * fragment shader, where kk_shader.c runs it.
 */

#include <errno.h>
#include <stdio.h>
#include <string.h>

#include "compiler/nir/nir_builder.h"
#include "compiler/nir_to_msl.h"

#include "air_spirv.h"

#define MAX_DESCRIPTORS 256

struct descriptors {
   /* set << 16 | binding, in the order met. */
   uint32_t key[MAX_DESCRIPTORS];
   unsigned count;
};

static unsigned
descriptor_slot(struct descriptors *d, unsigned set, unsigned binding)
{
   uint32_t key = set << 16 | binding;
   for (unsigned i = 0; i < d->count; i++) {
      if (d->key[i] == key)
         return i;
   }
   assert(d->count < MAX_DESCRIPTORS);
   d->key[d->count] = key;
   return d->count++;
}

static nir_def *
descriptor_addr(nir_builder *b, struct descriptors *d, unsigned set,
                unsigned binding)
{
   unsigned slot = descriptor_slot(d, set, binding);
   return nir_iadd_imm(b, nir_load_buffer_ptr_kk(b, 1, 64, .binding = 0),
                       8 * slot);
}

/* The variable behind a deref, or NULL where the shader indexes an array of
 * descriptors by something that is not a constant. */
static nir_variable *
deref_variable(nir_def *def, unsigned *index)
{
   nir_deref_instr *deref = nir_def_as_deref(def);
   *index = 0;
   while (deref->deref_type != nir_deref_type_var) {
      if (deref->deref_type != nir_deref_type_array ||
          !nir_src_is_const(deref->arr.index))
         return NULL;
      *index += nir_src_as_uint(deref->arr.index);
      deref = nir_deref_instr_parent(deref);
   }
   return deref->var;
}

static bool
lower_tex(nir_builder *b, nir_tex_instr *tex, void *data)
{
   struct descriptors *d = data;
   b->cursor = nir_before_instr(&tex->instr);

   nir_def *texture = nir_steal_tex_src(tex, nir_tex_src_texture_deref);
   nir_def *sampler = nir_steal_tex_src(tex, nir_tex_src_sampler_deref);
   if (!texture)
      return false;

   unsigned index;
   nir_variable *var = deref_variable(texture, &index);
   if (!var) {
      fprintf(stderr, "air_oracle: a texture indexed by a variable\n");
      exit(5);
   }
   nir_def *addr =
      descriptor_addr(b, d, var->data.descriptor_set, var->data.binding + index);
   nir_def *handle;
   if (tex->is_shadow) {
      handle = nir_load_depth_texture_kk(b, 1, 64, addr,
                                         .image_dim = tex->sampler_dim,
                                         .image_array = tex->is_array);
   } else {
      handle = nir_load_texture_handle_kk(b, 1, 64, addr,
                                          .dest_type = tex->dest_type,
                                          .image_dim = tex->sampler_dim,
                                          .image_array = tex->is_array);
   }
   nir_tex_instr_add_src(tex, nir_tex_src_texture_handle, handle);

   if (sampler) {
      var = deref_variable(sampler, &index);
      if (!var) {
         fprintf(stderr, "air_oracle: a sampler indexed by a variable\n");
         exit(5);
      }
      /* The driver reads the sampler's number from the descriptor too. */
      addr = descriptor_addr(b, d, var->data.descriptor_set,
                             var->data.binding + index);
      nir_tex_instr_add_src(
         tex, nir_tex_src_sampler_handle,
         nir_load_sampler_handle_kk(
            b, nir_load_global_constant(b, 1, 16, nir_iadd_imm(b, addr, 4))));
   }

   /* A texel buffer has no level: kk_nir_lower_textures takes it away. */
   if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF)
      nir_steal_tex_src(tex, nir_tex_src_lod);

   if (tex->op == nir_texop_lod) {
      nir_tex_instr_add_src(tex, nir_tex_src_min_lod, nir_imm_float(b, 0.0));
      nir_tex_instr_add_src(tex, nir_tex_src_max_lod_kk,
                            nir_imm_float(b, 1000.0));
   }
   return true;
}

static bool
lower_intrinsic(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct descriptors *d = data;
   b->cursor = nir_before_instr(&intr->instr);

   switch (intr->intrinsic) {
   case nir_intrinsic_load_input: {
      /* KosmicKrisp's vertex functions have no inputs: the driver has them
       * read the vertex buffers themselves. Here an attribute is read
       * through an address in buffer 0. */
      if (b->shader->info.stage != MESA_SHADER_VERTEX)
         return false;
      nir_io_semantics io = nir_intrinsic_io_semantics(intr);
      nir_def *addr = nir_load_global_constant(
         b, 1, 64, descriptor_addr(b, d, 0xffff, io.location));
      nir_def *value =
         nir_load_global_constant(b, intr->def.num_components,
                                  intr->def.bit_size, addr);
      nir_def_replace(&intr->def, value);
      return true;
   }
   case nir_intrinsic_load_push_constant: {
      /* In KosmicKrisp the push constants are part of the driver's root
       * table. Here they lie behind one more address. */
      nir_def *base =
         nir_load_global_constant(b, 1, 64, descriptor_addr(b, d, 0xfffe, 0));
      nir_def *addr = nir_iadd(b, base, nir_u2u64(b, intr->src[0].ssa));
      nir_def *value =
         nir_load_global_constant(b, intr->def.num_components,
                                  intr->def.bit_size, addr);
      nir_def_replace(&intr->def, value);
      return true;
   }
   case nir_intrinsic_load_vulkan_descriptor: {
      nir_intrinsic_instr *index = nir_src_as_intrinsic(intr->src[0]);
      if (!index || index->intrinsic != nir_intrinsic_vulkan_resource_index) {
         fprintf(stderr, "air_oracle: a descriptor that is reindexed\n");
         exit(5);
      }
      nir_def *addr =
         descriptor_addr(b, d, nir_intrinsic_desc_set(index),
                         nir_intrinsic_binding(index));
      nir_def *base = nir_load_global_constant(b, 1, 64, addr);
      nir_def_replace(&intr->def, base);
      return true;
   }
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap: {
      unsigned index;
      nir_variable *var = deref_variable(intr->src[0].ssa, &index);
      if (!var) {
         fprintf(stderr, "air_oracle: an image indexed by a variable\n");
         exit(5);
      }
      nir_alu_type type = nir_type_uint32;
      if (nir_intrinsic_has_atomic_op(intr)) {
         type = nir_atomic_op_type(nir_intrinsic_atomic_op(intr)) |
                intr->src[3].ssa->bit_size;
      } else if (nir_intrinsic_has_dest_type(intr)) {
         type = nir_intrinsic_dest_type(intr);
      } else if (nir_intrinsic_has_src_type(intr)) {
         type = nir_intrinsic_src_type(intr);
      }
      nir_def *addr = descriptor_addr(b, d, var->data.descriptor_set,
                                      var->data.binding + index);
      nir_def *handle = nir_load_texture_handle_kk(
         b, 1, 64, addr, .dest_type = type,
         .image_dim = nir_intrinsic_image_dim(intr),
         .image_array = nir_intrinsic_image_array(intr),
         .access = nir_intrinsic_access(intr) | var->data.access,
         .flags = msl_convert_access_flag(var->data.access));
      nir_rewrite_image_intrinsic(intr, handle,
                                  nir_image_intrinsic_type_bindless);
      if (intr->intrinsic == nir_intrinsic_bindless_image_size &&
          nir_intrinsic_image_dim(intr) == GLSL_SAMPLER_DIM_BUF) {
         /* nir_to_msl takes a texel buffer's size as a texture's, as
          * kk_nir_lower_textures leaves it. */
         nir_tex_instr *tex = nir_tex_instr_create(b->shader, 1);
         tex->op = nir_texop_txs;
         tex->sampler_dim = GLSL_SAMPLER_DIM_BUF;
         tex->dest_type = nir_type_uint32;
         tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_handle, handle);
         nir_def_init(&tex->instr, &tex->def, intr->def.num_components,
                      intr->def.bit_size);
         nir_builder_instr_insert(b, &tex->instr);
         nir_def_replace(&intr->def, &tex->def);
      }
      return true;
   }
   default:
      return false;
   }
}

static void
debug_callback(void *priv, enum nir_spirv_debug_level debuglevel, size_t offset,
               const char *message)
{
   if (debuglevel >= NIR_SPIRV_DEBUG_LEVEL_WARNING)
      fprintf(stderr, "<%d> at %zu %s\n", debuglevel, offset, message);
}

static unsigned
type_size_vec4(const struct glsl_type *type, bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

static void
shared_var_info(const struct glsl_type *type, unsigned *size, unsigned *align)
{
   assert(glsl_type_is_vector_or_scalar(type));

   uint32_t comp_size =
      glsl_type_is_boolean(type) ? 4 : glsl_get_bit_size(type) / 8;
   unsigned length = glsl_get_vector_elements(type);
   *size = comp_size * length, *align = comp_size;
}

/* kosmicomp's passes, with the driver's that the Metal source needs. */
static void
optimize(nir_shader *nir, bool triangle_merge)
{
   struct descriptors descriptors = {0};

   msl_preprocess_nir(nir);
   msl_preprocess_nir_workarounds(nir, 0);

   nir_lower_compute_system_values_options csv_options = {
      .has_base_global_invocation_id = 0,
      .has_base_workgroup_id = true,
   };
   NIR_PASS(_, nir, nir_lower_compute_system_values, &csv_options);

   NIR_PASS(_, nir, msl_lower_textures, false);

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);
   NIR_PASS(_, nir, nir_lower_explicit_io,
            nir_var_mem_global | nir_var_mem_ubo | nir_var_mem_ssbo,
            nir_address_format_64bit_global);
   if (nir->info.stage == MESA_SHADER_COMPUTE) {
      if (!nir->info.shared_memory_explicit_layout) {
         nir->info.shared_size = 0;
         NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
                  shared_var_info);
      }
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
               nir_address_format_32bit_offset);
   }

   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            type_size_vec4,
            nir_lower_io_lower_64bit_to_32 |
               nir_lower_io_use_interpolated_input_intrinsics);

   NIR_PASS(_, nir, nir_opt_dce);
   NIR_PASS(_, nir, nir_lower_variable_initializers, ~nir_var_function_temp);
   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out | nir_var_system_value,
            NULL);
   nir_lower_compute_system_values_options options = {
      .has_base_global_invocation_id = 0,
   };
   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, nir_lower_compute_system_values, &options);

   NIR_PASS(_, nir, nir_shader_tex_pass, lower_tex, nir_metadata_control_flow,
            &descriptors);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_intrinsic,
            nir_metadata_control_flow, &descriptors);
   NIR_PASS(_, nir, nir_opt_dce);

   if (nir->info.stage == MESA_SHADER_VERTEX) {
      NIR_PASS(_, nir, msl_ensure_vertex_position_output);
      NIR_PASS(_, nir, msl_nir_vs_io_types);
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      NIR_PASS(_, nir, msl_nir_fs_io_types);
      if (triangle_merge)
         NIR_PASS(_, nir, msl_disable_triangle_merge);
   }

   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_lower_load_const_to_scalar);

   msl_optimize_nir(nir);
}

int
main(int argc, char **argv)
{
   const char *file = NULL, *entry = "main", *stage_name = NULL;
   bool print_nir = false, triangle_merge = false;

   for (int i = 1; i < argc; i++) {
      if (!strcmp(argv[i], "--nir"))
         print_nir = true;
      else if (!strcmp(argv[i], "--triangle-merge"))
         triangle_merge = true;
      else if (!strcmp(argv[i], "--stage") && i + 1 < argc)
         stage_name = argv[++i];
      else if (!strcmp(argv[i], "--entry") && i + 1 < argc)
         entry = argv[++i];
      else
         file = argv[i];
   }
   if (!file) {
      fprintf(stderr, "Usage: air_oracle [--stage vert|frag|comp] "
                      "[--entry NAME] [--nir] FILE.spv\n");
      return 1;
   }

   size_t nwords = 0;
   uint32_t *words = air_read_spirv(file, &nwords);
   if (!words)
      return 2;

   struct spirv_to_nir_options options = {
      .environment = NIR_SPIRV_VULKAN,
      .debug = {.func = &debug_callback},
      .ubo_addr_format = nir_address_format_64bit_global,
      .ssbo_addr_format = nir_address_format_64bit_global,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .shared_addr_format = nir_address_format_32bit_offset,
   };
   glsl_type_singleton_init_or_ref();
   mesa_shader_stage stage =
      air_stage_from_name(stage_name ? stage_name : file);
   if (stage == MESA_SHADER_NONE) {
      fprintf(stderr, "Couldn't guess shader stage from %s\n", file);
      return 4;
   }
   nir_shader *shader = air_spirv_to_nir(words, nwords, stage, entry, &options,
                                         &kk_nir_options);
   if (!shader) {
      fprintf(stderr, "Compilation failed!\n");
      return 3;
   }
   /* As the driver does: before the passes, so that only what the shader
    * itself reads counts as a system value. */
   nir_shader_gather_info(shader, nir_shader_get_entrypoint(shader));

   optimize(shader, triangle_merge);
   if (print_nir)
      nir_print_shader(shader, stderr);

   struct nir_to_msl_options translate_options = {
      .mem_ctx = shader,
      /* Workaround 19 gives every function a threadgroup argument. */
      .disabled_workarounds = BITFIELD64_BIT(19),
   };
   /* What the shader reads now, after the passes: the vertex's number and
    * the like become arguments. The barycentric ones are no arguments in
    * Metal's source. */
   nir_shader_gather_info(shader, nir_shader_get_entrypoint(shader));
   for (unsigned i = SYSTEM_VALUE_BARYCENTRIC_PERSP_PIXEL;
        i <= SYSTEM_VALUE_BARYCENTRIC_PULL_MODEL; i++)
      BITSET_CLEAR(shader->info.system_values_read, i);
   if (stage == MESA_SHADER_FRAGMENT) {
      for (unsigned i = 0; i < MAX_DRAW_BUFFERS; i++) {
         if (shader->info.outputs_written &
             BITFIELD64_BIT(FRAG_RESULT_DATA0 + i))
            translate_options.rts_component_count[i] = 4;
      }
   }
   char *msl_text = nir_to_msl(shader, &translate_options);

   fputs(msl_text, stdout);

   ralloc_free(shader);
   glsl_type_singleton_decref();
   return 0;
}
