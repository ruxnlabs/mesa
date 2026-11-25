/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * From the NIR that air_spirv_to_nir leaves to the NIR that nir_to_air
 * takes, and what the caller has to bind.
 *
 * What nir_to_air takes: one function in SSA form, vectors left whole, bools
 * of one bit. Inputs and outputs are load_input and store_output with the
 * outputs stored at the end. A constant buffer is read by load_ubo whose
 * first source is a constant: the number of its entry in
 * air_shader_info.bindings. A texture instruction has that number in
 * texture_index and its sampler's in sampler_index, and no deref.
 */

#include "air_private.h"

#include "nir_builder.h"
#include "util/u_string.h"

const nir_shader_compiler_options air_nir_options = {
   .lower_fdph = true,
   .has_fsub = true,
   .has_isub = true,
   .lower_extract_word = true,
   .lower_extract_byte = true,
   .lower_insert_word = true,
   .lower_insert_byte = true,
   .lower_fmod = true,
   .discard_is_demote = true,
   .lower_device_index_to_zero = true,
   .lower_pack_64_2x32_split = true,
   .lower_unpack_64_2x32_split = true,
   .lower_pack_64_2x32 = true,
   .lower_pack_64_4x16 = true,
   .lower_pack_half_2x16 = true,
   .lower_pack_split = true,
   .lower_unpack_half_2x16 = true,
   .has_cs_global_id = true,
   .lower_fquantize2f16 = true,
   .lower_scmp = true,
   .lower_ifind_msb = true,
   .lower_ufind_msb = true,
   .lower_find_lsb = true,
   .has_uclz = true,
   .lower_mul_2x32_64 = true,
   .lower_hadd = true,
   .lower_fisnormal = true,
   .lower_bitfield_insert = true,
   .lower_bitfield_extract = true,
   .lower_bitfield_reverse = true,
   .lower_uadd_sat = true,
   .lower_usub_sat = true,
   .lower_iadd_sat = true,
   .lower_mul_high = true,
   .compact_arrays = true,
   /* Metal has no double. */
   .lower_doubles_options = (nir_lower_doubles_options)(~0),
};

void
air_type_name(char *out, size_t size, nir_alu_type base_type,
              unsigned bit_size, unsigned components)
{
   const char *base;
   switch (base_type) {
   case nir_type_float:
      base = bit_size == 16 ? "half" : "float";
      break;
   case nir_type_int:
      base = bit_size == 16 ? "short" : bit_size == 8 ? "char" : "int";
      break;
   case nir_type_bool:
      base = "bool";
      break;
   default:
      base = bit_size == 16 ? "ushort" : bit_size == 8 ? "uchar" : "uint";
      break;
   }
   if (components > 1)
      snprintf(out, size, "%s%u", base, components);
   else
      snprintf(out, size, "%s", base);
}

static nir_alu_type
base_type_of(const struct glsl_type *type)
{
   switch (glsl_get_base_type(type)) {
   case GLSL_TYPE_FLOAT:
   case GLSL_TYPE_FLOAT16:
   case GLSL_TYPE_DOUBLE:
      return nir_type_float;
   case GLSL_TYPE_INT:
   case GLSL_TYPE_INT8:
   case GLSL_TYPE_INT16:
   case GLSL_TYPE_INT64:
      return nir_type_int;
   case GLSL_TYPE_BOOL:
      return nir_type_bool;
   default:
      return nir_type_uint;
   }
}

void
air_gather_io(nir_shader *nir, nir_variable_mode mode,
              struct air_io_slot slots[AIR_IO_SLOTS])
{
   memset(slots, 0, AIR_IO_SLOTS * sizeof(slots[0]));

   nir_foreach_variable_with_modes(var, nir, mode) {
      const struct glsl_type *element = glsl_without_array_or_matrix(var->type);
      unsigned count = glsl_count_attribute_slots(var->type, false);
      if (glsl_type_is_struct_or_ifc(element))
         continue;

      for (unsigned i = 0; i < count; i++) {
         unsigned location = var->data.location + i;
         if (location >= AIR_IO_SLOTS)
            continue;
         struct air_io_slot *slot = &slots[location];
         unsigned components =
            var->data.location_frac + glsl_get_vector_elements(element);
         if (var->data.compact)
            components = MIN2(glsl_get_length(var->type) - 4 * i, 4);

         slot->used = true;
         slot->components = MAX2(slot->components, MIN2(components, 4));
         slot->base_type = base_type_of(element);
         slot->bit_size = glsl_get_bit_size(element);
         slot->interpolation = var->data.interpolation;
         slot->centroid = var->data.centroid;
         slot->sample = var->data.sample;
         slot->name = var->name;
      }
   }
}

/*
 * Bindings.
 */

struct lower_state {
   struct air_shader_info *info;
   char *error;
};

static void
fail(struct lower_state *state, const char *what)
{
   if (!state->error)
      state->error = strdup(what);
}

static int
find_binding(const struct air_shader_info *info, enum air_binding_kind kind,
             unsigned set, unsigned binding)
{
   for (unsigned i = 0; i < info->num_bindings; i++) {
      const struct air_binding *b = &info->bindings[i];
      if (b->kind == kind && b->set == set && b->binding == binding)
         return i;
   }
   return -1;
}

static struct air_binding *
add_binding(struct lower_state *state, enum air_binding_kind kind,
            unsigned set, unsigned binding)
{
   struct air_shader_info *info = state->info;
   int found = find_binding(info, kind, set, binding);
   if (found >= 0)
      return &info->bindings[found];
   if (info->num_bindings == AIR_MAX_BINDINGS) {
      fail(state, "too many bindings");
      return NULL;
   }
   struct air_binding *b = &info->bindings[info->num_bindings++];
   memset(b, 0, sizeof(*b));
   b->kind = kind;
   b->set = set;
   b->binding = binding;
   return b;
}

static nir_variable *
find_block(nir_shader *nir, unsigned set, unsigned binding)
{
   nir_foreach_variable_with_modes(var, nir,
                                   nir_var_mem_ubo | nir_var_mem_ssbo) {
      if (var->data.descriptor_set == set && var->data.binding == binding)
         return var;
   }
   return NULL;
}

static void
texture_type_name(char *out, size_t size, const struct glsl_type *type,
                  bool shadow)
{
   const char *dim;
   bool array = glsl_sampler_type_is_array(type);
   bool multisample = false;

   switch (glsl_get_sampler_dim(type)) {
   case GLSL_SAMPLER_DIM_1D:
      dim = array ? "1d_array" : "1d";
      break;
   case GLSL_SAMPLER_DIM_3D:
      dim = "3d";
      break;
   case GLSL_SAMPLER_DIM_CUBE:
      dim = array ? "cube_array" : "cube";
      break;
   case GLSL_SAMPLER_DIM_MS:
   case GLSL_SAMPLER_DIM_SUBPASS_MS:
      dim = array ? "2d_ms_array" : "2d_ms";
      multisample = true;
      break;
   default:
      dim = array ? "2d_array" : "2d";
      break;
   }

   const char *result;
   switch (glsl_get_sampler_result_type(type)) {
   case GLSL_TYPE_INT:
      result = "int";
      break;
   case GLSL_TYPE_UINT:
      result = "uint";
      break;
   default:
      result = "float";
      break;
   }

   snprintf(out, size, "%s%s<%s, %s>", shadow ? "depth" : "texture", dim,
            result, multisample ? "read" : "sample");
}

/* The variable behind a deref of a texture or a sampler. */
static nir_variable *
tex_variable(struct lower_state *state, nir_def *def)
{
   nir_deref_instr *deref = nir_def_as_deref(def);
   if (deref->deref_type != nir_deref_type_var) {
      fail(state, "an array of textures or samplers");
      return NULL;
   }
   return deref->var;
}

static bool
gather_tex(nir_builder *b, nir_tex_instr *tex, void *data)
{
   struct lower_state *state = data;
   int texture = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   int sampler = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);

   if (texture >= 0) {
      nir_variable *var = tex_variable(state, tex->src[texture].src.ssa);
      if (!var)
         return false;
      struct air_binding *binding =
         add_binding(state, AIR_BINDING_TEXTURE, var->data.descriptor_set,
                     var->data.binding);
      if (!binding)
         return false;
      const struct glsl_type *type = glsl_without_array(var->type);
      /* A texture read with a comparison is a depth texture in Metal, for
       * every read of it. */
      bool shadow = tex->is_shadow || glsl_sampler_type_is_shadow(type) ||
                    !strncmp(binding->type_name, "depth", 5);
      texture_type_name(binding->type_name, sizeof(binding->type_name), type,
                        shadow);
      snprintf(binding->name, sizeof(binding->name), "%s",
               var->name ? var->name : "texture");
   }
   if (sampler >= 0) {
      nir_variable *var = tex_variable(state, tex->src[sampler].src.ssa);
      if (!var)
         return false;
      struct air_binding *binding =
         add_binding(state, AIR_BINDING_SAMPLER, var->data.descriptor_set,
                     var->data.binding);
      if (!binding)
         return false;
      snprintf(binding->type_name, sizeof(binding->type_name), "sampler");
      /* SPIRV-Cross's name for the sampler half of a combined one. */
      snprintf(binding->name, sizeof(binding->name), "%sSmplr",
               var->name ? var->name : "sampler");
   }
   return false;
}

static bool
gather_intrinsic(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct lower_state *state = data;

   switch (intr->intrinsic) {
   case nir_intrinsic_vulkan_resource_index: {
      unsigned set = nir_intrinsic_desc_set(intr);
      unsigned binding = nir_intrinsic_binding(intr);
      if (!nir_src_is_const(intr->src[0]) || nir_src_as_uint(intr->src[0])) {
         fail(state, "an array of buffers");
         return false;
      }
      struct air_binding *entry =
         add_binding(state, AIR_BINDING_BUFFER, set, binding);
      if (!entry)
         return false;
      entry->written =
         nir_intrinsic_desc_type(intr) == nir_descriptor_type_storage_buffer;
      if (entry->written)
         fail(state, "a storage buffer");
      nir_variable *var = find_block(b->shader, set, binding);
      if (var) {
         const struct glsl_type *type = glsl_without_array(var->type);
         entry->size = glsl_get_explicit_size(type, false);
         snprintf(entry->type_name, sizeof(entry->type_name), "%s",
                  glsl_get_type_name(type));
         snprintf(entry->name, sizeof(entry->name), "%s",
                  var->name ? var->name : "buffer");
      }
      return false;
   }
   case nir_intrinsic_vulkan_resource_reindex:
      fail(state, "an array of buffers");
      return false;
   case nir_intrinsic_image_deref_load:
   case nir_intrinsic_image_deref_store:
   case nir_intrinsic_image_deref_size:
   case nir_intrinsic_image_deref_samples:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap:
      fail(state, "a storage image");
      return false;
   case nir_intrinsic_load_push_constant:
      fail(state, "push constants");
      return false;
   default:
      return false;
   }
}

static int
compare_bindings(const void *a, const void *b)
{
   const struct air_binding *x = a, *y = b;
   if (x->kind != y->kind)
      return (int)x->kind - (int)y->kind;
   if (x->set != y->set)
      return x->set < y->set ? -1 : 1;
   if (x->binding != y->binding)
      return x->binding < y->binding ? -1 : 1;
   return 0;
}

static void
assign_slots(struct lower_state *state, const struct air_options *options)
{
   struct air_shader_info *info = state->info;
   uint64_t taken[3][2] = {0};

   qsort(info->bindings, info->num_bindings, sizeof(info->bindings[0]),
         compare_bindings);

   /* The listed ones first, so that no other takes their slot. */
   for (unsigned i = 0; i < info->num_bindings; i++) {
      struct air_binding *b = &info->bindings[i];
      b->slot = UINT32_MAX;
      for (unsigned j = 0; j < options->num_slots; j++) {
         const struct air_slot *s = &options->slots[j];
         if (s->kind == b->kind && s->set == b->set &&
             s->binding == b->binding && s->slot < 128) {
            b->slot = s->slot;
            taken[b->kind][s->slot / 64] |= BITFIELD64_BIT(s->slot % 64);
         }
      }
   }
   for (unsigned i = 0; i < info->num_bindings; i++) {
      struct air_binding *b = &info->bindings[i];
      if (b->slot != UINT32_MAX)
         continue;
      /* What the public compiler's module flags say a function may have. */
      unsigned limit = b->kind == AIR_BINDING_BUFFER    ? 31
                       : b->kind == AIR_BINDING_TEXTURE ? 128
                                                        : 16;
      unsigned slot =
         b->kind == AIR_BINDING_BUFFER ? options->first_buffer_slot : 0;
      while (slot < limit &&
             (taken[b->kind][slot / 64] & BITFIELD64_BIT(slot % 64)))
         slot++;
      if (slot >= limit) {
         fail(state, "more bindings of a kind than Metal has slots");
         return;
      }
      b->slot = slot;
      taken[b->kind][slot / 64] |= BITFIELD64_BIT(slot % 64);
   }
}

static bool
lower_tex(nir_builder *b, nir_tex_instr *tex, void *data)
{
   struct lower_state *state = data;
   nir_def *texture = nir_steal_tex_src(tex, nir_tex_src_texture_deref);
   nir_def *sampler = nir_steal_tex_src(tex, nir_tex_src_sampler_deref);

   if (texture) {
      nir_variable *var = nir_def_as_deref(texture)->var;
      tex->texture_index =
         find_binding(state->info, AIR_BINDING_TEXTURE,
                      var->data.descriptor_set, var->data.binding);
   }
   if (sampler) {
      nir_variable *var = nir_def_as_deref(sampler)->var;
      tex->sampler_index =
         find_binding(state->info, AIR_BINDING_SAMPLER,
                      var->data.descriptor_set, var->data.binding);
   }
   return texture || sampler;
}

static bool
lower_intrinsic(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct lower_state *state = data;

   if (intr->intrinsic != nir_intrinsic_load_vulkan_descriptor)
      return false;

   nir_intrinsic_instr *index = nir_src_as_intrinsic(intr->src[0]);
   assert(index && index->intrinsic == nir_intrinsic_vulkan_resource_index);
   int entry = find_binding(state->info, AIR_BINDING_BUFFER,
                            nir_intrinsic_desc_set(index),
                            nir_intrinsic_binding(index));
   assert(entry >= 0);

   b->cursor = nir_before_instr(&intr->instr);
   /* The address of a block: its entry, and an offset of nothing. */
   nir_def_replace(&intr->def, nir_imm_ivec2(b, entry, 0));
   return true;
}

static unsigned
type_size_vec4(const struct glsl_type *type, bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

static void
optimize(nir_shader *nir)
{
   bool progress;
   do {
      progress = false;
      NIR_PASS(progress, nir, nir_split_var_copies);
      NIR_PASS(progress, nir, nir_lower_var_copies);
      NIR_PASS(progress, nir, nir_lower_vars_to_ssa);
      NIR_PASS(progress, nir, nir_opt_copy_prop);
      NIR_PASS(progress, nir, nir_opt_remove_phis);
      NIR_PASS(progress, nir, nir_opt_dce);
      NIR_PASS(progress, nir, nir_opt_dead_cf);
      NIR_PASS(progress, nir, nir_opt_cse);
      NIR_PASS(progress, nir, nir_opt_deref);
      NIR_PASS(progress, nir, nir_opt_constant_folding);
      NIR_PASS(progress, nir, nir_opt_algebraic);
      NIR_PASS(progress, nir, nir_opt_undef);
   } while (progress);
}

static void
gather_interface(nir_shader *nir, struct air_shader_info *info)
{
   struct air_io_slot slots[AIR_IO_SLOTS];

   if (nir->info.stage == MESA_SHADER_VERTEX) {
      air_gather_io(nir, nir_var_shader_in, slots);
      for (unsigned i = VERT_ATTRIB_GENERIC0; i < AIR_IO_SLOTS; i++) {
         if (!slots[i].used || info->num_inputs == AIR_MAX_IO)
            continue;
         struct air_io *io = &info->inputs[info->num_inputs++];
         io->location = i - VERT_ATTRIB_GENERIC0;
         io->index = io->location;
         io->components = slots[i].components;
         io->base_type = slots[i].base_type;
         io->data_type =
            (slots[i].base_type == nir_type_float  ? 3
             : slots[i].base_type == nir_type_int ? 29
                                                  : 33) +
            slots[i].components - 1;
         snprintf(io->name, sizeof(io->name), "%s",
                  slots[i].name ? slots[i].name : "");
      }
      info->writes_point_size =
         nir->info.outputs_written & VARYING_BIT_PSIZ;
   } else if (nir->info.stage == MESA_SHADER_FRAGMENT) {
      air_gather_io(nir, nir_var_shader_out, slots);
      for (unsigned i = FRAG_RESULT_DATA0; i <= FRAG_RESULT_DATA7; i++) {
         if (!slots[i].used)
            continue;
         struct air_io *io = &info->outputs[info->num_outputs++];
         io->location = i - FRAG_RESULT_DATA0;
         io->index = io->location;
         io->components = slots[i].components;
         io->base_type = slots[i].base_type;
         snprintf(io->name, sizeof(io->name), "%s",
                  slots[i].name ? slots[i].name : "");
      }
      info->writes_depth = slots[FRAG_RESULT_DEPTH].used;
      info->uses_discard = nir->info.fs.uses_discard;
   } else if (nir->info.stage == MESA_SHADER_COMPUTE) {
      for (unsigned i = 0; i < 3; i++)
         info->local_size[i] = nir->info.workgroup_size[i];
   }
}

bool
air_lower_nir(nir_shader *nir, const struct air_options *options,
              struct air_shader_info *info, char **error)
{
   struct lower_state state = {.info = info};

   memset(info, 0, sizeof(*info));
   info->stage = nir->info.stage;
   snprintf(info->function, sizeof(info->function), "%s",
            options->function ? options->function : "main0");
   *error = NULL;

   if (nir->info.stage != MESA_SHADER_VERTEX &&
       nir->info.stage != MESA_SHADER_FRAGMENT) {
      *error = strdup("a stage that is neither vertex nor fragment");
      return false;
   }

   NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries,
            nir_shader_get_entrypoint(nir), nir_var_shader_out);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_lower_system_values);

   const nir_lower_tex_options tex_options = {
      .lower_txp = ~0,
      .lower_invalid_implicit_lod = true,
   };
   NIR_PASS(_, nir, nir_lower_tex, &tex_options);

   optimize(nir);

   NIR_PASS(_, nir, nir_remove_dead_variables,
            nir_var_shader_in | nir_var_shader_out | nir_var_system_value |
               nir_var_function_temp,
            NULL);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   gather_interface(nir, info);

   /* Bindings: find them, give each a slot, and put its entry's number
    * where the instructions name a descriptor. */
   nir_shader_tex_pass(nir, gather_tex, nir_metadata_all, &state);
   nir_shader_intrinsics_pass(nir, gather_intrinsic, nir_metadata_all, &state);
   if (!state.error)
      assign_slots(&state, options);
   if (state.error) {
      *error = state.error;
      return false;
   }
   NIR_PASS(_, nir, nir_shader_tex_pass, lower_tex, nir_metadata_control_flow,
            &state);
   NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_intrinsic,
            nir_metadata_control_flow, &state);

   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_ubo | nir_var_mem_ssbo,
            nir_address_format_32bit_index_offset);
   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            type_size_vec4, (nir_lower_io_options)0);

   optimize(nir);
   NIR_PASS(_, nir, nir_opt_dce);

   return true;
}

/*
 * What the caller has to bind, as JSON.
 */

static const char *
base_type_name(nir_alu_type type)
{
   return type == nir_type_float ? "float"
          : type == nir_type_int ? "int"
                                 : "uint";
}

char *
air_shader_info_json(const struct air_shader_info *info)
{
   static const char *kinds[] = {"buffer", "texture", "sampler"};
   char *out = NULL;
   size_t size = 0;
   FILE *f = open_memstream(&out, &size);

   fprintf(f, "{\n \"stage\": \"%s\",\n \"function\": \"%s\",\n",
           info->stage == MESA_SHADER_VERTEX     ? "vertex"
           : info->stage == MESA_SHADER_FRAGMENT ? "fragment"
                                                 : "kernel",
           info->function);
   fprintf(f, " \"bindings\": [");
   for (unsigned i = 0; i < info->num_bindings; i++) {
      const struct air_binding *b = &info->bindings[i];
      fprintf(f,
              "%s\n  {\"kind\": \"%s\", \"set\": %u, \"binding\": %u, "
              "\"slot\": %u, \"name\": \"%s\", \"type\": \"%s\"",
              i ? "," : "", kinds[b->kind], b->set, b->binding, b->slot,
              b->name, b->type_name);
      if (b->kind == AIR_BINDING_BUFFER)
         fprintf(f, ", \"size\": %u, \"written\": %s", b->size,
                 b->written ? "true" : "false");
      fprintf(f, "}");
   }
   fprintf(f, "%s],\n", info->num_bindings ? "\n " : "");

   const struct {
      const char *name;
      const char *index;
      const struct air_io *io;
      unsigned count;
   } lists[] = {
      {"vertex_inputs", "attribute", info->inputs, info->num_inputs},
      {"render_targets", "attachment", info->outputs, info->num_outputs},
   };
   for (unsigned l = 0; l < ARRAY_SIZE(lists); l++) {
      fprintf(f, " \"%s\": [", lists[l].name);
      for (unsigned i = 0; i < lists[l].count; i++) {
         const struct air_io *io = &lists[l].io[i];
         fprintf(f,
                 "%s\n  {\"location\": %u, \"%s\": %u, \"type\": \"%s\", "
                 "\"components\": %u, \"name\": \"%s\"}",
                 i ? "," : "", io->location, lists[l].index, io->index,
                 base_type_name(io->base_type), io->components, io->name);
      }
      fprintf(f, "%s],\n", lists[l].count ? "\n " : "");
   }
   fprintf(f, " \"writes_depth\": %s,\n \"writes_point_size\": %s,\n"
              " \"uses_discard\": %s\n}\n",
           info->writes_depth ? "true" : "false",
           info->writes_point_size ? "true" : "false",
           info->uses_discard ? "true" : "false");
   fclose(f);
   return out;
}
