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
#include "util/memstream.h"
#include "util/u_string.h"

const nir_shader_compiler_options air_nir_options = {
   .lower_fdph = true,
   /* SPIR-V's Fma is NIR's ffma_weak: kept, and written as air.fma, which
    * is what Apple's compiler writes for Metal's fma(). */
   .float_mul_add16 = nir_float_muladd_support_has_ffma | nir_float_muladd_support_keep_weak_ffma,
   .float_mul_add32 = nir_float_muladd_support_has_ffma | nir_float_muladd_support_keep_weak_ffma,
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
         if (mode == nir_var_shader_out &&
             nir->info.stage == MESA_SHADER_FRAGMENT && var->data.index)
            location += AIR_DUAL_SOURCE;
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
   /* A storage buffer's length is asked for. */
   bool wants_sizes;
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
   b->count = 1;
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

/* Lists a block's members, structs and arrays of structs taken apart. */
static void
add_members(struct air_binding *binding, const struct glsl_type *type,
            unsigned offset)
{
   if (binding->num_members == AIR_MAX_MEMBERS)
      return;

   if (glsl_type_is_struct_or_ifc(type)) {
      for (unsigned i = 0; i < glsl_get_length(type); i++) {
         int at = glsl_get_struct_field_offset(type, i);
         if (at >= 0)
            add_members(binding, glsl_get_struct_field(type, i), offset + at);
      }
      return;
   }

   const struct glsl_type *element = glsl_without_array(type);
   if (glsl_type_is_array(type) &&
       (glsl_type_is_struct_or_ifc(element) ||
        glsl_type_is_array(glsl_get_array_element(type)))) {
      unsigned stride = glsl_get_explicit_stride(type);
      unsigned count = glsl_get_length(type);
      for (unsigned i = 0; i < MIN2(MAX2(count, 1), 4); i++)
         add_members(binding, glsl_get_array_element(type),
                     offset + i * stride);
      return;
   }
   if (!glsl_type_is_vector_or_scalar(element) && !glsl_type_is_matrix(element))
      return;

   struct air_member *member = &binding->members[binding->num_members++];
   member->offset = offset;
   member->base_type = base_type_of(element);
   member->bit_size = glsl_get_bit_size(element);
   member->columns = glsl_get_matrix_columns(element);
   member->rows = glsl_get_vector_elements(element);
   member->matrix_stride =
      glsl_type_is_matrix(element) ? glsl_get_explicit_stride(element) : 0;
   if (glsl_type_is_matrix(element) && !member->matrix_stride)
      member->matrix_stride = member->rows == 3 ? 16 : 4 * member->rows;
   if (glsl_type_is_array(type)) {
      /* An array with no length is as long as the buffer bound. */
      member->count = MAX2(glsl_get_length(type), 1);
      member->stride = glsl_get_explicit_stride(type);
   }
}

static void
texture_type_name(char *out, size_t size, const struct glsl_type *type,
                  bool shadow, const char *access)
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
   case GLSL_TYPE_UINT64:
      result = "ulong";
      break;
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
            result, access ? access : multisample ? "read" : "sample");
}

/* The variable behind a deref of a texture or a sampler: the variable
 * itself, or one element of an array of them. */
static nir_variable *
tex_variable(struct lower_state *state, nir_def *def, nir_src **index)
{
   nir_deref_instr *deref = nir_def_as_deref(def);
   if (index)
      *index = NULL;
   if (deref->deref_type == nir_deref_type_array) {
      nir_deref_instr *parent = nir_deref_instr_parent(deref);
      if (parent->deref_type == nir_deref_type_var &&
          glsl_type_is_array(parent->var->type) &&
          !glsl_type_is_array(glsl_get_array_element(parent->var->type)) &&
          glsl_get_length(parent->var->type) > 0) {
         if (index)
            *index = &deref->arr.index;
         return parent->var;
      }
   }
   if (deref->deref_type != nir_deref_type_var) {
      fail(state, "an array of textures or samplers that is not a plain one");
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
      nir_variable *var =
         tex_variable(state, tex->src[texture].src.ssa, NULL);
      if (!var)
         return false;
      struct air_binding *binding =
         add_binding(state, AIR_BINDING_TEXTURE, var->data.descriptor_set,
                     var->data.binding);
      if (!binding)
         return false;
      const struct glsl_type *type = glsl_without_array(var->type);
      if (glsl_type_is_array(var->type))
         binding->count = glsl_get_length(var->type);
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS ||
          tex->sampler_dim == GLSL_SAMPLER_DIM_SUBPASS_MS)
         fail(state, "an input attachment");
      if (tex->sampler_dim == GLSL_SAMPLER_DIM_BUF)
         fail(state, "a texel buffer");
      /* A texture read with a comparison is a depth texture in Metal, for
       * every read of it. */
      bool shadow = tex->is_shadow ||
                    (glsl_type_is_sampler(type) &&
                     glsl_sampler_type_is_shadow(type)) ||
                    !strncmp(binding->type_name, "depth", 5);
      texture_type_name(binding->type_name, sizeof(binding->type_name), type,
                        shadow, NULL);
      snprintf(binding->name, sizeof(binding->name), "%s",
               var->name ? var->name : "texture");
   }
   if (sampler >= 0) {
      nir_variable *var =
         tex_variable(state, tex->src[sampler].src.ssa, NULL);
      if (!var)
         return false;
      struct air_binding *binding =
         add_binding(state, AIR_BINDING_SAMPLER, var->data.descriptor_set,
                     var->data.binding);
      if (!binding)
         return false;
      if (glsl_type_is_array(var->type))
         binding->count = glsl_get_length(var->type);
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
      if (nir_intrinsic_desc_type(intr) == nir_descriptor_type_acceleration_structure) {
         entry->acceleration_structure = true;
         snprintf(entry->type_name, sizeof(entry->type_name), "acceleration_structure<instancing>");
         snprintf(entry->name, sizeof(entry->name), "scene%u", binding);
         return false;
      }
      entry->written =
         nir_intrinsic_desc_type(intr) == nir_descriptor_type_storage_buffer;
      nir_variable *var = find_block(b->shader, set, binding);
      if (var) {
         const struct glsl_type *type = glsl_without_array(var->type);
         entry->size = glsl_get_explicit_size(type, false);
         if (!entry->num_members)
            add_members(entry, type, 0);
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
   case nir_intrinsic_image_deref_levels:
   case nir_intrinsic_image_deref_atomic:
   case nir_intrinsic_image_deref_atomic_swap: {
      /* A storage image is a texture that is read or written in place,
       * with no sampler. */
      nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
      if (deref->deref_type != nir_deref_type_var) {
         fail(state, "an array of storage images");
         return false;
      }
      nir_variable *var = deref->var;
      struct air_binding *entry =
         add_binding(state, AIR_BINDING_TEXTURE, var->data.descriptor_set,
                     var->data.binding);
      if (!entry)
         return false;
      const char *access = var->data.access & ACCESS_NON_WRITEABLE
                              ? "read"
                              : var->data.access & ACCESS_NON_READABLE
                                   ? "write"
                                   : "read_write";
      texture_type_name(entry->type_name, sizeof(entry->type_name), var->type,
                        false, access);
      snprintf(entry->name, sizeof(entry->name), "%s",
               var->name ? var->name : "image");
      return false;
   }
   case nir_intrinsic_image_deref_samples:
      fail(state, "the samples of a storage image");
      return false;
   case nir_intrinsic_get_ssbo_size:
   case nir_intrinsic_deref_buffer_array_length:
      state->wants_sizes = true;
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
   if (x->push_constants != y->push_constants)
      return x->push_constants ? 1 : -1;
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
      if (b->buffer_sizes) {
         b->slot = AIR_BUFFER_SIZES_SLOT;
         taken[b->kind][b->slot / 64] |= BITFIELD64_BIT(b->slot % 64);
         continue;
      }
      for (unsigned j = 0; j < options->num_slots; j++) {
         const struct air_slot *s = &options->slots[j];
         if (s->kind == b->kind && s->set == b->set &&
             s->binding == b->binding && !b->push_constants &&
             s->slot + b->count <= 128) {
            b->slot = s->slot;
            for (unsigned k = s->slot; k < s->slot + b->count; k++)
               taken[b->kind][k / 64] |= BITFIELD64_BIT(k % 64);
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
      for (; slot + b->count <= limit; slot++) {
         bool is_free = true;
         for (unsigned k = slot; k < slot + b->count; k++)
            is_free &= !(taken[b->kind][k / 64] & BITFIELD64_BIT(k % 64));
         if (is_free)
            break;
      }
      if (slot + b->count > limit) {
         fail(state, "more bindings of a kind than Metal has slots");
         return;
      }
      b->slot = slot;
      for (unsigned k = slot; k < slot + b->count; k++)
         taken[b->kind][k / 64] |= BITFIELD64_BIT(k % 64);
   }
}

static bool
lower_tex(nir_builder *b, nir_tex_instr *tex, void *data)
{
   struct lower_state *state = data;
   int texture = nir_tex_instr_src_index(tex, nir_tex_src_texture_deref);
   int sampler = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   nir_src *index;

   b->cursor = nir_before_instr(&tex->instr);

   /* An element of an array stays behind as texture_offset or
    * sampler_offset: which of the binding's slots is meant. */
   if (texture >= 0) {
      nir_variable *var =
         tex_variable(state, tex->src[texture].src.ssa, &index);
      nir_def *element = index ? index->ssa : NULL;
      tex->texture_index =
         find_binding(state->info, AIR_BINDING_TEXTURE,
                      var->data.descriptor_set, var->data.binding);
      nir_tex_instr_remove_src(tex, texture);
      if (element)
         nir_tex_instr_add_src(tex, nir_tex_src_texture_offset, element);
   }
   sampler = nir_tex_instr_src_index(tex, nir_tex_src_sampler_deref);
   if (sampler >= 0) {
      nir_variable *var =
         tex_variable(state, tex->src[sampler].src.ssa, &index);
      nir_def *element = index ? index->ssa : NULL;
      tex->sampler_index =
         find_binding(state->info, AIR_BINDING_SAMPLER,
                      var->data.descriptor_set, var->data.binding);
      nir_tex_instr_remove_src(tex, sampler);
      if (element)
         nir_tex_instr_add_src(tex, nir_tex_src_sampler_offset, element);
   }
   return texture >= 0 || sampler >= 0;
}

static bool
lower_intrinsic(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct lower_state *state = data;

   if (intr->intrinsic == nir_intrinsic_image_deref_load ||
       intr->intrinsic == nir_intrinsic_image_deref_store ||
       intr->intrinsic == nir_intrinsic_image_deref_size ||
       intr->intrinsic == nir_intrinsic_image_deref_levels ||
       intr->intrinsic == nir_intrinsic_image_deref_atomic ||
       intr->intrinsic == nir_intrinsic_image_deref_atomic_swap) {
      nir_variable *var = nir_src_as_deref(intr->src[0])->var;
      int entry = find_binding(state->info, AIR_BINDING_TEXTURE,
                               var->data.descriptor_set, var->data.binding);
      b->cursor = nir_before_instr(&intr->instr);
      nir_rewrite_image_intrinsic(intr, nir_imm_int(b, entry),
                                  nir_image_intrinsic_type_default);
      return true;
   }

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
   if (state->info->bindings[entry].acceleration_structure)
      nir_def_replace(&intr->def, nir_load_buffer_ptr_kk(b, 1, 64,
                               .binding = state->info->bindings[entry].slot));
   else
      nir_def_replace(&intr->def, nir_imm_ivec2(b, entry, 0));
   return true;
}

/* A storage buffer's length, get_ssbo_size, which nir_lower_explicit_io
 * makes of SPIR-V's OpArrayLength: the buffer's entry is the first word
 * of its address, which the descriptor's lowering made an immediate, and
 * its length is word SLOT of the buffer of lengths. */
static bool
lower_buffer_length(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   struct lower_state *state = data;
   if (intr->intrinsic != nir_intrinsic_get_ssbo_size)
      return false;
   int sizes = -1;
   for (unsigned i = 0; i < state->info->num_bindings; i++) {
      if (state->info->bindings[i].buffer_sizes)
         sizes = i;
   }
   nir_scalar address = nir_scalar_resolved(intr->src[0].ssa, 0);
   if (sizes < 0 || !nir_scalar_is_const(address)) {
      fail(state, "a length of a storage buffer chosen by a variable");
      return false;
   }
   unsigned slot = state->info->bindings[nir_scalar_as_uint(address)].slot;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *length =
      nir_load_ubo(b, 1, 32, nir_imm_int(b, sizes), nir_imm_int(b, 4 * slot),
                   .align_mul = 4, .align_offset = 0, .range_base = 0,
                   .range = ~0);
   nir_def_replace(&intr->def, length);
   return true;
}

static unsigned
type_size_vec4(const struct glsl_type *type, bool bindless)
{
   return glsl_count_attribute_slots(type, false);
}

/*
 * GLSL's packing of floats as normalized integers, packUnorm4x8 and its kin,
 * both ways, made of shifts, masks and conversions, as NIR's algebraic rules
 * make them for a driver that sets lower_pack_unorm_4x8 and its kin. It is
 * done here and not by those options, as a driver's options are its own:
 * KosmicKrisp's are nir_to_msl's, whose Metal source has these functions,
 * and the translator writes none of them. ANGLE's shaders use them.
 */
static bool
lower_norm_packing(nir_builder *b, nir_alu_instr *alu, void *data)
{
   unsigned bits;
   bool is_signed, pack;
   switch (alu->op) {
   case nir_op_pack_unorm_4x8: pack = true, is_signed = false, bits = 8; break;
   case nir_op_pack_snorm_4x8: pack = true, is_signed = true, bits = 8; break;
   case nir_op_pack_unorm_2x16: pack = true, is_signed = false, bits = 16; break;
   case nir_op_pack_snorm_2x16: pack = true, is_signed = true, bits = 16; break;
   case nir_op_unpack_unorm_4x8: pack = false, is_signed = false, bits = 8; break;
   case nir_op_unpack_snorm_4x8: pack = false, is_signed = true, bits = 8; break;
   case nir_op_unpack_unorm_2x16: pack = false, is_signed = false, bits = 16; break;
   case nir_op_unpack_snorm_2x16: pack = false, is_signed = true, bits = 16; break;
   default:
      return false;
   }
   const unsigned n = 32 / bits;
   const uint32_t mask = (1u << bits) - 1;
   /* 255, 127, 65535 or 32767 */
   const float scale = (float)((1u << (bits - is_signed)) - 1);

   b->cursor = nir_before_instr(&alu->instr);
   nir_def *src = nir_ssa_for_alu_src(b, alu, 0);
   nir_def *result;
   if (pack) {
      nir_def *v = is_signed ? nir_fmin(b, nir_fmax(b, src, nir_imm_float(b, -1.0f)),
                                        nir_imm_float(b, 1.0f))
                             : nir_fsat(b, src);
      v = nir_fround_even(b, nir_fmul_imm(b, v, scale));
      v = is_signed ? nir_f2i32(b, v) : nir_f2u32(b, v);
      result = nir_imm_int(b, 0);
      for (unsigned i = 0; i < n; i++) {
         nir_def *c = nir_iand_imm(b, nir_channel(b, v, i), mask);
         result = nir_ior(b, result, nir_ishl_imm(b, c, i * bits));
      }
   } else {
      nir_def *c[4];
      for (unsigned i = 0; i < n; i++) {
         c[i] = is_signed
                   ? nir_ishr_imm(b, nir_ishl_imm(b, src, 32 - bits * (i + 1)),
                                  32 - bits)
                   : nir_iand_imm(b, nir_ushr_imm(b, src, i * bits), mask);
      }
      nir_def *v = nir_vec(b, c, n);
      v = is_signed ? nir_i2f32(b, v) : nir_u2f32(b, v);
      result = nir_fdiv(b, v, nir_imm_float(b, scale));
      if (is_signed)
         result = nir_fmin(b, nir_fmax(b, result, nir_imm_float(b, -1.0f)),
                           nir_imm_float(b, 1.0f));
   }
   nir_def_replace(&alu->def, result);
   return true;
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
      NIR_PASS(progress, nir, nir_opt_if, 0);
      NIR_PASS(progress, nir, nir_opt_loop);
      NIR_PASS(progress, nir, nir_lower_pack);
      NIR_PASS(progress, nir, nir_shader_alu_pass, lower_norm_packing,
               nir_metadata_control_flow, NULL);
   } while (progress);
}

/*
 * A float's test for NaN or infinity as a test of its bits. Metal's compiler
 * takes a module with fast math, and a value made by an operation with
 * fast-math flags is one it may take as never NaN or infinite: then x != x
 * and |x| == inf are false before the shader runs, even where NIR asks for
 * them to be kept. Apple's public compiler writes isnan and isinf as tests
 * of the bits, (bits & ~sign) > exponent and == exponent, and so does this,
 * for each form NIR leaves the tests in: a != a, a == a, |a| == inf,
 * |a| != inf and |a| < inf.
 */
static bool
is_self_compare(nir_alu_instr *alu)
{
   return nir_alu_srcs_equal(alu, alu, 0, 1);
}

/* Whether source `i` is |a| and the other one infinity; *a is then a. */
static bool
is_abs_against_inf(nir_alu_instr *alu, unsigned i, nir_scalar *a)
{
   nir_scalar abs = nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), i);
   nir_scalar other =
      nir_scalar_chase_alu_src(nir_get_scalar(&alu->def, 0), 1 - i);
   if (!nir_scalar_is_alu(abs) || nir_scalar_alu_op(abs) != nir_op_fabs ||
       !nir_scalar_is_const(other))
      return false;
   if (nir_scalar_as_float(other) != INFINITY)
      return false;
   *a = nir_scalar_chase_alu_src(abs, 0);
   return true;
}

static bool
lower_float_class(nir_builder *b, nir_alu_instr *alu, void *data)
{
   if (alu->def.num_components != 1)
      return false;
   unsigned bits = nir_src_bit_size(alu->src[0].src);
   if (bits != 16 && bits != 32)
      return false;
   uint32_t magnitude = bits == 16 ? 0x7fff : 0x7fffffff;
   uint32_t exponent = bits == 16 ? 0x7c00 : 0x7f800000;
   b->cursor = nir_before_instr(&alu->instr);

   nir_def *top = nir_imm_intN_t(b, exponent, bits);
   nir_scalar a;
   nir_def *test = NULL;
   if ((alu->op == nir_op_fneu || alu->op == nir_op_feq) &&
       is_self_compare(alu)) {
      nir_def *m = nir_iand_imm(b, nir_mov_alu(b, alu->src[0], 1), magnitude);
      /* NaN: more than the exponent's bits all set. */
      test = alu->op == nir_op_fneu ? nir_ult(b, top, m) : nir_uge(b, top, m);
   } else if ((alu->op == nir_op_fneu || alu->op == nir_op_feq ||
               alu->op == nir_op_flt) &&
              is_abs_against_inf(alu, 0, &a)) {
      nir_def *m = nir_iand_imm(b, nir_mov_scalar(b, a), magnitude);
      test = alu->op == nir_op_feq    ? nir_ieq(b, m, top)
             : alu->op == nir_op_fneu ? nir_ine(b, m, top)
                                      : nir_ult(b, m, top);
   } else if ((alu->op == nir_op_fneu || alu->op == nir_op_feq) &&
              is_abs_against_inf(alu, 1, &a)) {
      nir_def *m = nir_iand_imm(b, nir_mov_scalar(b, a), magnitude);
      test = alu->op == nir_op_feq ? nir_ieq(b, m, top) : nir_ine(b, m, top);
   }
   if (!test)
      return false;
   nir_def_replace(&alu->def, test);
   return true;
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
      info->reads_vertex_id =
         BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_VERTEX_ID) ||
         BITSET_TEST(nir->info.system_values_read,
                     SYSTEM_VALUE_VERTEX_ID_ZERO_BASE);
      info->reads_instance_id =
         BITSET_TEST(nir->info.system_values_read, SYSTEM_VALUE_INSTANCE_ID) ||
         BITSET_TEST(nir->info.system_values_read,
                     SYSTEM_VALUE_INSTANCE_INDEX);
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
   } else if (mesa_shader_stage_uses_workgroup(nir->info.stage)) {
      for (unsigned i = 0; i < 3; i++)
         info->local_size[i] = nir->info.workgroup_size[i];
   }
}

/* Which subgroup operations Metal has as one call of its own: a reduction or
 * a scan of 32 bits over the whole SIMD-group, of the operations below.
 * The rest NIR lowers to shuffles. */
static bool
lower_subgroups_filter(const nir_intrinsic_instr *intr, const void *data)
{
   bool scan = intr->intrinsic == nir_intrinsic_inclusive_scan ||
               intr->intrinsic == nir_intrinsic_exclusive_scan;
   if (intr->intrinsic != nir_intrinsic_reduce && !scan)
      return true;
   if (intr->def.bit_size != 32)
      return true;
   if (intr->intrinsic == nir_intrinsic_reduce &&
       nir_intrinsic_cluster_size(intr) != 0 &&
       nir_intrinsic_cluster_size(intr) < 32)
      return true;

   switch (nir_intrinsic_reduction_op(intr)) {
   case nir_op_iadd:
   case nir_op_fadd:
   case nir_op_imul:
   case nir_op_fmul:
      return false;
   case nir_op_imin:
   case nir_op_umin:
   case nir_op_fmin:
   case nir_op_imax:
   case nir_op_umax:
   case nir_op_fmax:
   case nir_op_iand:
   case nir_op_ior:
   case nir_op_ixor:
      return scan;
   default:
      return true;
   }
}

/* Subgroups are Metal's SIMD-groups, 32 threads on Apple's GPUs, as
 * KosmicKrisp's msl_nir_lower_subgroups has them: a ballot is the 32 bits
 * of one word, and what Metal has no call for is made of shuffles. */
static const nir_lower_subgroups_options subgroups_options = {
   .filter = lower_subgroups_filter,
   .subgroup_size = 32,
   .ballot_bit_size = 32,
   .ballot_components = 1,
   .lower_to_scalar = true,
   .lower_vote_ieq = true,
   .lower_vote_feq = true,
   .lower_vote_bool_eq = true,
   .lower_subgroup_masks = true,
   .lower_relative_shuffle = true,
   .lower_shuffle_to_32bit = true,
   .lower_quad = true,
   .lower_rotate_to_shuffle = true,
   .lower_rotate_clustered_to_shuffle = true,
   .lower_inverse_ballot = true,
   .lower_reduce = true,
   .lower_boolean_reduce = true,
   .lower_boolean_shuffle = true,
};

static bool
has_function_temp_vars(nir_shader *nir)
{
   nir_foreach_function_impl(impl, nir) {
      if (!exec_list_is_empty(&impl->locals))
         return true;
   }
   return false;
}

static bool
uses_scratch(nir_shader *nir)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (op == nir_intrinsic_load_scratch ||
             op == nir_intrinsic_store_scratch)
            return true;
      }
   }
   return false;
}

/* How wide the derefs of the function's own memory are: 64 bits in an
 * OpenCL C kernel, 32 in Vulkan's shaders. */
static unsigned
function_temp_deref_bits(nir_shader *nir)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_deref)
            continue;
         nir_deref_instr *deref = nir_instr_as_deref(instr);
         if (deref->modes & nir_var_function_temp)
            return deref->def.bit_size;
      }
   }
   return 32;
}

/*
 * What a Vulkan driver lowers before its back end and airc has no driver
 * for: a subpass input, read as a texture at the fragment's place, which
 * is what SPIRV-Cross makes of one for a Mac (a texture2d read at
 * gl_FragCoord.xy); and the view's index, 0 where there is no multiview.
 * KosmicKrisp lowers both itself, so in the guest none is left.
 */
static bool
is_subpass(const struct glsl_type *type)
{
   type = glsl_without_array(type);
   return glsl_type_is_image(type) &&
          glsl_get_sampler_dim(type) == GLSL_SAMPLER_DIM_SUBPASS;
}

static bool
lower_driver_intrinsic(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   b->cursor = nir_before_instr(&intr->instr);
   if (intr->intrinsic == nir_intrinsic_load_view_index) {
      nir_def_replace(&intr->def, nir_imm_int(b, 0));
      return true;
   }
   if (intr->intrinsic != nir_intrinsic_image_deref_load)
      return false;
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (nir_intrinsic_image_dim(intr) != GLSL_SAMPLER_DIM_SUBPASS)
      return false;
   nir_def *place = nir_f2i32(b, nir_trim_vector(b, nir_load_frag_coord(b), 2));
   nir_def *coord = nir_iadd(b, place, nir_trim_vector(b, intr->src[1].ssa, 2));
   nir_tex_instr *tex = nir_tex_instr_create(b->shader, 3);
   tex->op = nir_texop_txf;
   tex->sampler_dim = GLSL_SAMPLER_DIM_2D;
   tex->dest_type = nir_intrinsic_dest_type(intr);
   tex->coord_components = 2;
   tex->src[0] = nir_tex_src_for_ssa(nir_tex_src_texture_deref, &deref->def);
   tex->src[1] = nir_tex_src_for_ssa(nir_tex_src_coord, coord);
   tex->src[2] = nir_tex_src_for_ssa(nir_tex_src_lod, nir_imm_int(b, 0));
   nir_def_init(&tex->instr, &tex->def, 4, 32);
   nir_builder_instr_insert(b, &tex->instr);
   nir_def_replace(&intr->def,
                   nir_trim_vector(b, &tex->def, intr->def.num_components));
   return true;
}

static bool
lower_driver_things(nir_shader *nir)
{
   bool progress = nir_shader_intrinsics_pass(nir, lower_driver_intrinsic,
                                              nir_metadata_control_flow, NULL);
   bool retyped = false;
   nir_foreach_variable_with_modes(var, nir, nir_var_image) {
      if (!is_subpass(var->type))
         continue;
      const struct glsl_type *texture = glsl_texture_type(
         GLSL_SAMPLER_DIM_2D, false,
         glsl_get_sampler_result_type(glsl_without_array(var->type)));
      var->type = glsl_type_wrap_in_arrays(texture, var->type);
      var->data.mode = nir_var_uniform;
      retyped = true;
   }
   if (retyped) {
      nir_fixup_deref_modes(nir);
      nir_fixup_deref_types(nir);
   }
   return progress || retyped;
}

static bool
lower_io_stores_to_return_block(nir_shader *nir)
{
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);
   nir_block *last = nir_impl_last_block(impl);

   struct {
      unsigned loc;
      unsigned dual;
      unsigned bit_size;
      nir_alu_type src_type;
      unsigned base;
      nir_io_semantics sem;
      bool outside_last;
      bool skip;
      nir_variable *var;
      unsigned mask;
   } slots[64] = {0};
   unsigned num_slots = 0;

   nir_foreach_block(block, impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output ||
             !nir_src_is_const(intr->src[1]))
            continue;

         nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
         unsigned loc = sem.location + nir_src_as_uint(intr->src[1]);
         unsigned dual = (nir->info.stage == MESA_SHADER_FRAGMENT)
                            ? sem.dual_source_blend_index
                            : 0;

         int idx = -1;
         for (unsigned i = 0; i < num_slots; i++) {
            if (slots[i].loc == loc && slots[i].dual == dual) {
               idx = (int)i;
               break;
            }
         }
         if (idx < 0) {
            if (num_slots >= ARRAY_SIZE(slots))
               continue;
            idx = (int)num_slots++;
            slots[idx].loc = loc;
            slots[idx].dual = dual;
            slots[idx].bit_size = intr->src[0].ssa->bit_size;
            slots[idx].src_type = nir_intrinsic_src_type(intr);
            slots[idx].base = nir_intrinsic_base(intr);
            slots[idx].sem = sem;
            slots[idx].sem.location = loc;
            slots[idx].sem.num_slots = 1;
         }

         unsigned bit_size = intr->src[0].ssa->bit_size;
         if ((bit_size != 16 && bit_size != 32) ||
             slots[idx].bit_size != bit_size)
            slots[idx].skip = true;
         if (block != last)
            slots[idx].outside_last = true;
      }
   }

   bool any = false;
   for (unsigned i = 0; i < num_slots; i++) {
      if (slots[i].outside_last && !slots[i].skip) {
         enum glsl_base_type base_type =
            slots[i].bit_size == 16 ? GLSL_TYPE_UINT16 : GLSL_TYPE_UINT;
         slots[i].var = nir_local_variable_create(
            impl, glsl_vector_type(base_type, 4), "air_out_tmp");
         any = true;
      }
   }
   if (!any)
      return false;

   nir_foreach_block(block, impl) {
      nir_foreach_instr_safe(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic != nir_intrinsic_store_output ||
             !nir_src_is_const(intr->src[1]))
            continue;

         nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
         unsigned loc = sem.location + nir_src_as_uint(intr->src[1]);
         unsigned dual = (nir->info.stage == MESA_SHADER_FRAGMENT)
                            ? sem.dual_source_blend_index
                            : 0;

         int idx = -1;
         for (unsigned i = 0; i < num_slots; i++) {
            if (slots[i].loc == loc && slots[i].dual == dual) {
               idx = (int)i;
               break;
            }
         }
         if (idx < 0 || !slots[idx].var)
            continue;

         unsigned first = nir_intrinsic_component(intr);
         unsigned wmask = nir_intrinsic_write_mask(intr);
         nir_def *src = intr->src[0].ssa;
         nir_builder b = nir_builder_at(nir_before_instr(&intr->instr));

         nir_def *ch[4];
         for (unsigned c = 0; c < 4; c++) {
            if (c >= first && c < first + src->num_components &&
                (wmask & BITFIELD_BIT(c - first))) {
               ch[c] = nir_channel(&b, src, c - first);
            } else {
               ch[c] = nir_undef(&b, 1, slots[idx].bit_size);
            }
         }

         unsigned shifted = (wmask << first) & 0xfu;
         if (shifted) {
            nir_store_var(&b, slots[idx].var, nir_vec(&b, ch, 4), shifted);
            slots[idx].mask |= shifted;
         }
         nir_instr_remove(&intr->instr);
      }
   }

   nir_builder b = nir_builder_at(nir_after_block_before_jump(last));
   for (unsigned i = 0; i < num_slots; i++) {
      if (!slots[i].var || !slots[i].mask)
         continue;
      nir_def *val = nir_load_var(&b, slots[i].var);
      unsigned first = ffs(slots[i].mask) - 1;
      unsigned count = util_last_bit(slots[i].mask) - first;
      nir_def *packed = nir_channels(&b, val, BITFIELD_RANGE(first, count));
      nir_store_output(&b, packed, nir_imm_int(&b, 0),
                       .base = slots[i].base,
                       .component = first,
                       .write_mask = slots[i].mask >> first,
                       .src_type = slots[i].src_type,
                       .io_semantics = slots[i].sem);
   }

   return nir_progress(true, impl, nir_metadata_control_flow);
}

/* Give scalar query variables stable indices before the regular scratch pass
 * lowers derefs. A query is a Metal traversal object, not byte storage. */
static bool
number_query(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (!nir_intrinsic_is_ray_query(intr->intrinsic))
      return false;
   struct lower_state *state = data;
   nir_deref_instr *deref = nir_src_as_deref(intr->src[0]);
   if (!deref || deref->deref_type != nir_deref_type_var ||
       !deref->var->data.ray_query) {
      fail(state, "an indirect ray query variable");
      return false;
   }
   b->cursor = nir_before_instr(&intr->instr);
   nir_src_rewrite(&intr->src[0], nir_imm_int(b, deref->var->index));
   return true;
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
       nir->info.stage != MESA_SHADER_FRAGMENT &&
       nir->info.stage != MESA_SHADER_COMPUTE &&
       nir->info.stage != MESA_SHADER_TASK && nir->info.stage != MESA_SHADER_MESH) {
      *error = strdup("unsupported AIR shader stage");
      return false;
   }
   if (nir->info.stage == MESA_SHADER_MESH &&
       (nir->info.mesh.primitive_type != MESA_PRIM_TRIANGLES ||
        nir->info.mesh.max_vertices_out > 256 ||
        nir->info.mesh.max_primitives_out > 256)) {
      *error = strdup("mesh AIR requires triangles and at most 256 vertices and primitives");
      return false;
   }
   if ((nir->info.stage == MESA_SHADER_MESH || nir->info.stage == MESA_SHADER_TASK) &&
       nir->info.task_payload_size > 16384) {
      *error = strdup("mesh payload exceeds 16 KiB");
      return false;
   }
   /* Derefs that nothing uses go first. A driver that reaches its bindings
    * through memory may have taken the variables out already, as
    * KosmicKrisp's kk_air.c does with an image whose loads and stores are
    * bindless: a dead deref_var of it is left, names a variable the shader
    * no longer has, and fails NIR's validation after the first pass that
    * changes something. */
   NIR_PASS(_, nir, nir_remove_dead_derefs);

   /* NIR whose inputs and outputs are intrinsics already, as a Vulkan
    * driver's lowering leaves it, keeps its io variables only to say what
    * the interface is: nothing reads or writes them. */
   bool io_lowered = nir->info.io_lowered;
   if (!io_lowered && nir->info.stage != MESA_SHADER_MESH)
      NIR_PASS(_, nir, nir_lower_io_vars_to_temporaries,
               nir_shader_get_entrypoint(nir), nir_var_shader_out);
   else if (nir->info.stage != MESA_SHADER_MESH)
      NIR_PASS(_, nir, lower_io_stores_to_return_block);
   NIR_PASS(_, nir, nir_lower_global_vars_to_local);
   nir_foreach_function_temp_variable(var, nir_shader_get_entrypoint(nir)) {
      if (var->data.ray_query) {
         if (!options->ray_query) {
            *error = strdup("ray query disabled");
            return false;
         }
         var->index = info->num_ray_queries++;
      }
   }
   if (info->num_ray_queries) {
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, number_query,
               nir_metadata_control_flow, &state);
      if (state.error) {
         *error = state.error;
         return false;
      }
   }
   NIR_PASS(_, nir, nir_split_var_copies);
   NIR_PASS(_, nir, nir_split_struct_vars, nir_var_function_temp);
   NIR_PASS(_, nir, nir_split_array_vars, nir_var_function_temp);
   NIR_PASS(_, nir, nir_lower_var_copies);
   NIR_PASS(_, nir, nir_lower_continue_constructs);
   NIR_PASS(_, nir, nir_lower_frexp);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);
   NIR_PASS(_, nir, nir_lower_system_values);
   NIR_PASS(_, nir, lower_driver_things);
   if (nir->info.stage == MESA_SHADER_COMPUTE) {
      /* A dispatch starts at 0: no base for a thread's or a group's place. */
      const nir_lower_compute_system_values_options options = {0};
      NIR_PASS(_, nir, nir_lower_compute_system_values, &options);
   }
   NIR_PASS(_, nir, nir_lower_subgroups, &subgroups_options);

   /* A variable that is still in memory is an array indexed by something
    * that is not a constant. Those of more bytes than the caller says go to
    * the function's own memory. Each read and write of the rest becomes a
    * choice among the elements, and then it is a value like the rest. */
   if (options->scratch_threshold)
      NIR_PASS(_, nir, nir_lower_vars_to_scratch, options->scratch_threshold,
               glsl_get_natural_size_align_bytes,
               glsl_get_natural_size_align_bytes);
   NIR_PASS(_, nir, nir_split_array_vars,
            nir_var_function_temp | nir_var_shader_in | nir_var_shader_out);
   NIR_PASS(_, nir, nir_lower_indirect_derefs_to_if_else_trees,
            nir_var_function_temp | nir_var_shader_in | nir_var_shader_out,
            UINT32_MAX);
   NIR_PASS(_, nir, nir_lower_vars_to_ssa);

   const nir_lower_tex_options tex_options = {
      .lower_txp = ~0,
      .lower_invalid_implicit_lod = true,
   };
   NIR_PASS(_, nir, nir_lower_tex, &tex_options);

   optimize(nir);

   NIR_PASS(_, nir, nir_remove_dead_variables,
            (io_lowered ? 0 : nir_var_shader_in | nir_var_shader_out) |
               nir_var_system_value | nir_var_function_temp |
               nir_var_mem_push_const,
            NULL);
   nir_shader_gather_info(nir, nir_shader_get_entrypoint(nir));
   gather_interface(nir, info);

   /* Bindings: find them, give each a slot, and put its entry's number
    * where the instructions name a descriptor. */
   nir_shader_tex_pass(nir, gather_tex, nir_metadata_all, &state);
   nir_shader_intrinsics_pass(nir, gather_intrinsic, nir_metadata_all, &state);
   nir_foreach_variable_with_modes(var, nir, nir_var_mem_push_const) {
      struct air_binding *entry =
         add_binding(&state, AIR_BINDING_BUFFER, UINT32_MAX, UINT32_MAX);
      if (!entry)
         break;
      entry->push_constants = true;
      entry->size = glsl_get_explicit_size(var->type, false);
      add_members(entry, var->type, 0);
      snprintf(entry->type_name, sizeof(entry->type_name), "%s",
               glsl_get_type_name(var->type));
      snprintf(entry->name, sizeof(entry->name), "%s",
               var->name ? var->name : "push_constants");
   }
   if (state.wants_sizes) {
      struct air_binding *entry =
         add_binding(&state, AIR_BINDING_BUFFER, UINT32_MAX, UINT32_MAX - 1);
      if (entry) {
         entry->buffer_sizes = true;
         entry->size = 4 * 31;
         entry->members[0] = (struct air_member){
            .base_type = nir_type_uint, .bit_size = 32, .columns = 1,
            .rows = 1, .count = 31, .stride = 4};
         entry->num_members = 1;
         snprintf(entry->type_name, sizeof(entry->type_name), "uint");
         snprintf(entry->name, sizeof(entry->name), "buffer_sizes");
      }
   }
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
   if (state.wants_sizes) {
      NIR_PASS(_, nir, nir_opt_constant_folding);
      NIR_PASS(_, nir, nir_shader_intrinsics_pass, lower_buffer_length,
               nir_metadata_control_flow, &state);
      if (state.error) {
         *error = state.error;
         return false;
      }
   }
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_push_const,
            nir_address_format_32bit_offset);
   /* Memory a thread group shares: one array of bytes, with offsets.
    * A driver that laid it out already (KosmicKrisp) leaves its variables
    * behind with no deref left; laid out again they would be placed after
    * info.shared_size, and the array would be twice as large as the
    * shader's memory. */
   NIR_PASS(_, nir, nir_remove_dead_variables, nir_var_mem_shared, NULL);
   NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_mem_shared,
            glsl_get_natural_size_align_bytes);
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_shared,
            nir_address_format_32bit_offset);
   /* The function's own memory that is still there, as OpenCL C's casts
    * of a local's address leave it: one array of bytes, scratch, with
    * offsets. The derefs keep their width, 32 or 64 bits. Locations are
    * given again from 0 where nothing is in scratch yet: a size the
    * shader brings along is for no layout of ours. */
   if (has_function_temp_vars(nir)) {
      if (!uses_scratch(nir))
         nir->scratch_size = 0;
      NIR_PASS(_, nir, nir_lower_vars_to_explicit_types, nir_var_function_temp,
               glsl_get_natural_size_align_bytes);
      NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_function_temp,
               function_temp_deref_bits(nir) == 64
                  ? nir_address_format_32bit_offset_as_64bit
                  : nir_address_format_32bit_offset);
   }
   /* Memory that the shader reaches by an address it was handed as a
    * number, Vulkan's buffer device address: load_global and store_global
    * with the address as it is. */
   NIR_PASS(_, nir, nir_lower_explicit_io, nir_var_mem_global,
            nir_address_format_64bit_global);
   NIR_PASS(_, nir, nir_lower_io, nir_var_shader_in | nir_var_shader_out,
            type_size_vec4, (nir_lower_io_options)0);

   optimize(nir);
   NIR_PASS(_, nir, nir_shader_alu_pass, lower_float_class,
            nir_metadata_control_flow, NULL);
   NIR_PASS(_, nir, nir_opt_dce);

   nir_foreach_block(block, nir_shader_get_entrypoint(nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_op op = nir_instr_as_intrinsic(instr)->intrinsic;
         if (op == nir_intrinsic_load_global || op == nir_intrinsic_store_global ||
             op == nir_intrinsic_load_global_constant ||
             op == nir_intrinsic_global_atomic ||
             op == nir_intrinsic_global_atomic_swap)
            info->uses_addresses = true;
      }
   }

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
   struct u_memstream mem;
   if (!u_memstream_open(&mem, &out, &size))
      return NULL;
   FILE *f = u_memstream_get(&mem);

   fprintf(f, "{\n \"stage\": \"%s\",\n \"function\": \"%s\",\n",
           info->stage == MESA_SHADER_VERTEX     ? "vertex"
           : info->stage == MESA_SHADER_TASK ? "object"
           : info->stage == MESA_SHADER_MESH ? "mesh"
           : info->stage == MESA_SHADER_FRAGMENT ? "fragment"
                                                 : "kernel",
           info->function);
   fprintf(f, " \"bindings\": [");
   for (unsigned i = 0; i < info->num_bindings; i++) {
      const struct air_binding *b = &info->bindings[i];
      fprintf(f, "%s\n  {\"kind\": \"%s\", ", i ? "," : "", b->acceleration_structure ? "acceleration_structure" : kinds[b->kind]);
      if (!b->push_constants && !b->buffer_sizes)
         fprintf(f, "\"set\": %u, \"binding\": %u, ", b->set, b->binding);
      fprintf(f, "\"slot\": %u, \"name\": \"%s\", \"type\": \"%s\"", b->slot,
              b->name, b->type_name);
      if (b->count != 1)
         fprintf(f, ", \"count\": %u", b->count);
      if (b->kind == AIR_BINDING_BUFFER && !b->acceleration_structure) {
         fprintf(f, ", \"size\": %u, \"written\": %s%s", b->size,
                 b->written ? "true" : "false",
                 b->push_constants ? ", \"push_constants\": true"
                 : b->buffer_sizes ? ", \"buffer_sizes\": true"
                                   : "");
         fprintf(f, ",\n   \"members\": [");
         for (unsigned m = 0; m < b->num_members; m++) {
            const struct air_member *member = &b->members[m];
            fprintf(f,
                    "%s{\"offset\": %u, \"type\": \"%s\", \"bits\": %u, "
                    "\"columns\": %u, \"rows\": %u, \"matrix_stride\": %u, "
                    "\"count\": %u, \"stride\": %u}",
                    m ? ",\n    " : "", member->offset,
                    member->base_type == nir_type_bool
                       ? "bool"
                       : base_type_name(member->base_type),
                    member->bit_size, member->columns, member->rows,
                    member->matrix_stride, member->count, member->stride);
         }
         fprintf(f, "]");
      }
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
              " \"uses_discard\": %s,\n \"reads_vertex_id\": %s,\n"
              " \"reads_instance_id\": %s,\n \"uses_addresses\": %s\n}\n",
           info->writes_depth ? "true" : "false",
           info->writes_point_size ? "true" : "false",
           info->uses_discard ? "true" : "false",
           info->reads_vertex_id ? "true" : "false",
           info->reads_instance_id ? "true" : "false",
           info->uses_addresses ? "true" : "false");
   u_memstream_close(&mem);
   return out;
}
