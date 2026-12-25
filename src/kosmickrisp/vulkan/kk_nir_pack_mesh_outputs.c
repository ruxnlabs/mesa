/* SPDX-License-Identifier: MIT */

#include "kk_shader.h"
#include "nir_builder.h"

/* Metal counts position towards the 124 distinct mesh scalars on M5.
 * Relieve pressure at link time when a flat vector can be reconstructed
 * exactly from its first word. PrimitiveID is itself a counted varying. */
struct flat_field {
   uint32_t delta[4];
   unsigned width;
   uint8_t bit_size;
   nir_alu_type type;
   bool written, read, reject, pack, non_affine, primitive, interpolated;
   bool explicit_location, linear;
   bool normalize;
   uint8_t reads, common_writes, evaluations;
};

/* Prove y = x + delta modulo 2^32. Cancel shared integer addends, even
 * when their values vary by invocation. Bound work on long SSA chains. */
static bool
word_delta(nir_scalar x, nir_scalar y, uint32_t *delta, unsigned depth)
{
   if (nir_scalar_equal(x, y)) {
      *delta = 0;
      return true;
   }
   if (nir_scalar_is_const(x) && nir_scalar_is_const(y)) {
      *delta = nir_scalar_as_uint(y) - nir_scalar_as_uint(x);
      return true;
   }
   if (!depth)
      return false;
   nir_scalar v[2] = {x, y};
   for (unsigned k = 0; k < 2; ++k) {
      if (!nir_scalar_is_alu(v[k]) || nir_scalar_alu_op(v[k]) != nir_op_iadd)
         continue;
      for (unsigned i = 0; i < 2; ++i) {
         nir_scalar c = nir_scalar_chase_alu_src(v[k], i);
         if (nir_scalar_is_const(c)) {
            v[k] = nir_scalar_chase_alu_src(v[k], 1 - i);
            if (!word_delta(v[0], v[1], delta, depth - 1))
               return false;
            uint32_t offset = nir_scalar_as_uint(c);
            *delta += k ? offset : -offset;
            return true;
         }
      }
   }
   if (!nir_scalar_is_alu(x) || nir_scalar_alu_op(x) != nir_op_iadd ||
       !nir_scalar_is_alu(y) || nir_scalar_alu_op(y) != nir_op_iadd)
      return false;
   for (unsigned i = 0; i < 2; ++i) {
      for (unsigned j = 0; j < 2; ++j) {
         if (nir_scalar_equal(nir_scalar_chase_alu_src(x, i),
                              nir_scalar_chase_alu_src(y, j)))
            return word_delta(nir_scalar_chase_alu_src(x, 1 - i),
                              nir_scalar_chase_alu_src(y, 1 - j), delta, depth - 1);
      }
   }
   return false;
}

static struct flat_field *
get_field(nir_intrinsic_instr *intr, struct flat_field *fields)
{
   if (!nir_intrinsic_has_io_semantics(intr))
      return NULL;
   unsigned loc = nir_intrinsic_io_semantics(intr).location;
   if (loc < VARYING_SLOT_VAR0 || loc > VARYING_SLOT_VAR31)
      return NULL;
   return &fields[loc - VARYING_SLOT_VAR0];
}

static bool
direct_slots(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const bool load = b->shader->info.stage == MESA_SHADER_FRAGMENT;
   if (load ? !nir_is_input_load(intr) :
       intr->intrinsic != nir_intrinsic_store_per_vertex_output &&
       intr->intrinsic != nir_intrinsic_store_per_primitive_output)
      return false;
   nir_io_semantics sem = nir_intrinsic_io_semantics(intr);
   if (sem.location < VARYING_SLOT_VAR0 || sem.location > VARYING_SLOT_VAR31)
      return false;
   nir_src *offset = nir_get_io_offset_src(intr);
   if (nir_src_is_const(*offset) && !nir_src_as_uint(*offset))
      return false;

   /* Earlier deref lowering normally turns these into direct accesses.
    * Resolve remaining offsets before collecting any per-location facts.
    * Evaluate fragment inputs outside divergent branches so derivative
    * and explicit interpolation operations keep their original site. */
   const unsigned base = sem.location;
   const unsigned slots = sem.num_slots;
   if (!slots || slots > VARYING_SLOT_VAR31 + 1 - base) {
      *(bool *)data = false;
      return false;
   }
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *zero = nir_imm_int(b, 0);
   nir_def *value = NULL;
   for (unsigned i = 0; i < slots; ++i) {
      if (nir_src_is_const(*offset) && nir_src_as_uint(*offset) != i)
         continue;
      nir_def *match = nir_src_is_const(*offset) ? NULL :
                       nir_ieq_imm(b, offset->ssa, i);
      if (!load && match)
         nir_push_if(b, match);
      nir_intrinsic_instr *copy =
         nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
      sem.location = base + i;
      sem.num_slots = 1;
      nir_intrinsic_set_io_semantics(copy, sem);
      nir_intrinsic_set_base(copy, nir_intrinsic_base(intr) + i);
      *nir_get_io_offset_src(copy) = nir_src_for_ssa(zero);
      nir_builder_instr_insert(b, &copy->instr);
      if (load)
         value = value ? nir_bcsel(b, match, &copy->def, value) : &copy->def;
      else if (match)
         nir_pop_if(b, NULL);
   }
   if (load) {
      if (!value)
         value = nir_undef(b, intr->num_components, intr->def.bit_size);
      nir_def_replace(&intr->def, value);
   } else {
      nir_instr_remove(&intr->instr);
   }
   return true;
}

static bool
gather_fields(nir_shader *s, struct flat_field *fields, bool *split_pos)
{
   nir_foreach_block(block, nir_shader_get_entrypoint(s)) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (split_pos && s->info.stage == MESA_SHADER_MESH &&
             intr->intrinsic == nir_intrinsic_store_per_vertex_output &&
             nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_POS &&
             (nir_intrinsic_component(intr) ||
              nir_intrinsic_write_mask(intr) != 0xf ||
              intr->num_components != 4)) {
            *split_pos = true;
            continue;
         }
         struct flat_field *f = get_field(intr, fields);
         if (!f)
            continue;

         /* An indirect slot could alias any of the collected fields. */
         nir_src *offset = nir_get_io_offset_src(intr);
         if (!offset || !nir_src_is_const(*offset) || nir_src_as_uint(*offset))
            return false;

         unsigned n = intr->num_components, first = nir_intrinsic_component(intr);
         if (!n || first + n > 4)
            return false;
         /* A narrow load cannot reduce the cost of an unchanged producer. */
         f->normalize |= first || (f->width && f->width != n);
         f->width = MAX2(f->width, first + n);
         if (nir_intrinsic_io_semantics(intr).high_16bits) {
            f->reject = true;
            continue;
         }
         if (s->info.stage == MESA_SHADER_FRAGMENT) {
            bool interpolated = intr->intrinsic == nir_intrinsic_load_interpolated_input;
            f->reads |= BITFIELD_RANGE(first, n);
            if (f->read && f->interpolated != interpolated)
               f->reject = true;
            f->interpolated = interpolated;
            if (interpolated) {
               nir_intrinsic_instr *bary = nir_src_as_intrinsic(intr->src[0]);
               if (!bary) {
                  f->read = true;
                  f->reject = true;
                  continue;
               }
               bool linear = nir_intrinsic_interp_mode(bary) == INTERP_MODE_NOPERSPECTIVE;
               if (f->read && f->linear != linear)
                  f->reject = true;
               f->linear = linear;
               if (bary->intrinsic == nir_intrinsic_load_barycentric_at_offset ||
                   bary->intrinsic == nir_intrinsic_load_barycentric_at_sample)
                  f->explicit_location = true;
               else if (bary->intrinsic == nir_intrinsic_load_barycentric_pixel)
                  f->evaluations |= 1;
               else if (bary->intrinsic == nir_intrinsic_load_barycentric_centroid)
                  f->evaluations |= 2;
               else if (bary->intrinsic == nir_intrinsic_load_barycentric_sample)
                  f->evaluations |= 4;
               else
                  f->reject = true;
            } else if (intr->intrinsic != nir_intrinsic_load_per_primitive_input &&
                       intr->intrinsic != nir_intrinsic_load_input) {
               f->reject = true;
            }
            unsigned bits = intr->def.bit_size;
            if ((bits != 32 && bits != 16) ||
                (f->bit_size && f->bit_size != bits) ||
                f->primitive != (intr->intrinsic == nir_intrinsic_load_per_primitive_input))
               f->reject = true;
            if (!f->bit_size)
               f->bit_size = bits;
            f->read = true;
            continue;
         }

         if (intr->intrinsic != nir_intrinsic_store_per_primitive_output &&
             intr->intrinsic != nir_intrinsic_store_per_vertex_output) {
            f->reject = true;
            continue;
         }
         unsigned bits = intr->src[0].ssa->bit_size;
         if ((bits != 32 && bits != 16) ||
             (f->bit_size && f->bit_size != bits)) {
            f->reject = true;
            continue;
         }
         f->bit_size = bits;
         unsigned written = nir_intrinsic_write_mask(intr) << first;
         f->normalize |= written != BITFIELD_MASK(n);
         f->common_writes = f->written ? (f->common_writes & written) : written;

         /* Every possible writer, including all dynamic vertex and
          * primitive indices, must satisfy the same channel relation. */
         bool primitive = intr->intrinsic == nir_intrinsic_store_per_primitive_output;
         nir_alu_type type = nir_intrinsic_src_type(intr);
         if (f->written && (f->primitive != primitive || f->type != type))
            f->reject = true;
         f->primitive = primitive;
         f->type = type;
         if (bits != 32) {
            f->non_affine = true;
            f->written = true;
            continue;
         }
         nir_def *v = intr->src[0].ssa;
         nir_scalar base = nir_scalar_resolved(v, 0);
         for (unsigned i = 1; i < n; ++i) {
            uint32_t delta;
            if (!word_delta(base, nir_scalar_resolved(v, i), &delta, 8) ||
                (f->written && f->delta[i] != delta)) {
               f->non_affine = true;
               break;
            }
            f->delta[i] = delta;
         }
         f->written = true;
      }
   }
   return true;
}

static bool
drop_unwritten_fs_inputs(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   if (!nir_is_input_load(intr))
      return false;
   const struct flat_field *f = get_field(intr, data);
   if (!f || f->written)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def_replace(&intr->def,
                   nir_imm_zero(b, intr->def.num_components, intr->def.bit_size));
   return true;
}

/* Link the live interval at component zero. This also handles partial
 * stores when every writer defines every component the fragment reads.
 * Never widen a masked store over another writer's live components. */
static bool
normalize_field(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct flat_field *f = get_field(intr, data);
   if (!f || !f->written || f->reject)
      return false;
   /* Mesh outputs have no transform feedback consumer. A mesh-stage
    * output load would have marked this slot ineligible in gather_fields. */
   if (!f->read && b->shader->info.stage == MESA_SHADER_MESH) {
      uint64_t bit = BITFIELD64_BIT(nir_intrinsic_io_semantics(intr).location);
      b->shader->info.outputs_written &= ~bit;
      b->shader->info.per_primitive_outputs &= ~bit;
      nir_instr_remove(&intr->instr);
      return true;
   }
   if (!f->normalize || !f->read || (f->reads & ~f->common_writes))
      return false;
   unsigned first = ffs(f->reads) - 1;
   unsigned n = util_last_bit(f->reads) - first;
   unsigned c = nir_intrinsic_component(intr);
   b->cursor = nir_before_instr(&intr->instr);
   if (b->shader->info.stage == MESA_SHADER_MESH) {
      nir_def *v = nir_channels(b, intr->src[0].ssa, BITFIELD_RANGE(first - c, n));
      nir_src_rewrite(&intr->src[0], v);
      nir_intrinsic_set_component(intr, 0);
      nir_intrinsic_set_write_mask(intr, BITFIELD_MASK(n));
      intr->num_components = n;
   } else {
      nir_intrinsic_instr *load =
         nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
      nir_intrinsic_set_component(load, 0);
      load->num_components = load->def.num_components = n;
      nir_builder_instr_insert(b, &load->instr);
      unsigned mask = BITFIELD_RANGE(c - first, intr->num_components);
      nir_def_replace(&intr->def, nir_channels(b, &load->def, mask));
   }
   return true;
}

/* A draw record has one indexing rate. If split writers also target
 * fields of another rate, assemble those fields in workgroup storage.
 * The epilogue is the sole writer of the complete AIR attributes. */
struct kk_mesh_assembly {
   struct flat_field *fields;
   unsigned counts, base[32], pos_base, max[2];
   uint32_t mask[2];
   bool pos;
   nir_def *global;
};

static nir_def *
channel_address(nir_builder *b, const struct kk_mesh_assembly *a,
                nir_def *offset, unsigned base)
{
   return nir_iadd(b, a->global, nir_u2u64(b, nir_iadd_imm(b, offset, base)));
}

static void
store_channels(nir_builder *b, const struct kk_mesh_assembly *a, nir_def *value,
               nir_def *offset, unsigned base, unsigned align_mul)
{
   if (a->global)
      nir_build_store_global(b, value, channel_address(b, a, offset, base),
                             .align_mul = align_mul);
   else
      nir_store_shared(b, value, offset, .base = base, .align_mul = align_mul);
}

static nir_def *
load_channels(nir_builder *b, const struct kk_mesh_assembly *a, unsigned n,
              unsigned bit_size, nir_def *offset, unsigned base,
              unsigned align_mul)
{
   if (a->global)
      return nir_build_load_global(b, n, bit_size,
                                   channel_address(b, a, offset, base),
                                   .align_mul = align_mul);
   return nir_load_shared(b, n, bit_size, offset, .base = base,
                          .align_mul = align_mul);
}

static bool
stage_channels(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct kk_mesh_assembly *a = data;
   if (intr->intrinsic == nir_intrinsic_set_vertex_and_primitive_count) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_push_if(b, nir_ieq_imm(b, nir_load_local_invocation_index(b), 0));
      for (unsigned r = 0; r < 2; ++r) {
         if (a->mask[r] || (!r && a->pos))
            store_channels(b, a, intr->src[r].ssa, nir_imm_int(b, 0),
                           a->counts + r * 4, 4);
      }
      nir_pop_if(b, NULL);
      return true;
   }
   if (a->pos && intr->intrinsic == nir_intrinsic_store_per_vertex_output &&
       nir_intrinsic_io_semantics(intr).location == VARYING_SLOT_POS) {
      b->cursor = nir_before_instr(&intr->instr);
      nir_def *index = intr->src[1].ssa;
      nir_push_if(b, nir_ult_imm(b, index, a->max[0]));
      nir_def *offset = nir_imul_imm(b, index, 16);
      u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
         store_channels(b, a, nir_channel(b, intr->src[0].ssa, c), offset,
                        a->pos_base + 4 * (nir_intrinsic_component(intr) + c), 4);
      }
      nir_pop_if(b, NULL);
      nir_instr_remove(&intr->instr);
      return true;
   }
   struct flat_field *f = get_field(intr, a->fields);
   if (!f)
      return false;
   unsigned i = f - a->fields;
   if (!(a->mask[f->primitive] & BITFIELD_BIT(i)))
      return false;
   unsigned elem = f->bit_size / 8;
   b->cursor = nir_before_instr(&intr->instr);
   nir_def *index = intr->src[1].ssa;
   nir_push_if(b, nir_ult_imm(b, index, a->max[f->primitive]));
   nir_def *offset = nir_imul_imm(b, index, elem * f->width);
   u_foreach_bit(c, nir_intrinsic_write_mask(intr)) {
      store_channels(b, a, nir_channel(b, intr->src[0].ssa, c), offset,
                     a->base[i] + elem * (nir_intrinsic_component(intr) + c), elem);
   }
   nir_pop_if(b, NULL);
   nir_instr_remove(&intr->instr);
   return true;
}

static void
sync_channels(nir_builder *b, const struct kk_mesh_assembly *a)
{
   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = a->global ? nir_var_mem_global : nir_var_mem_shared);
}

static unsigned
layout_fields(nir_shader *mesh, struct flat_field *fields, uint32_t mask,
              bool split_pos, unsigned base, struct kk_mesh_assembly *a)
{
   *a = (struct kk_mesh_assembly){
      .fields = fields, .counts = base,
      .max = {mesh->info.mesh.max_vertices_out, mesh->info.mesh.max_primitives_out},
   };
   unsigned end = base + 8;
   if (split_pos) {
      if (!a->max[0] || a->max[0] > 256)
         return 0;
      a->pos = true;
      a->pos_base = end;
      end += a->max[0] * 16;
   }
   u_foreach_bit(i, mask) {
      unsigned r = fields[i].primitive;
      if (fields[i].reject || !fields[i].bit_size ||
          !a->max[r] || a->max[r] > 256)
         return 0;
      unsigned elem = fields[i].bit_size / 8;
      a->mask[r] |= BITFIELD_BIT(i);
      a->base[i] = end;
      end = align(end + a->max[r] * fields[i].width * elem, 4);
   }
   return end;
}

void
kk_nir_assemble_mesh_outputs(nir_shader *mesh, nir_shader *fs,
                             struct kk_mesh_assembly *a, nir_def *base)
{
   a->global = base;
   struct flat_field *fields = a->fields;
   nir_function_impl *impl = nir_shader_get_entrypoint(mesh);
   nir_function_intrinsics_pass(impl, stage_channels, nir_metadata_none, a);
   nir_builder b = nir_builder_at(base ? nir_after_instr(nir_def_instr(base))
                                       : nir_before_impl(impl));
   nir_def *tid = nir_load_local_invocation_index(&b);
   nir_def *zero = nir_imm_int(&b, 0);
   /* SetMeshOutputsEXT need not be reached in empty workgroups. */
   nir_push_if(&b, nir_ieq_imm(&b, tid, 0));
   store_channels(&b, a, nir_imm_ivec2(&b, 0, 0), zero, a->counts, 4);
   nir_pop_if(&b, NULL);
   sync_channels(&b, a);
   b.cursor = nir_after_impl(impl);
   sync_channels(&b, a);
   for (unsigned r = 0; r < 2; ++r) {
      if (!a->mask[r] && (r || !a->pos))
         continue;
      nir_def *count = load_channels(&b, a, 1, 32, zero, a->counts + r * 4, 4);
      count = nir_umin(&b, count, nir_imm_int(&b, a->max[r]));
      nir_variable *idx = nir_local_variable_create(impl, glsl_uint_type(), "element");
      nir_store_var(&b, idx, tid, 1);
      nir_push_loop(&b);
      nir_def *index = nir_load_var(&b, idx);
      nir_break_if(&b, nir_uge(&b, index, count));
      if (!r && a->pos) {
         nir_def *offset = nir_imul_imm(&b, index, 16);
         nir_def *v = load_channels(&b, a, 4, 32, offset, a->pos_base, 4);
         nir_io_semantics sem = {.location = VARYING_SLOT_POS, .num_slots = 1};
         nir_store_per_vertex_output(&b, v, index, zero, .write_mask = 0xf,
                                     .src_type = nir_type_float32,
                                     .io_semantics = sem);
      }
      u_foreach_bit(i, a->mask[r]) {
         struct flat_field *f = &fields[i];
         unsigned elem = f->bit_size / 8;
         nir_def *offset = nir_imul_imm(&b, index, elem * f->width);
         nir_def *v = load_channels(&b, a, f->width, f->bit_size, offset,
                                    a->base[i], elem);
         nir_io_semantics sem = {.location = VARYING_SLOT_VAR0 + i, .num_slots = 1};
         if (r)
            nir_store_per_primitive_output(&b, v, index, zero, .src_type = f->type,
                                           .io_semantics = sem);
         else
            nir_store_per_vertex_output(&b, v, index, zero, .src_type = f->type,
                                        .io_semantics = sem);
         f->common_writes = (uint8_t)BITFIELD_MASK(f->width);
      }
      nir_store_var(&b, idx, nir_iadd_imm(&b, index, nir_static_workgroup_size(mesh)), 1);
      nir_pop_loop(&b, NULL);
   }
   nir_progress(true, impl, nir_metadata_none);
   NIR_PASS(_, mesh, nir_lower_vars_to_ssa);
   nir_function_intrinsics_pass(impl, normalize_field, nir_metadata_control_flow, fields);
   nir_function_intrinsics_pass(nir_shader_get_entrypoint(fs), normalize_field,
                                nir_metadata_control_flow, fields);
}

static bool
pack_field(nir_builder *b, nir_intrinsic_instr *intr, void *data)
{
   const struct flat_field *f = get_field(intr, data);
   if (!f || !f->pack)
      return false;
   b->cursor = nir_before_instr(&intr->instr);
   if (b->shader->info.stage == MESA_SHADER_MESH) {
      nir_src_rewrite(&intr->src[0], nir_channel(b, intr->src[0].ssa, 0));
      nir_intrinsic_set_write_mask(intr, 1);
      nir_intrinsic_set_src_type(intr, nir_type_uint32);
      intr->num_components = 1;
   } else {
      nir_intrinsic_instr *load =
         nir_instr_as_intrinsic(nir_instr_clone(b->shader, &intr->instr));
      load->num_components = load->def.num_components = 1;
      nir_intrinsic_set_dest_type(load, nir_type_uint32);
      nir_builder_instr_insert(b, &load->instr);
      nir_def *words[4] = {&load->def};
      for (unsigned i = 1; i < f->width; ++i)
         words[i] = nir_iadd_imm(b, words[0], f->delta[i]);
      nir_def_replace(&intr->def, nir_vec(b, words, f->width));
   }
   return true;
}

/* Conservative upper bound on Metal's per-workgroup mesh payload size
 * (vertex_bytes * max_vertices + primitive_bytes * max_primitives <= 32768).
 * Matches add_mesh_fields() descending alignment order plus Metal's 3-wide
 * vector padding and 16-byte point_size/clip_distance header block. */
static unsigned
mesh_output_bytes(const nir_shader *mesh, const struct flat_field *fields,
                  uint32_t spilled_mask, bool key_primitive, bool has_key,
                  bool has_basis)
{
   unsigned v_bytes = 16;
   if (mesh->info.mesh.primitive_type == MESA_PRIM_POINTS)
      v_bytes += 16;
   if (mesh->info.clip_distance_array_size)
      v_bytes += MAX2(16u, align(4u * mesh->info.clip_distance_array_size, 16u));

   unsigned p_bytes =
      4u * util_bitcount64(mesh->info.outputs_written &
                           (VARYING_BIT_PRIMITIVE_ID | VARYING_BIT_LAYER |
                            VARYING_BIT_VIEWPORT | VARYING_BIT_CULL_PRIMITIVE));
   bool v_has_vec3 = false, p_has_vec3 = false;
   for (unsigned i = 0; i < 32; ++i) {
      const struct flat_field *f = &fields[i];
      if (!f->written || (spilled_mask & BITFIELD_BIT(i)))
         continue;
      unsigned w = f->pack ? 1 : f->width;
      unsigned bits = f->pack ? 32 : (f->bit_size ? f->bit_size : 32);
      unsigned elem = bits / 8;
      unsigned fbytes = (w == 3 ? 4 : w) * elem;
      if (f->primitive) {
         p_bytes += fbytes;
         p_has_vec3 |= (w == 3);
      } else {
         v_bytes += fbytes;
         v_has_vec3 |= (w == 3);
      }
   }
   if (has_key) {
      if (key_primitive)
         p_bytes += 4;
      else
         v_bytes += 4;
   }
   if (has_basis)
      v_bytes += 32;
   if (v_has_vec3)
      v_bytes += 4;
   if (p_has_vec3)
      p_bytes += 4;
   return v_bytes * mesh->info.mesh.max_vertices_out +
          p_bytes * mesh->info.mesh.max_primitives_out;
}

uint32_t
kk_nir_pack_mesh_outputs(nir_shader *task, nir_shader *mesh, nir_shader *fs,
                         unsigned *groups_per_task)
{
   const unsigned limit = 124;
   const unsigned byte_limit = 32768;
   unsigned count = 4 + mesh->info.clip_distance_array_size +
                    (mesh->info.mesh.primitive_type == MESA_PRIM_POINTS) +
                    util_bitcount64(mesh->info.outputs_written &
                                    (VARYING_BIT_PRIMITIVE_ID | VARYING_BIT_LAYER |
                                     VARYING_BIT_VIEWPORT));
   bool valid = true;
   nir_function_intrinsics_pass(nir_shader_get_entrypoint(mesh), direct_slots,
                                nir_metadata_none, &valid);
   nir_function_intrinsics_pass(nir_shader_get_entrypoint(fs), direct_slots,
                                nir_metadata_control_flow, &valid);
   if (!valid)
      return UINT32_MAX;

   struct flat_field fields[32] = {0};
   bool split_pos = false;
   if (!gather_fields(mesh, fields, &split_pos) || !gather_fields(fs, fields, NULL))
      return UINT32_MAX;
   bool changed = nir_function_intrinsics_pass(
      nir_shader_get_entrypoint(fs), drop_unwritten_fs_inputs,
      nir_metadata_control_flow, fields);
   if (changed) {
      NIR_PASS(_, fs, nir_opt_dce);
      nir_shader_gather_info(fs, nir_shader_get_entrypoint(fs));
   }
   if (nir_function_intrinsics_pass(nir_shader_get_entrypoint(mesh), normalize_field,
                                    nir_metadata_control_flow, fields)) {
      nir_function_intrinsics_pass(nir_shader_get_entrypoint(fs), normalize_field,
                                   nir_metadata_control_flow, fields);
      changed = true;
   }
   if (changed) {
      memset(fields, 0, sizeof(fields));
      split_pos = false;
      if (!gather_fields(mesh, fields, &split_pos) || !gather_fields(fs, fields, NULL))
         return UINT32_MAX;
   }
   uint32_t split = 0;
   for (unsigned i = 0; i < ARRAY_SIZE(fields); ++i) {
      /* No individual store need define a whole attribute. Force all
       * surviving partial fields into records, even below the limit. */
      if (fields[i].normalize && fields[i].written && fields[i].read)
         split |= BITFIELD_BIT(i);
      count += fields[i].width;
   }

   unsigned total_bytes = mesh_output_bytes(mesh, fields, 0, false, false, false);
   if (count <= limit && total_bytes <= byte_limit && !split && !split_pos)
      return 0;
   for (unsigned i = 0;
        i < ARRAY_SIZE(fields) && (count > limit || total_bytes > byte_limit);
        ++i) {
      struct flat_field *f = &fields[i];
      if (!f->written || !f->read || f->reject || f->bit_size != 32 ||
          f->non_affine || f->interpolated || f->normalize || f->width < 2)
         continue;
      f->pack = true;
      count -= f->width - 1;
      total_bytes = mesh_output_bytes(mesh, fields, 0, false, false, false);
   }

   if (nir_function_intrinsics_pass(nir_shader_get_entrypoint(mesh), pack_field,
                                    nir_metadata_control_flow, fields)) {
      nir_function_intrinsics_pass(nir_shader_get_entrypoint(fs), pack_field,
                                   nir_metadata_control_flow, fields);
      NIR_PASS(_, mesh, nir_opt_dce);
   }

   if (count <= limit && total_bytes <= byte_limit && !split && !split_pos)
      return 0;

   /* Keep one flat key at the same rate as the original attributes.
    * Prefer primitive records, which need no provoking-vertex selection. */
   bool points = mesh->info.mesh.primitive_type == MESA_PRIM_POINTS;
   bool lines = mesh->info.mesh.primitive_type == MESA_PRIM_LINES;
   struct kk_mesh_assembly assembly;
   if (count <= limit && total_bytes <= byte_limit) {
      unsigned end = layout_fields(mesh, fields, split, split_pos,
                                   align(mesh->info.shared_size, 4), &assembly);
      if (end && end <= 32768) {
         mesh->info.shared_size = end;
         kk_nir_assemble_mesh_outputs(mesh, fs, &assembly, NULL);
         return 0;
      }
   }
   unsigned best = UINT_MAX;
   uint8_t best_widths[32];
   uint32_t staged = 0;
   bool need_assembly = false;
   unsigned best_pass = 0;
   for (unsigned pass = 0; pass < 5; ++pass) {
      bool primitive = pass == 0;
      bool interpolated = pass >= 2;
      bool basis = pass >= 3;
      if ((pass == 2 && lines) || (basis && points))
         continue;
      bool key_primitive = primitive || (interpolated && !points);
      unsigned words[4] = {0};
      uint32_t selected[4] = {0};
      bool explicit_location = false;
      uint8_t widths[4][32] = {0};
      for (unsigned i = 0; i < ARRAY_SIZE(fields); ++i) {
         const struct flat_field *f = &fields[i];
         if (!f->written || !f->read || f->reject || f->bit_size != 32 ||
             f->pack || f->primitive != primitive || f->interpolated != interpolated)
            continue;
         if (basis ? f->linear != (pass == 4) : (f->explicit_location && !points))
            continue;
         explicit_location |= f->explicit_location;
         /* AIR has one ordinary evaluation site per label. Track pixel,
          * centroid and sample separately. The combined set (zero) works
          * when an explicit access forces AIR to use an interpolant. */
         for (unsigned set = 0; set < (basis ? 4 : 1); ++set) {
            if (set && f->evaluations != BITFIELD_BIT(set - 1))
               continue;
            widths[set][i] = f->width;
            selected[set] |= BITFIELD_BIT(i);
            words[set] += f->width;
            if (basis && !set && !explicit_location)
               continue;
            if (words[set] + limit < count + 1 + (basis ? 8 : 0))
               continue;
            if (basis && util_bitcount(selected[set]) < 3)
               continue;
            if (mesh_output_bytes(mesh, fields, selected[set], key_primitive,
                                  true, basis) > byte_limit)
               continue;
            uint32_t remaining = split & ~selected[set];
            if (!remaining && !split_pos)
               return kk_nir_spill_mesh_outputs(task, mesh, fs, primitive,
                                                interpolated && !points, basis,
                                                widths[set], NULL, 0, groups_per_task);
            unsigned cost = words[set] * (primitive ? mesh->info.mesh.max_primitives_out :
                                                       mesh->info.mesh.max_vertices_out);
            if (interpolated && !points)
               cost += 3 * mesh->info.mesh.max_primitives_out;
            if (split_pos)
               cost += 4 * mesh->info.mesh.max_vertices_out;
            u_foreach_bit(j, remaining) {
               unsigned n = fields[j].primitive ? mesh->info.mesh.max_primitives_out :
                                                   mesh->info.mesh.max_vertices_out;
               cost += n * fields[j].width;
            }
            if (cost < best) {
               best = cost;
               staged = remaining;
               need_assembly = true;
               best_pass = pass;
               memcpy(best_widths, widths[set], sizeof(best_widths));
            }
         }
      }
   }
   if (count <= limit && total_bytes <= byte_limit && !need_assembly) {
      /* No compatible key (e.g. a single smooth line attribute or split
       * gl_Position). Only the mesh epilogue needs the storage. */
      staged = split;
      need_assembly = true;
      memset(best_widths, 0, sizeof(best_widths));
      best_pass = 1;
   }
   if (need_assembly) {
      unsigned bytes = layout_fields(mesh, fields, staged, split_pos, 0, &assembly);
      if (bytes)
         return kk_nir_spill_mesh_outputs(task, mesh, fs, best_pass == 0,
                                          best_pass >= 2 && !points, best_pass >= 3,
                                          best_widths, &assembly, bytes, groups_per_task);
   }
   return UINT32_MAX;
}
