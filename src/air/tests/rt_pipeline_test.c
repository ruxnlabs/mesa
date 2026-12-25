// SPDX-License-Identifier: MIT

/*
 * Verify AIR lowering and bitcode generation for KosmicKrisp's
 * VK_KHR_ray_tracing_pipeline Uber-Compute switch-dispatch pattern:
 *   1. Persistent-worker grid-stride loop (64-bit udiv/umod) + per-worker
 *      global BDA stack slice + switch-dispatch state machine + hardware
 *      ray_query traversal (triangle + procedural AABB rq_generate_intersection
 *      + SBT lookup + recursive bounce + callable dispatch).
 *   2. Null-safe query_sbt_index lookup when root->query_sbt == 0.
 *   3. 1-thread indirect trace-rays prep kernel (zero-dim + saturation +
 *      conditional rendering predicate).
 *
 * Optionally writes the three compiled .metallib files when given 3 paths on
 * the command line so rt_pipeline_metal.m can execute them on Apple GPU.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nir_builder.h"
#include "nir_to_air.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "%s:%d: %s (%s)\n", __FILE__, __LINE__, #x,           \
                 error ? error : "");                                          \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

/* Shared ABI with rt_pipeline_metal.m */
struct rt_test_root {
   uint64_t reserved;
   uint64_t query_sbt; /* offset 8 */
   uint64_t params;    /* offset 16 */
};

struct rt_test_params {
   uint64_t tlas;        /* 0 */
   uint64_t sbt_base;    /* 8: array of 64-byte entries [magic, id, rec_u32, ...] */
   uint64_t stack_base;  /* 16 */
   uint64_t out_addr;    /* 24 */
   uint32_t stack_stride;/* 32 */
   uint32_t max_workers; /* 36 */
   uint32_t width;       /* 40 */
   uint32_t height;      /* 44 */
   uint32_t depth;       /* 48 */
   uint32_t max_rec;     /* 52 */
   uint32_t ray_mode;    /* 56: 0=tri+bounce, 1=aabb */
   uint32_t pad;         /* 60 */
};

static void
write_metallib(const char *path, const void *data, size_t len)
{
   char *error = NULL;
   FILE *f = fopen(path, "wb");
   CHECK(f && fwrite(data, 1, len, f) == len);
   CHECK(!fclose(f));
}

static void
compile_and_maybe_save(nir_shader *nir, const struct air_options *options,
                       bool expect_rq, bool expect_sbt, const char *out_path)
{
   struct air_shader_info info;
   char *error = NULL;
   CHECK(air_lower_nir(nir, options, &info, &error));
   CHECK(info.uses_addresses);
   CHECK(info.num_bindings == 0);
   if (expect_rq)
      CHECK(info.num_ray_queries == 1);
   if (expect_sbt)
      CHECK(info.uses_query_sbt);

   info.bindings[info.num_bindings++] = (struct air_binding){
      .kind = AIR_BINDING_BUFFER,
      .slot = 0,
      .count = 1,
      .size = 8,
      .type_name = "ulong",
      .name = "root",
   };

   void *bitcode = NULL;
   size_t bitcode_size = 0;
   CHECK(nir_to_air(nir, options, &info, &bitcode, &bitcode_size, NULL, &error));
   CHECK(bitcode && bitcode_size > 0);

   size_t lib_len = 0;
   void *library = air_metallib(options, &info, bitcode, bitcode_size, &lib_len);
   CHECK(library && lib_len > bitcode_size);

   if (out_path)
      write_metallib(out_path, library, lib_len);

   free(library);
   free(bitcode);
}

static nir_def *
load_param(nir_builder *b, nir_def *params, unsigned off, unsigned comps,
           unsigned bits)
{
   return nir_load_global_constant(b, comps, bits, nir_iadd_imm(b, params, off),
                                   .align_mul = bits / 8);
}

static nir_def *
stack_addr(nir_builder *b, nir_variable *wbase, nir_def *off32)
{
   return nir_iadd(b, nir_load_var(b, wbase), nir_u2u64(b, off32));
}

/*
 * Shader 1: Uber-Compute RT pipeline switch-dispatch kernel.
 *
 * Frame layout (matches kk_rt_pipeline.h):
 *   [0..31]  hit attribs / spill slots
 *   [32]     return_shader_id
 *   [36]     caller_sp
 *   [40]     payload_rel (payload_abs - callee_sp, mod 2^32)
 *   [44]     caller_depth
 *   [48..63] local payload / spilled parent values
 *
 * Worker header: [0..63] (root frame starts at sp = 64).
 */
static void
test_rt_uber(const char *out_path)
{
   nir_builder b_ = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &air_nir_options, "rt_uber");
   nir_builder *b = &b_;
   b->shader->info.workgroup_size[0] = 64;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;
   b->shader->info.io_lowered = true;

   const struct glsl_type *u32 = glsl_uint_type();
   const struct glsl_type *u64 = glsl_uint64_t_type();
   const struct glsl_type *f32 = glsl_float_type();
   const struct glsl_type *vec3 = glsl_vec_type(3);

   nir_variable *rq = nir_local_variable_create(b->impl, u64, "rq");
   rq->data.ray_query = true;

   nir_variable *wbase = nir_local_variable_create(b->impl, u64, "wbase");
   nir_variable *shader_id = nir_local_variable_create(b->impl, u32, "sid");
   nir_variable *sp = nir_local_variable_create(b->impl, u32, "sp");
   nir_variable *rec_depth = nir_local_variable_create(b->impl, u32, "depth");
   nir_variable *rec_ptr = nir_local_variable_create(b->impl, u64, "rec_ptr");
   nir_variable *ray_orig = nir_local_variable_create(b->impl, vec3, "orig");
   nir_variable *ray_dir = nir_local_variable_create(b->impl, vec3, "dir");
   nir_variable *hit_t = nir_local_variable_create(b->impl, f32, "hit_t");
   nir_variable *hit_kind = nir_local_variable_create(b->impl, u32, "hit_kind");
   nir_variable *hit_sbt = nir_local_variable_create(b->impl, u32, "hit_sbt");
   nir_variable *hit_prim = nir_local_variable_create(b->impl, u32, "hit_prim");
   nir_variable *hit_inst = nir_local_variable_create(b->impl, u32, "hit_inst");
   nir_variable *hit_custom = nir_local_variable_create(b->impl, u32, "hit_custom");
   nir_variable *comm_aabb_kind = nir_local_variable_create(b->impl, u32, "aabb_kind");
   nir_variable *flat_var = nir_local_variable_create(b->impl, u64, "flat");

   nir_def *root = nir_load_buffer_ptr_kk(b, 1, 64, .binding = 0);
   nir_def *params = nir_load_global_constant(
      b, 1, 64, nir_iadd_imm(b, root, offsetof(struct rt_test_root, params)),
      .align_mul = 8);

   nir_def *tlas = load_param(b, params, offsetof(struct rt_test_params, tlas), 1, 64);
   nir_def *sbt_base = load_param(b, params, offsetof(struct rt_test_params, sbt_base), 1, 64);
   nir_def *stack_base = load_param(b, params, offsetof(struct rt_test_params, stack_base), 1, 64);
   nir_def *out_addr = load_param(b, params, offsetof(struct rt_test_params, out_addr), 1, 64);
   nir_def *stack_stride = load_param(b, params, offsetof(struct rt_test_params, stack_stride), 1, 32);
   nir_def *max_workers = load_param(b, params, offsetof(struct rt_test_params, max_workers), 1, 32);
   nir_def *dims = load_param(b, params, offsetof(struct rt_test_params, width), 3, 32);
   nir_def *max_rec = load_param(b, params, offsetof(struct rt_test_params, max_rec), 1, 32);
   nir_def *ray_mode = load_param(b, params, offsetof(struct rt_test_params, ray_mode), 1, 32);

   nir_def *worker_id = nir_channel(b, nir_load_global_invocation_id(b, 32), 0);
   nir_push_if(b, nir_ult(b, worker_id, max_workers));
   {
      nir_store_var(b, wbase,
                    nir_iadd(b, stack_base,
                             nir_imul(b, nir_u2u64(b, worker_id),
                                      nir_u2u64(b, stack_stride))),
                    0x1);

      nir_def *w64 = nir_u2u64(b, nir_channel(b, dims, 0));
      nir_def *h64 = nir_u2u64(b, nir_channel(b, dims, 1));
      nir_def *d64 = nir_u2u64(b, nir_channel(b, dims, 2));
      nir_def *wh64 = nir_imul(b, w64, h64);
      nir_def *total64 = nir_imul(b, wh64, d64);

      nir_def *num_wg = nir_channel(b, nir_load_num_workgroups(b), 0);
      nir_def *stride64 = nir_u2u64(
         b, nir_umax(b, nir_umin(b, nir_imul_imm(b, num_wg, 64), max_workers),
                     nir_imm_int(b, 1)));

      nir_store_var(b, flat_var, nir_u2u64(b, worker_id), 0x1);

      nir_loop *grid = nir_push_loop(b);
      {
         nir_def *flat = nir_load_var(b, flat_var);
         nir_break_if(b, nir_uge(b, flat, total64));

         nir_def *z = nir_u2u32(b, nir_udiv(b, flat, wh64));
         nir_def *rem = nir_umod(b, flat, wh64);
         nir_def *y = nir_u2u32(b, nir_udiv(b, rem, w64));
         nir_def *x = nir_u2u32(b, nir_umod(b, rem, w64));

         /* Init root frame at sp = 64 */
         nir_def *root_sp = nir_imm_int(b, 64);
         nir_store_global(b, nir_imm_ivec4(b, 0, 0, 0, 0),
                          stack_addr(b, wbase, nir_iadd_imm(b, root_sp, 32)),
                          .align_mul = 16, .write_mask = 0xf);
         nir_store_var(b, sp, root_sp, 0x1);
         nir_store_var(b, rec_depth, nir_imm_int(b, 0), 0x1);
         nir_store_var(b, rec_ptr, nir_iadd_imm(b, sbt_base, 32), 0x1);
         nir_store_var(b, shader_id, nir_imm_int(b, 2), 0x1); /* RayGen */

         nir_loop *sw = nir_push_loop(b);
         {
            nir_def *sid = nir_load_var(b, shader_id);
            nir_break_if(b, nir_ieq_imm(b, sid, 0));

            nir_push_if(b, nir_ieq_imm(b, sid, 2)); /* RayGen entry */
            {
               nir_def *cur_sp = nir_load_var(b, sp);
               /* Zero payload at [cur_sp + 48..63] */
               nir_store_global(b, nir_imm_ivec4(b, 0, 0, 0, 0),
                                stack_addr(b, wbase, nir_iadd_imm(b, cur_sp, 48)),
                                .align_mul = 16, .write_mask = 0xf);

               /* Aim ray at (0.25, 0.25, 0) for even x, or miss (50, 50, 0) for odd x. */
               nir_def *want_hit = nir_ieq_imm(b, nir_iand_imm(b, x, 1), 0);
               nir_def *ox = nir_bcsel(b, want_hit, nir_imm_float(b, 3.5f),
                                       nir_imm_float(b, 50.0f));
               nir_def *oy = nir_bcsel(b, want_hit, nir_imm_float(b, 5.0f),
                                       nir_imm_float(b, 50.0f));
               nir_store_var(b, ray_orig, nir_vec3(b, ox, oy, nir_imm_float(b, 1.0f)), 0x7);
               nir_store_var(b, ray_dir, nir_imm_vec3(b, 0.0f, 0.0f, 2.0f), 0x7);

               /* Push frame for traversal: callee_sp = cur_sp + 96, resume_id = 3 */
               nir_def *new_sp = nir_iadd_imm(b, cur_sp, 96);
               nir_def *payload_abs = nir_iadd_imm(b, cur_sp, 48);
               nir_def *payload_rel = nir_isub(b, payload_abs, new_sp);
               nir_store_global(b, nir_vec4(b, nir_imm_int(b, 3), cur_sp, payload_rel,
                                            nir_load_var(b, rec_depth)),
                                stack_addr(b, wbase, nir_iadd_imm(b, new_sp, 32)),
                                .align_mul = 16, .write_mask = 0xf);
               nir_store_var(b, sp, new_sp, 0x1);
               nir_store_var(b, rec_depth, nir_imm_int(b, 1), 0x1);
               nir_store_var(b, shader_id, nir_imm_int(b, 1), 0x1); /* TRAVERSAL */
            }
            nir_push_else(b, NULL);
            nir_push_if(b, nir_ieq_imm(b, sid, 1)); /* Hardware ray_query traversal */
            {
               nir_deref_instr *rq_init = nir_build_deref_var(b, rq);
               nir_rq_initialize(b, &rq_init->def, tlas, nir_imm_int(b, 0),
                                 nir_imm_int(b, 0xff), nir_load_var(b, ray_orig),
                                 nir_imm_float(b, 0.1f), nir_load_var(b, ray_dir),
                                 nir_imm_float(b, 20.0f));

               nir_store_var(b, comm_aabb_kind, nir_imm_int(b, 0), 0x1);

               nir_loop *trav = nir_push_loop(b);
               {
                  nir_deref_instr *rq_p = nir_build_deref_var(b, rq);
                  nir_break_if(b, nir_inot(b, nir_rq_proceed(b, 1, &rq_p->def)));

                  nir_deref_instr *rq_c = nir_build_deref_var(b, rq);
                  nir_def *ctype = nir_rq_load(
                     b, 1, 32, &rq_c->def, .committed = false,
                     .ray_query_value = nir_ray_query_value_intersection_type);
                  nir_push_if(b, nir_ieq_imm(b, ctype, 0)); /* TRIANGLE */
                  {
                     nir_deref_instr *rq_t = nir_build_deref_var(b, rq);
                     nir_rq_confirm_intersection(b, &rq_t->def);
                  }
                  nir_push_else(b, NULL); /* AABB */
                  {
                     nir_deref_instr *rq_a = nir_build_deref_var(b, rq);
                     nir_def *opaque = nir_rq_load(
                        b, 1, 1, &rq_a->def, .committed = false,
                        .ray_query_value = nir_ray_query_value_intersection_candidate_aabb_opaque);
                     nir_rq_generate_intersection(b, &rq_a->def, nir_imm_float(b, 3.25f));
                     nir_store_var(b, comm_aabb_kind,
                                   nir_bcsel(b, opaque, nir_imm_int(b, 0x5Bu),
                                             nir_imm_int(b, 0x5Au)),
                                   0x1);
                     nir_rq_terminate(b, &rq_a->def);
                  }
                  nir_pop_if(b, NULL);
               }
               nir_pop_loop(b, trav);

               nir_deref_instr *rq_done = nir_build_deref_var(b, rq);
               nir_def *comm_type = nir_rq_load(
                  b, 1, 32, &rq_done->def, .committed = true,
                  .ray_query_value = nir_ray_query_value_intersection_type);
               nir_push_if(b, nir_ieq_imm(b, comm_type, 0)); /* MISS */
               {
                  /* Miss SBT entry at index 1 (offset 64) */
                  nir_def *entry = nir_iadd_imm(b, sbt_base, 64);
                  nir_def *mid = nir_load_global_constant(
                     b, 1, 32, nir_iadd_imm(b, entry, 4), .align_mul = 4);
                  nir_store_var(b, rec_ptr, nir_iadd_imm(b, entry, 32), 0x1);
                  nir_store_var(b, shader_id, mid, 0x1);
               }
               nir_push_else(b, NULL); /* HIT */
               {
                  nir_deref_instr *rq_h = nir_build_deref_var(b, rq);
                  nir_def *t = nir_rq_load(
                     b, 1, 32, &rq_h->def, .committed = true,
                     .ray_query_value = nir_ray_query_value_intersection_t);
                  nir_def *inst = nir_rq_load(
                     b, 1, 32, &rq_h->def, .committed = true,
                     .ray_query_value = nir_ray_query_value_intersection_instance_id);
                  nir_def *custom = nir_rq_load(
                     b, 1, 32, &rq_h->def, .committed = true,
                     .ray_query_value = nir_ray_query_value_intersection_instance_custom_index);
                  nir_def *prim = nir_rq_load(
                     b, 1, 32, &rq_h->def, .committed = true,
                     .ray_query_value = nir_ray_query_value_intersection_primitive_index);
                  nir_def *sbt_i = nir_rq_load(
                     b, 1, 32, &rq_h->def, .committed = true,
                     .ray_query_value = nir_ray_query_value_intersection_instance_sbt_index);
                  nir_def *otw3 = nir_rq_load(
                     b, 3, 32, &rq_h->def, .committed = true, .column = 3,
                     .ray_query_value = nir_ray_query_value_intersection_object_to_world);
                  nir_store_var(b, hit_t, t, 0x1);
                  nir_store_var(b, hit_inst, inst, 0x1);
                  nir_store_var(b, hit_custom, custom, 0x1);
                  nir_store_var(b, hit_prim, prim, 0x1);
                  nir_store_var(b, hit_sbt, sbt_i, 0x1);
                  /* Save otw col 3.x into hit attrib slot [sp + 0] */
                  nir_store_global(b, nir_channel(b, otw3, 0),
                                   stack_addr(b, wbase, nir_load_var(b, sp)),
                                   .align_mul = 4, .write_mask = 0x1);

                  nir_push_if(b, nir_ieq_imm(b, comm_type, 1));
                  {
                     nir_deref_instr *rq_f = nir_build_deref_var(b, rq);
                     nir_def *front = nir_rq_load(
                        b, 1, 1, &rq_f->def, .committed = true,
                        .ray_query_value = nir_ray_query_value_intersection_front_face);
                     nir_store_var(b, hit_kind,
                                   nir_bcsel(b, front, nir_imm_int(b, 0xFEu),
                                             nir_imm_int(b, 0xFFu)),
                                   0x1);
                  }
                  nir_push_else(b, NULL);
                  {
                     nir_store_var(b, hit_kind, nir_load_var(b, comm_aabb_kind), 0x1);
                  }
                  nir_pop_if(b, NULL);

                  /* Hit SBT entry at index 2 (offset 128) */
                  nir_def *entry = nir_iadd_imm(b, sbt_base, 128);
                  nir_def *cid = nir_load_global_constant(
                     b, 1, 32, nir_iadd_imm(b, entry, 4), .align_mul = 4);
                  nir_store_var(b, rec_ptr, nir_iadd_imm(b, entry, 32), 0x1);
                  nir_store_var(b, shader_id, cid, 0x1);
               }
               nir_pop_if(b, NULL);
            }
            nir_push_else(b, NULL);
            nir_push_if(b, nir_ieq_imm(b, sid, 4)); /* ClosestHit */
            {
               nir_def *cur_sp = nir_load_var(b, sp);
               nir_def *rec_val = nir_load_global_constant(
                  b, 1, 32, nir_load_var(b, rec_ptr), .align_mul = 4);
               nir_def *cur_depth = nir_load_var(b, rec_depth);
               nir_def *want_recurse = nir_iand(
                  b, nir_ieq_imm(b, ray_mode, 0), nir_ult(b, cur_depth, max_rec));

               nir_push_if(b, want_recurse);
               {
                  /* Spill parent state into own frame [cur_sp + 48..63] */
                  nir_store_global(
                     b, nir_vec4(b, nir_load_var(b, hit_sbt), nir_load_var(b, hit_custom),
                                 nir_load_var(b, hit_kind), rec_val),
                     stack_addr(b, wbase, nir_iadd_imm(b, cur_sp, 48)),
                     .align_mul = 16, .write_mask = 0xf);
                  /* Zero child payload at [cur_sp + 64..79] */
                  nir_store_global(
                     b, nir_imm_ivec4(b, 0, 0, 0, 0),
                     stack_addr(b, wbase, nir_iadd_imm(b, cur_sp, 64)),
                     .align_mul = 16, .write_mask = 0xf);

                  /* Fire secondary miss ray (tests recursion + RQ re-init) */
                  nir_store_var(b, ray_orig, nir_imm_vec3(b, 80.0f, 80.0f, 1.0f), 0x7);
                  nir_store_var(b, ray_dir, nir_imm_vec3(b, 0.0f, 0.0f, 2.0f), 0x7);

                  nir_def *new_sp = nir_iadd_imm(b, cur_sp, 96);
                  nir_def *child_payload_abs = nir_iadd_imm(b, cur_sp, 64);
                  nir_def *child_payload_rel = nir_isub(b, child_payload_abs, new_sp);
                  nir_store_global(
                     b, nir_vec4(b, nir_imm_int(b, 6), cur_sp, child_payload_rel,
                                 cur_depth),
                     stack_addr(b, wbase, nir_iadd_imm(b, new_sp, 32)),
                     .align_mul = 16, .write_mask = 0xf);
                  nir_store_var(b, sp, new_sp, 0x1);
                  nir_store_var(b, rec_depth, nir_iadd_imm(b, cur_depth, 1), 0x1);
                  nir_store_var(b, shader_id, nir_imm_int(b, 1), 0x1);
               }
               nir_push_else(b, NULL);
               {
                  /* Direct write to caller payload via wrapping payload_rel */
                  nir_def *hdr = nir_load_global(
                     b, 4, 32, stack_addr(b, wbase, nir_iadd_imm(b, cur_sp, 32)),
                     .align_mul = 16);
                  nir_def *payload_abs = nir_iadd(b, cur_sp, nir_channel(b, hdr, 2));
                  nir_store_global(
                     b, nir_vec4(b, nir_load_var(b, hit_sbt), nir_load_var(b, hit_kind),
                                 nir_load_var(b, hit_t), rec_val),
                     stack_addr(b, wbase, payload_abs),
                     .align_mul = 16, .write_mask = 0xf);
                  nir_store_var(b, shader_id, nir_channel(b, hdr, 0), 0x1);
                  nir_store_var(b, sp, nir_channel(b, hdr, 1), 0x1);
                  nir_store_var(b, rec_depth, nir_channel(b, hdr, 3), 0x1);
               }
               nir_pop_if(b, NULL);
            }
            nir_push_else(b, NULL);
            nir_push_if(b, nir_ieq_imm(b, sid, 6)); /* ClosestHit resume */
            {
               nir_def *cur_sp = nir_load_var(b, sp);
               nir_def *hdr = nir_load_global(
                  b, 4, 32, stack_addr(b, wbase, nir_iadd_imm(b, cur_sp, 32)),
                  .align_mul = 16);
               nir_def *spilled = nir_load_global(
                  b, 4, 32, stack_addr(b, wbase, nir_iadd_imm(b, cur_sp, 48)),
                  .align_mul = 16);
               nir_def *child = nir_load_global(
                  b, 4, 32, stack_addr(b, wbase, nir_iadd_imm(b, cur_sp, 64)),
                  .align_mul = 16);
               nir_def *otw3x = nir_load_global(
                  b, 1, 32, stack_addr(b, wbase, cur_sp), .align_mul = 4);
               nir_def *payload_abs = nir_iadd(b, cur_sp, nir_channel(b, hdr, 2));
               /* Combine spilled parent hit_sbt, child miss marker, otw3x, parent rec_val */
               nir_store_global(
                  b, nir_vec4(b, nir_channel(b, spilled, 0),
                              nir_channel(b, child, 0), otw3x,
                              nir_iadd(b, nir_channel(b, spilled, 3),
                                       nir_channel(b, child, 3))),
                  stack_addr(b, wbase, payload_abs),
                  .align_mul = 16, .write_mask = 0xf);
               nir_store_var(b, shader_id, nir_channel(b, hdr, 0), 0x1);
               nir_store_var(b, sp, nir_channel(b, hdr, 1), 0x1);
               nir_store_var(b, rec_depth, nir_channel(b, hdr, 3), 0x1);
            }
            nir_push_else(b, NULL);
            nir_push_if(b, nir_ieq_imm(b, sid, 5)); /* Miss */
            {
               nir_def *cur_sp = nir_load_var(b, sp);
               nir_def *hdr = nir_load_global(
                  b, 4, 32, stack_addr(b, wbase, nir_iadd_imm(b, cur_sp, 32)),
                  .align_mul = 16);
               nir_def *rec_val = nir_load_global_constant(
                  b, 1, 32, nir_load_var(b, rec_ptr), .align_mul = 4);
               nir_def *payload_abs = nir_iadd(b, cur_sp, nir_channel(b, hdr, 2));
               nir_store_global(
                  b, nir_vec4(b, nir_imm_int(b, 0xDEAD0001u),
                              nir_load_var(b, rec_depth), nir_imm_int(b, 0), rec_val),
                  stack_addr(b, wbase, payload_abs),
                  .align_mul = 16, .write_mask = 0xf);
               nir_store_var(b, shader_id, nir_channel(b, hdr, 0), 0x1);
               nir_store_var(b, sp, nir_channel(b, hdr, 1), 0x1);
               nir_store_var(b, rec_depth, nir_channel(b, hdr, 3), 0x1);
            }
            nir_push_else(b, NULL);
            nir_push_if(b, nir_ieq_imm(b, sid, 3)); /* RayGen resume -> Callable */
            {
               nir_def *cur_sp = nir_load_var(b, sp);
               nir_def *entry = nir_iadd_imm(b, sbt_base, 192); /* index 3 */
               nir_def *call_id = nir_load_global_constant(
                  b, 1, 32, nir_iadd_imm(b, entry, 4), .align_mul = 4);
               nir_def *new_sp = nir_iadd_imm(b, cur_sp, 96);
               nir_def *payload_rel =
                  nir_isub(b, nir_iadd_imm(b, cur_sp, 48), new_sp);
               nir_store_global(
                  b, nir_vec4(b, nir_imm_int(b, 8), cur_sp, payload_rel,
                              nir_load_var(b, rec_depth)),
                  stack_addr(b, wbase, nir_iadd_imm(b, new_sp, 32)),
                  .align_mul = 16, .write_mask = 0xf);
               nir_store_var(b, sp, new_sp, 0x1);
               nir_store_var(b, rec_ptr, nir_iadd_imm(b, entry, 32), 0x1);
               nir_store_var(b, shader_id, call_id, 0x1);
            }
            nir_push_else(b, NULL);
            nir_push_if(b, nir_ieq_imm(b, sid, 7)); /* Callable */
            {
               nir_def *cur_sp = nir_load_var(b, sp);
               nir_def *hdr = nir_load_global(
                  b, 4, 32, stack_addr(b, wbase, nir_iadd_imm(b, cur_sp, 32)),
                  .align_mul = 16);
               nir_def *rec_val = nir_load_global_constant(
                  b, 1, 32, nir_load_var(b, rec_ptr), .align_mul = 4);
               nir_def *payload_abs = nir_iadd(b, cur_sp, nir_channel(b, hdr, 2));
               nir_def *p = nir_load_global(
                  b, 4, 32, stack_addr(b, wbase, payload_abs), .align_mul = 16);
               nir_def *p3 = nir_iadd(b, nir_channel(b, p, 3), rec_val);
               nir_store_global(
                  b, nir_vector_insert_imm(b, p, p3, 3),
                  stack_addr(b, wbase, payload_abs),
                  .align_mul = 16, .write_mask = 0xf);
               nir_store_var(b, shader_id, nir_channel(b, hdr, 0), 0x1);
               nir_store_var(b, sp, nir_channel(b, hdr, 1), 0x1);
               nir_store_var(b, rec_depth, nir_channel(b, hdr, 3), 0x1);
            }
            nir_push_else(b, NULL); /* 8: RayGen final */
            {
               nir_def *cur_sp = nir_load_var(b, sp);
               nir_def *p = nir_load_global(
                  b, 4, 32, stack_addr(b, wbase, nir_iadd_imm(b, cur_sp, 48)),
                  .align_mul = 16);
               /* Add (x + y*16 + z*256) into p.w? Keep p intact, store at flat*16. */
               (void)y;
               (void)z;
               nir_def *dst = nir_iadd(b, out_addr, nir_ishl_imm(b, flat, 4));
               nir_store_global(b, p, dst, .align_mul = 16, .write_mask = 0xf);
               nir_store_var(b, shader_id, nir_imm_int(b, 0), 0x1);
            }
            nir_pop_if(b, NULL);
            nir_pop_if(b, NULL);
            nir_pop_if(b, NULL);
            nir_pop_if(b, NULL);
            nir_pop_if(b, NULL);
            nir_pop_if(b, NULL);
            nir_pop_if(b, NULL);
         }
         nir_pop_loop(b, sw);

         nir_store_var(b, flat_var, nir_iadd(b, flat, stride64), 0x1);
      }
      nir_pop_loop(b, grid);
   }
   nir_pop_if(b, NULL);

   struct air_options options = {
      .ray_query = true,
      .query_sbt_offset = offsetof(struct rt_test_root, query_sbt),
   };
   compile_and_maybe_save(b->shader, &options, true, true, out_path);
   ralloc_free(b->shader);
}

/* Shader 2: query_sbt_index with NULL query_sbt directory pointer. */
static void
test_rt_null_sbt(const char *out_path)
{
   nir_builder b_ = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &air_nir_options, "rt_null_sbt");
   nir_builder *b = &b_;
   b->shader->info.workgroup_size[0] = 1;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;
   b->shader->info.io_lowered = true;

   nir_variable *rq = nir_local_variable_create(b->impl, glsl_uint64_t_type(), "rq");
   rq->data.ray_query = true;

   nir_def *root = nir_load_buffer_ptr_kk(b, 1, 64, .binding = 0);
   nir_def *scene = nir_load_global_constant(b, 1, 64, root, .align_mul = 8);
   /* offset 8 is query_sbt (will be 0 at runtime!) */
   nir_def *out = nir_load_global_constant(b, 1, 64, nir_iadd_imm(b, root, 16),
                                           .align_mul = 8);

   nir_deref_instr *q = nir_build_deref_var(b, rq);
   nir_rq_initialize(b, &q->def, scene, nir_imm_int(b, 1), nir_imm_int(b, 0xff),
                     nir_imm_vec3(b, 3.5f, 5.0f, 1.0f), nir_imm_float(b, 0.25f),
                     nir_imm_vec3(b, 0.0f, 0.0f, 2.0f), nir_imm_float(b, 20.0f));
   nir_rq_proceed(b, 1, &q->def);
   nir_def *sbt = nir_rq_load(
      b, 1, 32, &q->def, .committed = true,
      .ray_query_value = nir_ray_query_value_intersection_instance_sbt_index);
   nir_store_global(b, sbt, out, .align_mul = 4, .write_mask = 0x1);

   struct air_options options = {
      .ray_query = true,
      .query_sbt_offset = 8,
   };
   compile_and_maybe_save(b->shader, &options, true, true, out_path);
   ralloc_free(b->shader);
}

/* Shader 3: 1-thread indirect trace-rays prep kernel. */
static void
test_rt_indirect_prep(const char *out_path)
{
   nir_builder b_ = nir_builder_init_simple_shader(
      MESA_SHADER_COMPUTE, &air_nir_options, "rt_indirect_prep");
   nir_builder *b = &b_;
   b->shader->info.workgroup_size[0] = 1;
   b->shader->info.workgroup_size[1] = 1;
   b->shader->info.workgroup_size[2] = 1;
   b->shader->info.io_lowered = true;

   nir_def *root = nir_load_buffer_ptr_kk(b, 1, 64, .binding = 0);
   nir_def *dims_addr = nir_load_global_constant(b, 1, 64, root, .align_mul = 8);
   nir_def *out_addr = nir_load_global_constant(b, 1, 64, nir_iadd_imm(b, root, 8), .align_mul = 8);
   nir_def *cond_addr = nir_load_global_constant(b, 1, 64, nir_iadd_imm(b, root, 16), .align_mul = 8);
   nir_def *max_groups = nir_load_global_constant(b, 1, 32, nir_iadd_imm(b, root, 24), .align_mul = 4);
   nir_def *local_size = nir_load_global_constant(b, 1, 32, nir_iadd_imm(b, root, 28), .align_mul = 4);
   nir_def *cond_enabled = nir_load_global_constant(b, 1, 32, nir_iadd_imm(b, root, 32), .align_mul = 4);
   nir_def *cond_inverted = nir_load_global_constant(b, 1, 32, nir_iadd_imm(b, root, 36), .align_mul = 4);

   nir_def *always_true = nir_imm_true(b);
   nir_def *cond_pass = always_true;
   nir_push_if(b, nir_ine_imm(b, cond_enabled, 0));
   {
      nir_def *cval = nir_load_global(b, 1, 32, cond_addr, .align_mul = 4);
      nir_def *nz = nir_ine_imm(b, cval, 0);
      cond_pass = nir_bcsel(b, nir_ine_imm(b, cond_inverted, 0),
                            nir_inot(b, nz), nz);
   }
   nir_push_else(b, NULL);
   nir_pop_if(b, NULL);
   nir_def *run = nir_if_phi(b, cond_pass, always_true);

   nir_def *dims = nir_load_global(b, 3, 32, dims_addr, .align_mul = 4);
   nir_def *w = nir_channel(b, dims, 0);
   nir_def *h = nir_channel(b, dims, 1);
   nir_def *d = nir_channel(b, dims, 2);
   nir_def *any_zero = nir_ior(
      b, nir_ieq_imm(b, w, 0),
      nir_ior(b, nir_ieq_imm(b, h, 0), nir_ieq_imm(b, d, 0)));

   nir_def *ls64 = nir_u2u64(b, nir_umax(b, local_size, nir_imm_int(b, 1)));
   nir_def *mg64 = nir_u2u64(b, max_groups);
   nir_def *max_workers64 = nir_imul(b, mg64, ls64);
   nir_def *wh64 = nir_umin(b, nir_imul(b, nir_u2u64(b, w), nir_u2u64(b, h)),
                            max_workers64);
   nir_def *total64 = nir_umin(b, nir_imul(b, wh64, nir_u2u64(b, d)),
                               max_workers64);
   nir_def *groups64 =
      nir_udiv(b, nir_iadd(b, total64, nir_iadd_imm(b, ls64, -1)), ls64);
   nir_def *groups_x = nir_bcsel(
      b, nir_iand(b, run, nir_inot(b, any_zero)),
      nir_u2u32(b, nir_umin(b, groups64, mg64)), nir_imm_int(b, 0));
   nir_def *yz = nir_bcsel(b, nir_ine_imm(b, groups_x, 0),
                           nir_imm_int(b, 1), nir_imm_int(b, 0));
   nir_store_global(b, nir_vec3(b, groups_x, yz, yz), out_addr,
                    .align_mul = 4, .write_mask = 0x7);

   struct air_options options = {.ray_query = false};
   compile_and_maybe_save(b->shader, &options, false, false, out_path);
   ralloc_free(b->shader);
}

int
main(int argc, char **argv)
{
   glsl_type_singleton_init_or_ref();
   test_rt_uber(argc > 1 ? argv[1] : NULL);
   test_rt_null_sbt(argc > 2 ? argv[2] : NULL);
   test_rt_indirect_prep(argc > 3 ? argv[3] : NULL);
   glsl_type_singleton_decref();
   return 0;
}
