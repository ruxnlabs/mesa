// SPDX-License-Identifier: MIT

/* Exercise the driver's address-based ABI without a Vulkan device or a
 * SPIR-V toolchain. Optionally save the library for the Metal test. */
#include <stdio.h>
#include <stdlib.h>

#include "compiler/spirv/spirv.h"
#include "nir_builder.h"
#include "nir_to_air.h"

#define CHECK(x) do { if (!(x)) { \
   fprintf(stderr, "%s:%d: %s (%s)\n", __FILE__, __LINE__, #x, error ? error : ""); \
   exit(1); \
} } while (0)

static void
compile_query(bool indirect, const char *path)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &air_nir_options, "query");
   const struct glsl_type *row = glsl_array_type(glsl_uint64_t_type(), 3, 0);
   nir_variable *queries = nir_local_variable_create(b.impl,
      glsl_array_type(row, 2, 0), "queries");
   queries->data.ray_query = true;

   /* Buffer 0 contains the TLAS resource ID, directory address, output
    * address and a dynamic subscript. */
   nir_def *root = nir_load_buffer_ptr_kk(&b, 1, 64, .binding = 0);
   nir_def *scene = nir_load_global_constant(&b, 1, 64, root, .align_mul = 8);
   nir_def *out = nir_load_global_constant(&b, 1, 64, nir_iadd_imm(&b, root, 16),
                                          .align_mul = 8);
   nir_deref_instr *r = nir_build_deref_array_imm(&b, nir_build_deref_var(&b, queries), 1);
   nir_def *q = &nir_build_deref_array_imm(&b, r, 1)->def;
   nir_rq_initialize(&b, q, scene, nir_imm_int(&b, 1), nir_imm_int(&b, 255),
                     nir_imm_vec3(&b, 3.5, 5, 1), nir_imm_float(&b, 0.25),
                     nir_imm_vec3(&b, 0, 0, 2), nir_imm_float(&b, 20));
   if (indirect) {
      nir_def *index = nir_load_global_constant(&b, 1, 32, nir_iadd_imm(&b, root, 24),
                                               .align_mul = 4);
      q = &nir_build_deref_array(&b, r, index)->def;
   }
   nir_rq_proceed(&b, 1, q);
   nir_def *sbt = nir_rq_load(&b, 1, 32, q, .committed = true,
      .ray_query_value = nir_ray_query_value_intersection_instance_sbt_index);
   nir_store_global(&b, sbt, out, .align_mul = 4, .write_mask = 1);
   nir_rq_terminate(&b, q);

   struct air_options options = {.ray_query = true, .query_sbt_offset = 8};
   struct air_shader_info info;
   char *error = NULL;
   CHECK(air_lower_nir(b.shader, &options, &info, &error));
   CHECK(info.num_ray_queries == 6 && info.indirect_ray_queries == indirect);
   CHECK(info.uses_query_sbt && info.uses_addresses && info.num_bindings == 0);
   bool initialized = false;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic &&
             nir_instr_as_intrinsic(instr)->intrinsic == nir_intrinsic_rq_initialize) {
            nir_src src = nir_instr_as_intrinsic(instr)->src[0];
            CHECK(nir_src_is_const(src) && nir_src_as_uint(src) == 4);
            initialized = true;
         }
      }
   }
   CHECK(initialized);
   info.bindings[info.num_bindings++] = (struct air_binding){
      .kind = AIR_BINDING_BUFFER, .slot = 0, .count = 1, .size = 32,
      .type_name = "ulong", .name = "root",
   };
   void *bitcode;
   size_t size, length;
   CHECK(nir_to_air(b.shader, &options, &info, &bitcode, &size, NULL, &error));
   void *library = air_metallib(&options, &info, bitcode, size, &length);
   CHECK(library && length > size);
   if (path) {
      FILE *file = fopen(path, "wb");
      CHECK(file && fwrite(library, 1, length, file) == length);
      CHECK(!fclose(file));
   }
   free(library);
   free(bitcode);
   ralloc_free(b.shader);
}

static void
compile_query_skip_aabbs(bool dynamic_flags)
{
   nir_builder b = nir_builder_init_simple_shader(MESA_SHADER_COMPUTE,
                                                  &air_nir_options,
                                                  "query_skip_aabbs");
   nir_variable *qvar =
      nir_local_variable_create(b.impl, glsl_uint64_t_type(), "q");
   qvar->data.ray_query = true;

   nir_def *root = nir_load_buffer_ptr_kk(&b, 1, 64, .binding = 0);
   nir_def *scene = nir_load_global_constant(&b, 1, 64, root, .align_mul = 8);
   nir_def *out = nir_load_global_constant(&b, 1, 64, nir_iadd_imm(&b, root, 16),
                                           .align_mul = 8);
   nir_def *flags = dynamic_flags
      ? nir_load_global_constant(&b, 1, 32, nir_iadd_imm(&b, root, 24), .align_mul = 4)
      : nir_imm_int(&b, SpvRayFlagsSkipAABBsKHRMask | SpvRayFlagsNoOpaqueKHRMask);
   nir_def *q = &nir_build_deref_var(&b, qvar)->def;

   /* Keep rq_proceed, rq_load(flags) and rq_terminate in the same block to
    * verify CF-splitting Pass 2 safety as well as SkipAABBs stripping. */
   nir_rq_initialize(&b, q, scene, flags, nir_imm_int(&b, 255),
                     nir_imm_vec3(&b, 0, 0, 0), nir_imm_float(&b, 0.0),
                     nir_imm_vec3(&b, 0, 0, -1), nir_imm_float(&b, 10.0));
   nir_def *p = nir_rq_proceed(&b, 1, q);
   nir_def *f = nir_rq_load(&b, 1, 32, q,
                            .ray_query_value = nir_ray_query_value_flags);
   nir_store_global(&b, nir_iadd(&b, f, nir_b2i32(&b, p)), out,
                    .align_mul = 4, .write_mask = 1);
   nir_rq_terminate(&b, q);

   struct air_options options = {.ray_query = true};
   struct air_shader_info info;
   char *error = NULL;
   CHECK(air_lower_nir(b.shader, &options, &info, &error));
   CHECK(info.num_ray_queries == 1);

   bool saw_init = false;
   unsigned proceed_count = 0;
   nir_foreach_block(block, b.impl) {
      nir_foreach_instr(instr, block) {
         if (instr->type != nir_instr_type_intrinsic)
            continue;
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_rq_initialize) {
            saw_init = true;
            if (!dynamic_flags) {
               CHECK(nir_src_is_const(intr->src[2]));
               CHECK((nir_src_as_uint(intr->src[2]) &
                      SpvRayFlagsSkipAABBsKHRMask) == 0);
               CHECK((nir_src_as_uint(intr->src[2]) &
                      SpvRayFlagsNoOpaqueKHRMask) != 0);
            }
         } else if (intr->intrinsic == nir_intrinsic_rq_proceed) {
            proceed_count++;
         }
      }
   }
   CHECK(saw_init && proceed_count == 1);

   info.bindings[info.num_bindings++] = (struct air_binding){
      .kind = AIR_BINDING_BUFFER, .slot = 0, .count = 1, .size = 32,
      .type_name = "ulong", .name = "root",
   };
   void *bitcode;
   size_t size, length;
   CHECK(nir_to_air(b.shader, &options, &info, &bitcode, &size, NULL, &error));
   void *library = air_metallib(&options, &info, bitcode, size, &length);
   CHECK(library && length > size);
   free(library);
   free(bitcode);
   ralloc_free(b.shader);
}

int
main(int argc, char **argv)
{
   glsl_type_singleton_init_or_ref();
   compile_query(false, NULL);
   compile_query(true, argc > 1 ? argv[1] : NULL);
   compile_query_skip_aabbs(false);
   compile_query_skip_aabbs(true);
   glsl_type_singleton_decref();
   return 0;
}
