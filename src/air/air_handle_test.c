/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * A kernel that reads a texture by its handle in memory, as KosmicKrisp's
 * shaders do, written by our writer three ways (enum form below), for
 * tools/pvg-shader/texhandle.m, which runs each through Metal's public calls
 * once airc --wrap has made a library of it.
 *
 *   kernel void main0(uint gid, device ulong *addresses [[buffer(0)]],
 *                     device float4 *out [[buffer(1)]])
 *   { out[gid] = (*(constant texture2d<float, access::read> *)
 *                  addresses[0]).read(uint2(gid & 7, gid >> 3)); }
 *
 * Usage: air_handle_test OUT_PREFIX
 * Writes OUT_PREFIX-opaque.bc, -typed.bc and -sampler.bc.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "air_ir.h"

/* How the kernel is written. */
enum form {
   /* Every pointer opaque, as src/air wrote until 2026-11-26: Metal reads
    * zeros. */
   FORM_OPAQUE,
   /* As the translator writes now: the texture a typed pointer to its
    * struct, loaded as a 64-bit handle and an inttoptr, and the module made
    * one of typed pointers by air_module_type_pointers. read() with
    * air.get_read_sampler. */
   FORM_TYPED,
   /* The same, and the sampler too by its handle, 8 bytes after the
    * texture's, loaded as a typed pointer as from KosmicKrisp's sampler
    * table: sample() at each texel's centre. */
   FORM_SAMPLER,
};

static int
write(const char *prefix, enum form form)
{
   struct air_module *m = air_module_create("main0");
   air_module_set_triple(m, "air64_v29-apple-macosx27.2.0");
   air_module_set_data_layout(
      m, "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-"
         "f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-"
         "v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-"
         "v1024:1024:1024-n8:16:32");

   bool typed = form != FORM_OPAQUE;
   struct air_type *void_type = air_type_void(m);
   struct air_type *i1 = air_type_int(m, 1);
   struct air_type *i8 = air_type_int(m, 8), *i32 = air_type_int(m, 32);
   struct air_type *i64 = air_type_int(m, 64);
   struct air_type *f32 = air_type_float(m);
   struct air_type *v2i32 = air_type_vector(m, i32, 2);
   struct air_type *v2f32 = air_type_vector(m, f32, 2);
   struct air_type *v4f32 = air_type_vector(m, f32, 4);
   struct air_type *p1 = air_type_pointer(m, 1), *p2 = air_type_pointer(m, 2);
   struct air_type *texture = p1, *sampler = p2;
   if (typed) {
      texture = air_type_typed_pointer(
         m, air_type_opaque_struct(m, "struct._texture_2d_t"), 1);
      sampler = air_type_typed_pointer(
         m, air_type_opaque_struct(m, "struct._sampler_t"), 2);
   }

   struct air_type *params[] = {i32, p1, p1};
   struct air_function *fn = air_add_function(
      m, "main0", air_type_function(m, void_type, params, 3, false));
   struct air_type *read_result =
      air_type_struct(m, (struct air_type *[]){v4f32, i8}, 2, false);

   struct air_builder b = {.module = m};
   air_position_at_end(&b, air_append_block(fn));
   struct air_value *gid = fn->args[0];
   struct air_value *address = air_build_load(&b, i64, fn->args[1], 8);
   struct air_value *where = air_build_cast(&b, AIR_OP_INTTOPTR, address, p2);
   struct air_value *handle;
   if (typed)
      handle = air_build_cast(&b, AIR_OP_INTTOPTR,
                              air_build_load(&b, i64, where, 8), texture);
   else
      handle = air_build_load(&b, texture, where, 8);
   struct air_value *x = air_build_binop(&b, AIR_OP_AND, gid,
                                         air_const_int(i32, 7));
   struct air_value *y = air_build_binop(&b, AIR_OP_LSHR, gid,
                                         air_const_int(i32, 3));
   struct air_value *texel;
   if (form == FORM_SAMPLER) {
      struct air_value *eight = air_const_int(i64, 8);
      struct air_value *place = air_build_gep(&b, i8, where, &eight, 1);
      struct air_value *s = air_build_load(&b, sampler, place, 8);
      /* ((x, y) + 0.5) / 8 */
      struct air_type *convert_type =
         air_type_function(m, f32, (struct air_type *[]){i32}, 1, false);
      struct air_function *convert =
         air_add_function(m, "air.convert.f.f32.u.i32", convert_type);
      struct air_value *at = air_const_poison(v2f32);
      struct air_value *both[] = {x, y};
      for (unsigned i = 0; i < 2; i++) {
         struct air_value *f =
            air_build_call(&b, convert_type, convert, &both[i], 1);
         f = air_build_binop(&b, AIR_OP_FADD, f, air_const_float(f32, 0.5));
         f = air_build_binop(&b, AIR_OP_FMUL, f, air_const_float(f32, 0.125));
         at = air_build_insert_element(&b, at, f, air_const_int(i32, i));
      }
      struct air_type *sample_params[] = {texture, sampler, v2f32, i1,
                                          v2i32,   i1,      f32,   f32, i32};
      struct air_type *sample_type =
         air_type_function(m, read_result, sample_params, 9, false);
      struct air_function *sample =
         air_add_function(m, "air.sample_texture_2d.v4f32", sample_type);
      texel = air_build_call(
         &b, sample_type, sample,
         (struct air_value *[]){handle, s, at, air_const_int(i1, 1),
                                air_const_null(v2i32), air_const_int(i1, 1),
                                air_const_float(f32, 0), air_const_float(f32, 0),
                                air_const_int(i32, 0)},
         9);
   } else {
      struct air_function *get_sampler = air_add_function(
         m, "air.get_read_sampler",
         air_type_function(m, sampler, NULL, 0, false));
      struct air_type *read_params[] = {texture, sampler, v2i32,
                                        v2i32,   i32,     i32};
      struct air_type *read_type =
         air_type_function(m, read_result, read_params, 6, false);
      struct air_function *read =
         air_add_function(m, "air.read_texture_2d.v4f32", read_type);
      struct air_value *at = air_build_insert_element(
         &b, air_const_poison(v2i32), x, air_const_int(i32, 0));
      at = air_build_insert_element(&b, at, y, air_const_int(i32, 1));
      struct air_value *s = air_build_call(
         &b, air_type_function(m, sampler, NULL, 0, false), get_sampler, NULL,
         0);
      texel = air_build_call(
         &b, read_type, read,
         (struct air_value *[]){handle, s, at, air_const_null(v2i32),
                                air_const_int(i32, 0), air_const_int(i32, 1)},
         6);
   }
   struct air_value *value = air_build_extract_value(&b, texel, 0);
   struct air_value *offset =
      air_build_binop(&b, AIR_OP_SHL, gid, air_const_int(i32, 4));
   struct air_value *slot = air_build_gep(&b, i8, fn->args[2], &offset, 1);
   air_build_store(&b, value, slot, 16);
   air_build_ret(&b, NULL);

   /* What the translator writes beside a kernel. */
   struct air_md *str[16];
   unsigned n = 0;
   const char *flag_names[] = {"air.max_device_buffers",
                               "air.max_constant_buffers",
                               "air.max_threadgroup_buffers",
                               "air.max_textures",
                               "air.max_read_write_textures",
                               "air.max_samplers"};
   const unsigned flag_values[] = {31, 31, 31, 128, 8, 16};
   for (unsigned i = 0; i < 6; i++) {
      struct air_md *flag[] = {
         air_md_value(m, air_const_int(i32, 7)),
         air_md_string(m, flag_names[i], strlen(flag_names[i])),
         air_md_value(m, air_const_int(i32, flag_values[i]))};
      air_named_md_add(m, "llvm.module.flags", air_md_node(m, flag, 3));
   }
#define S(text) air_md_string(m, text, strlen(text))
#define V(number) air_md_value(m, air_const_int(i32, number))
   struct air_md *gid_md[] = {V(0), S("air.thread_position_in_grid"),
                              S("air.arg_type_name"), S("uint"),
                              S("air.arg_name"), S("gid")};
   struct air_md *addresses_md[] = {
      V(1), S("air.buffer"), S("air.location_index"), V(0), V(1),
      S("air.read_write"), S("air.address_space"), V(1),
      S("air.arg_type_size"), V(8), S("air.arg_type_align_size"), V(8),
      S("air.arg_type_name"), S("ulong"), S("air.arg_name"), S("addresses")};
   struct air_md *out_md[] = {
      V(2), S("air.buffer"), S("air.location_index"), V(1), V(1),
      S("air.read_write"), S("air.address_space"), V(1),
      S("air.arg_type_size"), V(16), S("air.arg_type_align_size"), V(16),
      S("air.arg_type_name"), S("float4"), S("air.arg_name"), S("out")};
   str[n++] = air_md_node(m, gid_md, 6);
   str[n++] = air_md_node(m, addresses_md, 16);
   str[n++] = air_md_node(m, out_md, 16);
   struct air_md *kernel[] = {air_md_value(m, &fn->value),
                              air_md_node(m, NULL, 0), air_md_node(m, str, n)};
   air_named_md_add(m, "air.kernel", air_md_node(m, kernel, 3));
   const char *options[] = {"air.compile.denorms_disable",
                            "air.compile.fast_math_enable",
                            "air.compile.framebuffer_fetch_enable"};
   for (unsigned i = 0; i < 3; i++)
      air_named_md_add(m, "air.compile_options",
                       air_md_node(m, (struct air_md *[]){S(options[i])}, 1));
   air_named_md_add(m, "air.version",
                    air_md_node(m, (struct air_md *[]){V(2), V(9), V(0)}, 3));
   air_named_md_add(
      m, "air.language_version",
      air_md_node(m, (struct air_md *[]){S("Metal"), V(4), V(1), V(0)}, 4));
#undef S
#undef V

   char *error = NULL;
   if (typed && !air_module_type_pointers(m, &error)) {
      fprintf(stderr, "air_handle_test: not typed: %s\n", error);
      return 1;
   }
   if (!air_module_check(m, &error)) {
      fprintf(stderr, "air_handle_test: not whole: %s\n", error);
      return 1;
   }
   void *data;
   size_t size;
   if (!air_write_bitcode(m, &data, &size, &error)) {
      fprintf(stderr, "air_handle_test: not written: %s\n", error);
      return 1;
   }
   static const char *const names[] = {"opaque", "typed", "sampler"};
   char path[512];
   snprintf(path, sizeof(path), "%s-%s.bc", prefix, names[form]);
   FILE *f = fopen(path, "wb");
   if (!f || fwrite(data, 1, size, f) != size) {
      fprintf(stderr, "air_handle_test: can't write %s\n", path);
      return 1;
   }
   fclose(f);
   printf("air_handle_test: %s, %zu bytes\n", path, size);
   free(data);
   air_module_destroy(m);
   return 0;
}

int
main(int argc, char **argv)
{
   if (argc != 2) {
      fprintf(stderr, "Usage: air_handle_test OUT_PREFIX\n");
      return 1;
   }
   int status = 0;
   for (unsigned i = FORM_OPAQUE; i <= FORM_SAMPLER; i++)
      status |= write(argv[1], i);
   return status;
}
