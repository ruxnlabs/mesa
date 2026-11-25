/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * A kernel that reads a texture by its handle in memory, as KosmicKrisp's
 * shaders do, written by our writer in four ways: the handle loaded as a
 * texture pointer or as a 64-bit number turned into one, each with an
 * opaque pointer or with a pointer to the public compiler's named struct
 * %struct._texture_2d_t; and once with every pointer of the module typed,
 * as the public compiler's are. tools/pvg-shader/texhandle.m runs each through
 * Metal's public calls once airc --wrap has made a library of it.
 *
 *   kernel void main0(uint gid, device ulong *addresses [[buffer(0)]],
 *                     device float4 *out [[buffer(1)]])
 *   { out[gid] = (*(constant texture2d<float, access::read> *)
 *                  addresses[0]).read(uint2(gid & 7, gid >> 3)); }
 *
 * Usage: air_handle_test OUT_PREFIX
 * Writes OUT_PREFIX-{opaque,typed}-{load,number}.bc and OUT_PREFIX-all-typed.bc.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "air_ir.h"

static int
write(const char *prefix, bool typed, bool number, bool all)
{
   struct air_module *m = air_module_create("main0");
   air_module_set_triple(m, "air64_v29-apple-macosx27.2.0");
   air_module_set_data_layout(
      m, "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-"
         "f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-"
         "v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-"
         "v1024:1024:1024-n8:16:32");

   struct air_type *void_type = air_type_void(m);
   struct air_type *i8 = air_type_int(m, 8), *i32 = air_type_int(m, 32);
   struct air_type *i64 = air_type_int(m, 64);
   struct air_type *f32 = air_type_float(m);
   struct air_type *v2i32 = air_type_vector(m, i32, 2);
   struct air_type *v4f32 = air_type_vector(m, f32, 4);
   /* With every pointer typed, no opaque pointer type is made at all: one
    * in the module's type table is enough to make Metal's reader take the
    * whole module as one of opaque pointers. */
   struct air_type *p1 = all ? NULL : air_type_pointer(m, 1);
   struct air_type *p2 = all ? NULL : air_type_pointer(m, 2);
   struct air_type *texture = p1, *sampler = p2;
   if (typed) {
      texture = air_type_typed_pointer(
         m, air_type_opaque_struct(m, "struct._texture_2d_t"), 1);
      sampler = air_type_typed_pointer(
         m, air_type_opaque_struct(m, "struct._sampler_t"), 2);
   }

   struct air_type *in = p1, *out = p1;
   if (all) {
      in = air_type_typed_pointer(m, i64, 1);
      out = air_type_typed_pointer(m, v4f32, 1);
   }
   struct air_type *params[] = {i32, in, out};
   struct air_function *fn = air_add_function(
      m, "main0", air_type_function(m, void_type, params, 3, false));
   struct air_function *get_sampler = air_add_function(
      m, "air.get_read_sampler",
      air_type_function(m, sampler, NULL, 0, false));
   struct air_type *read_result =
      air_type_struct(m, (struct air_type *[]){v4f32, i8}, 2, false);
   struct air_type *read_params[] = {texture, sampler, v2i32, v2i32, i32, i32};
   struct air_type *read_type =
      air_type_function(m, read_result, read_params, 6, false);
   struct air_function *read =
      air_add_function(m, "air.read_texture_2d.v4f32", read_type);

   struct air_builder b = {.module = m};
   air_position_at_end(&b, air_append_block(fn));
   struct air_value *gid = fn->args[0];
   struct air_value *address = air_build_load(&b, i64, fn->args[1], 8);
   struct air_value *handle;
   if (number) {
      struct air_value *where = air_build_cast(
         &b, AIR_OP_INTTOPTR, address,
         all ? air_type_typed_pointer(m, i64, 2) : p2);
      handle = air_build_cast(&b, AIR_OP_INTTOPTR,
                              air_build_load(&b, i64, where, 8), texture);
   } else {
      struct air_value *where = air_build_cast(
         &b, AIR_OP_INTTOPTR, address,
         typed ? air_type_typed_pointer(m, texture, 2) : p2);
      handle = air_build_load(&b, texture, where, 8);
   }
   struct air_value *x = air_build_binop(&b, AIR_OP_AND, gid,
                                         air_const_int(i32, 7));
   struct air_value *y = air_build_binop(&b, AIR_OP_LSHR, gid,
                                         air_const_int(i32, 3));
   struct air_value *at = air_build_insert_element(
      &b, air_const_poison(v2i32), x, air_const_int(i32, 0));
   at = air_build_insert_element(&b, at, y, air_const_int(i32, 1));
   struct air_value *s = air_build_call(
      &b, air_type_function(m, sampler, NULL, 0, false), get_sampler, NULL, 0);
   struct air_value *zero2 = air_const_null(v2i32);
   struct air_value *texel = air_build_call(
      &b, read_type, read,
      (struct air_value *[]){handle, s, at, zero2, air_const_int(i32, 0),
                             air_const_int(i32, 1)},
      6);
   struct air_value *value = air_build_extract_value(&b, texel, 0);
   struct air_value *slot;
   if (all) {
      slot = air_build_gep(&b, v4f32, fn->args[2], &gid, 1);
   } else {
      struct air_value *offset =
         air_build_binop(&b, AIR_OP_SHL, gid, air_const_int(i32, 4));
      slot = air_build_gep(&b, i8, fn->args[2], &offset, 1);
   }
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
   char path[512];
   if (all)
      snprintf(path, sizeof(path), "%s-all-typed.bc", prefix);
   else
      snprintf(path, sizeof(path), "%s-%s-%s.bc", prefix,
               typed ? "typed" : "opaque", number ? "number" : "load");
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
   for (unsigned i = 0; i < 4; i++)
      status |= write(argv[1], i & 1, i & 2, false);
   status |= write(argv[1], true, true, true);
   return status;
}
