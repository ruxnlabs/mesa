/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * SPIR-V for Vulkan in, a Metal library with one function out, and what the
 * caller has to bind where.
 *
 * Usage: airc [options] FILE.spv
 *   -o FILE            the Metal library
 *   --reflect FILE     the bindings and the inputs, as JSON ("-" for stdout)
 *   --bitcode FILE     the bitcode alone, which llvm-dis prints as text
 *   --wrap KIND NAME   make no shader: FILE is bitcode, and -o gets the
 *                      library around it. KIND is vertex, fragment or kernel
 *   --attribute NAME INDEX TYPE USED
 *                      with --wrap: a vertex attribute for the library's
 *                      list. TYPE is Metal's MTLDataType number
 *   --stage STAGE      vert, frag or comp; else from the file's name
 *   --entry NAME       the entry point in the SPIR-V, "main" if not given
 *   --name NAME        the function's name in the library, "main0" if not
 *   --slot KIND SET BINDING SLOT
 *                      where a binding goes: KIND is buffer, texture or
 *                      sampler. The others get the lowest free slots
 *   --first-buffer N   the first buffer slot given out
 *   --scratch BYTES    a local array of more bytes, indexed by a variable,
 *                      goes to the function's own memory
 *   --flip-y           a vertex function writes its position with y turned
 *                      over, from Vulkan's clip space to Metal's
 *   --nir              print the NIR that is translated, to stderr
 *   --triangle-merge   a fragment function: KosmicKrisp's pass that keeps
 *                      Metal from merging triangles, run on the lowered NIR
 *                      as the driver runs it, for a test of the pass
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "air_spirv.h"
#include "nir_to_air.h"
#include "nir_to_msl.h"

static int
write_file(const char *path, const void *data, size_t size)
{
   FILE *f = !strcmp(path, "-") ? stdout : fopen(path, "wb");
   if (!f) {
      fprintf(stderr, "airc: can't write %s\n", path);
      return 1;
   }
   fwrite(data, 1, size, f);
   if (f != stdout)
      fclose(f);
   return 0;
}

static void *
read_file(const char *path, size_t *size)
{
   FILE *f = fopen(path, "rb");
   if (!f)
      return NULL;
   fseek(f, 0, SEEK_END);
   *size = ftell(f);
   fseek(f, 0, SEEK_SET);
   void *data = malloc(*size ? *size : 1);
   if (fread(data, 1, *size, f) != *size) {
      free(data);
      data = NULL;
   }
   fclose(f);
   return data;
}

static void
debug_callback(void *priv, enum nir_spirv_debug_level level, size_t offset,
               const char *message)
{
   if (level >= NIR_SPIRV_DEBUG_LEVEL_WARNING)
      fprintf(stderr, "airc: SPIR-V at %zu: %s\n", offset, message);
}

int
main(int argc, char **argv)
{
   const char *file = NULL, *out = NULL, *reflect = NULL;
   const char *bitcode_file = NULL, *stage_name = NULL, *entry = "main";
   const char *wrap_kind = NULL;
   struct air_options options = {0};
   struct air_slot slots[AIR_MAX_BINDINGS];
   struct air_shader_info wrapped = {0};
   bool print_nir = false, triangle_merge = false;

   options.slots = slots;
   for (int i = 1; i < argc; i++) {
      const char *a = argv[i];
      bool more = i + 1 < argc;
      if (!strcmp(a, "-o") && more) {
         out = argv[++i];
      } else if (!strcmp(a, "--reflect") && more) {
         reflect = argv[++i];
      } else if (!strcmp(a, "--bitcode") && more) {
         bitcode_file = argv[++i];
      } else if (!strcmp(a, "--stage") && more) {
         stage_name = argv[++i];
      } else if (!strcmp(a, "--entry") && more) {
         entry = argv[++i];
      } else if (!strcmp(a, "--name") && more) {
         options.function = argv[++i];
      } else if (!strcmp(a, "--scratch") && more) {
         options.scratch_threshold = atoi(argv[++i]);
      } else if (!strcmp(a, "--first-buffer") && more) {
         options.first_buffer_slot = atoi(argv[++i]);
      } else if (!strcmp(a, "--wrap") && i + 2 < argc) {
         wrap_kind = argv[++i];
         options.function = argv[++i];
      } else if (!strcmp(a, "--attribute") && i + 4 < argc &&
                 wrapped.num_inputs < AIR_MAX_IO) {
         struct air_io *io = &wrapped.inputs[wrapped.num_inputs++];
         snprintf(io->name, sizeof(io->name), "%s", argv[++i]);
         io->index = atoi(argv[++i]);
         io->data_type = atoi(argv[++i]);
         io->unused = !atoi(argv[++i]);
      } else if (!strcmp(a, "--slot") && i + 4 < argc &&
                 options.num_slots < AIR_MAX_BINDINGS) {
         struct air_slot *slot = &slots[options.num_slots++];
         const char *kind = argv[++i];
         slot->kind = !strcmp(kind, "texture")   ? AIR_BINDING_TEXTURE
                      : !strcmp(kind, "sampler") ? AIR_BINDING_SAMPLER
                                                 : AIR_BINDING_BUFFER;
         slot->set = atoi(argv[++i]);
         slot->binding = atoi(argv[++i]);
         slot->slot = atoi(argv[++i]);
      } else if (!strcmp(a, "--triangle-merge")) {
         triangle_merge = true;
      } else if (!strcmp(a, "--flip-y")) {
         options.flip_y = true;
      } else if (!strcmp(a, "--nir")) {
         print_nir = true;
      } else if (a[0] == '-' && a[1]) {
         fprintf(stderr, "airc: unknown option %s\n", a);
         return 1;
      } else {
         file = a;
      }
   }
   if (!file) {
      fprintf(stderr, "Usage: airc [-o OUT.metallib] [--reflect FILE] "
                      "[--bitcode FILE] [--stage vert|frag] FILE.spv\n");
      return 1;
   }

   if (wrap_kind) {
      struct air_shader_info info = wrapped;
      info.stage = !strcmp(wrap_kind, "vertex")     ? MESA_SHADER_VERTEX
                   : !strcmp(wrap_kind, "fragment") ? MESA_SHADER_FRAGMENT
                                                    : MESA_SHADER_COMPUTE;
      size_t size, library_size;
      void *bitcode = read_file(file, &size);
      if (!bitcode || !out) {
         fprintf(stderr, "airc: --wrap needs bitcode to read and -o\n");
         return 2;
      }
      snprintf(info.function, sizeof(info.function), "%s", options.function);
      void *library =
         air_metallib(&options, &info, bitcode, size, &library_size);
      return write_file(out, library, library_size);
   }

   size_t word_count;
   uint32_t *words = air_read_spirv(file, &word_count);
   if (!words)
      return 2;
   mesa_shader_stage stage =
      air_stage_from_name(stage_name ? stage_name : file);
   if (stage == MESA_SHADER_NONE) {
      fprintf(stderr, "airc: no stage in the name %s; say --stage\n", file);
      return 2;
   }

   const struct spirv_to_nir_options spirv_options = {
      .environment = NIR_SPIRV_VULKAN,
      .debug = {.func = debug_callback},
      .ubo_addr_format = AIR_UBO_ADDR_FORMAT,
      .ssbo_addr_format = AIR_SSBO_ADDR_FORMAT,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .shared_addr_format = nir_address_format_32bit_offset,
   };
   glsl_type_singleton_init_or_ref();
   nir_shader *nir = air_spirv_to_nir(words, word_count, stage, entry,
                                      &spirv_options, &air_nir_options);
   if (!nir) {
      fprintf(stderr, "airc: %s: no NIR from the SPIR-V\n", file);
      return 3;
   }

   struct air_shader_info info;
   char *error = NULL;
   void *bitcode = NULL;
   size_t bitcode_size = 0;
   int status = 0;

   bool ok = air_lower_nir(nir, &options, &info, &error);
   if (ok && triangle_merge && nir->info.stage == MESA_SHADER_FRAGMENT)
      NIR_PASS(_, nir, msl_disable_triangle_merge);
   if (print_nir)
      nir_print_shader(nir, stderr);
   if (ok)
      ok = nir_to_air(nir, &options, &info, &bitcode, &bitcode_size,
                      NULL, &error);
   if (!ok) {
      fprintf(stderr, "airc: %s: not there yet: %s\n", file,
              error ? error : "?");
      return 4;
   }

   if (bitcode_file)
      status |= write_file(bitcode_file, bitcode, bitcode_size);
   if (out) {
      size_t size;
      void *library =
         air_metallib(&options, &info, bitcode, bitcode_size, &size);
      status |= write_file(out, library, size);
      free(library);
   }
   if (reflect) {
      char *json = air_shader_info_json(&info);
      status |= write_file(reflect, json, strlen(json));
      free(json);
   }

   free(bitcode);
   free(error);
   ralloc_free(nir);
   glsl_type_singleton_decref();
   return status;
}
