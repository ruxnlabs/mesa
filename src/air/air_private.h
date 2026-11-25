/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef AIR_PRIVATE_H
#define AIR_PRIVATE_H

#include "nir_to_air.h"

/* One slot of a stage's inputs or outputs, as the shader's variables have
 * it: a vertex attribute, a varying, a colour attachment. */
struct air_io_slot {
   bool used;
   uint8_t components;
   /* nir_type_float, nir_type_int, nir_type_uint or nir_type_bool. */
   nir_alu_type base_type;
   uint8_t bit_size;
   /* INTERP_MODE_*, and where in the pixel. */
   uint8_t interpolation;
   bool centroid;
   bool sample;
   const char *name;
};

#define AIR_IO_SLOTS 128

/* A fragment output for the second source of a blend has its attachment's
 * location, and this added to it to keep the two apart. */
#define AIR_DUAL_SOURCE 32

/* Fills slots[] from the variables of this mode, by their location. */
void air_gather_io(nir_shader *nir, nir_variable_mode mode,
                   struct air_io_slot slots[AIR_IO_SLOTS]);

/* "float4", "uint2", "int" and so on. */
void air_type_name(char *out, size_t size, nir_alu_type base_type,
                   unsigned bit_size, unsigned components);

struct air_module;

/* -Dair-writer=llvm: the module written by LLVM, air_llvm.c. *text gets it
 * as LLVM's text when text is not NULL. */
bool air_llvm_write(struct air_module *m, void **bitcode, size_t *size,
                    char **text, char **error);

/* SHA-256 of some bytes. */
void air_sha256(const void *data, size_t size, uint8_t digest[32]);

#endif
