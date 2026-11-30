/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_AIR_H
#define KK_AIR_H 1

#include "kk_shader.h"

#include "nir.h"

/* Writes the NIR as a Metal library of one function into data, through
 * src/air. Consumes nothing; false if src/air can't take the shader. */
bool kk_compile_air(nir_shader *nir, struct msl_compile_data *data);

/* Whether a load of constant data at a place the shader computes reads an
 * array in the module (true), or is a choice among immediates as before
 * (KK_AIR_CONSTANTS=0). The code written depends on it, so a cache of
 * shaders on disk has it in its key. */
bool kk_air_constants_as_array(void);

#endif /* KK_AIR_H */
