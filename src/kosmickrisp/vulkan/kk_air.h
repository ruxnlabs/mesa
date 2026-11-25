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

#endif /* KK_AIR_H */
