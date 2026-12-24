/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef AIR_SPIRV_H
#define AIR_SPIRV_H

#include "nir.h"
#include "spirv/nir_spirv.h"

/* Reads a SPIR-V file. Returns NULL and says why on stderr. */
uint32_t *air_read_spirv(const char *filename, size_t *word_count);

/* "vert", "frag", "task", "mesh" or "comp" in the name: the one that comes last. */
mesa_shader_stage air_stage_from_name(const char *name);

/* SPIR-V for Vulkan to NIR with one entry point, functions inlined and the
 * built-in blocks split, as Mesa's Vulkan runtime leaves it for a driver. */
nir_shader *air_spirv_to_nir(const uint32_t *words, size_t word_count,
                             mesa_shader_stage stage, const char *entry,
                             const struct spirv_to_nir_options *spirv_options,
                             const nir_shader_compiler_options *nir_options);

#endif
