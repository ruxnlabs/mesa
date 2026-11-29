/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef MTL_COMMAND_BUFFER_H
#define MTL_COMMAND_BUFFER_H 1

#include "mtl_types.h"

#include <stdint.h>

void mtl_command_allocator_reset(mtl_command_allocator *allocator);

void mtl_begin_command_buffer(mtl_command_buffer *command_buffer,
                              mtl_command_allocator *allocator);
void mtl_end_command_buffer(mtl_command_buffer *command_buffer);

void mtl_command_resolve_counter_heap(mtl_command_buffer *command_buffer,
                                      mtl_counter_heap *heap,
                                      uint32_t first_index, uint32_t count,
                                      uint64_t dst_addr);

void mtl_command_buffer_set_label(mtl_command_buffer *cb, const char *label);

void mtl_command_buffer_push_debug_group(mtl_command_buffer *command_buffer,
                                         const char *label);

void mtl_command_buffer_pop_debug_group(mtl_command_buffer *command_buffer);

/* The pvg bridge only: what a command buffer's shaders reach.
 *
 * A shader reaches a buffer by its address and a texture by its resource id,
 * and the device runs a submit only with what it names. So the driver says
 * what each command buffer can reach: a set of object numbers, 1024 bits,
 * that a descriptor set gathers as it is written (mtl_reach_buffer,
 * mtl_reach_texture) and a draw or a dispatch hands on, and single buffers
 * and addresses beside it. A command buffer that uses a way to memory the
 * driver does not follow is given all the device has, as every command
 * buffer was before, and is counted by kind for KK_PVG_STATS.
 * KK_PVG_REACH=all gives every command buffer everything. */
#define MTL_REACH_WORDS 32

enum mtl_reach_kind {
   MTL_REACH_KERNEL,   /* one of libkk's kernels, given addresses */
   MTL_REACH_STAGES,   /* a geometry or tessellation stage */
   MTL_REACH_PREDICATE, /* conditional rendering */
   MTL_REACH_UPDATE_AFTER_BIND, /* a set that may change after it is bound */
   MTL_REACH_MEMORY,   /* a fill or an update of memory by address */
   MTL_REACH_ADDRESS,  /* an address that lies in no heap */
   MTL_REACH_KINDS,
};

/* Sets the bit of what a buffer or a texture is listed as. */
void mtl_reach_buffer(uint32_t *words, mtl_buffer *buffer);
void mtl_reach_texture(uint32_t *words, mtl_texture *texture);

void mtl_command_buffer_reach(mtl_command_buffer *command_buffer,
                              const uint32_t *words);
void mtl_command_buffer_reach_buffer(mtl_command_buffer *command_buffer,
                                     mtl_buffer *buffer);
void mtl_command_buffer_reach_address(mtl_command_buffer *command_buffer,
                                      uint64_t address);
void mtl_command_buffer_reach_all(mtl_command_buffer *command_buffer,
                                  enum mtl_reach_kind kind);

/* A buffer whose address the program was told: a shader may reach it with
 * no descriptor, so every command buffer names its memory from now on. */
void mtl_buffer_reached_always(mtl_buffer *buffer);

#endif /* MTL_COMMAND_BUFFER_H */
