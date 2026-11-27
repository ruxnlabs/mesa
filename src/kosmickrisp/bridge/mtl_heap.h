/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef MTL_HEAP_H
#define MTL_HEAP_H 1

#include "mtl_types.h"

#include <inttypes.h>
#include <stdbool.h>

/* TODO_KOSMICKRISP We should move this struct to the bridge side. */
struct kk_image_layout;

/* Creation */
mtl_heap *mtl_new_heap(mtl_device *device, uint64_t size,
                       enum mtl_resource_options resource_options);

/* A heap that is a picture the display can show: width by height pixels of
 * four bytes, blue, green, red and alpha. pitch_B gets the bytes from one row
 * to the next. A texture made in it is that picture. Only the bridge of the
 * Linux guest has one; elsewhere NULL. */
mtl_heap *mtl_new_heap_surface(mtl_device *device, uint32_t width,
                               uint32_t height, uint32_t *pitch_B);

/* Memory taken in from a dma-buf of the kernel driver, given as a file
 * descriptor the caller keeps. *surface says whether it is a surface, with
 * its size in *width and *height. Only the bridge of the Linux guest has
 * one, and it needs version 3 of the interface; elsewhere NULL. */
mtl_heap *mtl_new_heap_from_dma_buf(mtl_device *device, int fd, bool *surface,
                                    uint32_t *width, uint32_t *height);

/* Before each submit: has the GPU copy every surface taken in from another
 * file into the texture shaders read for it, in a segment of
 * command_buffer. Returns how many it copies; 0 writes nothing. -1 when it
 * cannot copy them all: it then writes nothing, and the submit is not to be
 * sent. Only the bridge of the Linux guest. */
int mtl_device_copy_surface_shadows(mtl_device *device,
                                    mtl_command_buffer *command_buffer);

/* Utils */
uint64_t mtl_heap_get_size(mtl_heap *heap);

/* A dma-buf of the heap's memory, as a file descriptor the caller owns, or -1
 * where there is none. */
int mtl_heap_export_dma_buf(mtl_heap *heap);

/* Allocation from heap */
mtl_buffer *mtl_new_buffer_with_length(mtl_heap *heap, uint64_t size_B,
                                       uint64_t offset_B);
mtl_texture *mtl_new_texture_with_descriptor(
   mtl_heap *heap, const struct kk_image_layout *layout, uint64_t offset);

void mtl_heap_set_label(mtl_heap *heap, const char *label);
void mtl_resource_set_label(mtl_resource *resource, const char *label);

#endif /* MTL_HEAP_H */
