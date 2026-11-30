/*
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef MTL_DEVICE_H
#define MTL_DEVICE_H 1

#include "mtl_format.h"
#include "mtl_types.h"

#include <stdbool.h>
#include <stdint.h>

/* TODO_KOSMICKRISP Remove */
struct kk_image_layout;

/* Device creation */
mtl_device *mtl_device_create(void);

/* Device operations */
void mtl_start_gpu_capture(mtl_device *mtl_dev_handle, const char *directory);
void mtl_stop_gpu_capture(void);

/* Device feature query */
void mtl_device_get_name(mtl_device *dev, char buffer[256]);
void mtl_device_get_architecture_name(mtl_device *dev, char buffer[256]);
/* Returns 0 if no Apple family is supported */
uint32_t mtl_device_get_gpu_apple_family(mtl_device *dev);
uint64_t mtl_device_get_registry_id(mtl_device *dev);
bool mtl_device_supports_sample_count(mtl_device *dev, uint32_t sample_count);
struct mtl_size mtl_device_max_threads_per_threadgroup(mtl_device *dev);
uint32_t mtl_device_max_threadgroup_memory_length(mtl_device *dev);
uint64_t mtl_device_max_buffer_length(mtl_device *dev);
uint64_t mtl_device_recommended_max_working_set_size(mtl_device *dev);
uint64_t mtl_device_current_allocated_size(mtl_device *dev);
uint32_t mtl_device_max_argument_buffer_sampler_count(mtl_device *dev);
bool mtl_device_supports_bc_texture_compression(mtl_device *dev);
bool mtl_device_supports_32_bit_float_filtering(mtl_device *dev);
/* The render node the bridge of the Linux guest draws through, which the
 * device keeps; -1 where there is none. Only that bridge has it. */
int mtl_device_get_drm_fd(mtl_device *dev);
/* A sync_file of the last submit, which the caller owns, or -1 when none
 * was queued. Only the bridge of the Linux guest. */
int mtl_device_get_last_fence(mtl_device *dev);
/* The next submit waits in the kernel for the sync_file fd, which stays the
 * caller's; false where the kernel driver cannot, and the caller waits.
 * Only the bridge of the Linux guest. */
bool mtl_device_add_fence_in(mtl_device *dev, int fd);
/* Whether mtl_new_heap_pageless makes heaps (KK_PVG_TEXTURE_PAGES=1), and
 * the bytes of those there are. Only the bridge of the Linux guest. */
bool mtl_device_has_pageless_heaps(mtl_device *dev);
uint64_t mtl_device_pageless_allocated_size(mtl_device *dev);
/* Whether a BC texture may be of type 3D (KK_PVG_BC3D=0: not). Only the
 * bridge of the Linux guest. */
bool mtl_device_supports_bc_3d(mtl_device *dev);
/* The bytes one level of one slice takes in a texture's memory as the
 * device lays it out, not rounded to pages: `layout` describes that level
 * alone (one layer, one level). A slice's levels lie one after the other,
 * so the sum of the levels before one is where it begins in its slice. Only
 * the bridge of the Linux guest. */
uint64_t mtl_device_texture_level_bytes(mtl_device *dev,
                                        struct kk_image_layout *layout);
/* One more shader compiled, or one more taken from a cache instead, for the
 * line KK_PVG_STATS says of them. Only the bridge of the Linux guest. */
void mtl_device_count_shader(mtl_device *dev, bool from_cache);
/* What that bridge's scope says of the Vulkan part (pvg/pvg_scope.h): the
 * time a call that compiled shaders took, a swapchain made with its
 * VkResult, and a present of so many images with its. Only the bridge of the
 * Linux guest. */
void mtl_device_note_compile(mtl_device *dev, uint32_t shaders, uint64_t ns);
void mtl_device_note_swapchain_asked(mtl_device *dev, uint32_t format,
                                     uint32_t color_space, uint32_t usage,
                                     uint32_t flags, uint32_t present_mode);
void mtl_device_note_swapchain(mtl_device *dev, uint32_t width,
                               uint32_t height, uint32_t images, int result);
void mtl_device_note_present(mtl_device *dev, uint32_t images, int result);
/* And of presents with an id (VK_KHR_present_id) and the waits for one
 * (vkWaitForPresentKHR): how long the present's call took and how many of
 * its images had an id; a wait with its time and whether it ran out; and,
 * for a wait that found its id there, the time since that present's call
 * (0 when it is not known). Only the bridge of the Linux guest. */
void mtl_device_note_present_time(mtl_device *dev, uint64_t ns,
                                  uint32_t with_id);
void mtl_device_note_present_wait(mtl_device *dev, uint64_t ns, bool ran_out,
                                  uint64_t since_present_ns);
/* And of the device's table of occlusion queries: how many are in use of
 * how many, said under the table's lock, and a pool refused for asking for
 * more than are free. Only the bridge of the Linux guest. */
void mtl_device_note_occlusion_queries(mtl_device *dev, uint32_t in_use,
                                       uint32_t limit);
void mtl_device_note_occlusion_full(mtl_device *dev, uint32_t asked,
                                    uint32_t in_use, uint32_t limit);
/* And of what a program asks of its queries, so that one that asks for
 * ever is seen: results asked for with the wait flag or without, answered
 * as not ready or not (`pool` is the pool's number in the order they were
 * made, `query` the first query not ready, `type` and `count` the pool's);
 * a wait given up, after which the Vulkan part takes the device for lost
 * and says so nowhere; resets. Only the bridge of the Linux guest. */
void mtl_device_note_query_results(mtl_device *dev, bool wait, bool not_ready,
                                   uint32_t pool, uint32_t query,
                                   uint32_t type, uint32_t count);
void mtl_device_note_query_wait_given_up(mtl_device *dev, uint32_t pool,
                                         uint32_t query, uint32_t type,
                                         uint32_t count, uint64_t ns);
void mtl_device_note_query_reset(mtl_device *dev, uint32_t queries);
/* A Vulkan call a thread can sleep in, entered and left: the scope's file
 * has a place for each thread that is in one, with the call, a number and
 * since when, so that a program with every thread asleep is read with no
 * debugger (pvg/pvg_scope.h, PVG_WAITS, whose kinds these are). The answer
 * of the begin goes to the end; NULL is fine. Only the bridge of the Linux
 * guest. */
enum mtl_device_wait {
   MTL_DEVICE_WAIT_SYNC_FILE = 4,
   MTL_DEVICE_WAIT_FENCES = 10,
   MTL_DEVICE_WAIT_SEMAPHORES = 11,
   MTL_DEVICE_WAIT_ACQUIRE = 12,
   MTL_DEVICE_WAIT_PRESENT = 13,
   MTL_DEVICE_WAIT_SUBMIT = 14,
   MTL_DEVICE_WAIT_QUEUE_IDLE = 15,
   MTL_DEVICE_WAIT_DEVICE_IDLE = 16,
   MTL_DEVICE_WAIT_QUERY_RESULTS = 17,
   MTL_DEVICE_WAIT_PRESENT_ID = 18,
};
/* The Vulkan part takes the device for lost, or turns a submit away for a
 * loss before: it says so nowhere in a build without debugging, and a
 * program that goes on then waits for fences nothing signals. `what`: 1 a
 * submit after the loss, 2 a wait for a sync file failed. Only the bridge of
 * the Linux guest. */
void mtl_device_note_vulkan_lost(mtl_device *dev, uint32_t what, int error);
void *mtl_device_wait_begin(mtl_device *dev, enum mtl_device_wait kind,
                            uint64_t number);
void mtl_device_wait_end(mtl_device *dev, void *wait);
/* How long a vkQueueSubmit (MTL_DEVICE_WAIT_SUBMIT) or a vkQueuePresentKHR
 * (MTL_DEVICE_WAIT_PRESENT) took as a whole, for the scope's counters: where
 * an image's time went. Only the bridge of the Linux guest. */
void mtl_device_note_call(mtl_device *dev, enum mtl_device_wait kind,
                          uint64_t ns);
/* The two other things a program can ask for ever with no system call: an
 * event's status, and a timeline semaphore's value. */
void mtl_device_note_event_status(mtl_device *dev, bool set);
void mtl_device_note_timeline_value(mtl_device *dev, uint64_t value);

/* Timestamp query */
uint64_t mtl_device_get_gpu_timestamp(mtl_device *dev);
/* Frequency of the GPU timestamp counter in ticks per second. */
uint64_t mtl_device_timestamp_frequency(mtl_device *dev);
/* Counter heap holding `count` GPU timestamp entries. Retained; release with
 * mtl_release. */
mtl_counter_heap *mtl_new_timestamp_counter_heap(mtl_device *dev,
                                                 uint32_t count);

/* Resource queries */
void mtl_heap_buffer_size_and_align_with_length(mtl_device *device,
                                                uint64_t *size_B,
                                                uint64_t *align_B);
uint64_t mtl_minimum_linear_texture_alignment_for_pixel_format(
   mtl_device *device, enum mtl_pixel_format format);
void mtl_heap_texture_size_and_align_with_descriptor(
   mtl_device *device, struct kk_image_layout *layout, uint64_t *size_B,
   uint64_t *align_B);

uint32_t mtl_sparse_tile_size_in_bytes(mtl_device *device);
struct mtl_size mtl_sparse_tile_size(mtl_device *device,
                                     struct kk_image_layout *layout);
struct mtl_size mtl_sparse_tile_count(mtl_device *device,
                                      struct kk_image_layout *layout,
                                      struct mtl_size tile_size);

/* Resource creation */
mtl_buffer *mtl_new_buffer_with_bytes_no_copy(mtl_device *device, void *ptr,
                                              uint64_t size_B);
mtl_command_allocator *mtl_new_command_allocator(mtl_device *device);
mtl_command_buffer *mtl_new_command_buffer(mtl_device *device);

#endif /* MTL_DEVICE_H */
