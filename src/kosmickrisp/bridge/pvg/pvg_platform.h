/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Platform seam underneath KosmicKrisp's PVG bridge: ioctls on Linux,
 * D3DKMTEscape task controls through ruxnwddm on Windows.
 */

#ifndef PVG_PLATFORM_H
#define PVG_PLATFORM_H 1

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct pvg_platform;

#define PVG_DEVICE_PAGE_SIZE 0x4000u

#define PVG_PARAM_UAPI_VERSION 0u
#define PVG_PARAM_PROTOCOL_VERSION 1u
#define PVG_PARAM_MAX_OBJECTS 2u
#define PVG_PARAM_MAX_RESOURCES 3u
#define PVG_PARAM_MAX_BUFFERS 4u
#define PVG_PARAM_TASK_BYTES 5u
#define PVG_PARAM_MAX_DESCRIPTION 6u
#define PVG_PARAM_OWN_RING 7u
#define PVG_PARAM_MAX_QUEUED 8u

#define PVG_OBJECT_BUFFER 1u
#define PVG_OBJECT_TEXTURE 2u
#define PVG_OBJECT_FUNCTION 6u
#define PVG_OBJECT_STATE 7u
#define PVG_OBJECT_TEXTURE_VIEW 8u
#define PVG_OBJECT_SURFACE_TEXTURE 11u

#define PVG_RESOURCE_WRITTEN (1u << 1)

struct pvg_resource {
   uint32_t id;
   uint32_t flags;
};

struct pvg_cmd_buf {
   uint32_t handle;
   uint64_t offset;
   uint64_t size;
};

struct pvg_bo_info {
   uint32_t handle;
   uint32_t width;
   uint32_t height;
   uint32_t pitch;
   uint64_t size;
   uint64_t address;
   void *cpu;
};

struct pvg_my_surface_entry {
   uint64_t surface_token;
   uint32_t width;
   uint32_t height;
   uint32_t format;
   uint32_t flags;
};

struct pvg_platform *pvg_platform_open(void);
void pvg_platform_close(struct pvg_platform *p);

uint64_t pvg_platform_get_param(struct pvg_platform *p, uint32_t param);
/* The largest buffer object the kernel driver makes, in bytes. */
uint64_t pvg_platform_max_bo_bytes(struct pvg_platform *p);
bool pvg_platform_get_luid(struct pvg_platform *p, uint8_t luid[8]);
int pvg_platform_get_drm_fd(struct pvg_platform *p);

int pvg_platform_bo_create(struct pvg_platform *p, uint64_t size,
                           struct pvg_bo_info *out);
int pvg_platform_surface_create(struct pvg_platform *p, uint32_t width,
                                uint32_t height, bool cpu_map,
                                struct pvg_bo_info *out);
void pvg_platform_bo_destroy(struct pvg_platform *p, uint32_t handle,
                             void *cpu, uint64_t size, bool surface);

int pvg_platform_object_create(struct pvg_platform *p, uint32_t id,
                               uint32_t kind, uint32_t handle, uint32_t flags,
                               uint64_t offset, uint64_t size,
                               const void *data, uint32_t data_size);
int pvg_platform_object_destroy(struct pvg_platform *p, uint32_t id);
int pvg_platform_object_placement(struct pvg_platform *p, uint32_t id,
                                  uint64_t words[2]);

int pvg_platform_submit(struct pvg_platform *p,
                        const struct pvg_resource *resources,
                        uint32_t resource_count,
                        const struct pvg_cmd_buf *buffers,
                        uint32_t buffer_count, bool queued, int fence_in,
                        uint64_t *stamp_out, int *fence_out);
int pvg_platform_wait(struct pvg_platform *p, uint64_t stamp,
                      int64_t timeout_ns);
int pvg_platform_sync(struct pvg_platform *p, const uint32_t *ids,
                      uint32_t count);

int pvg_platform_surface_import_token(struct pvg_platform *p, uint64_t token,
                                      struct pvg_bo_info *out);
int pvg_platform_query_my_surfaces(struct pvg_platform *p,
                                   struct pvg_my_surface_entry *entries,
                                   uint32_t max_entries, uint32_t *total_out);

int pvg_platform_prime_import(struct pvg_platform *p, int fd, bool *surface,
                              struct pvg_bo_info *out);
int pvg_platform_prime_export(struct pvg_platform *p, uint32_t handle);

#endif /* PVG_PLATFORM_H */
