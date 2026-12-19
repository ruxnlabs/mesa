/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Internal interface for zero-copy decoded video IOSurface binding inside
 * libkosm_host (kosm_host_vdec.m).
 */
#ifndef KOSM_HOST_VDEC_H
#define KOSM_HOST_VDEC_H 1

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "kosm_host.h"
#include "../kosm_protocol.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Returns true if mapping_id falls in the reserved vdec own-surface range. */
bool kh_vdec_is_surface(uint32_t mapping_id);

/* Retains (+1, caller CFReleases) the bound IOSurfaceRef for mapping_id and
 * writes its layout to the optional output pointers. Returns NULL if absent. */
void *kh_vdec_retain_iosurface(uint32_t mapping_id, uint32_t *width,
                               uint32_t *height, uint32_t *fourcc);

/* Retains (+1, caller mtl_releases) the Metal texture for the given plane
 * (KOSM_VDEC_PLANE_Y / UV / BGRA) and writes its pixel dimensions and
 * MTLPixelFormat to the optional output pointers. Returns NULL if absent. */
void *kh_vdec_retain_plane_texture(struct kosm_host *host, uint32_t surface_id,
                                   uint32_t plane, uint32_t *width,
                                   uint32_t *height, uint32_t *mtl_format);

/* Validates whether mapping_id is a bound vdec surface whose dimensions match
 * a K_SHOW record. */
bool kh_vdec_shows(uint32_t mapping_id, uint32_t width, uint32_t height);

#ifdef __cplusplus
}
#endif

#endif /* KOSM_HOST_VDEC_H */
