/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom, Windows guest side: WSI surface/fence shims matching
 * kosm_guest_wsi.h. Swapchain images on Windows are created by DXGI over
 * PVG and imported by 64-bit surface token via kosm_wsi_surface_import_token.
 */

#include "kosm_guest_wsi.h"

#include <errno.h>
#include <string.h>

int
kosm_wsi_surface_new(struct kosm_kernel *k, uint32_t width, uint32_t height,
                     struct kosm_wsi_surface *out)
{
   (void)k;
   (void)width;
   (void)height;
   if (out)
      memset(out, 0, sizeof(*out));
   return -ENOTSUP;
}

int
kosm_wsi_surface_import_handle(struct kosm_kernel *k, uint32_t handle,
                              struct kosm_wsi_surface *out, bool *is_surface)
{
   (void)k;
   (void)handle;
   if (is_surface)
      *is_surface = false;
   if (out)
      memset(out, 0, sizeof(*out));
   return -ENOTSUP;
}

int
kosm_wsi_surface_import(struct kosm_kernel *k, int dmabuf_fd,
                        struct kosm_wsi_surface *out, bool *is_surface)
{
   (void)k;
   (void)dmabuf_fd;
   if (is_surface)
      *is_surface = false;
   if (out)
      memset(out, 0, sizeof(*out));
   return -ENOTSUP;
}

bool
kosm_wsi_takes_memory(struct kosm_kernel *k)
{
   (void)k;
   return false;
}

void *
kosm_wsi_surface_map(struct kosm_kernel *k, struct kosm_wsi_surface *s)
{
   (void)k;
   return s ? s->cpu : NULL;
}

int
kosm_wsi_surface_export(struct kosm_kernel *k, const struct kosm_wsi_surface *s)
{
   (void)k;
   (void)s;
   return -ENOTSUP;
}

void
kosm_wsi_surface_free(struct kosm_kernel *k, struct kosm_wsi_surface *s)
{
   if (!s || !s->region)
      return;
   kosm_kernel_region_free(k, s->region, s->serial, s->cpu, s->size);
   s->region = 0;
   s->serial = 0;
}

int
kosm_wsi_last_fence(struct kosm_kernel *k, uint32_t queue, uint64_t commit_no)
{
   (void)k;
   (void)queue;
   (void)commit_no;
   return -1;
}

bool
kosm_wsi_gate_acquire(struct kosm_kernel *k, int fd, uint32_t *slot,
                     uint64_t *value)
{
   (void)k;
   (void)fd;
   (void)slot;
   (void)value;
   return false;
}

bool
kosm_wsi_wait_acquire(struct kosm_kernel *k, int fd, struct kosm_wsi_wait *out)
{
   (void)k;
   (void)fd;
   if (out)
      memset(out, 0, sizeof(*out));
   return false;
}

bool
kosm_wsi_fence_in(struct kosm_kernel *k, struct kosm_wsi_gates *gates, int fd)
{
   (void)k;
   (void)gates;
   (void)fd;
   return false;
}

uint32_t
kosm_wsi_waits_take(struct kosm_wsi_gates *gates, struct kosm_wsi_wait *out,
                    uint32_t room)
{
   (void)gates;
   (void)out;
   (void)room;
   return 0;
}

uint32_t
kosm_wsi_gates_take(struct kosm_wsi_gates *gates, uint32_t queue,
                    struct kosm_queue_event *out, uint32_t room)
{
   (void)gates;
   (void)queue;
   (void)out;
   (void)room;
   return 0;
}
