/*
 * Copyright © 2022 Collabora Ltd. and Red Hat Inc.
 * Copyright 2025 LunarG, Inc.
 * Copyright 2025 Google LLC
 * SPDX-License-Identifier: MIT
 */

#ifndef KK_PHYSICAL_DEVICE_H
#define KK_PHYSICAL_DEVICE_H 1

#include "kk_private.h"

#include "kosmickrisp/bridge/mtl_types.h"

#include "vk_physical_device.h"
#include "vk_sync.h"
#include "vk_sync_binary.h"

#include "wsi_common.h"

#include <sys/types.h>

struct kk_instance;
struct kk_physical_device;

struct kk_queue_family {
   VkQueueFlags queue_flags;
   uint32_t queue_count;
};

struct kk_memory_heap {
   uint64_t size;
   VkMemoryHeapFlags flags;
   uint64_t (*budget)(struct kk_physical_device *pdev);
   uint64_t (*used)(struct kk_physical_device *pdev);
};

struct kk_device_info {
   uint32_t max_workgroup_count[3];
   uint32_t max_workgroup_invocations;
   uint32_t max_compute_shared_memory_size;
   uint32_t gpu_apple_family;
   enum mtl_language_version msl_version;
   uint64_t max_buffer_size;
   uint32_t max_sampler_count;
   uint32_t rendering_tile_width;
   uint32_t rendering_tile_height;
   VkSampleCountFlags supported_sample_counts;
   bool supports_bc_texture_compression;
   bool supports_32_bit_float_filtering;
   /* The bridge's sampler carries no bias on the level of detail: only the
    * Linux guest's, unless KK_PVG_LOD_BIAS=0. */
   bool lod_bias_in_shader;
};

struct kk_env_settings {
   bool experimental_enabled;
   bool gpu_capture_enabled;
   bool gpu_capture_immediately;
   const char *gpu_capture_dir;
   uint64_t disabled_workarounds;
};

struct kk_physical_device {
   struct vk_physical_device vk;
   mtl_device *mtl_dev_handle;
   struct kk_device_info info;
   struct kk_env_settings settings;

   struct wsi_device wsi_device;
   /* The card node of the device the display is on, for VK_KHR_display, or
    * -1. Only the bridge for the Linux guest opens one. */
   int master_fd;

   uint8_t device_uuid[VK_UUID_SIZE];

   // TODO: add mapable VRAM heap if possible
   struct kk_memory_heap mem_heaps[3];
   VkMemoryType mem_types[3];
   uint8_t mem_heap_count;
   uint8_t mem_type_count;

   /* The Linux guest's heap (kk_physical_device.c, kk_guest_heap): its size,
    * and whether the size and the budget are by the guest's memory, which
    * KK_PVG_HEAP_MB takes back. */
   uint64_t guest_heap_B;
   bool guest_heap_by_rule;
   /* The memory types without pages, for textures alone, as a mask: none
    * unless KK_PVG_TEXTURE_PAGES=1 (kk_physical_device.c,
    * kk_get_texture_heap_size). */
   uint32_t pageless_types;
   /* A buffer may take those types too, and then has pages of its own
    * (kk_buffer.c): so unless KK_PVG_TEXTURE_PAGES_BUFFERS=0. */
   bool pageless_buffers;
   uint64_t texture_heap_B;

   // Emulated binary sync type
   struct vk_sync_binary_type sync_binary_type;
   const struct vk_sync_type *sync_types[4];

   struct kk_queue_family queue_families[3];
   uint8_t queue_family_count;
};

static inline uint32_t
kk_min_cbuf_alignment()
{
   /* Size of vec4 */
   return 16;
}

VK_DEFINE_HANDLE_CASTS(kk_physical_device, vk.base, VkPhysicalDevice,
                       VK_OBJECT_TYPE_PHYSICAL_DEVICE)

static inline struct kk_instance *
kk_physical_device_instance(struct kk_physical_device *pdev)
{
   return (struct kk_instance *)pdev->vk.instance;
}

VkResult kk_enumerate_physical_devices(struct vk_instance *_instance);
void kk_physical_device_destroy(struct vk_physical_device *vk_device);

/* What the pvg bridge writes on the wire, and so what the driver offers on
 * it: one switch for each thing the bridge leaves out, all in this place. A
 * track that writes one turns its switch to 1 here. Off, the feature, the
 * extension or the formats are not offered, where kk_physical_device.c and
 * kk_buffer_view.c read these. Host image copy, compressed and multi-plane
 * formats are off on pvg by track Z's change, and depth bias, depth clamp
 * and several viewports are written by track X's. */
#if KK_PVG
/* Texel buffers: a texture over a buffer, operation 9 (kernel driver
 * 67b69a0 and later), and Metal's texture_buffer in src/air. */
#define KK_PVG_TEXEL_BUFFERS 1
/* More than one viewport and scissor: render 131 and 118, track X's. */
#define KK_PVG_VIEWPORTS 1
/* A sampler's bias on the level of detail and its reduction mode. The
 * wire's sampler has no field for the bias that was found, so the shader
 * adds it, as it does for the GPU families under 10
 * (kk_device_info::lod_bias_in_shader); with KK_PVG_LOD_BIAS=0 it is
 * dropped and told as 0, as before. */
#define KK_PVG_SAMPLER_LOD_BIAS 0
#define KK_PVG_SAMPLER_REDUCTION 0
/* Depth bounds: no command of the wire. */
#define KK_PVG_DEPTH_BOUNDS 0
/* Multiview: the pipeline's amplification count is not written and the
 * encoder's has no command that is known, so only the first view would be
 * drawn. */
#define KK_PVG_MULTIVIEW 0
/* VK_EXT_external_memory_host: the kernel driver cannot make a buffer
 * object over a program's own pages. */
#define KK_PVG_HOST_MEMORY 0
#else
#define KK_PVG_TEXEL_BUFFERS 1
#define KK_PVG_VIEWPORTS 1
#define KK_PVG_SAMPLER_LOD_BIAS 1
#define KK_PVG_SAMPLER_REDUCTION 1
#define KK_PVG_DEPTH_BOUNDS 1
#define KK_PVG_MULTIVIEW 1
#define KK_PVG_HOST_MEMORY 1
#endif

/* The sampler's bias is added by the shader, from the descriptor, and the
 * sampler handed to Metal has none. */
static inline bool
kk_gpu_lod_bias_in_shader(const struct kk_device_info *info)
{
   return info->gpu_apple_family < 10 || info->lod_bias_in_shader;
}

static inline bool
kk_gpu_supports_depth_bounds(const struct kk_device_info *info)
{
   return info->gpu_apple_family >= 10;
}

#if defined(VK_USE_PLATFORM_WAYLAND_KHR) ||                                    \
   defined(VK_USE_PLATFORM_XCB_KHR) || defined(VK_USE_PLATFORM_XLIB_KHR) ||    \
   defined(VK_USE_PLATFORM_DISPLAY_KHR) || defined(VK_USE_PLATFORM_METAL_EXT)
#define KK_USE_WSI_PLATFORM
#endif

#endif // KK_PHYSICAL_DEVICE_H
