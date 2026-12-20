/*
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom Vulkan Split-ICD ("KVK") wire protocol.
 * Shared between the guest Split-ICD (aarch64 / x86_64) and the macOS host
 * executor inside libkosm_host.dylib driving native libvulkan_kosmickrisp.dylib.
 *
 * Rules: C11, little-endian, fixed-width fields, explicit zero padding,
 * 4-byte aligned in rings and command streams, identical ABI on LP64
 * x86_64 and aarch64.
 */

#ifndef KOSM_VK_PROTO_H
#define KOSM_VK_PROTO_H

#include "kosm_protocol.h"
#include <stdint.h>

#define KVK_PROTOCOL_VERSION           1u
#define KVK_ID_NONE                    0u
#define KVK_ID_MAX                     0x00ffffffu /* 16M live object IDs/ctx */
#define KVK_SYNC_NONE                  0xffffffffu

/* Context-ring record flags (KOSM_HDR arg field for VK_CALL / VK_BLOB) */
#define KVK_CALL_FLAG_SYNC             (1u << 0)

/* KOSM_OP_VK_MEM_IMPORT flags */
#define KVK_MEM_IMPORT_SURFACE         (1u << 0)

/* KOSM_OP_VK_INIT (arg = 0): first record at ring_head == 0.
 * Host writes struct kvk_init_reply into reply_region + reply_offset and
 * completes values[sync_slot] with serial = sync_serial. */
struct kosm_vk_init {
   uint32_t hdr;               /* KOSM_HDR(KOSM_OP_VK_INIT, 8, 0) */
   uint32_t vk_proto_version;  /* KVK_PROTOCOL_VERSION */
   uint32_t flags;             /* reserved, 0 */
   uint32_t sync_slot;         /* index in ctx->values[] */
   uint32_t sync_serial;       /* echoed in values[sync_slot].serial */
   uint32_t reply_region;      /* KOSM_REGION_GUEST id for sync replies */
   uint32_t reply_offset;      /* 16-byte aligned offset in reply_region */
   uint32_t reply_capacity;    /* bytes available at reply_offset */
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_vk_init) == 32, "kosm_vk_init");

/* KOSM_OP_VK_CALL (arg = KVK_CALL_FLAG_*): inline KVK record(s) <= 1004 B. */
struct kosm_vk_call {
   uint32_t hdr;               /* KOSM_HDR(KOSM_OP_VK_CALL, words, flags) */
   uint32_t sync_slot;         /* KVK_SYNC_NONE if async */
   uint32_t sync_serial;       /* 0 if async */
   uint32_t reply_offset;      /* offset in reply_region if sync, else 0 */
   uint32_t reply_capacity;    /* max reply bytes if sync, else 0 */
   /* followed by packed struct kvk_rec_hdr + body records */
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_vk_call) == 20, "kosm_vk_call");

/* KOSM_OP_VK_BLOB (arg = KVK_CALL_FLAG_*): indirect stream in GUEST/STREAMS region. */
struct kosm_vk_blob {
   uint32_t hdr;               /* KOSM_HDR(KOSM_OP_VK_BLOB, 8, flags) */
   struct kosm_ref data;       /* {region, offset} */
   uint32_t data_bytes;        /* byte length (multiple of 4) */
   uint32_t sync_slot;         /* KVK_SYNC_NONE if async */
   uint32_t sync_serial;       /* 0 if async */
   uint32_t reply_offset;      /* offset in reply_region if sync */
   uint32_t reply_capacity;    /* max reply bytes if sync */
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_vk_blob) == 32, "kosm_vk_blob");

/* KOSM_OP_VK_MEM_IMPORT (arg = 0): imports a KOSM_REGION_GUEST (via
 * VK_EXT_external_memory_host) or KOSM_REGION_SURFACE into host VkDevice. */
struct kosm_vk_mem_import {
   uint32_t hdr;               /* KOSM_HDR(KOSM_OP_VK_MEM_IMPORT, 8, 0) */
   uint32_t dev_id;            /* host VkDevice kvk_id_t */
   uint32_t mem_id;            /* client-assigned kvk_id_t for VkDeviceMemory */
   uint32_t region;            /* KOSM_REGION_GUEST or KOSM_REGION_SURFACE id */
   uint32_t region_offset;     /* multiple of 16384 */
   uint32_t size;              /* multiple of 16384 (<= region.size - offset) */
   uint32_t flags;             /* KVK_MEM_IMPORT_* */
   uint32_t pad;               /* 0 */
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_vk_mem_import) == 32, "kosm_vk_mem_import");

/* KOSM_OP_VK_MEM_RELEASE (arg = 0): frees host VkDeviceMemory before region free. */
struct kosm_vk_mem_release {
   uint32_t hdr;               /* KOSM_HDR(KOSM_OP_VK_MEM_RELEASE, 3, 0) */
   uint32_t dev_id;
   uint32_t mem_id;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_vk_mem_release) == 12, "kosm_vk_mem_release");

/* Semaphore operation inside KOSM_OP_VK_SUBMIT. */
struct kvk_sem_op {
   uint32_t sem_id;            /* VkSemaphore kvk_id_t */
   uint32_t event_slot;        /* KVK_SYNC_NONE for binary, else events[] slot */
   uint32_t stage_mask;        /* VkPipelineStageFlags (lo) */
   uint32_t pad;
   struct kosm_u64 value;      /* timeline value (0 for binary) */
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_sem_op) == 24, "kvk_sem_op");

/* KOSM_OP_VK_SUBMIT (arg = queue_index 0..15): variable-length submit record.
 * Variable arrays follow immediately in order:
 *   struct kvk_sem_op waits[wait_count];
 *   struct kosm_ref   cb_chunks[cb_count];   (first chunk of each CB chain)
 *   struct kvk_sem_op signals[signal_count]; */
struct kosm_vk_submit {
   uint32_t hdr;               /* KOSM_HDR(KOSM_OP_VK_SUBMIT, words, queue_idx) */
   uint32_t queue_id;          /* host VkQueue kvk_id_t */
   struct kosm_u64 commit_no;  /* monotonic per-queue commit number */
   uint32_t fence_slot;        /* events[] slot, or KVK_SYNC_NONE */
   uint32_t pad;
   struct kosm_u64 fence_val;  /* value to write into events[fence_slot] */
   uint16_t wait_count;
   uint16_t cb_count;
   uint16_t signal_count;
   uint16_t flags;             /* reserved, 0 */
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_vk_submit) == 40, "kosm_vk_submit");

/* KOSM_OP_VK_WAIT_GATE (arg = queue_index 0..15): cross-context WSI/gate wait. */
struct kosm_vk_wait_gate {
   uint32_t hdr;               /* KOSM_HDR(KOSM_OP_VK_WAIT_GATE, 8, queue_idx) */
   uint32_t queue_id;
   uint32_t prod_ctx;
   uint32_t prod_queue;
   uint32_t prod_serial;
   uint32_t gate_slot;         /* KVK_SYNC_NONE or kernel gate events[] slot */
   struct kosm_u64 prod_commit;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_vk_wait_gate) == 32, "kosm_vk_wait_gate");

/* ------------------------------------------------------------------------
 * Inner KVK API record header (inside KOSM_OP_VK_CALL / KOSM_OP_VK_BLOB)
 * ------------------------------------------------------------------------ */
struct kvk_rec_hdr {
   uint16_t op;                /* enum kvk_op */
   uint16_t flags;             /* op-specific small operand */
   uint32_t size;              /* total bytes including header (multiple of 4) */
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_rec_hdr) == 8, "kvk_rec_hdr");

/* Synchronous reply header written at reply_region + reply_offset BEFORE
 * host updates values[sync_slot] = { .value = bytes_written, .status = vk_result,
 * .serial = sync_serial (release) }. */
struct kvk_reply_hdr {
   int32_t  vk_result;         /* VkResult */
   uint32_t payload_bytes;     /* bytes following this header */
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_reply_hdr) == 8, "kvk_reply_hdr");

/* Compact 4-byte command-buffer stream header (inside KOSM_REGION_STREAMS chunks):
 *   bits  0..9   cmd_op (0..1023; 0 = KVK_CMD_END, 1 = KVK_CMD_JUMP)
 *   bits 10..21  words (1..4095 => up to 16380 B inline; 0 = extended length word)
 *   bits 22..31  arg (small inline operand: bind point, count, index type, etc.) */
#define KVK_CMD_HDR(op, words, arg) \
   (((uint32_t)(op) & 0x3ffu) | (((uint32_t)(words) & 0xfffu) << 10) | ((uint32_t)(arg) << 22))
#define KVK_CMD_OP(h)    ((h) & 0x3ffu)
#define KVK_CMD_WORDS(h) (((h) >> 10) & 0xfffu)
#define KVK_CMD_ARG(h)   ((h) >> 22)

/* ------------------------------------------------------------------------
 * Inner KVK API opcodes (control/object operations)
 * ------------------------------------------------------------------------ */
enum kvk_op {
   KVK_OP_NOP = 0,
   KVK_OP_CREATE_DEVICE = 1,
   KVK_OP_DESTROY_DEVICE = 2,
   KVK_OP_ALLOC_DEVICE_MEM = 3,
   KVK_OP_FREE_DEVICE_MEM = 4,
   KVK_OP_CREATE_BUFFER = 5,
   KVK_OP_DESTROY_BUFFER = 6,
   KVK_OP_BIND_BUFFER_MEM = 7,
   KVK_OP_GET_BUFFER_DEVICE_ADDR = 8,
   KVK_OP_CREATE_IMAGE = 9,
   KVK_OP_DESTROY_IMAGE = 10,
   KVK_OP_GET_IMAGE_MEM_REQS = 11,
   KVK_OP_BIND_IMAGE_MEM = 12,
   KVK_OP_CREATE_IMAGE_VIEW = 13,
   KVK_OP_DESTROY_IMAGE_VIEW = 14,
   KVK_OP_CREATE_SAMPLER = 15,
   KVK_OP_DESTROY_SAMPLER = 16,
   KVK_OP_CREATE_DESC_SET_LAYOUT = 17,
   KVK_OP_DESTROY_DESC_SET_LAYOUT = 18,
   KVK_OP_CREATE_PIPELINE_LAYOUT = 19,
   KVK_OP_DESTROY_PIPELINE_LAYOUT = 20,
   KVK_OP_CREATE_DESC_POOL = 21,
   KVK_OP_DESTROY_DESC_POOL = 22,
   KVK_OP_RESET_DESC_POOL = 23,
   KVK_OP_ALLOC_DESC_SETS = 24,
   KVK_OP_FREE_DESC_SETS = 25,
   KVK_OP_UPDATE_DESC_SETS = 26,
   KVK_OP_CREATE_DESC_TEMPLATE = 27,
   KVK_OP_DESTROY_DESC_TEMPLATE = 28,
   KVK_OP_UPDATE_DESC_TEMPLATE = 29,
   KVK_OP_CREATE_RENDER_PASS = 30,
   KVK_OP_DESTROY_RENDER_PASS = 31,
   KVK_OP_CREATE_FRAMEBUFFER = 32,
   KVK_OP_DESTROY_FRAMEBUFFER = 33,
   KVK_OP_CREATE_SHADER_MODULE = 34,
   KVK_OP_DESTROY_SHADER_MODULE = 35,
   KVK_OP_CREATE_GRAPHICS_PIPELINE = 36,
   KVK_OP_CREATE_COMPUTE_PIPELINE = 37,
   KVK_OP_DESTROY_PIPELINE = 38,
   KVK_OP_CREATE_SEMAPHORE = 39,
   KVK_OP_DESTROY_SEMAPHORE = 40,
   KVK_OP_SIGNAL_SEMAPHORE = 41,
   KVK_OP_CREATE_QUERY_POOL = 42,
   KVK_OP_DESTROY_QUERY_POOL = 43,
   KVK_OP_GET_QUERY_POOL_RESULTS = 44,
   KVK_OP_GET_IMAGE_SUBRES_LAYOUT = 45,
   KVK_OP_CREATE_BUFFER_VIEW = 46,
   KVK_OP_DESTROY_BUFFER_VIEW = 47,
   /* Wave 3B: host query reset, events, pipeline cache */
   KVK_OP_RESET_QUERY_POOL = 48,
   KVK_OP_CREATE_EVENT = 49,
   KVK_OP_DESTROY_EVENT = 50,
   KVK_OP_CREATE_PIPELINE_CACHE = 51,
   KVK_OP_DESTROY_PIPELINE_CACHE = 52,
   KVK_OP_GET_PIPELINE_CACHE_DATA = 53,
   /* Audit fixes: CPU event ops + RenderPass2 */
   KVK_OP_SET_EVENT = 54,
   KVK_OP_RESET_EVENT = 55,
   KVK_OP_GET_EVENT_STATUS = 56,
   KVK_OP_CREATE_RENDER_PASS2 = 57,
};

/* ------------------------------------------------------------------------
 * Command-buffer stream opcodes (inside KOSM_REGION_STREAMS chunks)
 * ------------------------------------------------------------------------ */
enum kvk_cmd_op {
   KVK_CMD_END = 0,
   KVK_CMD_JUMP = 1,
   KVK_CMD_CALL_SECONDARY = 2,
   KVK_CMD_BIND_PIPELINE = 3,
   KVK_CMD_BIND_DESC_SETS = 4,
   KVK_CMD_BIND_VERTEX_BUFFERS = 5,
   KVK_CMD_BIND_INDEX_BUFFER = 6,
   KVK_CMD_SET_VIEWPORT = 7,
   KVK_CMD_SET_SCISSOR = 8,
   KVK_CMD_PUSH_CONSTANTS = 9,
   KVK_CMD_BEGIN_RENDER_PASS = 10,
   KVK_CMD_NEXT_SUBPASS = 11,
   KVK_CMD_END_RENDER_PASS = 12,
   KVK_CMD_BEGIN_RENDERING = 13,
   KVK_CMD_END_RENDERING = 14,
   KVK_CMD_DRAW = 15,
   KVK_CMD_DRAW_INDEXED = 16,
   KVK_CMD_DRAW_INDIRECT = 17,
   KVK_CMD_DRAW_INDEXED_INDIRECT = 18,
   KVK_CMD_DISPATCH = 19,
   KVK_CMD_DISPATCH_INDIRECT = 20,
   KVK_CMD_COPY_BUFFER = 21,
   KVK_CMD_COPY_IMAGE = 22,
   KVK_CMD_BLIT_IMAGE = 23,
   KVK_CMD_COPY_BUFFER_TO_IMAGE = 24,
   KVK_CMD_COPY_IMAGE_TO_BUFFER = 25,
   KVK_CMD_CLEAR_COLOR_IMAGE = 26,
   KVK_CMD_CLEAR_DEPTH_STENCIL = 27,
   KVK_CMD_FILL_BUFFER = 28,
   KVK_CMD_UPDATE_BUFFER = 29,
   KVK_CMD_PIPELINE_BARRIER = 30,
   KVK_CMD_SET_LINE_WIDTH = 31,
   KVK_CMD_SET_DEPTH_BIAS = 32,
   KVK_CMD_SET_BLEND_CONSTANTS = 33,
   KVK_CMD_SET_DEPTH_BOUNDS = 34,
   KVK_CMD_SET_STENCIL_COMPARE_MASK = 35,
   KVK_CMD_SET_STENCIL_WRITE_MASK = 36,
   KVK_CMD_SET_STENCIL_REFERENCE = 37,
   KVK_CMD_SET_CULL_MODE = 38,
   KVK_CMD_SET_FRONT_FACE = 39,
   KVK_CMD_SET_PRIMITIVE_TOPOLOGY = 40,
   KVK_CMD_RESET_QUERY_POOL = 41,
   KVK_CMD_BEGIN_QUERY = 42,
   KVK_CMD_END_QUERY = 43,
   KVK_CMD_WRITE_TIMESTAMP = 44,
   KVK_CMD_RESOLVE_IMAGE = 45,
   KVK_CMD_DRAW_MULTI_EXT = 46,
   KVK_CMD_DRAW_MULTI_INDEXED_EXT = 47,
   KVK_CMD_PIPELINE_BARRIER2 = 48,
   /* Wave 3B: Extended Dynamic State 1/2/3, Push Descriptors, Transform Feedback,
    * Clear Attachments, Indirect Count, Query Copy & Events */
   KVK_CMD_SET_VIEWPORT_WITH_COUNT = 49,
   KVK_CMD_SET_SCISSOR_WITH_COUNT = 50,
   KVK_CMD_BIND_VERTEX_BUFFERS2 = 51,
   KVK_CMD_SET_DEPTH_TEST_ENABLE = 52,
   KVK_CMD_SET_DEPTH_WRITE_ENABLE = 53,
   KVK_CMD_SET_DEPTH_COMPARE_OP = 54,
   KVK_CMD_SET_DEPTH_BOUNDS_TEST_ENABLE = 55,
   KVK_CMD_SET_STENCIL_TEST_ENABLE = 56,
   KVK_CMD_SET_STENCIL_OP = 57,
   KVK_CMD_SET_RASTERIZER_DISCARD_ENABLE = 58,
   KVK_CMD_SET_DEPTH_BIAS_ENABLE = 59,
   KVK_CMD_SET_PRIMITIVE_RESTART_ENABLE = 60,
   KVK_CMD_SET_PATCH_CONTROL_POINTS = 61,
   KVK_CMD_SET_LOGIC_OP = 62,
   KVK_CMD_SET_COLOR_WRITE_ENABLE = 63,
   KVK_CMD_SET_POLYGON_MODE = 64,
   KVK_CMD_SET_DEPTH_CLAMP_ENABLE = 65,
   KVK_CMD_SET_COLOR_BLEND_ENABLE = 66,
   KVK_CMD_SET_COLOR_BLEND_EQUATION = 67,
   KVK_CMD_SET_COLOR_WRITE_MASK = 68,
   KVK_CMD_SET_LOGIC_OP_ENABLE = 69,
   KVK_CMD_SET_PROVOKING_VERTEX_MODE = 70,
   KVK_CMD_SET_LINE_STIPPLE = 71,
   KVK_CMD_PUSH_DESCRIPTOR_SET = 72,
   KVK_CMD_PUSH_DESCRIPTOR_SET_WITH_TEMPLATE = 73,
   KVK_CMD_BIND_XFB_BUFFERS = 74,
   KVK_CMD_BEGIN_XFB = 75,
   KVK_CMD_END_XFB = 76,
   KVK_CMD_DRAW_INDIRECT_BYTE_COUNT = 77,
   KVK_CMD_BEGIN_QUERY_INDEXED = 78,
   KVK_CMD_END_QUERY_INDEXED = 79,
   KVK_CMD_CLEAR_ATTACHMENTS = 80,
   KVK_CMD_DRAW_INDIRECT_COUNT = 81,
   KVK_CMD_DRAW_INDEXED_INDIRECT_COUNT = 82,
   KVK_CMD_COPY_QUERY_POOL_RESULTS = 83,
   KVK_CMD_SET_EVENT = 84,
   KVK_CMD_RESET_EVENT = 85,
   KVK_CMD_WAIT_EVENTS = 86,
   /* Audit fixes: DispatchBase, BindIndexBuffer2, BeginRenderPassExt (imageless) */
   KVK_CMD_DISPATCH_BASE = 87,
   KVK_CMD_BIND_INDEX_BUFFER2 = 88,
   KVK_CMD_BEGIN_RENDER_PASS_EXT = 89,
};

/* ------------------------------------------------------------------------
 * KOSM_OP_VK_INIT reply payload (written in reply_region at reply_offset)
 * Variable data blobs follow at 8-byte aligned offsets from reply start:
 *   limits_offset:        raw VkPhysicalDeviceLimits (limits_bytes)
 *   features_offset:      raw VkPhysicalDeviceFeatures (features_bytes)
 *   sparse_props_offset:  raw VkPhysicalDeviceSparseProperties (sparse_props_bytes)
 *   format_props_offset:  format_props_count * struct kvk_format_props (VkFormat 0..N-1)
 *   extensions_offset:    extensions_count * struct kvk_ext_prop
 * ------------------------------------------------------------------------ */
#define KVK_FORMAT_PROPS_COUNT 185u /* VK_FORMAT_UNDEFINED..VK_FORMAT_ASTC_12x12_SRGB_BLOCK */
#define KVK_EXT_FORMAT_PROPS_MAX 8u /* 4444 formats and future ext formats */

struct kvk_format_props {
   struct kosm_u64 linear_tiling_features;
   struct kosm_u64 optimal_tiling_features;
   struct kosm_u64 buffer_features;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_format_props) == 24, "kvk_format_props");

struct kvk_ext_format_props {
   uint32_t format;
   uint32_t pad;
   struct kvk_format_props props;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_ext_format_props) == 32, "kvk_ext_format_props");

struct kvk_ext_prop {
   char name[256];
   uint32_t spec_version;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_ext_prop) == 260, "kvk_ext_prop");

struct kvk_init_reply {
   struct kvk_reply_hdr hdr;
   uint32_t protocol_version;
   uint32_t api_version;
   uint32_t driver_version;
   uint32_t vendor_id;
   uint32_t device_id;
   uint32_t device_type;
   char     device_name[256];
   uint8_t  pipeline_cache_uuid[16];
   uint32_t queue_family_count;
   uint32_t queue_flags;
   uint32_t queue_count;
   uint32_t timestamp_valid_bits;
   uint32_t min_image_transfer_granularity[3];
   uint32_t buffer_align;
   struct kosm_u64 device_local_heap_size;
   struct kosm_u64 host_visible_heap_size;
   uint32_t limits_offset;
   uint32_t limits_bytes;
   uint32_t features_offset;
   uint32_t features_bytes;
   uint32_t sparse_props_offset;
   uint32_t sparse_props_bytes;
   uint32_t format_props_offset;
   uint32_t format_props_count;
   uint32_t extensions_offset;
   uint32_t extensions_count;
   /* Wave 2+3 extended capabilities */
   uint32_t max_multi_draw_count;
   uint32_t ext_feature_bits;  /* KVK_EXT_FEAT_* */
   uint32_t ext_feature_bits2; /* KVK_EXT_FEAT2_* */
   uint32_t max_xfb_streams;
   uint32_t max_xfb_buffers;
   uint32_t max_push_descriptors;
   /* Audit extended capabilities & format table */
   uint32_t ext_feature_bits3; /* KVK_EXT_FEAT3_* */
   uint32_t wsi_linear_align_B;
   uint32_t ext_format_props_offset;
   uint32_t ext_format_props_count;
   struct kosm_u64 max_buffer_size;
   uint32_t max_custom_border_samplers;
   uint32_t pad_init;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_init_reply) == 448, "kvk_init_reply");

#define KVK_EXT_FEAT_DYNAMIC_RENDERING  (1u << 0)
#define KVK_EXT_FEAT_SYNCHRONIZATION2   (1u << 1)
#define KVK_EXT_FEAT_TIMELINE_SEMAPHORE (1u << 2)
#define KVK_EXT_FEAT_BUFFER_DEV_ADDR    (1u << 3)
#define KVK_EXT_FEAT_MULTI_DRAW         (1u << 4)
#define KVK_EXT_FEAT_PROVOKING_VERTEX   (1u << 5)
#define KVK_EXT_FEAT_DESC_INDEXING      (1u << 6)
#define KVK_EXT_FEAT_SHADER_DRAW_PARAMS (1u << 7)

#define KVK_EXT_FEAT2_XFB               (1u << 0)
#define KVK_EXT_FEAT2_CUSTOM_BORDER     (1u << 1)
#define KVK_EXT_FEAT2_VERTEX_DIVISOR    (1u << 2)
#define KVK_EXT_FEAT2_PUSH_DESCRIPTOR   (1u << 3)
#define KVK_EXT_FEAT2_EDS1              (1u << 4)
#define KVK_EXT_FEAT2_EDS2              (1u << 5)
#define KVK_EXT_FEAT2_EDS3              (1u << 6)
#define KVK_EXT_FEAT2_COLOR_WRITE_EN    (1u << 7)
#define KVK_EXT_FEAT2_DEPTH_CLIP_CTRL   (1u << 8)
#define KVK_EXT_FEAT2_DEPTH_CLIP_EN     (1u << 9)
#define KVK_EXT_FEAT2_LINE_RASTER       (1u << 10)
#define KVK_EXT_FEAT2_ROBUSTNESS2       (1u << 11)
#define KVK_EXT_FEAT2_DRAW_IND_COUNT    (1u << 12)
#define KVK_EXT_FEAT2_HOST_QUERY_RESET  (1u << 13)
#define KVK_EXT_FEAT2_INDEX_UINT8       (1u << 14)
#define KVK_EXT_FEAT2_LIST_RESTART      (1u << 15)
#define KVK_EXT_FEAT2_INLINE_UBO        (1u << 16)
#define KVK_EXT_FEAT2_BORDER_SWIZZLE    (1u << 17)
#define KVK_EXT_FEAT2_SAMPLER_MINMAX    (1u << 18)

#define KVK_EXT_FEAT3_MAINTENANCE5      (1u << 0)
#define KVK_EXT_FEAT3_ATOMIC_FLOAT      (1u << 1)
#define KVK_EXT_FEAT3_4444_FORMATS      (1u << 2)
#define KVK_EXT_FEAT3_IMAGE_2D_OF_3D    (1u << 3)
#define KVK_EXT_FEAT3_VERTEX_ATTR_ROB   (1u << 4)
#define KVK_EXT_FEAT3_FLOAT_CONTROLS2   (1u << 5)
#define KVK_EXT_FEAT3_SUBGROUP_ROTATE   (1u << 6)
#define KVK_EXT_FEAT3_SUBGROUP_UNIF_CF  (1u << 7)
#define KVK_EXT_FEAT3_WG_MEM_EXPLICIT   (1u << 8)
#define KVK_EXT_FEAT3_QUERY_SHADOW      (1u << 9)

/* ------------------------------------------------------------------------
 * Control/API record bodies (each begins with struct kvk_rec_hdr)
 * ------------------------------------------------------------------------ */

/* KVK_OP_CREATE_DEVICE (sync; reply is struct kvk_reply_hdr only).
 * Followed by enabled_ext_count NUL-terminated strings (padded to 4 B) and
 * optionally raw VkPhysicalDeviceFeatures (if has_features != 0). */
struct kvk_op_create_device {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t queue_id;          /* primary queue 0 client ID */
   uint32_t queue_family_index;
   uint32_t queue_count;       /* additional queues get queue_id + i */
   uint32_t enabled_ext_count;
   uint32_t enabled_ext_bytes; /* 4-byte padded length of packed ext names */
   uint32_t has_features;      /* 1 if VkPhysicalDeviceFeatures follows ext names */
   uint32_t features_bytes;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_create_device) == 40, "kvk_op_create_device");

struct kvk_op_destroy_obj {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t obj_id;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_destroy_obj) == 16, "kvk_op_destroy_obj");

/* KVK_OP_ALLOC_DEVICE_MEM: Type 0 (DEVICE_LOCAL host MTLHeap) allocation. */
struct kvk_op_alloc_device_mem {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t mem_id;
   struct kosm_u64 size;
   uint32_t memory_type_index; /* guest memory type index (0) */
   uint32_t flags;             /* VkMemoryAllocateFlags */
   uint32_t dedicated_image;   /* 0 or kvk_id_t */
   uint32_t dedicated_buffer;  /* 0 or kvk_id_t */
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_alloc_device_mem) == 40, "kvk_op_alloc_device_mem");

struct kvk_op_create_buffer {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t buf_id;
   uint32_t flags;             /* VkBufferCreateFlags */
   uint32_t usage;             /* VkBufferUsageFlags */
   struct kosm_u64 size;
   uint32_t sharing_mode;
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_create_buffer) == 40, "kvk_op_create_buffer");

struct kvk_op_bind_mem {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t obj_id;            /* buffer or image */
   uint32_t mem_id;            /* slab or device_local VkDeviceMemory */
   uint32_t pad;
   struct kosm_u64 offset;     /* slab_offset + bind_offset */
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_bind_mem) == 32, "kvk_op_bind_mem");

struct kvk_op_get_bda {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t buf_id;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_get_bda) == 16, "kvk_op_get_bda");

struct kvk_reply_u64 {
   struct kvk_reply_hdr hdr;
   struct kosm_u64 value;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_reply_u64) == 16, "kvk_reply_u64");

#define KVK_IMG_FLAG_WSI_SURFACE        (1u << 0)
#define KVK_IMG_FLAG_HAS_STENCIL_USAGE  (1u << 1)
#define KVK_IMG_FLAG_HAS_FORMAT_LIST    (1u << 2)

/* Followed by uint32_t view_formats[view_format_count] if view_format_count > 0. */
struct kvk_op_create_image {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t img_id;
   uint32_t flags;             /* VkImageCreateFlags */
   uint32_t image_type;        /* VkImageType */
   uint32_t format;            /* VkFormat */
   uint32_t width;
   uint32_t height;
   uint32_t depth;
   uint32_t mip_levels;
   uint32_t array_layers;
   uint32_t samples;           /* VkSampleCountFlagBits */
   uint32_t tiling;            /* VkImageTiling */
   uint32_t usage;             /* VkImageUsageFlags */
   uint32_t sharing_mode;
   uint32_t initial_layout;    /* VkImageLayout */
   uint32_t wsi_pitch_B;       /* 0 or explicit linear pitch for Wave 2 WSI */
   uint32_t wsi_region_id;     /* 0 or KOSM_REGION_SURFACE id for Wave 2 WSI */
   uint32_t ext_flags;         /* KVK_IMG_FLAG_* */
   uint32_t stencil_usage;     /* VkImageStencilUsageCreateInfo */
   uint32_t view_format_count; /* VkImageFormatListCreateInfo */
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_create_image) == 88, "kvk_op_create_image");

struct kvk_op_get_image_mem_reqs {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t img_id;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_get_image_mem_reqs) == 16, "kvk_op_get_image_mem_reqs");

struct kvk_reply_mem_reqs {
   struct kvk_reply_hdr hdr;
   struct kosm_u64 size;
   struct kosm_u64 alignment;
   uint32_t memory_type_bits;
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_reply_mem_reqs) == 32, "kvk_reply_mem_reqs");

#define KVK_IV_FLAG_USAGE_OVERRIDE      (1u << 0)
#define KVK_IV_FLAG_MIN_LOD             (1u << 1)
#define KVK_IV_FLAG_SLICED_3D           (1u << 2)

struct kvk_op_create_image_view {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t view_id;
   uint32_t img_id;
   uint32_t flags;
   uint32_t view_type;
   uint32_t format;
   uint32_t comp_r, comp_g, comp_b, comp_a;
   uint32_t aspect_mask;
   uint32_t base_mip_level;
   uint32_t level_count;
   uint32_t base_array_layer;
   uint32_t layer_count;
   uint32_t ext_flags;         /* KVK_IV_FLAG_* */
   uint32_t usage_override;    /* VkImageViewUsageCreateInfo */
   float    min_lod;           /* VkImageViewMinLodCreateInfoEXT */
   uint32_t slice_offset;      /* VkImageViewSlicedCreateInfoEXT */
   uint32_t slice_count;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_create_image_view) == 88, "kvk_op_create_image_view");

struct kvk_op_create_buffer_view {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t view_id;
   uint32_t buf_id;
   uint32_t flags;
   uint32_t format;
   uint32_t pad;
   struct kosm_u64 offset;
   struct kosm_u64 range;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_create_buffer_view) == 48, "kvk_op_create_buffer_view");

#define KVK_SAMP_FLAG_REDUCTION_MODE    (1u << 0)
#define KVK_SAMP_FLAG_BORDER_SWIZZLE    (1u << 1)

struct kvk_op_create_sampler {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t sampler_id;
   uint32_t flags;
   uint32_t mag_filter;
   uint32_t min_filter;
   uint32_t mipmap_mode;
   uint32_t addr_u, addr_v, addr_w;
   float    mip_lod_bias;
   uint32_t anisotropy_enable;
   float    max_anisotropy;
   uint32_t compare_enable;
   uint32_t compare_op;
   float    min_lod;
   float    max_lod;
   uint32_t border_color;
   uint32_t unnormalized_coords;
   /* Wave 3B: VK_EXT_custom_border_color */
   uint32_t has_custom_border;
   uint32_t custom_border_format;
   uint32_t custom_border_color[4];
   /* Audit: VK_EXT_sampler_filter_minmax & VK_EXT_border_color_swizzle */
   uint32_t ext_flags;         /* KVK_SAMP_FLAG_* */
   uint32_t reduction_mode;
   uint32_t border_swizzle_rgba[4];
   uint32_t border_srgb;
   uint32_t pad_samp;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_create_sampler) == 136, "kvk_op_create_sampler");

struct kvk_dsl_binding {
   uint32_t binding;
   uint32_t descriptor_type;
   uint32_t descriptor_count;
   uint32_t stage_flags;
   uint32_t immutable_sampler_offset; /* offset in trailing uint32_t sampler_ids, or 0xffffffff */
   uint32_t binding_flags;            /* VkDescriptorBindingFlags (Wave 3B) */
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_dsl_binding) == 24, "kvk_dsl_binding");

/* Followed by struct kvk_dsl_binding bindings[binding_count],
 * then uint32_t immutable_samplers[immutable_sampler_count]. */
struct kvk_op_create_dsl {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t dsl_id;
   uint32_t flags;
   uint32_t binding_count;
   uint32_t immutable_sampler_count;
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_create_dsl) == 32, "kvk_op_create_dsl");

struct kvk_push_const_range {
   uint32_t stage_flags;
   uint32_t offset;
   uint32_t size;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_push_const_range) == 12, "kvk_push_const_range");

/* Followed by uint32_t set_layouts[set_layout_count],
 * then struct kvk_push_const_range ranges[push_const_count]. */
struct kvk_op_create_pipeline_layout {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t layout_id;
   uint32_t flags;
   uint32_t set_layout_count;
   uint32_t push_const_count;
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_create_pipeline_layout) == 32, "kvk_op_create_pipeline_layout");

struct kvk_desc_pool_size {
   uint32_t type;
   uint32_t count;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_desc_pool_size) == 8, "kvk_desc_pool_size");

/* Followed by struct kvk_desc_pool_size sizes[pool_size_count]. */
struct kvk_op_create_desc_pool {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t pool_id;
   uint32_t flags;
   uint32_t max_sets;
   uint32_t pool_size_count;
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_create_desc_pool) == 32, "kvk_op_create_desc_pool");

struct kvk_op_reset_desc_pool {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t pool_id;
   uint32_t flags;
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_reset_desc_pool) == 24, "kvk_op_reset_desc_pool");

/* Followed by uint32_t set_layouts[count], then uint32_t set_ids[count],
 * and if has_var_counts != 0, uint32_t var_counts[count]. */
struct kvk_op_alloc_desc_sets {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t pool_id;
   uint32_t count;
   uint32_t has_var_counts;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_alloc_desc_sets) == 24, "kvk_op_alloc_desc_sets");

/* Followed by uint32_t set_ids[count]. */
struct kvk_op_free_desc_sets {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t pool_id;
   uint32_t count;
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_free_desc_sets) == 24, "kvk_op_free_desc_sets");

struct kvk_desc_img_info {
   uint32_t sampler_id;
   uint32_t image_view_id;
   uint32_t image_layout;
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_desc_img_info) == 16, "kvk_desc_img_info");

struct kvk_desc_buf_info {
   uint32_t buffer_id;
   uint32_t pad;
   struct kosm_u64 offset;
   struct kosm_u64 range;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_desc_buf_info) == 24, "kvk_desc_buf_info");

/* KVK_OP_UPDATE_DESC_SETS:
 * Followed by write_count packed entries, each:
 *   struct kvk_write_desc_set w;
 *   followed by payload according to w.payload_kind:
 *     0 = image:       w.descriptor_count * struct kvk_desc_img_info
 *     1 = buffer:      w.descriptor_count * struct kvk_desc_buf_info
 *     2 = texel_buf:   w.descriptor_count * uint32_t (buffer_view_id)
 * Followed by copy_count * struct kvk_copy_desc_set. */
struct kvk_write_desc_set {
   uint32_t dst_set;
   uint32_t dst_binding;
   uint32_t dst_array_element;
   uint32_t descriptor_count;
   uint32_t descriptor_type;
   uint32_t payload_kind;      /* 0=img, 1=buf, 2=texel_buf */
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_write_desc_set) == 24, "kvk_write_desc_set");

struct kvk_copy_desc_set {
   uint32_t src_set;
   uint32_t src_binding;
   uint32_t src_array_element;
   uint32_t dst_set;
   uint32_t dst_binding;
   uint32_t dst_array_element;
   uint32_t descriptor_count;
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_copy_desc_set) == 32, "kvk_copy_desc_set");

struct kvk_op_update_desc_sets {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t write_count;
   uint32_t copy_count;
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_update_desc_sets) == 24, "kvk_op_update_desc_sets");

/* Render pass creation */
struct kvk_att_desc {
   uint32_t flags;
   uint32_t format;
   uint32_t samples;
   uint32_t load_op;
   uint32_t store_op;
   uint32_t stencil_load_op;
   uint32_t stencil_store_op;
   uint32_t initial_layout;
   uint32_t final_layout;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_att_desc) == 36, "kvk_att_desc");

struct kvk_att_ref {
   uint32_t attachment;
   uint32_t layout;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_att_ref) == 8, "kvk_att_ref");

struct kvk_subpass_desc {
   uint32_t flags;
   uint32_t pipeline_bind_point;
   uint32_t input_count;
   uint32_t color_count;
   uint32_t has_resolve;
   uint32_t has_depth_stencil;
   uint32_t preserve_count;
   uint32_t pad;
   /* Inline in stream immediately after this subpass_desc:
    *   kvk_att_ref input[input_count];
    *   kvk_att_ref color[color_count];
    *   kvk_att_ref resolve[has_resolve ? color_count : 0];
    *   kvk_att_ref depth_stencil[has_depth_stencil ? 1 : 0];
    *   uint32_t    preserve[preserve_count]; */
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_subpass_desc) == 32, "kvk_subpass_desc");

struct kvk_subpass_dep {
   uint32_t src_subpass;
   uint32_t dst_subpass;
   uint32_t src_stage_mask;
   uint32_t dst_stage_mask;
   uint32_t src_access_mask;
   uint32_t dst_access_mask;
   uint32_t dependency_flags;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_subpass_dep) == 28, "kvk_subpass_dep");

/* Followed by:
 *   kvk_att_desc attachments[attachment_count];
 *   subpass_count variable-size subpass blocks (kvk_subpass_desc + refs);
 *   kvk_subpass_dep dependencies[dependency_count]; */
struct kvk_op_create_render_pass {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t rp_id;
   uint32_t flags;
   uint32_t attachment_count;
   uint32_t subpass_count;
   uint32_t dependency_count;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_create_render_pass) == 32, "kvk_op_create_render_pass");

/* Followed by:
 *   If !(flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT):
 *     uint32_t attachments[attachment_count];
 *   If (flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT):
 *     attachment_count variable kvk_fb_att_img_info blocks (each followed by view_formats[view_format_count]). */
struct kvk_fb_att_img_info {
   uint32_t flags;
   uint32_t usage;
   uint32_t width;
   uint32_t height;
   uint32_t layer_count;
   uint32_t view_format_count;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_fb_att_img_info) == 24, "kvk_fb_att_img_info");

struct kvk_op_create_framebuffer {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t fb_id;
   uint32_t flags;
   uint32_t rp_id;
   uint32_t attachment_count;
   uint32_t width;
   uint32_t height;
   uint32_t layers;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_create_framebuffer) == 40, "kvk_op_create_framebuffer");

/* KVK_OP_CREATE_RENDER_PASS2: full RenderPass2 wire format supporting
 * depth/stencil resolve, multiview, input aspectMask, separate stencil layouts,
 * and VkMemoryBarrier2 subpass dependencies. */
struct kvk_att_desc2 {
   uint32_t flags;
   uint32_t format;
   uint32_t samples;
   uint32_t load_op;
   uint32_t store_op;
   uint32_t stencil_load_op;
   uint32_t stencil_store_op;
   uint32_t initial_layout;
   uint32_t final_layout;
   uint32_t has_stencil_layout;
   uint32_t stencil_initial_layout;
   uint32_t stencil_final_layout;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_att_desc2) == 48, "kvk_att_desc2");

struct kvk_att_ref2 {
   uint32_t attachment;
   uint32_t layout;
   uint32_t aspect_mask;
   uint32_t has_stencil_layout;
   uint32_t stencil_layout;
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_att_ref2) == 24, "kvk_att_ref2");

struct kvk_subpass_desc2 {
   uint32_t flags;
   uint32_t pipeline_bind_point;
   uint32_t view_mask;
   uint32_t input_count;
   uint32_t color_count;
   uint32_t has_resolve;
   uint32_t has_depth_stencil;
   uint32_t has_ds_resolve;
   uint32_t depth_resolve_mode;
   uint32_t stencil_resolve_mode;
   uint32_t preserve_count;
   uint32_t pad;
   /* Inline immediately after:
    *   kvk_att_ref2 input[input_count];
    *   kvk_att_ref2 color[color_count];
    *   kvk_att_ref2 resolve[has_resolve ? color_count : 0];
    *   kvk_att_ref2 depth_stencil[has_depth_stencil ? 1 : 0];
    *   kvk_att_ref2 ds_resolve[has_ds_resolve ? 1 : 0];
    *   uint32_t     preserve[preserve_count]; */
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_subpass_desc2) == 48, "kvk_subpass_desc2");

struct kvk_subpass_dep2 {
   uint32_t src_subpass;
   uint32_t dst_subpass;
   uint32_t src_stage_mask;
   uint32_t dst_stage_mask;
   uint32_t src_access_mask;
   uint32_t dst_access_mask;
   uint32_t dependency_flags;
   int32_t  view_offset;
   uint32_t has_mem_barrier2;
   uint32_t pad;
   struct kosm_u64 src_stage2;
   struct kosm_u64 src_access2;
   struct kosm_u64 dst_stage2;
   struct kosm_u64 dst_access2;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_subpass_dep2) == 72, "kvk_subpass_dep2");

/* Followed by:
 *   kvk_att_desc2 attachments[attachment_count];
 *   subpass_count variable-size kvk_subpass_desc2 blocks;
 *   kvk_subpass_dep2 dependencies[dependency_count];
 *   uint32_t correlated_view_masks[correlated_view_mask_count]; */
struct kvk_op_create_render_pass2 {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t rp_id;
   uint32_t flags;
   uint32_t attachment_count;
   uint32_t subpass_count;
   uint32_t dependency_count;
   uint32_t correlated_view_mask_count;
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_create_render_pass2) == 40, "kvk_op_create_render_pass2");

/* Followed by uint32_t spirv_words[code_size / 4]. */
struct kvk_op_create_shader_module {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t mod_id;
   uint32_t flags;
   uint32_t code_size;         /* bytes (multiple of 4) */
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_create_shader_module) == 24, "kvk_op_create_shader_module");

/* Shader stage description (shared by graphics & compute pipelines).
 * Followed by:
 *   char name[name_padded_bytes] (NUL-terminated, padded to 4 B)
 *   kvk_spec_entry spec_entries[spec_entry_count]
 *   uint8_t spec_data[spec_data_padded_bytes] */
struct kvk_spec_entry {
   uint32_t constant_id;
   uint32_t offset;
   uint32_t size;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_spec_entry) == 12, "kvk_spec_entry");

struct kvk_shader_stage {
   uint32_t flags;
   uint32_t stage;             /* VkShaderStageFlagBits */
   uint32_t module_id;
   uint32_t name_padded_bytes; /* includes NUL, multiple of 4 */
   uint32_t spec_entry_count;
   uint32_t spec_data_bytes;   /* exact byte size; wire padded to 4 B */
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_shader_stage) == 24, "kvk_shader_stage");

struct kvk_vi_binding {
   uint32_t binding;
   uint32_t stride;
   uint32_t input_rate;
   uint32_t divisor;           /* 1 if no VkVertexInputBindingDivisorDescriptionEXT, else divisor */
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_vi_binding) == 16, "kvk_vi_binding");

struct kvk_vi_attr {
   uint32_t location;
   uint32_t binding;
   uint32_t format;
   uint32_t offset;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_vi_attr) == 16, "kvk_vi_attr");

struct kvk_viewport {
   float x, y, width, height, min_depth, max_depth;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_viewport) == 24, "kvk_viewport");

struct kvk_rect2d {
   int32_t x, y;
   uint32_t width, height;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_rect2d) == 16, "kvk_rect2d");

struct kvk_stencil_op_state {
   uint32_t fail_op, pass_op, depth_fail_op, compare_op;
   uint32_t compare_mask, write_mask, reference;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_stencil_op_state) == 28, "kvk_stencil_op_state");

struct kvk_blend_att {
   uint32_t blend_enable;
   uint32_t src_color, dst_color, color_op;
   uint32_t src_alpha, dst_alpha, alpha_op;
   uint32_t color_write_mask;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_blend_att) == 32, "kvk_blend_att");

/* KVK_OP_CREATE_GRAPHICS_PIPELINE: 1 flat self-contained pipeline record.
 * Variable sections follow in exact order:
 *   1. stage_count variable kvk_shader_stage blocks
 *   2. kvk_vi_binding vi_bindings[vi_binding_count]
 *   3. kvk_vi_attr    vi_attrs[vi_attr_count]
 *   4. kvk_viewport   viewports[has_viewports ? viewport_count : 0]
 *   5. kvk_rect2d     scissors[has_scissors ? scissor_count : 0]
 *   6. kvk_blend_att  blend_atts[blend_att_count]
 *   7. uint32_t       dyn_states[dyn_state_count]
 *   8. uint32_t       dyn_color_formats[dyn_color_att_count] (for dynamic rendering) */
struct kvk_op_create_graphics_pipeline {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t pipe_id;
   uint32_t flags;
   uint32_t layout_id;
   uint32_t rp_id;             /* 0 if dynamic rendering */
   uint32_t subpass;
   uint32_t stage_count;
   uint32_t vi_binding_count;
   uint32_t vi_attr_count;
   /* Input assembly */
   uint32_t topology;
   uint32_t primitive_restart_enable;
   /* Tessellation */
   uint32_t patch_control_points;
   /* Viewport state */
   uint32_t has_viewport_state;
   uint32_t viewport_count;
   uint32_t has_viewports;     /* 1 if static viewports array follows */
   uint32_t scissor_count;
   uint32_t has_scissors;      /* 1 if static scissors array follows */
   /* Rasterization */
   uint32_t depth_clamp_enable;
   uint32_t rasterizer_discard_enable;
   uint32_t polygon_mode;
   uint32_t cull_mode;
   uint32_t front_face;
   uint32_t depth_bias_enable;
   float    depth_bias_constant;
   float    depth_bias_clamp;
   float    depth_bias_slope;
   float    line_width;
   /* Multisample */
   uint32_t has_multisample_state;
   uint32_t rasterization_samples;
   uint32_t sample_shading_enable;
   float    min_sample_shading;
   uint32_t sample_mask;
   uint32_t has_sample_mask;
   uint32_t alpha_to_coverage;
   uint32_t alpha_to_one;
   /* Depth / stencil */
   uint32_t has_depth_stencil_state;
   uint32_t depth_test_enable;
   uint32_t depth_write_enable;
   uint32_t depth_compare_op;
   uint32_t depth_bounds_test_enable;
   uint32_t stencil_test_enable;
   struct kvk_stencil_op_state front;
   struct kvk_stencil_op_state back;
   float    min_depth_bounds;
   float    max_depth_bounds;
   /* Color blend */
   uint32_t has_color_blend_state;
   uint32_t logic_op_enable;
   uint32_t logic_op;
   uint32_t blend_att_count;
   float    blend_constants[4];
   /* Dynamic states */
   uint32_t dyn_state_count;
   /* Dynamic rendering (VkPipelineRenderingCreateInfo) */
   uint32_t dyn_view_mask;
   uint32_t dyn_color_att_count;
   uint32_t dyn_depth_format;
   uint32_t dyn_stencil_format;
   /* Wave 2 rasterization extensions */
   uint32_t has_provoking_vertex;
   uint32_t provoking_vertex_mode;
   /* Wave 3B pipeline pNext extensions */
   uint32_t has_depth_clip_enable;
   uint32_t depth_clip_enable;
   uint32_t has_depth_clip_neg1;
   uint32_t negative_one_to_one;
   uint32_t has_line_raster;
   uint32_t line_raster_mode;
   uint32_t stippled_line_enable;
   uint32_t line_stipple_factor;
   uint32_t line_stipple_pattern;
   uint32_t has_raster_stream;
   uint32_t rasterization_stream;
   uint32_t pipe_cache_id;
   /* Audit: VkPipelineCreateFlags2KHR & static VkPipelineColorWriteCreateInfoEXT */
   uint32_t has_flags2;
   struct kosm_u64 flags2;
   uint32_t has_color_write_enable;
   uint32_t color_write_enable_count;
   uint32_t color_write_enable_mask;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_create_graphics_pipeline) == 368, "kvk_op_create_graphics_pipeline");

/* KVK_OP_CREATE_DESC_TEMPLATE: followed by kvk_desc_template_entry[entry_count]. */
struct kvk_desc_template_entry {
   uint32_t dst_binding;
   uint32_t dst_array_element;
   uint32_t descriptor_count;
   uint32_t descriptor_type;
   uint32_t payload_kind;      /* 0=img, 1=buf, 2=texel_buf */
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_desc_template_entry) == 24, "kvk_desc_template_entry");

struct kvk_op_create_desc_template {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t tmpl_id;
   uint32_t dsl_id;
   uint32_t entry_count;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_create_desc_template) == 24, "kvk_op_create_desc_template");

/* KVK_OP_UPDATE_DESC_TEMPLATE: followed by packed per-entry payload in template order
 * (img: kvk_desc_img_info; buf: kvk_desc_buf_info; texel_buf: uint32_t view_id). */
struct kvk_op_update_desc_template {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t dst_set;
   uint32_t tmpl_id;
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_update_desc_template) == 24, "kvk_op_update_desc_template");

/* Followed by 1 variable kvk_shader_stage block. */
struct kvk_op_create_compute_pipeline {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t pipe_id;
   uint32_t flags;
   uint32_t layout_id;
   uint32_t pipe_cache_id;
   uint32_t has_flags2;
   struct kosm_u64 flags2;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_create_compute_pipeline) == 40, "kvk_op_create_compute_pipeline");

struct kvk_op_create_semaphore {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t sem_id;
   uint32_t sem_type;          /* VK_SEMAPHORE_TYPE_BINARY(0) or TIMELINE(1) */
   uint32_t pad;
   struct kosm_u64 initial_value;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_create_semaphore) == 32, "kvk_op_create_semaphore");

struct kvk_op_signal_semaphore {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t sem_id;
   struct kosm_u64 value;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_signal_semaphore) == 24, "kvk_op_signal_semaphore");

#define KVK_QP_FLAG_SHADOW              (1u << 0)

struct kvk_query_shadow_entry {
   uint64_t value;
   uint64_t done_commit;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_query_shadow_entry) == 16, "kvk_query_shadow_entry");

struct kvk_op_create_query_pool {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t pool_id;
   uint32_t flags;
   uint32_t query_type;
   uint32_t query_count;
   uint32_t pipeline_stats;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_create_query_pool) == 32, "kvk_op_create_query_pool");

struct kvk_op_create_query_pool_shadow {
   struct kvk_op_create_query_pool base;
   uint32_t shadow_region;
   uint32_t shadow_offset;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_create_query_pool_shadow) == 40, "kvk_op_create_query_pool_shadow");

struct kvk_op_get_query_results {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t pool_id;
   uint32_t first_query;
   uint32_t query_count;
   uint32_t data_size;
   uint32_t stride;
   uint32_t flags;
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_get_query_results) == 40, "kvk_op_get_query_results");

struct kvk_op_get_image_subres_layout {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t img_id;
   uint32_t aspect_mask;
   uint32_t mip_level;
   uint32_t array_layer;
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_get_image_subres_layout) == 32, "kvk_op_get_image_subres_layout");

struct kvk_reply_subres_layout {
   struct kvk_reply_hdr hdr;
   struct kosm_u64 offset;
   struct kosm_u64 size;
   struct kosm_u64 row_pitch;
   struct kosm_u64 array_pitch;
   struct kosm_u64 depth_pitch;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_reply_subres_layout) == 48, "kvk_reply_subres_layout");

/* ------------------------------------------------------------------------
 * Command-buffer stream records (compact 4-byte KVK_CMD_HDR)
 * ------------------------------------------------------------------------ */

struct kvk_cmd_jump {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_JUMP, 3, 0) */
   struct kosm_ref next;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_jump) == 12, "kvk_cmd_jump");

struct kvk_cmd_bind_pipeline {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_BIND_PIPELINE, 2, bind_point) */
   uint32_t pipe_id;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_bind_pipeline) == 8, "kvk_cmd_bind_pipeline");

/* Followed by uint32_t set_ids[set_count], uint32_t dyn_offsets[dyn_count]. */
struct kvk_cmd_bind_ds {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_BIND_DESC_SETS, words, bind_point) */
   uint32_t layout_id;
   uint8_t  first_set;
   uint8_t  set_count;
   uint16_t dyn_count;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_bind_ds) == 12, "kvk_cmd_bind_ds");

struct kvk_cmd_vb_entry {
   uint32_t buf_id;
   struct kosm_u64 offset;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_vb_entry) == 12, "kvk_cmd_vb_entry");

/* KVK_CMD_BIND_VERTEX_BUFFERS: hdr(arg = first_binding | (count << 5)),
 * followed by struct kvk_cmd_vb_entry entries[count]. */

struct kvk_cmd_bind_ib {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_BIND_INDEX_BUFFER, 4, index_type) */
   uint32_t buf_id;
   struct kosm_u64 offset;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_bind_ib) == 16, "kvk_cmd_bind_ib");

/* KVK_CMD_SET_VIEWPORT: hdr(arg = first | (count << 5)), kvk_viewport[count]. */
/* KVK_CMD_SET_SCISSOR:  hdr(arg = first | (count << 5)), kvk_rect2d[count]. */

/* Followed by payload padded to 4 B. */
struct kvk_cmd_push_constants {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_PUSH_CONSTANTS, words, 0) */
   uint32_t layout_id;
   uint32_t stage_flags;
   uint16_t offset;
   uint16_t size;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_push_constants) == 16, "kvk_cmd_push_constants");

struct kvk_clear_value {
   uint32_t u32[4];
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_clear_value) == 16, "kvk_clear_value");

/* Followed by kvk_clear_value clear_values[clear_count]. */
struct kvk_cmd_begin_rp {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_BEGIN_RENDER_PASS, words, contents) */
   uint32_t rp_id;
   uint32_t fb_id;
   struct kvk_rect2d area;
   uint32_t clear_count;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_begin_rp) == 32, "kvk_cmd_begin_rp");

struct kvk_rendering_att {
   uint32_t image_view_id;
   uint32_t image_layout;
   uint32_t resolve_mode;
   uint32_t resolve_view_id;
   uint32_t resolve_layout;
   uint32_t load_op;
   uint32_t store_op;
   struct kvk_clear_value clear_value;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_rendering_att) == 44, "kvk_rendering_att");

/* Followed by kvk_rendering_att colors[color_count],
 * optional depth (if has_depth), optional stencil (if has_stencil). */
struct kvk_cmd_begin_rendering {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_BEGIN_RENDERING, words, flags_lo) */
   uint32_t flags;
   struct kvk_rect2d area;
   uint32_t layer_count;
   uint32_t view_mask;
   uint8_t  color_count;
   uint8_t  has_depth;
   uint8_t  has_stencil;
   uint8_t  pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_begin_rendering) == 36, "kvk_cmd_begin_rendering");

struct kvk_cmd_draw {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_DRAW, 5, 0) */
   uint32_t vertex_count;
   uint32_t instance_count;
   uint32_t first_vertex;
   uint32_t first_instance;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_draw) == 20, "kvk_cmd_draw");

struct kvk_cmd_draw_indexed {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_DRAW_INDEXED, 6, 0) */
   uint32_t index_count;
   uint32_t instance_count;
   uint32_t first_index;
   int32_t  vertex_offset;
   uint32_t first_instance;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_draw_indexed) == 24, "kvk_cmd_draw_indexed");

struct kvk_cmd_draw_indirect {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_DRAW_[INDEXED_]INDIRECT, 6, 0) */
   uint32_t buf_id;
   struct kosm_u64 offset;
   uint32_t draw_count;
   uint32_t stride;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_draw_indirect) == 24, "kvk_cmd_draw_indirect");

struct kvk_cmd_dispatch {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_DISPATCH, 4, 0) */
   uint32_t x, y, z;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_dispatch) == 16, "kvk_cmd_dispatch");

struct kvk_cmd_dispatch_indirect {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_DISPATCH_INDIRECT, 4, 0) */
   uint32_t buf_id;
   struct kosm_u64 offset;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_dispatch_indirect) == 16, "kvk_cmd_dispatch_indirect");

struct kvk_buf_copy {
   struct kosm_u64 src_offset;
   struct kosm_u64 dst_offset;
   struct kosm_u64 size;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_buf_copy) == 24, "kvk_buf_copy");

/* Followed by kvk_buf_copy regions[count]. */
struct kvk_cmd_copy_buffer {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_COPY_BUFFER, words, count) */
   uint32_t src_buf;
   uint32_t dst_buf;
   uint32_t count;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_copy_buffer) == 16, "kvk_cmd_copy_buffer");

struct kvk_img_subres_layers {
   uint32_t aspect_mask;
   uint32_t mip_level;
   uint32_t base_array_layer;
   uint32_t layer_count;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_img_subres_layers) == 16, "kvk_img_subres_layers");

struct kvk_buf_img_copy {
   struct kosm_u64 buffer_offset;
   uint32_t buffer_row_length;
   uint32_t buffer_image_height;
   struct kvk_img_subres_layers subresource;
   int32_t  offset_x, offset_y, offset_z;
   uint32_t extent_w, extent_h, extent_d;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_buf_img_copy) == 56, "kvk_buf_img_copy");

/* Used for both KVK_CMD_COPY_BUFFER_TO_IMAGE and KVK_CMD_COPY_IMAGE_TO_BUFFER.
 * Followed by kvk_buf_img_copy regions[count]. */
struct kvk_cmd_copy_buf_img {
   uint32_t hdr;               /* KVK_CMD_HDR(op, words, count) */
   uint32_t buf_id;
   uint32_t img_id;
   uint32_t img_layout;
   uint32_t count;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_copy_buf_img) == 20, "kvk_cmd_copy_buf_img");

struct kvk_img_copy {
   struct kvk_img_subres_layers src_subresource;
   int32_t  src_x, src_y, src_z;
   struct kvk_img_subres_layers dst_subresource;
   int32_t  dst_x, dst_y, dst_z;
   uint32_t extent_w, extent_h, extent_d;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_img_copy) == 68, "kvk_img_copy");

struct kvk_cmd_copy_image {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_COPY_IMAGE, words, count) */
   uint32_t src_img;
   uint32_t src_layout;
   uint32_t dst_img;
   uint32_t dst_layout;
   uint32_t count;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_copy_image) == 24, "kvk_cmd_copy_image");

struct kvk_img_blit {
   struct kvk_img_subres_layers src_subresource;
   int32_t src_off[2][3];
   struct kvk_img_subres_layers dst_subresource;
   int32_t dst_off[2][3];
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_img_blit) == 80, "kvk_img_blit");

struct kvk_cmd_blit_image {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_BLIT_IMAGE, words, filter) */
   uint32_t src_img;
   uint32_t src_layout;
   uint32_t dst_img;
   uint32_t dst_layout;
   uint32_t count;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_blit_image) == 24, "kvk_cmd_blit_image");

struct kvk_cmd_fill_buffer {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_FILL_BUFFER, 7, 0) */
   uint32_t buf_id;
   struct kosm_u64 offset;
   struct kosm_u64 size;
   uint32_t data;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_fill_buffer) == 28, "kvk_cmd_fill_buffer");

/* Followed by padded data bytes (multiple of 4). */
struct kvk_cmd_update_buffer {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_UPDATE_BUFFER, words, 0) */
   uint32_t buf_id;
   struct kosm_u64 offset;
   uint32_t data_size;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_update_buffer) == 20, "kvk_cmd_update_buffer");

struct kvk_mem_barrier {
   uint32_t src_access;
   uint32_t dst_access;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_mem_barrier) == 8, "kvk_mem_barrier");

struct kvk_buf_barrier {
   uint32_t src_access;
   uint32_t dst_access;
   uint32_t src_queue_family;
   uint32_t dst_queue_family;
   uint32_t buf_id;
   struct kosm_u64 offset;
   struct kosm_u64 size;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_buf_barrier) == 36, "kvk_buf_barrier");

struct kvk_img_barrier {
   uint32_t src_access;
   uint32_t dst_access;
   uint32_t old_layout;
   uint32_t new_layout;
   uint32_t src_queue_family;
   uint32_t dst_queue_family;
   uint32_t img_id;
   uint32_t aspect_mask;
   uint32_t base_mip_level;
   uint32_t level_count;
   uint32_t base_array_layer;
   uint32_t layer_count;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_img_barrier) == 48, "kvk_img_barrier");

/* Followed by mem_barriers[mem_count], buf_barriers[buf_count], img_barriers[img_count]. */
struct kvk_cmd_pipeline_barrier {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_PIPELINE_BARRIER, words, 0) */
   uint32_t src_stage_mask;
   uint32_t dst_stage_mask;
   uint32_t dep_flags;
   uint16_t mem_count;
   uint16_t buf_count;
   uint16_t img_count;
   uint16_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_pipeline_barrier) == 24, "kvk_cmd_pipeline_barrier");

struct kvk_cmd_clear_color {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_CLEAR_COLOR_IMAGE, words, range_count) */
   uint32_t img_id;
   uint32_t img_layout;
   struct kvk_clear_value color;
   uint32_t range_count;
   /* followed by range_count * {aspect, base_mip, level_cnt, base_layer, layer_cnt} (20 B each) */
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_clear_color) == 32, "kvk_cmd_clear_color");

struct kvk_subres_range {
   uint32_t aspect_mask;
   uint32_t base_mip_level;
   uint32_t level_count;
   uint32_t base_array_layer;
   uint32_t layer_count;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_subres_range) == 20, "kvk_subres_range");

struct kvk_cmd_query {
   uint32_t hdr;               /* KVK_CMD_HDR(op, 4, flags_or_stage) */
   uint32_t pool_id;
   uint32_t first_query;
   uint32_t count_or_stage;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_query) == 16, "kvk_cmd_query");

/* Wave 2 multi-draw & synchronization2 stream records */
struct kvk_multi_draw_info {
   int32_t  first_vertex;
   uint32_t vertex_count;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_multi_draw_info) == 8, "kvk_multi_draw_info");

/* Followed by kvk_multi_draw_info draws[draw_count]. */
struct kvk_cmd_draw_multi {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_DRAW_MULTI_EXT, words, 0) */
   uint32_t draw_count;
   uint32_t instance_count;
   uint32_t first_instance;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_draw_multi) == 16, "kvk_cmd_draw_multi");

struct kvk_multi_draw_indexed_info {
   uint32_t first_index;
   uint32_t index_count;
   int32_t  vertex_offset;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_multi_draw_indexed_info) == 12, "kvk_multi_draw_indexed_info");

/* Followed by kvk_multi_draw_indexed_info draws[draw_count]. */
struct kvk_cmd_draw_multi_indexed {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_DRAW_MULTI_INDEXED_EXT, words, has_common_voff) */
   uint32_t draw_count;
   uint32_t instance_count;
   uint32_t first_instance;
   int32_t  common_vertex_offset;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_draw_multi_indexed) == 20, "kvk_cmd_draw_multi_indexed");

struct kvk_mem_barrier2 {
   struct kosm_u64 src_stage;
   struct kosm_u64 src_access;
   struct kosm_u64 dst_stage;
   struct kosm_u64 dst_access;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_mem_barrier2) == 32, "kvk_mem_barrier2");

struct kvk_buf_barrier2 {
   struct kosm_u64 src_stage;
   struct kosm_u64 src_access;
   struct kosm_u64 dst_stage;
   struct kosm_u64 dst_access;
   uint32_t src_queue_family;
   uint32_t dst_queue_family;
   uint32_t buf_id;
   uint32_t pad;
   struct kosm_u64 offset;
   struct kosm_u64 size;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_buf_barrier2) == 64, "kvk_buf_barrier2");

struct kvk_img_barrier2 {
   struct kosm_u64 src_stage;
   struct kosm_u64 src_access;
   struct kosm_u64 dst_stage;
   struct kosm_u64 dst_access;
   uint32_t old_layout;
   uint32_t new_layout;
   uint32_t src_queue_family;
   uint32_t dst_queue_family;
   uint32_t img_id;
   uint32_t aspect_mask;
   uint32_t base_mip_level;
   uint32_t level_count;
   uint32_t base_array_layer;
   uint32_t layer_count;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_img_barrier2) == 72, "kvk_img_barrier2");

/* Followed by mem2[mem_count], buf2[buf_count], img2[img_count]. */
struct kvk_cmd_pipeline_barrier2 {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_PIPELINE_BARRIER2, words, 0) */
   uint32_t dep_flags;
   uint16_t mem_count;
   uint16_t buf_count;
   uint16_t img_count;
   uint16_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_pipeline_barrier2) == 16, "kvk_cmd_pipeline_barrier2");

/* ------------------------------------------------------------------------
 * Wave 3B control ops & command-buffer stream records
 * ------------------------------------------------------------------------ */

struct kvk_op_reset_query_pool {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t pool_id;
   uint32_t first_query;
   uint32_t query_count;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_reset_query_pool) == 24, "kvk_op_reset_query_pool");

struct kvk_op_create_event {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t event_id;
   uint32_t flags;
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_create_event) == 24, "kvk_op_create_event");

/* Followed by initial_data[initial_data_size] padded to 4 B. */
struct kvk_op_create_pipeline_cache {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t cache_id;
   uint32_t flags;
   uint32_t initial_data_size;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_create_pipeline_cache) == 24, "kvk_op_create_pipeline_cache");

struct kvk_op_get_pipeline_cache_data {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t cache_id;
   uint32_t max_bytes;         /* 0 = query size only */
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_get_pipeline_cache_data) == 24, "kvk_op_get_pipeline_cache_data");

/* KVK_CMD_BIND_VERTEX_BUFFERS2: hdr(arg = first_binding | (count << 5)),
 * followed by struct kvk_cmd_vb2_entry entries[count]. */
struct kvk_cmd_vb2_entry {
   uint32_t buf_id;
   uint32_t flags;             /* bit 0 = has_size, bit 1 = has_stride */
   struct kosm_u64 offset;
   struct kosm_u64 size;
   struct kosm_u64 stride;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_vb2_entry) == 32, "kvk_cmd_vb2_entry");

/* Single-uint32 dynamic state setter (hdr(arg = 0), val) — or hdr(arg = val) 1-word!
 * For KVK_CMD_SET_STENCIL_OP: 24 B (6 words). */
struct kvk_cmd_set_stencil_op {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_SET_STENCIL_OP, 6, face_mask) */
   uint32_t fail_op;
   uint32_t pass_op;
   uint32_t depth_fail_op;
   uint32_t compare_op;
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_set_stencil_op) == 24, "kvk_cmd_set_stencil_op");

struct kvk_cmd_set_line_stipple {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_SET_LINE_STIPPLE, 3, 0) */
   uint32_t factor;
   uint32_t pattern;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_set_line_stipple) == 12, "kvk_cmd_set_line_stipple");

struct kvk_color_blend_eq {
   uint32_t src_color, dst_color, color_op;
   uint32_t src_alpha, dst_alpha, alpha_op;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_color_blend_eq) == 24, "kvk_color_blend_eq");

/* KVK_CMD_SET_COLOR_BLEND_EQUATION: hdr(arg = first | (count << 5)), kvk_color_blend_eq[count]. */
/* KVK_CMD_SET_COLOR_BLEND_ENABLE:   hdr(arg = first | (count << 5)), uint32_t enables[count]. */
/* KVK_CMD_SET_COLOR_WRITE_MASK:     hdr(arg = first | (count << 5)), uint32_t masks[count]. */
/* KVK_CMD_SET_COLOR_WRITE_ENABLE:   hdr(arg = count), uint32_t enables[count]. */

/* KVK_CMD_PUSH_DESCRIPTOR_SET: followed by write_count packed kvk_write_desc_set + payloads
 * (identical packing to KVK_OP_UPDATE_DESC_SETS). */
struct kvk_cmd_push_desc_set {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_PUSH_DESCRIPTOR_SET, words, bind_point) */
   uint32_t layout_id;
   uint32_t set;
   uint32_t write_count;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_push_desc_set) == 16, "kvk_cmd_push_desc_set");

/* KVK_CMD_PUSH_DESCRIPTOR_SET_WITH_TEMPLATE: followed by packed template payload
 * (identical to KVK_OP_UPDATE_DESC_TEMPLATE). */
struct kvk_cmd_push_desc_template {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_PUSH_DESCRIPTOR_SET_WITH_TEMPLATE, words, 0) */
   uint32_t tmpl_id;
   uint32_t layout_id;
   uint32_t set;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_push_desc_template) == 16, "kvk_cmd_push_desc_template");

/* KVK_CMD_BIND_XFB_BUFFERS: hdr(arg = first | (count << 5)), followed by kvk_xfb_buf[count]. */
struct kvk_xfb_buf {
   uint32_t buf_id;
   uint32_t has_size;
   struct kosm_u64 offset;
   struct kosm_u64 size;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_xfb_buf) == 24, "kvk_xfb_buf");

/* KVK_CMD_BEGIN_XFB / KVK_CMD_END_XFB: hdr(arg = first | (count << 5)),
 * followed by kvk_xfb_counter[count]. */
struct kvk_xfb_counter {
   uint32_t buf_id;            /* 0 = VK_NULL_HANDLE */
   uint32_t pad;
   struct kosm_u64 offset;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_xfb_counter) == 16, "kvk_xfb_counter");

struct kvk_cmd_draw_indirect_byte_count {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_DRAW_INDIRECT_BYTE_COUNT, 7, 0) */
   uint32_t instance_count;
   uint32_t first_instance;
   uint32_t counter_buf_id;
   struct kosm_u64 counter_offset;
   uint32_t counter_offset_sub;
   uint32_t vertex_stride;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_draw_indirect_byte_count) == 32, "kvk_cmd_draw_indirect_byte_count");

struct kvk_cmd_query_indexed {
   uint32_t hdr;               /* KVK_CMD_HDR(op, 5, flags) */
   uint32_t pool_id;
   uint32_t query;
   uint32_t index;
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_query_indexed) == 20, "kvk_cmd_query_indexed");

struct kvk_clear_att {
   uint32_t aspect_mask;
   uint32_t color_attachment;
   struct kvk_clear_value clear_value;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_clear_att) == 24, "kvk_clear_att");

struct kvk_clear_rect {
   struct kvk_rect2d rect;
   uint32_t base_array_layer;
   uint32_t layer_count;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_clear_rect) == 24, "kvk_clear_rect");

/* Followed by kvk_clear_att atts[att_count], kvk_clear_rect rects[rect_count]. */
struct kvk_cmd_clear_attachments {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_CLEAR_ATTACHMENTS, words, 0) */
   uint32_t att_count;
   uint32_t rect_count;
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_clear_attachments) == 16, "kvk_cmd_clear_attachments");

struct kvk_cmd_draw_indirect_count {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_DRAW_[INDEXED_]INDIRECT_COUNT, 9, 0) */
   uint32_t buf_id;
   struct kosm_u64 offset;
   uint32_t count_buf_id;
   struct kosm_u64 count_offset;
   uint32_t max_draw_count;
   uint32_t stride;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_draw_indirect_count) == 36, "kvk_cmd_draw_indirect_count");

struct kvk_cmd_copy_query_results {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_COPY_QUERY_POOL_RESULTS, 9, flags) */
   uint32_t pool_id;
   uint32_t first_query;
   uint32_t query_count;
   uint32_t dst_buf_id;
   struct kosm_u64 dst_offset;
   struct kosm_u64 stride;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_copy_query_results) == 36, "kvk_cmd_copy_query_results");

struct kvk_cmd_event {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_SET/RESET_EVENT, 3, 0) */
   uint32_t event_id;
   uint32_t stage_mask;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_event) == 12, "kvk_cmd_event");

/* KVK_CMD_WAIT_EVENTS: followed by uint32_t event_ids[event_count],
 * mem_barriers[mem_count], buf_barriers[buf_count], img_barriers[img_count]. */
struct kvk_cmd_wait_events {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_WAIT_EVENTS, words, 0) */
   uint32_t src_stage_mask;
   uint32_t dst_stage_mask;
   uint16_t event_count;
   uint16_t mem_count;
   uint16_t buf_count;
   uint16_t img_count;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_wait_events) == 20, "kvk_cmd_wait_events");

/* Audit additions: CPU VkEvent control, DispatchBase, BindIndexBuffer2, BeginRenderPassExt */
struct kvk_op_event_ctrl {
   struct kvk_rec_hdr hdr;
   uint32_t dev_id;
   uint32_t event_id;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_op_event_ctrl) == 16, "kvk_op_event_ctrl");

struct kvk_cmd_dispatch_base {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_DISPATCH_BASE, 7, 0) */
   uint32_t base_x, base_y, base_z;
   uint32_t count_x, count_y, count_z;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_dispatch_base) == 28, "kvk_cmd_dispatch_base");

struct kvk_cmd_bind_ib2 {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_BIND_INDEX_BUFFER2, 7, 0) */
   uint32_t buf_id;
   uint32_t index_type;        /* full 32-bit VkIndexType */
   struct kosm_u64 offset;
   struct kosm_u64 size;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_bind_ib2) == 28, "kvk_cmd_bind_ib2");

/* Followed by kvk_clear_value clear_values[clear_count],
 * then uint32_t attachment_views[attachment_view_count] (for imageless FB). */
struct kvk_cmd_begin_rp_ext {
   uint32_t hdr;               /* KVK_CMD_HDR(KVK_CMD_BEGIN_RENDER_PASS_EXT, words, contents) */
   uint32_t rp_id;
   uint32_t fb_id;
   struct kvk_rect2d area;
   uint32_t clear_count;
   uint32_t attachment_view_count;
};
KOSM_STATIC_ASSERT(sizeof(struct kvk_cmd_begin_rp_ext) == 36, "kvk_cmd_begin_rp_ext");

#endif /* KOSM_VK_PROTO_H */
