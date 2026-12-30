/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#ifndef KS_PRIVATE_H
#define KS_PRIVATE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include <vulkan/vk_icd.h>
#include <vulkan/vulkan.h>

#include "c11/threads.h"
#include "util/list.h"
#include "util/macros.h"
#include "util/u_atomic.h"
#include "util/u_dynarray.h"
#include "util/u_math.h"
#include "util/vma.h"

#include "vk_alloc.h"
#include "vk_device.h"
#include "vk_instance.h"
#include "vk_log.h"
#include "vk_object.h"
#include "vk_physical_device.h"
#include "vk_queue.h"
#include "vk_util.h"
#include "wsi_common.h"

#include "kosm_drm.h"
#include "kosm_vk_proto.h"
#include "ks_ring_helpers.h"
#include "ks_entrypoints.h"

#define KS_LOAD_ACQ(p)     __atomic_load_n((p), __ATOMIC_ACQUIRE)
#define KS_STORE_REL(p, v) __atomic_store_n((p), (v), __ATOMIC_RELEASE)
#define KS_FULL_BARRIER()  __atomic_thread_fence(__ATOMIC_SEQ_CST)
#define KS_FROM_HANDLE     VK_FROM_HANDLE

#define KS_RING_SIZE             262144u
#define KS_VALUES_COUNT          4096u
#define KS_EVENTS_COUNT          4096u
#define KS_COMPL_COUNT           1024u
#define KS_REPLY_REGION_SIZE     (2u * 1024u * 1024u)
#define KS_QUERY_SHADOW_SIZE     (1024u * 1024u)
#define KS_QUERY_SHADOW_MAX      16384u
#define KS_QUERY_STATE_RESET     0u
#define KS_QUERY_STATE_WRITTEN   1u

#define KS_SMALL_CHUNK_SIZE            (4u * 1024u)
#define KS_SMALL_SLAB_CHUNKS           512u
#define KS_SMALL_STREAM_SLAB_SIZE      (KS_SMALL_CHUNK_SIZE * KS_SMALL_SLAB_CHUNKS)
#define KS_MAX_SMALL_STREAM_SLABS_SOFT 4u

#define KS_CHUNK_SIZE                  (128u * 1024u)
#define KS_CHUNK_TAIL_RESERVE          16u
#define KS_SLAB_CHUNKS                 32u
#define KS_STREAM_SLAB_SIZE            (KS_CHUNK_SIZE * KS_SLAB_CHUNKS)
#define KS_SLAB_MASK_WORDS_MAX         8u

static_assert(KS_SLAB_CHUNKS <= KS_SLAB_MASK_WORDS_MAX * 64u,
              "KS_SLAB_CHUNKS exceeds slab bitmap capacity");
static_assert(KS_SMALL_SLAB_CHUNKS <= KS_SLAB_MASK_WORDS_MAX * 64u,
              "KS_SMALL_SLAB_CHUNKS exceeds slab bitmap capacity");
static_assert(KS_SMALL_CHUNK_SIZE > KS_CHUNK_TAIL_RESERVE,
              "KS_SMALL_CHUNK_SIZE must exceed tail reserve");
static_assert((KS_SMALL_STREAM_SLAB_SIZE % KOSM_HOST_PAGE) == 0u,
              "KS_SMALL_STREAM_SLAB_SIZE must be host-page aligned");

#define KS_MEM_SLAB_SIZE         (16u * 1024u * 1024u)
#define KS_MEM_SLAB_ALIGN        16384u
#define KS_MEM_SLAB_VMA_BASE     16384ull

#define KS_MAX_INLINE_CALL_BYTES 960u
#define KS_MAX_RING_RECORD_BYTES 1020u

#define KS_BATCH_CAP             16384u
#define KS_BATCH_FLUSH_THRESHOLD 12288u
#define KS_MAX_STREAM_SLABS_SOFT 4u

#define KS_API_VERSION           VK_MAKE_API_VERSION(0, 1, 3, 296)

#ifndef DRM_FORMAT_MOD_LINEAR
#define DRM_FORMAT_MOD_LINEAR    0ull
#endif

static inline uint32_t
ks_surface_pitch_aligned(uint32_t width, uint32_t align_B)
{
   uint32_t a = align_B >= 16u ? align_B : 16u;
   uint32_t raw = (width ? width : 1u) * 4u;
   return align(raw, a);
}

static inline uint32_t
ks_surface_pitch(uint32_t width)
{
   return ks_surface_pitch_aligned(width, 16u);
}

static inline bool
ks_is_surface_format(VkFormat format)
{
   return format == VK_FORMAT_B8G8R8A8_UNORM ||
          format == VK_FORMAT_B8G8R8A8_SRGB ||
          format == VK_FORMAT_R8G8B8A8_UNORM ||
          format == VK_FORMAT_R8G8B8A8_SRGB;
}

struct ks_retired_chunk {
   struct list_head link;
   struct ks_stream_slab *slab;
   uint32_t idx;
   uint64_t ring_pos;
};

struct ks_stream_slab {
   struct list_head link;
   uint32_t region_id;
   uint32_t serial;
   uint8_t *cpu;
   uint32_t size;
   uint32_t chunk_size;
   uint32_t chunk_count;
   uint32_t free_count;
   uint32_t mask_words;
   bool is_small;
   uint64_t free_mask[KS_SLAB_MASK_WORDS_MAX];
   struct ks_retired_chunk retired_nodes[];
};

struct ks_chunk_ref {
   struct ks_stream_slab *slab;
   uint32_t idx;
   uint32_t region_id;
   uint32_t offset;
   uint32_t size;
   uint8_t *cpu;
};

struct ks_retired_region {
   struct list_head link;
   uint32_t region_id;
   uint32_t serial;
   void *cpu;
   uint64_t size;
   uint64_t ring_pos;
};

struct ks_ctx {
   int drm_fd;
   uint32_t render_major;
   uint32_t render_minor;

   const struct kosm_device_page *page;
   size_t page_size;
   uint8_t *block;
   size_t block_size;
   volatile uint32_t *doorbell;
   size_t doorbell_size;

   struct kosm_ctx_header *hdr;
   uint8_t *ring;
   uint32_t ring_size;
   struct kosm_completion *compl;
   uint32_t compl_count;
   struct kosm_value_slot *values;
   uint32_t values_count;
   uint64_t *events;
   uint32_t events_count;
   struct kosm_region_slot *regions;
   uint32_t regions_count;

   mtx_t ring_lock;
   uint64_t head;
   uint64_t published_head;
   uint64_t cached_tail;
   uint32_t unpublished;
   bool vk_split_active;
   bool lost;
   bool lost_logged;

   mtx_t batch_lock;
   uint8_t batch_buf[KS_BATCH_CAP];
   uint32_t batch_len;

   uint32_t fence_info_unavail;

   mtx_t sync_lock;
   uint32_t reply_region;
   uint32_t reply_serial;
   uint8_t *reply_cpu;
   uint32_t reply_size;
   uint32_t next_sync_slot;
   uint32_t sync_serial;

   mtx_t stream_lock;
   struct list_head stream_slabs;
   uint32_t stream_slab_count;
   struct list_head retired_chunks;
   struct list_head small_stream_slabs;
   uint32_t small_stream_slab_count;
   struct list_head retired_small_chunks;
   struct list_head retired_regions;

   mtx_t id_lock;
   uint32_t next_id;
   struct util_dynarray free_ids;

   mtx_t event_lock;
   uint32_t next_event_slot;
   uint32_t usable_event_slots;
   struct util_dynarray free_event_slots;

   mtx_t query_shadow_lock;
   uint32_t query_shadow_region;
   uint32_t query_shadow_serial;
   uint8_t *query_shadow_cpu;
   uint64_t query_shadow_size;
   struct util_vma_heap query_shadow_vma;
   bool query_shadow_ready;
   struct ks_query_stats *query_stats;
};

struct ks_instance {
   struct vk_instance vk;
};

struct ks_physical_device {
   struct vk_physical_device vk;
   struct ks_instance *instance;
   struct ks_ctx ctx;
   struct wsi_device wsi_device;

   VkPhysicalDeviceProperties props;
   VkPhysicalDeviceFeatures features_1_0;
   struct kvk_format_props format_props[KVK_FORMAT_PROPS_COUNT];
   uint32_t format_props_count;
   struct kvk_ext_format_props ext_format_props[KVK_EXT_FORMAT_PROPS_MAX];
   uint32_t ext_format_props_count;
   struct vk_device_extension_table host_extensions;

   uint32_t queue_family_count;
   VkQueueFamilyProperties queue_family_props;

   uint32_t buffer_align;
   uint64_t device_local_heap_size;
   uint64_t host_visible_heap_size;
   uint32_t max_multi_draw_count;
   uint32_t ext_feature_bits;
   uint32_t ext_feature_bits2;
   uint32_t ext_feature_bits3;
   uint32_t max_xfb_streams;
   uint32_t max_xfb_buffers;
   uint32_t max_push_descriptors;
   uint32_t wsi_linear_align_B;
   uint64_t max_buffer_size;
   uint32_t max_custom_border_samplers;
   uint64_t heap_usage[2];
};

struct ks_mem_slab {
   struct list_head link;
   uint32_t mem_id;
   uint32_t region_id;
   uint32_t region_serial;
   uint8_t *cpu;
   uint64_t size;
   struct util_vma_heap vma;
   uint32_t alloc_count;
};

struct ks_device;

struct ks_queue {
   struct vk_queue vk;
   struct ks_device *dev;
   uint32_t id;
   uint32_t queue_index;
   uint64_t commit_no;
};

struct ks_device {
   struct vk_device vk;
   struct ks_physical_device *pdev;
   struct ks_ctx *ctx;
   uint32_t id;

   uint32_t queue_count;
   struct ks_queue *queues;

   mtx_t slab_lock;
   struct list_head mem_slabs;
};

struct ks_device_memory {
   struct vk_object_base base;
   uint32_t id;
   uint32_t memory_type_index;
   uint64_t size;

   bool is_slab;
   struct ks_mem_slab *slab;
   uint64_t slab_offset;

   bool is_surface;
   uint32_t gem_handle;
   uint64_t surface_map_offset;

   uint32_t region_id;
   uint32_t region_serial;
   uint8_t *cpu;
   uint64_t region_size;
};

struct ks_buffer {
   struct vk_object_base base;
   uint32_t id;
   uint64_t size;
   VkBufferUsageFlags usage;
   VkBufferCreateFlags flags;
   uint64_t bda;
};

struct ks_buffer_view {
   struct vk_object_base base;
   uint32_t id;
};

struct ks_image {
   struct vk_object_base base;
   uint32_t id;
   VkFormat format;
   VkImageType image_type;
   VkExtent3D extent;
   uint32_t mip_levels;
   uint32_t array_layers;
   VkSampleCountFlagBits samples;
   VkImageTiling tiling;
   VkImageUsageFlags usage;
   bool is_wsi_surface;
   uint32_t wsi_pitch_B;
   bool has_mem_reqs;
   VkMemoryRequirements mem_reqs;
};

struct ks_image_view {
   struct vk_object_base base;
   uint32_t id;
};

struct ks_sampler {
   struct vk_object_base base;
   uint32_t id;
};

struct ks_descriptor_set_layout {
   struct vk_object_base base;
   uint32_t id;
   uint32_t total_descs;
   uint64_t non_var_bytes;
   uint32_t var_stride;
   bool has_mutable;
   uint64_t imm_sampler_mask[4];
};

struct ks_pipeline_layout {
   struct vk_object_base base;
   uint32_t id;
   uint32_t set_count;
   uint64_t set_imm_masks[32][4];
};

struct ks_descriptor_pool {
   struct vk_object_base base;
   uint32_t id;
   VkDescriptorPoolCreateFlags flags;
   uint32_t max_sets;
   uint32_t alloc_sets;
   uint32_t ever_freed_sets;
   uint32_t total_descs;
   uint32_t used_descs;
   uint64_t capacity_bytes;
   uint64_t used_bytes;
   bool has_mutable;
   struct list_head sets;
};

struct ks_descriptor_set {
   struct vk_object_base base;
   struct list_head pool_link;
   uint32_t id;
   uint32_t desc_count;
   uint64_t size_bytes;
   uint64_t imm_sampler_mask[4];
};

struct ks_descriptor_update_template {
   struct vk_object_base base;
   uint32_t id;
   VkPipelineBindPoint bind_point;
   uint32_t entry_count;
   VkDescriptorUpdateTemplateEntry *entries;
   uint64_t imm_sampler_mask[4];
};

struct ks_render_pass {
   struct vk_object_base base;
   uint32_t id;
};

struct ks_framebuffer {
   struct vk_object_base base;
   uint32_t id;
};

struct ks_shader_module {
   struct vk_object_base base;
   uint32_t id;
};

struct ks_pipeline_cache {
   struct vk_object_base base;
   uint32_t id;
};

struct ks_pipeline {
   struct vk_object_base base;
   uint32_t id;
};

struct ks_command_pool {
   struct vk_object_base base;
   VkCommandPoolCreateFlags flags;
   struct list_head cmd_buffers;
};

struct ks_query_pool;

struct ks_cb_query_op {
   struct ks_query_pool *pool;
   uint32_t first_query;
   uint32_t query_count;
   uint8_t is_reset;
};

struct ks_command_buffer {
   struct vk_object_base base;
   struct list_head pool_link;
   struct ks_device *dev;
   struct ks_command_pool *pool;
   VkCommandBufferLevel level;
   VkCommandBufferUsageFlags usage_flags;

   struct ks_chunk_ref *chunks;
   uint32_t chunk_count;
   uint32_t chunk_cap;
   uint32_t *cur;
   uint32_t *end;

   struct util_dynarray query_ops;
   uint32_t cur_view_count;

   uint64_t last_submit_pos;
   bool used_in_primary;
   bool recording;
   bool ended;
   bool oom;
};

struct ks_fence {
   struct vk_object_base base;
   uint32_t event_slot;
   uint64_t target_val;
   uint32_t last_queue_idx;
   uint64_t last_commit_no;
   bool has_temp_sync_fd;
   int temp_sync_fd;
};

struct ks_semaphore {
   struct vk_object_base base;
   uint32_t id;
   VkSemaphoreType type;
   uint32_t event_slot;
   VkExternalSemaphoreHandleTypeFlags export_handle_types;
   uint32_t last_queue_idx;
   uint64_t last_commit_no;
   bool has_temp_sync_fd;
   int temp_sync_fd;
};

struct ks_event {
   struct vk_object_base base;
   uint32_t id;
   uint32_t signaled;
};

struct ks_query_pool {
   struct vk_object_base base;
   uint32_t id;
   VkQueryType query_type;
   uint32_t query_count;
   uint32_t values_per_query;
   const char *shadow_miss;

   mtx_t lock;
   struct kvk_query_shadow_entry *shadow;
   uint32_t shadow_offset;
   uint32_t shadow_bytes;
   uint64_t *written_commit;
   uint8_t *written_queue;
   uint8_t *query_state;
};

VK_DEFINE_HANDLE_CASTS(ks_instance, vk.base, VkInstance, VK_OBJECT_TYPE_INSTANCE)
VK_DEFINE_HANDLE_CASTS(ks_physical_device, vk.base, VkPhysicalDevice, VK_OBJECT_TYPE_PHYSICAL_DEVICE)
VK_DEFINE_HANDLE_CASTS(ks_device, vk.base, VkDevice, VK_OBJECT_TYPE_DEVICE)
VK_DEFINE_HANDLE_CASTS(ks_queue, vk.base, VkQueue, VK_OBJECT_TYPE_QUEUE)
VK_DEFINE_HANDLE_CASTS(ks_command_buffer, base, VkCommandBuffer, VK_OBJECT_TYPE_COMMAND_BUFFER)

VK_DEFINE_NONDISP_HANDLE_CASTS(ks_device_memory, base, VkDeviceMemory, VK_OBJECT_TYPE_DEVICE_MEMORY)
VK_DEFINE_NONDISP_HANDLE_CASTS(ks_buffer, base, VkBuffer, VK_OBJECT_TYPE_BUFFER)
VK_DEFINE_NONDISP_HANDLE_CASTS(ks_buffer_view, base, VkBufferView, VK_OBJECT_TYPE_BUFFER_VIEW)
VK_DEFINE_NONDISP_HANDLE_CASTS(ks_image, base, VkImage, VK_OBJECT_TYPE_IMAGE)
VK_DEFINE_NONDISP_HANDLE_CASTS(ks_image_view, base, VkImageView, VK_OBJECT_TYPE_IMAGE_VIEW)
VK_DEFINE_NONDISP_HANDLE_CASTS(ks_sampler, base, VkSampler, VK_OBJECT_TYPE_SAMPLER)
VK_DEFINE_NONDISP_HANDLE_CASTS(ks_descriptor_set_layout, base, VkDescriptorSetLayout, VK_OBJECT_TYPE_DESCRIPTOR_SET_LAYOUT)
VK_DEFINE_NONDISP_HANDLE_CASTS(ks_pipeline_layout, base, VkPipelineLayout, VK_OBJECT_TYPE_PIPELINE_LAYOUT)
VK_DEFINE_NONDISP_HANDLE_CASTS(ks_descriptor_pool, base, VkDescriptorPool, VK_OBJECT_TYPE_DESCRIPTOR_POOL)
VK_DEFINE_NONDISP_HANDLE_CASTS(ks_descriptor_set, base, VkDescriptorSet, VK_OBJECT_TYPE_DESCRIPTOR_SET)
VK_DEFINE_NONDISP_HANDLE_CASTS(ks_descriptor_update_template, base, VkDescriptorUpdateTemplate, VK_OBJECT_TYPE_DESCRIPTOR_UPDATE_TEMPLATE)
VK_DEFINE_NONDISP_HANDLE_CASTS(ks_render_pass, base, VkRenderPass, VK_OBJECT_TYPE_RENDER_PASS)
VK_DEFINE_NONDISP_HANDLE_CASTS(ks_framebuffer, base, VkFramebuffer, VK_OBJECT_TYPE_FRAMEBUFFER)
VK_DEFINE_NONDISP_HANDLE_CASTS(ks_shader_module, base, VkShaderModule, VK_OBJECT_TYPE_SHADER_MODULE)
VK_DEFINE_NONDISP_HANDLE_CASTS(ks_pipeline_cache, base, VkPipelineCache, VK_OBJECT_TYPE_PIPELINE_CACHE)
VK_DEFINE_NONDISP_HANDLE_CASTS(ks_pipeline, base, VkPipeline, VK_OBJECT_TYPE_PIPELINE)
VK_DEFINE_NONDISP_HANDLE_CASTS(ks_command_pool, base, VkCommandPool, VK_OBJECT_TYPE_COMMAND_POOL)
VK_DEFINE_NONDISP_HANDLE_CASTS(ks_fence, base, VkFence, VK_OBJECT_TYPE_FENCE)
VK_DEFINE_NONDISP_HANDLE_CASTS(ks_semaphore, base, VkSemaphore, VK_OBJECT_TYPE_SEMAPHORE)
VK_DEFINE_NONDISP_HANDLE_CASTS(ks_event, base, VkEvent, VK_OBJECT_TYPE_EVENT)
VK_DEFINE_NONDISP_HANDLE_CASTS(ks_query_pool, base, VkQueryPool, VK_OBJECT_TYPE_QUERY_POOL)

/* Transport functions (ks_transport.c) */
int ks_drm_ioctl(int fd, unsigned long request, void *arg);
int ks_ctx_open(struct ks_ctx *ctx);
void ks_ctx_close(struct ks_ctx *ctx);
bool ks_ctx_ok(struct ks_ctx *ctx);

/* WSI functions (ks_wsi.c) */
VkResult ks_wsi_init(struct ks_physical_device *pdev);
void ks_wsi_finish(struct ks_physical_device *pdev);

uint64_t ks_now_ns(void);
void ks_sleep_ns(int64_t ns);

int ks_region_alloc(struct ks_ctx *ctx, uint64_t size, uint32_t flags,
                    uint32_t *region_out, uint32_t *serial_out,
                    void **cpu_out, uint64_t *aligned_size_out);
void ks_region_free(struct ks_ctx *ctx, uint32_t region, uint32_t serial,
                    void *cpu, uint64_t size);

void ks_ring_publish(struct ks_ctx *ctx);
uint64_t ks_ring_write(struct ks_ctx *ctx, const void *rec, uint32_t bytes,
                       bool publish);

/* Optional per-call counters. A wait starts only after the first failed
 * condition check. Time in the blocking ioctl is a subset of wait_ns. */
struct ks_wait_stats {
   uint64_t waits, wait_ns;
   uint64_t ioctls, ioctl_ns;
};

int ks_wait_timed(struct ks_ctx *ctx, uint32_t what, uint32_t index,
                  uint64_t value, int64_t timeout_ns, struct ks_wait_stats *stats);
int ks_wait(struct ks_ctx *ctx, uint32_t what, uint32_t index, uint64_t value,
            int64_t timeout_ns);
int ks_wait_nopub(struct ks_ctx *ctx, uint32_t what, uint32_t index,
                  uint64_t value, int64_t timeout_ns);
void ks_wait_consumed(struct ks_ctx *ctx, uint64_t ring_pos);

VkResult ks_send_init(struct ks_ctx *ctx, void **reply_copy_out,
                      uint32_t *reply_bytes_out);

uint64_t ks_call_async(struct ks_ctx *ctx, const void *payload, uint32_t bytes,
                       bool publish);
VkResult ks_call_sync(struct ks_ctx *ctx, const void *payload, uint32_t bytes,
                      void *reply_out, uint32_t reply_cap,
                      uint32_t *reply_bytes_out);
VkResult ks_call_sync_timed(struct ks_ctx *ctx, const void *payload, uint32_t bytes,
                            void *reply_out, uint32_t reply_cap,
                            uint32_t *reply_bytes_out, struct ks_wait_stats *reply_wait);

uint64_t ks_send_destroy(struct ks_ctx *ctx, uint32_t op, uint32_t dev_id,
                         uint32_t obj_id);

int ks_chunk_alloc(struct ks_ctx *ctx, struct ks_chunk_ref *out);
int ks_chunk_alloc_small(struct ks_ctx *ctx, struct ks_chunk_ref *out);
void ks_chunk_free(struct ks_ctx *ctx, const struct ks_chunk_ref *ref,
                   uint64_t wait_ring_pos);

uint32_t ks_alloc_id(struct ks_ctx *ctx);
void ks_free_id(struct ks_ctx *ctx, uint32_t id);

uint32_t ks_alloc_event_slot(struct ks_ctx *ctx);
void ks_free_event_slot(struct ks_ctx *ctx, uint32_t slot);

bool ks_query_shadow_alloc(struct ks_ctx *ctx, uint32_t bytes,
                           uint32_t *region_out, uint32_t *offset_out,
                           struct kvk_query_shadow_entry **cpu_out);
void ks_query_shadow_free(struct ks_ctx *ctx, uint32_t offset, uint32_t bytes);
void ks_query_stats_init(struct ks_ctx *ctx);
void ks_query_stats_finish(struct ks_ctx *ctx);

/* Memory slab cleanup (ks_memory.c) */
void ks_device_memory_fini(struct ks_device *dev);

/* Dynamic stream builder helper for variable-size KVK control records */
struct ks_buf_builder {
   uint8_t *data;
   uint32_t size;
   uint32_t cap;
   bool oom;
};

static inline void
ks_bb_init(struct ks_buf_builder *b, uint8_t *inline_buf, uint32_t inline_cap)
{
   b->data = inline_buf;
   b->size = 0;
   b->cap = inline_cap;
   b->oom = false;
}

static inline void
ks_bb_fini(struct ks_buf_builder *b, const uint8_t *inline_buf)
{
   if (b->data && b->data != inline_buf)
      free(b->data);
   b->data = NULL;
   b->size = 0;
   b->cap = 0;
}

static inline void *
ks_bb_alloc(struct ks_buf_builder *b, uint32_t bytes, const uint8_t *inline_buf)
{
   if (b->oom)
      return NULL;
   uint32_t need = b->size + bytes;
   if (need > b->cap) {
      uint32_t new_cap = b->cap ? b->cap * 2 : 1024;
      while (new_cap < need)
         new_cap *= 2;
      uint8_t *new_data;
      if (b->data == inline_buf) {
         new_data = malloc(new_cap);
         if (new_data && b->size)
            memcpy(new_data, b->data, b->size);
      } else {
         new_data = realloc(b->data, new_cap);
      }
      if (!new_data) {
         b->oom = true;
         return NULL;
      }
      b->data = new_data;
      b->cap = new_cap;
   }
   void *p = b->data + b->size;
   b->size += bytes;
   return p;
}

static inline void
ks_bb_append(struct ks_buf_builder *b, const void *src, uint32_t bytes,
             const uint8_t *inline_buf)
{
   if (!bytes)
      return;
   void *dst = ks_bb_alloc(b, bytes, inline_buf);
   if (dst)
      memcpy(dst, src, bytes);
}

static inline void
ks_bb_pad4(struct ks_buf_builder *b, const uint8_t *inline_buf)
{
   uint32_t rem = b->size & 3u;
   if (rem) {
      uint32_t pad = 4u - rem;
      void *dst = ks_bb_alloc(b, pad, inline_buf);
      if (dst)
         memset(dst, 0, pad);
   }
}

static inline uint32_t
ks_descriptor_payload_kind(VkDescriptorType type)
{
   switch (type) {
   case VK_DESCRIPTOR_TYPE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
   case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
   case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
   case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
      return 0; /* image */
   case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
   case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
      return 2; /* texel buffer */
   default:
      return 1; /* buffer */
   }
}

static inline void
ks_imm_mask_set(uint64_t mask[4], uint32_t binding)
{
   if (binding < 256u)
      mask[binding >> 6] |= 1ull << (binding & 63u);
}

static inline bool
ks_imm_mask_test(const uint64_t mask[4], uint32_t binding)
{
   return binding < 256u && ((mask[binding >> 6] & (1ull << (binding & 63u))) != 0);
}

static inline struct kvk_desc_img_info
ks_pack_desc_img_info(VkDescriptorType type,
                      const VkDescriptorImageInfo *ii,
                      bool immutable_sampler)
{
   struct kvk_desc_img_info kii = {0};
   if (!ii)
      return kii;

   if ((type == VK_DESCRIPTOR_TYPE_SAMPLER ||
        type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER) &&
       !immutable_sampler) {
      KS_FROM_HANDLE(ks_sampler, s, ii->sampler);
      kii.sampler_id = s ? s->id : KVK_ID_NONE;
   }

   if (type != VK_DESCRIPTOR_TYPE_SAMPLER) {
      KS_FROM_HANDLE(ks_image_view, iv, ii->imageView);
      kii.image_view_id = iv ? iv->id : KVK_ID_NONE;
      kii.image_layout = ii->imageLayout;
   }

   return kii;
}

static inline VkPipelineStageFlags
ks_stage2_to_stage1(VkPipelineStageFlags2 s)
{
   if (s == VK_PIPELINE_STAGE_2_NONE)
      return 0;
   VkPipelineStageFlags r = (VkPipelineStageFlags)(s & 0x0001ffffull);
   if (s & (VK_PIPELINE_STAGE_2_COPY_BIT |
            VK_PIPELINE_STAGE_2_RESOLVE_BIT |
            VK_PIPELINE_STAGE_2_BLIT_BIT |
            VK_PIPELINE_STAGE_2_CLEAR_BIT |
            VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT))
      r |= VK_PIPELINE_STAGE_TRANSFER_BIT;
   if (s & (VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT |
            VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT))
      r |= VK_PIPELINE_STAGE_VERTEX_INPUT_BIT;
   if (s & VK_PIPELINE_STAGE_2_PRE_RASTERIZATION_SHADERS_BIT)
      r |= VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
           VK_PIPELINE_STAGE_TESSELLATION_CONTROL_SHADER_BIT |
           VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT |
           VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT;
   if (s & VK_PIPELINE_STAGE_2_TRANSFORM_FEEDBACK_BIT_EXT)
      r |= VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT;
   if (!r && s)
      r = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
   return r;
}

#endif /* KS_PRIVATE_H */
