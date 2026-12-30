/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Host-side Split-ICD Vulkan executor inside libkosm_host.dylib.
 * Included at the bottom of kosm_host_decode.c so existing host build scripts
 * compile it automatically.
 *
 * Dynamically loads sibling libvulkan_kosmickrisp.dylib (RTLD_NOW | RTLD_LOCAL),
 * injects the host MTLDevice, executes the KVK binary wire protocol on a
 * dedicated per-context kvk-decode thread, and retires GPU submits via an
 * internal per-queue timeline semaphore on kvk-complete.
 */

#include "kosm_host_vk.h"
#include "../kosm_vk_proto.h"

#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <pthread/qos.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>
#include <vulkan/vulkan_metal.h>

KOSM_STATIC_ASSERT(sizeof(VkMultiDrawInfoEXT) == sizeof(struct kvk_multi_draw_info),
                   "VkMultiDrawInfoEXT layout");
KOSM_STATIC_ASSERT(sizeof(VkMultiDrawIndexedInfoEXT) == sizeof(struct kvk_multi_draw_indexed_info),
                   "VkMultiDrawIndexedInfoEXT layout");

/* ------------------------------------------------------------------------
 * Host-global Vulkan ICD state (one shared VkInstance per kosm_host)
 * ------------------------------------------------------------------------ */

typedef void (*kvk_pfn_set_mtl_device)(void *mtl_device);
typedef void (*kvk_pfn_set_next_host_mem_dealloc)(void (*dealloc)(void *user), void *user);
typedef void (*kvk_pfn_set_next_linear_image_pitch)(uint32_t pitch_B);
typedef void *(*kvk_pfn_image_retain_mtl_texture)(VkImage image);
typedef void *(*kvk_pfn_semaphore_retain_mtl_shared_event)(VkSemaphore semaphore);

struct kh_vk_host {
   void *dl;
   PFN_vkGetInstanceProcAddr get_inst_proc;
   kvk_pfn_set_mtl_device set_mtl_device;
   kvk_pfn_set_next_host_mem_dealloc set_next_host_mem_dealloc;
   kvk_pfn_set_next_linear_image_pitch set_next_linear_image_pitch;
   kvk_pfn_image_retain_mtl_texture image_retain_mtl_texture;
   kvk_pfn_semaphore_retain_mtl_shared_event semaphore_retain_mtl_shared_event;

   VkInstance instance;
   VkPhysicalDevice phys;

   /* Instance-level function pointers */
   PFN_vkDestroyInstance DestroyInstance;
   PFN_vkEnumeratePhysicalDevices EnumeratePhysicalDevices;
   PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties;
   PFN_vkGetPhysicalDeviceProperties2 GetPhysicalDeviceProperties2;
   PFN_vkGetPhysicalDeviceFeatures GetPhysicalDeviceFeatures;
   PFN_vkGetPhysicalDeviceFeatures2 GetPhysicalDeviceFeatures2;
   PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties;
   PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties;
   PFN_vkGetPhysicalDeviceFormatProperties GetPhysicalDeviceFormatProperties;
   PFN_vkGetPhysicalDeviceFormatProperties2 GetPhysicalDeviceFormatProperties2;
   PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties;
   PFN_vkCreateDevice CreateDevice;
   PFN_vkGetDeviceProcAddr GetDeviceProcAddr;

   /* Cached physical device properties */
   VkPhysicalDeviceProperties props;
   VkPhysicalDeviceFeatures features;
   VkPhysicalDeviceVulkan11Features feats11;
   VkPhysicalDeviceVulkan12Features feats12;
   VkPhysicalDeviceVulkan13Features feats13;
   VkPhysicalDeviceMultiDrawFeaturesEXT feats_multi_draw;
   VkPhysicalDeviceProvokingVertexFeaturesEXT feats_provoking_vertex;
   VkPhysicalDeviceMultiDrawPropertiesEXT props_multi_draw;
   /* Wave 3B probed extension features & properties */
   VkPhysicalDeviceTransformFeedbackFeaturesEXT feats_xfb;
   VkPhysicalDeviceTransformFeedbackPropertiesEXT props_xfb;
   VkPhysicalDeviceCustomBorderColorFeaturesEXT feats_custom_border;
   VkPhysicalDeviceBorderColorSwizzleFeaturesEXT feats_border_swizzle;
   VkPhysicalDeviceVertexAttributeDivisorFeatures feats_vertex_divisor;
   VkPhysicalDevicePushDescriptorProperties props_push_desc;
   VkPhysicalDeviceExtendedDynamicStateFeaturesEXT feats_eds1;
   VkPhysicalDeviceExtendedDynamicState2FeaturesEXT feats_eds2;
   VkPhysicalDeviceExtendedDynamicState3FeaturesEXT feats_eds3;
   VkPhysicalDeviceColorWriteEnableFeaturesEXT feats_color_write_enable;
   VkPhysicalDeviceDepthClipControlFeaturesEXT feats_depth_clip_ctrl;
   VkPhysicalDeviceDepthClipEnableFeaturesEXT feats_depth_clip_en;
   VkPhysicalDeviceLineRasterizationFeatures feats_line_raster;
   VkPhysicalDeviceRobustness2FeaturesKHR feats_robustness2;
   VkPhysicalDeviceIndexTypeUint8Features feats_index_uint8;
   VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT feats_list_restart;
   VkPhysicalDeviceInlineUniformBlockFeatures feats_inline_ubo;
   /* Audit: 9 missing advertised extension features + extra properties */
   VkPhysicalDeviceMaintenance5Features feats_maint5;
   VkPhysicalDeviceShaderAtomicFloatFeaturesEXT feats_atomic_float;
   VkPhysicalDevice4444FormatsFeaturesEXT feats_4444_formats;
   VkPhysicalDeviceImage2DViewOf3DFeaturesEXT feats_image_2d_of_3d;
   VkPhysicalDeviceVertexAttributeRobustnessFeaturesEXT feats_vertex_attr_rob;
   VkPhysicalDeviceShaderFloatControls2Features feats_float_controls2;
   VkPhysicalDeviceShaderSubgroupRotateFeatures feats_subgroup_rotate;
   VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR feats_subgroup_unif_cf;
   VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR feats_wg_mem_explicit;
   VkPhysicalDeviceVulkan13Properties props13;
   VkPhysicalDeviceCustomBorderColorPropertiesEXT props_custom_border;
   bool has_feats2;
   VkPhysicalDeviceMemoryProperties mem_props;
   VkQueueFamilyProperties qf_props[8];
   uint32_t qf_count;
   struct kvk_format_props fmt_props[KVK_FORMAT_PROPS_COUNT];
   struct kvk_ext_format_props ext_fmt_props[KVK_EXT_FORMAT_PROPS_MAX];
   uint32_t ext_fmt_props_count;

   /* Filtered device extensions exposed to guest */
   struct kvk_ext_prop *exts;
   uint32_t ext_count;

   /* Raw supported device extensions (for internal checks) */
   VkExtensionProperties *raw_exts;
   uint32_t raw_ext_count;
   bool has_ext_mem_host;
   bool has_ext_mem_metal;
   bool has_ext_multi_draw;
   bool has_ext_provoking_vertex;
   bool has_ext_xfb;
   bool has_ext_custom_border;
   bool has_ext_border_swizzle;
   bool has_ext_vertex_divisor;
   bool has_khr_vertex_divisor;
   bool has_khr_push_descriptor;
   bool has_ext_eds1;
   bool has_ext_eds2;
   bool has_ext_eds3;
   bool has_ext_color_write_enable;
   bool has_ext_depth_clip_ctrl;
   bool has_ext_depth_clip_en;
   bool has_ext_line_raster;
   bool has_khr_line_raster;
   bool has_ext_robustness2;
   bool has_khr_robustness2;
   bool has_khr_draw_indirect_count;
   bool has_ext_host_query_reset;
   bool has_khr_index_uint8;
   bool has_ext_index_uint8;
   bool has_ext_list_restart;
   bool has_ext_inline_ubo;
   bool has_khr_maint5;
   bool has_ext_atomic_float;
   bool has_ext_4444_formats;
   bool has_ext_image_2d_of_3d;
   bool has_ext_vertex_attr_rob;
   bool has_khr_float_controls2;
   bool has_khr_subgroup_rotate;
   bool has_khr_subgroup_unif_cf;
   bool has_khr_wg_mem_explicit;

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

   uint32_t device_local_mem_type;
   uint32_t host_import_mem_type;

   /* Async compilation pool shared by all Split-ICD contexts. */
   struct kvk_compile_pool *compile_pool;
};

/* ------------------------------------------------------------------------
 * Per-device dispatch table & queue structures
 * ------------------------------------------------------------------------ */

#define KVK_CB_SLOTS 16u
#define KVK_MAX_CHUNKS_PER_CB 4096u
#define KVK_MAX_SECONDARY_DEPTH 4u
#define KVK_OBJ_PAGE_BITS 12u
#define KVK_OBJ_PAGE_SIZE (1u << KVK_OBJ_PAGE_BITS)
#define KVK_OBJ_PAGES ((KVK_ID_MAX + 1u) >> KVK_OBJ_PAGE_BITS) /* 4096 */

enum kvk_obj_kind {
   KVK_OBJ_NONE = 0,
   KVK_OBJ_DEVICE,
   KVK_OBJ_QUEUE,
   KVK_OBJ_MEMORY,
   KVK_OBJ_BUFFER,
   KVK_OBJ_IMAGE,
   KVK_OBJ_IMAGE_VIEW,
   KVK_OBJ_BUFFER_VIEW,
   KVK_OBJ_SAMPLER,
   KVK_OBJ_DESC_SET_LAYOUT,
   KVK_OBJ_PIPELINE_LAYOUT,
   KVK_OBJ_DESC_POOL,
   KVK_OBJ_DESC_SET,
   KVK_OBJ_DESC_TEMPLATE,
   KVK_OBJ_RENDER_PASS,
   KVK_OBJ_FRAMEBUFFER,
   KVK_OBJ_SHADER_MODULE,
   KVK_OBJ_PIPELINE,
   KVK_OBJ_SEMAPHORE,
   KVK_OBJ_QUERY_POOL,
   KVK_OBJ_EVENT,
   KVK_OBJ_PIPE_CACHE,
};

enum kvk_obj_state {
   KVK_OBJ_STATE_READY = 0,
   KVK_OBJ_STATE_PENDING = 1,
   KVK_OBJ_STATE_FAILED = 2,
};

struct kvk_host_obj {
   uint8_t kind;
   _Atomic uint8_t state;
   uint16_t refcount;
   uint32_t dev_id;
   uint32_t aux;
   bool compile_requested; /* kvk-decode only, cleared on object ID reuse */
   uint64_t vk_handle;
   void *extra;
};

struct kvk_dev_fns {
   PFN_vkDestroyDevice DestroyDevice;
   PFN_vkDeviceWaitIdle DeviceWaitIdle;
   PFN_vkGetDeviceQueue GetDeviceQueue;
   PFN_vkAllocateMemory AllocateMemory;
   PFN_vkFreeMemory FreeMemory;
   PFN_vkGetMemoryHostPointerPropertiesEXT GetMemoryHostPointerPropertiesEXT;
   PFN_vkCreateBuffer CreateBuffer;
   PFN_vkDestroyBuffer DestroyBuffer;
   PFN_vkBindBufferMemory BindBufferMemory;
   PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements;
   PFN_vkGetBufferDeviceAddress GetBufferDeviceAddress;
   PFN_vkCreateImage CreateImage;
   PFN_vkDestroyImage DestroyImage;
   PFN_vkBindImageMemory BindImageMemory;
   PFN_vkGetImageMemoryRequirements GetImageMemoryRequirements;
   PFN_vkGetImageSubresourceLayout GetImageSubresourceLayout;
   PFN_vkCreateImageView CreateImageView;
   PFN_vkDestroyImageView DestroyImageView;
   PFN_vkCreateBufferView CreateBufferView;
   PFN_vkDestroyBufferView DestroyBufferView;
   PFN_vkCreateSampler CreateSampler;
   PFN_vkDestroySampler DestroySampler;
   PFN_vkCreateDescriptorSetLayout CreateDescriptorSetLayout;
   PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout;
   PFN_vkCreatePipelineLayout CreatePipelineLayout;
   PFN_vkDestroyPipelineLayout DestroyPipelineLayout;
   PFN_vkCreateDescriptorPool CreateDescriptorPool;
   PFN_vkDestroyDescriptorPool DestroyDescriptorPool;
   PFN_vkResetDescriptorPool ResetDescriptorPool;
   PFN_vkAllocateDescriptorSets AllocateDescriptorSets;
   PFN_vkFreeDescriptorSets FreeDescriptorSets;
   PFN_vkUpdateDescriptorSets UpdateDescriptorSets;
   PFN_vkCreateRenderPass CreateRenderPass;
   PFN_vkCreateRenderPass2 CreateRenderPass2;
   PFN_vkDestroyRenderPass DestroyRenderPass;
   PFN_vkCreateFramebuffer CreateFramebuffer;
   PFN_vkDestroyFramebuffer DestroyFramebuffer;
   PFN_vkCreateShaderModule CreateShaderModule;
   PFN_vkDestroyShaderModule DestroyShaderModule;
   PFN_vkCreateGraphicsPipelines CreateGraphicsPipelines;
   PFN_vkCreateComputePipelines CreateComputePipelines;
   PFN_vkDestroyPipeline DestroyPipeline;
   PFN_vkCreateSemaphore CreateSemaphore;
   PFN_vkDestroySemaphore DestroySemaphore;
   PFN_vkSignalSemaphore SignalSemaphore;
   PFN_vkWaitSemaphores WaitSemaphores;
   PFN_vkGetSemaphoreCounterValue GetSemaphoreCounterValue;
   PFN_vkCreateQueryPool CreateQueryPool;
   PFN_vkDestroyQueryPool DestroyQueryPool;
   PFN_vkGetQueryPoolResults GetQueryPoolResults;
   PFN_vkResetQueryPool ResetQueryPool;
   PFN_vkCreateEvent CreateEvent;
   PFN_vkDestroyEvent DestroyEvent;
   PFN_vkSetEvent SetEvent;
   PFN_vkResetEvent ResetEvent;
   PFN_vkGetEventStatus GetEventStatus;
   PFN_vkCreatePipelineCache CreatePipelineCache;
   PFN_vkDestroyPipelineCache DestroyPipelineCache;
   PFN_vkGetPipelineCacheData GetPipelineCacheData;
   PFN_vkCreateCommandPool CreateCommandPool;
   PFN_vkDestroyCommandPool DestroyCommandPool;
   PFN_vkResetCommandPool ResetCommandPool;
   PFN_vkAllocateCommandBuffers AllocateCommandBuffers;
   PFN_vkBeginCommandBuffer BeginCommandBuffer;
   PFN_vkEndCommandBuffer EndCommandBuffer;
   PFN_vkQueueSubmit QueueSubmit;
   PFN_vkQueueWaitIdle QueueWaitIdle;

   /* Command buffer recording entrypoints */
   PFN_vkCmdBindPipeline CmdBindPipeline;
   PFN_vkCmdBindDescriptorSets CmdBindDescriptorSets;
   PFN_vkCmdBindVertexBuffers CmdBindVertexBuffers;
   PFN_vkCmdBindIndexBuffer CmdBindIndexBuffer;
   PFN_vkCmdSetViewport CmdSetViewport;
   PFN_vkCmdSetScissor CmdSetScissor;
   PFN_vkCmdPushConstants CmdPushConstants;
   PFN_vkCmdBeginRenderPass CmdBeginRenderPass;
   PFN_vkCmdNextSubpass CmdNextSubpass;
   PFN_vkCmdEndRenderPass CmdEndRenderPass;
   PFN_vkCmdBeginRendering CmdBeginRendering;
   PFN_vkCmdEndRendering CmdEndRendering;
   PFN_vkCmdDraw CmdDraw;
   PFN_vkCmdDrawIndexed CmdDrawIndexed;
   PFN_vkCmdDrawIndirect CmdDrawIndirect;
   PFN_vkCmdDrawIndexedIndirect CmdDrawIndexedIndirect;
   PFN_vkCmdDispatch CmdDispatch;
   PFN_vkCmdDispatchIndirect CmdDispatchIndirect;
   PFN_vkCmdCopyBuffer CmdCopyBuffer;
   PFN_vkCmdCopyImage CmdCopyImage;
   PFN_vkCmdBlitImage CmdBlitImage;
   PFN_vkCmdCopyBufferToImage CmdCopyBufferToImage;
   PFN_vkCmdCopyImageToBuffer CmdCopyImageToBuffer;
   PFN_vkCmdClearColorImage CmdClearColorImage;
   PFN_vkCmdClearDepthStencilImage CmdClearDepthStencilImage;
   PFN_vkCmdFillBuffer CmdFillBuffer;
   PFN_vkCmdUpdateBuffer CmdUpdateBuffer;
   PFN_vkCmdPipelineBarrier CmdPipelineBarrier;
   PFN_vkCmdSetLineWidth CmdSetLineWidth;
   PFN_vkCmdSetDepthBias CmdSetDepthBias;
   PFN_vkCmdSetBlendConstants CmdSetBlendConstants;
   PFN_vkCmdSetDepthBounds CmdSetDepthBounds;
   PFN_vkCmdSetStencilCompareMask CmdSetStencilCompareMask;
   PFN_vkCmdSetStencilWriteMask CmdSetStencilWriteMask;
   PFN_vkCmdSetStencilReference CmdSetStencilReference;
   PFN_vkCmdSetCullMode CmdSetCullMode;
   PFN_vkCmdSetFrontFace CmdSetFrontFace;
   PFN_vkCmdSetPrimitiveTopology CmdSetPrimitiveTopology;
   PFN_vkCmdResetQueryPool CmdResetQueryPool;
   PFN_vkCmdBeginQuery CmdBeginQuery;
   PFN_vkCmdEndQuery CmdEndQuery;
   PFN_vkCmdWriteTimestamp CmdWriteTimestamp;
   PFN_vkCmdResolveImage CmdResolveImage;
   PFN_vkCmdDrawMultiEXT CmdDrawMultiEXT;
   PFN_vkCmdDrawMultiIndexedEXT CmdDrawMultiIndexedEXT;
   PFN_vkCmdPipelineBarrier2 CmdPipelineBarrier2;
   /* Wave 3B command entrypoints */
   PFN_vkCmdSetViewportWithCount CmdSetViewportWithCount;
   PFN_vkCmdSetScissorWithCount CmdSetScissorWithCount;
   PFN_vkCmdBindVertexBuffers2 CmdBindVertexBuffers2;
   PFN_vkCmdSetDepthTestEnable CmdSetDepthTestEnable;
   PFN_vkCmdSetDepthWriteEnable CmdSetDepthWriteEnable;
   PFN_vkCmdSetDepthCompareOp CmdSetDepthCompareOp;
   PFN_vkCmdSetDepthBoundsTestEnable CmdSetDepthBoundsTestEnable;
   PFN_vkCmdSetStencilTestEnable CmdSetStencilTestEnable;
   PFN_vkCmdSetStencilOp CmdSetStencilOp;
   PFN_vkCmdSetRasterizerDiscardEnable CmdSetRasterizerDiscardEnable;
   PFN_vkCmdSetDepthBiasEnable CmdSetDepthBiasEnable;
   PFN_vkCmdSetPrimitiveRestartEnable CmdSetPrimitiveRestartEnable;
   PFN_vkCmdSetPatchControlPointsEXT CmdSetPatchControlPointsEXT;
   PFN_vkCmdSetLogicOpEXT CmdSetLogicOpEXT;
   PFN_vkCmdSetColorWriteEnableEXT CmdSetColorWriteEnableEXT;
   PFN_vkCmdSetPolygonModeEXT CmdSetPolygonModeEXT;
   PFN_vkCmdSetDepthClampEnableEXT CmdSetDepthClampEnableEXT;
   PFN_vkCmdSetColorBlendEnableEXT CmdSetColorBlendEnableEXT;
   PFN_vkCmdSetColorBlendEquationEXT CmdSetColorBlendEquationEXT;
   PFN_vkCmdSetColorWriteMaskEXT CmdSetColorWriteMaskEXT;
   PFN_vkCmdSetLogicOpEnableEXT CmdSetLogicOpEnableEXT;
   PFN_vkCmdSetProvokingVertexModeEXT CmdSetProvokingVertexModeEXT;
   PFN_vkCmdSetLineStipple CmdSetLineStipple;
   PFN_vkCmdPushDescriptorSet CmdPushDescriptorSet;
   PFN_vkCmdBindTransformFeedbackBuffersEXT CmdBindTransformFeedbackBuffersEXT;
   PFN_vkCmdBeginTransformFeedbackEXT CmdBeginTransformFeedbackEXT;
   PFN_vkCmdEndTransformFeedbackEXT CmdEndTransformFeedbackEXT;
   PFN_vkCmdDrawIndirectByteCountEXT CmdDrawIndirectByteCountEXT;
   PFN_vkCmdBeginQueryIndexedEXT CmdBeginQueryIndexedEXT;
   PFN_vkCmdEndQueryIndexedEXT CmdEndQueryIndexedEXT;
   PFN_vkCmdClearAttachments CmdClearAttachments;
   PFN_vkCmdDrawIndirectCount CmdDrawIndirectCount;
   PFN_vkCmdDrawIndexedIndirectCount CmdDrawIndexedIndirectCount;
   PFN_vkCmdCopyQueryPoolResults CmdCopyQueryPoolResults;
   PFN_vkCmdSetEvent CmdSetEvent;
   PFN_vkCmdResetEvent CmdResetEvent;
   PFN_vkCmdWaitEvents CmdWaitEvents;
   PFN_vkCmdDispatchBase CmdDispatchBase;
   PFN_vkCmdBindIndexBuffer2 CmdBindIndexBuffer2;
};

struct kvk_host_queue;

struct kvk_host_dev {
   VkDevice dev;
   uint32_t dev_id;
   uint32_t device_local_mem_type;
   uint32_t host_import_mem_type;
   bool has_bda;
   struct kvk_host_queue *queues[16];
   uint32_t queue_count;
   struct kvk_dev_fns fn;
};

struct kvk_tl_signal {
   uint32_t event_slot;
   uint64_t value;
};

#define KVK_COALESCE_MAX_FENCES   16u
#define KVK_COALESCE_MAX_WAITS    16u
#define KVK_COALESCE_MAX_SIGNALS  16u
#define KVK_COALESCE_MAX_QUERIES  64u
#define KVK_COALESCE_MAX_FOLD_CBS 64u
#define KVK_FOLD_SCAN_MAX_OPS     512u

struct kvk_host_query_pool {
   struct kvk_host_dev *hdev;
   VkQueryPool qp;
   uint32_t query_type;
   uint32_t query_count;
   uint32_t shadow_region;
   uint32_t shadow_offset;
   _Atomic uint32_t refs;
};

struct kvk_submit_query_range {
   struct kvk_host_query_pool *hqp;
   uint32_t first_query;
   uint32_t last_query; /* inclusive */
};

struct kvk_host_queue {
   struct kvk_host_dev *hdev;
   VkQueue queue;
   uint32_t queue_family_index;
   uint32_t queue_index;
   VkCommandPool pools[KVK_CB_SLOTS];
   VkCommandBuffer *slot_cbs[KVK_CB_SLOTS];
   uint32_t slot_cb_cap[KVK_CB_SLOTS];
   uint64_t slot_seq[KVK_CB_SLOTS];
   uint32_t next_slot;
   VkSemaphore timeline_sem;
   uint64_t submitted_seq;
   _Atomic uint64_t completed_seq;
   /* Wave 3A: Host submit coalescing state (kvk-decode thread only).
    * Non-foldable guest CBs (all graphics/render/query/event/secondary/push-
    * descriptor CBs) are recorded into their own clean native VkCommandBuffer
    * inside slot_cbs[coalesce_slot] so dynamic/pipeline/descriptor/root-table
    * state never leaks across guest CB boundaries. Consecutive self-contained
    * pure compute/transfer CBs may fold into a single open native CB
    * (coalesce_fold_cb) capped at KVK_COALESCE_MAX_FOLD_CBS. */
   bool coalesce_open;
   bool coalesce_fold_open;
   VkCommandBuffer coalesce_fold_cb;
   uint32_t coalesce_fold_count;
   uint32_t coalesce_slot;
   uint32_t coalesce_cb_count;
   uint32_t coalesce_count;
   uint64_t coalesce_last_commit;
   uint32_t coalesce_queue_idx;
   uint32_t coalesce_wait_count;
   struct kvk_sem_op coalesce_waits[KVK_COALESCE_MAX_WAITS];
   uint32_t coalesce_signal_count;
   struct kvk_sem_op coalesce_signals[KVK_COALESCE_MAX_SIGNALS];
   uint32_t coalesce_fence_count;
   struct kvk_tl_signal coalesce_fences[KVK_COALESCE_MAX_FENCES];
   uint32_t coalesce_query_count;
   struct kvk_submit_query_range coalesce_queries[KVK_COALESCE_MAX_QUERIES];
};

struct kvk_host_desc_pool {
   uint32_t *set_ids;
   uint32_t count;
   uint32_t cap;
};

struct kvk_host_desc_template {
   uint32_t entry_count;
   uint32_t bind_point;
   uint32_t total_img;
   uint32_t total_buf;
   uint32_t total_tb;
   size_t payload_bytes;
   struct kvk_desc_template_entry entries[];
};

/* Refcounted host handle for objects referenced by async pipeline compile jobs
 * (VkShaderModule, VkPipelineLayout, VkRenderPass). Decouples handle lifetime
 * from vk->pages[] slots so guest destroy + ID reuse is always safe. */
struct kvk_ref_handle {
   struct kvk_host_dev *hdev;
   uint64_t vk_handle;
   uint8_t kind;
   _Atomic uint32_t refs;
};

#define KVK_COMPILE_WORKERS 6u

struct kvk_compile_job {
   struct kvk_compile_job *prev;
   struct kvk_compile_job *next;
   struct kh_vk_ctx *vk;
   struct kvk_host_dev *hdev;
   struct kvk_host_obj *pipe_obj;
   uint64_t requested_submit; /* valid in the priority prefix, under pool->lock */
   uint32_t pipe_id;
   bool is_compute;
   bool queued;
   bool priority;        /* promoted by a submit, under pool->lock */
   bool priority_active; /* running on a worker with priority_running held */
   _Atomic uint32_t detached;
   uint8_t *payload;
   uint32_t payload_size;
   struct kvk_ref_handle *layout;
   struct kvk_ref_handle *render_pass;
   struct kvk_ref_handle *pipe_cache;
   uint32_t module_count;
   struct kvk_ref_handle *modules[16];
};

struct kvk_compile_pool {
   struct kosm_host *host;
   pthread_t threads[KVK_COMPILE_WORKERS];
   pthread_override_t ov[KVK_COMPILE_WORKERS];
   uint32_t nthreads;
   pthread_mutex_t lock;
   pthread_cond_t cond;
   struct kvk_compile_job *head, *tail;
   /* Last job in the FIFO prefix requested by command buffers, or NULL. */
   struct kvk_compile_job *priority_tail;
   uint32_t priority_running;
   uint32_t boost_waiters;
   uint32_t sleepers;
   bool boost_active;
   bool boosted;
   bool stop;
   _Atomic uint64_t compiled_gfx;
   _Atomic uint64_t compiled_comp;
   _Atomic uint64_t boosts;
};

struct kvk_pending_submit {
   struct kvk_pending_submit *next;
   struct kvk_host_queue *hq;
   uint64_t internal_seq;
   uint64_t guest_commit;
   uint32_t queue_idx;
   uint32_t fence_slot;
   uint64_t fence_val;
   bool failed;
   bool has_commands;
   uint32_t query_count;
   struct kvk_submit_query_range *queries;
   uint32_t tl_count;
   struct kvk_tl_signal tl_signals[];
};

/* KOSM_VK_COMPILE_LOG=1. Per context, under compile_lock except for the
 * queue depths under pool->lock. start_ns is immutable once the threads
 * start and zero disables all measurements. */
struct kvk_compile_stats {
   uint64_t start_ns, last_log_ns;
   uint64_t enqueued, done, failed, cancelled, promoted;
   uint64_t waits, stolen, assisted, wait_ns, max_wait_ns, waiting_since_ns;
   uint32_t queued, peak_queued;
   uint32_t peak_pending, max_wait_id, max_assist_id, waiting_id;
};

struct kh_vk_ctx {
   struct kh_ctx *ctx;
   struct kh_vk_host *vhost;
   uint32_t reply_region_id;
   uint64_t tail;

   /* Two-level O(1) object table */
   struct kvk_host_obj *pages[KVK_OBJ_PAGES];

   /* kvk-decode thread */
   pthread_t decode_thread;
   bool decode_started;
   pthread_mutex_t decode_lock;
   pthread_cond_t decode_cond;
   pthread_cond_t handed_cond;
   _Atomic uint32_t handed_waiters;
   _Atomic uint64_t wake_seq;
   _Atomic bool stop;

   /* Async pipeline compile wait/drain state */
   pthread_mutex_t compile_lock;
   pthread_cond_t compile_cond;
   uint32_t pending_compiles;
   struct kvk_compile_stats compile_stats;

   /* kvk-complete thread */
   pthread_t complete_thread;
   bool complete_started;
   pthread_mutex_t complete_lock;
   pthread_cond_t complete_cond;
   pthread_cond_t complete_drain_cond;
   struct kvk_pending_submit *complete_head, *complete_tail;
   bool complete_stop;
   bool logged_submit, logged_commands; /* kvk-complete only */

   /* Wave 3A: Host submit coalescing state & telemetry */
   bool coalesce_enabled;
   bool coalesce_adaptive;
   uint32_t coalesce_max;
   uint64_t idle_spin_ns;
   uint64_t coalesce_spin_ns;
   uint8_t *blob_scratch;
   uint32_t blob_scratch_cap;
   struct kvk_host_queue *open_queues[16];
   uint32_t open_queue_count;
   _Atomic uint64_t flush_wanted[KOSM_MAX_QUEUES];
   uint64_t guest_submits;
   uint64_t native_submits;
   uint64_t coalesced_submits;
   uint64_t sync_calls;
   uint64_t sync_op_counts[256];
   uint32_t async_err_logs;
   uint32_t bad_bind_logs;
};

/* ------------------------------------------------------------------------
 * Helpers: alignment, extension filtering, object table, region pinning
 * ------------------------------------------------------------------------ */

static inline uint32_t
kvk_align4(uint32_t v)
{
   return (v + 3u) & ~3u;
}

static inline uint32_t
kvk_align8(uint32_t v)
{
   return (v + 7u) & ~7u;
}

static bool
kvk_ext_is_filtered(const char *name)
{
   if (strcmp(name, "VK_EXT_host_image_copy") == 0)
      return true;
   if (strncmp(name, "VK_EXT_metal_", 13) == 0)
      return true;
   if (strncmp(name, "VK_MVK_", 7) == 0)
      return true;
   return false;
}

static bool
kvk_raw_ext_supported(const struct kh_vk_host *vk, const char *name)
{
   for (uint32_t i = 0; i < vk->raw_ext_count; i++) {
      if (strcmp(vk->raw_exts[i].extensionName, name) == 0)
         return true;
   }
   return false;
}

static inline struct kvk_host_obj *
kvk_obj_get(struct kh_vk_ctx *vk, uint32_t id, enum kvk_obj_kind kind)
{
   if (__builtin_expect(id == KVK_ID_NONE || id > KVK_ID_MAX, 0))
      return NULL;
   struct kvk_host_obj *page = vk->pages[id >> KVK_OBJ_PAGE_BITS];
   if (__builtin_expect(!page, 0))
      return NULL;
   struct kvk_host_obj *o = &page[id & (KVK_OBJ_PAGE_SIZE - 1u)];
   if (__builtin_expect(o->kind == KVK_OBJ_NONE, 0))
      return NULL;
   if (__builtin_expect(kind != KVK_OBJ_NONE && o->kind != (uint8_t)kind, 0))
      return NULL;
   return o;
}

static struct kvk_host_obj *
kvk_obj_insert(struct kh_vk_ctx *vk, uint32_t id, enum kvk_obj_kind kind,
               uint32_t dev_id, uint64_t handle, uint32_t aux, void *extra)
{
   if (id == KVK_ID_NONE || id > KVK_ID_MAX)
      return NULL;
   uint32_t p = id >> KVK_OBJ_PAGE_BITS;
   if (!vk->pages[p]) {
      vk->pages[p] = calloc(KVK_OBJ_PAGE_SIZE, sizeof(struct kvk_host_obj));
      if (!vk->pages[p])
         return NULL;
   }
   struct kvk_host_obj *o = &vk->pages[p][id & (KVK_OBJ_PAGE_SIZE - 1u)];
   memset(o, 0, sizeof(*o));
   o->kind = (uint8_t)kind;
   atomic_init(&o->state, KVK_OBJ_STATE_READY);
   o->refcount = 1;
   o->dev_id = dev_id;
   o->aux = aux;
   o->vk_handle = handle;
   o->extra = extra;
   return o;
}

static struct kvk_ref_handle *
kvk_ref_handle_new(struct kvk_host_dev *hdev, enum kvk_obj_kind kind, uint64_t vk_handle)
{
   struct kvk_ref_handle *rh = calloc(1, sizeof(*rh));
   if (!rh)
      return NULL;
   rh->hdev = hdev;
   rh->vk_handle = vk_handle;
   rh->kind = (uint8_t)kind;
   atomic_init(&rh->refs, 1);
   return rh;
}

static inline void
kvk_ref_handle_retain(struct kvk_ref_handle *rh)
{
   if (rh)
      atomic_fetch_add_explicit(&rh->refs, 1, memory_order_relaxed);
}

static void
kvk_ref_handle_release(struct kvk_ref_handle *rh)
{
   if (!rh)
      return;
   if (atomic_fetch_sub_explicit(&rh->refs, 1, memory_order_acq_rel) != 1)
      return;
   struct kvk_host_dev *hdev = rh->hdev;
   if (hdev && hdev->dev && rh->vk_handle) {
      switch ((enum kvk_obj_kind)rh->kind) {
      case KVK_OBJ_SHADER_MODULE:
         if (hdev->fn.DestroyShaderModule)
            hdev->fn.DestroyShaderModule(hdev->dev, (VkShaderModule)(uintptr_t)rh->vk_handle, NULL);
         break;
      case KVK_OBJ_PIPELINE_LAYOUT:
         if (hdev->fn.DestroyPipelineLayout)
            hdev->fn.DestroyPipelineLayout(hdev->dev, (VkPipelineLayout)(uintptr_t)rh->vk_handle, NULL);
         break;
      case KVK_OBJ_RENDER_PASS:
         if (hdev->fn.DestroyRenderPass)
            hdev->fn.DestroyRenderPass(hdev->dev, (VkRenderPass)(uintptr_t)rh->vk_handle, NULL);
         break;
      case KVK_OBJ_PIPE_CACHE:
         if (hdev->fn.DestroyPipelineCache)
            hdev->fn.DestroyPipelineCache(hdev->dev, (VkPipelineCache)(uintptr_t)rh->vk_handle, NULL);
         break;
      default:
         break;
      }
   }
   free(rh);
}

static struct kvk_host_query_pool *
kvk_qp_new(struct kvk_host_dev *hdev, VkQueryPool qp, uint32_t query_type,
           uint32_t query_count, uint32_t shadow_region, uint32_t shadow_offset)
{
   struct kvk_host_query_pool *hqp = calloc(1, sizeof(*hqp));
   if (!hqp)
      return NULL;
   hqp->hdev = hdev;
   hqp->qp = qp;
   hqp->query_type = query_type;
   hqp->query_count = query_count;
   hqp->shadow_region = shadow_region;
   hqp->shadow_offset = shadow_offset;
   atomic_init(&hqp->refs, 1u);
   return hqp;
}

static inline void
kvk_qp_retain(struct kvk_host_query_pool *hqp)
{
   if (hqp)
      atomic_fetch_add_explicit(&hqp->refs, 1u, memory_order_relaxed);
}

static void
kvk_qp_release(struct kvk_host_query_pool *hqp)
{
   if (!hqp)
      return;
   if (atomic_fetch_sub_explicit(&hqp->refs, 1u, memory_order_acq_rel) != 1u)
      return;
   if (hqp->hdev && hqp->hdev->dev && hqp->qp && hqp->hdev->fn.DestroyQueryPool)
      hqp->hdev->fn.DestroyQueryPool(hqp->hdev->dev, hqp->qp, NULL);
   free(hqp);
}

static void kvk_compile_job_run(struct kvk_compile_pool *pool, struct kvk_compile_job *j);

static void
kvk_compile_stats_init(struct kh_vk_ctx *vk)
{
   const char *opt = getenv("KOSM_VK_COMPILE_LOG");
   if (opt && strcmp(opt, "1") == 0)
      vk->compile_stats.start_ns = kh_now_ns();
}

/* Log a snapshot outside both compile locks. done includes failed and
 * cancelled jobs. pending includes running jobs, queued excludes them. */
static void
kvk_compile_report(struct kh_ctx *c, const struct kvk_compile_stats *s,
                   const char *event, uint64_t now)
{
   kh_log(c->host, KOSM_HOST_LOG_INFO,
          "ctx %u (pid %u): vk-split compile %s elapsed_us=%llu pending=%llu peak=%u "
          "queued=%u peak_queued=%u promoted=%llu done=%llu failed=%llu cancelled=%llu "
          "waits=%llu stolen=%llu assisted=%llu wait_us=%llu max_wait_us=%llu "
          "max_id=%u max_assist_id=%u waiting_id=%u waiting_us=%llu",
          c->index, c->pid, event, (now - s->start_ns) / 1000ull,
          (unsigned long long)(s->enqueued - s->done), s->peak_pending,
          s->queued, s->peak_queued, (unsigned long long)s->promoted, (unsigned long long)s->done,
          (unsigned long long)s->failed, (unsigned long long)s->cancelled,
          (unsigned long long)s->waits, (unsigned long long)s->stolen, (unsigned long long)s->assisted,
          s->wait_ns / 1000ull, s->max_wait_ns / 1000ull, s->max_wait_id, s->max_assist_id,
          s->waiting_id, s->waiting_since_ns ? (now - s->waiting_since_ns) / 1000ull : 0ull);
}

/* The pool lock protects the list and its priority boundary. Both worker
 * dequeue and inline compilation can take the last job in the prefix. */
static void
kvk_compile_unlink_locked(struct kvk_compile_pool *pool, struct kvk_compile_job *j)
{
   if (pool->priority_tail == j)
      pool->priority_tail = j->prev;
   if (j->prev)
      j->prev->next = j->next;
   else
      pool->head = j->next;
   if (j->next)
      j->next->prev = j->prev;
   else
      pool->tail = j->prev;
   j->prev = j->next = NULL;
   j->queued = false;
   if (j->vk->compile_stats.start_ns)
      j->vk->compile_stats.queued--;
}

static void
kvk_compile_insert_locked(struct kvk_compile_pool *pool, struct kvk_compile_job *j,
                          struct kvk_compile_job *prev)
{
   j->prev = prev;
   j->next = prev ? prev->next : pool->head;
   if (j->next)
      j->next->prev = j;
   else
      pool->tail = j;
   if (prev)
      prev->next = j;
   else
      pool->head = j;
   j->queued = true;
   struct kvk_compile_stats *s = &j->vk->compile_stats;
   if (s->start_ns) {
      s->queued++;
      if (s->queued > s->peak_queued)
         s->peak_queued = s->queued;
   }
}

/* Called under pool->lock. Boosts background compile workers to P-cores while
 * any command-buffer-requested pipeline is queued/running or a draw waits. */
static void
kvk_compile_boost_update_locked(struct kvk_compile_pool *pool)
{
   if (!pool->boost_active)
      return;
   const bool want = pool->priority_tail != NULL ||
                     pool->priority_running > 0 ||
                     pool->boost_waiters > 0;
   if (want == pool->boosted)
      return;
   if (want) {
      for (uint32_t i = 0; i < pool->nthreads; i++)
         pool->ov[i] = pthread_override_qos_class_start_np(
            pool->threads[i], QOS_CLASS_USER_INITIATED, 0);
      pool->boosted = true;
      atomic_fetch_add_explicit(&pool->boosts, 1, memory_order_relaxed);
   } else {
      for (uint32_t i = 0; i < pool->nthreads; i++) {
         if (pool->ov[i]) {
            pthread_override_qos_class_end_np(pool->ov[i]);
            pool->ov[i] = NULL;
         }
      }
      pool->boosted = false;
   }
}

static void
kvk_pipe_promote(struct kh_vk_ctx *vk, struct kvk_host_obj *o)
{
   if (o->compile_requested ||
       atomic_load_explicit(&o->state, memory_order_acquire) != KVK_OBJ_STATE_PENDING)
      return;
   struct kvk_compile_pool *pool = vk->vhost ? vk->vhost->compile_pool : NULL;
   if (!pool)
      return;
   /* Only kvk-decode scans CBs. A job never goes back to the background
    * queue, so repeated binds of this object need neither lock again. */
   o->compile_requested = true;
   /* Lock order is strictly vk->compile_lock -> pool->lock (never reversed). */
   pthread_mutex_lock(&vk->compile_lock);
   if (atomic_load_explicit(&o->state, memory_order_acquire) == KVK_OBJ_STATE_PENDING && o->extra) {
      struct kvk_compile_job *j = o->extra;
      pthread_mutex_lock(&pool->lock);
      if (j->queued) {
         /* Preserve first-use order across CBs and secondary calls. Only
          * enqueue adds work and needs to signal a sleeping worker. */
         if (j->prev != pool->priority_tail) {
            kvk_compile_unlink_locked(pool, j);
            kvk_compile_insert_locked(pool, j, pool->priority_tail);
         }
         pool->priority_tail = j;
         j->priority = true;
         j->requested_submit = vk->guest_submits;
         kvk_compile_boost_update_locked(pool);
         if (vk->compile_stats.start_ns)
            vk->compile_stats.promoted++;
      }
      pthread_mutex_unlock(&pool->lock);
   }
   pthread_mutex_unlock(&vk->compile_lock);
}

static bool
kvk_pipe_wait(struct kh_vk_ctx *vk, struct kvk_host_obj *o, uint32_t id)
{
   uint8_t st = atomic_load_explicit(&o->state, memory_order_acquire);
   if (__builtin_expect(st == KVK_OBJ_STATE_READY, 1))
      return true;
   if (st == KVK_OBJ_STATE_FAILED)
      return false;

   struct kvk_compile_pool *pool = vk->vhost ? vk->vhost->compile_pool : NULL;
   struct kvk_compile_job *stolen = NULL;
   uint32_t assist_id = KVK_ID_NONE;
   struct kvk_compile_stats *s = &vk->compile_stats;
   const uint64_t start = s->start_ns ? kh_now_ns() : 0;

   /* Lock order is strictly vk->compile_lock -> pool->lock (never reversed).
    * If the needed pipeline is still waiting in the FIFO behind background
    * pre-warm (Fossilize) jobs, steal it and compile it immediately so live
    * rendering never stalls behind thousands of queued background compiles. */
   pthread_mutex_lock(&vk->compile_lock);
   st = atomic_load_explicit(&o->state, memory_order_acquire);
   if (st == KVK_OBJ_STATE_PENDING && o->extra && pool) {
      struct kvk_compile_job *j = o->extra;
      pthread_mutex_lock(&pool->lock);
      if (j->queued) {
         stolen = j;
      } else if (!pool->sleepers && pool->priority_tail &&
                 pool->head->vk == vk && pool->head->requested_submit == vk->guest_submits &&
                 !atomic_load_explicit(&pool->head->detached, memory_order_acquire)) {
         /* A worker owns this bind. Use the decoder for at most one more
          * required compile from this same submit while the pool is busy.
          * guest_submits advances only after recording all its CBs. */
         stolen = pool->head;
         assist_id = stolen->pipe_id;
      }
      if (stolen) {
         kvk_compile_unlink_locked(pool, stolen);
         kvk_compile_boost_update_locked(pool);
      }
      pthread_mutex_unlock(&pool->lock);
   }
   if (start) {
      s->waits++;
      s->stolen += stolen != NULL && !assist_id;
      s->assisted += assist_id != KVK_ID_NONE;
      s->waiting_id = id;
      s->waiting_since_ns = start;
   }
   if (stolen) {
      pthread_mutex_unlock(&vk->compile_lock);
      kvk_compile_job_run(pool, stolen);
      st = atomic_load_explicit(&o->state, memory_order_acquire);
      if (!start && st != KVK_OBJ_STATE_PENDING)
         return st == KVK_OBJ_STATE_READY;
      pthread_mutex_lock(&vk->compile_lock);
   }
   bool boosted_wait = false;
   if (pool && atomic_load_explicit(&o->state, memory_order_acquire) == KVK_OBJ_STATE_PENDING) {
      pthread_mutex_lock(&pool->lock);
      pool->boost_waiters++;
      kvk_compile_boost_update_locked(pool);
      pthread_mutex_unlock(&pool->lock);
      boosted_wait = true;
   }
   /* Finishing a later compile says nothing about the original bind. */
   while ((st = atomic_load_explicit(&o->state, memory_order_acquire)) == KVK_OBJ_STATE_PENDING)
      pthread_cond_wait(&vk->compile_cond, &vk->compile_lock);
   if (boosted_wait) {
      pthread_mutex_lock(&pool->lock);
      if (pool->boost_waiters > 0)
         pool->boost_waiters--;
      kvk_compile_boost_update_locked(pool);
      pthread_mutex_unlock(&pool->lock);
   }
   if (start) {
      uint64_t elapsed = kh_now_ns() - start;
      s->waiting_id = 0;
      s->waiting_since_ns = 0;
      s->wait_ns += elapsed;
      if (elapsed > s->max_wait_ns) {
         s->max_wait_ns = elapsed;
         s->max_wait_id = id;
         s->max_assist_id = assist_id;
      }
   }
   pthread_mutex_unlock(&vk->compile_lock);
   return st == KVK_OBJ_STATE_READY;
}

static void
kvk_wait_pending_compiles(struct kh_vk_ctx *vk)
{
   pthread_mutex_lock(&vk->compile_lock);
   while (vk->pending_compiles > 0)
      pthread_cond_wait(&vk->compile_cond, &vk->compile_lock);
   pthread_mutex_unlock(&vk->compile_lock);
}

static void kvk_obj_clear(struct kh_vk_ctx *vk, uint32_t id);

static void
kvk_pipe_detach_or_destroy(struct kh_vk_ctx *vk, struct kvk_host_dev *hdev,
                           struct kvk_host_obj *o, uint32_t id)
{
   VkPipeline pipe = VK_NULL_HANDLE;
   pthread_mutex_lock(&vk->compile_lock);
   uint8_t st = atomic_load_explicit(&o->state, memory_order_acquire);
   if (st == KVK_OBJ_STATE_PENDING && o->extra) {
      struct kvk_compile_job *j = o->extra;
      atomic_store_explicit(&j->detached, 1u, memory_order_release);
      o->extra = NULL;
      pthread_mutex_unlock(&vk->compile_lock);
      kvk_obj_clear(vk, id);
      return;
   }
   pipe = (VkPipeline)(uintptr_t)o->vk_handle;
   o->extra = NULL;
   pthread_mutex_unlock(&vk->compile_lock);
   if (pipe && hdev && hdev->dev && hdev->fn.DestroyPipeline)
      hdev->fn.DestroyPipeline(hdev->dev, pipe, NULL);
   kvk_obj_clear(vk, id);
}

static void kvk_compile_pool_start(struct kosm_host *h, struct kh_vk_host *vk);
static void kvk_compile_pool_stop(struct kosm_host *h, struct kh_vk_host *vk);

static void
kvk_obj_clear(struct kh_vk_ctx *vk, uint32_t id)
{
   if (id == KVK_ID_NONE || id > KVK_ID_MAX)
      return;
   struct kvk_host_obj *page = vk->pages[id >> KVK_OBJ_PAGE_BITS];
   if (!page)
      return;
   memset(&page[id & (KVK_OBJ_PAGE_SIZE - 1u)], 0, sizeof(struct kvk_host_obj));
}

static struct kvk_host_dev *
kvk_dev_get(struct kh_vk_ctx *vk, uint32_t dev_id)
{
   struct kvk_host_obj *o = kvk_obj_get(vk, dev_id, KVK_OBJ_DEVICE);
   return o ? (struct kvk_host_dev *)o->extra : NULL;
}

static struct kh_region *
kvk_region_pin_once(struct kh_ctx *c, uint32_t id)
{
   pthread_mutex_lock(&c->compl_lock);
   struct kh_region *r = atomic_load_explicit(&c->regions[id], memory_order_acquire);
   if (r)
      atomic_fetch_add_explicit(&r->refs, 1, memory_order_acq_rel);
   pthread_mutex_unlock(&c->compl_lock);
   return r;
}

/* Pin a context region atomically so kh_reap / kh_pieces_unmap cannot release
 * r->ptr while kvk-decode or a Metal no-copy buffer still uses it.
 * Because kvk-decode runs concurrently with kosm-ring (which drains kernel-ring
 * KOSM_OP_K_REGION_NEW records), wait briefly if a freshly allocated region has
 * not yet been published into c->regions[id]. */
static struct kh_region *
kvk_region_pin(struct kh_ctx *c, uint32_t id)
{
   if (id == 0 || id >= c->regions_count)
      return NULL;
   struct kh_region *r = kvk_region_pin_once(c, id);
   if (r)
      return r;

   struct kh_vk_ctx *vk = c->vk;
   if (!vk || !vk->decode_started)
      return NULL;

   /* Nudge kosm-ring to drain any pending K_REGION_NEW and wait up to 500 ms. */
   if (c->host)
      kosm_host_kick(c->host);
   const uint64_t deadline = kh_now_ns() + 500000000ull;
   for (int attempt = 0;; attempt++) {
      if (atomic_load_explicit(&vk->stop, memory_order_acquire) ||
          atomic_load_explicit(&c->refused, memory_order_acquire) ||
          (c->host && atomic_load_explicit(&c->host->stop, memory_order_acquire)) ||
          atomic_load_explicit((_Atomic uint32_t *)&c->hdr->state,
                               memory_order_acquire) != KOSM_STATE_OK)
         break;
      uint64_t seq = atomic_load_explicit(&vk->wake_seq, memory_order_acquire);
      r = kvk_region_pin_once(c, id);
      if (r)
         return r;
      uint64_t now = kh_now_ns();
      if (now >= deadline)
         break;
      if ((attempt & 15) == 15 && c->host)
         kosm_host_kick(c->host);
      uint64_t rem_ns = deadline - now;
      if (rem_ns > 1000000ull)
         rem_ns = 1000000ull;
      struct timespec ts = { 0, (long)rem_ns };
      pthread_mutex_lock(&vk->decode_lock);
      if (!atomic_load_explicit(&vk->stop, memory_order_acquire) &&
          !atomic_load_explicit(&c->refused, memory_order_acquire) &&
          !(c->host && atomic_load_explicit(&c->host->stop, memory_order_acquire)) &&
          atomic_load_explicit(&vk->wake_seq, memory_order_acquire) == seq)
         pthread_cond_timedwait_relative_np(&vk->decode_cond, &vk->decode_lock, &ts);
      pthread_mutex_unlock(&vk->decode_lock);
   }
   return kvk_region_pin_once(c, id);
}

/* Safe to invoke from any thread (including Metal buffer deallocator callbacks
 * after context close): touches only r and r->host (never c). */
static void
kh_vk_region_unpin(void *user)
{
   struct kh_region *r = user;
   if (!r)
      return;
   struct kosm_host *h = r->host;
   uint32_t prev = atomic_fetch_sub_explicit(&r->refs, 1, memory_order_seq_cst);
   if (prev != 1) {
      if (prev == 2 && h &&
          atomic_load_explicit(&r->buried, memory_order_acquire)) {
         atomic_fetch_add_explicit(&h->vk_unpin_seq, 1, memory_order_release);
         if (kh_helper_sleeping(h))
            kosm_host_kick(h);
      }
      return;
   }
   if (r->surface)
      kosm_host_surface_close(r->surface);
   if (r->over)
      mtl_release(r->over);
   if (r->buffer)
      mtl_release(r->buffer);
   if (r->pieces)
      kh_pieces_unmap(r->ptr, r->size);
   else if (r->ptr && h && h->cfg.unmap)
      h->cfg.unmap(h->cfg.user, r->ctx_index, r->id, r->ptr, r->size);
   free(r);
}

static void
kvk_kick_reap(struct kh_ctx *c)
{
   pthread_mutex_lock(&c->compl_lock);
   atomic_fetch_add_explicit(&c->reap_seq, 1, memory_order_release);
   const bool gone = atomic_load_explicit(&c->gone, memory_order_relaxed);
   pthread_mutex_unlock(&c->compl_lock);
   if (!gone &&
       atomic_load_explicit(&c->has_graves, memory_order_acquire) &&
       kh_helper_sleeping(c->host))
      kosm_host_kick(c->host);
}

static void
kvk_complete_sync(struct kh_ctx *c, uint32_t sync_slot, uint32_t sync_serial,
                  uint64_t bytes_written, VkResult vk_res)
{
   if (sync_slot == KVK_SYNC_NONE || sync_slot >= c->values_count)
      return;
   pthread_mutex_lock(&c->compl_lock);
   const bool gone = atomic_load_explicit(&c->gone, memory_order_relaxed);
   if (!gone) {
      struct kosm_value_slot *s =
         (struct kosm_value_slot *)(c->block + c->values_offset) + sync_slot;
      s->value = bytes_written;
      s->status = (uint32_t)vk_res;
      atomic_store_explicit((_Atomic uint32_t *)&s->serial, sync_serial,
                            memory_order_release);
      atomic_fetch_add_explicit((_Atomic uint64_t *)&c->hdr->values_seq, 1,
                                memory_order_release);
      atomic_fetch_add_explicit((_Atomic uint64_t *)&c->kctx->values_seq, 1,
                                memory_order_release);
   }
   pthread_mutex_unlock(&c->compl_lock);
   if (!gone)
      kh_maybe_irq(c, KOSM_WAIT_VALUE);
}

/* ------------------------------------------------------------------------
 * Dynamic loader & host-wide native KosmicKrisp initialization
 * ------------------------------------------------------------------------ */

static bool
kvk_resolve_dylib_path(char *out, size_t out_size)
{
   const char *env = getenv("GUESTHOUSE_KOSM_VK_LIB");
   if (env && *env) {
      snprintf(out, out_size, "%s", env);
      return true;
   }
   Dl_info info;
   if (!dladdr((const void *)kosm_host_start, &info) || !info.dli_fname)
      return false;
   const char *slash = strrchr(info.dli_fname, '/');
   if (!slash) {
      snprintf(out, out_size, "libvulkan_kosmickrisp.dylib");
      return true;
   }
   size_t dir_len = (size_t)(slash - info.dli_fname);
   if (dir_len + 1 + strlen("libvulkan_kosmickrisp.dylib") + 1 > out_size)
      return false;
   memcpy(out, info.dli_fname, dir_len);
   snprintf(out + dir_len, out_size - dir_len, "/libvulkan_kosmickrisp.dylib");
   return true;
}

static bool
kvk_weak_pipe_cache_enabled(void)
{
   static _Atomic int cached = -1;
   int v = atomic_load_explicit(&cached, memory_order_relaxed);
   if (v >= 0)
      return v != 0;
   const char *env = getenv("GUESTHOUSE_KOSM_VK_WEAK_PIPE_CACHE");
   v = (env && strcmp(env, "0") == 0) ? 0 : 1;
   atomic_store_explicit(&cached, v, memory_order_relaxed);
   return v != 0;
}

bool
kh_vk_host_init(struct kosm_host *h)
{
   if (!h || !h->device)
      return false;

   /* Host primary command buffers are always recorded with
    * VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT and reset after completion,
    * so skip the 64 KiB replay cmd_queue unless explicitly overridden. */
   setenv("KK_KOSM_PRIMARY_REPLAY", "0", 0);

   char path[PATH_MAX];
   if (!kvk_resolve_dylib_path(path, sizeof(path))) {
      kh_log(h, KOSM_HOST_LOG_INFO, "vk-split: unable to resolve libvulkan_kosmickrisp.dylib path");
      return false;
   }

   void *dl = dlopen(path, RTLD_NOW | RTLD_LOCAL);
   if (!dl) {
      /* Metal-only bundles omit the optional sibling. Keep load errors for
       * installed libraries and explicit overrides visible at info level. */
      const char *why = dlerror();
      const char *override = getenv("GUESTHOUSE_KOSM_VK_LIB");
      struct stat st;
      bool missing = (!override || !*override) && lstat(path, &st) < 0 && errno == ENOENT;
      kh_log(h, missing ? KOSM_HOST_LOG_DEBUG : KOSM_HOST_LOG_INFO,
             "vk-split: unavailable (%s: %s)", path, why);
      return false;
   }

   struct kh_vk_host *vk = calloc(1, sizeof(*vk));
   if (!vk) {
      dlclose(dl);
      return false;
   }
   vk->dl = dl;
   vk->get_inst_proc = (PFN_vkGetInstanceProcAddr)dlsym(dl, "vk_icdGetInstanceProcAddr");
   vk->set_mtl_device = (kvk_pfn_set_mtl_device)dlsym(dl, "kk_host_set_mtl_device");
   vk->set_next_host_mem_dealloc =
      (kvk_pfn_set_next_host_mem_dealloc)dlsym(dl, "kk_host_set_next_host_mem_dealloc");
   vk->set_next_linear_image_pitch =
      (kvk_pfn_set_next_linear_image_pitch)dlsym(dl, "kk_host_set_next_linear_image_pitch");
   vk->image_retain_mtl_texture =
      (kvk_pfn_image_retain_mtl_texture)dlsym(dl, "kk_host_image_retain_mtl_texture");
   vk->semaphore_retain_mtl_shared_event =
      (kvk_pfn_semaphore_retain_mtl_shared_event)dlsym(dl, "kk_host_semaphore_retain_mtl_shared_event");

   if (!vk->get_inst_proc || !vk->set_mtl_device) {
      kh_log(h, KOSM_HOST_LOG_WARN,
             "vk-split: %s missing required symbols (vk_icdGetInstanceProcAddr / kk_host_set_mtl_device)",
             path);
      goto fail;
   }

   setenv("KK_LAZY_LIB", "1", 0);
   /* Match Wave 4 --kosm default so depth prepasses (LESS_OR_EQUAL) and
    * separately compiled color passes (EQUAL) compute invariant vertex positions. */
   setenv("vs_position_always_invariant", "true", 0);
   vk->set_mtl_device(h->device);

   PFN_vkCreateInstance CreateInstance =
      (PFN_vkCreateInstance)vk->get_inst_proc(VK_NULL_HANDLE, "vkCreateInstance");
   if (!CreateInstance) {
      kh_log(h, KOSM_HOST_LOG_WARN, "vk-split: missing vkCreateInstance");
      goto fail;
   }

   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "kosm_host",
      .applicationVersion = 1,
      .pEngineName = "kosmodrom",
      .engineVersion = 1,
      .apiVersion = VK_API_VERSION_1_3,
   };
   VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkResult res = CreateInstance(&ici, NULL, &vk->instance);
   if (res != VK_SUCCESS || !vk->instance) {
      kh_log(h, KOSM_HOST_LOG_WARN, "vk-split: vkCreateInstance failed (%d)", res);
      goto fail;
   }

#define KVK_LOAD_INST(name) \
   vk->name = (PFN_vk##name)vk->get_inst_proc(vk->instance, "vk" #name)
   KVK_LOAD_INST(DestroyInstance);
   KVK_LOAD_INST(EnumeratePhysicalDevices);
   KVK_LOAD_INST(GetPhysicalDeviceProperties);
   KVK_LOAD_INST(GetPhysicalDeviceProperties2);
   if (!vk->GetPhysicalDeviceProperties2)
      vk->GetPhysicalDeviceProperties2 =
         (PFN_vkGetPhysicalDeviceProperties2)vk->get_inst_proc(vk->instance, "vkGetPhysicalDeviceProperties2KHR");
   KVK_LOAD_INST(GetPhysicalDeviceFeatures);
   KVK_LOAD_INST(GetPhysicalDeviceFeatures2);
   if (!vk->GetPhysicalDeviceFeatures2)
      vk->GetPhysicalDeviceFeatures2 =
         (PFN_vkGetPhysicalDeviceFeatures2)vk->get_inst_proc(vk->instance, "vkGetPhysicalDeviceFeatures2KHR");
   KVK_LOAD_INST(GetPhysicalDeviceMemoryProperties);
   KVK_LOAD_INST(GetPhysicalDeviceQueueFamilyProperties);
   KVK_LOAD_INST(GetPhysicalDeviceFormatProperties);
   KVK_LOAD_INST(GetPhysicalDeviceFormatProperties2);
   if (!vk->GetPhysicalDeviceFormatProperties2)
      vk->GetPhysicalDeviceFormatProperties2 =
         (PFN_vkGetPhysicalDeviceFormatProperties2)vk->get_inst_proc(vk->instance, "vkGetPhysicalDeviceFormatProperties2KHR");
   KVK_LOAD_INST(EnumerateDeviceExtensionProperties);
   KVK_LOAD_INST(CreateDevice);
   KVK_LOAD_INST(GetDeviceProcAddr);
#undef KVK_LOAD_INST

   if (!vk->DestroyInstance || !vk->EnumeratePhysicalDevices ||
       !vk->GetPhysicalDeviceProperties || !vk->GetPhysicalDeviceFeatures ||
       !vk->GetPhysicalDeviceMemoryProperties || !vk->GetPhysicalDeviceQueueFamilyProperties ||
       !vk->GetPhysicalDeviceFormatProperties || !vk->EnumerateDeviceExtensionProperties ||
       !vk->CreateDevice || !vk->GetDeviceProcAddr) {
      kh_log(h, KOSM_HOST_LOG_WARN, "vk-split: missing required instance proc(s)");
      goto fail;
   }

   uint32_t pd_count = 1;
   res = vk->EnumeratePhysicalDevices(vk->instance, &pd_count, &vk->phys);
   if ((res != VK_SUCCESS && res != VK_INCOMPLETE) || pd_count == 0 || !vk->phys) {
      kh_log(h, KOSM_HOST_LOG_WARN, "vk-split: no physical devices (%d)", res);
      goto fail;
   }

   vk->GetPhysicalDeviceProperties(vk->phys, &vk->props);
   vk->GetPhysicalDeviceFeatures(vk->phys, &vk->features);

   uint32_t raw_count = 0;
   if (vk->EnumerateDeviceExtensionProperties(vk->phys, NULL, &raw_count, NULL) == VK_SUCCESS &&
       raw_count > 0) {
      vk->raw_exts = calloc(raw_count, sizeof(VkExtensionProperties));
      vk->exts = calloc(raw_count, sizeof(struct kvk_ext_prop));
      if (!vk->raw_exts || !vk->exts)
         goto fail;
      res = vk->EnumerateDeviceExtensionProperties(vk->phys, NULL, &raw_count, vk->raw_exts);
      if (res == VK_SUCCESS || res == VK_INCOMPLETE) {
         vk->raw_ext_count = raw_count;
         for (uint32_t i = 0; i < raw_count; i++) {
            const char *en = vk->raw_exts[i].extensionName;
            if (strcmp(en, "VK_EXT_external_memory_host") == 0)
               vk->has_ext_mem_host = true;
            else if (strcmp(en, "VK_EXT_external_memory_metal") == 0)
               vk->has_ext_mem_metal = true;
            else if (strcmp(en, "VK_EXT_multi_draw") == 0)
               vk->has_ext_multi_draw = true;
            else if (strcmp(en, "VK_EXT_provoking_vertex") == 0)
               vk->has_ext_provoking_vertex = true;
            else if (strcmp(en, "VK_EXT_transform_feedback") == 0)
               vk->has_ext_xfb = true;
            else if (strcmp(en, "VK_EXT_custom_border_color") == 0)
               vk->has_ext_custom_border = true;
            else if (strcmp(en, "VK_EXT_border_color_swizzle") == 0)
               vk->has_ext_border_swizzle = true;
            else if (strcmp(en, "VK_EXT_vertex_attribute_divisor") == 0)
               vk->has_ext_vertex_divisor = true;
            else if (strcmp(en, "VK_KHR_vertex_attribute_divisor") == 0)
               vk->has_khr_vertex_divisor = true;
            else if (strcmp(en, "VK_KHR_push_descriptor") == 0)
               vk->has_khr_push_descriptor = true;
            else if (strcmp(en, "VK_EXT_extended_dynamic_state") == 0)
               vk->has_ext_eds1 = true;
            else if (strcmp(en, "VK_EXT_extended_dynamic_state2") == 0)
               vk->has_ext_eds2 = true;
            else if (strcmp(en, "VK_EXT_extended_dynamic_state3") == 0)
               vk->has_ext_eds3 = true;
            else if (strcmp(en, "VK_EXT_color_write_enable") == 0)
               vk->has_ext_color_write_enable = true;
            else if (strcmp(en, "VK_EXT_depth_clip_control") == 0)
               vk->has_ext_depth_clip_ctrl = true;
            else if (strcmp(en, "VK_EXT_depth_clip_enable") == 0)
               vk->has_ext_depth_clip_en = true;
            else if (strcmp(en, "VK_EXT_line_rasterization") == 0)
               vk->has_ext_line_raster = true;
            else if (strcmp(en, "VK_KHR_line_rasterization") == 0)
               vk->has_khr_line_raster = true;
            else if (strcmp(en, "VK_EXT_robustness2") == 0)
               vk->has_ext_robustness2 = true;
            else if (strcmp(en, "VK_KHR_robustness2") == 0)
               vk->has_khr_robustness2 = true;
            else if (strcmp(en, "VK_KHR_draw_indirect_count") == 0)
               vk->has_khr_draw_indirect_count = true;
            else if (strcmp(en, "VK_EXT_host_query_reset") == 0)
               vk->has_ext_host_query_reset = true;
            else if (strcmp(en, "VK_KHR_index_type_uint8") == 0)
               vk->has_khr_index_uint8 = true;
            else if (strcmp(en, "VK_EXT_index_type_uint8") == 0)
               vk->has_ext_index_uint8 = true;
            else if (strcmp(en, "VK_EXT_primitive_topology_list_restart") == 0)
               vk->has_ext_list_restart = true;
            else if (strcmp(en, "VK_EXT_inline_uniform_block") == 0)
               vk->has_ext_inline_ubo = true;
            else if (strcmp(en, "VK_KHR_maintenance5") == 0)
               vk->has_khr_maint5 = true;
            else if (strcmp(en, "VK_EXT_shader_atomic_float") == 0)
               vk->has_ext_atomic_float = true;
            else if (strcmp(en, "VK_EXT_4444_formats") == 0)
               vk->has_ext_4444_formats = true;
            else if (strcmp(en, "VK_EXT_image_2d_view_of_3d") == 0)
               vk->has_ext_image_2d_of_3d = true;
            else if (strcmp(en, "VK_EXT_vertex_attribute_robustness") == 0)
               vk->has_ext_vertex_attr_rob = true;
            else if (strcmp(en, "VK_KHR_shader_float_controls2") == 0)
               vk->has_khr_float_controls2 = true;
            else if (strcmp(en, "VK_KHR_shader_subgroup_rotate") == 0)
               vk->has_khr_subgroup_rotate = true;
            else if (strcmp(en, "VK_KHR_shader_subgroup_uniform_control_flow") == 0)
               vk->has_khr_subgroup_unif_cf = true;
            else if (strcmp(en, "VK_KHR_workgroup_memory_explicit_layout") == 0)
               vk->has_khr_wg_mem_explicit = true;
            if (kvk_ext_is_filtered(en))
               continue;
            struct kvk_ext_prop *ep = &vk->exts[vk->ext_count++];
            snprintf(ep->name, sizeof(ep->name), "%s", en);
            ep->spec_version = vk->raw_exts[i].specVersion;
         }
      }
   }

   if (vk->GetPhysicalDeviceFeatures2) {
      void *pnext = NULL;
#define KVK_CHAIN_FEAT(cond, field, stype) do { \
         if (cond) { \
            vk->field.sType = (stype); \
            vk->field.pNext = pnext; \
            pnext = &vk->field; \
         } \
      } while (0)
      KVK_CHAIN_FEAT(vk->has_ext_provoking_vertex, feats_provoking_vertex,
                     VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT);
      KVK_CHAIN_FEAT(vk->has_ext_multi_draw, feats_multi_draw,
                     VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT);
      KVK_CHAIN_FEAT(vk->has_ext_xfb, feats_xfb,
                     VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT);
      KVK_CHAIN_FEAT(vk->has_ext_custom_border, feats_custom_border,
                     VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT);
      KVK_CHAIN_FEAT(vk->has_ext_border_swizzle, feats_border_swizzle,
                     VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BORDER_COLOR_SWIZZLE_FEATURES_EXT);
      KVK_CHAIN_FEAT(vk->has_ext_vertex_divisor || vk->has_khr_vertex_divisor, feats_vertex_divisor,
                     VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES);
      KVK_CHAIN_FEAT(vk->has_ext_eds1, feats_eds1,
                     VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT);
      KVK_CHAIN_FEAT(vk->has_ext_eds2, feats_eds2,
                     VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT);
      KVK_CHAIN_FEAT(vk->has_ext_eds3, feats_eds3,
                     VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT);
      KVK_CHAIN_FEAT(vk->has_ext_color_write_enable, feats_color_write_enable,
                     VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT);
      KVK_CHAIN_FEAT(vk->has_ext_depth_clip_ctrl, feats_depth_clip_ctrl,
                     VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT);
      KVK_CHAIN_FEAT(vk->has_ext_depth_clip_en, feats_depth_clip_en,
                     VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT);
      KVK_CHAIN_FEAT(vk->has_ext_line_raster || vk->has_khr_line_raster, feats_line_raster,
                     VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES);
      KVK_CHAIN_FEAT(vk->has_ext_robustness2 || vk->has_khr_robustness2, feats_robustness2,
                     VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_KHR);
      KVK_CHAIN_FEAT(vk->has_khr_index_uint8 || vk->has_ext_index_uint8, feats_index_uint8,
                     VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES);
      KVK_CHAIN_FEAT(vk->has_ext_list_restart, feats_list_restart,
                     VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT);
      KVK_CHAIN_FEAT(vk->has_khr_maint5, feats_maint5,
                     VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES);
      KVK_CHAIN_FEAT(vk->has_ext_atomic_float, feats_atomic_float,
                     VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT);
      KVK_CHAIN_FEAT(vk->has_ext_4444_formats, feats_4444_formats,
                     VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT);
      KVK_CHAIN_FEAT(vk->has_ext_image_2d_of_3d, feats_image_2d_of_3d,
                     VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT);
      KVK_CHAIN_FEAT(vk->has_ext_vertex_attr_rob, feats_vertex_attr_rob,
                     VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_ROBUSTNESS_FEATURES_EXT);
      KVK_CHAIN_FEAT(vk->has_khr_float_controls2, feats_float_controls2,
                     VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES);
      KVK_CHAIN_FEAT(vk->has_khr_subgroup_rotate, feats_subgroup_rotate,
                     VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES);
      KVK_CHAIN_FEAT(vk->has_khr_subgroup_unif_cf, feats_subgroup_unif_cf,
                     VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR);
      KVK_CHAIN_FEAT(vk->has_khr_wg_mem_explicit, feats_wg_mem_explicit,
                     VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR);
      if (vk->props.apiVersion >= VK_API_VERSION_1_3) {
         KVK_CHAIN_FEAT(true, feats13, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
      } else {
         KVK_CHAIN_FEAT(vk->has_ext_inline_ubo, feats_inline_ubo,
                        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES);
      }
      if (vk->props.apiVersion >= VK_API_VERSION_1_2) {
         KVK_CHAIN_FEAT(true, feats12, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
         KVK_CHAIN_FEAT(true, feats11, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES);
      }
#undef KVK_CHAIN_FEAT
      VkPhysicalDeviceFeatures2 f2 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
         .pNext = pnext,
      };
      vk->GetPhysicalDeviceFeatures2(vk->phys, &f2);
      vk->has_feats2 = true;
   }

   if (vk->GetPhysicalDeviceProperties2) {
      void *ppnext = NULL;
      if (vk->has_ext_multi_draw) {
         vk->props_multi_draw.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_PROPERTIES_EXT;
         vk->props_multi_draw.pNext = ppnext;
         ppnext = &vk->props_multi_draw;
      }
      if (vk->has_ext_xfb) {
         vk->props_xfb.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_PROPERTIES_EXT;
         vk->props_xfb.pNext = ppnext;
         ppnext = &vk->props_xfb;
      }
      if (vk->has_khr_push_descriptor) {
         vk->props_push_desc.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES;
         vk->props_push_desc.pNext = ppnext;
         ppnext = &vk->props_push_desc;
      }
      if (vk->has_ext_custom_border) {
         vk->props_custom_border.sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_PROPERTIES_EXT;
         vk->props_custom_border.pNext = ppnext;
         ppnext = &vk->props_custom_border;
      }
      if (vk->props.apiVersion >= VK_API_VERSION_1_3) {
         vk->props13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
         vk->props13.pNext = ppnext;
         ppnext = &vk->props13;
      }
      if (ppnext) {
         VkPhysicalDeviceProperties2 p2 = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = ppnext,
         };
         vk->GetPhysicalDeviceProperties2(vk->phys, &p2);
      }
   }
   vk->max_buffer_size = vk->props13.maxBufferSize;
   vk->max_custom_border_samplers = vk->props_custom_border.maxCustomBorderColorSamplers;
   vk->wsi_linear_align_B = 16u;

   if (vk->feats13.dynamicRendering)
      vk->ext_feature_bits |= KVK_EXT_FEAT_DYNAMIC_RENDERING;
   if (vk->feats13.synchronization2)
      vk->ext_feature_bits |= KVK_EXT_FEAT_SYNCHRONIZATION2;
   if (vk->feats12.timelineSemaphore)
      vk->ext_feature_bits |= KVK_EXT_FEAT_TIMELINE_SEMAPHORE;
   if (vk->feats12.bufferDeviceAddress)
      vk->ext_feature_bits |= KVK_EXT_FEAT_BUFFER_DEV_ADDR;
   if (vk->has_ext_multi_draw && vk->feats_multi_draw.multiDraw) {
      vk->ext_feature_bits |= KVK_EXT_FEAT_MULTI_DRAW;
      vk->max_multi_draw_count = vk->props_multi_draw.maxMultiDrawCount;
   }
   if (vk->has_ext_provoking_vertex && vk->feats_provoking_vertex.provokingVertexLast)
      vk->ext_feature_bits |= KVK_EXT_FEAT_PROVOKING_VERTEX;
   if (vk->feats12.descriptorIndexing)
      vk->ext_feature_bits |= KVK_EXT_FEAT_DESC_INDEXING;
   if (vk->feats11.shaderDrawParameters)
      vk->ext_feature_bits |= KVK_EXT_FEAT_SHADER_DRAW_PARAMS;

   /* Wave 3B extended feature bits */
   if (vk->has_ext_xfb && vk->feats_xfb.transformFeedback) {
      vk->ext_feature_bits2 |= KVK_EXT_FEAT2_XFB;
      vk->max_xfb_streams = vk->props_xfb.maxTransformFeedbackStreams;
      vk->max_xfb_buffers = vk->props_xfb.maxTransformFeedbackBuffers;
   }
   if (vk->has_ext_custom_border && vk->feats_custom_border.customBorderColors)
      vk->ext_feature_bits2 |= KVK_EXT_FEAT2_CUSTOM_BORDER;
   if (vk->has_ext_border_swizzle && vk->feats_border_swizzle.borderColorSwizzle)
      vk->ext_feature_bits2 |= KVK_EXT_FEAT2_BORDER_SWIZZLE;
   if ((vk->has_ext_vertex_divisor || vk->has_khr_vertex_divisor) &&
       vk->feats_vertex_divisor.vertexAttributeInstanceRateDivisor)
      vk->ext_feature_bits2 |= KVK_EXT_FEAT2_VERTEX_DIVISOR;
   if (vk->has_khr_push_descriptor) {
      vk->ext_feature_bits2 |= KVK_EXT_FEAT2_PUSH_DESCRIPTOR;
      vk->max_push_descriptors = vk->props_push_desc.maxPushDescriptors;
   }
   if (vk->has_ext_eds1 && vk->feats_eds1.extendedDynamicState)
      vk->ext_feature_bits2 |= KVK_EXT_FEAT2_EDS1;
   if (vk->has_ext_eds2 && vk->feats_eds2.extendedDynamicState2)
      vk->ext_feature_bits2 |= KVK_EXT_FEAT2_EDS2;
   if (vk->has_ext_eds3) {
      const VkBool32 *eb = (const VkBool32 *)((const uint8_t *)&vk->feats_eds3 +
                           offsetof(VkPhysicalDeviceExtendedDynamicState3FeaturesEXT,
                                    extendedDynamicState3TessellationDomainOrigin));
      size_t neb = (sizeof(vk->feats_eds3) -
                    offsetof(VkPhysicalDeviceExtendedDynamicState3FeaturesEXT,
                             extendedDynamicState3TessellationDomainOrigin)) /
                   sizeof(VkBool32);
      for (size_t i = 0; i < neb; i++) {
         if (eb[i]) {
            vk->ext_feature_bits2 |= KVK_EXT_FEAT2_EDS3;
            break;
         }
      }
   }
   if (vk->has_ext_color_write_enable && vk->feats_color_write_enable.colorWriteEnable)
      vk->ext_feature_bits2 |= KVK_EXT_FEAT2_COLOR_WRITE_EN;
   if (vk->has_ext_depth_clip_ctrl && vk->feats_depth_clip_ctrl.depthClipControl)
      vk->ext_feature_bits2 |= KVK_EXT_FEAT2_DEPTH_CLIP_CTRL;
   if (vk->has_ext_depth_clip_en && vk->feats_depth_clip_en.depthClipEnable)
      vk->ext_feature_bits2 |= KVK_EXT_FEAT2_DEPTH_CLIP_EN;
   if ((vk->has_ext_line_raster || vk->has_khr_line_raster) &&
       (vk->feats_line_raster.rectangularLines || vk->feats_line_raster.bresenhamLines ||
        vk->feats_line_raster.smoothLines || vk->feats_line_raster.stippledRectangularLines ||
        vk->feats_line_raster.stippledBresenhamLines || vk->feats_line_raster.stippledSmoothLines))
      vk->ext_feature_bits2 |= KVK_EXT_FEAT2_LINE_RASTER;
   if ((vk->has_ext_robustness2 || vk->has_khr_robustness2) &&
       (vk->feats_robustness2.robustBufferAccess2 ||
        vk->feats_robustness2.robustImageAccess2 ||
        vk->feats_robustness2.nullDescriptor))
      vk->ext_feature_bits2 |= KVK_EXT_FEAT2_ROBUSTNESS2;
   if (vk->has_khr_draw_indirect_count || vk->feats12.drawIndirectCount)
      vk->ext_feature_bits2 |= KVK_EXT_FEAT2_DRAW_IND_COUNT;
   if (vk->has_ext_host_query_reset || vk->feats12.hostQueryReset)
      vk->ext_feature_bits2 |= KVK_EXT_FEAT2_HOST_QUERY_RESET;
   if ((vk->has_khr_index_uint8 || vk->has_ext_index_uint8) &&
       vk->feats_index_uint8.indexTypeUint8)
      vk->ext_feature_bits2 |= KVK_EXT_FEAT2_INDEX_UINT8;
   if (vk->has_ext_list_restart && vk->feats_list_restart.primitiveTopologyListRestart)
      vk->ext_feature_bits2 |= KVK_EXT_FEAT2_LIST_RESTART;
   if (vk->feats13.inlineUniformBlock ||
       (vk->has_ext_inline_ubo && vk->feats_inline_ubo.inlineUniformBlock))
      vk->ext_feature_bits2 |= KVK_EXT_FEAT2_INLINE_UBO;
   if (vk->feats12.samplerFilterMinmax)
      vk->ext_feature_bits2 |= KVK_EXT_FEAT2_SAMPLER_MINMAX;

   if (vk->has_khr_maint5 && vk->feats_maint5.maintenance5)
      vk->ext_feature_bits3 |= KVK_EXT_FEAT3_MAINTENANCE5;
   if (vk->has_ext_atomic_float &&
       (vk->feats_atomic_float.shaderBufferFloat32Atomics ||
        vk->feats_atomic_float.shaderBufferFloat32AtomicAdd ||
        vk->feats_atomic_float.shaderSharedFloat32Atomics ||
        vk->feats_atomic_float.shaderSharedFloat32AtomicAdd ||
        vk->feats_atomic_float.shaderImageFloat32Atomics ||
        vk->feats_atomic_float.shaderImageFloat32AtomicAdd))
      vk->ext_feature_bits3 |= KVK_EXT_FEAT3_ATOMIC_FLOAT;
   if (vk->has_ext_4444_formats &&
       (vk->feats_4444_formats.formatA4R4G4B4 || vk->feats_4444_formats.formatA4B4G4R4))
      vk->ext_feature_bits3 |= KVK_EXT_FEAT3_4444_FORMATS;
   if (vk->has_ext_image_2d_of_3d &&
       (vk->feats_image_2d_of_3d.image2DViewOf3D || vk->feats_image_2d_of_3d.sampler2DViewOf3D))
      vk->ext_feature_bits3 |= KVK_EXT_FEAT3_IMAGE_2D_OF_3D;
   if (vk->has_ext_vertex_attr_rob && vk->feats_vertex_attr_rob.vertexAttributeRobustness)
      vk->ext_feature_bits3 |= KVK_EXT_FEAT3_VERTEX_ATTR_ROB;
   if (vk->has_khr_float_controls2 && vk->feats_float_controls2.shaderFloatControls2)
      vk->ext_feature_bits3 |= KVK_EXT_FEAT3_FLOAT_CONTROLS2;
   if (vk->has_khr_subgroup_rotate && vk->feats_subgroup_rotate.shaderSubgroupRotate)
      vk->ext_feature_bits3 |= KVK_EXT_FEAT3_SUBGROUP_ROTATE;
   if (vk->has_khr_subgroup_unif_cf && vk->feats_subgroup_unif_cf.shaderSubgroupUniformControlFlow)
      vk->ext_feature_bits3 |= KVK_EXT_FEAT3_SUBGROUP_UNIF_CF;
   if (vk->has_khr_wg_mem_explicit && vk->feats_wg_mem_explicit.workgroupMemoryExplicitLayout)
      vk->ext_feature_bits3 |= KVK_EXT_FEAT3_WG_MEM_EXPLICIT;
   vk->ext_feature_bits3 |= KVK_EXT_FEAT3_QUERY_SHADOW;

   vk->GetPhysicalDeviceMemoryProperties(vk->phys, &vk->mem_props);

   vk->qf_count = 8;
   vk->GetPhysicalDeviceQueueFamilyProperties(vk->phys, &vk->qf_count, vk->qf_props);
   if (vk->qf_count == 0) {
      kh_log(h, KOSM_HOST_LOG_WARN, "vk-split: no queue families");
      goto fail;
   }

   for (uint32_t f = 0; f < KVK_FORMAT_PROPS_COUNT; f++) {
      if (vk->GetPhysicalDeviceFormatProperties2) {
         VkFormatProperties3 fp3 = { .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3 };
         VkFormatProperties2 fp2 = {
            .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
            .pNext = &fp3,
         };
         vk->GetPhysicalDeviceFormatProperties2(vk->phys, (VkFormat)f, &fp2);
         vk->fmt_props[f].linear_tiling_features = kosm_u64_make(
            fp3.linearTilingFeatures ? fp3.linearTilingFeatures : (uint64_t)fp2.formatProperties.linearTilingFeatures);
         vk->fmt_props[f].optimal_tiling_features = kosm_u64_make(
            fp3.optimalTilingFeatures ? fp3.optimalTilingFeatures : (uint64_t)fp2.formatProperties.optimalTilingFeatures);
         vk->fmt_props[f].buffer_features = kosm_u64_make(
            fp3.bufferFeatures ? fp3.bufferFeatures : (uint64_t)fp2.formatProperties.bufferFeatures);
      } else {
         VkFormatProperties fp = {0};
         vk->GetPhysicalDeviceFormatProperties(vk->phys, (VkFormat)f, &fp);
         vk->fmt_props[f].linear_tiling_features = kosm_u64_make(fp.linearTilingFeatures);
         vk->fmt_props[f].optimal_tiling_features = kosm_u64_make(fp.optimalTilingFeatures);
         vk->fmt_props[f].buffer_features = kosm_u64_make(fp.bufferFeatures);
      }
   }

   /* Query extension formats outside 0..184 (VK_EXT_4444_formats) */
   static const VkFormat k_ext_fmts[] = {
      VK_FORMAT_A4R4G4B4_UNORM_PACK16,
      VK_FORMAT_A4B4G4R4_UNORM_PACK16,
   };
   vk->ext_fmt_props_count = 0;
   for (uint32_t i = 0; i < (uint32_t)(sizeof(k_ext_fmts) / sizeof(k_ext_fmts[0])) &&
                        vk->ext_fmt_props_count < KVK_EXT_FORMAT_PROPS_MAX; i++) {
      struct kvk_ext_format_props *ef = &vk->ext_fmt_props[vk->ext_fmt_props_count++];
      ef->format = (uint32_t)k_ext_fmts[i];
      ef->pad = 0;
      if (vk->GetPhysicalDeviceFormatProperties2) {
         VkFormatProperties3 fp3 = { .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3 };
         VkFormatProperties2 fp2 = {
            .sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2,
            .pNext = &fp3,
         };
         vk->GetPhysicalDeviceFormatProperties2(vk->phys, k_ext_fmts[i], &fp2);
         ef->props.linear_tiling_features = kosm_u64_make(
            fp3.linearTilingFeatures ? fp3.linearTilingFeatures : (uint64_t)fp2.formatProperties.linearTilingFeatures);
         ef->props.optimal_tiling_features = kosm_u64_make(
            fp3.optimalTilingFeatures ? fp3.optimalTilingFeatures : (uint64_t)fp2.formatProperties.optimalTilingFeatures);
         ef->props.buffer_features = kosm_u64_make(
            fp3.bufferFeatures ? fp3.bufferFeatures : (uint64_t)fp2.formatProperties.bufferFeatures);
      } else {
         VkFormatProperties fp = {0};
         vk->GetPhysicalDeviceFormatProperties(vk->phys, k_ext_fmts[i], &fp);
         ef->props.linear_tiling_features = kosm_u64_make(fp.linearTilingFeatures);
         ef->props.optimal_tiling_features = kosm_u64_make(fp.optimalTilingFeatures);
         ef->props.buffer_features = kosm_u64_make(fp.bufferFeatures);
      }
   }

   /* Pick native memory type indices for Type 0 (DEVICE_LOCAL MTLHeap) and
    * Type 1 (HOST_VISIBLE external_memory_host import fallback). */
   vk->device_local_mem_type = 0;
   vk->host_import_mem_type = 0;
   bool found_pure_dl = false, found_any_dl = false, found_host = false;
   for (uint32_t i = 0; i < vk->mem_props.memoryTypeCount; i++) {
      VkMemoryPropertyFlags pf = vk->mem_props.memoryTypes[i].propertyFlags;
      if ((pf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
          !(pf & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) && !found_pure_dl) {
         vk->device_local_mem_type = i;
         found_pure_dl = true;
         found_any_dl = true;
      } else if ((pf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && !found_any_dl) {
         vk->device_local_mem_type = i;
         found_any_dl = true;
      }
      if ((pf & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
             (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) &&
          !found_host) {
         vk->host_import_mem_type = i;
         found_host = true;
      }
   }

   kvk_compile_pool_start(h, vk);

   h->vk = vk;
   kh_log(h, KOSM_HOST_LOG_INFO,
          "kosm: vk-split ready (%s, ext_feats=0x%x, ext_feats2=0x%x, max_multi_draw=%u, xfb=%u/%u, push_desc=%u)",
          vk->props.deviceName, vk->ext_feature_bits, vk->ext_feature_bits2,
          vk->max_multi_draw_count, vk->max_xfb_streams, vk->max_xfb_buffers,
          vk->max_push_descriptors);
   return true;

fail:
   if (vk->instance && vk->DestroyInstance)
      vk->DestroyInstance(vk->instance, NULL);
   free(vk->exts);
   free(vk->raw_exts);
   free(vk);
   dlclose(dl);
   return false;
}

void
kh_vk_host_fini(struct kosm_host *h)
{
   if (!h || !h->vk)
      return;
   struct kh_vk_host *vk = h->vk;
   h->vk = NULL;
   kvk_compile_pool_stop(h, vk);
   if (vk->instance && vk->DestroyInstance)
      vk->DestroyInstance(vk->instance, NULL);
   if (vk->set_mtl_device)
      vk->set_mtl_device(NULL);
   free(vk->exts);
   free(vk->raw_exts);
   if (vk->dl)
      dlclose(vk->dl);
   free(vk);
}

/* ------------------------------------------------------------------------
 * Device dispatch loader & cleanup helpers
 * ------------------------------------------------------------------------ */

static bool
kvk_load_dev_fns(struct kh_vk_host *vhost, VkDevice dev, struct kvk_dev_fns *fn)
{
#define KVK_DPROC(name) \
   fn->name = (PFN_vk##name)vhost->GetDeviceProcAddr(dev, "vk" #name)

   KVK_DPROC(DestroyDevice);
   KVK_DPROC(DeviceWaitIdle);
   KVK_DPROC(GetDeviceQueue);
   KVK_DPROC(AllocateMemory);
   KVK_DPROC(FreeMemory);
   KVK_DPROC(GetMemoryHostPointerPropertiesEXT);
   KVK_DPROC(CreateBuffer);
   KVK_DPROC(DestroyBuffer);
   KVK_DPROC(BindBufferMemory);
   KVK_DPROC(GetBufferMemoryRequirements);
   KVK_DPROC(GetBufferDeviceAddress);
   if (!fn->GetBufferDeviceAddress)
      fn->GetBufferDeviceAddress =
         (PFN_vkGetBufferDeviceAddress)vhost->GetDeviceProcAddr(dev, "vkGetBufferDeviceAddressKHR");
   KVK_DPROC(CreateImage);
   KVK_DPROC(DestroyImage);
   KVK_DPROC(BindImageMemory);
   KVK_DPROC(GetImageMemoryRequirements);
   KVK_DPROC(GetImageSubresourceLayout);
   KVK_DPROC(CreateImageView);
   KVK_DPROC(DestroyImageView);
   KVK_DPROC(CreateBufferView);
   KVK_DPROC(DestroyBufferView);
   KVK_DPROC(CreateSampler);
   KVK_DPROC(DestroySampler);
   KVK_DPROC(CreateDescriptorSetLayout);
   KVK_DPROC(DestroyDescriptorSetLayout);
   KVK_DPROC(CreatePipelineLayout);
   KVK_DPROC(DestroyPipelineLayout);
   KVK_DPROC(CreateDescriptorPool);
   KVK_DPROC(DestroyDescriptorPool);
   KVK_DPROC(ResetDescriptorPool);
   KVK_DPROC(AllocateDescriptorSets);
   KVK_DPROC(FreeDescriptorSets);
   KVK_DPROC(UpdateDescriptorSets);
   KVK_DPROC(CreateRenderPass);
   KVK_DPROC(CreateRenderPass2);
   if (!fn->CreateRenderPass2)
      fn->CreateRenderPass2 =
         (PFN_vkCreateRenderPass2)vhost->GetDeviceProcAddr(dev, "vkCreateRenderPass2KHR");
   KVK_DPROC(DestroyRenderPass);
   KVK_DPROC(CreateFramebuffer);
   KVK_DPROC(DestroyFramebuffer);
   KVK_DPROC(CreateShaderModule);
   KVK_DPROC(DestroyShaderModule);
   KVK_DPROC(CreateGraphicsPipelines);
   KVK_DPROC(CreateComputePipelines);
   KVK_DPROC(DestroyPipeline);
   KVK_DPROC(CreateSemaphore);
   KVK_DPROC(DestroySemaphore);
   KVK_DPROC(SignalSemaphore);
   if (!fn->SignalSemaphore)
      fn->SignalSemaphore =
         (PFN_vkSignalSemaphore)vhost->GetDeviceProcAddr(dev, "vkSignalSemaphoreKHR");
   KVK_DPROC(WaitSemaphores);
   if (!fn->WaitSemaphores)
      fn->WaitSemaphores =
         (PFN_vkWaitSemaphores)vhost->GetDeviceProcAddr(dev, "vkWaitSemaphoresKHR");
   KVK_DPROC(GetSemaphoreCounterValue);
   if (!fn->GetSemaphoreCounterValue)
      fn->GetSemaphoreCounterValue =
         (PFN_vkGetSemaphoreCounterValue)vhost->GetDeviceProcAddr(dev, "vkGetSemaphoreCounterValueKHR");
   KVK_DPROC(CreateQueryPool);
   KVK_DPROC(DestroyQueryPool);
   KVK_DPROC(GetQueryPoolResults);
   KVK_DPROC(ResetQueryPool);
   if (!fn->ResetQueryPool)
      fn->ResetQueryPool =
         (PFN_vkResetQueryPool)vhost->GetDeviceProcAddr(dev, "vkResetQueryPoolEXT");
   KVK_DPROC(CreateEvent);
   KVK_DPROC(DestroyEvent);
   KVK_DPROC(SetEvent);
   KVK_DPROC(ResetEvent);
   KVK_DPROC(GetEventStatus);
   KVK_DPROC(CreatePipelineCache);
   KVK_DPROC(DestroyPipelineCache);
   KVK_DPROC(GetPipelineCacheData);
   KVK_DPROC(CreateCommandPool);
   KVK_DPROC(DestroyCommandPool);
   KVK_DPROC(ResetCommandPool);
   KVK_DPROC(AllocateCommandBuffers);
   KVK_DPROC(BeginCommandBuffer);
   KVK_DPROC(EndCommandBuffer);
   KVK_DPROC(QueueSubmit);
   KVK_DPROC(QueueWaitIdle);

   KVK_DPROC(CmdBindPipeline);
   KVK_DPROC(CmdBindDescriptorSets);
   KVK_DPROC(CmdBindVertexBuffers);
   KVK_DPROC(CmdBindIndexBuffer);
   KVK_DPROC(CmdSetViewport);
   KVK_DPROC(CmdSetScissor);
   KVK_DPROC(CmdPushConstants);
   KVK_DPROC(CmdBeginRenderPass);
   KVK_DPROC(CmdNextSubpass);
   KVK_DPROC(CmdEndRenderPass);
   KVK_DPROC(CmdBeginRendering);
   if (!fn->CmdBeginRendering)
      fn->CmdBeginRendering =
         (PFN_vkCmdBeginRendering)vhost->GetDeviceProcAddr(dev, "vkCmdBeginRenderingKHR");
   KVK_DPROC(CmdEndRendering);
   if (!fn->CmdEndRendering)
      fn->CmdEndRendering =
         (PFN_vkCmdEndRendering)vhost->GetDeviceProcAddr(dev, "vkCmdEndRenderingKHR");
   KVK_DPROC(CmdDraw);
   KVK_DPROC(CmdDrawIndexed);
   KVK_DPROC(CmdDrawIndirect);
   KVK_DPROC(CmdDrawIndexedIndirect);
   KVK_DPROC(CmdDispatch);
   KVK_DPROC(CmdDispatchIndirect);
   KVK_DPROC(CmdCopyBuffer);
   KVK_DPROC(CmdCopyImage);
   KVK_DPROC(CmdBlitImage);
   KVK_DPROC(CmdCopyBufferToImage);
   KVK_DPROC(CmdCopyImageToBuffer);
   KVK_DPROC(CmdClearColorImage);
   KVK_DPROC(CmdClearDepthStencilImage);
   KVK_DPROC(CmdFillBuffer);
   KVK_DPROC(CmdUpdateBuffer);
   KVK_DPROC(CmdPipelineBarrier);
   KVK_DPROC(CmdSetLineWidth);
   KVK_DPROC(CmdSetDepthBias);
   KVK_DPROC(CmdSetBlendConstants);
   KVK_DPROC(CmdSetDepthBounds);
   KVK_DPROC(CmdSetStencilCompareMask);
   KVK_DPROC(CmdSetStencilWriteMask);
   KVK_DPROC(CmdSetStencilReference);
   KVK_DPROC(CmdSetCullMode);
   if (!fn->CmdSetCullMode)
      fn->CmdSetCullMode =
         (PFN_vkCmdSetCullMode)vhost->GetDeviceProcAddr(dev, "vkCmdSetCullModeEXT");
   KVK_DPROC(CmdSetFrontFace);
   if (!fn->CmdSetFrontFace)
      fn->CmdSetFrontFace =
         (PFN_vkCmdSetFrontFace)vhost->GetDeviceProcAddr(dev, "vkCmdSetFrontFaceEXT");
   KVK_DPROC(CmdSetPrimitiveTopology);
   if (!fn->CmdSetPrimitiveTopology)
      fn->CmdSetPrimitiveTopology =
         (PFN_vkCmdSetPrimitiveTopology)vhost->GetDeviceProcAddr(dev, "vkCmdSetPrimitiveTopologyEXT");
   KVK_DPROC(CmdResetQueryPool);
   KVK_DPROC(CmdBeginQuery);
   KVK_DPROC(CmdEndQuery);
   KVK_DPROC(CmdWriteTimestamp);
   KVK_DPROC(CmdResolveImage);
   KVK_DPROC(CmdDrawMultiEXT);
   KVK_DPROC(CmdDrawMultiIndexedEXT);
   KVK_DPROC(CmdPipelineBarrier2);
   if (!fn->CmdPipelineBarrier2)
      fn->CmdPipelineBarrier2 =
         (PFN_vkCmdPipelineBarrier2)vhost->GetDeviceProcAddr(dev, "vkCmdPipelineBarrier2KHR");

   /* Wave 3B command entrypoints (with core/KHR/EXT fallbacks) */
   KVK_DPROC(CmdSetViewportWithCount);
   if (!fn->CmdSetViewportWithCount)
      fn->CmdSetViewportWithCount =
         (PFN_vkCmdSetViewportWithCount)vhost->GetDeviceProcAddr(dev, "vkCmdSetViewportWithCountEXT");
   KVK_DPROC(CmdSetScissorWithCount);
   if (!fn->CmdSetScissorWithCount)
      fn->CmdSetScissorWithCount =
         (PFN_vkCmdSetScissorWithCount)vhost->GetDeviceProcAddr(dev, "vkCmdSetScissorWithCountEXT");
   KVK_DPROC(CmdBindVertexBuffers2);
   if (!fn->CmdBindVertexBuffers2)
      fn->CmdBindVertexBuffers2 =
         (PFN_vkCmdBindVertexBuffers2)vhost->GetDeviceProcAddr(dev, "vkCmdBindVertexBuffers2EXT");
   KVK_DPROC(CmdSetDepthTestEnable);
   if (!fn->CmdSetDepthTestEnable)
      fn->CmdSetDepthTestEnable =
         (PFN_vkCmdSetDepthTestEnable)vhost->GetDeviceProcAddr(dev, "vkCmdSetDepthTestEnableEXT");
   KVK_DPROC(CmdSetDepthWriteEnable);
   if (!fn->CmdSetDepthWriteEnable)
      fn->CmdSetDepthWriteEnable =
         (PFN_vkCmdSetDepthWriteEnable)vhost->GetDeviceProcAddr(dev, "vkCmdSetDepthWriteEnableEXT");
   KVK_DPROC(CmdSetDepthCompareOp);
   if (!fn->CmdSetDepthCompareOp)
      fn->CmdSetDepthCompareOp =
         (PFN_vkCmdSetDepthCompareOp)vhost->GetDeviceProcAddr(dev, "vkCmdSetDepthCompareOpEXT");
   KVK_DPROC(CmdSetDepthBoundsTestEnable);
   if (!fn->CmdSetDepthBoundsTestEnable)
      fn->CmdSetDepthBoundsTestEnable =
         (PFN_vkCmdSetDepthBoundsTestEnable)vhost->GetDeviceProcAddr(dev, "vkCmdSetDepthBoundsTestEnableEXT");
   KVK_DPROC(CmdSetStencilTestEnable);
   if (!fn->CmdSetStencilTestEnable)
      fn->CmdSetStencilTestEnable =
         (PFN_vkCmdSetStencilTestEnable)vhost->GetDeviceProcAddr(dev, "vkCmdSetStencilTestEnableEXT");
   KVK_DPROC(CmdSetStencilOp);
   if (!fn->CmdSetStencilOp)
      fn->CmdSetStencilOp =
         (PFN_vkCmdSetStencilOp)vhost->GetDeviceProcAddr(dev, "vkCmdSetStencilOpEXT");
   KVK_DPROC(CmdSetRasterizerDiscardEnable);
   if (!fn->CmdSetRasterizerDiscardEnable)
      fn->CmdSetRasterizerDiscardEnable =
         (PFN_vkCmdSetRasterizerDiscardEnable)vhost->GetDeviceProcAddr(dev, "vkCmdSetRasterizerDiscardEnableEXT");
   KVK_DPROC(CmdSetDepthBiasEnable);
   if (!fn->CmdSetDepthBiasEnable)
      fn->CmdSetDepthBiasEnable =
         (PFN_vkCmdSetDepthBiasEnable)vhost->GetDeviceProcAddr(dev, "vkCmdSetDepthBiasEnableEXT");
   KVK_DPROC(CmdSetPrimitiveRestartEnable);
   if (!fn->CmdSetPrimitiveRestartEnable)
      fn->CmdSetPrimitiveRestartEnable =
         (PFN_vkCmdSetPrimitiveRestartEnable)vhost->GetDeviceProcAddr(dev, "vkCmdSetPrimitiveRestartEnableEXT");
   KVK_DPROC(CmdSetPatchControlPointsEXT);
   KVK_DPROC(CmdSetLogicOpEXT);
   KVK_DPROC(CmdSetColorWriteEnableEXT);
   KVK_DPROC(CmdSetPolygonModeEXT);
   KVK_DPROC(CmdSetDepthClampEnableEXT);
   KVK_DPROC(CmdSetColorBlendEnableEXT);
   KVK_DPROC(CmdSetColorBlendEquationEXT);
   KVK_DPROC(CmdSetColorWriteMaskEXT);
   KVK_DPROC(CmdSetLogicOpEnableEXT);
   KVK_DPROC(CmdSetProvokingVertexModeEXT);
   KVK_DPROC(CmdSetLineStipple);
   if (!fn->CmdSetLineStipple)
      fn->CmdSetLineStipple =
         (PFN_vkCmdSetLineStipple)vhost->GetDeviceProcAddr(dev, "vkCmdSetLineStippleKHR");
   if (!fn->CmdSetLineStipple)
      fn->CmdSetLineStipple =
         (PFN_vkCmdSetLineStipple)vhost->GetDeviceProcAddr(dev, "vkCmdSetLineStippleEXT");
   KVK_DPROC(CmdPushDescriptorSet);
   if (!fn->CmdPushDescriptorSet)
      fn->CmdPushDescriptorSet =
         (PFN_vkCmdPushDescriptorSet)vhost->GetDeviceProcAddr(dev, "vkCmdPushDescriptorSetKHR");
   KVK_DPROC(CmdBindTransformFeedbackBuffersEXT);
   KVK_DPROC(CmdBeginTransformFeedbackEXT);
   KVK_DPROC(CmdEndTransformFeedbackEXT);
   KVK_DPROC(CmdDrawIndirectByteCountEXT);
   KVK_DPROC(CmdBeginQueryIndexedEXT);
   KVK_DPROC(CmdEndQueryIndexedEXT);
   KVK_DPROC(CmdClearAttachments);
   KVK_DPROC(CmdDrawIndirectCount);
   if (!fn->CmdDrawIndirectCount)
      fn->CmdDrawIndirectCount =
         (PFN_vkCmdDrawIndirectCount)vhost->GetDeviceProcAddr(dev, "vkCmdDrawIndirectCountKHR");
   if (!fn->CmdDrawIndirectCount)
      fn->CmdDrawIndirectCount =
         (PFN_vkCmdDrawIndirectCount)vhost->GetDeviceProcAddr(dev, "vkCmdDrawIndirectCountAMD");
   KVK_DPROC(CmdDrawIndexedIndirectCount);
   if (!fn->CmdDrawIndexedIndirectCount)
      fn->CmdDrawIndexedIndirectCount =
         (PFN_vkCmdDrawIndexedIndirectCount)vhost->GetDeviceProcAddr(dev, "vkCmdDrawIndexedIndirectCountKHR");
   if (!fn->CmdDrawIndexedIndirectCount)
      fn->CmdDrawIndexedIndirectCount =
         (PFN_vkCmdDrawIndexedIndirectCount)vhost->GetDeviceProcAddr(dev, "vkCmdDrawIndexedIndirectCountAMD");
   KVK_DPROC(CmdCopyQueryPoolResults);
   KVK_DPROC(CmdSetEvent);
   KVK_DPROC(CmdResetEvent);
   KVK_DPROC(CmdWaitEvents);
   KVK_DPROC(CmdDispatchBase);
   if (!fn->CmdDispatchBase)
      fn->CmdDispatchBase =
         (PFN_vkCmdDispatchBase)vhost->GetDeviceProcAddr(dev, "vkCmdDispatchBaseKHR");
   KVK_DPROC(CmdBindIndexBuffer2);
   if (!fn->CmdBindIndexBuffer2)
      fn->CmdBindIndexBuffer2 =
         (PFN_vkCmdBindIndexBuffer2)vhost->GetDeviceProcAddr(dev, "vkCmdBindIndexBuffer2KHR");
#undef KVK_DPROC

   return fn->DestroyDevice && fn->DeviceWaitIdle && fn->GetDeviceQueue &&
          fn->AllocateMemory && fn->FreeMemory && fn->CreateCommandPool &&
          fn->DestroyCommandPool && fn->ResetCommandPool &&
          fn->AllocateCommandBuffers && fn->BeginCommandBuffer &&
          fn->EndCommandBuffer && fn->QueueSubmit &&
          fn->CreateSemaphore && fn->DestroySemaphore &&
          fn->WaitSemaphores && fn->GetSemaphoreCounterValue;
}

static void
kvk_desc_pool_clear_sets(struct kh_vk_ctx *vk, struct kvk_host_desc_pool *dp, uint32_t pool_id)
{
   if (!dp)
      return;
   for (uint32_t i = 0; i < dp->count; i++) {
      struct kvk_host_obj *so = kvk_obj_get(vk, dp->set_ids[i], KVK_OBJ_DESC_SET);
      if (so && so->aux == pool_id)
         kvk_obj_clear(vk, dp->set_ids[i]);
   }
   dp->count = 0;
}

static void
kvk_desc_pool_add_set(struct kvk_host_desc_pool *dp, uint32_t set_id)
{
   if (!dp)
      return;
   if (dp->count == dp->cap) {
      uint32_t ncap = dp->cap ? dp->cap * 2u : 32u;
      uint32_t *m = realloc(dp->set_ids, ncap * sizeof(*m));
      if (!m)
         return;
      dp->set_ids = m;
      dp->cap = ncap;
   }
   dp->set_ids[dp->count++] = set_id;
}

static void
kvk_desc_pool_remove_set(struct kvk_host_desc_pool *dp, uint32_t set_id)
{
   if (!dp)
      return;
   for (uint32_t i = 0; i < dp->count; i++) {
      if (dp->set_ids[i] == set_id) {
         dp->set_ids[i] = dp->set_ids[--dp->count];
         return;
      }
   }
}

static bool
kvk_has_pending_for_dev_locked(struct kh_vk_ctx *vk, struct kvk_host_dev *hdev)
{
   for (struct kvk_pending_submit *p = vk->complete_head; p; p = p->next) {
      if (p->hq && p->hq->hdev == hdev)
         return true;
   }
   return false;
}

static void
kvk_destroy_host_queue(struct kvk_host_queue *hq)
{
   if (!hq)
      return;
   struct kvk_host_dev *hdev = hq->hdev;
   if (hdev && hdev->dev) {
      for (uint32_t i = 0; i < KVK_CB_SLOTS; i++) {
         if (hq->pools[i])
            hdev->fn.DestroyCommandPool(hdev->dev, hq->pools[i], NULL);
      }
      if (hq->timeline_sem)
         hdev->fn.DestroySemaphore(hdev->dev, hq->timeline_sem, NULL);
   }
   for (uint32_t i = 0; i < hq->coalesce_query_count; i++)
      kvk_qp_release(hq->coalesce_queries[i].hqp);
   hq->coalesce_query_count = 0;
   for (uint32_t i = 0; i < KVK_CB_SLOTS; i++)
      free(hq->slot_cbs[i]);
   free(hq);
}

static VkCommandBuffer
kvk_queue_slot_get_cb(struct kvk_host_queue *hq, uint32_t slot, uint32_t idx)
{
   if (idx < hq->slot_cb_cap[slot])
      return hq->slot_cbs[slot][idx];
   uint32_t old_cap = hq->slot_cb_cap[slot];
   uint32_t new_cap = old_cap ? old_cap * 2u : 8u;
   while (new_cap <= idx)
      new_cap *= 2u;
   VkCommandBuffer *arr = realloc(hq->slot_cbs[slot], (size_t)new_cap * sizeof(*arr));
   if (!arr)
      return VK_NULL_HANDLE;
   hq->slot_cbs[slot] = arr;
   uint32_t add = new_cap - old_cap;
   VkCommandBufferAllocateInfo cbai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = hq->pools[slot],
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = add,
   };
   if (hq->hdev->fn.AllocateCommandBuffers(hq->hdev->dev, &cbai, arr + old_cap) != VK_SUCCESS)
      return VK_NULL_HANDLE;
   hq->slot_cb_cap[slot] = new_cap;
   return arr[idx];
}

static void kvk_flush_dev_coalesced(struct kh_vk_ctx *vk, struct kvk_host_dev *hdev);
static void kvk_flush_all_coalesced(struct kh_vk_ctx *vk);

static void
kvk_destroy_device_and_children(struct kh_vk_ctx *vk, uint32_t dev_id, bool wait_complete)
{
   struct kvk_host_obj *dobj = kvk_obj_get(vk, dev_id, KVK_OBJ_DEVICE);
   if (!dobj)
      return;
   struct kvk_host_dev *hdev = dobj->extra;
   if (!hdev) {
      kvk_obj_clear(vk, dev_id);
      return;
   }

   kvk_flush_dev_coalesced(vk, hdev);

   if (hdev->dev && hdev->fn.DeviceWaitIdle)
      hdev->fn.DeviceWaitIdle(hdev->dev);

   /* Ensure all in-flight E-core pipeline compile jobs finish before tearing
    * down pipelines, refcounted layouts/shaders/render passes, or VkDevice. */
   kvk_wait_pending_compiles(vk);

   /* Unblock any cross-context waiters on this context's show_events before
    * destroying queues/semaphores (ctx_finish() releases q->show_event). */
   struct kh_ctx *c = vk->ctx;
   for (uint32_t qi = 0; qi < hdev->queue_count && qi < c->queues; qi++) {
      struct kh_queue *q = &c->q[qi];
      pthread_mutex_lock(&q->lock);
      if (q->show_event) {
         uint64_t target = atomic_load_explicit(&q->handed, memory_order_acquire);
         uint64_t wmax = atomic_load_explicit(&q->show_wait_max, memory_order_acquire);
         if (wmax > target)
            target = wmax;
         if (target > q->show_cpu_signaled) {
            kh_x_signal_event_cpu(q->show_event, target);
            q->show_cpu_signaled = target;
            if (target > q->show_signaled)
               q->show_signaled = target;
         }
      }
      pthread_mutex_unlock(&q->lock);
   }

   if (wait_complete && vk->complete_started) {
      pthread_mutex_lock(&vk->complete_lock);
      while (kvk_has_pending_for_dev_locked(vk, hdev) && !vk->complete_stop) {
         struct timespec ts;
         clock_gettime(CLOCK_REALTIME, &ts);
         ts.tv_nsec += 20000000;
         if (ts.tv_nsec >= 1000000000) {
            ts.tv_sec += 1;
            ts.tv_nsec -= 1000000000;
         }
         pthread_cond_timedwait(&vk->complete_drain_cond, &vk->complete_lock, &ts);
      }
      pthread_mutex_unlock(&vk->complete_lock);
   }

   /* Reverse dependency teardown passes */
   static const uint8_t pass_kinds[6][7] = {
      { KVK_OBJ_FRAMEBUFFER, KVK_OBJ_PIPELINE, 0, 0, 0, 0, 0 },
      { KVK_OBJ_RENDER_PASS, KVK_OBJ_SHADER_MODULE, KVK_OBJ_PIPELINE_LAYOUT,
        KVK_OBJ_DESC_TEMPLATE, KVK_OBJ_DESC_POOL, KVK_OBJ_DESC_SET_LAYOUT,
        KVK_OBJ_PIPE_CACHE },
      { KVK_OBJ_IMAGE_VIEW, KVK_OBJ_BUFFER_VIEW, KVK_OBJ_SAMPLER, KVK_OBJ_QUERY_POOL, 0, 0, 0 },
      { KVK_OBJ_IMAGE, KVK_OBJ_BUFFER, KVK_OBJ_SEMAPHORE, KVK_OBJ_EVENT, 0, 0, 0 },
      { KVK_OBJ_QUEUE, 0, 0, 0, 0, 0, 0 },
      { KVK_OBJ_MEMORY, 0, 0, 0, 0, 0, 0 },
   };

   for (uint32_t pass = 0; pass < 6; pass++) {
      for (uint32_t p = 0; p < KVK_OBJ_PAGES; p++) {
         struct kvk_host_obj *page = vk->pages[p];
         if (!page)
            continue;
         for (uint32_t i = 0; i < KVK_OBJ_PAGE_SIZE; i++) {
            struct kvk_host_obj *o = &page[i];
            if (o->kind == KVK_OBJ_NONE || o->dev_id != dev_id)
               continue;
            bool match = false;
            for (uint32_t k = 0; k < 7 && pass_kinds[pass][k]; k++) {
               if (o->kind == pass_kinds[pass][k]) {
                  match = true;
                  break;
               }
            }
            if (!match)
               continue;

            switch (o->kind) {
            case KVK_OBJ_FRAMEBUFFER:
               if (o->vk_handle && hdev->fn.DestroyFramebuffer)
                  hdev->fn.DestroyFramebuffer(hdev->dev, (VkFramebuffer)(uintptr_t)o->vk_handle, NULL);
               break;
            case KVK_OBJ_PIPELINE:
               if (o->vk_handle && hdev->fn.DestroyPipeline)
                  hdev->fn.DestroyPipeline(hdev->dev, (VkPipeline)(uintptr_t)o->vk_handle, NULL);
               break;
            case KVK_OBJ_RENDER_PASS:
               if (o->extra)
                  kvk_ref_handle_release((struct kvk_ref_handle *)o->extra);
               else if (o->vk_handle && hdev->fn.DestroyRenderPass)
                  hdev->fn.DestroyRenderPass(hdev->dev, (VkRenderPass)(uintptr_t)o->vk_handle, NULL);
               break;
            case KVK_OBJ_SHADER_MODULE:
               if (o->extra)
                  kvk_ref_handle_release((struct kvk_ref_handle *)o->extra);
               else if (o->vk_handle && hdev->fn.DestroyShaderModule)
                  hdev->fn.DestroyShaderModule(hdev->dev, (VkShaderModule)(uintptr_t)o->vk_handle, NULL);
               break;
            case KVK_OBJ_PIPELINE_LAYOUT:
               if (o->extra)
                  kvk_ref_handle_release((struct kvk_ref_handle *)o->extra);
               else if (o->vk_handle && hdev->fn.DestroyPipelineLayout)
                  hdev->fn.DestroyPipelineLayout(hdev->dev, (VkPipelineLayout)(uintptr_t)o->vk_handle, NULL);
               break;
            case KVK_OBJ_DESC_TEMPLATE:
               free(o->extra);
               break;
            case KVK_OBJ_DESC_POOL: {
               struct kvk_host_desc_pool *dp = o->extra;
               uint32_t pool_id = (p << KVK_OBJ_PAGE_BITS) | i;
               if (dp) {
                  kvk_desc_pool_clear_sets(vk, dp, pool_id);
                  free(dp->set_ids);
                  free(dp);
               }
               if (o->vk_handle && hdev->fn.DestroyDescriptorPool)
                  hdev->fn.DestroyDescriptorPool(hdev->dev, (VkDescriptorPool)(uintptr_t)o->vk_handle, NULL);
               break;
            }
            case KVK_OBJ_DESC_SET_LAYOUT:
               if (o->vk_handle && hdev->fn.DestroyDescriptorSetLayout)
                  hdev->fn.DestroyDescriptorSetLayout(hdev->dev, (VkDescriptorSetLayout)(uintptr_t)o->vk_handle, NULL);
               break;
            case KVK_OBJ_PIPE_CACHE:
               if (o->extra)
                  kvk_ref_handle_release((struct kvk_ref_handle *)o->extra);
               else if (o->vk_handle && hdev->fn.DestroyPipelineCache)
                  hdev->fn.DestroyPipelineCache(hdev->dev, (VkPipelineCache)(uintptr_t)o->vk_handle, NULL);
               break;
            case KVK_OBJ_IMAGE_VIEW:
               if (o->vk_handle && hdev->fn.DestroyImageView)
                  hdev->fn.DestroyImageView(hdev->dev, (VkImageView)(uintptr_t)o->vk_handle, NULL);
               break;
            case KVK_OBJ_BUFFER_VIEW:
               if (o->vk_handle && hdev->fn.DestroyBufferView)
                  hdev->fn.DestroyBufferView(hdev->dev, (VkBufferView)(uintptr_t)o->vk_handle, NULL);
               break;
            case KVK_OBJ_SAMPLER:
               if (o->vk_handle && hdev->fn.DestroySampler)
                  hdev->fn.DestroySampler(hdev->dev, (VkSampler)(uintptr_t)o->vk_handle, NULL);
               break;
            case KVK_OBJ_QUERY_POOL:
               if (o->extra)
                  kvk_qp_release((struct kvk_host_query_pool *)o->extra);
               else if (o->vk_handle && hdev->fn.DestroyQueryPool)
                  hdev->fn.DestroyQueryPool(hdev->dev, (VkQueryPool)(uintptr_t)o->vk_handle, NULL);
               break;
            case KVK_OBJ_IMAGE:
               if (o->vk_handle && hdev->fn.DestroyImage)
                  hdev->fn.DestroyImage(hdev->dev, (VkImage)(uintptr_t)o->vk_handle, NULL);
               break;
            case KVK_OBJ_BUFFER:
               if (o->vk_handle && hdev->fn.DestroyBuffer)
                  hdev->fn.DestroyBuffer(hdev->dev, (VkBuffer)(uintptr_t)o->vk_handle, NULL);
               break;
            case KVK_OBJ_SEMAPHORE:
               if (o->vk_handle && hdev->fn.DestroySemaphore)
                  hdev->fn.DestroySemaphore(hdev->dev, (VkSemaphore)(uintptr_t)o->vk_handle, NULL);
               break;
            case KVK_OBJ_EVENT:
               if (o->vk_handle && hdev->fn.DestroyEvent)
                  hdev->fn.DestroyEvent(hdev->dev, (VkEvent)(uintptr_t)o->vk_handle, NULL);
               break;
            case KVK_OBJ_QUEUE:
               kvk_destroy_host_queue((struct kvk_host_queue *)o->extra);
               break;
            case KVK_OBJ_MEMORY:
               if (o->vk_handle && hdev->fn.FreeMemory)
                  hdev->fn.FreeMemory(hdev->dev, (VkDeviceMemory)(uintptr_t)o->vk_handle, NULL);
               if (o->extra)
                  kh_vk_region_unpin(o->extra);
               break;
            default:
               break;
            }
            memset(o, 0, sizeof(*o));
         }
      }
   }

   if (hdev->dev && hdev->fn.DestroyDevice)
      hdev->fn.DestroyDevice(hdev->dev, NULL);
   free(hdev);
   kvk_obj_clear(vk, dev_id);
   kvk_kick_reap(vk->ctx);
}

/* ------------------------------------------------------------------------
 * Inner KVK API record handlers (enum kvk_op 0..47)
 * ------------------------------------------------------------------------ */

static void
kvk_add_dev_ext(const char **en_exts, uint32_t *en_ext_count, uint32_t max_exts,
                const struct kh_vk_host *vhost, const char *name)
{
   if (!name || *en_ext_count >= max_exts || !kvk_raw_ext_supported(vhost, name))
      return;
   for (uint32_t i = 0; i < *en_ext_count; i++) {
      if (strcmp(en_exts[i], name) == 0)
         return;
   }
   en_exts[(*en_ext_count)++] = name;
}

static VkResult
kvk_op_create_device(struct kh_vk_ctx *vk, const uint8_t *buf, uint32_t size,
                     uint8_t *reply_buf, uint32_t reply_cap, uint32_t *reply_written)
{
   if (size < sizeof(struct kvk_op_create_device))
      return VK_ERROR_INITIALIZATION_FAILED;
   struct kvk_op_create_device r;
   memcpy(&r, buf, sizeof(r));
   if (r.dev_id == KVK_ID_NONE || r.dev_id > KVK_ID_MAX ||
       r.queue_id == KVK_ID_NONE || r.queue_id > KVK_ID_MAX)
      return VK_ERROR_INITIALIZATION_FAILED;
   if (kvk_obj_get(vk, r.dev_id, KVK_OBJ_NONE))
      return VK_ERROR_INITIALIZATION_FAILED;

   struct kh_vk_host *vhost = vk->vhost;
   if (r.queue_family_index >= vhost->qf_count)
      return VK_ERROR_INITIALIZATION_FAILED;
   uint32_t qcount = r.queue_count ? r.queue_count : 1u;
   if (qcount > 16u)
      qcount = 16u;
   if (qcount > vhost->qf_props[r.queue_family_index].queueCount)
      qcount = vhost->qf_props[r.queue_family_index].queueCount;
   if (r.queue_id + qcount - 1u > KVK_ID_MAX)
      return VK_ERROR_INITIALIZATION_FAILED;

   uint32_t off = sizeof(r);
   if ((r.enabled_ext_bytes & 3u) || r.enabled_ext_bytes > size - off)
      return VK_ERROR_INITIALIZATION_FAILED;
   const char *ext_data = (const char *)(buf + off);
   uint32_t ext_data_len = r.enabled_ext_bytes;
   off += ext_data_len;

   VkPhysicalDeviceFeatures core_feats = {0};
   if (r.has_features) {
      if (r.features_bytes > size - off)
         return VK_ERROR_INITIALIZATION_FAILED;
      uint32_t copy_len = r.features_bytes < sizeof(core_feats) ? r.features_bytes : (uint32_t)sizeof(core_feats);
      memcpy(&core_feats, buf + off, copy_len);
      /* Mask against supported physical device features. */
      const VkBool32 *sup = (const VkBool32 *)&vhost->features;
      VkBool32 *req = (VkBool32 *)&core_feats;
      size_t nbool = sizeof(core_feats) / sizeof(VkBool32);
      for (size_t i = 0; i < nbool; i++)
         req[i] = (req[i] && sup[i]) ? VK_TRUE : VK_FALSE;
   }
   /* Enable core features needed by games/DXVK/VKD3D (intersected with native KK). */
#define KVK_EN_CORE(f) do { if (vhost->features.f) core_feats.f = VK_TRUE; } while (0)
   KVK_EN_CORE(geometryShader);
   KVK_EN_CORE(independentBlend);
   KVK_EN_CORE(logicOp);
   KVK_EN_CORE(dualSrcBlend);
   KVK_EN_CORE(depthClamp);
   KVK_EN_CORE(depthBiasClamp);
   KVK_EN_CORE(fillModeNonSolid);
   KVK_EN_CORE(depthBounds);
   KVK_EN_CORE(wideLines);
   KVK_EN_CORE(samplerAnisotropy);
   KVK_EN_CORE(textureCompressionBC);
   KVK_EN_CORE(occlusionQueryPrecise);
   KVK_EN_CORE(pipelineStatisticsQuery);
   KVK_EN_CORE(vertexPipelineStoresAndAtomics);
   KVK_EN_CORE(fragmentStoresAndAtomics);
   KVK_EN_CORE(shaderClipDistance);
   KVK_EN_CORE(shaderCullDistance);
   KVK_EN_CORE(shaderInt64);
   KVK_EN_CORE(shaderInt16);
   KVK_EN_CORE(multiDrawIndirect);
   KVK_EN_CORE(drawIndirectFirstInstance);
   KVK_EN_CORE(imageCubeArray);
   KVK_EN_CORE(fullDrawIndexUint32);
#undef KVK_EN_CORE

   /* Build enabled extension list: guest-requested + all supported Wave 2/3B + audit extensions. */
   uint32_t max_exts = r.enabled_ext_count + 48u;
   const char **en_exts = calloc(max_exts, sizeof(char *));
   if (!en_exts)
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   uint32_t en_ext_count = 0;

   uint32_t pos = 0;
   for (uint32_t i = 0; i < r.enabled_ext_count && pos < ext_data_len; i++) {
      const char *name = ext_data + pos;
      size_t rem = ext_data_len - pos;
      const char *nul = memchr(name, '\0', rem);
      if (!nul)
         break;
      pos = (uint32_t)((nul - ext_data) + 1);
      if (!*name || kvk_ext_is_filtered(name))
         continue;
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, name);
   }
   if (vhost->has_ext_mem_host)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_EXT_external_memory_host");
   if (vhost->has_ext_mem_metal)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_EXT_external_memory_metal");
   if (vhost->has_ext_multi_draw)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_EXT_multi_draw");
   if (vhost->has_ext_provoking_vertex)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_EXT_provoking_vertex");
   if (vhost->has_ext_xfb)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_EXT_transform_feedback");
   if (vhost->has_ext_custom_border)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_EXT_custom_border_color");
   if (vhost->has_ext_border_swizzle)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_EXT_border_color_swizzle");
   if (vhost->has_ext_vertex_divisor)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_EXT_vertex_attribute_divisor");
   if (vhost->has_khr_vertex_divisor)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_KHR_vertex_attribute_divisor");
   if (vhost->has_khr_push_descriptor)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_KHR_push_descriptor");
   if (vhost->has_ext_eds1)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_EXT_extended_dynamic_state");
   if (vhost->has_ext_eds2)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_EXT_extended_dynamic_state2");
   if (vhost->has_ext_eds3)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_EXT_extended_dynamic_state3");
   if (vhost->has_ext_color_write_enable)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_EXT_color_write_enable");
   if (vhost->has_ext_depth_clip_ctrl)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_EXT_depth_clip_control");
   if (vhost->has_ext_depth_clip_en)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_EXT_depth_clip_enable");
   if (vhost->has_ext_line_raster)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_EXT_line_rasterization");
   if (vhost->has_khr_line_raster)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_KHR_line_rasterization");
   if (vhost->has_ext_robustness2)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_EXT_robustness2");
   if (vhost->has_khr_robustness2)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_KHR_robustness2");
   if (vhost->has_khr_draw_indirect_count)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_KHR_draw_indirect_count");
   if (vhost->has_ext_host_query_reset)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_EXT_host_query_reset");
   if (vhost->has_khr_index_uint8)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_KHR_index_type_uint8");
   if (vhost->has_ext_index_uint8)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_EXT_index_type_uint8");
   if (vhost->has_ext_list_restart)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_EXT_primitive_topology_list_restart");
   if (vhost->has_ext_inline_ubo)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_EXT_inline_uniform_block");
   if (vhost->has_khr_maint5)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_KHR_maintenance5");
   if (vhost->has_ext_atomic_float)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_EXT_shader_atomic_float");
   if (vhost->has_ext_4444_formats)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_EXT_4444_formats");
   if (vhost->has_ext_image_2d_of_3d)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_EXT_image_2d_view_of_3d");
   if (vhost->has_ext_vertex_attr_rob)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_EXT_vertex_attribute_robustness");
   if (vhost->has_khr_float_controls2)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_KHR_shader_float_controls2");
   if (vhost->has_khr_subgroup_rotate)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_KHR_shader_subgroup_rotate");
   if (vhost->has_khr_subgroup_unif_cf)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_KHR_shader_subgroup_uniform_control_flow");
   if (vhost->has_khr_wg_mem_explicit)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_KHR_workgroup_memory_explicit_layout");
   if (vhost->props.apiVersion < VK_API_VERSION_1_2)
      kvk_add_dev_ext(en_exts, &en_ext_count, max_exts, vhost, "VK_KHR_timeline_semaphore");

   float priorities[16];
   for (uint32_t i = 0; i < qcount; i++)
      priorities[i] = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = r.queue_family_index,
      .queueCount = qcount,
      .pQueuePriorities = priorities,
   };

   VkPhysicalDeviceProvokingVertexFeaturesEXT en_provoking = vhost->feats_provoking_vertex;
   VkPhysicalDeviceMultiDrawFeaturesEXT en_multi_draw = vhost->feats_multi_draw;
   VkPhysicalDeviceTransformFeedbackFeaturesEXT en_xfb = vhost->feats_xfb;
   VkPhysicalDeviceCustomBorderColorFeaturesEXT en_custom_border = vhost->feats_custom_border;
   VkPhysicalDeviceBorderColorSwizzleFeaturesEXT en_border_swizzle = vhost->feats_border_swizzle;
   VkPhysicalDeviceVertexAttributeDivisorFeatures en_vertex_divisor = vhost->feats_vertex_divisor;
   VkPhysicalDeviceExtendedDynamicStateFeaturesEXT en_eds1 = vhost->feats_eds1;
   VkPhysicalDeviceExtendedDynamicState2FeaturesEXT en_eds2 = vhost->feats_eds2;
   VkPhysicalDeviceExtendedDynamicState3FeaturesEXT en_eds3 = vhost->feats_eds3;
   VkPhysicalDeviceColorWriteEnableFeaturesEXT en_color_write = vhost->feats_color_write_enable;
   VkPhysicalDeviceDepthClipControlFeaturesEXT en_depth_clip_ctrl = vhost->feats_depth_clip_ctrl;
   VkPhysicalDeviceDepthClipEnableFeaturesEXT en_depth_clip_en = vhost->feats_depth_clip_en;
   VkPhysicalDeviceLineRasterizationFeatures en_line_raster = vhost->feats_line_raster;
   VkPhysicalDeviceRobustness2FeaturesKHR en_robustness2 = vhost->feats_robustness2;
   VkPhysicalDeviceIndexTypeUint8Features en_index_uint8 = vhost->feats_index_uint8;
   VkPhysicalDevicePrimitiveTopologyListRestartFeaturesEXT en_list_restart = vhost->feats_list_restart;
   VkPhysicalDeviceInlineUniformBlockFeatures en_inline_ubo = vhost->feats_inline_ubo;
   VkPhysicalDeviceMaintenance5Features en_maint5 = vhost->feats_maint5;
   VkPhysicalDeviceShaderAtomicFloatFeaturesEXT en_atomic_float = vhost->feats_atomic_float;
   VkPhysicalDevice4444FormatsFeaturesEXT en_4444_formats = vhost->feats_4444_formats;
   VkPhysicalDeviceImage2DViewOf3DFeaturesEXT en_image_2d_of_3d = vhost->feats_image_2d_of_3d;
   VkPhysicalDeviceVertexAttributeRobustnessFeaturesEXT en_vertex_attr_rob = vhost->feats_vertex_attr_rob;
   VkPhysicalDeviceShaderFloatControls2Features en_float_controls2 = vhost->feats_float_controls2;
   VkPhysicalDeviceShaderSubgroupRotateFeatures en_subgroup_rotate = vhost->feats_subgroup_rotate;
   VkPhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR en_subgroup_unif_cf = vhost->feats_subgroup_unif_cf;
   VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR en_wg_mem_explicit = vhost->feats_wg_mem_explicit;
   VkPhysicalDeviceVulkan13Features en13 = vhost->feats13;
   VkPhysicalDeviceVulkan12Features en12 = vhost->feats12;
   VkPhysicalDeviceVulkan11Features en11 = vhost->feats11;

   void *dci_pnext = NULL;
#define KVK_CHAIN_EN(cond, var, stype) do { \
      if (cond) { \
         (var).sType = (stype); \
         (var).pNext = dci_pnext; \
         dci_pnext = &(var); \
      } \
   } while (0)

   if (vhost->has_feats2) {
      KVK_CHAIN_EN(vhost->has_ext_provoking_vertex && en_provoking.provokingVertexLast,
                   en_provoking, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT);
      KVK_CHAIN_EN(vhost->has_ext_multi_draw && en_multi_draw.multiDraw,
                   en_multi_draw, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT);
      KVK_CHAIN_EN(vhost->has_ext_xfb && en_xfb.transformFeedback,
                   en_xfb, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT);
      KVK_CHAIN_EN(vhost->has_ext_custom_border && en_custom_border.customBorderColors,
                   en_custom_border, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT);
      KVK_CHAIN_EN(vhost->has_ext_border_swizzle && en_border_swizzle.borderColorSwizzle,
                   en_border_swizzle, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BORDER_COLOR_SWIZZLE_FEATURES_EXT);
      KVK_CHAIN_EN((vhost->has_ext_vertex_divisor || vhost->has_khr_vertex_divisor) &&
                      en_vertex_divisor.vertexAttributeInstanceRateDivisor,
                   en_vertex_divisor, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES);
      KVK_CHAIN_EN(vhost->has_ext_eds1 && en_eds1.extendedDynamicState,
                   en_eds1, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT);
      KVK_CHAIN_EN(vhost->has_ext_eds2 && en_eds2.extendedDynamicState2,
                   en_eds2, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT);
      KVK_CHAIN_EN(vhost->has_ext_eds3 && (vhost->ext_feature_bits2 & KVK_EXT_FEAT2_EDS3),
                   en_eds3, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT);
      KVK_CHAIN_EN(vhost->has_ext_color_write_enable && en_color_write.colorWriteEnable,
                   en_color_write, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT);
      KVK_CHAIN_EN(vhost->has_ext_depth_clip_ctrl && en_depth_clip_ctrl.depthClipControl,
                   en_depth_clip_ctrl, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT);
      KVK_CHAIN_EN(vhost->has_ext_depth_clip_en && en_depth_clip_en.depthClipEnable,
                   en_depth_clip_en, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT);
      KVK_CHAIN_EN((vhost->has_ext_line_raster || vhost->has_khr_line_raster) &&
                      (vhost->ext_feature_bits2 & KVK_EXT_FEAT2_LINE_RASTER),
                   en_line_raster, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES);
      KVK_CHAIN_EN((vhost->has_ext_robustness2 || vhost->has_khr_robustness2) &&
                      (vhost->ext_feature_bits2 & KVK_EXT_FEAT2_ROBUSTNESS2),
                   en_robustness2, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_KHR);
      KVK_CHAIN_EN((vhost->has_khr_index_uint8 || vhost->has_ext_index_uint8) &&
                      en_index_uint8.indexTypeUint8,
                   en_index_uint8, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES);
      KVK_CHAIN_EN(vhost->has_ext_list_restart && en_list_restart.primitiveTopologyListRestart,
                   en_list_restart, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT);
      KVK_CHAIN_EN(vhost->has_khr_maint5 && (vhost->ext_feature_bits3 & KVK_EXT_FEAT3_MAINTENANCE5),
                   en_maint5, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES);
      KVK_CHAIN_EN(vhost->has_ext_atomic_float && (vhost->ext_feature_bits3 & KVK_EXT_FEAT3_ATOMIC_FLOAT),
                   en_atomic_float, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT);
      KVK_CHAIN_EN(vhost->has_ext_4444_formats && (vhost->ext_feature_bits3 & KVK_EXT_FEAT3_4444_FORMATS),
                   en_4444_formats, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT);
      KVK_CHAIN_EN(vhost->has_ext_image_2d_of_3d && (vhost->ext_feature_bits3 & KVK_EXT_FEAT3_IMAGE_2D_OF_3D),
                   en_image_2d_of_3d, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT);
      KVK_CHAIN_EN(vhost->has_ext_vertex_attr_rob && (vhost->ext_feature_bits3 & KVK_EXT_FEAT3_VERTEX_ATTR_ROB),
                   en_vertex_attr_rob, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_ROBUSTNESS_FEATURES_EXT);
      KVK_CHAIN_EN(vhost->has_khr_float_controls2 && (vhost->ext_feature_bits3 & KVK_EXT_FEAT3_FLOAT_CONTROLS2),
                   en_float_controls2, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES);
      KVK_CHAIN_EN(vhost->has_khr_subgroup_rotate && (vhost->ext_feature_bits3 & KVK_EXT_FEAT3_SUBGROUP_ROTATE),
                   en_subgroup_rotate, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES);
      KVK_CHAIN_EN(vhost->has_khr_subgroup_unif_cf && (vhost->ext_feature_bits3 & KVK_EXT_FEAT3_SUBGROUP_UNIF_CF),
                   en_subgroup_unif_cf, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR);
      KVK_CHAIN_EN(vhost->has_khr_wg_mem_explicit && (vhost->ext_feature_bits3 & KVK_EXT_FEAT3_WG_MEM_EXPLICIT),
                   en_wg_mem_explicit, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR);
      if (vhost->props.apiVersion >= VK_API_VERSION_1_3) {
         KVK_CHAIN_EN(true, en13, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES);
      } else {
         KVK_CHAIN_EN(vhost->has_ext_inline_ubo && en_inline_ubo.inlineUniformBlock,
                      en_inline_ubo, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES);
      }
   }
   if (vhost->props.apiVersion >= VK_API_VERSION_1_2) {
      if (!vhost->has_feats2)
         memset(&en12, 0, sizeof(en12));
      en12.timelineSemaphore = VK_TRUE;
      en12.bufferDeviceAddressCaptureReplay = VK_FALSE;
      en12.bufferDeviceAddressMultiDevice = VK_FALSE;
      KVK_CHAIN_EN(true, en12, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
      if (vhost->has_feats2) {
         en11.protectedMemory = VK_FALSE;
         KVK_CHAIN_EN(true, en11, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES);
      }
   }
#undef KVK_CHAIN_EN

   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = dci_pnext,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = en_ext_count,
      .ppEnabledExtensionNames = en_exts,
      .pEnabledFeatures = &core_feats,
   };

   VkDevice dev = VK_NULL_HANDLE;
   VkResult res = vhost->CreateDevice(vhost->phys, &dci, NULL, &dev);
   free(en_exts);
   if (res != VK_SUCCESS || !dev) {
      kh_log(vk->ctx->host, KOSM_HOST_LOG_WARN,
             "ctx %u: vkCreateDevice failed (%d)", vk->ctx->index, res);
      goto reply;
   }

   struct kvk_host_dev *hdev = calloc(1, sizeof(*hdev));
   if (!hdev) {
      PFN_vkDestroyDevice dd =
         (PFN_vkDestroyDevice)vhost->GetDeviceProcAddr(dev, "vkDestroyDevice");
      if (dd)
         dd(dev, NULL);
      res = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto reply;
   }
   hdev->dev = dev;
   hdev->dev_id = r.dev_id;
   hdev->device_local_mem_type = vhost->device_local_mem_type;
   hdev->host_import_mem_type = vhost->host_import_mem_type;
   hdev->has_bda = (en12.bufferDeviceAddress == VK_TRUE);

   if (!kvk_load_dev_fns(vhost, dev, &hdev->fn)) {
      if (hdev->fn.DestroyDevice)
         hdev->fn.DestroyDevice(dev, NULL);
      free(hdev);
      res = VK_ERROR_INITIALIZATION_FAILED;
      goto reply;
   }

   /* Probe exact host_import_mem_type via vkGetMemoryHostPointerPropertiesEXT */
   if (hdev->fn.GetMemoryHostPointerPropertiesEXT) {
      void *probe = mmap(NULL, KOSM_HOST_PAGE, PROT_READ | PROT_WRITE,
                         MAP_ANON | MAP_PRIVATE, -1, 0);
      if (probe != MAP_FAILED) {
         VkMemoryHostPointerPropertiesEXT hp = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT,
         };
         if (hdev->fn.GetMemoryHostPointerPropertiesEXT(
                dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                probe, &hp) == VK_SUCCESS &&
             hp.memoryTypeBits != 0) {
            hdev->host_import_mem_type = (uint32_t)__builtin_ctz(hp.memoryTypeBits);
         }
         munmap(probe, KOSM_HOST_PAGE);
      }
   }

   if (!kvk_obj_insert(vk, r.dev_id, KVK_OBJ_DEVICE, r.dev_id,
                       (uint64_t)(uintptr_t)dev, qcount, hdev)) {
      hdev->fn.DestroyDevice(dev, NULL);
      free(hdev);
      res = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto reply;
   }

   /* Create queues + 16-slot command pool ring + internal timeline semaphore */
   for (uint32_t qi = 0; qi < qcount; qi++) {
      struct kvk_host_queue *hq = calloc(1, sizeof(*hq));
      if (!hq) {
         res = VK_ERROR_OUT_OF_HOST_MEMORY;
         kvk_destroy_device_and_children(vk, r.dev_id, false);
         goto reply;
      }
      hq->hdev = hdev;
      hq->queue_family_index = r.queue_family_index;
      hq->queue_index = qi;
      hdev->fn.GetDeviceQueue(dev, r.queue_family_index, qi, &hq->queue);

      uint64_t init_seq = 0;
      if (qi < vk->ctx->queues)
         init_seq = atomic_load_explicit(&vk->ctx->q[qi].handed, memory_order_acquire);
      hq->submitted_seq = init_seq;
      atomic_init(&hq->completed_seq, init_seq);

      VkSemaphoreTypeCreateInfo stci = {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
         .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
         .initialValue = init_seq,
      };
      VkSemaphoreCreateInfo sci = {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
         .pNext = &stci,
      };
      res = hdev->fn.CreateSemaphore(dev, &sci, NULL, &hq->timeline_sem);
      if (res != VK_SUCCESS) {
         kvk_destroy_host_queue(hq);
         kvk_destroy_device_and_children(vk, r.dev_id, false);
         goto reply;
      }

      /* Export the backing id<MTLSharedEvent> onto c->q[qi].show_event so
       * K_SHOW_WAIT and QUEUE_WAIT_CTX can wait GPU-to-GPU on Split-ICD commits.
       * Guard with c->pending_compiles so ctx_close_due() cannot enter
       * ctx_finish() concurrently while q->show_event is being installed. */
      if (qi < vk->ctx->queues && vhost->semaphore_retain_mtl_shared_event) {
         struct kh_ctx *c = vk->ctx;
         void *ev = vhost->semaphore_retain_mtl_shared_event(hq->timeline_sem);
         if (ev) {
            atomic_fetch_add_explicit(&c->pending_compiles, 1, memory_order_acq_rel);
            if (!atomic_load_explicit(&c->refused, memory_order_acquire)) {
               struct kh_queue *kq = &c->q[qi];
               pthread_mutex_lock(&kq->lock);
               if (kq->show_event) {
                  uint64_t target = atomic_load_explicit(&kq->handed, memory_order_acquire);
                  uint64_t wmax = atomic_load_explicit(&kq->show_wait_max, memory_order_acquire);
                  if (wmax > target)
                     target = wmax;
                  if (target > kq->show_cpu_signaled) {
                     kh_x_signal_event_cpu(kq->show_event, target);
                     kq->show_cpu_signaled = target;
                  }
                  mtl_release(kq->show_event);
               }
               kq->show_event = ev;
               ev = NULL;
               pthread_mutex_unlock(&kq->lock);
            }
            atomic_fetch_sub_explicit(&c->pending_compiles, 1, memory_order_acq_rel);
            if (ev)
               mtl_release(ev);
         }
      }

      for (uint32_t s = 0; s < KVK_CB_SLOTS; s++) {
         VkCommandPoolCreateInfo cpci = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
            .queueFamilyIndex = r.queue_family_index,
         };
         res = hdev->fn.CreateCommandPool(dev, &cpci, NULL, &hq->pools[s]);
         if (res != VK_SUCCESS) {
            kvk_destroy_host_queue(hq);
            kvk_destroy_device_and_children(vk, r.dev_id, false);
            goto reply;
         }
         if (!kvk_queue_slot_get_cb(hq, s, 0)) {
            kvk_destroy_host_queue(hq);
            kvk_destroy_device_and_children(vk, r.dev_id, false);
            res = VK_ERROR_OUT_OF_HOST_MEMORY;
            goto reply;
         }
      }

      if (!kvk_obj_insert(vk, r.queue_id + qi, KVK_OBJ_QUEUE, r.dev_id,
                          (uint64_t)(uintptr_t)hq->queue, qi, hq)) {
         kvk_destroy_host_queue(hq);
         kvk_destroy_device_and_children(vk, r.dev_id, false);
         res = VK_ERROR_OUT_OF_HOST_MEMORY;
         goto reply;
      }
      if (hdev->queue_count < 16u)
         hdev->queues[hdev->queue_count++] = hq;
   }

   res = VK_SUCCESS;

reply:
   if (reply_buf && reply_cap >= sizeof(struct kvk_reply_hdr)) {
      struct kvk_reply_hdr rh = { .vk_result = (int32_t)res, .payload_bytes = 0 };
      memcpy(reply_buf, &rh, sizeof(rh));
      *reply_written = sizeof(rh);
   }
   return res;
}

static VkResult
kvk_parse_shader_stage_raw(const uint8_t **pp, const uint8_t *end,
                           VkShaderModule mod_handle,
                           uint32_t *mod_id_out,
                           VkPipelineShaderStageCreateInfo *stage_out,
                           VkSpecializationInfo *spec_info_out,
                           VkSpecializationMapEntry **entries_out)
{
   if (entries_out)
      *entries_out = NULL;
   if ((size_t)(end - *pp) < sizeof(struct kvk_shader_stage))
      return VK_ERROR_INITIALIZATION_FAILED;
   struct kvk_shader_stage st;
   memcpy(&st, *pp, sizeof(st));
   *pp += sizeof(st);

   if (st.name_padded_bytes < 4 || (st.name_padded_bytes & 3u) ||
       (size_t)(end - *pp) < st.name_padded_bytes)
      return VK_ERROR_INITIALIZATION_FAILED;
   const char *entry_name = (const char *)*pp;
   if (!memchr(entry_name, '\0', st.name_padded_bytes))
      return VK_ERROR_INITIALIZATION_FAILED;
   *pp += st.name_padded_bytes;

   size_t entries_bytes = (size_t)st.spec_entry_count * sizeof(struct kvk_spec_entry);
   size_t data_padded = kvk_align4(st.spec_data_bytes);
   if ((size_t)(end - *pp) < entries_bytes + data_padded)
      return VK_ERROR_INITIALIZATION_FAILED;

   const uint8_t *entries_ptr = *pp;
   *pp += entries_bytes;
   const uint8_t *spec_data_ptr = *pp;
   *pp += data_padded;

   if (mod_id_out)
      *mod_id_out = st.module_id;

   if (!stage_out)
      return VK_SUCCESS;

   memset(stage_out, 0, sizeof(*stage_out));
   stage_out->sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
   stage_out->flags = st.flags;
   stage_out->stage = (VkShaderStageFlagBits)st.stage;
   stage_out->module = mod_handle;
   stage_out->pName = entry_name;

   if (st.spec_entry_count > 0 && spec_info_out && entries_out) {
      VkSpecializationMapEntry *me =
         calloc(st.spec_entry_count, sizeof(VkSpecializationMapEntry));
      if (!me)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      for (uint32_t i = 0; i < st.spec_entry_count; i++) {
         struct kvk_spec_entry se;
         memcpy(&se, entries_ptr + i * sizeof(se), sizeof(se));
         me[i].constantID = se.constant_id;
         me[i].offset = se.offset;
         me[i].size = se.size;
      }
      spec_info_out->mapEntryCount = st.spec_entry_count;
      spec_info_out->pMapEntries = me;
      spec_info_out->dataSize = st.spec_data_bytes;
      spec_info_out->pData = spec_data_ptr;
      stage_out->pSpecializationInfo = spec_info_out;
      *entries_out = me;
   }
   return VK_SUCCESS;
}

static VkResult
kvk_build_graphics_pipeline(struct kvk_host_dev *hdev,
                            const uint8_t *buf, uint32_t size,
                            VkPipelineLayout layout_vk,
                            VkRenderPass rp_vk,
                            VkPipelineCache pipe_cache_vk,
                            const VkShaderModule *mod_vks,
                            uint32_t mod_count,
                            VkPipeline *pipe_out)
{
   *pipe_out = VK_NULL_HANDLE;
   if (size < sizeof(struct kvk_op_create_graphics_pipeline))
      return VK_ERROR_INITIALIZATION_FAILED;
   struct kvk_op_create_graphics_pipeline r;
   memcpy(&r, buf, sizeof(r));
   if (r.stage_count == 0 || r.stage_count > 16 || r.stage_count != mod_count)
      return VK_ERROR_INITIALIZATION_FAILED;

   const uint8_t *p = buf + sizeof(r);
   const uint8_t *end = buf + size;

   VkPipelineShaderStageCreateInfo stages[16];
   VkSpecializationInfo spec_infos[16];
   VkSpecializationMapEntry *spec_entries[16] = {0};
   VkResult res = VK_SUCCESS;
   for (uint32_t i = 0; i < r.stage_count; i++) {
      res = kvk_parse_shader_stage_raw(&p, end, mod_vks[i], NULL,
                                       &stages[i], &spec_infos[i], &spec_entries[i]);
      if (res != VK_SUCCESS)
         goto gp_cleanup_stages;
   }

   size_t vib_bytes = (size_t)r.vi_binding_count * sizeof(struct kvk_vi_binding);
   size_t via_bytes = (size_t)r.vi_attr_count * sizeof(struct kvk_vi_attr);
   uint32_t vp_arr_cnt = r.has_viewports ? r.viewport_count : 0u;
   uint32_t sc_arr_cnt = r.has_scissors ? r.scissor_count : 0u;
   size_t vp_bytes = (size_t)vp_arr_cnt * sizeof(struct kvk_viewport);
   size_t sc_bytes = (size_t)sc_arr_cnt * sizeof(struct kvk_rect2d);
   size_t ba_bytes = (size_t)r.blend_att_count * sizeof(struct kvk_blend_att);
   size_t ds_bytes = (size_t)r.dyn_state_count * sizeof(uint32_t);
   size_t df_bytes = (size_t)r.dyn_color_att_count * sizeof(uint32_t);
   size_t tail_need = vib_bytes + via_bytes + vp_bytes + sc_bytes +
                      ba_bytes + ds_bytes + df_bytes;
   if (tail_need > (size_t)(end - p)) {
      res = VK_ERROR_INITIALIZATION_FAILED;
      goto gp_cleanup_stages;
   }

   VkVertexInputBindingDescription *vibs =
      r.vi_binding_count ? calloc(r.vi_binding_count, sizeof(*vibs)) : NULL;
   VkVertexInputBindingDivisorDescription *divs =
      r.vi_binding_count ? calloc(r.vi_binding_count, sizeof(*divs)) : NULL;
   uint32_t div_count = 0;
   VkVertexInputAttributeDescription *vias =
      r.vi_attr_count ? calloc(r.vi_attr_count, sizeof(*vias)) : NULL;
   VkViewport *vps = vp_arr_cnt ? calloc(vp_arr_cnt, sizeof(*vps)) : NULL;
   VkRect2D *scs = sc_arr_cnt ? calloc(sc_arr_cnt, sizeof(*scs)) : NULL;
   VkPipelineColorBlendAttachmentState *bas =
      r.blend_att_count ? calloc(r.blend_att_count, sizeof(*bas)) : NULL;
   VkDynamicState *dstates =
      r.dyn_state_count ? calloc(r.dyn_state_count, sizeof(*dstates)) : NULL;
   VkFormat *dyn_fmts =
      r.dyn_color_att_count ? calloc(r.dyn_color_att_count, sizeof(*dyn_fmts)) : NULL;

   if ((r.vi_binding_count && (!vibs || !divs)) || (r.vi_attr_count && !vias) ||
       (vp_arr_cnt && !vps) || (sc_arr_cnt && !scs) ||
       (r.blend_att_count && !bas) || (r.dyn_state_count && !dstates) ||
       (r.dyn_color_att_count && !dyn_fmts)) {
      res = VK_ERROR_OUT_OF_HOST_MEMORY;
      goto gp_cleanup_all;
   }

   for (uint32_t i = 0; i < r.vi_binding_count; i++) {
      struct kvk_vi_binding kb;
      memcpy(&kb, p, sizeof(kb));
      p += sizeof(kb);
      vibs[i].binding = kb.binding;
      vibs[i].stride = kb.stride;
      vibs[i].inputRate = (VkVertexInputRate)kb.input_rate;
      if (kb.input_rate == VK_VERTEX_INPUT_RATE_INSTANCE && kb.divisor != 1u) {
         divs[div_count].binding = kb.binding;
         divs[div_count].divisor = kb.divisor;
         div_count++;
      }
   }
   for (uint32_t i = 0; i < r.vi_attr_count; i++) {
      struct kvk_vi_attr ka;
      memcpy(&ka, p, sizeof(ka));
      p += sizeof(ka);
      vias[i].location = ka.location;
      vias[i].binding = ka.binding;
      vias[i].format = (VkFormat)ka.format;
      vias[i].offset = ka.offset;
   }
   for (uint32_t i = 0; i < vp_arr_cnt; i++) {
      struct kvk_viewport kv;
      memcpy(&kv, p, sizeof(kv));
      p += sizeof(kv);
      vps[i] = (VkViewport){ kv.x, kv.y, kv.width, kv.height, kv.min_depth, kv.max_depth };
   }
   for (uint32_t i = 0; i < sc_arr_cnt; i++) {
      struct kvk_rect2d ks;
      memcpy(&ks, p, sizeof(ks));
      p += sizeof(ks);
      scs[i] = (VkRect2D){ { ks.x, ks.y }, { ks.width, ks.height } };
   }
   for (uint32_t i = 0; i < r.blend_att_count; i++) {
      struct kvk_blend_att kb;
      memcpy(&kb, p, sizeof(kb));
      p += sizeof(kb);
      bas[i].blendEnable = kb.blend_enable ? VK_TRUE : VK_FALSE;
      bas[i].srcColorBlendFactor = (VkBlendFactor)kb.src_color;
      bas[i].dstColorBlendFactor = (VkBlendFactor)kb.dst_color;
      bas[i].colorBlendOp = (VkBlendOp)kb.color_op;
      bas[i].srcAlphaBlendFactor = (VkBlendFactor)kb.src_alpha;
      bas[i].dstAlphaBlendFactor = (VkBlendFactor)kb.dst_alpha;
      bas[i].alphaBlendOp = (VkBlendOp)kb.alpha_op;
      bas[i].colorWriteMask = kb.color_write_mask;
   }
   for (uint32_t i = 0; i < r.dyn_state_count; i++) {
      uint32_t ds;
      memcpy(&ds, p, 4);
      p += 4;
      dstates[i] = (VkDynamicState)ds;
   }
   for (uint32_t i = 0; i < r.dyn_color_att_count; i++) {
      uint32_t fm;
      memcpy(&fm, p, 4);
      p += 4;
      dyn_fmts[i] = (VkFormat)fm;
   }

   VkPipelineVertexInputDivisorStateCreateInfoEXT vidsci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT,
      .vertexBindingDivisorCount = div_count,
      .pVertexBindingDivisors = divs,
   };
   VkPipelineVertexInputStateCreateInfo visci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      .pNext = div_count ? (void *)&vidsci : NULL,
      .vertexBindingDescriptionCount = r.vi_binding_count,
      .pVertexBindingDescriptions = vibs,
      .vertexAttributeDescriptionCount = r.vi_attr_count,
      .pVertexAttributeDescriptions = vias,
   };
   VkPipelineInputAssemblyStateCreateInfo iasci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = (VkPrimitiveTopology)r.topology,
      .primitiveRestartEnable = r.primitive_restart_enable ? VK_TRUE : VK_FALSE,
   };
   VkPipelineTessellationStateCreateInfo tsci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO,
      .patchControlPoints = r.patch_control_points,
   };
   VkPipelineViewportDepthClipControlCreateInfoEXT vdcc = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT,
      .negativeOneToOne = r.negative_one_to_one ? VK_TRUE : VK_FALSE,
   };
   VkPipelineViewportStateCreateInfo vpsci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .pNext = r.has_depth_clip_neg1 ? (void *)&vdcc : NULL,
      .viewportCount = r.viewport_count,
      .pViewports = vps,
      .scissorCount = r.scissor_count,
      .pScissors = scs,
   };
   void *rsci_pnext = NULL;
   VkPipelineRasterizationProvokingVertexStateCreateInfoEXT pvsci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT,
      .provokingVertexMode = (VkProvokingVertexModeEXT)r.provoking_vertex_mode,
   };
   if (r.has_provoking_vertex) {
      pvsci.pNext = rsci_pnext;
      rsci_pnext = &pvsci;
   }
   VkPipelineRasterizationDepthClipStateCreateInfoEXT dcs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT,
      .depthClipEnable = r.depth_clip_enable ? VK_TRUE : VK_FALSE,
   };
   if (r.has_depth_clip_enable) {
      dcs.pNext = rsci_pnext;
      rsci_pnext = &dcs;
   }
   VkPipelineRasterizationLineStateCreateInfoEXT lrs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT,
      .lineRasterizationMode = (VkLineRasterizationModeEXT)r.line_raster_mode,
      .stippledLineEnable = r.stippled_line_enable ? VK_TRUE : VK_FALSE,
      .lineStippleFactor = r.line_stipple_factor,
      .lineStipplePattern = (uint16_t)r.line_stipple_pattern,
   };
   if (r.has_line_raster) {
      lrs.pNext = rsci_pnext;
      rsci_pnext = &lrs;
   }
   VkPipelineRasterizationStateStreamCreateInfoEXT rss = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_STREAM_CREATE_INFO_EXT,
      .rasterizationStream = r.rasterization_stream,
   };
   if (r.has_raster_stream) {
      rss.pNext = rsci_pnext;
      rsci_pnext = &rss;
   }
   VkPipelineRasterizationStateCreateInfo rsci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .pNext = rsci_pnext,
      .depthClampEnable = r.depth_clamp_enable ? VK_TRUE : VK_FALSE,
      .rasterizerDiscardEnable = r.rasterizer_discard_enable ? VK_TRUE : VK_FALSE,
      .polygonMode = (VkPolygonMode)r.polygon_mode,
      .cullMode = r.cull_mode,
      .frontFace = (VkFrontFace)r.front_face,
      .depthBiasEnable = r.depth_bias_enable ? VK_TRUE : VK_FALSE,
      .depthBiasConstantFactor = r.depth_bias_constant,
      .depthBiasClamp = r.depth_bias_clamp,
      .depthBiasSlopeFactor = r.depth_bias_slope,
      .lineWidth = r.line_width,
   };
   VkSampleMask smask = r.sample_mask;
   VkPipelineMultisampleStateCreateInfo msci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = (VkSampleCountFlagBits)(r.rasterization_samples ? r.rasterization_samples : 1u),
      .sampleShadingEnable = r.sample_shading_enable ? VK_TRUE : VK_FALSE,
      .minSampleShading = r.min_sample_shading,
      .pSampleMask = r.has_sample_mask ? &smask : NULL,
      .alphaToCoverageEnable = r.alpha_to_coverage ? VK_TRUE : VK_FALSE,
      .alphaToOneEnable = r.alpha_to_one ? VK_TRUE : VK_FALSE,
   };
   VkPipelineDepthStencilStateCreateInfo dssci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
      .depthTestEnable = r.depth_test_enable ? VK_TRUE : VK_FALSE,
      .depthWriteEnable = r.depth_write_enable ? VK_TRUE : VK_FALSE,
      .depthCompareOp = (VkCompareOp)r.depth_compare_op,
      .depthBoundsTestEnable = r.depth_bounds_test_enable ? VK_TRUE : VK_FALSE,
      .stencilTestEnable = r.stencil_test_enable ? VK_TRUE : VK_FALSE,
      .front = {
         .failOp = (VkStencilOp)r.front.fail_op,
         .passOp = (VkStencilOp)r.front.pass_op,
         .depthFailOp = (VkStencilOp)r.front.depth_fail_op,
         .compareOp = (VkCompareOp)r.front.compare_op,
         .compareMask = r.front.compare_mask,
         .writeMask = r.front.write_mask,
         .reference = r.front.reference,
      },
      .back = {
         .failOp = (VkStencilOp)r.back.fail_op,
         .passOp = (VkStencilOp)r.back.pass_op,
         .depthFailOp = (VkStencilOp)r.back.depth_fail_op,
         .compareOp = (VkCompareOp)r.back.compare_op,
         .compareMask = r.back.compare_mask,
         .writeMask = r.back.write_mask,
         .reference = r.back.reference,
      },
      .minDepthBounds = r.min_depth_bounds,
      .maxDepthBounds = r.max_depth_bounds,
   };
   VkBool32 cwe_enables[32];
   VkPipelineColorWriteCreateInfoEXT cweci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_WRITE_CREATE_INFO_EXT,
   };
   void *cb_pnext = NULL;
   if (r.has_color_write_enable && r.color_write_enable_count > 0) {
      uint32_t cnt = r.color_write_enable_count > 32u ? 32u : r.color_write_enable_count;
      for (uint32_t i = 0; i < cnt; i++)
         cwe_enables[i] = (r.color_write_enable_mask & (1u << i)) ? VK_TRUE : VK_FALSE;
      cweci.attachmentCount = cnt;
      cweci.pColorWriteEnables = cwe_enables;
      cb_pnext = &cweci;
   }
   VkPipelineColorBlendStateCreateInfo cbsci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .pNext = cb_pnext,
      .logicOpEnable = r.logic_op_enable ? VK_TRUE : VK_FALSE,
      .logicOp = (VkLogicOp)r.logic_op,
      .attachmentCount = r.blend_att_count,
      .pAttachments = bas,
      .blendConstants = {
         r.blend_constants[0], r.blend_constants[1],
         r.blend_constants[2], r.blend_constants[3],
      },
   };
   VkPipelineDynamicStateCreateInfo dynsci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = r.dyn_state_count,
      .pDynamicStates = dstates,
   };
   VkPipelineRenderingCreateInfo prci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .viewMask = r.dyn_view_mask,
      .colorAttachmentCount = r.dyn_color_att_count,
      .pColorAttachmentFormats = dyn_fmts,
      .depthAttachmentFormat = (VkFormat)r.dyn_depth_format,
      .stencilAttachmentFormat = (VkFormat)r.dyn_stencil_format,
   };
   void *gp_pnext = (rp_vk == VK_NULL_HANDLE) ? (void *)&prci : NULL;
   VkPipelineCreateFlags2CreateInfo pf2ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO,
      .pNext = gp_pnext,
      .flags = kosm_u64_get(r.flags2),
   };
   if (r.has_flags2)
      gp_pnext = &pf2ci;

   VkGraphicsPipelineCreateInfo gpci = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = gp_pnext,
      .flags = r.flags,
      .stageCount = r.stage_count,
      .pStages = stages,
      .pVertexInputState = &visci,
      .pInputAssemblyState = &iasci,
      .pTessellationState = r.patch_control_points ? &tsci : NULL,
      .pViewportState = r.has_viewport_state ? &vpsci : NULL,
      .pRasterizationState = &rsci,
      .pMultisampleState = r.has_multisample_state ? &msci : NULL,
      .pDepthStencilState = r.has_depth_stencil_state ? &dssci : NULL,
      .pColorBlendState = r.has_color_blend_state ? &cbsci : NULL,
      .pDynamicState = r.dyn_state_count ? &dynsci : NULL,
      .layout = layout_vk,
      .renderPass = rp_vk,
      .subpass = r.subpass,
   };

   if (kvk_weak_pipe_cache_enabled())
      pipe_cache_vk = VK_NULL_HANDLE;
   res = hdev->fn.CreateGraphicsPipelines(hdev->dev, pipe_cache_vk, 1, &gpci, NULL, pipe_out);

gp_cleanup_all:
   free(vibs);
   free(divs);
   free(vias);
   free(vps);
   free(scs);
   free(bas);
   free(dstates);
   free(dyn_fmts);
gp_cleanup_stages:
   for (uint32_t i = 0; i < r.stage_count; i++)
      free(spec_entries[i]);
   return res;
}

static VkResult
kvk_build_compute_pipeline(struct kvk_host_dev *hdev,
                           const uint8_t *buf, uint32_t size,
                           VkPipelineLayout layout_vk,
                           VkPipelineCache pipe_cache_vk,
                           VkShaderModule mod_vk,
                           VkPipeline *pipe_out)
{
   *pipe_out = VK_NULL_HANDLE;
   if (size < sizeof(struct kvk_op_create_compute_pipeline))
      return VK_ERROR_INITIALIZATION_FAILED;
   struct kvk_op_create_compute_pipeline r;
   memcpy(&r, buf, sizeof(r));

   const uint8_t *p = buf + sizeof(r);
   const uint8_t *end = buf + size;
   VkPipelineShaderStageCreateInfo stage;
   VkSpecializationInfo spec_info;
   VkSpecializationMapEntry *spec_entries = NULL;
   VkResult res = kvk_parse_shader_stage_raw(&p, end, mod_vk, NULL,
                                             &stage, &spec_info, &spec_entries);
   if (res != VK_SUCCESS)
      return res;

   VkPipelineCreateFlags2CreateInfo pf2ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_CREATE_FLAGS_2_CREATE_INFO,
      .flags = kosm_u64_get(r.flags2),
   };
   VkComputePipelineCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .pNext = r.has_flags2 ? (void *)&pf2ci : NULL,
      .flags = r.flags,
      .stage = stage,
      .layout = layout_vk,
   };
   if (kvk_weak_pipe_cache_enabled())
      pipe_cache_vk = VK_NULL_HANDLE;
   res = hdev->fn.CreateComputePipelines(hdev->dev, pipe_cache_vk, 1, &cpci, NULL, pipe_out);
   free(spec_entries);
   return res;
}

/* ------------------------------------------------------------------------
 * Async pipeline compilation pool (kh_bg_qos + priority/waiter P-core boost)
 * ------------------------------------------------------------------------ */

static void
kvk_compile_job_run(struct kvk_compile_pool *pool, struct kvk_compile_job *j)
{
   struct kh_vk_ctx *vk = j->vk;
   struct kh_ctx *c = vk->ctx;
   const bool cancelled =
      atomic_load_explicit(&j->detached, memory_order_acquire) != 0 ||
      atomic_load_explicit(&vk->stop, memory_order_acquire) ||
      atomic_load_explicit(&c->refused, memory_order_acquire) ||
      atomic_load_explicit(&c->host->stop, memory_order_acquire);

   VkPipeline pipe = VK_NULL_HANDLE;
   VkResult res = VK_ERROR_DEVICE_LOST;
   void *apool = kh_x_pool_push();
   if (!cancelled) {
      if (j->is_compute) {
         res = kvk_build_compute_pipeline(
            j->hdev, j->payload, j->payload_size,
            (VkPipelineLayout)(uintptr_t)j->layout->vk_handle,
            j->pipe_cache ? (VkPipelineCache)(uintptr_t)j->pipe_cache->vk_handle : VK_NULL_HANDLE,
            (VkShaderModule)(uintptr_t)j->modules[0]->vk_handle,
            &pipe);
         if (res == VK_SUCCESS)
            atomic_fetch_add_explicit(&pool->compiled_comp, 1, memory_order_relaxed);
      } else {
         VkShaderModule mod_vks[16];
         for (uint32_t i = 0; i < j->module_count; i++)
            mod_vks[i] = (VkShaderModule)(uintptr_t)j->modules[i]->vk_handle;
         res = kvk_build_graphics_pipeline(
            j->hdev, j->payload, j->payload_size,
            (VkPipelineLayout)(uintptr_t)j->layout->vk_handle,
            j->render_pass ? (VkRenderPass)(uintptr_t)j->render_pass->vk_handle : VK_NULL_HANDLE,
            j->pipe_cache ? (VkPipelineCache)(uintptr_t)j->pipe_cache->vk_handle : VK_NULL_HANDLE,
            mod_vks, j->module_count, &pipe);
         if (res == VK_SUCCESS)
            atomic_fetch_add_explicit(&pool->compiled_gfx, 1, memory_order_relaxed);
      }
      if (res != VK_SUCCESS) {
         kh_log(c->host, KOSM_HOST_LOG_WARN,
                "ctx %u: async %s pipeline(id=%u) failed (%d)",
                c->index, j->is_compute ? "compute" : "graphics", j->pipe_id, res);
      }
   }

   /* Release retained shader modules, layout, render pass, and pipeline cache BEFORE
    * broadcasting completion so any delayed vkDestroy* runs while VkDevice
    * is guaranteed alive. */
   for (uint32_t i = 0; i < j->module_count; i++)
      kvk_ref_handle_release(j->modules[i]);
   kvk_ref_handle_release(j->pipe_cache);
   kvk_ref_handle_release(j->render_pass);
   kvk_ref_handle_release(j->layout);
   kh_x_pool_drain(&apool);

   /* Publish pipeline handle and transition state under compile_lock.
    * Keep pending_compiles > 0 until after destroying a detached pipeline
    * so device teardown cannot free hdev concurrently. */
   bool destroy_now = false;
   pthread_mutex_lock(&vk->compile_lock);
   const bool detached = atomic_load_explicit(&j->detached, memory_order_acquire) != 0;
   if (detached) {
      destroy_now = (pipe != VK_NULL_HANDLE);
   } else if (res == VK_SUCCESS && pipe) {
      j->pipe_obj->vk_handle = (uint64_t)(uintptr_t)pipe;
      j->pipe_obj->extra = NULL;
      atomic_store_explicit(&j->pipe_obj->state, KVK_OBJ_STATE_READY, memory_order_release);
   } else {
      j->pipe_obj->vk_handle = 0;
      j->pipe_obj->extra = NULL;
      atomic_store_explicit(&j->pipe_obj->state, KVK_OBJ_STATE_FAILED, memory_order_release);
   }
   pthread_mutex_unlock(&vk->compile_lock);

   if (destroy_now && j->hdev && j->hdev->dev && j->hdev->fn.DestroyPipeline)
      j->hdev->fn.DestroyPipeline(j->hdev->dev, pipe, NULL);

   struct kvk_compile_stats snapshot;
   bool report = false;
   pthread_mutex_lock(&vk->compile_lock);
   vk->pending_compiles--;
   struct kvk_compile_stats *s = &vk->compile_stats;
   if (s->start_ns) {
      s->done++;
      if (cancelled || detached)
         s->cancelled++;
      else if (res != VK_SUCCESS || !pipe)
         s->failed++;
      uint64_t now = kh_now_ns();
      if (s->done == 1 || now - s->last_log_ns >= 1000000000ull) {
         s->last_log_ns = now;
         pthread_mutex_lock(&pool->lock);
         snapshot = *s;
         pthread_mutex_unlock(&pool->lock);
         report = true;
      }
   }
   pthread_cond_broadcast(&vk->compile_cond);
   pthread_mutex_unlock(&vk->compile_lock);

   /* c is still pinned, but vk may already be draining. */
   if (report)
      kvk_compile_report(c, &snapshot, "progress", snapshot.last_log_ns);
   if (j->priority_active) {
      pthread_mutex_lock(&pool->lock);
      if (pool->priority_running > 0)
         pool->priority_running--;
      kvk_compile_boost_update_locked(pool);
      pthread_mutex_unlock(&pool->lock);
   }
   free(j->payload);
   free(j);
   atomic_fetch_sub_explicit(&c->pending_compiles, 1, memory_order_acq_rel);
}

static void *
kvk_compile_worker_main(void *arg)
{
   struct kvk_compile_pool *pool = arg;
   pthread_setname_np("kvk-compile");
   if (pool->host)
      kh_apply_thread_qos(pool->host, "kvk-compile", kh_bg_qos(NULL), NULL);
   else
      pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);

   for (;;) {
      pthread_mutex_lock(&pool->lock);
      while (!pool->head && !pool->stop) {
         pool->sleepers++;
         pthread_cond_wait(&pool->cond, &pool->lock);
         pool->sleepers--;
      }
      struct kvk_compile_job *j = pool->head;
      if (!j) {
         pthread_mutex_unlock(&pool->lock);
         break;
      }
      kvk_compile_unlink_locked(pool, j);
      if (j->priority) {
         j->priority_active = true;
         pool->priority_running++;
      }
      kvk_compile_boost_update_locked(pool);
      pthread_mutex_unlock(&pool->lock);

      kvk_compile_job_run(pool, j);
   }
   return NULL;
}

static void
kvk_compile_pool_start(struct kosm_host *h, struct kh_vk_host *vk)
{
   const char *opt = getenv("KOSM_VK_ASYNC_PIPE");
   if (opt && strcmp(opt, "0") == 0) {
      kh_log(h, KOSM_HOST_LOG_INFO, "vk-split: async pipeline compilation disabled");
      return;
   }
   struct kvk_compile_pool *pool = calloc(1, sizeof(*pool));
   if (!pool)
      return;
   pool->host = h;
   pthread_mutex_init(&pool->lock, NULL);
   pthread_cond_init(&pool->cond, NULL);

   const char *qname = NULL;
   const qos_class_t qos = kh_bg_qos(&qname);
   pthread_attr_t attr;
   pthread_attr_init(&attr);
   if (qos != QOS_CLASS_UNSPECIFIED)
      pthread_attr_set_qos_class_np(&attr, qos, 0);
   for (uint32_t i = 0; i < KVK_COMPILE_WORKERS; i++) {
      if (pthread_create(&pool->threads[i], &attr, kvk_compile_worker_main, pool) != 0)
         break;
      pool->nthreads++;
   }
   pthread_attr_destroy(&attr);
   if (pool->nthreads == 0) {
      pthread_cond_destroy(&pool->cond);
      pthread_mutex_destroy(&pool->lock);
      free(pool);
      return;
   }
   pthread_mutex_lock(&pool->lock);
   pool->boost_active =
      (qos != QOS_CLASS_USER_INITIATED && qos != QOS_CLASS_USER_INTERACTIVE);
   pthread_mutex_unlock(&pool->lock);
   vk->compile_pool = pool;
   kh_log(h, KOSM_HOST_LOG_INFO,
          "vk-split: async pipeline pool started (%u workers, qos=%s)",
          pool->nthreads, qname);
}

static void
kvk_compile_pool_stop(struct kosm_host *h, struct kh_vk_host *vk)
{
   struct kvk_compile_pool *pool = vk->compile_pool;
   if (!pool)
      return;
   vk->compile_pool = NULL;
   pthread_mutex_lock(&pool->lock);
   pool->boost_active = false;
   for (uint32_t i = 0; i < pool->nthreads; i++) {
      if (pool->ov[i]) {
         pthread_override_qos_class_end_np(pool->ov[i]);
         pool->ov[i] = NULL;
      }
   }
   pool->boosted = false;
   pool->stop = true;
   pthread_cond_broadcast(&pool->cond);
   pthread_mutex_unlock(&pool->lock);
   for (uint32_t i = 0; i < pool->nthreads; i++)
      pthread_join(pool->threads[i], NULL);
   kh_log(h, KOSM_HOST_LOG_INFO,
          "vk-split: async pipeline pool stopped (%llu gfx, %llu comp, boosts=%llu)",
          (unsigned long long)atomic_load(&pool->compiled_gfx),
          (unsigned long long)atomic_load(&pool->compiled_comp),
          (unsigned long long)atomic_load(&pool->boosts));
   pthread_cond_destroy(&pool->cond);
   pthread_mutex_destroy(&pool->lock);
   free(pool);
}

static void
kvk_compile_pool_enqueue(struct kvk_compile_pool *pool, struct kvk_compile_job *j)
{
   struct kh_vk_ctx *vk = j->vk;
   struct kh_ctx *c = vk->ctx;
   atomic_fetch_add_explicit(&c->pending_compiles, 1, memory_order_relaxed);
   pthread_mutex_lock(&vk->compile_lock);
   vk->pending_compiles++;
   if (vk->compile_stats.start_ns) {
      vk->compile_stats.enqueued++;
      if (vk->pending_compiles > vk->compile_stats.peak_pending)
         vk->compile_stats.peak_pending = vk->pending_compiles;
   }
   pthread_mutex_unlock(&vk->compile_lock);

   pthread_mutex_lock(&pool->lock);
   kvk_compile_insert_locked(pool, j, pool->tail);
   pthread_cond_signal(&pool->cond);
   pthread_mutex_unlock(&pool->lock);
}

static bool
kvk_op_needs_flush(uint16_t op)
{
   switch ((enum kvk_op)op) {
   case KVK_OP_DESTROY_DEVICE:
   case KVK_OP_FREE_DEVICE_MEM:
   case KVK_OP_DESTROY_BUFFER:
   case KVK_OP_DESTROY_IMAGE:
   case KVK_OP_DESTROY_IMAGE_VIEW:
   case KVK_OP_DESTROY_BUFFER_VIEW:
   case KVK_OP_DESTROY_SAMPLER:
   case KVK_OP_DESTROY_DESC_SET_LAYOUT:
   case KVK_OP_DESTROY_PIPELINE_LAYOUT:
   case KVK_OP_DESTROY_DESC_POOL:
   case KVK_OP_RESET_DESC_POOL:
   case KVK_OP_FREE_DESC_SETS:
   case KVK_OP_DESTROY_DESC_TEMPLATE:
   case KVK_OP_DESTROY_RENDER_PASS:
   case KVK_OP_DESTROY_FRAMEBUFFER:
   case KVK_OP_DESTROY_SHADER_MODULE:
   case KVK_OP_DESTROY_PIPELINE:
   case KVK_OP_DESTROY_SEMAPHORE:
   case KVK_OP_SIGNAL_SEMAPHORE:
   case KVK_OP_DESTROY_QUERY_POOL:
   case KVK_OP_GET_QUERY_POOL_RESULTS:
   case KVK_OP_RESET_QUERY_POOL:
   case KVK_OP_DESTROY_EVENT:
   case KVK_OP_SET_EVENT:
   case KVK_OP_RESET_EVENT:
   case KVK_OP_GET_EVENT_STATUS:
   case KVK_OP_DESTROY_PIPELINE_CACHE:
   case KVK_OP_GET_PIPELINE_CACHE_DATA:
      return true;
   default:
      return false;
   }
}

static VkResult
kvk_exec_one_op(struct kh_vk_ctx *vk, const uint8_t *buf, uint32_t size,
                bool is_sync,
                uint8_t *reply_buf, uint32_t reply_cap, uint32_t *reply_written)
{
   if (size < sizeof(struct kvk_rec_hdr))
      return VK_ERROR_INITIALIZATION_FAILED;
   struct kvk_rec_hdr hdr;
   memcpy(&hdr, buf, sizeof(hdr));

   if (vk->open_queue_count > 0 && (is_sync || kvk_op_needs_flush(hdr.op)))
      kvk_flush_all_coalesced(vk);

   switch ((enum kvk_op)hdr.op) {
   case KVK_OP_NOP:
      return VK_SUCCESS;

   case KVK_OP_CREATE_DEVICE:
      return kvk_op_create_device(vk, buf, size, reply_buf, reply_cap, reply_written);

   case KVK_OP_DESTROY_DEVICE: {
      if (size < sizeof(struct kvk_op_destroy_obj))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_destroy_obj r;
      memcpy(&r, buf, sizeof(r));
      uint32_t id = r.obj_id ? r.obj_id : r.dev_id;
      kvk_destroy_device_and_children(vk, id, true);
      return VK_SUCCESS;
   }

   case KVK_OP_ALLOC_DEVICE_MEM: {
      if (size < sizeof(struct kvk_op_alloc_device_mem))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_alloc_device_mem r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      if (!hdev)
         return VK_ERROR_DEVICE_LOST;
      VkMemoryAllocateInfo mai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .allocationSize = kosm_u64_get(r.size),
         .memoryTypeIndex = (r.memory_type_index == 0) ? hdev->device_local_mem_type
                                                       : hdev->host_import_mem_type,
      };
      VkMemoryAllocateFlagsInfo mafi = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
         .flags = r.flags,
      };
      VkMemoryDedicatedAllocateInfo mdai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
      };
      void *pnext = NULL;
      if (r.flags) {
         mafi.pNext = pnext;
         pnext = &mafi;
      }
      if (r.dedicated_image || r.dedicated_buffer) {
         if (r.dedicated_image) {
            struct kvk_host_obj *io = kvk_obj_get(vk, r.dedicated_image, KVK_OBJ_IMAGE);
            if (io)
               mdai.image = (VkImage)(uintptr_t)io->vk_handle;
         }
         if (r.dedicated_buffer) {
            struct kvk_host_obj *bo = kvk_obj_get(vk, r.dedicated_buffer, KVK_OBJ_BUFFER);
            if (bo)
               mdai.buffer = (VkBuffer)(uintptr_t)bo->vk_handle;
         }
         if (mdai.image || mdai.buffer) {
            mdai.pNext = pnext;
            pnext = &mdai;
         }
      }
      mai.pNext = pnext;
      VkDeviceMemory mem = VK_NULL_HANDLE;
      VkResult res = hdev->fn.AllocateMemory(hdev->dev, &mai, NULL, &mem);
      if (res == VK_SUCCESS)
         kvk_obj_insert(vk, r.mem_id, KVK_OBJ_MEMORY, r.dev_id,
                        (uint64_t)(uintptr_t)mem, r.memory_type_index, NULL);
      else
         kh_log(vk->ctx->host, KOSM_HOST_LOG_WARN,
                "ctx %u: AllocateMemory(id=%u, size=%llu) failed (%d)",
                vk->ctx->index, r.mem_id, (unsigned long long)mai.allocationSize, res);
      return res;
   }

   case KVK_OP_FREE_DEVICE_MEM: {
      if (size < sizeof(struct kvk_op_destroy_obj))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_destroy_obj r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *o = kvk_obj_get(vk, r.obj_id, KVK_OBJ_MEMORY);
      if (hdev && o) {
         if (o->vk_handle)
            hdev->fn.FreeMemory(hdev->dev, (VkDeviceMemory)(uintptr_t)o->vk_handle, NULL);
         if (o->extra)
            kh_vk_region_unpin(o->extra);
         kvk_obj_clear(vk, r.obj_id);
      }
      return VK_SUCCESS;
   }

   case KVK_OP_CREATE_BUFFER: {
      if (size < sizeof(struct kvk_op_create_buffer))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_create_buffer r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      if (!hdev)
         return VK_ERROR_DEVICE_LOST;
      VkBufferCreateInfo bci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
         .flags = r.flags,
         .size = kosm_u64_get(r.size),
         .usage = r.usage,
         .sharingMode = (VkSharingMode)r.sharing_mode,
      };
      VkBuffer b = VK_NULL_HANDLE;
      VkResult res = hdev->fn.CreateBuffer(hdev->dev, &bci, NULL, &b);
      if (res == VK_SUCCESS)
         kvk_obj_insert(vk, r.buf_id, KVK_OBJ_BUFFER, r.dev_id,
                        (uint64_t)(uintptr_t)b, 0, NULL);
      return res;
   }

   case KVK_OP_DESTROY_BUFFER: {
      if (size < sizeof(struct kvk_op_destroy_obj))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_destroy_obj r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *o = kvk_obj_get(vk, r.obj_id, KVK_OBJ_BUFFER);
      if (hdev && o) {
         if (o->vk_handle)
            hdev->fn.DestroyBuffer(hdev->dev, (VkBuffer)(uintptr_t)o->vk_handle, NULL);
         kvk_obj_clear(vk, r.obj_id);
      }
      return VK_SUCCESS;
   }

   case KVK_OP_BIND_BUFFER_MEM: {
      if (size < sizeof(struct kvk_op_bind_mem))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_bind_mem r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *bo = kvk_obj_get(vk, r.obj_id, KVK_OBJ_BUFFER);
      struct kvk_host_obj *mo = kvk_obj_get(vk, r.mem_id, KVK_OBJ_MEMORY);
      if (!hdev || !bo || !mo)
         return VK_ERROR_INITIALIZATION_FAILED;
      return hdev->fn.BindBufferMemory(hdev->dev, (VkBuffer)(uintptr_t)bo->vk_handle,
                                       (VkDeviceMemory)(uintptr_t)mo->vk_handle,
                                       kosm_u64_get(r.offset));
   }

   case KVK_OP_GET_BUFFER_DEVICE_ADDR: {
      if (size < sizeof(struct kvk_op_get_bda))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_get_bda r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *bo = kvk_obj_get(vk, r.buf_id, KVK_OBJ_BUFFER);
      VkDeviceAddress addr = 0;
      VkResult res = VK_ERROR_FEATURE_NOT_PRESENT;
      if (hdev && bo && hdev->fn.GetBufferDeviceAddress) {
         VkBufferDeviceAddressInfo bdai = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            .buffer = (VkBuffer)(uintptr_t)bo->vk_handle,
         };
         addr = hdev->fn.GetBufferDeviceAddress(hdev->dev, &bdai);
         res = VK_SUCCESS;
      }
      if (reply_buf && reply_cap >= sizeof(struct kvk_reply_u64)) {
         struct kvk_reply_u64 rep = {
            .hdr = { .vk_result = (int32_t)res, .payload_bytes = sizeof(struct kosm_u64) },
            .value = kosm_u64_make(addr),
         };
         memcpy(reply_buf, &rep, sizeof(rep));
         *reply_written = sizeof(rep);
      }
      return res;
   }

   case KVK_OP_CREATE_IMAGE: {
      if (size < sizeof(struct kvk_op_create_image))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_create_image r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      if (!hdev)
         return VK_ERROR_DEVICE_LOST;

      uint32_t pitch_B = r.wsi_pitch_B;
      if (!pitch_B && r.wsi_region_id) {
         struct kh_region *sr = kvk_region_pin(vk->ctx, r.wsi_region_id);
         if (sr) {
            if (sr->kind == KOSM_REGION_SURFACE && sr->surface) {
               struct kosm_host_surface_info sinfo;
               kosm_host_surface_get_info(sr->surface, &sinfo);
               pitch_B = sinfo.pitch;
            }
            kh_vk_region_unpin(sr);
         }
      }
      const bool is_wsi = ((r.ext_flags & KVK_IMG_FLAG_WSI_SURFACE) != 0 ||
                           pitch_B > 0 || r.wsi_region_id != 0);
      VkImageTiling tiling = (VkImageTiling)r.tiling;
      if (is_wsi && tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT)
         tiling = VK_IMAGE_TILING_LINEAR;

      void *img_pnext = NULL;
      VkExternalMemoryImageCreateInfo emici = {
         .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
         .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT,
      };
      if (is_wsi) {
         emici.pNext = img_pnext;
         img_pnext = &emici;
      }
      VkImageStencilUsageCreateInfo suci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO,
         .stencilUsage = r.stencil_usage,
      };
      if (r.ext_flags & KVK_IMG_FLAG_HAS_STENCIL_USAGE) {
         suci.pNext = img_pnext;
         img_pnext = &suci;
      }
      VkFormat stack_vfmts[16];
      VkFormat *vfmts = NULL;
      VkImageFormatListCreateInfo flci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
      };
      if ((r.ext_flags & KVK_IMG_FLAG_HAS_FORMAT_LIST) && r.view_format_count > 0) {
         if ((size_t)r.view_format_count * 4u > size - sizeof(r))
            return VK_ERROR_INITIALIZATION_FAILED;
         vfmts = r.view_format_count <= 16u
                    ? stack_vfmts
                    : calloc(r.view_format_count, sizeof(VkFormat));
         if (!vfmts)
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         for (uint32_t i = 0; i < r.view_format_count; i++) {
            uint32_t vf;
            memcpy(&vf, buf + sizeof(r) + i * 4u, 4);
            vfmts[i] = (VkFormat)vf;
         }
         flci.viewFormatCount = r.view_format_count;
         flci.pViewFormats = vfmts;
         flci.pNext = img_pnext;
         img_pnext = &flci;
      }

      if (pitch_B && vk->vhost->set_next_linear_image_pitch)
         vk->vhost->set_next_linear_image_pitch(pitch_B);
      VkImageCreateInfo ici = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
         .pNext = img_pnext,
         .flags = r.flags,
         .imageType = (VkImageType)r.image_type,
         .format = (VkFormat)r.format,
         .extent = { r.width, r.height, r.depth },
         .mipLevels = r.mip_levels,
         .arrayLayers = r.array_layers,
         .samples = (VkSampleCountFlagBits)r.samples,
         .tiling = tiling,
         .usage = r.usage,
         .sharingMode = (VkSharingMode)r.sharing_mode,
         .initialLayout = (VkImageLayout)r.initial_layout,
      };
      VkImage img = VK_NULL_HANDLE;
      VkResult res = hdev->fn.CreateImage(hdev->dev, &ici, NULL, &img);
      if (pitch_B && vk->vhost->set_next_linear_image_pitch)
         vk->vhost->set_next_linear_image_pitch(0);
      if (vfmts && vfmts != stack_vfmts)
         free(vfmts);
      if (res == VK_SUCCESS) {
         uint64_t wsi_min_size = is_wsi ? ((uint64_t)pitch_B * (uint64_t)r.height) : 0ull;
         if (!kvk_obj_insert(vk, r.img_id, KVK_OBJ_IMAGE, r.dev_id,
                             (uint64_t)(uintptr_t)img, (uint32_t)tiling,
                             (void *)(uintptr_t)wsi_min_size)) {
            hdev->fn.DestroyImage(hdev->dev, img, NULL);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         }
      }
      return res;
   }

   case KVK_OP_DESTROY_IMAGE: {
      if (size < sizeof(struct kvk_op_destroy_obj))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_destroy_obj r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *o = kvk_obj_get(vk, r.obj_id, KVK_OBJ_IMAGE);
      if (hdev && o) {
         if (o->vk_handle)
            hdev->fn.DestroyImage(hdev->dev, (VkImage)(uintptr_t)o->vk_handle, NULL);
         kvk_obj_clear(vk, r.obj_id);
      }
      return VK_SUCCESS;
   }

   case KVK_OP_GET_IMAGE_MEM_REQS: {
      if (size < sizeof(struct kvk_op_get_image_mem_reqs))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_get_image_mem_reqs r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *io = kvk_obj_get(vk, r.img_id, KVK_OBJ_IMAGE);
      VkMemoryRequirements reqs = {0};
      VkResult res = VK_ERROR_INITIALIZATION_FAILED;
      uint32_t mem_type_bits = 0x1u;
      if (hdev && io) {
         hdev->fn.GetImageMemoryRequirements(hdev->dev, (VkImage)(uintptr_t)io->vk_handle, &reqs);
         uint64_t wsi_min_size = (uint64_t)(uintptr_t)io->extra;
         if (wsi_min_size > reqs.size)
            reqs.size = wsi_min_size;
         /* Two-type memory model: OPTIMAL -> Type 0 (MTLHeap), LINEAR/WSI -> Type 1 (host/surface import) */
         mem_type_bits = (io->aux == VK_IMAGE_TILING_OPTIMAL && wsi_min_size == 0) ? 0x1u : 0x2u;
         res = VK_SUCCESS;
      }
      if (reply_buf && reply_cap >= sizeof(struct kvk_reply_mem_reqs)) {
         struct kvk_reply_mem_reqs rep = {
            .hdr = {
               .vk_result = (int32_t)res,
               .payload_bytes = sizeof(struct kvk_reply_mem_reqs) - sizeof(struct kvk_reply_hdr),
            },
            .size = kosm_u64_make(reqs.size),
            .alignment = kosm_u64_make(reqs.alignment),
            .memory_type_bits = mem_type_bits,
            .pad = 0,
         };
         memcpy(reply_buf, &rep, sizeof(rep));
         *reply_written = sizeof(rep);
      }
      return res;
   }

   case KVK_OP_GET_IMAGE_SUBRES_LAYOUT: {
      if (size < sizeof(struct kvk_op_get_image_subres_layout))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_get_image_subres_layout r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *io = kvk_obj_get(vk, r.img_id, KVK_OBJ_IMAGE);
      VkSubresourceLayout lay = {0};
      VkResult res = VK_ERROR_INITIALIZATION_FAILED;
      if (hdev && io && hdev->fn.GetImageSubresourceLayout) {
         VkImageSubresource sub = {
            .aspectMask = r.aspect_mask,
            .mipLevel = r.mip_level,
            .arrayLayer = r.array_layer,
         };
         hdev->fn.GetImageSubresourceLayout(hdev->dev, (VkImage)(uintptr_t)io->vk_handle, &sub, &lay);
         res = VK_SUCCESS;
      }
      if (reply_buf && reply_cap >= sizeof(struct kvk_reply_subres_layout)) {
         struct kvk_reply_subres_layout rep = {
            .hdr = {
               .vk_result = (int32_t)res,
               .payload_bytes = sizeof(struct kvk_reply_subres_layout) - sizeof(struct kvk_reply_hdr),
            },
            .offset = kosm_u64_make(lay.offset),
            .size = kosm_u64_make(lay.size),
            .row_pitch = kosm_u64_make(lay.rowPitch),
            .array_pitch = kosm_u64_make(lay.arrayPitch),
            .depth_pitch = kosm_u64_make(lay.depthPitch),
         };
         memcpy(reply_buf, &rep, sizeof(rep));
         *reply_written = sizeof(rep);
      }
      return res;
   }

   case KVK_OP_BIND_IMAGE_MEM: {
      if (size < sizeof(struct kvk_op_bind_mem))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_bind_mem r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *io = kvk_obj_get(vk, r.obj_id, KVK_OBJ_IMAGE);
      struct kvk_host_obj *mo = kvk_obj_get(vk, r.mem_id, KVK_OBJ_MEMORY);
      if (!hdev || !io || !mo)
         return VK_ERROR_INITIALIZATION_FAILED;
      return hdev->fn.BindImageMemory(hdev->dev, (VkImage)(uintptr_t)io->vk_handle,
                                      (VkDeviceMemory)(uintptr_t)mo->vk_handle,
                                      kosm_u64_get(r.offset));
   }

   case KVK_OP_CREATE_IMAGE_VIEW: {
      if (size < sizeof(struct kvk_op_create_image_view))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_create_image_view r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *io = kvk_obj_get(vk, r.img_id, KVK_OBJ_IMAGE);
      if (!hdev || !io)
         return VK_ERROR_INITIALIZATION_FAILED;
      void *iv_pnext = NULL;
      VkImageViewUsageCreateInfo ivuci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
         .usage = r.usage_override,
      };
      if (r.ext_flags & KVK_IV_FLAG_USAGE_OVERRIDE) {
         ivuci.pNext = iv_pnext;
         iv_pnext = &ivuci;
      }
      VkImageViewMinLodCreateInfoEXT ivmlci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT,
         .minLod = r.min_lod,
      };
      if (r.ext_flags & KVK_IV_FLAG_MIN_LOD) {
         ivmlci.pNext = iv_pnext;
         iv_pnext = &ivmlci;
      }
      VkImageViewSlicedCreateInfoEXT ivsci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_SLICED_CREATE_INFO_EXT,
         .sliceOffset = r.slice_offset,
         .sliceCount = r.slice_count,
      };
      if (r.ext_flags & KVK_IV_FLAG_SLICED_3D) {
         ivsci.pNext = iv_pnext;
         iv_pnext = &ivsci;
      }
      VkImageViewCreateInfo ivci = {
         .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
         .pNext = iv_pnext,
         .flags = r.flags,
         .image = (VkImage)(uintptr_t)io->vk_handle,
         .viewType = (VkImageViewType)r.view_type,
         .format = (VkFormat)r.format,
         .components = {
            .r = (VkComponentSwizzle)r.comp_r,
            .g = (VkComponentSwizzle)r.comp_g,
            .b = (VkComponentSwizzle)r.comp_b,
            .a = (VkComponentSwizzle)r.comp_a,
         },
         .subresourceRange = {
            .aspectMask = r.aspect_mask,
            .baseMipLevel = r.base_mip_level,
            .levelCount = r.level_count,
            .baseArrayLayer = r.base_array_layer,
            .layerCount = r.layer_count,
         },
      };
      VkImageView iv = VK_NULL_HANDLE;
      VkResult res = hdev->fn.CreateImageView(hdev->dev, &ivci, NULL, &iv);
      if (res == VK_SUCCESS) {
         if (!kvk_obj_insert(vk, r.view_id, KVK_OBJ_IMAGE_VIEW, r.dev_id,
                             (uint64_t)(uintptr_t)iv, 0, NULL)) {
            hdev->fn.DestroyImageView(hdev->dev, iv, NULL);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         }
      }
      return res;
   }

   case KVK_OP_DESTROY_IMAGE_VIEW: {
      if (size < sizeof(struct kvk_op_destroy_obj))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_destroy_obj r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *o = kvk_obj_get(vk, r.obj_id, KVK_OBJ_IMAGE_VIEW);
      if (hdev && o) {
         if (o->vk_handle)
            hdev->fn.DestroyImageView(hdev->dev, (VkImageView)(uintptr_t)o->vk_handle, NULL);
         kvk_obj_clear(vk, r.obj_id);
      }
      return VK_SUCCESS;
   }

   case KVK_OP_CREATE_BUFFER_VIEW: {
      if (size < sizeof(struct kvk_op_create_buffer_view))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_create_buffer_view r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *bo = kvk_obj_get(vk, r.buf_id, KVK_OBJ_BUFFER);
      if (!hdev || !bo)
         return VK_ERROR_INITIALIZATION_FAILED;
      VkBufferViewCreateInfo bvci = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO,
         .flags = r.flags,
         .buffer = (VkBuffer)(uintptr_t)bo->vk_handle,
         .format = (VkFormat)r.format,
         .offset = kosm_u64_get(r.offset),
         .range = kosm_u64_get(r.range),
      };
      VkBufferView bv = VK_NULL_HANDLE;
      VkResult res = hdev->fn.CreateBufferView(hdev->dev, &bvci, NULL, &bv);
      if (res == VK_SUCCESS)
         kvk_obj_insert(vk, r.view_id, KVK_OBJ_BUFFER_VIEW, r.dev_id,
                        (uint64_t)(uintptr_t)bv, 0, NULL);
      return res;
   }

   case KVK_OP_DESTROY_BUFFER_VIEW: {
      if (size < sizeof(struct kvk_op_destroy_obj))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_destroy_obj r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *o = kvk_obj_get(vk, r.obj_id, KVK_OBJ_BUFFER_VIEW);
      if (hdev && o) {
         if (o->vk_handle)
            hdev->fn.DestroyBufferView(hdev->dev, (VkBufferView)(uintptr_t)o->vk_handle, NULL);
         kvk_obj_clear(vk, r.obj_id);
      }
      return VK_SUCCESS;
   }

   case KVK_OP_CREATE_SAMPLER: {
      if (size < sizeof(struct kvk_op_create_sampler))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_create_sampler r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      if (!hdev)
         return VK_ERROR_DEVICE_LOST;
      void *samp_pnext = NULL;
      VkSamplerCustomBorderColorCreateInfoEXT cbci = {
         .sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT,
         .format = (VkFormat)r.custom_border_format,
      };
      if (r.has_custom_border) {
         memcpy(&cbci.customBorderColor, r.custom_border_color, sizeof(r.custom_border_color));
         cbci.pNext = samp_pnext;
         samp_pnext = &cbci;
      }
      VkSamplerReductionModeCreateInfo rmci = {
         .sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO,
         .reductionMode = (VkSamplerReductionMode)r.reduction_mode,
      };
      if (r.ext_flags & KVK_SAMP_FLAG_REDUCTION_MODE) {
         rmci.pNext = samp_pnext;
         samp_pnext = &rmci;
      }
      VkSamplerBorderColorComponentMappingCreateInfoEXT bcmci = {
         .sType = VK_STRUCTURE_TYPE_SAMPLER_BORDER_COLOR_COMPONENT_MAPPING_CREATE_INFO_EXT,
         .components = {
            .r = (VkComponentSwizzle)r.border_swizzle_rgba[0],
            .g = (VkComponentSwizzle)r.border_swizzle_rgba[1],
            .b = (VkComponentSwizzle)r.border_swizzle_rgba[2],
            .a = (VkComponentSwizzle)r.border_swizzle_rgba[3],
         },
         .srgb = r.border_srgb ? VK_TRUE : VK_FALSE,
      };
      if (r.ext_flags & KVK_SAMP_FLAG_BORDER_SWIZZLE) {
         bcmci.pNext = samp_pnext;
         samp_pnext = &bcmci;
      }
      VkSamplerCreateInfo sci = {
         .sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO,
         .pNext = samp_pnext,
         .flags = r.flags,
         .magFilter = (VkFilter)r.mag_filter,
         .minFilter = (VkFilter)r.min_filter,
         .mipmapMode = (VkSamplerMipmapMode)r.mipmap_mode,
         .addressModeU = (VkSamplerAddressMode)r.addr_u,
         .addressModeV = (VkSamplerAddressMode)r.addr_v,
         .addressModeW = (VkSamplerAddressMode)r.addr_w,
         .mipLodBias = r.mip_lod_bias,
         .anisotropyEnable = r.anisotropy_enable ? VK_TRUE : VK_FALSE,
         .maxAnisotropy = r.max_anisotropy,
         .compareEnable = r.compare_enable ? VK_TRUE : VK_FALSE,
         .compareOp = (VkCompareOp)r.compare_op,
         .minLod = r.min_lod,
         .maxLod = r.max_lod,
         .borderColor = (VkBorderColor)r.border_color,
         .unnormalizedCoordinates = r.unnormalized_coords ? VK_TRUE : VK_FALSE,
      };
      VkSampler s = VK_NULL_HANDLE;
      VkResult res = hdev->fn.CreateSampler(hdev->dev, &sci, NULL, &s);
      if (res == VK_SUCCESS) {
         if (!kvk_obj_insert(vk, r.sampler_id, KVK_OBJ_SAMPLER, r.dev_id,
                             (uint64_t)(uintptr_t)s, 0, NULL)) {
            hdev->fn.DestroySampler(hdev->dev, s, NULL);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         }
      }
      return res;
   }

   case KVK_OP_DESTROY_SAMPLER: {
      if (size < sizeof(struct kvk_op_destroy_obj))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_destroy_obj r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *o = kvk_obj_get(vk, r.obj_id, KVK_OBJ_SAMPLER);
      if (hdev && o) {
         if (o->vk_handle)
            hdev->fn.DestroySampler(hdev->dev, (VkSampler)(uintptr_t)o->vk_handle, NULL);
         kvk_obj_clear(vk, r.obj_id);
      }
      return VK_SUCCESS;
   }

   case KVK_OP_CREATE_DESC_SET_LAYOUT: {
      if (size < sizeof(struct kvk_op_create_dsl))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_create_dsl r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      if (!hdev)
         return VK_ERROR_DEVICE_LOST;
      size_t bbytes = (size_t)r.binding_count * sizeof(struct kvk_dsl_binding);
      size_t sbytes = (size_t)r.immutable_sampler_count * sizeof(uint32_t);
      if (bbytes + sbytes > size - sizeof(r))
         return VK_ERROR_INITIALIZATION_FAILED;

      VkSampler *imm = NULL;
      if (r.immutable_sampler_count) {
         imm = calloc(r.immutable_sampler_count, sizeof(VkSampler));
         if (!imm)
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         const uint8_t *sp = buf + sizeof(r) + bbytes;
         for (uint32_t i = 0; i < r.immutable_sampler_count; i++) {
            uint32_t sid;
            memcpy(&sid, sp + i * 4, 4);
            struct kvk_host_obj *so = kvk_obj_get(vk, sid, KVK_OBJ_SAMPLER);
            imm[i] = so ? (VkSampler)(uintptr_t)so->vk_handle : VK_NULL_HANDLE;
         }
      }
      VkDescriptorSetLayoutBinding *bs = NULL;
      VkDescriptorBindingFlags *bflags = NULL;
      bool has_bflags = false;
      if (r.binding_count) {
         bs = calloc(r.binding_count, sizeof(VkDescriptorSetLayoutBinding));
         bflags = calloc(r.binding_count, sizeof(VkDescriptorBindingFlags));
         if (!bs || !bflags) {
            free(bs);
            free(bflags);
            free(imm);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         }
         const uint8_t *bp = buf + sizeof(r);
         for (uint32_t i = 0; i < r.binding_count; i++) {
            struct kvk_dsl_binding kb;
            memcpy(&kb, bp + i * sizeof(kb), sizeof(kb));
            bs[i].binding = kb.binding;
            bs[i].descriptorType = (VkDescriptorType)kb.descriptor_type;
            bs[i].descriptorCount = kb.descriptor_count;
            bs[i].stageFlags = kb.stage_flags;
            if (kb.immutable_sampler_offset != 0xffffffffu &&
                kb.immutable_sampler_offset <= r.immutable_sampler_count &&
                kb.descriptor_count <= r.immutable_sampler_count - kb.immutable_sampler_offset)
               bs[i].pImmutableSamplers = &imm[kb.immutable_sampler_offset];
            bflags[i] = kb.binding_flags;
            if (kb.binding_flags != 0)
               has_bflags = true;
         }
      }
      VkDescriptorSetLayoutBindingFlagsCreateInfo bfci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
         .bindingCount = r.binding_count,
         .pBindingFlags = bflags,
      };
      VkDescriptorSetLayoutCreateInfo dslci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .pNext = has_bflags ? (void *)&bfci : NULL,
         .flags = r.flags,
         .bindingCount = r.binding_count,
         .pBindings = bs,
      };
      VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
      VkResult res = hdev->fn.CreateDescriptorSetLayout(hdev->dev, &dslci, NULL, &dsl);
      free(bs);
      free(bflags);
      free(imm);
      if (res == VK_SUCCESS)
         kvk_obj_insert(vk, r.dsl_id, KVK_OBJ_DESC_SET_LAYOUT, r.dev_id,
                        (uint64_t)(uintptr_t)dsl, 0, NULL);
      return res;
   }

   case KVK_OP_DESTROY_DESC_SET_LAYOUT: {
      if (size < sizeof(struct kvk_op_destroy_obj))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_destroy_obj r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *o = kvk_obj_get(vk, r.obj_id, KVK_OBJ_DESC_SET_LAYOUT);
      if (hdev && o) {
         if (o->vk_handle)
            hdev->fn.DestroyDescriptorSetLayout(hdev->dev,
                                                (VkDescriptorSetLayout)(uintptr_t)o->vk_handle, NULL);
         kvk_obj_clear(vk, r.obj_id);
      }
      return VK_SUCCESS;
   }

   case KVK_OP_CREATE_PIPELINE_LAYOUT: {
      if (size < sizeof(struct kvk_op_create_pipeline_layout))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_create_pipeline_layout r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      if (!hdev)
         return VK_ERROR_DEVICE_LOST;
      size_t sl_bytes = (size_t)r.set_layout_count * sizeof(uint32_t);
      size_t pc_bytes = (size_t)r.push_const_count * sizeof(struct kvk_push_const_range);
      if (sl_bytes + pc_bytes > size - sizeof(r))
         return VK_ERROR_INITIALIZATION_FAILED;

      VkDescriptorSetLayout *sls = NULL;
      if (r.set_layout_count) {
         sls = calloc(r.set_layout_count, sizeof(VkDescriptorSetLayout));
         if (!sls)
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         const uint8_t *p = buf + sizeof(r);
         for (uint32_t i = 0; i < r.set_layout_count; i++) {
            uint32_t id;
            memcpy(&id, p + i * 4, 4);
            struct kvk_host_obj *o = id ? kvk_obj_get(vk, id, KVK_OBJ_DESC_SET_LAYOUT) : NULL;
            sls[i] = o ? (VkDescriptorSetLayout)(uintptr_t)o->vk_handle : VK_NULL_HANDLE;
         }
      }
      VkPushConstantRange *pcs = NULL;
      if (r.push_const_count) {
         pcs = calloc(r.push_const_count, sizeof(VkPushConstantRange));
         if (!pcs) {
            free(sls);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         }
         const uint8_t *p = buf + sizeof(r) + sl_bytes;
         for (uint32_t i = 0; i < r.push_const_count; i++) {
            struct kvk_push_const_range kr;
            memcpy(&kr, p + i * sizeof(kr), sizeof(kr));
            pcs[i].stageFlags = kr.stage_flags;
            pcs[i].offset = kr.offset;
            pcs[i].size = kr.size;
         }
      }
      VkPipelineLayoutCreateInfo plci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .flags = r.flags,
         .setLayoutCount = r.set_layout_count,
         .pSetLayouts = sls,
         .pushConstantRangeCount = r.push_const_count,
         .pPushConstantRanges = pcs,
      };
      VkPipelineLayout pl = VK_NULL_HANDLE;
      VkResult res = hdev->fn.CreatePipelineLayout(hdev->dev, &plci, NULL, &pl);
      free(sls);
      free(pcs);
      if (res == VK_SUCCESS) {
         struct kvk_ref_handle *rh =
            kvk_ref_handle_new(hdev, KVK_OBJ_PIPELINE_LAYOUT, (uint64_t)(uintptr_t)pl);
         if (!rh || !kvk_obj_insert(vk, r.layout_id, KVK_OBJ_PIPELINE_LAYOUT, r.dev_id,
                                    (uint64_t)(uintptr_t)pl, 0, rh)) {
            if (rh)
               kvk_ref_handle_release(rh);
            else
               hdev->fn.DestroyPipelineLayout(hdev->dev, pl, NULL);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         }
      }
      return res;
   }

   case KVK_OP_DESTROY_PIPELINE_LAYOUT: {
      if (size < sizeof(struct kvk_op_destroy_obj))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_destroy_obj r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *o = kvk_obj_get(vk, r.obj_id, KVK_OBJ_PIPELINE_LAYOUT);
      if (hdev && o) {
         struct kvk_ref_handle *rh = o->extra;
         VkPipelineLayout pl = (VkPipelineLayout)(uintptr_t)o->vk_handle;
         kvk_obj_clear(vk, r.obj_id);
         if (rh)
            kvk_ref_handle_release(rh);
         else if (pl)
            hdev->fn.DestroyPipelineLayout(hdev->dev, pl, NULL);
      }
      return VK_SUCCESS;
   }

   case KVK_OP_CREATE_DESC_POOL: {
      if (size < sizeof(struct kvk_op_create_desc_pool))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_create_desc_pool r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      if (!hdev)
         return VK_ERROR_DEVICE_LOST;
      size_t pbytes = (size_t)r.pool_size_count * sizeof(struct kvk_desc_pool_size);
      if (pbytes > size - sizeof(r))
         return VK_ERROR_INITIALIZATION_FAILED;
      VkDescriptorPoolSize *ps = NULL;
      if (r.pool_size_count) {
         ps = calloc(r.pool_size_count, sizeof(VkDescriptorPoolSize));
         if (!ps)
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         const uint8_t *p = buf + sizeof(r);
         for (uint32_t i = 0; i < r.pool_size_count; i++) {
            struct kvk_desc_pool_size ks;
            memcpy(&ks, p + i * sizeof(ks), sizeof(ks));
            ps[i].type = (VkDescriptorType)ks.type;
            ps[i].descriptorCount = ks.count;
         }
      }
      VkDescriptorPoolCreateInfo dpci = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .flags = r.flags,
         .maxSets = r.max_sets,
         .poolSizeCount = r.pool_size_count,
         .pPoolSizes = ps,
      };
      VkDescriptorPool pool = VK_NULL_HANDLE;
      VkResult res = hdev->fn.CreateDescriptorPool(hdev->dev, &dpci, NULL, &pool);
      free(ps);
      if (res == VK_SUCCESS) {
         struct kvk_host_desc_pool *dp = calloc(1, sizeof(*dp));
         kvk_obj_insert(vk, r.pool_id, KVK_OBJ_DESC_POOL, r.dev_id,
                        (uint64_t)(uintptr_t)pool, 0, dp);
      }
      return res;
   }

   case KVK_OP_DESTROY_DESC_POOL: {
      if (size < sizeof(struct kvk_op_destroy_obj))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_destroy_obj r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *o = kvk_obj_get(vk, r.obj_id, KVK_OBJ_DESC_POOL);
      if (hdev && o) {
         struct kvk_host_desc_pool *dp = o->extra;
         if (dp) {
            kvk_desc_pool_clear_sets(vk, dp, r.obj_id);
            free(dp->set_ids);
            free(dp);
         }
         if (o->vk_handle)
            hdev->fn.DestroyDescriptorPool(hdev->dev, (VkDescriptorPool)(uintptr_t)o->vk_handle, NULL);
         kvk_obj_clear(vk, r.obj_id);
      }
      return VK_SUCCESS;
   }

   case KVK_OP_RESET_DESC_POOL: {
      if (size < sizeof(struct kvk_op_reset_desc_pool))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_reset_desc_pool r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *o = kvk_obj_get(vk, r.pool_id, KVK_OBJ_DESC_POOL);
      if (!hdev || !o)
         return VK_ERROR_INITIALIZATION_FAILED;
      kvk_desc_pool_clear_sets(vk, (struct kvk_host_desc_pool *)o->extra, r.pool_id);
      return hdev->fn.ResetDescriptorPool(hdev->dev, (VkDescriptorPool)(uintptr_t)o->vk_handle, r.flags);
   }

   case KVK_OP_ALLOC_DESC_SETS: {
      if (size < sizeof(struct kvk_op_alloc_desc_sets))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_alloc_desc_sets r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *po = kvk_obj_get(vk, r.pool_id, KVK_OBJ_DESC_POOL);
      if (!hdev || !po)
         return VK_ERROR_INITIALIZATION_FAILED;
      if (r.count == 0)
         return VK_SUCCESS;
      size_t per_set = r.has_var_counts ? 12u : 8u;
      if (r.count > (size - sizeof(r)) / per_set)
         return VK_ERROR_INITIALIZATION_FAILED;
      VkDescriptorSetLayout stack_sls[16];
      VkDescriptorSet stack_sets[16];
      uint32_t stack_vc[16];
      VkDescriptorSetLayout *sls =
         r.count <= 16 ? stack_sls : calloc(r.count, sizeof(VkDescriptorSetLayout));
      VkDescriptorSet *sets =
         r.count <= 16 ? stack_sets : calloc(r.count, sizeof(VkDescriptorSet));
      uint32_t *var_counts = NULL;
      if (r.has_var_counts)
         var_counts = r.count <= 16 ? stack_vc : calloc(r.count, sizeof(uint32_t));
      if (!sls || !sets || (r.has_var_counts && !var_counts)) {
         if (sls != stack_sls) free(sls);
         if (sets != stack_sets) free(sets);
         if (var_counts && var_counts != stack_vc) free(var_counts);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
      const uint8_t *lp = buf + sizeof(r);
      const uint8_t *ip = lp + (size_t)r.count * 4u;
      const uint8_t *vp = ip + (size_t)r.count * 4u;
      for (uint32_t i = 0; i < r.count; i++) {
         uint32_t lid;
         memcpy(&lid, lp + i * 4u, 4);
         struct kvk_host_obj *lo = kvk_obj_get(vk, lid, KVK_OBJ_DESC_SET_LAYOUT);
         if (!lo) {
            if (sls != stack_sls) free(sls);
            if (sets != stack_sets) free(sets);
            if (var_counts && var_counts != stack_vc) free(var_counts);
            return VK_ERROR_INITIALIZATION_FAILED;
         }
         sls[i] = (VkDescriptorSetLayout)(uintptr_t)lo->vk_handle;
         if (var_counts)
            memcpy(&var_counts[i], vp + i * 4u, 4);
      }
      VkDescriptorSetVariableDescriptorCountAllocateInfo vdcai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO,
         .descriptorSetCount = r.count,
         .pDescriptorCounts = var_counts,
      };
      VkDescriptorSetAllocateInfo dsai = {
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .pNext = var_counts ? (void *)&vdcai : NULL,
         .descriptorPool = (VkDescriptorPool)(uintptr_t)po->vk_handle,
         .descriptorSetCount = r.count,
         .pSetLayouts = sls,
      };
      VkResult res = hdev->fn.AllocateDescriptorSets(hdev->dev, &dsai, sets);
      if (res == VK_SUCCESS) {
         struct kvk_host_desc_pool *dp = po->extra;
         for (uint32_t i = 0; i < r.count; i++) {
            uint32_t sid;
            memcpy(&sid, ip + i * 4u, 4);
            kvk_obj_insert(vk, sid, KVK_OBJ_DESC_SET, r.dev_id,
                           (uint64_t)(uintptr_t)sets[i], r.pool_id, NULL);
            kvk_desc_pool_add_set(dp, sid);
         }
      }
      if (sls != stack_sls) free(sls);
      if (sets != stack_sets) free(sets);
      if (var_counts && var_counts != stack_vc) free(var_counts);
      return res;
   }

   case KVK_OP_FREE_DESC_SETS: {
      if (size < sizeof(struct kvk_op_free_desc_sets))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_free_desc_sets r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *po = kvk_obj_get(vk, r.pool_id, KVK_OBJ_DESC_POOL);
      if (!hdev || !po || r.count == 0)
         return VK_SUCCESS;
      if ((size_t)r.count * 4u > size - sizeof(r))
         return VK_ERROR_INITIALIZATION_FAILED;
      VkDescriptorSet stack_sets[16];
      VkDescriptorSet *sets =
         r.count <= 16 ? stack_sets : calloc(r.count, sizeof(VkDescriptorSet));
      if (!sets)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      uint32_t valid = 0;
      const uint8_t *ip = buf + sizeof(r);
      struct kvk_host_desc_pool *dp = po->extra;
      for (uint32_t i = 0; i < r.count; i++) {
         uint32_t sid;
         memcpy(&sid, ip + i * 4u, 4);
         struct kvk_host_obj *so = kvk_obj_get(vk, sid, KVK_OBJ_DESC_SET);
         if (so && so->vk_handle && so->aux == r.pool_id) {
            sets[valid++] = (VkDescriptorSet)(uintptr_t)so->vk_handle;
            kvk_desc_pool_remove_set(dp, sid);
            kvk_obj_clear(vk, sid);
         }
      }
      VkResult res = VK_SUCCESS;
      if (valid)
         res = hdev->fn.FreeDescriptorSets(hdev->dev,
                                           (VkDescriptorPool)(uintptr_t)po->vk_handle,
                                           valid, sets);
      if (sets != stack_sets) free(sets);
      return res;
   }

   case KVK_OP_UPDATE_DESC_SETS: {
      if (size < sizeof(struct kvk_op_update_desc_sets))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_update_desc_sets r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      if (!hdev)
         return VK_ERROR_DEVICE_LOST;

      /* Pass 1: validate bounds & count total image/buffer/texel infos */
      const uint8_t *p = buf + sizeof(r);
      const uint8_t *end = buf + size;
      size_t n_img = 0, n_buf = 0, n_tb = 0;
      for (uint32_t i = 0; i < r.write_count; i++) {
         if ((size_t)(end - p) < sizeof(struct kvk_write_desc_set))
            return VK_ERROR_INITIALIZATION_FAILED;
         struct kvk_write_desc_set w;
         memcpy(&w, p, sizeof(w));
         p += sizeof(w);
         size_t item_sz = 0;
         if (w.payload_kind == 0) {
            item_sz = sizeof(struct kvk_desc_img_info);
            n_img += w.descriptor_count;
         } else if (w.payload_kind == 1) {
            item_sz = sizeof(struct kvk_desc_buf_info);
            n_buf += w.descriptor_count;
         } else if (w.payload_kind == 2) {
            item_sz = sizeof(uint32_t);
            n_tb += w.descriptor_count;
         } else {
            return VK_ERROR_INITIALIZATION_FAILED;
         }
         if (w.descriptor_count > (size_t)(end - p) / item_sz)
            return VK_ERROR_INITIALIZATION_FAILED;
         p += (size_t)w.descriptor_count * item_sz;
      }
      if ((size_t)r.copy_count * sizeof(struct kvk_copy_desc_set) > (size_t)(end - p))
         return VK_ERROR_INITIALIZATION_FAILED;

      VkWriteDescriptorSet stack_w[32];
      VkCopyDescriptorSet stack_c[16];
      VkDescriptorImageInfo stack_img[32];
      VkDescriptorBufferInfo stack_buf[32];
      VkBufferView stack_tb[16];

      VkWriteDescriptorSet *writes =
         !r.write_count ? NULL :
         (r.write_count <= 32 ? stack_w : calloc(r.write_count, sizeof(*writes)));
      VkCopyDescriptorSet *copies =
         !r.copy_count ? NULL :
         (r.copy_count <= 16 ? stack_c : calloc(r.copy_count, sizeof(*copies)));
      VkDescriptorImageInfo *imgs =
         !n_img ? NULL :
         (n_img <= 32 ? stack_img : calloc(n_img, sizeof(*imgs)));
      VkDescriptorBufferInfo *bufs =
         !n_buf ? NULL :
         (n_buf <= 32 ? stack_buf : calloc(n_buf, sizeof(*bufs)));
      VkBufferView *tbs =
         !n_tb ? NULL :
         (n_tb <= 16 ? stack_tb : calloc(n_tb, sizeof(*tbs)));
      if ((r.write_count && !writes) || (r.copy_count && !copies) ||
          (n_img && !imgs) || (n_buf && !bufs) || (n_tb && !tbs)) {
         if (writes && writes != stack_w) free(writes);
         if (copies && copies != stack_c) free(copies);
         if (imgs && imgs != stack_img) free(imgs);
         if (bufs && bufs != stack_buf) free(bufs);
         if (tbs && tbs != stack_tb) free(tbs);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }

      /* Pass 2: fill Vulkan structs */
      p = buf + sizeof(r);
      size_t ii = 0, bi = 0, ti = 0;
      uint32_t valid_writes = 0;
      for (uint32_t i = 0; i < r.write_count; i++) {
         struct kvk_write_desc_set w;
         memcpy(&w, p, sizeof(w));
         p += sizeof(w);
         struct kvk_host_obj *dso = kvk_obj_get(vk, w.dst_set, KVK_OBJ_DESC_SET);
         VkWriteDescriptorSet *dst = &writes[valid_writes];
         dst->sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
         dst->pNext = NULL;
         dst->dstSet = dso ? (VkDescriptorSet)(uintptr_t)dso->vk_handle : VK_NULL_HANDLE;
         dst->dstBinding = w.dst_binding;
         dst->dstArrayElement = w.dst_array_element;
         dst->descriptorCount = w.descriptor_count;
         dst->descriptorType = (VkDescriptorType)w.descriptor_type;
         dst->pImageInfo = NULL;
         dst->pBufferInfo = NULL;
         dst->pTexelBufferView = NULL;

         if (w.payload_kind == 0) {
            dst->pImageInfo = &imgs[ii];
            for (uint32_t k = 0; k < w.descriptor_count; k++) {
               struct kvk_desc_img_info ki;
               memcpy(&ki, p, sizeof(ki));
               p += sizeof(ki);
               struct kvk_host_obj *so =
                  ki.sampler_id ? kvk_obj_get(vk, ki.sampler_id, KVK_OBJ_SAMPLER) : NULL;
               struct kvk_host_obj *vo =
                  ki.image_view_id ? kvk_obj_get(vk, ki.image_view_id, KVK_OBJ_IMAGE_VIEW) : NULL;
               imgs[ii].sampler = so ? (VkSampler)(uintptr_t)so->vk_handle : VK_NULL_HANDLE;
               imgs[ii].imageView = vo ? (VkImageView)(uintptr_t)vo->vk_handle : VK_NULL_HANDLE;
               imgs[ii].imageLayout = (VkImageLayout)ki.image_layout;
               ii++;
            }
         } else if (w.payload_kind == 1) {
            dst->pBufferInfo = &bufs[bi];
            for (uint32_t k = 0; k < w.descriptor_count; k++) {
               struct kvk_desc_buf_info kb;
               memcpy(&kb, p, sizeof(kb));
               p += sizeof(kb);
               struct kvk_host_obj *bo =
                  kb.buffer_id ? kvk_obj_get(vk, kb.buffer_id, KVK_OBJ_BUFFER) : NULL;
               bufs[bi].buffer = bo ? (VkBuffer)(uintptr_t)bo->vk_handle : VK_NULL_HANDLE;
               bufs[bi].offset = kosm_u64_get(kb.offset);
               bufs[bi].range = kosm_u64_get(kb.range);
               bi++;
            }
         } else {
            dst->pTexelBufferView = &tbs[ti];
            for (uint32_t k = 0; k < w.descriptor_count; k++) {
               uint32_t bvid;
               memcpy(&bvid, p, 4);
               p += 4;
               struct kvk_host_obj *bvo =
                  bvid ? kvk_obj_get(vk, bvid, KVK_OBJ_BUFFER_VIEW) : NULL;
               tbs[ti++] = bvo ? (VkBufferView)(uintptr_t)bvo->vk_handle : VK_NULL_HANDLE;
            }
         }
         if (dso)
            valid_writes++;
      }

      uint32_t valid_copies = 0;
      for (uint32_t i = 0; i < r.copy_count; i++) {
         struct kvk_copy_desc_set kc;
         memcpy(&kc, p, sizeof(kc));
         p += sizeof(kc);
         struct kvk_host_obj *sso = kvk_obj_get(vk, kc.src_set, KVK_OBJ_DESC_SET);
         struct kvk_host_obj *dso = kvk_obj_get(vk, kc.dst_set, KVK_OBJ_DESC_SET);
         if (sso && dso) {
            VkCopyDescriptorSet *c = &copies[valid_copies++];
            c->sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET;
            c->pNext = NULL;
            c->srcSet = (VkDescriptorSet)(uintptr_t)sso->vk_handle;
            c->srcBinding = kc.src_binding;
            c->srcArrayElement = kc.src_array_element;
            c->dstSet = (VkDescriptorSet)(uintptr_t)dso->vk_handle;
            c->dstBinding = kc.dst_binding;
            c->dstArrayElement = kc.dst_array_element;
            c->descriptorCount = kc.descriptor_count;
         }
      }

      if (valid_writes || valid_copies)
         hdev->fn.UpdateDescriptorSets(hdev->dev, valid_writes, writes, valid_copies, copies);

      if (writes && writes != stack_w) free(writes);
      if (copies && copies != stack_c) free(copies);
      if (imgs && imgs != stack_img) free(imgs);
      if (bufs && bufs != stack_buf) free(bufs);
      if (tbs && tbs != stack_tb) free(tbs);
      return VK_SUCCESS;
   }

   case KVK_OP_CREATE_DESC_TEMPLATE: {
      if (size < sizeof(struct kvk_op_create_desc_template))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_create_desc_template r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      if (!hdev || r.tmpl_id == KVK_ID_NONE || r.tmpl_id > KVK_ID_MAX)
         return VK_ERROR_INITIALIZATION_FAILED;
      size_t ebytes = (size_t)r.entry_count * sizeof(struct kvk_desc_template_entry);
      if (ebytes > size - sizeof(r))
         return VK_ERROR_INITIALIZATION_FAILED;

      struct kvk_host_desc_template *tmpl =
         calloc(1, sizeof(*tmpl) + ebytes);
      if (!tmpl)
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      tmpl->entry_count = r.entry_count;
      tmpl->bind_point = hdr.flags;

      const uint8_t *ep = buf + sizeof(r);
      size_t total_payload = 0;
      uint64_t n_img = 0, n_buf = 0, n_tb = 0;
      for (uint32_t i = 0; i < r.entry_count; i++) {
         struct kvk_desc_template_entry e;
         memcpy(&e, ep + i * sizeof(e), sizeof(e));
         tmpl->entries[i] = e;
         size_t item_sz = 0;
         if (e.payload_kind == 0) {
            item_sz = sizeof(struct kvk_desc_img_info);
            n_img += e.descriptor_count;
         } else if (e.payload_kind == 1) {
            item_sz = sizeof(struct kvk_desc_buf_info);
            n_buf += e.descriptor_count;
         } else if (e.payload_kind == 2) {
            item_sz = sizeof(uint32_t);
            n_tb += e.descriptor_count;
         } else {
            free(tmpl);
            return VK_ERROR_INITIALIZATION_FAILED;
         }
         if (n_img > UINT32_MAX || n_buf > UINT32_MAX || n_tb > UINT32_MAX ||
             (size_t)e.descriptor_count > (SIZE_MAX - total_payload) / item_sz) {
            free(tmpl);
            return VK_ERROR_INITIALIZATION_FAILED;
         }
         total_payload += (size_t)e.descriptor_count * item_sz;
      }
      tmpl->total_img = (uint32_t)n_img;
      tmpl->total_buf = (uint32_t)n_buf;
      tmpl->total_tb = (uint32_t)n_tb;
      tmpl->payload_bytes = total_payload;

      if (!kvk_obj_insert(vk, r.tmpl_id, KVK_OBJ_DESC_TEMPLATE, r.dev_id,
                          0, r.dsl_id, tmpl)) {
         free(tmpl);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
      return VK_SUCCESS;
   }

   case KVK_OP_DESTROY_DESC_TEMPLATE: {
      if (size < sizeof(struct kvk_op_destroy_obj))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_destroy_obj r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_obj *o = kvk_obj_get(vk, r.obj_id, KVK_OBJ_DESC_TEMPLATE);
      if (o) {
         free(o->extra);
         kvk_obj_clear(vk, r.obj_id);
      }
      return VK_SUCCESS;
   }

   case KVK_OP_UPDATE_DESC_TEMPLATE: {
      if (size < sizeof(struct kvk_op_update_desc_template))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_update_desc_template r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *dso = kvk_obj_get(vk, r.dst_set, KVK_OBJ_DESC_SET);
      struct kvk_host_obj *to = kvk_obj_get(vk, r.tmpl_id, KVK_OBJ_DESC_TEMPLATE);
      if (!hdev || !dso || !to || !to->extra)
         return VK_ERROR_INITIALIZATION_FAILED;
      const struct kvk_host_desc_template *tmpl = to->extra;
      if (tmpl->payload_bytes > size - sizeof(r))
         return VK_ERROR_INITIALIZATION_FAILED;
      if (tmpl->entry_count == 0)
         return VK_SUCCESS;

      VkWriteDescriptorSet stack_w[32];
      VkDescriptorImageInfo stack_img[32];
      VkDescriptorBufferInfo stack_buf[32];
      VkBufferView stack_tb[16];

      VkWriteDescriptorSet *writes =
         tmpl->entry_count <= 32 ? stack_w : calloc(tmpl->entry_count, sizeof(*writes));
      VkDescriptorImageInfo *imgs =
         tmpl->total_img <= 32 ? stack_img : calloc(tmpl->total_img, sizeof(*imgs));
      VkDescriptorBufferInfo *bufs =
         tmpl->total_buf <= 32 ? stack_buf : calloc(tmpl->total_buf, sizeof(*bufs));
      VkBufferView *tbs =
         tmpl->total_tb <= 16 ? stack_tb : calloc(tmpl->total_tb, sizeof(*tbs));

      if (!writes || (tmpl->total_img && !imgs) ||
          (tmpl->total_buf && !bufs) || (tmpl->total_tb && !tbs)) {
         if (writes != stack_w) free(writes);
         if (imgs != stack_img) free(imgs);
         if (bufs != stack_buf) free(bufs);
         if (tbs != stack_tb) free(tbs);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }

      const uint8_t *p = buf + sizeof(r);
      uint32_t ii = 0, bi = 0, ti = 0;
      VkDescriptorSet dst_set = (VkDescriptorSet)(uintptr_t)dso->vk_handle;
      for (uint32_t i = 0; i < tmpl->entry_count; i++) {
         const struct kvk_desc_template_entry *e = &tmpl->entries[i];
         VkWriteDescriptorSet *w = &writes[i];
         memset(w, 0, sizeof(*w));
         w->sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
         w->dstSet = dst_set;
         w->dstBinding = e->dst_binding;
         w->dstArrayElement = e->dst_array_element;
         w->descriptorCount = e->descriptor_count;
         w->descriptorType = (VkDescriptorType)e->descriptor_type;

         if (e->payload_kind == 0) {
            w->pImageInfo = &imgs[ii];
            for (uint32_t k = 0; k < e->descriptor_count; k++) {
               struct kvk_desc_img_info ki;
               memcpy(&ki, p, sizeof(ki));
               p += sizeof(ki);
               struct kvk_host_obj *so =
                  ki.sampler_id ? kvk_obj_get(vk, ki.sampler_id, KVK_OBJ_SAMPLER) : NULL;
               struct kvk_host_obj *vo =
                  ki.image_view_id ? kvk_obj_get(vk, ki.image_view_id, KVK_OBJ_IMAGE_VIEW) : NULL;
               imgs[ii].sampler = so ? (VkSampler)(uintptr_t)so->vk_handle : VK_NULL_HANDLE;
               imgs[ii].imageView = vo ? (VkImageView)(uintptr_t)vo->vk_handle : VK_NULL_HANDLE;
               imgs[ii].imageLayout = (VkImageLayout)ki.image_layout;
               ii++;
            }
         } else if (e->payload_kind == 1) {
            w->pBufferInfo = &bufs[bi];
            for (uint32_t k = 0; k < e->descriptor_count; k++) {
               struct kvk_desc_buf_info kb;
               memcpy(&kb, p, sizeof(kb));
               p += sizeof(kb);
               struct kvk_host_obj *bo =
                  kb.buffer_id ? kvk_obj_get(vk, kb.buffer_id, KVK_OBJ_BUFFER) : NULL;
               bufs[bi].buffer = bo ? (VkBuffer)(uintptr_t)bo->vk_handle : VK_NULL_HANDLE;
               bufs[bi].offset = kosm_u64_get(kb.offset);
               bufs[bi].range = kosm_u64_get(kb.range);
               bi++;
            }
         } else {
            w->pTexelBufferView = &tbs[ti];
            for (uint32_t k = 0; k < e->descriptor_count; k++) {
               uint32_t bvid;
               memcpy(&bvid, p, 4);
               p += 4;
               struct kvk_host_obj *bvo =
                  bvid ? kvk_obj_get(vk, bvid, KVK_OBJ_BUFFER_VIEW) : NULL;
               tbs[ti++] = bvo ? (VkBufferView)(uintptr_t)bvo->vk_handle : VK_NULL_HANDLE;
            }
         }
      }

      hdev->fn.UpdateDescriptorSets(hdev->dev, tmpl->entry_count, writes, 0, NULL);

      if (writes != stack_w) free(writes);
      if (imgs != stack_img) free(imgs);
      if (bufs != stack_buf) free(bufs);
      if (tbs != stack_tb) free(tbs);
      return VK_SUCCESS;
   }

   case KVK_OP_CREATE_RENDER_PASS: {
      if (size < sizeof(struct kvk_op_create_render_pass))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_create_render_pass r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      if (!hdev)
         return VK_ERROR_DEVICE_LOST;

      const uint8_t *p = buf + sizeof(r);
      const uint8_t *end = buf + size;
      size_t att_bytes = (size_t)r.attachment_count * sizeof(struct kvk_att_desc);
      if (att_bytes > (size_t)(end - p))
         return VK_ERROR_INITIALIZATION_FAILED;
      const uint8_t *att_ptr = p;
      p += att_bytes;

      /* Pass 1 over subpasses: count total VkAttachmentReference and preserve uint32s */
      const uint8_t *sub_start = p;
      size_t total_refs = 0, total_pres = 0;
      for (uint32_t s = 0; s < r.subpass_count; s++) {
         if ((size_t)(end - p) < sizeof(struct kvk_subpass_desc))
            return VK_ERROR_INITIALIZATION_FAILED;
         struct kvk_subpass_desc sd;
         memcpy(&sd, p, sizeof(sd));
         p += sizeof(sd);
         size_t nrefs = (size_t)sd.input_count + sd.color_count +
                        (sd.has_resolve ? sd.color_count : 0u) +
                        (sd.has_depth_stencil ? 1u : 0u);
         size_t sbytes = nrefs * sizeof(struct kvk_att_ref) +
                         (size_t)sd.preserve_count * sizeof(uint32_t);
         if (sbytes > (size_t)(end - p))
            return VK_ERROR_INITIALIZATION_FAILED;
         total_refs += nrefs;
         total_pres += sd.preserve_count;
         p += sbytes;
      }
      size_t dep_bytes = (size_t)r.dependency_count * sizeof(struct kvk_subpass_dep);
      if (dep_bytes > (size_t)(end - p))
         return VK_ERROR_INITIALIZATION_FAILED;
      const uint8_t *dep_ptr = p;

      VkAttachmentDescription *atts =
         r.attachment_count ? calloc(r.attachment_count, sizeof(*atts)) : NULL;
      VkSubpassDescription *subs =
         r.subpass_count ? calloc(r.subpass_count, sizeof(*subs)) : NULL;
      VkAttachmentReference *refs = total_refs ? calloc(total_refs, sizeof(*refs)) : NULL;
      uint32_t *pres = total_pres ? calloc(total_pres, sizeof(*pres)) : NULL;
      VkSubpassDependency *deps =
         r.dependency_count ? calloc(r.dependency_count, sizeof(*deps)) : NULL;
      if ((r.attachment_count && !atts) || (r.subpass_count && !subs) ||
          (total_refs && !refs) || (total_pres && !pres) || (r.dependency_count && !deps)) {
         free(atts);
         free(subs);
         free(refs);
         free(pres);
         free(deps);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }

      for (uint32_t i = 0; i < r.attachment_count; i++) {
         struct kvk_att_desc ka;
         memcpy(&ka, att_ptr + i * sizeof(ka), sizeof(ka));
         atts[i].flags = ka.flags;
         atts[i].format = (VkFormat)ka.format;
         atts[i].samples = (VkSampleCountFlagBits)ka.samples;
         atts[i].loadOp = (VkAttachmentLoadOp)ka.load_op;
         atts[i].storeOp = (VkAttachmentStoreOp)ka.store_op;
         atts[i].stencilLoadOp = (VkAttachmentLoadOp)ka.stencil_load_op;
         atts[i].stencilStoreOp = (VkAttachmentStoreOp)ka.stencil_store_op;
         atts[i].initialLayout = (VkImageLayout)ka.initial_layout;
         atts[i].finalLayout = (VkImageLayout)ka.final_layout;
      }

      p = sub_start;
      size_t ri = 0, pi = 0;
      for (uint32_t s = 0; s < r.subpass_count; s++) {
         struct kvk_subpass_desc sd;
         memcpy(&sd, p, sizeof(sd));
         p += sizeof(sd);
         subs[s].flags = sd.flags;
         subs[s].pipelineBindPoint = (VkPipelineBindPoint)sd.pipeline_bind_point;

         if (sd.input_count) {
            subs[s].inputAttachmentCount = sd.input_count;
            subs[s].pInputAttachments = &refs[ri];
            for (uint32_t k = 0; k < sd.input_count; k++) {
               struct kvk_att_ref ar;
               memcpy(&ar, p, sizeof(ar));
               p += sizeof(ar);
               refs[ri].attachment = ar.attachment;
               refs[ri].layout = (VkImageLayout)ar.layout;
               ri++;
            }
         }
         if (sd.color_count) {
            subs[s].colorAttachmentCount = sd.color_count;
            subs[s].pColorAttachments = &refs[ri];
            for (uint32_t k = 0; k < sd.color_count; k++) {
               struct kvk_att_ref ar;
               memcpy(&ar, p, sizeof(ar));
               p += sizeof(ar);
               refs[ri].attachment = ar.attachment;
               refs[ri].layout = (VkImageLayout)ar.layout;
               ri++;
            }
         }
         if (sd.has_resolve && sd.color_count) {
            subs[s].pResolveAttachments = &refs[ri];
            for (uint32_t k = 0; k < sd.color_count; k++) {
               struct kvk_att_ref ar;
               memcpy(&ar, p, sizeof(ar));
               p += sizeof(ar);
               refs[ri].attachment = ar.attachment;
               refs[ri].layout = (VkImageLayout)ar.layout;
               ri++;
            }
         }
         if (sd.has_depth_stencil) {
            subs[s].pDepthStencilAttachment = &refs[ri];
            struct kvk_att_ref ar;
            memcpy(&ar, p, sizeof(ar));
            p += sizeof(ar);
            refs[ri].attachment = ar.attachment;
            refs[ri].layout = (VkImageLayout)ar.layout;
            ri++;
         }
         if (sd.preserve_count) {
            subs[s].preserveAttachmentCount = sd.preserve_count;
            subs[s].pPreserveAttachments = &pres[pi];
            memcpy(&pres[pi], p, (size_t)sd.preserve_count * sizeof(uint32_t));
            p += (size_t)sd.preserve_count * sizeof(uint32_t);
            pi += sd.preserve_count;
         }
      }

      for (uint32_t i = 0; i < r.dependency_count; i++) {
         struct kvk_subpass_dep kd;
         memcpy(&kd, dep_ptr + i * sizeof(kd), sizeof(kd));
         deps[i].srcSubpass = kd.src_subpass;
         deps[i].dstSubpass = kd.dst_subpass;
         deps[i].srcStageMask = kd.src_stage_mask;
         deps[i].dstStageMask = kd.dst_stage_mask;
         deps[i].srcAccessMask = kd.src_access_mask;
         deps[i].dstAccessMask = kd.dst_access_mask;
         deps[i].dependencyFlags = kd.dependency_flags;
      }

      VkRenderPassCreateInfo rpci = {
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
         .flags = r.flags,
         .attachmentCount = r.attachment_count,
         .pAttachments = atts,
         .subpassCount = r.subpass_count,
         .pSubpasses = subs,
         .dependencyCount = r.dependency_count,
         .pDependencies = deps,
      };
      VkRenderPass rp = VK_NULL_HANDLE;
      VkResult res = hdev->fn.CreateRenderPass(hdev->dev, &rpci, NULL, &rp);
      free(atts);
      free(subs);
      free(refs);
      free(pres);
      free(deps);
      if (res == VK_SUCCESS) {
         struct kvk_ref_handle *rh =
            kvk_ref_handle_new(hdev, KVK_OBJ_RENDER_PASS, (uint64_t)(uintptr_t)rp);
         if (!rh || !kvk_obj_insert(vk, r.rp_id, KVK_OBJ_RENDER_PASS, r.dev_id,
                                    (uint64_t)(uintptr_t)rp, 0, rh)) {
            if (rh)
               kvk_ref_handle_release(rh);
            else
               hdev->fn.DestroyRenderPass(hdev->dev, rp, NULL);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         }
      }
      return res;
   }

   case KVK_OP_DESTROY_RENDER_PASS: {
      if (size < sizeof(struct kvk_op_destroy_obj))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_destroy_obj r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *o = kvk_obj_get(vk, r.obj_id, KVK_OBJ_RENDER_PASS);
      if (hdev && o) {
         struct kvk_ref_handle *rh = o->extra;
         VkRenderPass rp = (VkRenderPass)(uintptr_t)o->vk_handle;
         kvk_obj_clear(vk, r.obj_id);
         if (rh)
            kvk_ref_handle_release(rh);
         else if (rp)
            hdev->fn.DestroyRenderPass(hdev->dev, rp, NULL);
      }
      return VK_SUCCESS;
   }

   case KVK_OP_CREATE_RENDER_PASS2: {
      if (size < sizeof(struct kvk_op_create_render_pass2))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_create_render_pass2 r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      if (!hdev || !hdev->fn.CreateRenderPass2)
         return VK_ERROR_DEVICE_LOST;

      const uint8_t *p = buf + sizeof(r);
      const uint8_t *end = buf + size;
      if ((size_t)r.attachment_count * sizeof(struct kvk_att_desc2) > (size_t)(end - p))
         return VK_ERROR_INITIALIZATION_FAILED;
      const uint8_t *atts_ptr = p;
      p += (size_t)r.attachment_count * sizeof(struct kvk_att_desc2);

      /* Pass 1: validate subpasses & count total refs/preserves */
      const uint8_t *sp_start = p;
      size_t total_refs = 0, total_pres = 0;
      for (uint32_t i = 0; i < r.subpass_count; i++) {
         if ((size_t)(end - p) < sizeof(struct kvk_subpass_desc2))
            return VK_ERROR_INITIALIZATION_FAILED;
         struct kvk_subpass_desc2 sd;
         memcpy(&sd, p, sizeof(sd));
         p += sizeof(sd);
         size_t nrefs = (size_t)sd.input_count + (size_t)sd.color_count +
                        (sd.has_resolve ? (size_t)sd.color_count : 0u) +
                        (sd.has_depth_stencil ? 1u : 0u) +
                        (sd.has_ds_resolve ? 1u : 0u);
         size_t need = nrefs * sizeof(struct kvk_att_ref2) + (size_t)sd.preserve_count * 4u;
         if (need > (size_t)(end - p))
            return VK_ERROR_INITIALIZATION_FAILED;
         total_refs += nrefs;
         total_pres += sd.preserve_count;
         p += need;
      }
      if ((size_t)r.dependency_count * sizeof(struct kvk_subpass_dep2) > (size_t)(end - p))
         return VK_ERROR_INITIALIZATION_FAILED;
      const uint8_t *deps_ptr = p;
      p += (size_t)r.dependency_count * sizeof(struct kvk_subpass_dep2);
      if ((size_t)r.correlated_view_mask_count * 4u > (size_t)(end - p))
         return VK_ERROR_INITIALIZATION_FAILED;
      const uint8_t *cvm_ptr = p;

      VkAttachmentDescription2 *atts =
         r.attachment_count ? calloc(r.attachment_count, sizeof(*atts)) : NULL;
      VkAttachmentDescriptionStencilLayout *att_sls =
         r.attachment_count ? calloc(r.attachment_count, sizeof(*att_sls)) : NULL;
      VkSubpassDescription2 *sps =
         r.subpass_count ? calloc(r.subpass_count, sizeof(*sps)) : NULL;
      VkSubpassDescriptionDepthStencilResolve *ds_res =
         r.subpass_count ? calloc(r.subpass_count, sizeof(*ds_res)) : NULL;
      VkAttachmentReference2 *refs =
         total_refs ? calloc(total_refs, sizeof(*refs)) : NULL;
      VkAttachmentReferenceStencilLayout *ref_sls =
         total_refs ? calloc(total_refs, sizeof(*ref_sls)) : NULL;
      uint32_t *pres = total_pres ? calloc(total_pres, sizeof(*pres)) : NULL;
      VkSubpassDependency2 *deps =
         r.dependency_count ? calloc(r.dependency_count, sizeof(*deps)) : NULL;
      VkMemoryBarrier2 *dep_mbs =
         r.dependency_count ? calloc(r.dependency_count, sizeof(*dep_mbs)) : NULL;
      uint32_t *cvms =
         r.correlated_view_mask_count ? calloc(r.correlated_view_mask_count, sizeof(*cvms)) : NULL;

      if ((r.attachment_count && (!atts || !att_sls)) ||
          (r.subpass_count && (!sps || !ds_res)) ||
          (total_refs && (!refs || !ref_sls)) ||
          (total_pres && !pres) ||
          (r.dependency_count && (!deps || !dep_mbs)) ||
          (r.correlated_view_mask_count && !cvms)) {
         free(atts); free(att_sls); free(sps); free(ds_res);
         free(refs); free(ref_sls); free(pres); free(deps); free(dep_mbs); free(cvms);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }

      for (uint32_t i = 0; i < r.attachment_count; i++) {
         struct kvk_att_desc2 a;
         memcpy(&a, atts_ptr + i * sizeof(a), sizeof(a));
         atts[i].sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_2;
         atts[i].flags = a.flags;
         atts[i].format = (VkFormat)a.format;
         atts[i].samples = (VkSampleCountFlagBits)a.samples;
         atts[i].loadOp = (VkAttachmentLoadOp)a.load_op;
         atts[i].storeOp = (VkAttachmentStoreOp)a.store_op;
         atts[i].stencilLoadOp = (VkAttachmentLoadOp)a.stencil_load_op;
         atts[i].stencilStoreOp = (VkAttachmentStoreOp)a.stencil_store_op;
         atts[i].initialLayout = (VkImageLayout)a.initial_layout;
         atts[i].finalLayout = (VkImageLayout)a.final_layout;
         if (a.has_stencil_layout) {
            att_sls[i].sType = VK_STRUCTURE_TYPE_ATTACHMENT_DESCRIPTION_STENCIL_LAYOUT;
            att_sls[i].stencilInitialLayout = (VkImageLayout)a.stencil_initial_layout;
            att_sls[i].stencilFinalLayout = (VkImageLayout)a.stencil_final_layout;
            atts[i].pNext = &att_sls[i];
         }
      }

      p = sp_start;
      size_t ri = 0, pi = 0;
      for (uint32_t i = 0; i < r.subpass_count; i++) {
         struct kvk_subpass_desc2 sd;
         memcpy(&sd, p, sizeof(sd));
         p += sizeof(sd);
         sps[i].sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_2;
         sps[i].flags = sd.flags;
         sps[i].pipelineBindPoint = (VkPipelineBindPoint)sd.pipeline_bind_point;
         sps[i].viewMask = sd.view_mask;

#define KVK_UNPACK_REF2(dst_ptr, cnt) do { \
            if ((cnt) > 0) { \
               (dst_ptr) = &refs[ri]; \
               for (uint32_t _k = 0; _k < (cnt); _k++) { \
                  struct kvk_att_ref2 _kr; \
                  memcpy(&_kr, p, sizeof(_kr)); \
                  p += sizeof(_kr); \
                  refs[ri].sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_2; \
                  refs[ri].attachment = _kr.attachment; \
                  refs[ri].layout = (VkImageLayout)_kr.layout; \
                  refs[ri].aspectMask = _kr.aspect_mask; \
                  if (_kr.has_stencil_layout) { \
                     ref_sls[ri].sType = VK_STRUCTURE_TYPE_ATTACHMENT_REFERENCE_STENCIL_LAYOUT; \
                     ref_sls[ri].stencilLayout = (VkImageLayout)_kr.stencil_layout; \
                     refs[ri].pNext = &ref_sls[ri]; \
                  } \
                  ri++; \
               } \
            } \
         } while (0)

         sps[i].inputAttachmentCount = sd.input_count;
         KVK_UNPACK_REF2(sps[i].pInputAttachments, sd.input_count);
         sps[i].colorAttachmentCount = sd.color_count;
         KVK_UNPACK_REF2(sps[i].pColorAttachments, sd.color_count);
         if (sd.has_resolve)
            KVK_UNPACK_REF2(sps[i].pResolveAttachments, sd.color_count);
         if (sd.has_depth_stencil)
            KVK_UNPACK_REF2(sps[i].pDepthStencilAttachment, 1u);
         if (sd.has_ds_resolve) {
            const VkAttachmentReference2 *dsr_ref = NULL;
            KVK_UNPACK_REF2(dsr_ref, 1u);
            ds_res[i].sType = VK_STRUCTURE_TYPE_SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE;
            ds_res[i].depthResolveMode = (VkResolveModeFlagBits)sd.depth_resolve_mode;
            ds_res[i].stencilResolveMode = (VkResolveModeFlagBits)sd.stencil_resolve_mode;
            ds_res[i].pDepthStencilResolveAttachment = dsr_ref;
            sps[i].pNext = &ds_res[i];
         }
#undef KVK_UNPACK_REF2
         if (sd.preserve_count) {
            sps[i].preserveAttachmentCount = sd.preserve_count;
            sps[i].pPreserveAttachments = &pres[pi];
            memcpy(&pres[pi], p, (size_t)sd.preserve_count * 4u);
            p += (size_t)sd.preserve_count * 4u;
            pi += sd.preserve_count;
         }
      }

      for (uint32_t i = 0; i < r.dependency_count; i++) {
         struct kvk_subpass_dep2 d;
         memcpy(&d, deps_ptr + i * sizeof(d), sizeof(d));
         deps[i].sType = VK_STRUCTURE_TYPE_SUBPASS_DEPENDENCY_2;
         deps[i].srcSubpass = d.src_subpass;
         deps[i].dstSubpass = d.dst_subpass;
         deps[i].srcStageMask = d.src_stage_mask;
         deps[i].dstStageMask = d.dst_stage_mask;
         deps[i].srcAccessMask = d.src_access_mask;
         deps[i].dstAccessMask = d.dst_access_mask;
         deps[i].dependencyFlags = d.dependency_flags;
         deps[i].viewOffset = d.view_offset;
         if (d.has_mem_barrier2) {
            dep_mbs[i].sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
            dep_mbs[i].srcStageMask = kosm_u64_get(d.src_stage2);
            dep_mbs[i].srcAccessMask = kosm_u64_get(d.src_access2);
            dep_mbs[i].dstStageMask = kosm_u64_get(d.dst_stage2);
            dep_mbs[i].dstAccessMask = kosm_u64_get(d.dst_access2);
            deps[i].pNext = &dep_mbs[i];
         }
      }
      if (r.correlated_view_mask_count)
         memcpy(cvms, cvm_ptr, (size_t)r.correlated_view_mask_count * 4u);

      VkRenderPassCreateInfo2 rpci2 = {
         .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO_2,
         .flags = r.flags,
         .attachmentCount = r.attachment_count,
         .pAttachments = atts,
         .subpassCount = r.subpass_count,
         .pSubpasses = sps,
         .dependencyCount = r.dependency_count,
         .pDependencies = deps,
         .correlatedViewMaskCount = r.correlated_view_mask_count,
         .pCorrelatedViewMasks = cvms,
      };
      VkRenderPass rp = VK_NULL_HANDLE;
      VkResult res = hdev->fn.CreateRenderPass2(hdev->dev, &rpci2, NULL, &rp);
      free(atts); free(att_sls); free(sps); free(ds_res);
      free(refs); free(ref_sls); free(pres); free(deps); free(dep_mbs); free(cvms);
      if (res == VK_SUCCESS) {
         struct kvk_ref_handle *rh =
            kvk_ref_handle_new(hdev, KVK_OBJ_RENDER_PASS, (uint64_t)(uintptr_t)rp);
         if (!rh || !kvk_obj_insert(vk, r.rp_id, KVK_OBJ_RENDER_PASS, r.dev_id,
                                    (uint64_t)(uintptr_t)rp, 0, rh)) {
            if (rh)
               kvk_ref_handle_release(rh);
            else
               hdev->fn.DestroyRenderPass(hdev->dev, rp, NULL);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         }
      }
      return res;
   }

   case KVK_OP_CREATE_FRAMEBUFFER: {
      if (size < sizeof(struct kvk_op_create_framebuffer))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_create_framebuffer r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *rpo = kvk_obj_get(vk, r.rp_id, KVK_OBJ_RENDER_PASS);
      if (!hdev || !rpo)
         return VK_ERROR_INITIALIZATION_FAILED;

      const bool imageless = (r.flags & VK_FRAMEBUFFER_CREATE_IMAGELESS_BIT) != 0;
      VkFramebuffer fb = VK_NULL_HANDLE;
      VkResult res;

      if (imageless) {
         const uint8_t *p = buf + sizeof(r);
         const uint8_t *end = buf + size;
         size_t total_fmts = 0;
         const uint8_t *scan = p;
         for (uint32_t i = 0; i < r.attachment_count; i++) {
            if ((size_t)(end - scan) < sizeof(struct kvk_fb_att_img_info))
               return VK_ERROR_INITIALIZATION_FAILED;
            struct kvk_fb_att_img_info ai;
            memcpy(&ai, scan, sizeof(ai));
            scan += sizeof(ai);
            if ((size_t)ai.view_format_count * 4u > (size_t)(end - scan))
               return VK_ERROR_INITIALIZATION_FAILED;
            total_fmts += ai.view_format_count;
            scan += (size_t)ai.view_format_count * 4u;
         }
         VkFramebufferAttachmentImageInfo *infos =
            r.attachment_count ? calloc(r.attachment_count, sizeof(*infos)) : NULL;
         VkFormat *fmts = total_fmts ? calloc(total_fmts, sizeof(*fmts)) : NULL;
         if ((r.attachment_count && !infos) || (total_fmts && !fmts)) {
            free(infos);
            free(fmts);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         }
         size_t fi = 0;
         for (uint32_t i = 0; i < r.attachment_count; i++) {
            struct kvk_fb_att_img_info ai;
            memcpy(&ai, p, sizeof(ai));
            p += sizeof(ai);
            infos[i].sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_ATTACHMENT_IMAGE_INFO;
            infos[i].flags = ai.flags;
            infos[i].usage = ai.usage;
            infos[i].width = ai.width;
            infos[i].height = ai.height;
            infos[i].layerCount = ai.layer_count;
            infos[i].viewFormatCount = ai.view_format_count;
            if (ai.view_format_count) {
               infos[i].pViewFormats = &fmts[fi];
               for (uint32_t k = 0; k < ai.view_format_count; k++) {
                  uint32_t vf;
                  memcpy(&vf, p + k * 4u, 4);
                  fmts[fi++] = (VkFormat)vf;
               }
               p += (size_t)ai.view_format_count * 4u;
            }
         }
         VkFramebufferAttachmentsCreateInfo faci = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_ATTACHMENTS_CREATE_INFO,
            .attachmentImageInfoCount = r.attachment_count,
            .pAttachmentImageInfos = infos,
         };
         VkFramebufferCreateInfo fbci = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .pNext = &faci,
            .flags = r.flags,
            .renderPass = (VkRenderPass)(uintptr_t)rpo->vk_handle,
            .attachmentCount = r.attachment_count,
            .pAttachments = NULL,
            .width = r.width,
            .height = r.height,
            .layers = r.layers,
         };
         res = hdev->fn.CreateFramebuffer(hdev->dev, &fbci, NULL, &fb);
         free(infos);
         free(fmts);
      } else {
         if ((size_t)r.attachment_count * 4u > size - sizeof(r))
            return VK_ERROR_INITIALIZATION_FAILED;
         VkImageView *atts =
            r.attachment_count ? calloc(r.attachment_count, sizeof(VkImageView)) : NULL;
         if (r.attachment_count && !atts)
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         const uint8_t *p = buf + sizeof(r);
         for (uint32_t i = 0; i < r.attachment_count; i++) {
            uint32_t vid;
            memcpy(&vid, p + i * 4u, 4);
            struct kvk_host_obj *vo = kvk_obj_get(vk, vid, KVK_OBJ_IMAGE_VIEW);
            atts[i] = vo ? (VkImageView)(uintptr_t)vo->vk_handle : VK_NULL_HANDLE;
         }
         VkFramebufferCreateInfo fbci = {
            .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
            .flags = r.flags,
            .renderPass = (VkRenderPass)(uintptr_t)rpo->vk_handle,
            .attachmentCount = r.attachment_count,
            .pAttachments = atts,
            .width = r.width,
            .height = r.height,
            .layers = r.layers,
         };
         res = hdev->fn.CreateFramebuffer(hdev->dev, &fbci, NULL, &fb);
         free(atts);
      }

      if (res == VK_SUCCESS) {
         if (!kvk_obj_insert(vk, r.fb_id, KVK_OBJ_FRAMEBUFFER, r.dev_id,
                             (uint64_t)(uintptr_t)fb, 0, NULL)) {
            hdev->fn.DestroyFramebuffer(hdev->dev, fb, NULL);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         }
      }
      return res;
   }

   case KVK_OP_DESTROY_FRAMEBUFFER: {
      if (size < sizeof(struct kvk_op_destroy_obj))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_destroy_obj r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *o = kvk_obj_get(vk, r.obj_id, KVK_OBJ_FRAMEBUFFER);
      if (hdev && o) {
         if (o->vk_handle)
            hdev->fn.DestroyFramebuffer(hdev->dev, (VkFramebuffer)(uintptr_t)o->vk_handle, NULL);
         kvk_obj_clear(vk, r.obj_id);
      }
      return VK_SUCCESS;
   }

   case KVK_OP_CREATE_SHADER_MODULE: {
      if (size < sizeof(struct kvk_op_create_shader_module))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_create_shader_module r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      if (!hdev || (r.code_size & 3u) || r.code_size > size - sizeof(r))
         return VK_ERROR_INITIALIZATION_FAILED;
      VkShaderModuleCreateInfo smci = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .flags = r.flags,
         .codeSize = r.code_size,
         .pCode = (const uint32_t *)(buf + sizeof(r)),
      };
      VkShaderModule mod = VK_NULL_HANDLE;
      VkResult res = hdev->fn.CreateShaderModule(hdev->dev, &smci, NULL, &mod);
      if (res == VK_SUCCESS) {
         struct kvk_ref_handle *rh =
            kvk_ref_handle_new(hdev, KVK_OBJ_SHADER_MODULE, (uint64_t)(uintptr_t)mod);
         if (!rh || !kvk_obj_insert(vk, r.mod_id, KVK_OBJ_SHADER_MODULE, r.dev_id,
                                    (uint64_t)(uintptr_t)mod, 0, rh)) {
            if (rh)
               kvk_ref_handle_release(rh);
            else
               hdev->fn.DestroyShaderModule(hdev->dev, mod, NULL);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         }
      }
      return res;
   }

   case KVK_OP_DESTROY_SHADER_MODULE: {
      if (size < sizeof(struct kvk_op_destroy_obj))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_destroy_obj r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *o = kvk_obj_get(vk, r.obj_id, KVK_OBJ_SHADER_MODULE);
      if (hdev && o) {
         struct kvk_ref_handle *rh = o->extra;
         VkShaderModule mod = (VkShaderModule)(uintptr_t)o->vk_handle;
         kvk_obj_clear(vk, r.obj_id);
         if (rh)
            kvk_ref_handle_release(rh);
         else if (mod)
            hdev->fn.DestroyShaderModule(hdev->dev, mod, NULL);
      }
      return VK_SUCCESS;
   }

   case KVK_OP_CREATE_GRAPHICS_PIPELINE: {
      if (size < sizeof(struct kvk_op_create_graphics_pipeline))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_create_graphics_pipeline r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *lo = kvk_obj_get(vk, r.layout_id, KVK_OBJ_PIPELINE_LAYOUT);
      struct kvk_host_obj *rpo = r.rp_id ? kvk_obj_get(vk, r.rp_id, KVK_OBJ_RENDER_PASS) : NULL;
      struct kvk_host_obj *pco =
         r.pipe_cache_id ? kvk_obj_get(vk, r.pipe_cache_id, KVK_OBJ_PIPE_CACHE) : NULL;
      if (!hdev || !lo || (r.rp_id && !rpo) || r.stage_count == 0 || r.stage_count > 16)
         return VK_ERROR_INITIALIZATION_FAILED;

      /* Pre-scan stage headers to resolve and validate all shader modules. */
      const uint8_t *p = buf + sizeof(r);
      const uint8_t *end = buf + size;
      struct kvk_ref_handle *mod_refs[16] = {0};
      VkShaderModule mod_vks[16] = {0};
      for (uint32_t i = 0; i < r.stage_count; i++) {
         uint32_t mod_id = 0;
         VkResult pres = kvk_parse_shader_stage_raw(&p, end, VK_NULL_HANDLE, &mod_id,
                                                    NULL, NULL, NULL);
         if (pres != VK_SUCCESS)
            return pres;
         struct kvk_host_obj *mo = kvk_obj_get(vk, mod_id, KVK_OBJ_SHADER_MODULE);
         if (!mo || !mo->vk_handle)
            return VK_ERROR_INITIALIZATION_FAILED;
         mod_refs[i] = mo->extra;
         mod_vks[i] = (VkShaderModule)(uintptr_t)mo->vk_handle;
      }

      /* Defensive cleanup if an existing pipeline occupies pipe_id. */
      struct kvk_host_obj *old_po = kvk_obj_get(vk, r.pipe_id, KVK_OBJ_PIPELINE);
      if (old_po)
         kvk_pipe_detach_or_destroy(vk, hdev, old_po, r.pipe_id);

      const bool weak_pc = kvk_weak_pipe_cache_enabled();
      struct kvk_compile_pool *pool = vk->vhost->compile_pool;
      if (!is_sync && pool && lo->extra && (!rpo || rpo->extra) &&
          (weak_pc || !pco || pco->extra)) {
         struct kvk_compile_job *j = calloc(1, sizeof(*j));
         uint8_t *copy = j ? malloc(size) : NULL;
         if (j && copy) {
            memcpy(copy, buf, size);
            atomic_init(&j->detached, 0u);
            struct kvk_host_obj *po =
               kvk_obj_insert(vk, r.pipe_id, KVK_OBJ_PIPELINE, r.dev_id,
                              0, VK_PIPELINE_BIND_POINT_GRAPHICS, j);
            if (!po) {
               free(copy);
               free(j);
               return VK_ERROR_OUT_OF_HOST_MEMORY;
            }
            atomic_store_explicit(&po->state, KVK_OBJ_STATE_PENDING, memory_order_release);
            j->vk = vk;
            j->hdev = hdev;
            j->pipe_obj = po;
            j->pipe_id = r.pipe_id;
            j->is_compute = false;
            j->payload = copy;
            j->payload_size = size;
            j->layout = lo->extra;
            kvk_ref_handle_retain(j->layout);
            if (rpo) {
               j->render_pass = rpo->extra;
               kvk_ref_handle_retain(j->render_pass);
            }
            if (pco && !weak_pc) {
               j->pipe_cache = pco->extra;
               kvk_ref_handle_retain(j->pipe_cache);
            }
            j->module_count = r.stage_count;
            for (uint32_t i = 0; i < r.stage_count; i++) {
               j->modules[i] = mod_refs[i];
               kvk_ref_handle_retain(j->modules[i]);
            }
            kvk_compile_pool_enqueue(pool, j);
            return VK_SUCCESS;
         }
         free(copy);
         free(j);
      }

      VkPipeline pipe = VK_NULL_HANDLE;
      VkResult res = kvk_build_graphics_pipeline(
         hdev, buf, size,
         (VkPipelineLayout)(uintptr_t)lo->vk_handle,
         rpo ? (VkRenderPass)(uintptr_t)rpo->vk_handle : VK_NULL_HANDLE,
         (!weak_pc && pco) ? (VkPipelineCache)(uintptr_t)pco->vk_handle : VK_NULL_HANDLE,
         mod_vks, r.stage_count, &pipe);
      if (res == VK_SUCCESS) {
         if (!kvk_obj_insert(vk, r.pipe_id, KVK_OBJ_PIPELINE, r.dev_id,
                             (uint64_t)(uintptr_t)pipe, VK_PIPELINE_BIND_POINT_GRAPHICS, NULL)) {
            hdev->fn.DestroyPipeline(hdev->dev, pipe, NULL);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         }
      } else {
         kh_log(vk->ctx->host, KOSM_HOST_LOG_WARN,
                "ctx %u: CreateGraphicsPipelines(id=%u) failed (%d)",
                vk->ctx->index, r.pipe_id, res);
         struct kvk_host_obj *fo = kvk_obj_insert(vk, r.pipe_id, KVK_OBJ_PIPELINE,
                                                  r.dev_id, 0, VK_PIPELINE_BIND_POINT_GRAPHICS, NULL);
         if (fo)
            atomic_store_explicit(&fo->state, KVK_OBJ_STATE_FAILED, memory_order_release);
      }
      return res;
   }

   case KVK_OP_CREATE_COMPUTE_PIPELINE: {
      if (size < sizeof(struct kvk_op_create_compute_pipeline))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_create_compute_pipeline r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *lo = kvk_obj_get(vk, r.layout_id, KVK_OBJ_PIPELINE_LAYOUT);
      struct kvk_host_obj *pco =
         r.pipe_cache_id ? kvk_obj_get(vk, r.pipe_cache_id, KVK_OBJ_PIPE_CACHE) : NULL;
      if (!hdev || !lo)
         return VK_ERROR_INITIALIZATION_FAILED;

      const uint8_t *p = buf + sizeof(r);
      const uint8_t *end = buf + size;
      uint32_t mod_id = 0;
      VkResult pres = kvk_parse_shader_stage_raw(&p, end, VK_NULL_HANDLE, &mod_id,
                                                 NULL, NULL, NULL);
      if (pres != VK_SUCCESS)
         return pres;
      struct kvk_host_obj *mo = kvk_obj_get(vk, mod_id, KVK_OBJ_SHADER_MODULE);
      if (!mo || !mo->vk_handle)
         return VK_ERROR_INITIALIZATION_FAILED;

      struct kvk_host_obj *old_po = kvk_obj_get(vk, r.pipe_id, KVK_OBJ_PIPELINE);
      if (old_po)
         kvk_pipe_detach_or_destroy(vk, hdev, old_po, r.pipe_id);

      const bool weak_pc = kvk_weak_pipe_cache_enabled();
      struct kvk_compile_pool *pool = vk->vhost->compile_pool;
      if (!is_sync && pool && lo->extra && mo->extra && (weak_pc || !pco || pco->extra)) {
         struct kvk_compile_job *j = calloc(1, sizeof(*j));
         uint8_t *copy = j ? malloc(size) : NULL;
         if (j && copy) {
            memcpy(copy, buf, size);
            atomic_init(&j->detached, 0u);
            struct kvk_host_obj *po =
               kvk_obj_insert(vk, r.pipe_id, KVK_OBJ_PIPELINE, r.dev_id,
                              0, VK_PIPELINE_BIND_POINT_COMPUTE, j);
            if (!po) {
               free(copy);
               free(j);
               return VK_ERROR_OUT_OF_HOST_MEMORY;
            }
            atomic_store_explicit(&po->state, KVK_OBJ_STATE_PENDING, memory_order_release);
            j->vk = vk;
            j->hdev = hdev;
            j->pipe_obj = po;
            j->pipe_id = r.pipe_id;
            j->is_compute = true;
            j->payload = copy;
            j->payload_size = size;
            j->layout = lo->extra;
            kvk_ref_handle_retain(j->layout);
            if (pco && !weak_pc) {
               j->pipe_cache = pco->extra;
               kvk_ref_handle_retain(j->pipe_cache);
            }
            j->module_count = 1;
            j->modules[0] = mo->extra;
            kvk_ref_handle_retain(j->modules[0]);
            kvk_compile_pool_enqueue(pool, j);
            return VK_SUCCESS;
         }
         free(copy);
         free(j);
      }

      VkPipeline pipe = VK_NULL_HANDLE;
      VkResult res = kvk_build_compute_pipeline(
         hdev, buf, size,
         (VkPipelineLayout)(uintptr_t)lo->vk_handle,
         (!weak_pc && pco) ? (VkPipelineCache)(uintptr_t)pco->vk_handle : VK_NULL_HANDLE,
         (VkShaderModule)(uintptr_t)mo->vk_handle, &pipe);
      if (res == VK_SUCCESS) {
         if (!kvk_obj_insert(vk, r.pipe_id, KVK_OBJ_PIPELINE, r.dev_id,
                             (uint64_t)(uintptr_t)pipe, VK_PIPELINE_BIND_POINT_COMPUTE, NULL)) {
            hdev->fn.DestroyPipeline(hdev->dev, pipe, NULL);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         }
      } else {
         kh_log(vk->ctx->host, KOSM_HOST_LOG_WARN,
                "ctx %u: CreateComputePipelines(id=%u) failed (%d)",
                vk->ctx->index, r.pipe_id, res);
         struct kvk_host_obj *fo = kvk_obj_insert(vk, r.pipe_id, KVK_OBJ_PIPELINE,
                                                  r.dev_id, 0, VK_PIPELINE_BIND_POINT_COMPUTE, NULL);
         if (fo)
            atomic_store_explicit(&fo->state, KVK_OBJ_STATE_FAILED, memory_order_release);
      }
      return res;
   }

   case KVK_OP_DESTROY_PIPELINE: {
      if (size < sizeof(struct kvk_op_destroy_obj))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_destroy_obj r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *o = kvk_obj_get(vk, r.obj_id, KVK_OBJ_PIPELINE);
      if (hdev && o)
         kvk_pipe_detach_or_destroy(vk, hdev, o, r.obj_id);
      return VK_SUCCESS;
   }

   case KVK_OP_CREATE_SEMAPHORE: {
      if (size < sizeof(struct kvk_op_create_semaphore))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_create_semaphore r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      if (!hdev)
         return VK_ERROR_DEVICE_LOST;
      VkSemaphoreTypeCreateInfo stci = {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
         .semaphoreType = (VkSemaphoreType)r.sem_type,
         .initialValue = kosm_u64_get(r.initial_value),
      };
      VkSemaphoreCreateInfo sci = {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
         .pNext = (r.sem_type == VK_SEMAPHORE_TYPE_TIMELINE) ? (void *)&stci : NULL,
      };
      VkSemaphore sem = VK_NULL_HANDLE;
      VkResult res = hdev->fn.CreateSemaphore(hdev->dev, &sci, NULL, &sem);
      if (res == VK_SUCCESS)
         kvk_obj_insert(vk, r.sem_id, KVK_OBJ_SEMAPHORE, r.dev_id,
                        (uint64_t)(uintptr_t)sem, r.sem_type, NULL);
      return res;
   }

   case KVK_OP_DESTROY_SEMAPHORE: {
      if (size < sizeof(struct kvk_op_destroy_obj))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_destroy_obj r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *o = kvk_obj_get(vk, r.obj_id, KVK_OBJ_SEMAPHORE);
      if (hdev && o) {
         if (o->vk_handle)
            hdev->fn.DestroySemaphore(hdev->dev, (VkSemaphore)(uintptr_t)o->vk_handle, NULL);
         kvk_obj_clear(vk, r.obj_id);
      }
      return VK_SUCCESS;
   }

   case KVK_OP_SIGNAL_SEMAPHORE: {
      if (size < sizeof(struct kvk_op_signal_semaphore))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_signal_semaphore r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *so = kvk_obj_get(vk, r.sem_id, KVK_OBJ_SEMAPHORE);
      if (!hdev || !so || !hdev->fn.SignalSemaphore)
         return VK_ERROR_INITIALIZATION_FAILED;
      VkSemaphoreSignalInfo ssi = {
         .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
         .semaphore = (VkSemaphore)(uintptr_t)so->vk_handle,
         .value = kosm_u64_get(r.value),
      };
      return hdev->fn.SignalSemaphore(hdev->dev, &ssi);
   }

   case KVK_OP_CREATE_QUERY_POOL: {
      if (size < sizeof(struct kvk_op_create_query_pool))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_create_query_pool r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      if (!hdev)
         return VK_ERROR_DEVICE_LOST;
      uint32_t shadow_region = 0, shadow_offset = 0;
      if ((hdr.flags & KVK_QP_FLAG_SHADOW) &&
          size >= sizeof(struct kvk_op_create_query_pool_shadow) &&
          r.query_count > 0 && r.query_count <= 16384u &&
          (r.query_type == VK_QUERY_TYPE_OCCLUSION ||
           r.query_type == VK_QUERY_TYPE_TIMESTAMP)) {
         struct kvk_op_create_query_pool_shadow rs;
         memcpy(&rs, buf, sizeof(rs));
         if (rs.shadow_region != 0 && (rs.shadow_offset & 15u) == 0) {
            struct kh_region *sr = kvk_region_pin(vk->ctx, rs.shadow_region);
            if (sr) {
               uint64_t need = (uint64_t)r.query_count * sizeof(struct kvk_query_shadow_entry);
               if (sr->ptr && (uint64_t)rs.shadow_offset <= sr->size &&
                   need <= sr->size - rs.shadow_offset) {
                  shadow_region = rs.shadow_region;
                  shadow_offset = rs.shadow_offset;
               }
               kh_vk_region_unpin(sr);
            }
         }
      }
      VkQueryPoolCreateInfo qpci = {
         .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
         .flags = r.flags,
         .queryType = (VkQueryType)r.query_type,
         .queryCount = r.query_count,
         .pipelineStatistics = r.pipeline_stats,
      };
      VkQueryPool qp = VK_NULL_HANDLE;
      VkResult res = hdev->fn.CreateQueryPool(hdev->dev, &qpci, NULL, &qp);
      if (res == VK_SUCCESS) {
         struct kvk_host_query_pool *hqp =
            kvk_qp_new(hdev, qp, r.query_type, r.query_count, shadow_region, shadow_offset);
         if (!hqp || !kvk_obj_insert(vk, r.pool_id, KVK_OBJ_QUERY_POOL, r.dev_id,
                                     (uint64_t)(uintptr_t)qp, 0, hqp)) {
            if (hqp)
               kvk_qp_release(hqp);
            else if (hdev->fn.DestroyQueryPool)
               hdev->fn.DestroyQueryPool(hdev->dev, qp, NULL);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         }
      }
      return res;
   }

   case KVK_OP_DESTROY_QUERY_POOL: {
      if (size < sizeof(struct kvk_op_destroy_obj))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_destroy_obj r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *o = kvk_obj_get(vk, r.obj_id, KVK_OBJ_QUERY_POOL);
      if (hdev && o) {
         struct kvk_host_query_pool *hqp = o->extra;
         VkQueryPool qp = (VkQueryPool)(uintptr_t)o->vk_handle;
         kvk_obj_clear(vk, r.obj_id);
         if (hqp)
            kvk_qp_release(hqp);
         else if (qp && hdev->fn.DestroyQueryPool)
            hdev->fn.DestroyQueryPool(hdev->dev, qp, NULL);
      }
      return VK_SUCCESS;
   }

   case KVK_OP_GET_QUERY_POOL_RESULTS: {
      if (size < sizeof(struct kvk_op_get_query_results))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_get_query_results r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *qo = kvk_obj_get(vk, r.pool_id, KVK_OBJ_QUERY_POOL);
      VkResult res = VK_ERROR_INITIALIZATION_FAILED;
      uint32_t payload = 0;
      if (hdev && qo && reply_buf &&
          reply_cap >= sizeof(struct kvk_reply_hdr) &&
          r.data_size <= reply_cap - sizeof(struct kvk_reply_hdr)) {
         res = hdev->fn.GetQueryPoolResults(
            hdev->dev, (VkQueryPool)(uintptr_t)qo->vk_handle,
            r.first_query, r.query_count, r.data_size,
            reply_buf + sizeof(struct kvk_reply_hdr), r.stride, r.flags);
         if (res == VK_SUCCESS || res == VK_NOT_READY)
            payload = r.data_size;
      }
      if (reply_buf && reply_cap >= sizeof(struct kvk_reply_hdr)) {
         struct kvk_reply_hdr rh = { .vk_result = (int32_t)res, .payload_bytes = payload };
         memcpy(reply_buf, &rh, sizeof(rh));
         *reply_written = (uint32_t)sizeof(rh) + payload;
      }
      return res;
   }

   case KVK_OP_RESET_QUERY_POOL: {
      if (size < sizeof(struct kvk_op_reset_query_pool))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_reset_query_pool r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *qo = kvk_obj_get(vk, r.pool_id, KVK_OBJ_QUERY_POOL);
      if (hdev && qo && hdev->fn.ResetQueryPool)
         hdev->fn.ResetQueryPool(hdev->dev, (VkQueryPool)(uintptr_t)qo->vk_handle,
                                 r.first_query, r.query_count);
      return VK_SUCCESS;
   }

   case KVK_OP_CREATE_EVENT: {
      if (size < sizeof(struct kvk_op_create_event))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_create_event r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      if (!hdev || !hdev->fn.CreateEvent)
         return VK_ERROR_DEVICE_LOST;
      VkEventCreateInfo eci = {
         .sType = VK_STRUCTURE_TYPE_EVENT_CREATE_INFO,
         .flags = r.flags,
      };
      VkEvent ev = VK_NULL_HANDLE;
      VkResult res = hdev->fn.CreateEvent(hdev->dev, &eci, NULL, &ev);
      if (res == VK_SUCCESS)
         kvk_obj_insert(vk, r.event_id, KVK_OBJ_EVENT, r.dev_id,
                        (uint64_t)(uintptr_t)ev, 0, NULL);
      return res;
   }

   case KVK_OP_DESTROY_EVENT: {
      if (size < sizeof(struct kvk_op_destroy_obj))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_destroy_obj r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *o = kvk_obj_get(vk, r.obj_id, KVK_OBJ_EVENT);
      if (hdev && o) {
         if (o->vk_handle && hdev->fn.DestroyEvent)
            hdev->fn.DestroyEvent(hdev->dev, (VkEvent)(uintptr_t)o->vk_handle, NULL);
         kvk_obj_clear(vk, r.obj_id);
      }
      return VK_SUCCESS;
   }

   case KVK_OP_SET_EVENT: {
      if (size < sizeof(struct kvk_op_event_ctrl))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_event_ctrl r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *o = kvk_obj_get(vk, r.event_id, KVK_OBJ_EVENT);
      if (!hdev || !o || !hdev->fn.SetEvent)
         return VK_ERROR_INITIALIZATION_FAILED;
      return hdev->fn.SetEvent(hdev->dev, (VkEvent)(uintptr_t)o->vk_handle);
   }

   case KVK_OP_RESET_EVENT: {
      if (size < sizeof(struct kvk_op_event_ctrl))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_event_ctrl r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *o = kvk_obj_get(vk, r.event_id, KVK_OBJ_EVENT);
      if (!hdev || !o || !hdev->fn.ResetEvent)
         return VK_ERROR_INITIALIZATION_FAILED;
      return hdev->fn.ResetEvent(hdev->dev, (VkEvent)(uintptr_t)o->vk_handle);
   }

   case KVK_OP_GET_EVENT_STATUS: {
      if (size < sizeof(struct kvk_op_event_ctrl))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_event_ctrl r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *o = kvk_obj_get(vk, r.event_id, KVK_OBJ_EVENT);
      if (!hdev || !o || !hdev->fn.GetEventStatus)
         return VK_ERROR_INITIALIZATION_FAILED;
      return hdev->fn.GetEventStatus(hdev->dev, (VkEvent)(uintptr_t)o->vk_handle);
   }

   case KVK_OP_CREATE_PIPELINE_CACHE: {
      if (size < sizeof(struct kvk_op_create_pipeline_cache))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_create_pipeline_cache r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      if (!hdev || !hdev->fn.CreatePipelineCache)
         return VK_ERROR_DEVICE_LOST;
      if (r.initial_data_size > size - sizeof(r))
         return VK_ERROR_INITIALIZATION_FAILED;
      const bool weak_pc = kvk_weak_pipe_cache_enabled();
      VkPipelineCacheCreateInfo pcci = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
         .flags = r.flags,
         .initialDataSize = (!weak_pc && r.initial_data_size) ? r.initial_data_size : 0u,
         .pInitialData = (!weak_pc && r.initial_data_size) ? (buf + sizeof(r)) : NULL,
      };
      VkPipelineCache pc = VK_NULL_HANDLE;
      VkResult res = hdev->fn.CreatePipelineCache(hdev->dev, &pcci, NULL, &pc);
      if (res == VK_SUCCESS) {
         struct kvk_ref_handle *rh =
            kvk_ref_handle_new(hdev, KVK_OBJ_PIPE_CACHE, (uint64_t)(uintptr_t)pc);
         if (!rh || !kvk_obj_insert(vk, r.cache_id, KVK_OBJ_PIPE_CACHE, r.dev_id,
                                    (uint64_t)(uintptr_t)pc, 0, rh)) {
            if (rh)
               kvk_ref_handle_release(rh);
            else if (hdev->fn.DestroyPipelineCache)
               hdev->fn.DestroyPipelineCache(hdev->dev, pc, NULL);
            return VK_ERROR_OUT_OF_HOST_MEMORY;
         }
      }
      return res;
   }

   case KVK_OP_DESTROY_PIPELINE_CACHE: {
      if (size < sizeof(struct kvk_op_destroy_obj))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_destroy_obj r;
      memcpy(&r, buf, sizeof(r));
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *o = kvk_obj_get(vk, r.obj_id, KVK_OBJ_PIPE_CACHE);
      if (hdev && o) {
         struct kvk_ref_handle *rh = o->extra;
         VkPipelineCache pc = (VkPipelineCache)(uintptr_t)o->vk_handle;
         kvk_obj_clear(vk, r.obj_id);
         if (rh)
            kvk_ref_handle_release(rh);
         else if (pc && hdev->fn.DestroyPipelineCache)
            hdev->fn.DestroyPipelineCache(hdev->dev, pc, NULL);
      }
      return VK_SUCCESS;
   }

   case KVK_OP_GET_PIPELINE_CACHE_DATA: {
      if (size < sizeof(struct kvk_op_get_pipeline_cache_data))
         return VK_ERROR_INITIALIZATION_FAILED;
      struct kvk_op_get_pipeline_cache_data r;
      memcpy(&r, buf, sizeof(r));
      /* Do not drain pending async pipeline compiles on kvk-decode: CS2 polls
       * vkGetPipelineCacheData while background pipelines compile, and Mesa's
       * vk_pipeline_cache is internally locked and thread-safe. */
      struct kvk_host_dev *hdev = kvk_dev_get(vk, r.dev_id);
      struct kvk_host_obj *pco = kvk_obj_get(vk, r.cache_id, KVK_OBJ_PIPE_CACHE);
      VkResult res = VK_ERROR_INITIALIZATION_FAILED;
      uint32_t payload = 0;
      uint32_t written_payload = 0;
      if (hdev && pco && hdev->fn.GetPipelineCacheData &&
          reply_buf && reply_cap >= sizeof(struct kvk_reply_hdr)) {
         VkPipelineCache pc = (VkPipelineCache)(uintptr_t)pco->vk_handle;
         if (r.max_bytes == 0) {
            size_t data_sz = 0;
            res = hdev->fn.GetPipelineCacheData(hdev->dev, pc, &data_sz, NULL);
            if (res == VK_SUCCESS)
               payload = (data_sz > UINT32_MAX) ? UINT32_MAX : (uint32_t)data_sz;
            written_payload = 0;
         } else {
            size_t avail = (size_t)(reply_cap - sizeof(struct kvk_reply_hdr));
            size_t want = r.max_bytes < avail ? (size_t)r.max_bytes : avail;
            res = hdev->fn.GetPipelineCacheData(
               hdev->dev, pc, &want, want ? (reply_buf + sizeof(struct kvk_reply_hdr)) : NULL);
            if (res == VK_SUCCESS || res == VK_INCOMPLETE) {
               payload = (uint32_t)want;
               written_payload = (uint32_t)want;
            }
         }
      }
      if (reply_buf && reply_cap >= sizeof(struct kvk_reply_hdr)) {
         struct kvk_reply_hdr rh = { .vk_result = (int32_t)res, .payload_bytes = payload };
         memcpy(reply_buf, &rh, sizeof(rh));
         *reply_written = (uint32_t)sizeof(rh) + written_payload;
      }
      return res;
   }

   default:
      kh_log(vk->ctx->host, KOSM_HOST_LOG_WARN,
             "ctx %u: unknown kvk_op %u", vk->ctx->index, hdr.op);
      return VK_ERROR_FEATURE_NOT_PRESENT;
   }
}

static VkResult
kvk_exec_stream(struct kh_vk_ctx *vk, const uint8_t *data, uint32_t bytes,
                bool is_sync,
                uint8_t *reply_buf, uint32_t reply_cap, uint32_t *reply_written)
{
   VkResult last = VK_SUCCESS;
   uint32_t pos = 0;
   while (pos + sizeof(struct kvk_rec_hdr) <= bytes) {
      struct kvk_rec_hdr hdr;
      memcpy(&hdr, data + pos, sizeof(hdr));
      if (hdr.size < sizeof(hdr) || (hdr.size & 3u) || hdr.size > bytes - pos) {
         last = VK_ERROR_INITIALIZATION_FAILED;
         break;
      }
      last = kvk_exec_one_op(vk, data + pos, hdr.size, is_sync, reply_buf, reply_cap, reply_written);
      if (!is_sync && last != VK_SUCCESS && vk->async_err_logs < 64u) {
         vk->async_err_logs++;
         kh_log(vk->ctx->host, KOSM_HOST_LOG_WARN,
                "ctx %u: async kvk_op %u failed (%d)",
                vk->ctx->index, (unsigned)hdr.op, (int)last);
      }
      pos += hdr.size;
   }
   return last;
}

/* ------------------------------------------------------------------------
 * Command-buffer stream replayer (enum kvk_cmd_op 0..45)
 * ------------------------------------------------------------------------ */

struct kvk_replay_state {
   bool gfx_pipe_invalid;
   bool cs_pipe_invalid;
   struct kvk_host_queue *hq;
   uint32_t cur_view_count;
};

static void
kvk_hq_note_query_write(struct kvk_host_queue *hq, struct kvk_host_query_pool *hqp,
                        uint32_t first_query, uint32_t count)
{
   if (!hq || !hqp || !hqp->shadow_region || count == 0 || first_query >= hqp->query_count)
      return;
   uint32_t last_query = first_query + count - 1u;
   if (last_query >= hqp->query_count)
      last_query = hqp->query_count - 1u;

   /* Coalesce overlapping or strictly adjacent ranges on the same query pool. */
   for (uint32_t i = 0; i < hq->coalesce_query_count; i++) {
      struct kvk_submit_query_range *qr = &hq->coalesce_queries[i];
      if (qr->hqp == hqp &&
          first_query <= qr->last_query + 1u &&
          last_query + 1u >= qr->first_query) {
         if (first_query < qr->first_query)
            qr->first_query = first_query;
         if (last_query > qr->last_query)
            qr->last_query = last_query;
         return;
      }
   }
   if (hq->coalesce_query_count < KVK_COALESCE_MAX_QUERIES) {
      kvk_qp_retain(hqp);
      hq->coalesce_queries[hq->coalesce_query_count++] = (struct kvk_submit_query_range){
         .hqp = hqp,
         .first_query = first_query,
         .last_query = last_query,
      };
   }
}

static void
kvk_cb_prioritize_pipelines(struct kh_vk_ctx *vk, struct kosm_ref first, uint32_t depth)
{
   if (depth > KVK_MAX_SECONDARY_DEPTH)
      return;
   struct kh_ctx *c = vk->ctx;
   struct kosm_ref cur = first;
   struct kh_region *r = NULL;

   for (uint32_t chunks = 0; chunks < KVK_MAX_CHUNKS_PER_CB; chunks++) {
      if (r)
         kh_vk_region_unpin(r);
      r = kvk_region_pin(c, cur.region);
      if (!r || !r->ptr || (cur.offset & 3u) || cur.offset >= r->size) {
         if (r)
            kh_vk_region_unpin(r);
         return;
      }
      uint64_t pos = cur.offset;
      bool jumped = false;

      while (pos + 4u <= r->size) {
         uint32_t hdr;
         memcpy(&hdr, r->ptr + pos, 4);
         uint32_t op = KVK_CMD_OP(hdr);
         uint32_t words = KVK_CMD_WORDS(hdr);

         if (op == KVK_CMD_END) {
            kh_vk_region_unpin(r);
            return;
         }

         uint32_t total_bytes;
         const uint8_t *body;
         uint32_t body_bytes;
         if (__builtin_expect(words == 0, 0)) {
            if (pos + 8u > r->size) {
               kh_vk_region_unpin(r);
               return;
            }
            uint32_t ext_words;
            memcpy(&ext_words, r->ptr + pos + 4u, 4);
            if (ext_words < 2 || ext_words > (UINT32_MAX / 4u) ||
                (uint64_t)ext_words * 4ull > r->size - pos) {
               kh_vk_region_unpin(r);
               return;
            }
            total_bytes = ext_words * 4u;
            body = r->ptr + pos + 8u;
            body_bytes = total_bytes - 8u;
         } else {
            total_bytes = words * 4u;
            if (__builtin_expect((uint64_t)total_bytes > r->size - pos, 0)) {
               kh_vk_region_unpin(r);
               return;
            }
            body = r->ptr + pos + 4u;
            body_bytes = total_bytes - 4u;
         }
         pos += total_bytes;

         if (op == KVK_CMD_JUMP) {
            if (body_bytes >= sizeof(struct kosm_ref)) {
               memcpy(&cur, body, sizeof(cur));
               jumped = true;
               break;
            }
         } else if (op == KVK_CMD_CALL_SECONDARY) {
            if (body_bytes >= sizeof(struct kosm_ref)) {
               struct kosm_ref sec;
               memcpy(&sec, body, sizeof(sec));
               kvk_cb_prioritize_pipelines(vk, sec, depth + 1u);
            }
         } else if (op == KVK_CMD_BIND_PIPELINE) {
            if (body_bytes >= sizeof(uint32_t)) {
               uint32_t pipe_id;
               memcpy(&pipe_id, body, sizeof(pipe_id));
               struct kvk_host_obj *po = kvk_obj_get(vk, pipe_id, KVK_OBJ_PIPELINE);
               if (po)
                  kvk_pipe_promote(vk, po);
            }
         }
      }

      if (!jumped) {
         kh_vk_region_unpin(r);
         return;
      }
   }
   if (r)
      kh_vk_region_unpin(r);
}

/* Returns true iff the guest CB chain at `first` consists solely of
 * self-contained compute/transfer/barrier commands (no graphics/render/
 * dynamic-state/query/event/secondary/push-descriptor ops) and explicitly
 * binds a valid compute pipeline before any dispatch. Consecutive foldable
 * CBs can share one native VkCommandBuffer without risking any graphics or
 * pipeline state leakage. */
static bool
kvk_cb_can_fold_compute(struct kh_vk_ctx *vk, struct kosm_ref first)
{
   struct kh_ctx *c = vk->ctx;
   struct kosm_ref cur = first;
   struct kh_region *r = NULL;
   bool bound_compute_pipe = false;
   uint32_t ops = 0;

   for (uint32_t chunks = 0; chunks < KVK_MAX_CHUNKS_PER_CB; chunks++) {
      if (r)
         kh_vk_region_unpin(r);
      r = kvk_region_pin(c, cur.region);
      if (!r || !r->ptr || (cur.offset & 3u) || cur.offset >= r->size) {
         if (r)
            kh_vk_region_unpin(r);
         return false;
      }
      uint64_t pos = cur.offset;
      bool jumped = false;

      while (pos + 4u <= r->size) {
         if (++ops > KVK_FOLD_SCAN_MAX_OPS) {
            kh_vk_region_unpin(r);
            return false;
         }
         uint32_t hdr;
         memcpy(&hdr, r->ptr + pos, 4);
         uint32_t op = KVK_CMD_OP(hdr);
         uint32_t words = KVK_CMD_WORDS(hdr);
         uint32_t arg = KVK_CMD_ARG(hdr);

         if (op == KVK_CMD_END) {
            kh_vk_region_unpin(r);
            return true;
         }

         uint32_t total_bytes;
         const uint8_t *body;
         uint32_t body_bytes;
         if (__builtin_expect(words == 0, 0)) {
            if (pos + 8u > r->size) {
               kh_vk_region_unpin(r);
               return false;
            }
            uint32_t ext_words;
            memcpy(&ext_words, r->ptr + pos + 4u, 4);
            if (ext_words < 2 || ext_words > (UINT32_MAX / 4u) ||
                (uint64_t)ext_words * 4ull > r->size - pos) {
               kh_vk_region_unpin(r);
               return false;
            }
            total_bytes = ext_words * 4u;
            body = r->ptr + pos + 8u;
            body_bytes = total_bytes - 8u;
         } else {
            total_bytes = words * 4u;
            if (__builtin_expect((uint64_t)total_bytes > r->size - pos, 0)) {
               kh_vk_region_unpin(r);
               return false;
            }
            body = r->ptr + pos + 4u;
            body_bytes = total_bytes - 4u;
         }
         pos += total_bytes;

         switch ((enum kvk_cmd_op)op) {
         case KVK_CMD_JUMP:
            if (body_bytes < sizeof(struct kosm_ref)) {
               kh_vk_region_unpin(r);
               return false;
            }
            memcpy(&cur, body, sizeof(cur));
            jumped = true;
            break;

         case KVK_CMD_BIND_PIPELINE: {
            if ((VkPipelineBindPoint)arg != VK_PIPELINE_BIND_POINT_COMPUTE ||
                body_bytes < sizeof(uint32_t)) {
               kh_vk_region_unpin(r);
               return false;
            }
            uint32_t pipe_id;
            memcpy(&pipe_id, body, sizeof(pipe_id));
            struct kvk_host_obj *po = kvk_obj_get(vk, pipe_id, KVK_OBJ_PIPELINE);
            if (!po ||
                atomic_load_explicit(&po->state, memory_order_acquire) == KVK_OBJ_STATE_FAILED) {
               kh_vk_region_unpin(r);
               return false;
            }
            bound_compute_pipe = true;
            break;
         }

         case KVK_CMD_BIND_DESC_SETS:
            if ((VkPipelineBindPoint)arg != VK_PIPELINE_BIND_POINT_COMPUTE ||
                body_bytes < sizeof(struct kvk_cmd_bind_ds) - 4u) {
               kh_vk_region_unpin(r);
               return false;
            }
            break;

         case KVK_CMD_PUSH_CONSTANTS: {
            if (body_bytes < sizeof(struct kvk_cmd_push_constants) - 4u) {
               kh_vk_region_unpin(r);
               return false;
            }
            uint32_t stage_flags;
            memcpy(&stage_flags, body + 4u, sizeof(stage_flags));
            if ((stage_flags & VK_SHADER_STAGE_COMPUTE_BIT) == 0u) {
               kh_vk_region_unpin(r);
               return false;
            }
            break;
         }

         case KVK_CMD_DISPATCH:
         case KVK_CMD_DISPATCH_INDIRECT:
         case KVK_CMD_DISPATCH_BASE:
            if (!bound_compute_pipe) {
               kh_vk_region_unpin(r);
               return false;
            }
            break;

         case KVK_CMD_COPY_BUFFER:
         case KVK_CMD_COPY_IMAGE:
         case KVK_CMD_COPY_BUFFER_TO_IMAGE:
         case KVK_CMD_COPY_IMAGE_TO_BUFFER:
         case KVK_CMD_FILL_BUFFER:
         case KVK_CMD_UPDATE_BUFFER:
         case KVK_CMD_PIPELINE_BARRIER:
         case KVK_CMD_PIPELINE_BARRIER2:
            break;

         default:
            kh_vk_region_unpin(r);
            return false;
         }

         if (jumped)
            break;
      }

      if (!jumped) {
         kh_vk_region_unpin(r);
         return false;
      }
   }

   if (r)
      kh_vk_region_unpin(r);
   return false;
}

static void
kvk_replay_cb_chain(struct kh_vk_ctx *vk, struct kvk_host_dev *hdev,
                    VkCommandBuffer cb, struct kosm_ref first, uint32_t depth,
                    struct kvk_replay_state *rst)
{
   if (depth > KVK_MAX_SECONDARY_DEPTH)
      return;
   struct kh_ctx *c = vk->ctx;
   struct kosm_ref cur = first;
   struct kh_region *r = NULL;
   uint64_t pos = 0;
   _Alignas(8) uint8_t stack_rec[4096];

   for (uint32_t chunks = 0; chunks < KVK_MAX_CHUNKS_PER_CB; chunks++) {
      if (r)
         kh_vk_region_unpin(r);
      r = kvk_region_pin(c, cur.region);
      if (!r || !r->ptr || (cur.offset & 3u) || cur.offset >= r->size) {
         if (r)
            kh_vk_region_unpin(r);
         return;
      }
      pos = cur.offset;
      bool jumped = false;

      while (pos + 4u <= r->size) {
         uint32_t hdr;
         memcpy(&hdr, r->ptr + pos, 4);
         uint32_t op = KVK_CMD_OP(hdr);
         uint32_t words = KVK_CMD_WORDS(hdr);
         uint32_t arg = KVK_CMD_ARG(hdr);

         if (op == KVK_CMD_END) {
            kh_vk_region_unpin(r);
            return;
         }

         uint32_t total_bytes;
         const uint8_t *body;
         uint32_t body_bytes;
         bool extended = (words == 0);
         if (__builtin_expect(extended, 0)) {
            if (pos + 8u > r->size) {
               kh_vk_region_unpin(r);
               return;
            }
            uint32_t ext_words;
            memcpy(&ext_words, r->ptr + pos + 4u, 4);
            if (ext_words < 2 || ext_words > (UINT32_MAX / 4u) ||
                (uint64_t)ext_words * 4ull > r->size - pos) {
               kh_vk_region_unpin(r);
               return;
            }
            total_bytes = ext_words * 4u;
            body = r->ptr + pos + 8u;
            body_bytes = total_bytes - 8u;
         } else {
            total_bytes = words * 4u;
            if (__builtin_expect((uint64_t)total_bytes > r->size - pos, 0)) {
               kh_vk_region_unpin(r);
               return;
            }
            body = r->ptr + pos + 4u;
            body_bytes = total_bytes - 4u;
         }

         /* Copy into local scratch buffer for safe single-read access. */
         uint8_t *heap_rec = NULL;
         uint8_t *rec = stack_rec;
         uint32_t rec_len = 4u + body_bytes;
         if (__builtin_expect(!extended && total_bytes <= 64u, 1)) {
            uint32_t *dst32 = (uint32_t *)stack_rec;
            const uint32_t *src32 = (const uint32_t *)(r->ptr + pos);
            dst32[0] = hdr;
            for (uint32_t wi = 1u; wi < words; wi++)
               dst32[wi] = src32[wi];
         } else {
            if (__builtin_expect(rec_len > sizeof(stack_rec), 0)) {
               heap_rec = malloc(rec_len);
               if (!heap_rec) {
                  kh_vk_region_unpin(r);
                  return;
               }
               rec = heap_rec;
            }
            memcpy(rec, &hdr, 4);
            if (body_bytes)
               memcpy(rec + 4u, body, body_bytes);
         }
         pos += total_bytes;

         uint32_t rec_words = rec_len / 4u;
         switch ((enum kvk_cmd_op)op) {
         case KVK_CMD_JUMP:
            if (rec_len >= sizeof(struct kvk_cmd_jump)) {
               struct kvk_cmd_jump j;
               memcpy(&j, rec, sizeof(j));
               cur = j.next;
               jumped = true;
            }
            break;

         case KVK_CMD_CALL_SECONDARY:
            if (rec_len >= sizeof(struct kvk_cmd_jump)) {
               struct kvk_cmd_jump j;
               memcpy(&j, rec, sizeof(j));
               kvk_replay_cb_chain(vk, hdev, cb, j.next, depth + 1u, rst);
            }
            break;

         case KVK_CMD_BIND_PIPELINE:
            if (rec_len >= sizeof(struct kvk_cmd_bind_pipeline)) {
               struct kvk_cmd_bind_pipeline cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               VkPipelineBindPoint bp = (VkPipelineBindPoint)arg;
               struct kvk_host_obj *po = kvk_obj_get(vk, cmd.pipe_id, KVK_OBJ_PIPELINE);
               if (po && kvk_pipe_wait(vk, po, cmd.pipe_id) && po->vk_handle) {
                  if (bp == VK_PIPELINE_BIND_POINT_GRAPHICS)
                     rst->gfx_pipe_invalid = false;
                  else if (bp == VK_PIPELINE_BIND_POINT_COMPUTE)
                     rst->cs_pipe_invalid = false;
                  hdev->fn.CmdBindPipeline(cb, bp, (VkPipeline)(uintptr_t)po->vk_handle);
               } else {
                  if (bp == VK_PIPELINE_BIND_POINT_GRAPHICS)
                     rst->gfx_pipe_invalid = true;
                  else if (bp == VK_PIPELINE_BIND_POINT_COMPUTE)
                     rst->cs_pipe_invalid = true;
                  if (vk->bad_bind_logs < 32u) {
                     vk->bad_bind_logs++;
                     kh_log(vk->ctx->host, KOSM_HOST_LOG_WARN,
                            "ctx %u: CmdBindPipeline(id=%u, bp=%u) failed/missing — suppressing dependent draws",
                            vk->ctx->index, cmd.pipe_id, (unsigned)bp);
                  }
               }
            }
            break;

         case KVK_CMD_BIND_DESC_SETS:
            if (rec_len >= sizeof(struct kvk_cmd_bind_ds)) {
               struct kvk_cmd_bind_ds cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               size_t need = sizeof(cmd) + (size_t)cmd.set_count * 4u + (size_t)cmd.dyn_count * 4u;
               struct kvk_host_obj *lo = kvk_obj_get(vk, cmd.layout_id, KVK_OBJ_PIPELINE_LAYOUT);
               if (lo && need <= rec_len && cmd.set_count <= 32) {
                  VkDescriptorSet sets[32];
                  const uint8_t *sp = rec + sizeof(cmd);
                  for (uint32_t i = 0; i < cmd.set_count; i++) {
                     uint32_t sid;
                     memcpy(&sid, sp + i * 4u, 4);
                     struct kvk_host_obj *so = kvk_obj_get(vk, sid, KVK_OBJ_DESC_SET);
                     sets[i] = so ? (VkDescriptorSet)(uintptr_t)so->vk_handle : VK_NULL_HANDLE;
                  }
                  const uint32_t *dyns = (const uint32_t *)(sp + (size_t)cmd.set_count * 4u);
                  hdev->fn.CmdBindDescriptorSets(cb, (VkPipelineBindPoint)arg,
                                                 (VkPipelineLayout)(uintptr_t)lo->vk_handle,
                                                 cmd.first_set, cmd.set_count, sets,
                                                 cmd.dyn_count, cmd.dyn_count ? dyns : NULL);
               }
            }
            break;

         case KVK_CMD_BIND_VERTEX_BUFFERS: {
            uint32_t first_b = arg & 0x1fu;
            uint32_t count = arg >> 5;
            if (count > 0 && count <= 32 &&
                4u + (size_t)count * sizeof(struct kvk_cmd_vb_entry) <= rec_len) {
               VkBuffer bufs[32];
               VkDeviceSize offs[32];
               const uint8_t *ep = rec + 4u;
               for (uint32_t i = 0; i < count; i++) {
                  struct kvk_cmd_vb_entry ve;
                  memcpy(&ve, ep + i * sizeof(ve), sizeof(ve));
                  struct kvk_host_obj *bo = ve.buf_id ? kvk_obj_get(vk, ve.buf_id, KVK_OBJ_BUFFER) : NULL;
                  bufs[i] = bo ? (VkBuffer)(uintptr_t)bo->vk_handle : VK_NULL_HANDLE;
                  offs[i] = kosm_u64_get(ve.offset);
               }
               hdev->fn.CmdBindVertexBuffers(cb, first_b, count, bufs, offs);
            }
            break;
         }

         case KVK_CMD_BIND_INDEX_BUFFER:
            if (rec_len >= sizeof(struct kvk_cmd_bind_ib)) {
               struct kvk_cmd_bind_ib cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *bo = kvk_obj_get(vk, cmd.buf_id, KVK_OBJ_BUFFER);
               if (bo)
                  hdev->fn.CmdBindIndexBuffer(cb, (VkBuffer)(uintptr_t)bo->vk_handle,
                                              kosm_u64_get(cmd.offset), (VkIndexType)arg);
            }
            break;

         case KVK_CMD_SET_VIEWPORT: {
            uint32_t first_v = arg & 0x1fu;
            uint32_t count = arg >> 5;
            if (count > 0 && count <= 32 &&
                4u + (size_t)count * sizeof(struct kvk_viewport) <= rec_len) {
               VkViewport vps[32];
               const uint8_t *vp = rec + 4u;
               for (uint32_t i = 0; i < count; i++) {
                  struct kvk_viewport kv;
                  memcpy(&kv, vp + i * sizeof(kv), sizeof(kv));
                  vps[i] = (VkViewport){ kv.x, kv.y, kv.width, kv.height, kv.min_depth, kv.max_depth };
               }
               hdev->fn.CmdSetViewport(cb, first_v, count, vps);
            }
            break;
         }

         case KVK_CMD_SET_SCISSOR: {
            uint32_t first_s = arg & 0x1fu;
            uint32_t count = arg >> 5;
            if (count > 0 && count <= 32 &&
                4u + (size_t)count * sizeof(struct kvk_rect2d) <= rec_len) {
               VkRect2D scs[32];
               const uint8_t *sp = rec + 4u;
               for (uint32_t i = 0; i < count; i++) {
                  struct kvk_rect2d ks;
                  memcpy(&ks, sp + i * sizeof(ks), sizeof(ks));
                  scs[i] = (VkRect2D){ { ks.x, ks.y }, { ks.width, ks.height } };
               }
               hdev->fn.CmdSetScissor(cb, first_s, count, scs);
            }
            break;
         }

         case KVK_CMD_PUSH_CONSTANTS:
            if (rec_len >= sizeof(struct kvk_cmd_push_constants)) {
               struct kvk_cmd_push_constants cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *lo = kvk_obj_get(vk, cmd.layout_id, KVK_OBJ_PIPELINE_LAYOUT);
               if (lo && sizeof(cmd) + cmd.size <= rec_len)
                  hdev->fn.CmdPushConstants(cb, (VkPipelineLayout)(uintptr_t)lo->vk_handle,
                                            cmd.stage_flags, cmd.offset, cmd.size,
                                            rec + sizeof(cmd));
            }
            break;

         case KVK_CMD_BEGIN_RENDER_PASS:
            if (rec_len >= sizeof(struct kvk_cmd_begin_rp)) {
               struct kvk_cmd_begin_rp cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *rpo = kvk_obj_get(vk, cmd.rp_id, KVK_OBJ_RENDER_PASS);
               struct kvk_host_obj *fbo = kvk_obj_get(vk, cmd.fb_id, KVK_OBJ_FRAMEBUFFER);
               if (rpo && fbo &&
                   sizeof(cmd) + (size_t)cmd.clear_count * sizeof(struct kvk_clear_value) <= rec_len) {
                  VkClearValue stack_cv[16];
                  VkClearValue *cvs = stack_cv;
                  if (cmd.clear_count > 16)
                     cvs = calloc(cmd.clear_count, sizeof(*cvs));
                  if (cvs) {
                     for (uint32_t i = 0; i < cmd.clear_count; i++)
                        memcpy(&cvs[i], rec + sizeof(cmd) + i * sizeof(struct kvk_clear_value), 16);
                     VkRenderPassBeginInfo rpbi = {
                        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                        .renderPass = (VkRenderPass)(uintptr_t)rpo->vk_handle,
                        .framebuffer = (VkFramebuffer)(uintptr_t)fbo->vk_handle,
                        .renderArea = { { cmd.area.x, cmd.area.y }, { cmd.area.width, cmd.area.height } },
                        .clearValueCount = cmd.clear_count,
                        .pClearValues = cmd.clear_count ? cvs : NULL,
                     };
                     VkSubpassContents eff_contents =
                        ((VkSubpassContents)arg == VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS)
                           ? VK_SUBPASS_CONTENTS_INLINE
                           : (VkSubpassContents)arg;
                     hdev->fn.CmdBeginRenderPass(cb, &rpbi, eff_contents);
                     if (cvs != stack_cv)
                        free(cvs);
                  }
               }
            }
            break;

         case KVK_CMD_NEXT_SUBPASS: {
            VkSubpassContents eff_contents =
               ((VkSubpassContents)arg == VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS)
                  ? VK_SUBPASS_CONTENTS_INLINE
                  : (VkSubpassContents)arg;
            hdev->fn.CmdNextSubpass(cb, eff_contents);
            break;
         }

         case KVK_CMD_END_RENDER_PASS:
            hdev->fn.CmdEndRenderPass(cb);
            break;

         case KVK_CMD_BEGIN_RENDERING:
            if (rec_len >= sizeof(struct kvk_cmd_begin_rendering) && hdev->fn.CmdBeginRendering) {
               struct kvk_cmd_begin_rendering cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               uint32_t natts = (uint32_t)cmd.color_count +
                                (cmd.has_depth ? 1u : 0u) +
                                (cmd.has_stencil ? 1u : 0u);
               if (cmd.color_count <= 16 &&
                   sizeof(cmd) + (size_t)natts * sizeof(struct kvk_rendering_att) <= rec_len) {
                  VkRenderingAttachmentInfo cols[16];
                  VkRenderingAttachmentInfo depth_att = {0}, stencil_att = {0};
                  const uint8_t *ap = rec + sizeof(cmd);
                  for (uint32_t i = 0; i < natts; i++) {
                     struct kvk_rendering_att ka;
                     memcpy(&ka, ap, sizeof(ka));
                     ap += sizeof(ka);
                     struct kvk_host_obj *vo =
                        ka.image_view_id ? kvk_obj_get(vk, ka.image_view_id, KVK_OBJ_IMAGE_VIEW) : NULL;
                     struct kvk_host_obj *rvo =
                        ka.resolve_view_id ? kvk_obj_get(vk, ka.resolve_view_id, KVK_OBJ_IMAGE_VIEW) : NULL;
                     VkRenderingAttachmentInfo ai = {
                        .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
                        .imageView = vo ? (VkImageView)(uintptr_t)vo->vk_handle : VK_NULL_HANDLE,
                        .imageLayout = (VkImageLayout)ka.image_layout,
                        .resolveMode = (VkResolveModeFlagBits)ka.resolve_mode,
                        .resolveImageView = rvo ? (VkImageView)(uintptr_t)rvo->vk_handle : VK_NULL_HANDLE,
                        .resolveImageLayout = (VkImageLayout)ka.resolve_layout,
                        .loadOp = (VkAttachmentLoadOp)ka.load_op,
                        .storeOp = (VkAttachmentStoreOp)ka.store_op,
                     };
                     memcpy(&ai.clearValue, &ka.clear_value, 16);
                     if (i < cmd.color_count)
                        cols[i] = ai;
                     else if (cmd.has_depth && i == cmd.color_count)
                        depth_att = ai;
                     else
                        stencil_att = ai;
                  }
                  VkRenderingInfo ri = {
                     .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
                     .flags = cmd.flags & ~VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT,
                     .renderArea = { { cmd.area.x, cmd.area.y }, { cmd.area.width, cmd.area.height } },
                     .layerCount = cmd.layer_count,
                     .viewMask = cmd.view_mask,
                     .colorAttachmentCount = cmd.color_count,
                     .pColorAttachments = cmd.color_count ? cols : NULL,
                     .pDepthAttachment = cmd.has_depth ? &depth_att : NULL,
                     .pStencilAttachment = cmd.has_stencil ? &stencil_att : NULL,
                  };
                  hdev->fn.CmdBeginRendering(cb, &ri);
                  rst->cur_view_count = cmd.view_mask ? (uint32_t)__builtin_popcount(cmd.view_mask) : 1u;
               }
            }
            break;

         case KVK_CMD_END_RENDERING:
            if (hdev->fn.CmdEndRendering)
               hdev->fn.CmdEndRendering(cb);
            rst->cur_view_count = 1u;
            break;

         case KVK_CMD_DRAW:
            if (!rst->gfx_pipe_invalid && rec_len >= sizeof(struct kvk_cmd_draw)) {
               struct kvk_cmd_draw cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               hdev->fn.CmdDraw(cb, cmd.vertex_count, cmd.instance_count,
                                cmd.first_vertex, cmd.first_instance);
            }
            break;

         case KVK_CMD_DRAW_INDEXED:
            if (!rst->gfx_pipe_invalid && rec_len >= sizeof(struct kvk_cmd_draw_indexed)) {
               struct kvk_cmd_draw_indexed cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               hdev->fn.CmdDrawIndexed(cb, cmd.index_count, cmd.instance_count,
                                       cmd.first_index, cmd.vertex_offset, cmd.first_instance);
            }
            break;

         case KVK_CMD_DRAW_INDIRECT:
            if (!rst->gfx_pipe_invalid && rec_len >= sizeof(struct kvk_cmd_draw_indirect)) {
               struct kvk_cmd_draw_indirect cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *bo = kvk_obj_get(vk, cmd.buf_id, KVK_OBJ_BUFFER);
               if (bo)
                  hdev->fn.CmdDrawIndirect(cb, (VkBuffer)(uintptr_t)bo->vk_handle,
                                           kosm_u64_get(cmd.offset), cmd.draw_count, cmd.stride);
            }
            break;

         case KVK_CMD_DRAW_INDEXED_INDIRECT:
            if (!rst->gfx_pipe_invalid && rec_len >= sizeof(struct kvk_cmd_draw_indirect)) {
               struct kvk_cmd_draw_indirect cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *bo = kvk_obj_get(vk, cmd.buf_id, KVK_OBJ_BUFFER);
               if (bo)
                  hdev->fn.CmdDrawIndexedIndirect(cb, (VkBuffer)(uintptr_t)bo->vk_handle,
                                                  kosm_u64_get(cmd.offset), cmd.draw_count, cmd.stride);
            }
            break;

         case KVK_CMD_DISPATCH:
            if (!rst->cs_pipe_invalid && rec_len >= sizeof(struct kvk_cmd_dispatch)) {
               struct kvk_cmd_dispatch cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               hdev->fn.CmdDispatch(cb, cmd.x, cmd.y, cmd.z);
            }
            break;

         case KVK_CMD_DISPATCH_INDIRECT:
            if (!rst->cs_pipe_invalid && rec_len >= sizeof(struct kvk_cmd_dispatch_indirect)) {
               struct kvk_cmd_dispatch_indirect cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *bo = kvk_obj_get(vk, cmd.buf_id, KVK_OBJ_BUFFER);
               if (bo)
                  hdev->fn.CmdDispatchIndirect(cb, (VkBuffer)(uintptr_t)bo->vk_handle,
                                               kosm_u64_get(cmd.offset));
            }
            break;

         case KVK_CMD_COPY_BUFFER:
            if (rec_len >= sizeof(struct kvk_cmd_copy_buffer)) {
               struct kvk_cmd_copy_buffer cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *so = kvk_obj_get(vk, cmd.src_buf, KVK_OBJ_BUFFER);
               struct kvk_host_obj *do_ = kvk_obj_get(vk, cmd.dst_buf, KVK_OBJ_BUFFER);
               if (so && do_ && cmd.count > 0 &&
                   sizeof(cmd) + (size_t)cmd.count * sizeof(struct kvk_buf_copy) <= rec_len) {
                  VkBufferCopy stack_bc[16];
                  VkBufferCopy *bcs = cmd.count <= 16 ? stack_bc : calloc(cmd.count, sizeof(*bcs));
                  if (bcs) {
                     const uint8_t *rp = rec + sizeof(cmd);
                     for (uint32_t i = 0; i < cmd.count; i++) {
                        struct kvk_buf_copy kc;
                        memcpy(&kc, rp + i * sizeof(kc), sizeof(kc));
                        bcs[i].srcOffset = kosm_u64_get(kc.src_offset);
                        bcs[i].dstOffset = kosm_u64_get(kc.dst_offset);
                        bcs[i].size = kosm_u64_get(kc.size);
                     }
                     hdev->fn.CmdCopyBuffer(cb, (VkBuffer)(uintptr_t)so->vk_handle,
                                            (VkBuffer)(uintptr_t)do_->vk_handle, cmd.count, bcs);
                     if (bcs != stack_bc)
                        free(bcs);
                  }
               }
            }
            break;

         case KVK_CMD_COPY_IMAGE:
            if (rec_len >= sizeof(struct kvk_cmd_copy_image)) {
               struct kvk_cmd_copy_image cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *so = kvk_obj_get(vk, cmd.src_img, KVK_OBJ_IMAGE);
               struct kvk_host_obj *do_ = kvk_obj_get(vk, cmd.dst_img, KVK_OBJ_IMAGE);
               if (so && do_ && cmd.count > 0 &&
                   sizeof(cmd) + (size_t)cmd.count * sizeof(struct kvk_img_copy) <= rec_len) {
                  VkImageCopy stack_ic[8];
                  VkImageCopy *ics = cmd.count <= 8 ? stack_ic : calloc(cmd.count, sizeof(*ics));
                  if (ics) {
                     const uint8_t *rp = rec + sizeof(cmd);
                     for (uint32_t i = 0; i < cmd.count; i++) {
                        struct kvk_img_copy kc;
                        memcpy(&kc, rp + i * sizeof(kc), sizeof(kc));
                        ics[i].srcSubresource = (VkImageSubresourceLayers){
                           kc.src_subresource.aspect_mask, kc.src_subresource.mip_level,
                           kc.src_subresource.base_array_layer, kc.src_subresource.layer_count,
                        };
                        ics[i].srcOffset = (VkOffset3D){ kc.src_x, kc.src_y, kc.src_z };
                        ics[i].dstSubresource = (VkImageSubresourceLayers){
                           kc.dst_subresource.aspect_mask, kc.dst_subresource.mip_level,
                           kc.dst_subresource.base_array_layer, kc.dst_subresource.layer_count,
                        };
                        ics[i].dstOffset = (VkOffset3D){ kc.dst_x, kc.dst_y, kc.dst_z };
                        ics[i].extent = (VkExtent3D){ kc.extent_w, kc.extent_h, kc.extent_d };
                     }
                     hdev->fn.CmdCopyImage(cb, (VkImage)(uintptr_t)so->vk_handle,
                                           (VkImageLayout)cmd.src_layout,
                                           (VkImage)(uintptr_t)do_->vk_handle,
                                           (VkImageLayout)cmd.dst_layout, cmd.count, ics);
                     if (ics != stack_ic)
                        free(ics);
                  }
               }
            }
            break;

         case KVK_CMD_BLIT_IMAGE:
            if (rec_len >= sizeof(struct kvk_cmd_blit_image)) {
               struct kvk_cmd_blit_image cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *so = kvk_obj_get(vk, cmd.src_img, KVK_OBJ_IMAGE);
               struct kvk_host_obj *do_ = kvk_obj_get(vk, cmd.dst_img, KVK_OBJ_IMAGE);
               if (so && do_ && cmd.count > 0 &&
                   sizeof(cmd) + (size_t)cmd.count * sizeof(struct kvk_img_blit) <= rec_len) {
                  VkImageBlit stack_ib[8];
                  VkImageBlit *ibs = cmd.count <= 8 ? stack_ib : calloc(cmd.count, sizeof(*ibs));
                  if (ibs) {
                     const uint8_t *rp = rec + sizeof(cmd);
                     for (uint32_t i = 0; i < cmd.count; i++) {
                        struct kvk_img_blit kb;
                        memcpy(&kb, rp + i * sizeof(kb), sizeof(kb));
                        ibs[i].srcSubresource = (VkImageSubresourceLayers){
                           kb.src_subresource.aspect_mask, kb.src_subresource.mip_level,
                           kb.src_subresource.base_array_layer, kb.src_subresource.layer_count,
                        };
                        ibs[i].srcOffsets[0] = (VkOffset3D){ kb.src_off[0][0], kb.src_off[0][1], kb.src_off[0][2] };
                        ibs[i].srcOffsets[1] = (VkOffset3D){ kb.src_off[1][0], kb.src_off[1][1], kb.src_off[1][2] };
                        ibs[i].dstSubresource = (VkImageSubresourceLayers){
                           kb.dst_subresource.aspect_mask, kb.dst_subresource.mip_level,
                           kb.dst_subresource.base_array_layer, kb.dst_subresource.layer_count,
                        };
                        ibs[i].dstOffsets[0] = (VkOffset3D){ kb.dst_off[0][0], kb.dst_off[0][1], kb.dst_off[0][2] };
                        ibs[i].dstOffsets[1] = (VkOffset3D){ kb.dst_off[1][0], kb.dst_off[1][1], kb.dst_off[1][2] };
                     }
                     hdev->fn.CmdBlitImage(cb, (VkImage)(uintptr_t)so->vk_handle,
                                           (VkImageLayout)cmd.src_layout,
                                           (VkImage)(uintptr_t)do_->vk_handle,
                                           (VkImageLayout)cmd.dst_layout,
                                           cmd.count, ibs, (VkFilter)arg);
                     if (ibs != stack_ib)
                        free(ibs);
                  }
               }
            }
            break;

         case KVK_CMD_COPY_BUFFER_TO_IMAGE:
         case KVK_CMD_COPY_IMAGE_TO_BUFFER:
            if (rec_len >= sizeof(struct kvk_cmd_copy_buf_img)) {
               struct kvk_cmd_copy_buf_img cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *bo = kvk_obj_get(vk, cmd.buf_id, KVK_OBJ_BUFFER);
               struct kvk_host_obj *io = kvk_obj_get(vk, cmd.img_id, KVK_OBJ_IMAGE);
               if (bo && io && cmd.count > 0 &&
                   sizeof(cmd) + (size_t)cmd.count * sizeof(struct kvk_buf_img_copy) <= rec_len) {
                  VkBufferImageCopy stack_bic[8];
                  VkBufferImageCopy *bics =
                     cmd.count <= 8 ? stack_bic : calloc(cmd.count, sizeof(*bics));
                  if (bics) {
                     const uint8_t *rp = rec + sizeof(cmd);
                     for (uint32_t i = 0; i < cmd.count; i++) {
                        struct kvk_buf_img_copy kc;
                        memcpy(&kc, rp + i * sizeof(kc), sizeof(kc));
                        bics[i].bufferOffset = kosm_u64_get(kc.buffer_offset);
                        bics[i].bufferRowLength = kc.buffer_row_length;
                        bics[i].bufferImageHeight = kc.buffer_image_height;
                        bics[i].imageSubresource = (VkImageSubresourceLayers){
                           kc.subresource.aspect_mask, kc.subresource.mip_level,
                           kc.subresource.base_array_layer, kc.subresource.layer_count,
                        };
                        bics[i].imageOffset = (VkOffset3D){ kc.offset_x, kc.offset_y, kc.offset_z };
                        bics[i].imageExtent = (VkExtent3D){ kc.extent_w, kc.extent_h, kc.extent_d };
                     }
                     if (op == KVK_CMD_COPY_BUFFER_TO_IMAGE)
                        hdev->fn.CmdCopyBufferToImage(cb, (VkBuffer)(uintptr_t)bo->vk_handle,
                                                      (VkImage)(uintptr_t)io->vk_handle,
                                                      (VkImageLayout)cmd.img_layout, cmd.count, bics);
                     else
                        hdev->fn.CmdCopyImageToBuffer(cb, (VkImage)(uintptr_t)io->vk_handle,
                                                      (VkImageLayout)cmd.img_layout,
                                                      (VkBuffer)(uintptr_t)bo->vk_handle,
                                                      cmd.count, bics);
                     if (bics != stack_bic)
                        free(bics);
                  }
               }
            }
            break;

         case KVK_CMD_CLEAR_COLOR_IMAGE:
            if (rec_len >= sizeof(struct kvk_cmd_clear_color)) {
               struct kvk_cmd_clear_color cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *io = kvk_obj_get(vk, cmd.img_id, KVK_OBJ_IMAGE);
               if (io && cmd.range_count > 0 &&
                   sizeof(cmd) + (size_t)cmd.range_count * sizeof(struct kvk_subres_range) <= rec_len) {
                  VkClearColorValue cv;
                  memcpy(&cv, &cmd.color, 16);
                  VkImageSubresourceRange stack_sr[8];
                  VkImageSubresourceRange *srs =
                     cmd.range_count <= 8 ? stack_sr : calloc(cmd.range_count, sizeof(*srs));
                  if (srs) {
                     const uint8_t *rp = rec + sizeof(cmd);
                     for (uint32_t i = 0; i < cmd.range_count; i++) {
                        struct kvk_subres_range ks;
                        memcpy(&ks, rp + i * sizeof(ks), sizeof(ks));
                        srs[i] = (VkImageSubresourceRange){
                           ks.aspect_mask, ks.base_mip_level, ks.level_count,
                           ks.base_array_layer, ks.layer_count,
                        };
                     }
                     hdev->fn.CmdClearColorImage(cb, (VkImage)(uintptr_t)io->vk_handle,
                                                 (VkImageLayout)cmd.img_layout, &cv,
                                                 cmd.range_count, srs);
                     if (srs != stack_sr)
                        free(srs);
                  }
               }
            }
            break;

         case KVK_CMD_CLEAR_DEPTH_STENCIL:
            if (rec_len >= sizeof(struct kvk_cmd_clear_color)) {
               struct kvk_cmd_clear_color cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *io = kvk_obj_get(vk, cmd.img_id, KVK_OBJ_IMAGE);
               if (io && cmd.range_count > 0 &&
                   sizeof(cmd) + (size_t)cmd.range_count * sizeof(struct kvk_subres_range) <= rec_len) {
                  VkClearDepthStencilValue dsv;
                  memcpy(&dsv.depth, &cmd.color.u32[0], 4);
                  dsv.stencil = cmd.color.u32[1];
                  VkImageSubresourceRange stack_sr[8];
                  VkImageSubresourceRange *srs =
                     cmd.range_count <= 8 ? stack_sr : calloc(cmd.range_count, sizeof(*srs));
                  if (srs) {
                     const uint8_t *rp = rec + sizeof(cmd);
                     for (uint32_t i = 0; i < cmd.range_count; i++) {
                        struct kvk_subres_range ks;
                        memcpy(&ks, rp + i * sizeof(ks), sizeof(ks));
                        srs[i] = (VkImageSubresourceRange){
                           ks.aspect_mask, ks.base_mip_level, ks.level_count,
                           ks.base_array_layer, ks.layer_count,
                        };
                     }
                     hdev->fn.CmdClearDepthStencilImage(cb, (VkImage)(uintptr_t)io->vk_handle,
                                                        (VkImageLayout)cmd.img_layout, &dsv,
                                                        cmd.range_count, srs);
                     if (srs != stack_sr)
                        free(srs);
                  }
               }
            }
            break;

         case KVK_CMD_FILL_BUFFER:
            if (rec_len >= sizeof(struct kvk_cmd_fill_buffer)) {
               struct kvk_cmd_fill_buffer cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *bo = kvk_obj_get(vk, cmd.buf_id, KVK_OBJ_BUFFER);
               if (bo)
                  hdev->fn.CmdFillBuffer(cb, (VkBuffer)(uintptr_t)bo->vk_handle,
                                         kosm_u64_get(cmd.offset), kosm_u64_get(cmd.size), cmd.data);
            }
            break;

         case KVK_CMD_UPDATE_BUFFER:
            if (rec_len >= sizeof(struct kvk_cmd_update_buffer)) {
               struct kvk_cmd_update_buffer cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *bo = kvk_obj_get(vk, cmd.buf_id, KVK_OBJ_BUFFER);
               if (bo && sizeof(cmd) + cmd.data_size <= rec_len)
                  hdev->fn.CmdUpdateBuffer(cb, (VkBuffer)(uintptr_t)bo->vk_handle,
                                           kosm_u64_get(cmd.offset), cmd.data_size,
                                           rec + sizeof(cmd));
            }
            break;

         case KVK_CMD_PIPELINE_BARRIER:
            if (rec_len >= sizeof(struct kvk_cmd_pipeline_barrier)) {
               struct kvk_cmd_pipeline_barrier cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               size_t need = sizeof(cmd) +
                             (size_t)cmd.mem_count * sizeof(struct kvk_mem_barrier) +
                             (size_t)cmd.buf_count * sizeof(struct kvk_buf_barrier) +
                             (size_t)cmd.img_count * sizeof(struct kvk_img_barrier);
               if (need <= rec_len) {
                  VkMemoryBarrier *mbs = cmd.mem_count ? calloc(cmd.mem_count, sizeof(*mbs)) : NULL;
                  VkBufferMemoryBarrier *bbs =
                     cmd.buf_count ? calloc(cmd.buf_count, sizeof(*bbs)) : NULL;
                  VkImageMemoryBarrier *ibs =
                     cmd.img_count ? calloc(cmd.img_count, sizeof(*ibs)) : NULL;
                  if ((!cmd.mem_count || mbs) && (!cmd.buf_count || bbs) && (!cmd.img_count || ibs)) {
                     const uint8_t *bp = rec + sizeof(cmd);
                     for (uint32_t i = 0; i < cmd.mem_count; i++) {
                        struct kvk_mem_barrier km;
                        memcpy(&km, bp, sizeof(km));
                        bp += sizeof(km);
                        mbs[i].sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                        mbs[i].srcAccessMask = km.src_access;
                        mbs[i].dstAccessMask = km.dst_access;
                     }
                     uint32_t vb = 0;
                     for (uint32_t i = 0; i < cmd.buf_count; i++) {
                        struct kvk_buf_barrier kb;
                        memcpy(&kb, bp, sizeof(kb));
                        bp += sizeof(kb);
                        struct kvk_host_obj *bo = kvk_obj_get(vk, kb.buf_id, KVK_OBJ_BUFFER);
                        if (bo) {
                           bbs[vb].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                           bbs[vb].srcAccessMask = kb.src_access;
                           bbs[vb].dstAccessMask = kb.dst_access;
                           bbs[vb].srcQueueFamilyIndex = kb.src_queue_family;
                           bbs[vb].dstQueueFamilyIndex = kb.dst_queue_family;
                           bbs[vb].buffer = (VkBuffer)(uintptr_t)bo->vk_handle;
                           bbs[vb].offset = kosm_u64_get(kb.offset);
                           bbs[vb].size = kosm_u64_get(kb.size);
                           vb++;
                        }
                     }
                     uint32_t vi = 0;
                     for (uint32_t i = 0; i < cmd.img_count; i++) {
                        struct kvk_img_barrier ki;
                        memcpy(&ki, bp, sizeof(ki));
                        bp += sizeof(ki);
                        struct kvk_host_obj *io = kvk_obj_get(vk, ki.img_id, KVK_OBJ_IMAGE);
                        if (io) {
                           ibs[vi].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                           ibs[vi].srcAccessMask = ki.src_access;
                           ibs[vi].dstAccessMask = ki.dst_access;
                           ibs[vi].oldLayout = (VkImageLayout)ki.old_layout;
                           ibs[vi].newLayout = (VkImageLayout)ki.new_layout;
                           ibs[vi].srcQueueFamilyIndex = ki.src_queue_family;
                           ibs[vi].dstQueueFamilyIndex = ki.dst_queue_family;
                           ibs[vi].image = (VkImage)(uintptr_t)io->vk_handle;
                           ibs[vi].subresourceRange = (VkImageSubresourceRange){
                              ki.aspect_mask, ki.base_mip_level, ki.level_count,
                              ki.base_array_layer, ki.layer_count,
                           };
                           vi++;
                        }
                     }
                     hdev->fn.CmdPipelineBarrier(cb, cmd.src_stage_mask, cmd.dst_stage_mask,
                                                 cmd.dep_flags, cmd.mem_count, mbs, vb, bbs, vi, ibs);
                  }
                  free(mbs);
                  free(bbs);
                  free(ibs);
               }
            }
            break;

         case KVK_CMD_SET_LINE_WIDTH:
            if (rec_words >= 2) {
               float w;
               memcpy(&w, rec + 4u, 4);
               hdev->fn.CmdSetLineWidth(cb, w);
            }
            break;

         case KVK_CMD_SET_DEPTH_BIAS:
            if (rec_words >= 4) {
               float f[3];
               memcpy(f, rec + 4u, 12);
               hdev->fn.CmdSetDepthBias(cb, f[0], f[1], f[2]);
            }
            break;

         case KVK_CMD_SET_BLEND_CONSTANTS:
            if (rec_words >= 5) {
               float f[4];
               memcpy(f, rec + 4u, 16);
               hdev->fn.CmdSetBlendConstants(cb, f);
            }
            break;

         case KVK_CMD_SET_DEPTH_BOUNDS:
            if (rec_words >= 3) {
               float f[2];
               memcpy(f, rec + 4u, 8);
               hdev->fn.CmdSetDepthBounds(cb, f[0], f[1]);
            }
            break;

         case KVK_CMD_SET_STENCIL_COMPARE_MASK:
            if (rec_words == 2) {
               uint32_t m;
               memcpy(&m, rec + 4u, 4);
               hdev->fn.CmdSetStencilCompareMask(cb, arg, m);
            } else if (rec_words >= 3) {
               uint32_t fm, m;
               memcpy(&fm, rec + 4u, 4);
               memcpy(&m, rec + 8u, 4);
               hdev->fn.CmdSetStencilCompareMask(cb, fm, m);
            }
            break;

         case KVK_CMD_SET_STENCIL_WRITE_MASK:
            if (rec_words == 2) {
               uint32_t m;
               memcpy(&m, rec + 4u, 4);
               hdev->fn.CmdSetStencilWriteMask(cb, arg, m);
            } else if (rec_words >= 3) {
               uint32_t fm, m;
               memcpy(&fm, rec + 4u, 4);
               memcpy(&m, rec + 8u, 4);
               hdev->fn.CmdSetStencilWriteMask(cb, fm, m);
            }
            break;

         case KVK_CMD_SET_STENCIL_REFERENCE:
            if (rec_words == 2) {
               uint32_t ref;
               memcpy(&ref, rec + 4u, 4);
               hdev->fn.CmdSetStencilReference(cb, arg, ref);
            } else if (rec_words >= 3) {
               uint32_t fm, ref;
               memcpy(&fm, rec + 4u, 4);
               memcpy(&ref, rec + 8u, 4);
               hdev->fn.CmdSetStencilReference(cb, fm, ref);
            }
            break;

         case KVK_CMD_SET_CULL_MODE:
            if (hdev->fn.CmdSetCullMode) {
               uint32_t cm = arg;
               if (rec_words >= 2)
                  memcpy(&cm, rec + 4u, 4);
               hdev->fn.CmdSetCullMode(cb, cm);
            }
            break;

         case KVK_CMD_SET_FRONT_FACE:
            if (hdev->fn.CmdSetFrontFace) {
               uint32_t ff = arg;
               if (rec_words >= 2)
                  memcpy(&ff, rec + 4u, 4);
               hdev->fn.CmdSetFrontFace(cb, (VkFrontFace)ff);
            }
            break;

         case KVK_CMD_SET_PRIMITIVE_TOPOLOGY:
            if (hdev->fn.CmdSetPrimitiveTopology) {
               uint32_t pt = arg;
               if (rec_words >= 2)
                  memcpy(&pt, rec + 4u, 4);
               hdev->fn.CmdSetPrimitiveTopology(cb, (VkPrimitiveTopology)pt);
            }
            break;

         case KVK_CMD_RESET_QUERY_POOL:
            if (rec_len >= sizeof(struct kvk_cmd_query)) {
               struct kvk_cmd_query cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *qo = kvk_obj_get(vk, cmd.pool_id, KVK_OBJ_QUERY_POOL);
               if (qo)
                  hdev->fn.CmdResetQueryPool(cb, (VkQueryPool)(uintptr_t)qo->vk_handle,
                                             cmd.first_query, cmd.count_or_stage);
            }
            break;

         case KVK_CMD_BEGIN_QUERY:
            if (rec_len >= sizeof(struct kvk_cmd_query)) {
               struct kvk_cmd_query cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *qo = kvk_obj_get(vk, cmd.pool_id, KVK_OBJ_QUERY_POOL);
               if (qo)
                  hdev->fn.CmdBeginQuery(cb, (VkQueryPool)(uintptr_t)qo->vk_handle,
                                         cmd.first_query, arg ? arg : cmd.count_or_stage);
            }
            break;

         case KVK_CMD_END_QUERY:
            if (rec_len >= sizeof(struct kvk_cmd_query)) {
               struct kvk_cmd_query cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *qo = kvk_obj_get(vk, cmd.pool_id, KVK_OBJ_QUERY_POOL);
               if (qo) {
                  hdev->fn.CmdEndQuery(cb, (VkQueryPool)(uintptr_t)qo->vk_handle, cmd.first_query);
                  kvk_hq_note_query_write(rst->hq, (struct kvk_host_query_pool *)qo->extra,
                                          cmd.first_query,
                                          rst->cur_view_count ? rst->cur_view_count : 1u);
               }
            }
            break;

         case KVK_CMD_WRITE_TIMESTAMP:
            if (rec_len >= sizeof(struct kvk_cmd_query)) {
               struct kvk_cmd_query cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *qo = kvk_obj_get(vk, cmd.pool_id, KVK_OBJ_QUERY_POOL);
               if (qo) {
                  hdev->fn.CmdWriteTimestamp(
                     cb, (VkPipelineStageFlagBits)(cmd.count_or_stage ? cmd.count_or_stage : arg),
                     (VkQueryPool)(uintptr_t)qo->vk_handle, cmd.first_query);
                  kvk_hq_note_query_write(rst->hq, (struct kvk_host_query_pool *)qo->extra,
                                          cmd.first_query,
                                          rst->cur_view_count ? rst->cur_view_count : 1u);
               }
            }
            break;

         case KVK_CMD_RESOLVE_IMAGE:
            if (rec_len >= sizeof(struct kvk_cmd_copy_image)) {
               struct kvk_cmd_copy_image cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *so = kvk_obj_get(vk, cmd.src_img, KVK_OBJ_IMAGE);
               struct kvk_host_obj *do_ = kvk_obj_get(vk, cmd.dst_img, KVK_OBJ_IMAGE);
               if (so && do_ && cmd.count > 0 &&
                   sizeof(cmd) + (size_t)cmd.count * sizeof(struct kvk_img_copy) <= rec_len) {
                  VkImageResolve stack_ir[8];
                  VkImageResolve *irs = cmd.count <= 8 ? stack_ir : calloc(cmd.count, sizeof(*irs));
                  if (irs) {
                     const uint8_t *rp = rec + sizeof(cmd);
                     for (uint32_t i = 0; i < cmd.count; i++) {
                        struct kvk_img_copy kc;
                        memcpy(&kc, rp + i * sizeof(kc), sizeof(kc));
                        irs[i].srcSubresource = (VkImageSubresourceLayers){
                           kc.src_subresource.aspect_mask, kc.src_subresource.mip_level,
                           kc.src_subresource.base_array_layer, kc.src_subresource.layer_count,
                        };
                        irs[i].srcOffset = (VkOffset3D){ kc.src_x, kc.src_y, kc.src_z };
                        irs[i].dstSubresource = (VkImageSubresourceLayers){
                           kc.dst_subresource.aspect_mask, kc.dst_subresource.mip_level,
                           kc.dst_subresource.base_array_layer, kc.dst_subresource.layer_count,
                        };
                        irs[i].dstOffset = (VkOffset3D){ kc.dst_x, kc.dst_y, kc.dst_z };
                        irs[i].extent = (VkExtent3D){ kc.extent_w, kc.extent_h, kc.extent_d };
                     }
                     hdev->fn.CmdResolveImage(cb, (VkImage)(uintptr_t)so->vk_handle,
                                              (VkImageLayout)cmd.src_layout,
                                              (VkImage)(uintptr_t)do_->vk_handle,
                                              (VkImageLayout)cmd.dst_layout, cmd.count, irs);
                     if (irs != stack_ir)
                        free(irs);
                  }
               }
            }
            break;

         case KVK_CMD_DRAW_MULTI_EXT:
            if (!rst->gfx_pipe_invalid && rec_len >= sizeof(struct kvk_cmd_draw_multi) && hdev->fn.CmdDrawMultiEXT) {
               struct kvk_cmd_draw_multi cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               size_t need = sizeof(cmd) + (size_t)cmd.draw_count * sizeof(struct kvk_multi_draw_info);
               if (need <= rec_len) {
                  const VkMultiDrawInfoEXT *infos =
                     cmd.draw_count ? (const VkMultiDrawInfoEXT *)(rec + sizeof(cmd)) : NULL;
                  hdev->fn.CmdDrawMultiEXT(cb, cmd.draw_count, infos,
                                           cmd.instance_count, cmd.first_instance,
                                           (uint32_t)sizeof(VkMultiDrawInfoEXT));
               }
            }
            break;

         case KVK_CMD_DRAW_MULTI_INDEXED_EXT:
            if (!rst->gfx_pipe_invalid && rec_len >= sizeof(struct kvk_cmd_draw_multi_indexed) && hdev->fn.CmdDrawMultiIndexedEXT) {
               struct kvk_cmd_draw_multi_indexed cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               size_t need = sizeof(cmd) +
                             (size_t)cmd.draw_count * sizeof(struct kvk_multi_draw_indexed_info);
               if (need <= rec_len) {
                  const VkMultiDrawIndexedInfoEXT *infos =
                     cmd.draw_count ? (const VkMultiDrawIndexedInfoEXT *)(rec + sizeof(cmd)) : NULL;
                  const int32_t *common_voff = (arg & 1u) ? &cmd.common_vertex_offset : NULL;
                  hdev->fn.CmdDrawMultiIndexedEXT(cb, cmd.draw_count, infos,
                                                  cmd.instance_count, cmd.first_instance,
                                                  (uint32_t)sizeof(VkMultiDrawIndexedInfoEXT),
                                                  common_voff);
               }
            }
            break;

         case KVK_CMD_PIPELINE_BARRIER2:
            if (rec_len >= sizeof(struct kvk_cmd_pipeline_barrier2) && hdev->fn.CmdPipelineBarrier2) {
               struct kvk_cmd_pipeline_barrier2 cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               size_t need = sizeof(cmd) +
                             (size_t)cmd.mem_count * sizeof(struct kvk_mem_barrier2) +
                             (size_t)cmd.buf_count * sizeof(struct kvk_buf_barrier2) +
                             (size_t)cmd.img_count * sizeof(struct kvk_img_barrier2);
               if (need <= rec_len) {
                  VkMemoryBarrier2 stack_m[4];
                  VkBufferMemoryBarrier2 stack_b[4];
                  VkImageMemoryBarrier2 stack_i[4];
                  VkMemoryBarrier2 *mbs =
                     cmd.mem_count <= 4 ? stack_m : calloc(cmd.mem_count, sizeof(*mbs));
                  VkBufferMemoryBarrier2 *bbs =
                     cmd.buf_count <= 4 ? stack_b : calloc(cmd.buf_count, sizeof(*bbs));
                  VkImageMemoryBarrier2 *ibs =
                     cmd.img_count <= 4 ? stack_i : calloc(cmd.img_count, sizeof(*ibs));
                  if ((!cmd.mem_count || mbs) && (!cmd.buf_count || bbs) && (!cmd.img_count || ibs)) {
                     const uint8_t *bp = rec + sizeof(cmd);
                     for (uint32_t i = 0; i < cmd.mem_count; i++) {
                        struct kvk_mem_barrier2 km;
                        memcpy(&km, bp, sizeof(km));
                        bp += sizeof(km);
                        mbs[i] = (VkMemoryBarrier2){
                           .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                           .srcStageMask = kosm_u64_get(km.src_stage),
                           .srcAccessMask = kosm_u64_get(km.src_access),
                           .dstStageMask = kosm_u64_get(km.dst_stage),
                           .dstAccessMask = kosm_u64_get(km.dst_access),
                        };
                     }
                     uint32_t vb = 0;
                     for (uint32_t i = 0; i < cmd.buf_count; i++) {
                        struct kvk_buf_barrier2 kb;
                        memcpy(&kb, bp, sizeof(kb));
                        bp += sizeof(kb);
                        struct kvk_host_obj *bo = kvk_obj_get(vk, kb.buf_id, KVK_OBJ_BUFFER);
                        if (bo) {
                           bbs[vb++] = (VkBufferMemoryBarrier2){
                              .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                              .srcStageMask = kosm_u64_get(kb.src_stage),
                              .srcAccessMask = kosm_u64_get(kb.src_access),
                              .dstStageMask = kosm_u64_get(kb.dst_stage),
                              .dstAccessMask = kosm_u64_get(kb.dst_access),
                              .srcQueueFamilyIndex = kb.src_queue_family,
                              .dstQueueFamilyIndex = kb.dst_queue_family,
                              .buffer = (VkBuffer)(uintptr_t)bo->vk_handle,
                              .offset = kosm_u64_get(kb.offset),
                              .size = kosm_u64_get(kb.size),
                           };
                        }
                     }
                     uint32_t vi = 0;
                     for (uint32_t i = 0; i < cmd.img_count; i++) {
                        struct kvk_img_barrier2 ki;
                        memcpy(&ki, bp, sizeof(ki));
                        bp += sizeof(ki);
                        struct kvk_host_obj *io = kvk_obj_get(vk, ki.img_id, KVK_OBJ_IMAGE);
                        if (io) {
                           ibs[vi++] = (VkImageMemoryBarrier2){
                              .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                              .srcStageMask = kosm_u64_get(ki.src_stage),
                              .srcAccessMask = kosm_u64_get(ki.src_access),
                              .dstStageMask = kosm_u64_get(ki.dst_stage),
                              .dstAccessMask = kosm_u64_get(ki.dst_access),
                              .oldLayout = (VkImageLayout)ki.old_layout,
                              .newLayout = (VkImageLayout)ki.new_layout,
                              .srcQueueFamilyIndex = ki.src_queue_family,
                              .dstQueueFamilyIndex = ki.dst_queue_family,
                              .image = (VkImage)(uintptr_t)io->vk_handle,
                              .subresourceRange = {
                                 ki.aspect_mask, ki.base_mip_level, ki.level_count,
                                 ki.base_array_layer, ki.layer_count,
                              },
                           };
                        }
                     }
                     VkDependencyInfo di = {
                        .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                        .dependencyFlags = cmd.dep_flags,
                        .memoryBarrierCount = cmd.mem_count,
                        .pMemoryBarriers = cmd.mem_count ? mbs : NULL,
                        .bufferMemoryBarrierCount = vb,
                        .pBufferMemoryBarriers = vb ? bbs : NULL,
                        .imageMemoryBarrierCount = vi,
                        .pImageMemoryBarriers = vi ? ibs : NULL,
                     };
                     hdev->fn.CmdPipelineBarrier2(cb, &di);
                  }
                  if (mbs != stack_m) free(mbs);
                  if (bbs != stack_b) free(bbs);
                  if (ibs != stack_i) free(ibs);
               }
            }
            break;

         /* Wave 3B: Extended Dynamic State 1/2/3 */
         case KVK_CMD_SET_VIEWPORT_WITH_COUNT:
            if (hdev->fn.CmdSetViewportWithCount &&
                4u + (size_t)arg * sizeof(struct kvk_viewport) <= rec_len) {
               VkViewport stack_vp[32];
               VkViewport *vps = arg <= 32 ? stack_vp : calloc(arg, sizeof(*vps));
               if (vps || arg == 0) {
                  const uint8_t *vp = rec + 4u;
                  for (uint32_t i = 0; i < arg; i++) {
                     struct kvk_viewport kv;
                     memcpy(&kv, vp + i * sizeof(kv), sizeof(kv));
                     vps[i] = (VkViewport){ kv.x, kv.y, kv.width, kv.height, kv.min_depth, kv.max_depth };
                  }
                  hdev->fn.CmdSetViewportWithCount(cb, arg, arg ? vps : NULL);
                  if (vps != stack_vp)
                     free(vps);
               }
            }
            break;

         case KVK_CMD_SET_SCISSOR_WITH_COUNT:
            if (hdev->fn.CmdSetScissorWithCount &&
                4u + (size_t)arg * sizeof(struct kvk_rect2d) <= rec_len) {
               VkRect2D stack_sc[32];
               VkRect2D *scs = arg <= 32 ? stack_sc : calloc(arg, sizeof(*scs));
               if (scs || arg == 0) {
                  const uint8_t *sp = rec + 4u;
                  for (uint32_t i = 0; i < arg; i++) {
                     struct kvk_rect2d ks;
                     memcpy(&ks, sp + i * sizeof(ks), sizeof(ks));
                     scs[i] = (VkRect2D){ { ks.x, ks.y }, { ks.width, ks.height } };
                  }
                  hdev->fn.CmdSetScissorWithCount(cb, arg, arg ? scs : NULL);
                  if (scs != stack_sc)
                     free(scs);
               }
            }
            break;

         case KVK_CMD_BIND_VERTEX_BUFFERS2: {
            uint32_t first_b = arg & 0x1fu;
            uint32_t count = arg >> 5;
            if (hdev->fn.CmdBindVertexBuffers2 && count > 0 && count <= 32 &&
                4u + (size_t)count * sizeof(struct kvk_cmd_vb2_entry) <= rec_len) {
               VkBuffer bufs[32];
               VkDeviceSize offs[32], sizes[32], strides[32];
               bool any_size = false, any_stride = false;
               const uint8_t *ep = rec + 4u;
               for (uint32_t i = 0; i < count; i++) {
                  struct kvk_cmd_vb2_entry ve;
                  memcpy(&ve, ep + i * sizeof(ve), sizeof(ve));
                  struct kvk_host_obj *bo = ve.buf_id ? kvk_obj_get(vk, ve.buf_id, KVK_OBJ_BUFFER) : NULL;
                  bufs[i] = bo ? (VkBuffer)(uintptr_t)bo->vk_handle : VK_NULL_HANDLE;
                  offs[i] = kosm_u64_get(ve.offset);
                  if (ve.flags & 1u) {
                     any_size = true;
                     sizes[i] = kosm_u64_get(ve.size);
                  } else {
                     sizes[i] = VK_WHOLE_SIZE;
                  }
                  if (ve.flags & 2u) {
                     any_stride = true;
                     strides[i] = kosm_u64_get(ve.stride);
                  } else {
                     strides[i] = 0;
                  }
               }
               hdev->fn.CmdBindVertexBuffers2(cb, first_b, count, bufs, offs,
                                              any_size ? sizes : NULL,
                                              any_stride ? strides : NULL);
            }
            break;
         }

         case KVK_CMD_SET_DEPTH_TEST_ENABLE:
            if (hdev->fn.CmdSetDepthTestEnable) {
               uint32_t v = arg;
               if (rec_words >= 2)
                  memcpy(&v, rec + 4u, 4);
               hdev->fn.CmdSetDepthTestEnable(cb, v ? VK_TRUE : VK_FALSE);
            }
            break;

         case KVK_CMD_SET_DEPTH_WRITE_ENABLE:
            if (hdev->fn.CmdSetDepthWriteEnable) {
               uint32_t v = arg;
               if (rec_words >= 2)
                  memcpy(&v, rec + 4u, 4);
               hdev->fn.CmdSetDepthWriteEnable(cb, v ? VK_TRUE : VK_FALSE);
            }
            break;

         case KVK_CMD_SET_DEPTH_COMPARE_OP:
            if (hdev->fn.CmdSetDepthCompareOp) {
               uint32_t v = arg;
               if (rec_words >= 2)
                  memcpy(&v, rec + 4u, 4);
               hdev->fn.CmdSetDepthCompareOp(cb, (VkCompareOp)v);
            }
            break;

         case KVK_CMD_SET_DEPTH_BOUNDS_TEST_ENABLE:
            if (hdev->fn.CmdSetDepthBoundsTestEnable) {
               uint32_t v = arg;
               if (rec_words >= 2)
                  memcpy(&v, rec + 4u, 4);
               hdev->fn.CmdSetDepthBoundsTestEnable(cb, v ? VK_TRUE : VK_FALSE);
            }
            break;

         case KVK_CMD_SET_STENCIL_TEST_ENABLE:
            if (hdev->fn.CmdSetStencilTestEnable) {
               uint32_t v = arg;
               if (rec_words >= 2)
                  memcpy(&v, rec + 4u, 4);
               hdev->fn.CmdSetStencilTestEnable(cb, v ? VK_TRUE : VK_FALSE);
            }
            break;

         case KVK_CMD_SET_STENCIL_OP:
            if (hdev->fn.CmdSetStencilOp && rec_len >= sizeof(struct kvk_cmd_set_stencil_op)) {
               struct kvk_cmd_set_stencil_op cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               hdev->fn.CmdSetStencilOp(cb, (VkStencilFaceFlags)arg,
                                        (VkStencilOp)cmd.fail_op,
                                        (VkStencilOp)cmd.pass_op,
                                        (VkStencilOp)cmd.depth_fail_op,
                                        (VkCompareOp)cmd.compare_op);
            }
            break;

         case KVK_CMD_SET_RASTERIZER_DISCARD_ENABLE:
            if (hdev->fn.CmdSetRasterizerDiscardEnable) {
               uint32_t v = arg;
               if (rec_words >= 2)
                  memcpy(&v, rec + 4u, 4);
               hdev->fn.CmdSetRasterizerDiscardEnable(cb, v ? VK_TRUE : VK_FALSE);
            }
            break;

         case KVK_CMD_SET_DEPTH_BIAS_ENABLE:
            if (hdev->fn.CmdSetDepthBiasEnable) {
               uint32_t v = arg;
               if (rec_words >= 2)
                  memcpy(&v, rec + 4u, 4);
               hdev->fn.CmdSetDepthBiasEnable(cb, v ? VK_TRUE : VK_FALSE);
            }
            break;

         case KVK_CMD_SET_PRIMITIVE_RESTART_ENABLE:
            if (hdev->fn.CmdSetPrimitiveRestartEnable) {
               uint32_t v = arg;
               if (rec_words >= 2)
                  memcpy(&v, rec + 4u, 4);
               hdev->fn.CmdSetPrimitiveRestartEnable(cb, v ? VK_TRUE : VK_FALSE);
            }
            break;

         case KVK_CMD_SET_PATCH_CONTROL_POINTS:
            if (hdev->fn.CmdSetPatchControlPointsEXT) {
               uint32_t v = arg;
               if (rec_words >= 2)
                  memcpy(&v, rec + 4u, 4);
               hdev->fn.CmdSetPatchControlPointsEXT(cb, v);
            }
            break;

         case KVK_CMD_SET_LOGIC_OP:
            if (hdev->fn.CmdSetLogicOpEXT) {
               uint32_t v = arg;
               if (rec_words >= 2)
                  memcpy(&v, rec + 4u, 4);
               hdev->fn.CmdSetLogicOpEXT(cb, (VkLogicOp)v);
            }
            break;

         case KVK_CMD_SET_COLOR_WRITE_ENABLE:
            if (hdev->fn.CmdSetColorWriteEnableEXT &&
                4u + (size_t)arg * 4u <= rec_len) {
               VkBool32 stack_en[32];
               VkBool32 *ens = arg <= 32 ? stack_en : calloc(arg, sizeof(*ens));
               if (ens || arg == 0) {
                  for (uint32_t i = 0; i < arg; i++) {
                     uint32_t v;
                     memcpy(&v, rec + 4u + i * 4u, 4);
                     ens[i] = v ? VK_TRUE : VK_FALSE;
                  }
                  hdev->fn.CmdSetColorWriteEnableEXT(cb, arg, arg ? ens : NULL);
                  if (ens != stack_en)
                     free(ens);
               }
            }
            break;

         case KVK_CMD_SET_POLYGON_MODE:
            if (hdev->fn.CmdSetPolygonModeEXT) {
               uint32_t v = arg;
               if (rec_words >= 2)
                  memcpy(&v, rec + 4u, 4);
               hdev->fn.CmdSetPolygonModeEXT(cb, (VkPolygonMode)v);
            }
            break;

         case KVK_CMD_SET_DEPTH_CLAMP_ENABLE:
            if (hdev->fn.CmdSetDepthClampEnableEXT) {
               uint32_t v = arg;
               if (rec_words >= 2)
                  memcpy(&v, rec + 4u, 4);
               hdev->fn.CmdSetDepthClampEnableEXT(cb, v ? VK_TRUE : VK_FALSE);
            }
            break;

         case KVK_CMD_SET_COLOR_BLEND_ENABLE: {
            uint32_t first_a = arg & 0x1fu;
            uint32_t count = arg >> 5;
            if (hdev->fn.CmdSetColorBlendEnableEXT && count > 0 &&
                4u + (size_t)count * 4u <= rec_len) {
               VkBool32 stack_en[32];
               VkBool32 *ens = count <= 32 ? stack_en : calloc(count, sizeof(*ens));
               if (ens) {
                  for (uint32_t i = 0; i < count; i++) {
                     uint32_t v;
                     memcpy(&v, rec + 4u + i * 4u, 4);
                     ens[i] = v ? VK_TRUE : VK_FALSE;
                  }
                  hdev->fn.CmdSetColorBlendEnableEXT(cb, first_a, count, ens);
                  if (ens != stack_en)
                     free(ens);
               }
            }
            break;
         }

         case KVK_CMD_SET_COLOR_BLEND_EQUATION: {
            uint32_t first_a = arg & 0x1fu;
            uint32_t count = arg >> 5;
            if (hdev->fn.CmdSetColorBlendEquationEXT && count > 0 &&
                4u + (size_t)count * sizeof(struct kvk_color_blend_eq) <= rec_len) {
               VkColorBlendEquationEXT stack_eq[16];
               VkColorBlendEquationEXT *eqs = count <= 16 ? stack_eq : calloc(count, sizeof(*eqs));
               if (eqs) {
                  const uint8_t *ep = rec + 4u;
                  for (uint32_t i = 0; i < count; i++) {
                     struct kvk_color_blend_eq ke;
                     memcpy(&ke, ep + i * sizeof(ke), sizeof(ke));
                     eqs[i] = (VkColorBlendEquationEXT){
                        .srcColorBlendFactor = (VkBlendFactor)ke.src_color,
                        .dstColorBlendFactor = (VkBlendFactor)ke.dst_color,
                        .colorBlendOp = (VkBlendOp)ke.color_op,
                        .srcAlphaBlendFactor = (VkBlendFactor)ke.src_alpha,
                        .dstAlphaBlendFactor = (VkBlendFactor)ke.dst_alpha,
                        .alphaBlendOp = (VkBlendOp)ke.alpha_op,
                     };
                  }
                  hdev->fn.CmdSetColorBlendEquationEXT(cb, first_a, count, eqs);
                  if (eqs != stack_eq)
                     free(eqs);
               }
            }
            break;
         }

         case KVK_CMD_SET_COLOR_WRITE_MASK: {
            uint32_t first_a = arg & 0x1fu;
            uint32_t count = arg >> 5;
            if (hdev->fn.CmdSetColorWriteMaskEXT && count > 0 &&
                4u + (size_t)count * 4u <= rec_len) {
               VkColorComponentFlags stack_m[32];
               VkColorComponentFlags *ms = count <= 32 ? stack_m : calloc(count, sizeof(*ms));
               if (ms) {
                  for (uint32_t i = 0; i < count; i++) {
                     uint32_t v;
                     memcpy(&v, rec + 4u + i * 4u, 4);
                     ms[i] = (VkColorComponentFlags)v;
                  }
                  hdev->fn.CmdSetColorWriteMaskEXT(cb, first_a, count, ms);
                  if (ms != stack_m)
                     free(ms);
               }
            }
            break;
         }

         case KVK_CMD_SET_LOGIC_OP_ENABLE:
            if (hdev->fn.CmdSetLogicOpEnableEXT) {
               uint32_t v = arg;
               if (rec_words >= 2)
                  memcpy(&v, rec + 4u, 4);
               hdev->fn.CmdSetLogicOpEnableEXT(cb, v ? VK_TRUE : VK_FALSE);
            }
            break;

         case KVK_CMD_SET_PROVOKING_VERTEX_MODE:
            if (hdev->fn.CmdSetProvokingVertexModeEXT) {
               uint32_t v = arg;
               if (rec_words >= 2)
                  memcpy(&v, rec + 4u, 4);
               hdev->fn.CmdSetProvokingVertexModeEXT(cb, (VkProvokingVertexModeEXT)v);
            }
            break;

         case KVK_CMD_SET_LINE_STIPPLE:
            if (hdev->fn.CmdSetLineStipple && rec_len >= sizeof(struct kvk_cmd_set_line_stipple)) {
               struct kvk_cmd_set_line_stipple cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               hdev->fn.CmdSetLineStipple(cb, cmd.factor, (uint16_t)cmd.pattern);
            }
            break;

         case KVK_CMD_PUSH_DESCRIPTOR_SET:
            if (hdev->fn.CmdPushDescriptorSet && rec_len >= sizeof(struct kvk_cmd_push_desc_set)) {
               struct kvk_cmd_push_desc_set cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *lo = kvk_obj_get(vk, cmd.layout_id, KVK_OBJ_PIPELINE_LAYOUT);
               if (lo && cmd.write_count > 0) {
                  const uint8_t *p = rec + sizeof(cmd);
                  const uint8_t *end = rec + rec_len;
                  size_t n_img = 0, n_buf = 0, n_tb = 0;
                  bool ok = true;
                  for (uint32_t i = 0; i < cmd.write_count; i++) {
                     if ((size_t)(end - p) < sizeof(struct kvk_write_desc_set)) {
                        ok = false;
                        break;
                     }
                     struct kvk_write_desc_set w;
                     memcpy(&w, p, sizeof(w));
                     p += sizeof(w);
                     size_t item_sz = 0;
                     if (w.payload_kind == 0) {
                        item_sz = sizeof(struct kvk_desc_img_info);
                        n_img += w.descriptor_count;
                     } else if (w.payload_kind == 1) {
                        item_sz = sizeof(struct kvk_desc_buf_info);
                        n_buf += w.descriptor_count;
                     } else if (w.payload_kind == 2) {
                        item_sz = sizeof(uint32_t);
                        n_tb += w.descriptor_count;
                     } else {
                        ok = false;
                        break;
                     }
                     if (w.descriptor_count > (size_t)(end - p) / item_sz) {
                        ok = false;
                        break;
                     }
                     p += (size_t)w.descriptor_count * item_sz;
                  }
                  if (ok) {
                     VkWriteDescriptorSet stack_w[16];
                     VkDescriptorImageInfo stack_img[32];
                     VkDescriptorBufferInfo stack_buf[32];
                     VkBufferView stack_tb[16];
                     VkWriteDescriptorSet *writes =
                        cmd.write_count <= 16 ? stack_w : calloc(cmd.write_count, sizeof(*writes));
                     VkDescriptorImageInfo *imgs =
                        n_img <= 32 ? stack_img : calloc(n_img, sizeof(*imgs));
                     VkDescriptorBufferInfo *bufs =
                        n_buf <= 32 ? stack_buf : calloc(n_buf, sizeof(*bufs));
                     VkBufferView *tbs =
                        n_tb <= 16 ? stack_tb : calloc(n_tb, sizeof(*tbs));
                     if (writes && (!n_img || imgs) && (!n_buf || bufs) && (!n_tb || tbs)) {
                        p = rec + sizeof(cmd);
                        size_t ii = 0, bi = 0, ti = 0;
                        for (uint32_t i = 0; i < cmd.write_count; i++) {
                           struct kvk_write_desc_set w;
                           memcpy(&w, p, sizeof(w));
                           p += sizeof(w);
                           VkWriteDescriptorSet *dst = &writes[i];
                           memset(dst, 0, sizeof(*dst));
                           dst->sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                           dst->dstSet = VK_NULL_HANDLE;
                           dst->dstBinding = w.dst_binding;
                           dst->dstArrayElement = w.dst_array_element;
                           dst->descriptorCount = w.descriptor_count;
                           dst->descriptorType = (VkDescriptorType)w.descriptor_type;
                           if (w.payload_kind == 0) {
                              dst->pImageInfo = &imgs[ii];
                              for (uint32_t k = 0; k < w.descriptor_count; k++) {
                                 struct kvk_desc_img_info ki;
                                 memcpy(&ki, p, sizeof(ki));
                                 p += sizeof(ki);
                                 struct kvk_host_obj *so =
                                    ki.sampler_id ? kvk_obj_get(vk, ki.sampler_id, KVK_OBJ_SAMPLER) : NULL;
                                 struct kvk_host_obj *vo =
                                    ki.image_view_id ? kvk_obj_get(vk, ki.image_view_id, KVK_OBJ_IMAGE_VIEW) : NULL;
                                 imgs[ii].sampler = so ? (VkSampler)(uintptr_t)so->vk_handle : VK_NULL_HANDLE;
                                 imgs[ii].imageView = vo ? (VkImageView)(uintptr_t)vo->vk_handle : VK_NULL_HANDLE;
                                 imgs[ii].imageLayout = (VkImageLayout)ki.image_layout;
                                 ii++;
                              }
                           } else if (w.payload_kind == 1) {
                              dst->pBufferInfo = &bufs[bi];
                              for (uint32_t k = 0; k < w.descriptor_count; k++) {
                                 struct kvk_desc_buf_info kb;
                                 memcpy(&kb, p, sizeof(kb));
                                 p += sizeof(kb);
                                 struct kvk_host_obj *bo =
                                    kb.buffer_id ? kvk_obj_get(vk, kb.buffer_id, KVK_OBJ_BUFFER) : NULL;
                                 bufs[bi].buffer = bo ? (VkBuffer)(uintptr_t)bo->vk_handle : VK_NULL_HANDLE;
                                 bufs[bi].offset = kosm_u64_get(kb.offset);
                                 bufs[bi].range = kosm_u64_get(kb.range);
                                 bi++;
                              }
                           } else {
                              dst->pTexelBufferView = &tbs[ti];
                              for (uint32_t k = 0; k < w.descriptor_count; k++) {
                                 uint32_t bvid;
                                 memcpy(&bvid, p, 4);
                                 p += 4;
                                 struct kvk_host_obj *bvo =
                                    bvid ? kvk_obj_get(vk, bvid, KVK_OBJ_BUFFER_VIEW) : NULL;
                                 tbs[ti++] = bvo ? (VkBufferView)(uintptr_t)bvo->vk_handle : VK_NULL_HANDLE;
                              }
                           }
                        }
                        hdev->fn.CmdPushDescriptorSet(cb, (VkPipelineBindPoint)arg,
                                                      (VkPipelineLayout)(uintptr_t)lo->vk_handle,
                                                      cmd.set, cmd.write_count, writes);
                     }
                     if (writes != stack_w) free(writes);
                     if (imgs != stack_img) free(imgs);
                     if (bufs != stack_buf) free(bufs);
                     if (tbs != stack_tb) free(tbs);
                  }
               }
            }
            break;

         case KVK_CMD_PUSH_DESCRIPTOR_SET_WITH_TEMPLATE:
            if (hdev->fn.CmdPushDescriptorSet && rec_len >= sizeof(struct kvk_cmd_push_desc_template)) {
               struct kvk_cmd_push_desc_template cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *to = kvk_obj_get(vk, cmd.tmpl_id, KVK_OBJ_DESC_TEMPLATE);
               struct kvk_host_obj *lo = kvk_obj_get(vk, cmd.layout_id, KVK_OBJ_PIPELINE_LAYOUT);
               if (to && to->extra && lo) {
                  const struct kvk_host_desc_template *tmpl = to->extra;
                  if (tmpl->entry_count > 0 && tmpl->payload_bytes <= rec_len - sizeof(cmd)) {
                     VkWriteDescriptorSet stack_w[32];
                     VkDescriptorImageInfo stack_img[32];
                     VkDescriptorBufferInfo stack_buf[32];
                     VkBufferView stack_tb[16];
                     VkWriteDescriptorSet *writes =
                        tmpl->entry_count <= 32 ? stack_w : calloc(tmpl->entry_count, sizeof(*writes));
                     VkDescriptorImageInfo *imgs =
                        tmpl->total_img <= 32 ? stack_img : calloc(tmpl->total_img, sizeof(*imgs));
                     VkDescriptorBufferInfo *bufs =
                        tmpl->total_buf <= 32 ? stack_buf : calloc(tmpl->total_buf, sizeof(*bufs));
                     VkBufferView *tbs =
                        tmpl->total_tb <= 16 ? stack_tb : calloc(tmpl->total_tb, sizeof(*tbs));
                     if (writes && (!tmpl->total_img || imgs) &&
                         (!tmpl->total_buf || bufs) && (!tmpl->total_tb || tbs)) {
                        const uint8_t *p = rec + sizeof(cmd);
                        uint32_t ii = 0, bi = 0, ti = 0;
                        for (uint32_t i = 0; i < tmpl->entry_count; i++) {
                           const struct kvk_desc_template_entry *e = &tmpl->entries[i];
                           VkWriteDescriptorSet *w = &writes[i];
                           memset(w, 0, sizeof(*w));
                           w->sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                           w->dstSet = VK_NULL_HANDLE;
                           w->dstBinding = e->dst_binding;
                           w->dstArrayElement = e->dst_array_element;
                           w->descriptorCount = e->descriptor_count;
                           w->descriptorType = (VkDescriptorType)e->descriptor_type;
                           if (e->payload_kind == 0) {
                              w->pImageInfo = &imgs[ii];
                              for (uint32_t k = 0; k < e->descriptor_count; k++) {
                                 struct kvk_desc_img_info ki;
                                 memcpy(&ki, p, sizeof(ki));
                                 p += sizeof(ki);
                                 struct kvk_host_obj *so =
                                    ki.sampler_id ? kvk_obj_get(vk, ki.sampler_id, KVK_OBJ_SAMPLER) : NULL;
                                 struct kvk_host_obj *vo =
                                    ki.image_view_id ? kvk_obj_get(vk, ki.image_view_id, KVK_OBJ_IMAGE_VIEW) : NULL;
                                 imgs[ii].sampler = so ? (VkSampler)(uintptr_t)so->vk_handle : VK_NULL_HANDLE;
                                 imgs[ii].imageView = vo ? (VkImageView)(uintptr_t)vo->vk_handle : VK_NULL_HANDLE;
                                 imgs[ii].imageLayout = (VkImageLayout)ki.image_layout;
                                 ii++;
                              }
                           } else if (e->payload_kind == 1) {
                              w->pBufferInfo = &bufs[bi];
                              for (uint32_t k = 0; k < e->descriptor_count; k++) {
                                 struct kvk_desc_buf_info kb;
                                 memcpy(&kb, p, sizeof(kb));
                                 p += sizeof(kb);
                                 struct kvk_host_obj *bo =
                                    kb.buffer_id ? kvk_obj_get(vk, kb.buffer_id, KVK_OBJ_BUFFER) : NULL;
                                 bufs[bi].buffer = bo ? (VkBuffer)(uintptr_t)bo->vk_handle : VK_NULL_HANDLE;
                                 bufs[bi].offset = kosm_u64_get(kb.offset);
                                 bufs[bi].range = kosm_u64_get(kb.range);
                                 bi++;
                              }
                           } else {
                              w->pTexelBufferView = &tbs[ti];
                              for (uint32_t k = 0; k < e->descriptor_count; k++) {
                                 uint32_t bvid;
                                 memcpy(&bvid, p, 4);
                                 p += 4;
                                 struct kvk_host_obj *bvo =
                                    bvid ? kvk_obj_get(vk, bvid, KVK_OBJ_BUFFER_VIEW) : NULL;
                                 tbs[ti++] = bvo ? (VkBufferView)(uintptr_t)bvo->vk_handle : VK_NULL_HANDLE;
                              }
                           }
                        }
                        VkPipelineBindPoint bp =
                           arg ? (VkPipelineBindPoint)arg : (VkPipelineBindPoint)tmpl->bind_point;
                        hdev->fn.CmdPushDescriptorSet(cb, bp,
                                                      (VkPipelineLayout)(uintptr_t)lo->vk_handle,
                                                      cmd.set, tmpl->entry_count, writes);
                     }
                     if (writes != stack_w) free(writes);
                     if (imgs != stack_img) free(imgs);
                     if (bufs != stack_buf) free(bufs);
                     if (tbs != stack_tb) free(tbs);
                  }
               }
            }
            break;

         /* Wave 3B: Transform Feedback */
         case KVK_CMD_BIND_XFB_BUFFERS: {
            uint32_t first_b = arg & 0x1fu;
            uint32_t count = arg >> 5;
            if (hdev->fn.CmdBindTransformFeedbackBuffersEXT && count > 0 && count <= 32 &&
                4u + (size_t)count * sizeof(struct kvk_xfb_buf) <= rec_len) {
               VkBuffer bufs[32];
               VkDeviceSize offs[32], sizes[32];
               bool any_size = false;
               const uint8_t *ep = rec + 4u;
               for (uint32_t i = 0; i < count; i++) {
                  struct kvk_xfb_buf kb;
                  memcpy(&kb, ep + i * sizeof(kb), sizeof(kb));
                  struct kvk_host_obj *bo = kb.buf_id ? kvk_obj_get(vk, kb.buf_id, KVK_OBJ_BUFFER) : NULL;
                  bufs[i] = bo ? (VkBuffer)(uintptr_t)bo->vk_handle : VK_NULL_HANDLE;
                  offs[i] = kosm_u64_get(kb.offset);
                  if (kb.has_size) {
                     any_size = true;
                     sizes[i] = kosm_u64_get(kb.size);
                  } else {
                     sizes[i] = VK_WHOLE_SIZE;
                  }
               }
               hdev->fn.CmdBindTransformFeedbackBuffersEXT(cb, first_b, count, bufs, offs,
                                                           any_size ? sizes : NULL);
            }
            break;
         }

         case KVK_CMD_BEGIN_XFB:
         case KVK_CMD_END_XFB: {
            uint32_t first_c = arg & 0x1fu;
            uint32_t count = arg >> 5;
            PFN_vkCmdBeginTransformFeedbackEXT fn =
               (op == KVK_CMD_BEGIN_XFB) ? hdev->fn.CmdBeginTransformFeedbackEXT
                                         : hdev->fn.CmdEndTransformFeedbackEXT;
            if (fn && count <= 32 &&
                4u + (size_t)count * sizeof(struct kvk_xfb_counter) <= rec_len) {
               if (count == 0) {
                  fn(cb, first_c, 0, NULL, NULL);
               } else {
                  VkBuffer bufs[32];
                  VkDeviceSize offs[32];
                  const uint8_t *ep = rec + 4u;
                  for (uint32_t i = 0; i < count; i++) {
                     struct kvk_xfb_counter kc;
                     memcpy(&kc, ep + i * sizeof(kc), sizeof(kc));
                     struct kvk_host_obj *bo = kc.buf_id ? kvk_obj_get(vk, kc.buf_id, KVK_OBJ_BUFFER) : NULL;
                     bufs[i] = bo ? (VkBuffer)(uintptr_t)bo->vk_handle : VK_NULL_HANDLE;
                     offs[i] = kosm_u64_get(kc.offset);
                  }
                  fn(cb, first_c, count, bufs, offs);
               }
            }
            break;
         }

         case KVK_CMD_DRAW_INDIRECT_BYTE_COUNT:
            if (!rst->gfx_pipe_invalid && hdev->fn.CmdDrawIndirectByteCountEXT &&
                rec_len >= sizeof(struct kvk_cmd_draw_indirect_byte_count)) {
               struct kvk_cmd_draw_indirect_byte_count cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *bo = kvk_obj_get(vk, cmd.counter_buf_id, KVK_OBJ_BUFFER);
               if (bo)
                  hdev->fn.CmdDrawIndirectByteCountEXT(
                     cb, cmd.instance_count, cmd.first_instance,
                     (VkBuffer)(uintptr_t)bo->vk_handle, kosm_u64_get(cmd.counter_offset),
                     cmd.counter_offset_sub, cmd.vertex_stride);
            }
            break;

         case KVK_CMD_BEGIN_QUERY_INDEXED:
            if (hdev->fn.CmdBeginQueryIndexedEXT && rec_len >= sizeof(struct kvk_cmd_query_indexed)) {
               struct kvk_cmd_query_indexed cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *qo = kvk_obj_get(vk, cmd.pool_id, KVK_OBJ_QUERY_POOL);
               if (qo)
                  hdev->fn.CmdBeginQueryIndexedEXT(cb, (VkQueryPool)(uintptr_t)qo->vk_handle,
                                                   cmd.query, (VkQueryControlFlags)arg, cmd.index);
            }
            break;

         case KVK_CMD_END_QUERY_INDEXED:
            if (hdev->fn.CmdEndQueryIndexedEXT && rec_len >= sizeof(struct kvk_cmd_query_indexed)) {
               struct kvk_cmd_query_indexed cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *qo = kvk_obj_get(vk, cmd.pool_id, KVK_OBJ_QUERY_POOL);
               if (qo) {
                  hdev->fn.CmdEndQueryIndexedEXT(cb, (VkQueryPool)(uintptr_t)qo->vk_handle,
                                                 cmd.query, cmd.index);
                  kvk_hq_note_query_write(rst->hq, (struct kvk_host_query_pool *)qo->extra,
                                          cmd.query,
                                          rst->cur_view_count ? rst->cur_view_count : 1u);
               }
            }
            break;

         /* Wave 3B: Clear Attachments, Indirect Count, Query Copy, Events */
         case KVK_CMD_CLEAR_ATTACHMENTS:
            if (hdev->fn.CmdClearAttachments && rec_len >= sizeof(struct kvk_cmd_clear_attachments)) {
               struct kvk_cmd_clear_attachments cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               size_t need = sizeof(cmd) +
                             (size_t)cmd.att_count * sizeof(struct kvk_clear_att) +
                             (size_t)cmd.rect_count * sizeof(struct kvk_clear_rect);
               if (cmd.att_count > 0 && cmd.rect_count > 0 && need <= rec_len) {
                  VkClearAttachment stack_att[16];
                  VkClearRect stack_rect[16];
                  VkClearAttachment *atts =
                     cmd.att_count <= 16 ? stack_att : calloc(cmd.att_count, sizeof(*atts));
                  VkClearRect *rects =
                     cmd.rect_count <= 16 ? stack_rect : calloc(cmd.rect_count, sizeof(*rects));
                  if (atts && rects) {
                     const uint8_t *ap = rec + sizeof(cmd);
                     for (uint32_t i = 0; i < cmd.att_count; i++) {
                        struct kvk_clear_att ka;
                        memcpy(&ka, ap, sizeof(ka));
                        ap += sizeof(ka);
                        atts[i].aspectMask = ka.aspect_mask;
                        atts[i].colorAttachment = ka.color_attachment;
                        memcpy(&atts[i].clearValue, &ka.clear_value, 16);
                     }
                     for (uint32_t i = 0; i < cmd.rect_count; i++) {
                        struct kvk_clear_rect kr;
                        memcpy(&kr, ap, sizeof(kr));
                        ap += sizeof(kr);
                        rects[i] = (VkClearRect){
                           .rect = { { kr.rect.x, kr.rect.y }, { kr.rect.width, kr.rect.height } },
                           .baseArrayLayer = kr.base_array_layer,
                           .layerCount = kr.layer_count,
                        };
                     }
                     hdev->fn.CmdClearAttachments(cb, cmd.att_count, atts, cmd.rect_count, rects);
                  }
                  if (atts != stack_att) free(atts);
                  if (rects != stack_rect) free(rects);
               }
            }
            break;

         case KVK_CMD_DRAW_INDIRECT_COUNT:
            if (!rst->gfx_pipe_invalid && hdev->fn.CmdDrawIndirectCount && rec_len >= sizeof(struct kvk_cmd_draw_indirect_count)) {
               struct kvk_cmd_draw_indirect_count cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *bo = kvk_obj_get(vk, cmd.buf_id, KVK_OBJ_BUFFER);
               struct kvk_host_obj *cbo = kvk_obj_get(vk, cmd.count_buf_id, KVK_OBJ_BUFFER);
               if (bo && cbo)
                  hdev->fn.CmdDrawIndirectCount(cb, (VkBuffer)(uintptr_t)bo->vk_handle,
                                                kosm_u64_get(cmd.offset),
                                                (VkBuffer)(uintptr_t)cbo->vk_handle,
                                                kosm_u64_get(cmd.count_offset),
                                                cmd.max_draw_count, cmd.stride);
            }
            break;

         case KVK_CMD_DRAW_INDEXED_INDIRECT_COUNT:
            if (!rst->gfx_pipe_invalid && hdev->fn.CmdDrawIndexedIndirectCount && rec_len >= sizeof(struct kvk_cmd_draw_indirect_count)) {
               struct kvk_cmd_draw_indirect_count cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *bo = kvk_obj_get(vk, cmd.buf_id, KVK_OBJ_BUFFER);
               struct kvk_host_obj *cbo = kvk_obj_get(vk, cmd.count_buf_id, KVK_OBJ_BUFFER);
               if (bo && cbo)
                  hdev->fn.CmdDrawIndexedIndirectCount(cb, (VkBuffer)(uintptr_t)bo->vk_handle,
                                                       kosm_u64_get(cmd.offset),
                                                       (VkBuffer)(uintptr_t)cbo->vk_handle,
                                                       kosm_u64_get(cmd.count_offset),
                                                       cmd.max_draw_count, cmd.stride);
            }
            break;

         case KVK_CMD_COPY_QUERY_POOL_RESULTS:
            if (hdev->fn.CmdCopyQueryPoolResults && rec_len >= sizeof(struct kvk_cmd_copy_query_results)) {
               struct kvk_cmd_copy_query_results cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *qo = kvk_obj_get(vk, cmd.pool_id, KVK_OBJ_QUERY_POOL);
               struct kvk_host_obj *bo = kvk_obj_get(vk, cmd.dst_buf_id, KVK_OBJ_BUFFER);
               if (qo && bo)
                  hdev->fn.CmdCopyQueryPoolResults(cb, (VkQueryPool)(uintptr_t)qo->vk_handle,
                                                   cmd.first_query, cmd.query_count,
                                                   (VkBuffer)(uintptr_t)bo->vk_handle,
                                                   kosm_u64_get(cmd.dst_offset),
                                                   kosm_u64_get(cmd.stride),
                                                   (VkQueryResultFlags)arg);
            }
            break;

         case KVK_CMD_SET_EVENT:
            if (hdev->fn.CmdSetEvent && rec_len >= sizeof(struct kvk_cmd_event)) {
               struct kvk_cmd_event cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *eo = kvk_obj_get(vk, cmd.event_id, KVK_OBJ_EVENT);
               if (eo)
                  hdev->fn.CmdSetEvent(cb, (VkEvent)(uintptr_t)eo->vk_handle, cmd.stage_mask);
            }
            break;

         case KVK_CMD_RESET_EVENT:
            if (hdev->fn.CmdResetEvent && rec_len >= sizeof(struct kvk_cmd_event)) {
               struct kvk_cmd_event cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *eo = kvk_obj_get(vk, cmd.event_id, KVK_OBJ_EVENT);
               if (eo)
                  hdev->fn.CmdResetEvent(cb, (VkEvent)(uintptr_t)eo->vk_handle, cmd.stage_mask);
            }
            break;

         case KVK_CMD_WAIT_EVENTS:
            if (hdev->fn.CmdWaitEvents && rec_len >= sizeof(struct kvk_cmd_wait_events)) {
               struct kvk_cmd_wait_events cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               size_t need = sizeof(cmd) +
                             (size_t)cmd.event_count * sizeof(uint32_t) +
                             (size_t)cmd.mem_count * sizeof(struct kvk_mem_barrier) +
                             (size_t)cmd.buf_count * sizeof(struct kvk_buf_barrier) +
                             (size_t)cmd.img_count * sizeof(struct kvk_img_barrier);
               if (cmd.event_count > 0 && need <= rec_len) {
                  VkEvent stack_ev[8];
                  VkEvent *evs = cmd.event_count <= 8 ? stack_ev : calloc(cmd.event_count, sizeof(*evs));
                  VkMemoryBarrier *mbs = cmd.mem_count ? calloc(cmd.mem_count, sizeof(*mbs)) : NULL;
                  VkBufferMemoryBarrier *bbs =
                     cmd.buf_count ? calloc(cmd.buf_count, sizeof(*bbs)) : NULL;
                  VkImageMemoryBarrier *ibs =
                     cmd.img_count ? calloc(cmd.img_count, sizeof(*ibs)) : NULL;
                  if (evs && (!cmd.mem_count || mbs) && (!cmd.buf_count || bbs) && (!cmd.img_count || ibs)) {
                     const uint8_t *bp = rec + sizeof(cmd);
                     uint32_t ve = 0;
                     for (uint32_t i = 0; i < cmd.event_count; i++) {
                        uint32_t eid;
                        memcpy(&eid, bp, 4);
                        bp += 4;
                        struct kvk_host_obj *eo = kvk_obj_get(vk, eid, KVK_OBJ_EVENT);
                        if (eo && eo->vk_handle)
                           evs[ve++] = (VkEvent)(uintptr_t)eo->vk_handle;
                     }
                     for (uint32_t i = 0; i < cmd.mem_count; i++) {
                        struct kvk_mem_barrier km;
                        memcpy(&km, bp, sizeof(km));
                        bp += sizeof(km);
                        mbs[i].sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                        mbs[i].srcAccessMask = km.src_access;
                        mbs[i].dstAccessMask = km.dst_access;
                     }
                     uint32_t vb = 0;
                     for (uint32_t i = 0; i < cmd.buf_count; i++) {
                        struct kvk_buf_barrier kb;
                        memcpy(&kb, bp, sizeof(kb));
                        bp += sizeof(kb);
                        struct kvk_host_obj *bo = kvk_obj_get(vk, kb.buf_id, KVK_OBJ_BUFFER);
                        if (bo) {
                           bbs[vb].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
                           bbs[vb].srcAccessMask = kb.src_access;
                           bbs[vb].dstAccessMask = kb.dst_access;
                           bbs[vb].srcQueueFamilyIndex = kb.src_queue_family;
                           bbs[vb].dstQueueFamilyIndex = kb.dst_queue_family;
                           bbs[vb].buffer = (VkBuffer)(uintptr_t)bo->vk_handle;
                           bbs[vb].offset = kosm_u64_get(kb.offset);
                           bbs[vb].size = kosm_u64_get(kb.size);
                           vb++;
                        }
                     }
                     uint32_t vi = 0;
                     for (uint32_t i = 0; i < cmd.img_count; i++) {
                        struct kvk_img_barrier ki;
                        memcpy(&ki, bp, sizeof(ki));
                        bp += sizeof(ki);
                        struct kvk_host_obj *io = kvk_obj_get(vk, ki.img_id, KVK_OBJ_IMAGE);
                        if (io) {
                           ibs[vi].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                           ibs[vi].srcAccessMask = ki.src_access;
                           ibs[vi].dstAccessMask = ki.dst_access;
                           ibs[vi].oldLayout = (VkImageLayout)ki.old_layout;
                           ibs[vi].newLayout = (VkImageLayout)ki.new_layout;
                           ibs[vi].srcQueueFamilyIndex = ki.src_queue_family;
                           ibs[vi].dstQueueFamilyIndex = ki.dst_queue_family;
                           ibs[vi].image = (VkImage)(uintptr_t)io->vk_handle;
                           ibs[vi].subresourceRange = (VkImageSubresourceRange){
                              ki.aspect_mask, ki.base_mip_level, ki.level_count,
                              ki.base_array_layer, ki.layer_count,
                           };
                           vi++;
                        }
                     }
                     if (ve > 0)
                        hdev->fn.CmdWaitEvents(cb, ve, evs, cmd.src_stage_mask, cmd.dst_stage_mask,
                                               cmd.mem_count, mbs, vb, bbs, vi, ibs);
                  }
                  if (evs != stack_ev) free(evs);
                  free(mbs);
                  free(bbs);
                  free(ibs);
               }
            }
            break;

         case KVK_CMD_DISPATCH_BASE:
            if (!rst->cs_pipe_invalid && rec_len >= sizeof(struct kvk_cmd_dispatch_base)) {
               struct kvk_cmd_dispatch_base cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               if (hdev->fn.CmdDispatchBase)
                  hdev->fn.CmdDispatchBase(cb, cmd.base_x, cmd.base_y, cmd.base_z,
                                           cmd.count_x, cmd.count_y, cmd.count_z);
               else
                  hdev->fn.CmdDispatch(cb, cmd.count_x, cmd.count_y, cmd.count_z);
            }
            break;

         case KVK_CMD_BIND_INDEX_BUFFER2:
            if (rec_len >= sizeof(struct kvk_cmd_bind_ib2)) {
               struct kvk_cmd_bind_ib2 cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *bo = cmd.buf_id ? kvk_obj_get(vk, cmd.buf_id, KVK_OBJ_BUFFER) : NULL;
               VkBuffer vbuf = bo ? (VkBuffer)(uintptr_t)bo->vk_handle : VK_NULL_HANDLE;
               if (hdev->fn.CmdBindIndexBuffer2) {
                  hdev->fn.CmdBindIndexBuffer2(cb, vbuf, kosm_u64_get(cmd.offset),
                                               kosm_u64_get(cmd.size), (VkIndexType)cmd.index_type);
               } else if (vbuf) {
                  hdev->fn.CmdBindIndexBuffer(cb, vbuf, kosm_u64_get(cmd.offset),
                                              (VkIndexType)cmd.index_type);
               }
            }
            break;

         case KVK_CMD_BEGIN_RENDER_PASS_EXT:
            if (rec_len >= sizeof(struct kvk_cmd_begin_rp_ext)) {
               struct kvk_cmd_begin_rp_ext cmd;
               memcpy(&cmd, rec, sizeof(cmd));
               struct kvk_host_obj *rpo = kvk_obj_get(vk, cmd.rp_id, KVK_OBJ_RENDER_PASS);
               struct kvk_host_obj *fbo = kvk_obj_get(vk, cmd.fb_id, KVK_OBJ_FRAMEBUFFER);
               size_t need = sizeof(cmd) +
                             (size_t)cmd.clear_count * sizeof(struct kvk_clear_value) +
                             (size_t)cmd.attachment_view_count * 4u;
               if (rpo && fbo && need <= rec_len) {
                  VkClearValue stack_cv[16];
                  VkClearValue *cvs = cmd.clear_count <= 16u
                                         ? stack_cv
                                         : calloc(cmd.clear_count, sizeof(*cvs));
                  VkImageView stack_views[16];
                  VkImageView *views = cmd.attachment_view_count <= 16u
                                          ? stack_views
                                          : calloc(cmd.attachment_view_count, sizeof(*views));
                  if ((!cmd.clear_count || cvs) && (!cmd.attachment_view_count || views)) {
                     const uint8_t *cp = rec + sizeof(cmd);
                     for (uint32_t i = 0; i < cmd.clear_count; i++)
                        memcpy(&cvs[i], cp + i * sizeof(struct kvk_clear_value), 16);
                     const uint8_t *vp = cp + (size_t)cmd.clear_count * sizeof(struct kvk_clear_value);
                     for (uint32_t i = 0; i < cmd.attachment_view_count; i++) {
                        uint32_t vid;
                        memcpy(&vid, vp + i * 4u, 4);
                        struct kvk_host_obj *vo =
                           vid ? kvk_obj_get(vk, vid, KVK_OBJ_IMAGE_VIEW) : NULL;
                        views[i] = vo ? (VkImageView)(uintptr_t)vo->vk_handle : VK_NULL_HANDLE;
                     }
                     VkRenderPassAttachmentBeginInfo rpabi = {
                        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_ATTACHMENT_BEGIN_INFO,
                        .attachmentCount = cmd.attachment_view_count,
                        .pAttachments = views,
                     };
                     VkRenderPassBeginInfo rpbi = {
                        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                        .pNext = cmd.attachment_view_count ? (void *)&rpabi : NULL,
                        .renderPass = (VkRenderPass)(uintptr_t)rpo->vk_handle,
                        .framebuffer = (VkFramebuffer)(uintptr_t)fbo->vk_handle,
                        .renderArea = { { cmd.area.x, cmd.area.y }, { cmd.area.width, cmd.area.height } },
                        .clearValueCount = cmd.clear_count,
                        .pClearValues = cmd.clear_count ? cvs : NULL,
                     };
                     VkSubpassContents eff_contents =
                        ((VkSubpassContents)arg == VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS)
                           ? VK_SUBPASS_CONTENTS_INLINE
                           : (VkSubpassContents)arg;
                     hdev->fn.CmdBeginRenderPass(cb, &rpbi, eff_contents);
                  }
                  if (cvs && cvs != stack_cv) free(cvs);
                  if (views && views != stack_views) free(views);
               }
            }
            break;

         default:
            break;
         }

         free(heap_rec);
         if (jumped)
            break;
      }

      if (!jumped) {
         kh_vk_region_unpin(r);
         return;
      }
   }
   if (r)
      kh_vk_region_unpin(r);
}

/* ------------------------------------------------------------------------
 * Context-ring record handlers (executed on kvk-decode)
 * ------------------------------------------------------------------------ */

static uint32_t
kvk_handle_call_or_blob(struct kh_vk_ctx *vk, const uint8_t *stream, uint32_t stream_bytes,
                        bool is_sync, uint32_t sync_slot, uint32_t sync_serial,
                        uint32_t reply_offset, uint32_t reply_cap)
{
   struct kh_ctx *c = vk->ctx;
   struct kh_region *reply_reg = NULL;
   uint8_t *reply_buf = NULL;
   uint32_t eff_cap = 0;

   if (is_sync) {
      vk->sync_calls++;
      if (stream_bytes >= sizeof(struct kvk_rec_hdr)) {
         struct kvk_rec_hdr shdr;
         memcpy(&shdr, stream, sizeof(shdr));
         if (shdr.op < 256u)
            vk->sync_op_counts[shdr.op]++;
      }
      if (vk->open_queue_count > 0)
         kvk_flush_all_coalesced(vk);
   }

   if (is_sync) {
      reply_reg = kvk_region_pin(c, vk->reply_region_id);
      if (reply_reg && reply_reg->ptr &&
          (uint64_t)reply_offset <= reply_reg->size &&
          (uint64_t)reply_cap <= reply_reg->size - reply_offset) {
         reply_buf = reply_reg->ptr + reply_offset;
         eff_cap = reply_cap;
      }
   }

   uint32_t written = 0;
   VkResult res = kvk_exec_stream(vk, stream, stream_bytes, is_sync, reply_buf, eff_cap, &written);

   if (is_sync) {
      if (written == 0 && reply_buf && eff_cap >= sizeof(struct kvk_reply_hdr)) {
         struct kvk_reply_hdr rh = { .vk_result = (int32_t)res, .payload_bytes = 0 };
         memcpy(reply_buf, &rh, sizeof(rh));
         written = sizeof(rh);
      }
      kvk_complete_sync(c, sync_slot, sync_serial, written, res);
      if (reply_reg)
         kh_vk_region_unpin(reply_reg);
   }
   return KOSM_ERR_NONE;
}

static uint32_t
kvk_handle_mem_import(struct kh_vk_ctx *vk, const struct kosm_vk_mem_import *imp)
{
   struct kh_ctx *c = vk->ctx;
   struct kvk_host_dev *hdev = kvk_dev_get(vk, imp->dev_id);
   if (!hdev || imp->mem_id == KVK_ID_NONE || imp->mem_id > KVK_ID_MAX)
      return KOSM_ERR_ID;
   if ((imp->flags & ~KVK_MEM_IMPORT_SURFACE) != 0u || imp->pad != 0u)
      return KOSM_ERR_OP;

   struct kh_region *r = kvk_region_pin(c, imp->region);
   if (!r)
      return KOSM_ERR_REGION;

   if (imp->flags & KVK_MEM_IMPORT_SURFACE) {
      if (r->kind != KOSM_REGION_SURFACE || !r->over ||
          imp->size == 0 ||
          (uint64_t)imp->region_offset > r->size ||
          (uint64_t)imp->size > r->size - imp->region_offset) {
         kh_vk_region_unpin(r);
         return KOSM_ERR_RANGE;
      }

      VkImportMemoryMetalHandleInfoEXT import_mtl = {
         .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_METAL_HANDLE_INFO_EXT,
         .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_MTLBUFFER_BIT_EXT,
         .handle = r->over,
      };
      VkMemoryAllocateFlagsInfo flags_info = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
         .pNext = &import_mtl,
         .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
      };
      VkMemoryAllocateInfo mai = {
         .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
         .pNext = hdev->has_bda ? (void *)&flags_info : (void *)&import_mtl,
         .allocationSize = imp->size,
         .memoryTypeIndex = hdev->host_import_mem_type,
      };

      VkDeviceMemory mem = VK_NULL_HANDLE;
      VkResult res = hdev->fn.AllocateMemory(hdev->dev, &mai, NULL, &mem);
      /* Native KK retains r->over (+1) which owns the kh_own surface refcount
       * via own_unref, so r's temporary pin can be released right away. */
      kh_vk_region_unpin(r);
      if (res != VK_SUCCESS || !mem) {
         kh_log(c->host, KOSM_HOST_LOG_WARN,
                "ctx %u: VK_MEM_IMPORT_SURFACE(mem_id=%u, reg=%u, size=%u) failed (%d)",
                c->index, imp->mem_id, imp->region, imp->size, res);
         return KOSM_ERR_NO_MEMORY;
      }
      if (!kvk_obj_insert(vk, imp->mem_id, KVK_OBJ_MEMORY, imp->dev_id,
                          (uint64_t)(uintptr_t)mem, 1u, NULL)) {
         hdev->fn.FreeMemory(hdev->dev, mem, NULL);
         return KOSM_ERR_NO_MEMORY;
      }
      return KOSM_ERR_NONE;
   }

   if (!r->ptr ||
       (imp->region_offset & (KOSM_HOST_PAGE - 1u)) ||
       imp->size == 0 || (imp->size & (KOSM_HOST_PAGE - 1u)) ||
       (uint64_t)imp->region_offset > r->size ||
       (uint64_t)imp->size > r->size - imp->region_offset) {
      kh_vk_region_unpin(r);
      return KOSM_ERR_RANGE;
   }

   const bool has_dealloc = vk->vhost->set_next_host_mem_dealloc != NULL;
   if (has_dealloc)
      vk->vhost->set_next_host_mem_dealloc(kh_vk_region_unpin, r);

   VkImportMemoryHostPointerInfoEXT import_info = {
      .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
      .pHostPointer = r->ptr + imp->region_offset,
   };
   VkMemoryAllocateFlagsInfo flags_info = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .pNext = &import_info,
      .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
   };
   VkMemoryAllocateInfo mai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = hdev->has_bda ? (void *)&flags_info : (void *)&import_info,
      .allocationSize = imp->size,
      .memoryTypeIndex = hdev->host_import_mem_type,
   };

   VkDeviceMemory mem = VK_NULL_HANDLE;
   VkResult res = hdev->fn.AllocateMemory(hdev->dev, &mai, NULL, &mem);
   if (res != VK_SUCCESS || !mem) {
      if (has_dealloc)
         vk->vhost->set_next_host_mem_dealloc(NULL, NULL);
      kh_vk_region_unpin(r);
      kh_log(c->host, KOSM_HOST_LOG_WARN,
             "ctx %u: VK_MEM_IMPORT(mem_id=%u, reg=%u, off=%u, size=%u) failed (%d)",
             c->index, imp->mem_id, imp->region, imp->region_offset, imp->size, res);
      return KOSM_ERR_NO_MEMORY;
   }

   /* If the Metal deallocator callback owns r's pin, store extra = NULL so
    * FreeMemory does not double-unpin; otherwise store r in extra. */
   if (!kvk_obj_insert(vk, imp->mem_id, KVK_OBJ_MEMORY, imp->dev_id,
                       (uint64_t)(uintptr_t)mem, 1u, has_dealloc ? NULL : r)) {
      hdev->fn.FreeMemory(hdev->dev, mem, NULL);
      if (!has_dealloc)
         kh_vk_region_unpin(r);
      return KOSM_ERR_NO_MEMORY;
   }
   return KOSM_ERR_NONE;
}

static void
kvk_reset_completed_pools(struct kvk_host_dev *hdev)
{
   if (!hdev || !hdev->dev)
      return;
   for (uint32_t qi = 0; qi < hdev->queue_count; qi++) {
      struct kvk_host_queue *hq = hdev->queues[qi];
      if (!hq || !hq->timeline_sem)
         continue;
      uint64_t done = atomic_load_explicit(&hq->completed_seq, memory_order_acquire);
      if (done < hq->submitted_seq) {
         uint64_t cur = 0;
         if (hdev->fn.GetSemaphoreCounterValue(hdev->dev, hq->timeline_sem, &cur) == VK_SUCCESS &&
             cur > done) {
            done = cur;
            atomic_store_explicit(&hq->completed_seq, done, memory_order_release);
         }
      }
      for (uint32_t s = 0; s < KVK_CB_SLOTS; s++) {
         if (hq->coalesce_open && s == hq->coalesce_slot)
            continue;
         if (hq->slot_seq[s] != 0 && hq->slot_seq[s] <= done && hq->pools[s]) {
            hdev->fn.ResetCommandPool(hdev->dev, hq->pools[s], 0);
            hq->slot_seq[s] = 0;
         }
      }
   }
}

static uint32_t
kvk_handle_mem_release(struct kh_vk_ctx *vk, const struct kosm_vk_mem_release *rel)
{
   if (vk->open_queue_count > 0)
      kvk_flush_all_coalesced(vk);
   struct kvk_host_dev *hdev = kvk_dev_get(vk, rel->dev_id);
   struct kvk_host_obj *o = kvk_obj_get(vk, rel->mem_id, KVK_OBJ_MEMORY);
   if (hdev && o) {
      /* Reset completed native command pools so un-recycled slots do not keep
       * the no-copy MTLBuffer retained past vkFreeMemory. */
      kvk_reset_completed_pools(hdev);
      if (o->vk_handle)
         hdev->fn.FreeMemory(hdev->dev, (VkDeviceMemory)(uintptr_t)o->vk_handle, NULL);
      if (o->extra)
         kh_vk_region_unpin(o->extra);
      kvk_obj_clear(vk, rel->mem_id);
      /* Flush native KosmicKrisp's MTLResidencySet commit so Metal immediately
       * releases its retain on the removed no-copy MTLBuffer and invokes
       * kh_vk_region_unpin before K_REGION_FREE waits on free_done. */
      if (hdev->queue_count > 0 && hdev->queues[0] && hdev->queues[0]->queue) {
         VkSubmitInfo flush_si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO };
         hdev->fn.QueueSubmit(hdev->queues[0]->queue, 1, &flush_si, VK_NULL_HANDLE);
      }
      kvk_kick_reap(vk->ctx);
   }
   return KOSM_ERR_NONE;
}

static void
kvk_open_queues_add(struct kh_vk_ctx *vk, struct kvk_host_queue *hq)
{
   for (uint32_t i = 0; i < vk->open_queue_count; i++) {
      if (vk->open_queues[i] == hq)
         return;
   }
   if (vk->open_queue_count < 16u)
      vk->open_queues[vk->open_queue_count++] = hq;
}

static void
kvk_open_queues_remove(struct kh_vk_ctx *vk, struct kvk_host_queue *hq)
{
   for (uint32_t i = 0; i < vk->open_queue_count; i++) {
      if (vk->open_queues[i] == hq) {
         vk->open_queues[i] = vk->open_queues[--vk->open_queue_count];
         return;
      }
   }
}

static bool
kvk_has_flush_wanted(struct kh_vk_ctx *vk)
{
   struct kh_ctx *c = vk->ctx;
   for (uint32_t i = 0; i < vk->open_queue_count; i++) {
      uint32_t qi = vk->open_queues[i]->coalesce_queue_idx;
      if (qi < c->queues) {
         uint64_t wanted = atomic_load_explicit(&vk->flush_wanted[qi], memory_order_acquire);
         uint64_t handed = atomic_load_explicit(&c->q[qi].handed, memory_order_relaxed);
         if (wanted > handed)
            return true;
      }
   }
   return false;
}

static void
kvk_request_flush(struct kh_ctx *c, uint32_t queue_idx, uint64_t commit_no)
{
   if (!c || !atomic_load_explicit(&c->is_vk_split, memory_order_acquire))
      return;
   struct kh_vk_ctx *vk = c->vk;
   if (!vk || queue_idx >= KOSM_MAX_QUEUES)
      return;
   uint64_t cur = atomic_load_explicit(&vk->flush_wanted[queue_idx], memory_order_relaxed);
   while (commit_no > cur &&
          !atomic_compare_exchange_weak_explicit(&vk->flush_wanted[queue_idx], &cur, commit_no,
                                                 memory_order_release, memory_order_relaxed)) {
   }
   pthread_mutex_lock(&vk->decode_lock);
   atomic_fetch_add_explicit(&vk->wake_seq, 1, memory_order_release);
   pthread_cond_signal(&vk->decode_cond);
   pthread_mutex_unlock(&vk->decode_lock);
}

static uint32_t
kvk_queue_submit_native(struct kh_vk_ctx *vk, struct kvk_host_queue *hq,
                        uint32_t q_idx, const VkCommandBuffer *cbs, uint32_t cb_count,
                        uint32_t slot, uint64_t guest_commit,
                        uint32_t fence_slot, uint64_t fence_val,
                        const struct kvk_tl_signal *extra_fences,
                        uint32_t extra_fence_count,
                        const struct kvk_sem_op *waits, uint32_t wait_count,
                        const struct kvk_sem_op *signals, uint32_t signal_count,
                        const struct kvk_submit_query_range *queries,
                        uint32_t query_count)
{
   struct kh_ctx *c = vk->ctx;
   struct kvk_host_dev *hdev = hq->hdev;

   /* Build wait and signal semaphore arrays (+1 for internal completion timeline) */
   VkSemaphore stack_wsem[8], stack_ssem[9];
   VkPipelineStageFlags stack_wstage[8];
   uint64_t stack_wval[8], stack_sval[9];

   VkSemaphore *wsems = wait_count <= 8 ? stack_wsem : calloc(wait_count, sizeof(*wsems));
   VkPipelineStageFlags *wstages =
      wait_count <= 8 ? stack_wstage : calloc(wait_count, sizeof(*wstages));
   uint64_t *wvals = wait_count <= 8 ? stack_wval : calloc(wait_count, sizeof(*wvals));

   uint32_t total_sigs = signal_count + 1u;
   VkSemaphore *ssems = total_sigs <= 9 ? stack_ssem : calloc(total_sigs, sizeof(*ssems));
   uint64_t *svals = total_sigs <= 9 ? stack_sval : calloc(total_sigs, sizeof(*svals));

   if (!wsems || !wstages || !wvals || !ssems || !svals) {
      if (wsems != stack_wsem) free(wsems);
      if (wstages != stack_wstage) free(wstages);
      if (wvals != stack_wval) free(wvals);
      if (ssems != stack_ssem) free(ssems);
      if (svals != stack_sval) free(svals);
      for (uint32_t i = 0; i < query_count; i++)
         kvk_qp_release(queries[i].hqp);
      return KOSM_ERR_NO_MEMORY;
   }

   uint32_t wcnt = 0;
   for (uint32_t i = 0; i < wait_count; i++) {
      struct kvk_sem_op op;
      memcpy(&op, &waits[i], sizeof(op));
      struct kvk_host_obj *so = kvk_obj_get(vk, op.sem_id, KVK_OBJ_SEMAPHORE);
      if (!so || !so->vk_handle)
         continue;
      wsems[wcnt] = (VkSemaphore)(uintptr_t)so->vk_handle;
      wstages[wcnt] = op.stage_mask ? op.stage_mask : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
      wvals[wcnt] = kosm_u64_get(op.value);
      wcnt++;
   }

   uint32_t scnt = 0, tl_cnt = 0;
   for (uint32_t i = 0; i < signal_count; i++) {
      struct kvk_sem_op op;
      memcpy(&op, &signals[i], sizeof(op));
      struct kvk_host_obj *so = kvk_obj_get(vk, op.sem_id, KVK_OBJ_SEMAPHORE);
      if (so && so->vk_handle) {
         ssems[scnt] = (VkSemaphore)(uintptr_t)so->vk_handle;
         svals[scnt] = kosm_u64_get(op.value);
         scnt++;
      }
      if (op.event_slot != KVK_SYNC_NONE && op.event_slot < c->events_count)
         tl_cnt++;
   }

   /* Keep hq->timeline_sem (= c->q[q_idx].show_event) aligned with guest_commit
    * so GPU-to-GPU waiters (K_SHOW_WAIT / QUEUE_WAIT_CTX) wait on the exact value. */
   uint64_t internal_seq = (guest_commit > hq->submitted_seq)
                              ? guest_commit
                              : (hq->submitted_seq + 1u);
   hq->submitted_seq = internal_seq;
   ssems[scnt] = hq->timeline_sem;
   svals[scnt] = internal_seq;
   scnt++;

   uint32_t total_tl = tl_cnt + extra_fence_count;
   size_t item_sz = sizeof(struct kvk_pending_submit) +
                    (size_t)total_tl * sizeof(struct kvk_tl_signal) +
                    (size_t)query_count * sizeof(struct kvk_submit_query_range);
   struct kvk_pending_submit *item = calloc(1, item_sz);
   if (!item) {
      if (wsems != stack_wsem) free(wsems);
      if (wstages != stack_wstage) free(wstages);
      if (wvals != stack_wval) free(wvals);
      if (ssems != stack_ssem) free(ssems);
      if (svals != stack_sval) free(svals);
      for (uint32_t i = 0; i < query_count; i++)
         kvk_qp_release(queries[i].hqp);
      return KOSM_ERR_NO_MEMORY;
   }
   item->hq = hq;
   item->internal_seq = internal_seq;
   item->guest_commit = guest_commit;
   item->has_commands = cb_count != 0;
   item->queue_idx = q_idx;
   item->fence_slot = fence_slot;
   item->fence_val = fence_val;
   item->query_count = query_count;
   if (query_count > 0) {
      item->queries = (struct kvk_submit_query_range *)(item->tl_signals + total_tl);
      memcpy(item->queries, queries, (size_t)query_count * sizeof(*queries));
   }
   item->tl_count = 0;
   for (uint32_t i = 0; i < extra_fence_count && item->tl_count < total_tl; i++) {
      if (extra_fences[i].event_slot != KVK_SYNC_NONE &&
          extra_fences[i].event_slot < c->events_count) {
         item->tl_signals[item->tl_count++] = extra_fences[i];
      }
   }
   for (uint32_t i = 0; i < signal_count && item->tl_count < total_tl; i++) {
      struct kvk_sem_op op;
      memcpy(&op, &signals[i], sizeof(op));
      if (op.event_slot != KVK_SYNC_NONE && op.event_slot < c->events_count) {
         item->tl_signals[item->tl_count].event_slot = op.event_slot;
         item->tl_signals[item->tl_count].value = kosm_u64_get(op.value);
         item->tl_count++;
      }
   }

   VkTimelineSemaphoreSubmitInfo tssi = {
      .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
      .waitSemaphoreValueCount = wcnt,
      .pWaitSemaphoreValues = wcnt ? wvals : NULL,
      .signalSemaphoreValueCount = scnt,
      .pSignalSemaphoreValues = svals,
   };
   VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .pNext = &tssi,
      .waitSemaphoreCount = wcnt,
      .pWaitSemaphores = wcnt ? wsems : NULL,
      .pWaitDstStageMask = wcnt ? wstages : NULL,
      .commandBufferCount = cb_count,
      .pCommandBuffers = cb_count ? cbs : NULL,
      .signalSemaphoreCount = scnt,
      .pSignalSemaphores = ssems,
   };

   if (cb_count)
      hq->slot_seq[slot] = internal_seq;

   VkResult res = hdev->fn.QueueSubmit(hq->queue, 1, &si, VK_NULL_HANDLE);
   vk->native_submits++;
   if (res == VK_SUCCESS) {
      uint64_t prev_handed = atomic_load_explicit(&c->q[q_idx].handed, memory_order_relaxed);
      if (item->guest_commit > prev_handed) {
         atomic_store_explicit(&c->q[q_idx].handed, item->guest_commit, memory_order_release);
         atomic_thread_fence(memory_order_seq_cst);
         if (atomic_load_explicit(&vk->handed_waiters, memory_order_acquire) > 0u) {
            pthread_mutex_lock(&vk->decode_lock);
            pthread_cond_broadcast(&vk->handed_cond);
            pthread_mutex_unlock(&vk->decode_lock);
         }
      }
   } else {
      kh_log(c->host, KOSM_HOST_LOG_WARN,
             "ctx %u: vkQueueSubmit failed (%d) commit %llu",
             c->index, res, (unsigned long long)item->guest_commit);
      item->failed = true;
      if (cb_count)
         hq->slot_seq[slot] = 0;
      struct kh_queue *kq = &c->q[q_idx];
      pthread_mutex_lock(&kq->lock);
      if (kq->show_event) {
         uint64_t target = item->guest_commit;
         uint64_t wmax = atomic_load_explicit(&kq->show_wait_max, memory_order_acquire);
         if (wmax > target)
            target = wmax;
         if (target > kq->show_cpu_signaled) {
            kh_x_signal_event_cpu(kq->show_event, target);
            kq->show_cpu_signaled = target;
            if (target > kq->show_signaled)
               kq->show_signaled = target;
         }
      }
      pthread_mutex_unlock(&kq->lock);
      if (item->guest_commit > atomic_load_explicit(&kq->handed, memory_order_relaxed)) {
         atomic_store_explicit(&kq->handed, item->guest_commit, memory_order_release);
         atomic_thread_fence(memory_order_seq_cst);
         if (atomic_load_explicit(&vk->handed_waiters, memory_order_acquire) > 0u) {
            pthread_mutex_lock(&vk->decode_lock);
            pthread_cond_broadcast(&vk->handed_cond);
            pthread_mutex_unlock(&vk->decode_lock);
         }
      }
   }

   if (wsems != stack_wsem) free(wsems);
   if (wstages != stack_wstage) free(wstages);
   if (wvals != stack_wval) free(wvals);
   if (ssems != stack_ssem) free(ssems);
   if (svals != stack_sval) free(svals);

   pthread_mutex_lock(&vk->complete_lock);
   if (vk->complete_tail)
      vk->complete_tail->next = item;
   else
      vk->complete_head = item;
   vk->complete_tail = item;
   pthread_cond_signal(&vk->complete_cond);
   pthread_mutex_unlock(&vk->complete_lock);

   atomic_fetch_add(&c->host->st.commits, 1);
   atomic_fetch_add_explicit(&c->commits_made, 1, memory_order_relaxed);
   return KOSM_ERR_NONE;
}

static inline void
kvk_coalesce_close_fold(struct kvk_host_queue *hq)
{
   if (hq && hq->coalesce_fold_open) {
      hq->hdev->fn.EndCommandBuffer(hq->coalesce_fold_cb);
      hq->coalesce_fold_open = false;
      hq->coalesce_fold_cb = VK_NULL_HANDLE;
      hq->coalesce_fold_count = 0;
   }
}

static uint32_t
kvk_queue_flush_coalesced(struct kh_vk_ctx *vk, struct kvk_host_queue *hq)
{
   if (!hq || !hq->coalesce_open)
      return KOSM_ERR_NONE;
   kvk_coalesce_close_fold(hq);
   uint32_t slot = hq->coalesce_slot;
   uint32_t cb_count = hq->coalesce_cb_count;
   uint32_t q_idx = hq->coalesce_queue_idx;
   uint64_t last_commit = hq->coalesce_last_commit;
   uint32_t wait_n = hq->coalesce_wait_count;
   uint32_t sig_n = hq->coalesce_signal_count;
   uint32_t extra_fences_n = hq->coalesce_fence_count;
   uint32_t query_n = hq->coalesce_query_count;
   struct kvk_sem_op waits[KVK_COALESCE_MAX_WAITS];
   struct kvk_sem_op signals[KVK_COALESCE_MAX_SIGNALS];
   struct kvk_tl_signal extra_fences[KVK_COALESCE_MAX_FENCES];
   struct kvk_submit_query_range queries[KVK_COALESCE_MAX_QUERIES];
   if (wait_n > 0)
      memcpy(waits, hq->coalesce_waits, wait_n * sizeof(waits[0]));
   if (sig_n > 0)
      memcpy(signals, hq->coalesce_signals, sig_n * sizeof(signals[0]));
   if (extra_fences_n > 0)
      memcpy(extra_fences, hq->coalesce_fences,
             extra_fences_n * sizeof(extra_fences[0]));
   if (query_n > 0)
      memcpy(queries, hq->coalesce_queries, query_n * sizeof(queries[0]));
   uint32_t batch_submits = hq->coalesce_count;
   hq->coalesce_open = false;
   hq->coalesce_cb_count = 0;
   hq->coalesce_count = 0;
   hq->coalesce_wait_count = 0;
   hq->coalesce_signal_count = 0;
   hq->coalesce_fence_count = 0;
   hq->coalesce_query_count = 0;
   kvk_open_queues_remove(vk, hq);

   struct kh_ctx *c = vk->ctx;
   if (batch_submits > 1u) {
      atomic_fetch_add_explicit(&c->host->st.adaptive_coalesced_batches, 1,
                                memory_order_relaxed);
      atomic_max_u64(&c->host->st.adaptive_max_batch, batch_submits);
   }
   if (atomic_load_explicit(&c->refused, memory_order_acquire) ||
       atomic_load_explicit(&c->host->stop, memory_order_acquire)) {
      for (uint32_t i = 0; i < query_n; i++)
         kvk_qp_release(queries[i].hqp);
      return KOSM_ERR_NONE;
   }

   return kvk_queue_submit_native(vk, hq, q_idx, hq->slot_cbs[slot], cb_count, slot,
                                  last_commit, KVK_SYNC_NONE, 0,
                                  extra_fences_n ? extra_fences : NULL,
                                  extra_fences_n,
                                  wait_n ? waits : NULL, wait_n,
                                  sig_n ? signals : NULL, sig_n,
                                  query_n ? queries : NULL, query_n);
}

static void
kvk_flush_all_coalesced(struct kh_vk_ctx *vk)
{
   while (vk->open_queue_count > 0) {
      struct kvk_host_queue *hq = vk->open_queues[vk->open_queue_count - 1];
      kvk_queue_flush_coalesced(vk, hq);
   }
}

static void
kvk_flush_dev_coalesced(struct kh_vk_ctx *vk, struct kvk_host_dev *hdev)
{
   for (uint32_t i = vk->open_queue_count; i > 0; i--) {
      struct kvk_host_queue *hq = vk->open_queues[i - 1];
      if (hq->hdev == hdev)
         kvk_queue_flush_coalesced(vk, hq);
   }
}

/* Check whether an incoming submit on the same host queue can merge into the
 * currently open coalesced batch. All incoming wait semaphores must already be
 * satisfied by hq->coalesce_signals (binary signals are canceled on wait;
 * timeline signals must reach >= wait value), and incoming signals must fit
 * without duplicating an unconsumed binary semaphore. */
static bool
kvk_can_coalesce_into_open(const struct kvk_host_queue *hq, uint32_t q_idx,
                           uint32_t cb_count, uint32_t fence_slot,
                           const struct kvk_sem_op *waits, uint32_t wait_count,
                           const struct kvk_sem_op *signals, uint32_t signal_count,
                           uint32_t coalesce_max, uint32_t *consumed_bin_mask_out)
{
   if (!hq->coalesce_open || hq->coalesce_queue_idx != q_idx)
      return false;
   if (hq->coalesce_count >= coalesce_max ||
       hq->coalesce_cb_count + cb_count > 64u)
      return false;
   if (fence_slot != KVK_SYNC_NONE &&
       hq->coalesce_fence_count >= KVK_COALESCE_MAX_FENCES)
      return false;

   uint32_t consumed_bin_mask = 0;
   for (uint32_t w = 0; w < wait_count; w++) {
      struct kvk_sem_op wop;
      memcpy(&wop, &waits[w], sizeof(wop));
      if (wop.sem_id == KVK_ID_NONE)
         continue;
      bool matched = false;
      for (uint32_t s = 0; s < hq->coalesce_signal_count; s++) {
         const struct kvk_sem_op *sop = &hq->coalesce_signals[s];
         if (sop->sem_id != wop.sem_id)
            continue;
         if (wop.event_slot == KVK_SYNC_NONE) {
            if (sop->event_slot == KVK_SYNC_NONE && !(consumed_bin_mask & (1u << s))) {
               consumed_bin_mask |= (1u << s);
               matched = true;
               break;
            }
         } else {
            if (sop->event_slot != KVK_SYNC_NONE &&
                kosm_u64_get(sop->value) >= kosm_u64_get(wop.value)) {
               matched = true;
               break;
            }
         }
      }
      if (!matched)
         return false;
   }

   /* Count surviving signals after canceling matched binary signals and verify
    * incoming signals fit without duplicating any live binary semaphore. */
   uint32_t live_sigs = 0;
   for (uint32_t s = 0; s < hq->coalesce_signal_count; s++) {
      if (!(consumed_bin_mask & (1u << s)))
         live_sigs++;
   }

   uint32_t added = 0;
   for (uint32_t i = 0; i < signal_count; i++) {
      struct kvk_sem_op sop;
      memcpy(&sop, &signals[i], sizeof(sop));
      if (sop.sem_id == KVK_ID_NONE)
         continue;
      bool dup_tl = false;
      for (uint32_t s = 0; s < hq->coalesce_signal_count; s++) {
         if (consumed_bin_mask & (1u << s))
            continue;
         if (hq->coalesce_signals[s].sem_id == sop.sem_id) {
            if (sop.event_slot == KVK_SYNC_NONE)
               return false; /* binary semaphore signaled twice without wait */
            dup_tl = true;
            break;
         }
      }
      if (!dup_tl) {
         /* Also reject duplicate binary semaphore within signals[] itself. */
         for (uint32_t j = 0; j < i; j++) {
            struct kvk_sem_op prev;
            memcpy(&prev, &signals[j], sizeof(prev));
            if (prev.sem_id == sop.sem_id) {
               if (sop.event_slot == KVK_SYNC_NONE)
                  return false;
               dup_tl = true;
               break;
            }
         }
         if (!dup_tl)
            added++;
      }
   }

   if (live_sigs + added > KVK_COALESCE_MAX_SIGNALS)
      return false;

   *consumed_bin_mask_out = consumed_bin_mask;
   return true;
}

static void
kvk_coalesce_apply_sems(struct kvk_host_queue *hq, uint32_t consumed_bin_mask,
                        const struct kvk_sem_op *signals, uint32_t signal_count)
{
   /* Compact out consumed binary signals. */
   if (consumed_bin_mask) {
      uint32_t dst = 0;
      for (uint32_t s = 0; s < hq->coalesce_signal_count; s++) {
         if (!(consumed_bin_mask & (1u << s)))
            hq->coalesce_signals[dst++] = hq->coalesce_signals[s];
      }
      hq->coalesce_signal_count = dst;
   }

   /* Merge incoming signals (timeline semaphores keep max value). */
   for (uint32_t i = 0; i < signal_count; i++) {
      struct kvk_sem_op sop;
      memcpy(&sop, &signals[i], sizeof(sop));
      if (sop.sem_id == KVK_ID_NONE)
         continue;
      bool merged = false;
      if (sop.event_slot != KVK_SYNC_NONE) {
         for (uint32_t s = 0; s < hq->coalesce_signal_count; s++) {
            if (hq->coalesce_signals[s].sem_id == sop.sem_id) {
               uint64_t cur_v = kosm_u64_get(hq->coalesce_signals[s].value);
               uint64_t new_v = kosm_u64_get(sop.value);
               if (new_v > cur_v)
                  hq->coalesce_signals[s].value = sop.value;
               merged = true;
               break;
            }
         }
      }
      if (!merged && hq->coalesce_signal_count < KVK_COALESCE_MAX_SIGNALS)
         hq->coalesce_signals[hq->coalesce_signal_count++] = sop;
   }
}

static uint32_t
kvk_handle_submit(struct kh_vk_ctx *vk, const uint32_t *rec, uint32_t words,
                  bool next_is_same_q_submit)
{
   struct kh_ctx *c = vk->ctx;
   if (words < KOSM_WORDS(struct kosm_vk_submit))
      return KOSM_ERR_OP;
   struct kosm_vk_submit sub;
   memcpy(&sub, rec, sizeof(sub));
   if (sub.pad != 0u || sub.flags != 0u)
      return KOSM_ERR_OP;

   uint32_t q_idx = kosm_hdr_arg(sub.hdr);
   if (q_idx >= c->queues)
      return KOSM_ERR_RANGE;

   size_t need = sizeof(sub) +
                 (size_t)sub.wait_count * sizeof(struct kvk_sem_op) +
                 (size_t)sub.cb_count * sizeof(struct kosm_ref) +
                 (size_t)sub.signal_count * sizeof(struct kvk_sem_op);
   if (need != (size_t)words * 4u)
      return KOSM_ERR_OP;

   struct kvk_host_obj *qo = kvk_obj_get(vk, sub.queue_id, KVK_OBJ_QUEUE);
   if (!qo || !qo->extra)
      return KOSM_ERR_ID;
   struct kvk_host_queue *hq = qo->extra;
   struct kvk_host_dev *hdev = hq->hdev;

   const uint8_t *p = (const uint8_t *)rec + sizeof(sub);
   const struct kvk_sem_op *waits = (const struct kvk_sem_op *)p;
   p += (size_t)sub.wait_count * sizeof(struct kvk_sem_op);
   const struct kosm_ref *cb_chunks = (const struct kosm_ref *)p;
   p += (size_t)sub.cb_count * sizeof(struct kosm_ref);
   const struct kvk_sem_op *signals = (const struct kvk_sem_op *)p;

   uint64_t guest_commit = kosm_u64_get(sub.commit_no);
   uint64_t fence_val = kosm_u64_get(sub.fence_val);

   uint64_t hq_done = atomic_load_explicit(&hq->completed_seq, memory_order_acquire);
   uint64_t hq_in_flight = hq->submitted_seq > hq_done ? hq->submitted_seq - hq_done : 0;
   bool sem_chained = (hq->coalesce_signal_count > 0 || sub.wait_count > 0 || sub.signal_count > 0);
   uint32_t eff_coalesce_max = vk->coalesce_adaptive
      ? kh_adaptive_coalesce_target(0, hq_in_flight, true, sem_chained)
      : vk->coalesce_max;
   uint32_t idle_burst_cap =
      (vk->coalesce_adaptive && hq_in_flight == 0 && (hq->coalesce_open || next_is_same_q_submit))
         ? (sem_chained ? 8u : KH_COALESCE_DEFAULT_COMMITS)
         : eff_coalesce_max;

   uint32_t consumed_bin_mask = 0;
   bool join_open = false;
   if (hq->coalesce_open) {
      if (vk->coalesce_enabled &&
          kvk_can_coalesce_into_open(hq, q_idx, sub.cb_count, sub.fence_slot,
                                     waits, sub.wait_count, signals, sub.signal_count,
                                     idle_burst_cap, &consumed_bin_mask)) {
         join_open = true;
      } else {
         uint32_t ferr = kvk_queue_flush_coalesced(vk, hq);
         if (ferr)
            return ferr;
         hq_done = atomic_load_explicit(&hq->completed_seq, memory_order_acquire);
         hq_in_flight = hq->submitted_seq > hq_done ? hq->submitted_seq - hq_done : 0;
         sem_chained = (hq->coalesce_signal_count > 0 || sub.wait_count > 0 || sub.signal_count > 0);
         eff_coalesce_max = vk->coalesce_adaptive
            ? kh_adaptive_coalesce_target(0, hq_in_flight, true, sem_chained)
            : vk->coalesce_max;
         idle_burst_cap =
            (vk->coalesce_adaptive && hq_in_flight == 0 && (hq->coalesce_open || next_is_same_q_submit))
               ? (sem_chained ? 8u : KH_COALESCE_DEFAULT_COMMITS)
               : eff_coalesce_max;
      }
   }

   /* Empty command-buffer submit (pure sync / semaphore / fence submit) */
   if (sub.cb_count == 0) {
      if (join_open) {
         kvk_coalesce_apply_sems(hq, consumed_bin_mask, signals, sub.signal_count);
         if (guest_commit > hq->coalesce_last_commit)
            hq->coalesce_last_commit = guest_commit;
         hq->coalesce_count++;
         vk->guest_submits++;
         vk->coalesced_submits++;
         if (sub.fence_slot != KVK_SYNC_NONE &&
             hq->coalesce_fence_count < KVK_COALESCE_MAX_FENCES) {
            hq->coalesce_fences[hq->coalesce_fence_count].event_slot = sub.fence_slot;
            hq->coalesce_fences[hq->coalesce_fence_count].value = fence_val;
            hq->coalesce_fence_count++;
         }
         uint64_t wanted = atomic_load_explicit(&vk->flush_wanted[q_idx], memory_order_acquire);
         uint64_t handed = atomic_load_explicit(&c->q[q_idx].handed, memory_order_relaxed);
         const uint32_t empty_cap =
            (vk->coalesce_adaptive && hq_in_flight == 0 && next_is_same_q_submit)
               ? idle_burst_cap
               : eff_coalesce_max;
         if (hq->coalesce_count >= empty_cap ||
             hq->coalesce_fence_count >= KVK_COALESCE_MAX_FENCES ||
             (wanted > handed && hq->coalesce_last_commit >= wanted)) {
            return kvk_queue_flush_coalesced(vk, hq);
         }
         return KOSM_ERR_NONE;
      }
      vk->guest_submits++;
      return kvk_queue_submit_native(vk, hq, q_idx, NULL, 0, 0, guest_commit,
                                     sub.fence_slot, fence_val, NULL, 0,
                                     waits, sub.wait_count, signals, sub.signal_count,
                                     NULL, 0);
   }

   if (!hq->coalesce_open && vk->open_queue_count >= 16u)
      kvk_flush_all_coalesced(vk);

   /* Let workers start on this submit while its native CB slot is still
    * busy. Only the compile queue changes here. Slot reuse, recording and
    * submission stay behind the same timeline wait as before. */
   if (__builtin_expect(atomic_load_explicit(&c->pending_compiles, memory_order_acquire) > 0, 0)) {
      /* Only kvk-decode writes promoted. Capture the backlog even if the
       * first requested compile takes a long time to finish. */
      const bool first = vk->compile_stats.start_ns && !vk->compile_stats.promoted;
      for (uint32_t i = 0; i < sub.cb_count; i++) {
         struct kosm_ref cref;
         memcpy(&cref, &cb_chunks[i], sizeof(cref));
         kvk_cb_prioritize_pipelines(vk, cref, 0);
      }
      if (first && vk->compile_stats.promoted) {
         struct kvk_compile_pool *pool = vk->vhost->compile_pool;
         pthread_mutex_lock(&vk->compile_lock);
         pthread_mutex_lock(&pool->lock);
         struct kvk_compile_stats snapshot = vk->compile_stats;
         pthread_mutex_unlock(&pool->lock);
         pthread_mutex_unlock(&vk->compile_lock);
         kvk_compile_report(c, &snapshot, "first_priority", kh_now_ns());
      }
   }

   /* Open a fresh native CB slot if not currently coalescing on this queue. */
   const bool need_chain_barrier = join_open && (sub.wait_count > 0);
   const bool fit_in_coalesce =
      vk->coalesce_enabled &&
      sub.wait_count <= KVK_COALESCE_MAX_WAITS &&
      sub.signal_count <= KVK_COALESCE_MAX_SIGNALS &&
      sub.cb_count <= 64u;

   if (!hq->coalesce_open) {
      uint32_t slot = hq->next_slot & (KVK_CB_SLOTS - 1u);
      uint64_t need_seq = hq->slot_seq[slot];
      while (need_seq > atomic_load_explicit(&hq->completed_seq, memory_order_acquire) &&
             !atomic_load_explicit(&vk->stop, memory_order_acquire) &&
             !atomic_load_explicit(&c->refused, memory_order_acquire)) {
         VkSemaphoreWaitInfo wi = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            .semaphoreCount = 1,
            .pSemaphores = &hq->timeline_sem,
            .pValues = &need_seq,
         };
         hdev->fn.WaitSemaphores(hdev->dev, &wi, 20000000ull);
         uint64_t cur = 0;
         if (hdev->fn.GetSemaphoreCounterValue(hdev->dev, hq->timeline_sem, &cur) == VK_SUCCESS &&
             cur > atomic_load_explicit(&hq->completed_seq, memory_order_relaxed))
            atomic_store_explicit(&hq->completed_seq, cur, memory_order_release);
      }
      if (atomic_load_explicit(&vk->stop, memory_order_acquire) ||
          atomic_load_explicit(&c->refused, memory_order_acquire))
         return KOSM_ERR_NONE;

      hq->next_slot++;
      hdev->fn.ResetCommandPool(hdev->dev, hq->pools[slot], 0);
      hq->slot_seq[slot] = 0;
      hq->coalesce_open = true;
      hq->coalesce_fold_open = false;
      hq->coalesce_fold_cb = VK_NULL_HANDLE;
      hq->coalesce_fold_count = 0;
      hq->coalesce_slot = slot;
      hq->coalesce_cb_count = 0;
      hq->coalesce_count = 0;
      hq->coalesce_wait_count = 0;
      hq->coalesce_signal_count = 0;
      hq->coalesce_fence_count = 0;
      hq->coalesce_query_count = 0;
      hq->coalesce_last_commit = guest_commit;
      hq->coalesce_queue_idx = q_idx;
      if (fit_in_coalesce && sub.wait_count > 0) {
         memcpy(hq->coalesce_waits, waits, sub.wait_count * sizeof(waits[0]));
         hq->coalesce_wait_count = sub.wait_count;
      }
      kvk_open_queues_add(vk, hq);
   }

   /* Record non-foldable guest CBs (all graphics/render/query/event/secondary/
    * push-descriptor CBs) into their own clean native VkCommandBuffer inside
    * slot_cbs[coalesce_slot] so dynamic/pipeline/descriptor/root-table state
    * never leaks across guest CB boundaries. Consecutive self-contained pure
    * compute/transfer CBs fold into one native VkCommandBuffer (up to
    * KVK_COALESCE_MAX_FOLD_CBS) to eliminate per-CB Metal encoder/allocator
    * overhead on multi-CB compute workloads. */
   VkCommandBufferBeginInfo cbbi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   for (uint32_t i = 0; i < sub.cb_count; i++) {
      struct kosm_ref cref;
      memcpy(&cref, &cb_chunks[i], sizeof(cref));
      struct kvk_replay_state rst = {
         .hq = hq,
         .cur_view_count = 1u,
      };

      bool may_fold = hq->coalesce_fold_open || (i + 1u < sub.cb_count) ||
                      (fit_in_coalesce && vk->coalesce_enabled);
      bool can_fold = may_fold && kvk_cb_can_fold_compute(vk, cref);

      if (can_fold) {
         if (hq->coalesce_fold_open &&
             hq->coalesce_fold_count >= KVK_COALESCE_MAX_FOLD_CBS)
            kvk_coalesce_close_fold(hq);

         if (!hq->coalesce_fold_open) {
            VkCommandBuffer cb =
               kvk_queue_slot_get_cb(hq, hq->coalesce_slot, hq->coalesce_cb_count);
            if (!cb)
               return KOSM_ERR_NO_MEMORY;
            hq->coalesce_cb_count++;
            hdev->fn.BeginCommandBuffer(cb, &cbbi);
            hq->coalesce_fold_open = true;
            hq->coalesce_fold_cb = cb;
            hq->coalesce_fold_count = 0;
         }

         VkCommandBuffer cb = hq->coalesce_fold_cb;
         if (i == 0 && need_chain_barrier && hdev->fn.CmdPipelineBarrier) {
            VkMemoryBarrier mb = {
               .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
               .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
               .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            };
            hdev->fn.CmdPipelineBarrier(cb,
                                        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                        0, 1, &mb, 0, NULL, 0, NULL);
         }
         kvk_replay_cb_chain(vk, hdev, cb, cref, 0, &rst);
         hq->coalesce_fold_count++;
      } else {
         kvk_coalesce_close_fold(hq);
         VkCommandBuffer cb =
            kvk_queue_slot_get_cb(hq, hq->coalesce_slot, hq->coalesce_cb_count);
         if (!cb)
            return KOSM_ERR_NO_MEMORY;
         hq->coalesce_cb_count++;
         hdev->fn.BeginCommandBuffer(cb, &cbbi);
         if (i == 0 && need_chain_barrier && hdev->fn.CmdPipelineBarrier) {
            VkMemoryBarrier mb = {
               .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
               .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
               .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
            };
            hdev->fn.CmdPipelineBarrier(cb,
                                        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                        VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                        0, 1, &mb, 0, NULL, 0, NULL);
         }
         kvk_replay_cb_chain(vk, hdev, cb, cref, 0, &rst);
         hdev->fn.EndCommandBuffer(cb);
      }
   }

   hq->coalesce_count++;
   if (guest_commit > hq->coalesce_last_commit)
      hq->coalesce_last_commit = guest_commit;
   vk->guest_submits++;
   if (hq->coalesce_count > 1u)
      vk->coalesced_submits++;

   if (!join_open && !fit_in_coalesce) {
      /* Oversized submit (or coalescing disabled): flush immediately with raw waits/signals. */
      kvk_coalesce_close_fold(hq);
      uint32_t slot = hq->coalesce_slot;
      uint32_t cb_count = hq->coalesce_cb_count;
      uint32_t query_n = hq->coalesce_query_count;
      struct kvk_submit_query_range queries[KVK_COALESCE_MAX_QUERIES];
      if (query_n > 0)
         memcpy(queries, hq->coalesce_queries, query_n * sizeof(queries[0]));
      hq->coalesce_open = false;
      hq->coalesce_cb_count = 0;
      hq->coalesce_count = 0;
      hq->coalesce_wait_count = 0;
      hq->coalesce_signal_count = 0;
      hq->coalesce_fence_count = 0;
      hq->coalesce_query_count = 0;
      kvk_open_queues_remove(vk, hq);
      return kvk_queue_submit_native(vk, hq, q_idx, hq->slot_cbs[slot], cb_count, slot,
                                     guest_commit, sub.fence_slot, fence_val, NULL, 0,
                                     waits, sub.wait_count, signals, sub.signal_count,
                                     query_n ? queries : NULL, query_n);
   }

   kvk_coalesce_apply_sems(hq, consumed_bin_mask, signals, sub.signal_count);
   if (sub.fence_slot != KVK_SYNC_NONE &&
       hq->coalesce_fence_count < KVK_COALESCE_MAX_FENCES) {
      hq->coalesce_fences[hq->coalesce_fence_count].event_slot = sub.fence_slot;
      hq->coalesce_fences[hq->coalesce_fence_count].value = fence_val;
      hq->coalesce_fence_count++;
   }

   uint64_t wanted = atomic_load_explicit(&vk->flush_wanted[q_idx], memory_order_acquire);
   uint64_t handed = atomic_load_explicit(&c->q[q_idx].handed, memory_order_relaxed);
   /* Mirror kosm_host_ring.c's coalesce lookahead: on an idle queue, flush a
    * lone submit immediately, but keep batching when another submit for this
    * queue is already waiting in the ring buffer. */
   const uint32_t flush_cap =
      (vk->coalesce_adaptive && hq_in_flight == 0 && next_is_same_q_submit)
         ? idle_burst_cap
         : eff_coalesce_max;
   const bool adaptive_idle_flush =
      vk->coalesce_adaptive && hq_in_flight == 0 && hq->coalesce_count == 1u &&
      !next_is_same_q_submit;
   const bool flush_now = adaptive_idle_flush ||
                          hq->coalesce_count >= flush_cap ||
                          hq->coalesce_cb_count >= 64u ||
                          hq->coalesce_fence_count >= KVK_COALESCE_MAX_FENCES ||
                          (wanted > handed && hq->coalesce_last_commit >= wanted);
   if (flush_now) {
      if (adaptive_idle_flush)
         atomic_fetch_add_explicit(&c->host->st.adaptive_flush_idle, 1,
                                   memory_order_relaxed);
      return kvk_queue_flush_coalesced(vk, hq);
   }
   return KOSM_ERR_NONE;
}

static uint32_t
kvk_handle_wait_gate(struct kh_vk_ctx *vk, const struct kosm_vk_wait_gate *wg)
{
   if (vk->open_queue_count > 0)
      kvk_flush_all_coalesced(vk);
   struct kh_ctx *c = vk->ctx;
   struct kosm_host *h = c->host;
   const uint64_t deadline = kh_now_ns() + 2000000000ull; /* 2 s bounded wait */

   if (wg->gate_slot != KVK_SYNC_NONE) {
      if (wg->gate_slot >= c->events_count)
         return KOSM_ERR_RANGE;
      uint64_t target = kosm_u64_get(wg->prod_commit);
      if (target == 0)
         target = 1;
      _Atomic uint64_t *slot =
         (_Atomic uint64_t *)(c->block + c->events_offset) + wg->gate_slot;
      while (atomic_load_explicit(slot, memory_order_acquire) < target &&
             !atomic_load_explicit(&vk->stop, memory_order_acquire) &&
             !atomic_load_explicit(&c->refused, memory_order_acquire) &&
             !atomic_load_explicit(&h->stop, memory_order_acquire) &&
             kh_now_ns() < deadline) {
         struct timespec ts = { 0, 50000 };
         nanosleep(&ts, NULL);
      }
   }

   if (wg->prod_ctx != KVK_SYNC_NONE) {
      if (wg->prod_ctx >= KOSM_MAX_CONTEXTS || wg->prod_queue >= KOSM_MAX_QUEUES)
         return KOSM_ERR_RANGE;
      uint64_t prod_commit = kosm_u64_get(wg->prod_commit);
      if (prod_commit == 0)
         return KOSM_ERR_NONE;
      uint32_t my_q = kosm_hdr_arg(wg->hdr);
      if (wg->prod_ctx == c->index && wg->prod_serial == c->open_serial &&
          wg->prod_queue == my_q)
         return KOSM_ERR_NONE;

      bool nudged = false;
      while (!atomic_load_explicit(&vk->stop, memory_order_acquire) &&
             !atomic_load_explicit(&c->refused, memory_order_acquire) &&
             !atomic_load_explicit(&h->stop, memory_order_acquire) &&
             kh_now_ns() < deadline) {
         pthread_mutex_lock(&h->ctx_lock);
         struct kh_ctx *prod = h->ctx[wg->prod_ctx];
         if (!prod || prod->open_serial != wg->prod_serial ||
             wg->prod_queue >= prod->queues ||
             atomic_load_explicit(&prod->refused, memory_order_acquire)) {
            pthread_mutex_unlock(&h->ctx_lock);
            break;
         }
         struct kh_queue *pq = &prod->q[wg->prod_queue];
         uint64_t done = atomic_load_explicit((_Atomic uint64_t *)&pq->done_upto,
                                              memory_order_acquire);
         if (done >= prod_commit) {
            pthread_mutex_unlock(&h->ctx_lock);
            break;
         }
         if (!nudged) {
            nudged = true;
            if (atomic_load_explicit(&prod->is_vk_split, memory_order_acquire)) {
               if (prod_commit > atomic_load_explicit(&pq->handed, memory_order_acquire))
                  kvk_request_flush(prod, wg->prod_queue, prod_commit);
            } else {
               kosm_host_kick(h);
            }
         }
         pthread_mutex_unlock(&h->ctx_lock);
         struct timespec ts = { 0, 50000 };
         nanosleep(&ts, NULL);
      }
   }

   return KOSM_ERR_NONE;
}

/* ------------------------------------------------------------------------
 * kvk-complete & kvk-decode threads
 * ------------------------------------------------------------------------ */

static void
kvk_retire_submit(struct kh_vk_ctx *vk, struct kvk_pending_submit *item,
                  bool confirmed)
{
   struct kh_ctx *c = vk->ctx;
   bool kick_reap = false;

   /* Populate guest-visible query shadow memory BEFORE publishing fences,
    * timeline semaphores, or completed[] so guest vkGetQueryPoolResults can
    * read completed results directly from shared memory without a sync RPC. */
   if (!item->failed && item->query_count > 0 &&
       !atomic_load_explicit(&c->gone, memory_order_acquire)) {
      uint64_t stack_pairs[256]; /* up to 128 queries (value + avail) */
      for (uint32_t qi = 0; qi < item->query_count; qi++) {
         struct kvk_host_query_pool *hqp = item->queries[qi].hqp;
         uint32_t first = item->queries[qi].first_query;
         uint32_t last = item->queries[qi].last_query;
         if (!hqp || !hqp->shadow_region || !hqp->hdev || !hqp->hdev->dev ||
             !hqp->hdev->fn.GetQueryPoolResults || first > last || last >= hqp->query_count)
            continue;
         uint32_t cnt = last - first + 1u;
         uint64_t *pairs = (cnt <= 128u) ? stack_pairs : malloc((size_t)cnt * 16u);
         if (!pairs)
            continue;
         VkResult qres = hqp->hdev->fn.GetQueryPoolResults(
            hqp->hdev->dev, hqp->qp, first, cnt, (size_t)cnt * 16u, pairs, 16u,
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
         if (qres == VK_SUCCESS || qres == VK_NOT_READY) {
            struct kh_region *sr = kvk_region_pin_once(c, hqp->shadow_region);
            if (sr) {
               uint64_t need = (uint64_t)(last + 1u) * sizeof(struct kvk_query_shadow_entry);
               if (sr->ptr && (uint64_t)hqp->shadow_offset <= sr->size &&
                   need <= sr->size - hqp->shadow_offset) {
                  struct kvk_query_shadow_entry *entries =
                     (struct kvk_query_shadow_entry *)(sr->ptr + hqp->shadow_offset);
                  for (uint32_t k = 0; k < cnt; k++) {
                     if (pairs[2u * k + 1u] != 0) {
                        entries[first + k].value = pairs[2u * k];
                        atomic_store_explicit(
                           (_Atomic uint64_t *)&entries[first + k].done_commit,
                           item->guest_commit, memory_order_release);
                     }
                  }
               }
               kh_vk_region_unpin(sr);
            }
         }
         if (pairs != stack_pairs)
            free(pairs);
      }
   }
   for (uint32_t qi = 0; qi < item->query_count; qi++)
      kvk_qp_release(item->queries[qi].hqp);

   pthread_mutex_lock(&c->compl_lock);
   const bool gone = atomic_load_explicit(&c->gone, memory_order_relaxed);
   if (!gone) {
      _Atomic uint64_t *events = (_Atomic uint64_t *)(c->block + c->events_offset);
      bool ev_moved = false;
      if (item->fence_slot != KVK_SYNC_NONE && item->fence_slot < c->events_count) {
         uint64_t cur = atomic_load_explicit(&events[item->fence_slot], memory_order_relaxed);
         while (cur < item->fence_val &&
                !atomic_compare_exchange_weak_explicit(&events[item->fence_slot], &cur,
                                                       item->fence_val,
                                                       memory_order_release,
                                                       memory_order_relaxed)) {
         }
         ev_moved = true;
      }
      for (uint32_t i = 0; i < item->tl_count; i++) {
         uint32_t sl = item->tl_signals[i].event_slot;
         if (sl < c->events_count) {
            uint64_t val = item->tl_signals[i].value;
            uint64_t cur = atomic_load_explicit(&events[sl], memory_order_relaxed);
            while (cur < val &&
                   !atomic_compare_exchange_weak_explicit(&events[sl], &cur, val,
                                                          memory_order_release,
                                                          memory_order_relaxed)) {
            }
            ev_moved = true;
         }
      }
      if (ev_moved)
         atomic_fetch_add_explicit((_Atomic uint64_t *)&c->kctx->events_seq, 1,
                                   memory_order_release);
      if (item->queue_idx < c->queues && item->guest_commit > c->q[item->queue_idx].done_upto) {
         atomic_store_explicit((_Atomic uint64_t *)&c->q[item->queue_idx].done_upto,
                               item->guest_commit, memory_order_release);
         atomic_store_explicit((_Atomic uint64_t *)&c->hdr->completed[item->queue_idx],
                               item->guest_commit, memory_order_release);
         atomic_store_explicit((_Atomic uint64_t *)&c->kctx->completed[item->queue_idx],
                               item->guest_commit, memory_order_release);
         atomic_fetch_add_explicit(&c->reap_seq, 1, memory_order_release);
         kick_reap = true;
      }
   } else if (item->queue_idx < c->queues && item->guest_commit > c->q[item->queue_idx].done_upto) {
      atomic_store_explicit((_Atomic uint64_t *)&c->q[item->queue_idx].done_upto,
                            item->guest_commit, memory_order_release);
   }
   pthread_mutex_unlock(&c->compl_lock);

   if (!gone) {
      const bool log_first = vk->compile_stats.start_ns && confirmed &&
         (!vk->logged_submit || (item->has_commands && !vk->logged_commands));
      const uint64_t now = log_first ? kh_now_ns() : 0;
      atomic_fetch_add(&c->host->st.completed, 1);
      kh_maybe_irq(c, KOSM_WAIT_QUEUE | KOSM_WAIT_EVENT);
      if (kick_reap &&
          atomic_load_explicit(&c->has_graves, memory_order_acquire) &&
          kh_helper_sleeping(c->host))
         kosm_host_kick(c->host);

      /* A sync-only submit can precede the first command buffer. Neither
       * timeline retirement nor a published fence implies a visible frame. */
      if (log_first) {
         kh_log(c->host, KOSM_HOST_LOG_INFO,
                "ctx %u (pid %u): vk-split compile %s elapsed_us=%llu queue=%u "
                "commit=%llu commands=%u",
                c->index, c->pid, vk->logged_submit ? "first_commands" : "first_submit",
                (now - vk->compile_stats.start_ns) / 1000ull, item->queue_idx,
                (unsigned long long)item->guest_commit, (unsigned)item->has_commands);
         vk->logged_submit = true;
         vk->logged_commands = item->has_commands;
      }
   }
   free(item);
}

static void *
kvk_complete_main(void *arg)
{
   struct kh_vk_ctx *vk = arg;
   pthread_setname_np("kvk-complete");
   pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

   for (;;) {
      pthread_mutex_lock(&vk->complete_lock);
      while (!vk->complete_head && !vk->complete_stop)
         pthread_cond_wait(&vk->complete_cond, &vk->complete_lock);
      struct kvk_pending_submit *head = vk->complete_head;
      if (!head) {
         pthread_mutex_unlock(&vk->complete_lock);
         break;
      }
      struct kvk_host_queue *hq = head->hq;
      struct kvk_host_dev *hdev = hq ? hq->hdev : NULL;
      uint64_t target_seq = head->internal_seq;
      bool failed = head->failed;
      bool stopping = vk->complete_stop;
      pthread_mutex_unlock(&vk->complete_lock);

      void *pool = kh_x_pool_push();
      uint64_t done_seq = 0;
      bool timeline_read = false;
      if (!failed && hdev && hdev->dev && hq->timeline_sem) {
         VkSemaphoreWaitInfo wi = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            .semaphoreCount = 1,
            .pSemaphores = &hq->timeline_sem,
            .pValues = &target_seq,
         };
         hdev->fn.WaitSemaphores(hdev->dev, &wi, 50000000ull);
         timeline_read =
            hdev->fn.GetSemaphoreCounterValue(hdev->dev, hq->timeline_sem, &done_seq) == VK_SUCCESS;
         if (done_seq > atomic_load_explicit(&hq->completed_seq, memory_order_relaxed))
            atomic_store_explicit(&hq->completed_seq, done_seq, memory_order_release);
      }

      /* Pop all completed items (matching hq with internal_seq <= done_seq, or failed). */
      struct kvk_pending_submit *retired = NULL, **rtail = &retired;
      pthread_mutex_lock(&vk->complete_lock);
      struct kvk_pending_submit **pp = &vk->complete_head;
      struct kvk_pending_submit *prev = NULL;
      while (*pp) {
         struct kvk_pending_submit *it = *pp;
         bool ready = it->failed || stopping || (it->hq == hq && it->internal_seq <= done_seq);
         if (!ready) {
            prev = it;
            pp = &it->next;
            continue;
         }
         *pp = it->next;
         if (!*pp)
            vk->complete_tail = prev;
         it->next = NULL;
         *rtail = it;
         rtail = &it->next;
      }
      if (retired)
         pthread_cond_broadcast(&vk->complete_drain_cond);
      pthread_mutex_unlock(&vk->complete_lock);

      while (retired) {
         struct kvk_pending_submit *it = retired;
         retired = it->next;
         /* Failed and forced retirements are not GPU completions. */
         kvk_retire_submit(vk, it, timeline_read && !stopping && !it->failed);
      }
      kh_x_pool_drain(&pool);
   }
   return NULL;
}

static void
kvk_publish_tail(struct kh_vk_ctx *vk)
{
   struct kh_ctx *c = vk->ctx;
   bool moved = false;
   bool gone = false;
   bool has_graves = false;
   pthread_mutex_lock(&c->compl_lock);
   gone = atomic_load_explicit(&c->gone, memory_order_relaxed);
   if (!gone) {
      atomic_store_explicit((_Atomic uint64_t *)&c->hdr->ring_tail, vk->tail,
                            memory_order_release);
      c->decoded_tail = vk->tail;
      c->encoded_pos[0] = vk->tail;
      moved = kh_update_consumed_locked(c);
      has_graves = atomic_load_explicit(&c->has_graves, memory_order_relaxed);
      if (has_graves)
         atomic_fetch_add_explicit(&c->reap_seq, 1, memory_order_release);
   }
   pthread_mutex_unlock(&c->compl_lock);
   if (!gone) {
      if (moved)
         kh_maybe_irq(c, KOSM_WAIT_CONSUMED);
      if (has_graves && kh_helper_sleeping(c->host))
         kosm_host_kick(c->host);
   }
}

static bool
kvk_ring_next_is_submit(const uint8_t *ring, uint32_t ring_size,
                        uint64_t next_pos, uint64_t head, uint32_t q_idx)
{
   const uint32_t mask = ring_size - 1u;
   for (int hops = 0; hops < 2 && next_pos < head && head - next_pos >= 4u; hops++) {
      uint32_t idx = (uint32_t)(next_pos & mask);
      uint32_t hdr = *(volatile uint32_t *)(ring + idx);
      uint32_t op = kosm_hdr_op(hdr);
      uint32_t words = kosm_hdr_words(hdr);
      if (op == KOSM_OP_PAD && words == 0u && kosm_hdr_arg(hdr) == 0u) {
         next_pos += ring_size - idx;
         continue;
      }
      uint32_t next_len = words * 4u;
      return op == KOSM_OP_VK_SUBMIT &&
             words >= KOSM_WORDS(struct kosm_vk_submit) &&
             kosm_hdr_arg(hdr) == q_idx &&
             next_len <= ring_size - idx &&
             next_len <= head - next_pos;
   }
   return false;
}

static void *
kvk_decode_main(void *arg)
{
   struct kh_vk_ctx *vk = arg;
   struct kh_ctx *c = vk->ctx;
   struct kosm_host *h = c->host;
   uint8_t *ring = c->block + c->ring_offset;
   uint32_t rec[1024];

   pthread_setname_np("kvk-decode");
   pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);

   bool had_work = false;
   for (;;) {
      if (atomic_load_explicit(&vk->stop, memory_order_acquire) ||
          atomic_load_explicit(&c->refused, memory_order_acquire) ||
          atomic_load_explicit(&h->stop, memory_order_acquire))
         break;

      uint64_t wseq = atomic_load_explicit(&vk->wake_seq, memory_order_acquire);
      uint64_t head = atomic_load_explicit((_Atomic uint64_t *)&c->hdr->ring_head,
                                           memory_order_acquire);
      if (head == vk->tail) {
         if (vk->open_queue_count > 0) {
            if (!kvk_has_flush_wanted(vk) && vk->coalesce_spin_ns > 0) {
               uint64_t spin_end = kh_now_ns() + vk->coalesce_spin_ns;
               for (uint32_t iter = 0;; iter++) {
                  head = atomic_load_explicit((_Atomic uint64_t *)&c->hdr->ring_head,
                                              memory_order_acquire);
                  if (head != vk->tail || kvk_has_flush_wanted(vk) ||
                      atomic_load_explicit(&vk->stop, memory_order_acquire) ||
                      atomic_load_explicit(&c->refused, memory_order_acquire) ||
                      atomic_load_explicit(&h->stop, memory_order_acquire))
                     break;
                  if ((iter & 63u) == 63u && kh_now_ns() >= spin_end)
                     break;
                  __asm__ __volatile__("yield");
               }
            }
            head = atomic_load_explicit((_Atomic uint64_t *)&c->hdr->ring_head,
                                        memory_order_acquire);
            if (head == vk->tail || kvk_has_flush_wanted(vk)) {
               void *fpool = kh_x_pool_push();
               kvk_flush_all_coalesced(vk);
               kh_x_pool_drain(&fpool);
            }
            if (head == vk->tail) {
               /* Already waited coalesce_spin_ns with no new records; avoid
                * spinning idle_spin_ns right after on the next iteration. */
               had_work = false;
               continue;
            }
         } else {
            /* Ensure ring_tail is visible to kosm-ring before we mark vk_sleeping. */
            if (atomic_load_explicit((_Atomic uint64_t *)&c->hdr->ring_tail,
                                     memory_order_relaxed) != vk->tail)
               kvk_publish_tail(vk);

            /* Brief adaptive intra-frame spin only right after active work so
             * back-to-back guest publishes skip doorbell VMEXITs without burning
             * P-core time on idle/spurious wakeups or tight mach_absolute_time loops. */
            if (had_work && vk->idle_spin_ns > 0) {
               had_work = false;
               uint64_t idle_spin_end = kh_now_ns() + vk->idle_spin_ns;
               for (uint32_t iter = 0;; iter++) {
                  head = atomic_load_explicit((_Atomic uint64_t *)&c->hdr->ring_head,
                                              memory_order_acquire);
                  if (head != vk->tail ||
                      atomic_load_explicit(&vk->stop, memory_order_acquire) ||
                      atomic_load_explicit(&c->refused, memory_order_acquire) ||
                      atomic_load_explicit(&h->stop, memory_order_acquire))
                     break;
                  if ((iter & 63u) == 63u && kh_now_ns() >= idle_spin_end)
                     break;
                  __asm__ __volatile__("yield");
               }
               if (head != vk->tail)
                  continue;
            }

            pthread_mutex_lock(&vk->decode_lock);
            atomic_store_explicit((_Atomic uint32_t *)&c->hdr->vk_sleeping, 1u,
                                  memory_order_release);
            atomic_thread_fence(memory_order_seq_cst);
            while (atomic_load_explicit(&vk->wake_seq, memory_order_acquire) == wseq &&
                   atomic_load_explicit((_Atomic uint64_t *)&c->hdr->ring_head,
                                        memory_order_acquire) == vk->tail &&
                   !atomic_load_explicit(&vk->stop, memory_order_acquire) &&
                   !atomic_load_explicit(&c->refused, memory_order_acquire) &&
                   !atomic_load_explicit(&h->stop, memory_order_acquire))
               pthread_cond_wait(&vk->decode_cond, &vk->decode_lock);
            atomic_store_explicit((_Atomic uint32_t *)&c->hdr->vk_sleeping, 0u,
                                  memory_order_release);
            pthread_mutex_unlock(&vk->decode_lock);
            continue;
         }
      }

      if (head < vk->tail || head - vk->tail > c->ring_size) {
         kh_refuse_text(c, KOSM_ERR_RING, vk->tail, 0, "", "vk head behind tail or past ring");
         break;
      }

      void *pool = kh_x_pool_push();
      uint32_t processed = 0;

      while (vk->tail < head &&
             !atomic_load_explicit(&vk->stop, memory_order_acquire) &&
             !atomic_load_explicit(&c->refused, memory_order_acquire)) {
         uint32_t idx = (uint32_t)(vk->tail & (c->ring_size - 1u));
         uint32_t hdr = *(volatile uint32_t *)(ring + idx);
         uint32_t op = kosm_hdr_op(hdr);
         uint32_t words = kosm_hdr_words(hdr);
         uint32_t arg = kosm_hdr_arg(hdr);

         if (op == KOSM_OP_PAD && words == 0) {
            if (arg) {
               kh_refuse_text(c, KOSM_ERR_OP, vk->tail, op, "", "vk PAD0 with arg");
               break;
            }
            vk->tail += c->ring_size - idx;
            continue;
         }

         uint32_t len = words * 4u;
         if (words == 0 || words > 1024u || len > c->ring_size - idx || len > head - vk->tail) {
            kh_refuse_text(c, KOSM_ERR_RING, vk->tail, op, "", "vk record length broken");
            break;
         }
         memcpy(rec, ring + idx, len);
         if (rec[0] != hdr) {
            kh_refuse_text(c, KOSM_ERR_RING, vk->tail, op, "", "vk record header changed");
            break;
         }

         uint32_t err = KOSM_ERR_NONE;
         bool did_sync = false;

         switch (op) {
         case KOSM_OP_PAD:
            break;

         case KOSM_OP_VK_CALL: {
            if (words < KOSM_WORDS(struct kosm_vk_call) ||
                (arg & ~KVK_CALL_FLAG_SYNC) != 0u) {
               err = KOSM_ERR_OP;
               break;
            }
            struct kosm_vk_call call;
            memcpy(&call, rec, sizeof(call));
            did_sync = (arg & KVK_CALL_FLAG_SYNC) != 0;
            if (did_sync && call.sync_slot >= c->values_count) {
               err = KOSM_ERR_RANGE;
               break;
            }
            err = kvk_handle_call_or_blob(vk, (const uint8_t *)rec + sizeof(call),
                                          len - (uint32_t)sizeof(call),
                                          did_sync, call.sync_slot, call.sync_serial,
                                          call.reply_offset, call.reply_capacity);
            break;
         }

         case KOSM_OP_VK_BLOB: {
            if (words != KOSM_WORDS(struct kosm_vk_blob) ||
                (arg & ~KVK_CALL_FLAG_SYNC) != 0u) {
               err = KOSM_ERR_OP;
               break;
            }
            struct kosm_vk_blob blob;
            memcpy(&blob, rec, sizeof(blob));
            did_sync = (arg & KVK_CALL_FLAG_SYNC) != 0;
            if (did_sync && blob.sync_slot >= c->values_count) {
               err = KOSM_ERR_RANGE;
               break;
            }
            struct kh_region *br = kvk_region_pin(c, blob.data.region);
            if (!br || !br->ptr || (blob.data.offset & 3u) ||
                (blob.data_bytes & 3u) ||
                (uint64_t)blob.data.offset > br->size ||
                (uint64_t)blob.data_bytes > br->size - blob.data.offset) {
               if (br)
                  kh_vk_region_unpin(br);
               err = KOSM_ERR_REGION;
               break;
            }
            /* Copy blob data once out of guest memory before decoding,
             * reusing vk->blob_scratch for normal <= 256 KiB descriptor batches. */
            uint8_t *copy = NULL;
            bool free_copy = false;
            uint32_t need_bytes = blob.data_bytes ? blob.data_bytes : 1u;
            if (need_bytes <= 262144u) {
               if (need_bytes > vk->blob_scratch_cap) {
                  uint32_t ncap = vk->blob_scratch_cap ? vk->blob_scratch_cap : 16384u;
                  while (ncap < need_bytes)
                     ncap *= 2u;
                  uint8_t *nb = realloc(vk->blob_scratch, ncap);
                  if (!nb) {
                     kh_vk_region_unpin(br);
                     err = KOSM_ERR_NO_MEMORY;
                     break;
                  }
                  vk->blob_scratch = nb;
                  vk->blob_scratch_cap = ncap;
               }
               copy = vk->blob_scratch;
            } else {
               copy = malloc(need_bytes);
               if (!copy) {
                  kh_vk_region_unpin(br);
                  err = KOSM_ERR_NO_MEMORY;
                  break;
               }
               free_copy = true;
            }
            if (blob.data_bytes)
               memcpy(copy, br->ptr + blob.data.offset, blob.data_bytes);
            kh_vk_region_unpin(br);
            err = kvk_handle_call_or_blob(vk, copy, blob.data_bytes,
                                          did_sync, blob.sync_slot, blob.sync_serial,
                                          blob.reply_offset, blob.reply_capacity);
            if (free_copy)
               free(copy);
            break;
         }

         case KOSM_OP_VK_MEM_IMPORT: {
            if (words != KOSM_WORDS(struct kosm_vk_mem_import) || arg != 0u) {
               err = KOSM_ERR_OP;
               break;
            }
            struct kosm_vk_mem_import imp;
            memcpy(&imp, rec, sizeof(imp));
            err = kvk_handle_mem_import(vk, &imp);
            break;
         }

         case KOSM_OP_VK_MEM_RELEASE: {
            if (words != KOSM_WORDS(struct kosm_vk_mem_release) || arg != 0u) {
               err = KOSM_ERR_OP;
               break;
            }
            struct kosm_vk_mem_release rel;
            memcpy(&rel, rec, sizeof(rel));
            err = kvk_handle_mem_release(vk, &rel);
            break;
         }

         case KOSM_OP_VK_SUBMIT: {
            bool next_sub = kvk_ring_next_is_submit(ring, c->ring_size,
                                                    vk->tail + len, head, arg);
            err = kvk_handle_submit(vk, rec, words, next_sub);
            break;
         }

         case KOSM_OP_VK_WAIT_GATE: {
            if (words != KOSM_WORDS(struct kosm_vk_wait_gate)) {
               err = KOSM_ERR_OP;
               break;
            }
            struct kosm_vk_wait_gate wg;
            memcpy(&wg, rec, sizeof(wg));
            err = kvk_handle_wait_gate(vk, &wg);
            break;
         }

         default:
            err = KOSM_ERR_OP;
            break;
         }

         if (err) {
            kh_refuse_text(c, err, vk->tail, op, "vk-split record", "decode error");
            break;
         }

         vk->tail += len;
         processed++;

         /* Publish tail promptly on sync ops or every 64 records for ring room. */
         if (did_sync || (processed & 63u) == 0)
            kvk_publish_tail(vk);
      }

      kh_x_pool_drain(&pool);
      if (processed) {
         had_work = true;
         atomic_fetch_add(&h->st.records, processed);
         kvk_publish_tail(vk);
      }
   }

   if (vk->open_queue_count > 0) {
      void *fpool = kh_x_pool_push();
      kvk_flush_all_coalesced(vk);
      kh_x_pool_drain(&fpool);
   }

   return NULL;
}

/* ------------------------------------------------------------------------
 * Context entrypoints called by kosm_host_ring.c & kosm_host_decode.c
 * ------------------------------------------------------------------------ */

static void
kvk_fill_init_reply(struct kosm_host *h, uint8_t *dst, uint32_t cap,
                    uint32_t *written_out, VkResult *res_out)
{
   struct kh_vk_host *vhost = h->vk;
   if (cap < sizeof(struct kvk_reply_hdr)) {
      *written_out = 0;
      *res_out = VK_ERROR_OUT_OF_HOST_MEMORY;
      return;
   }

   uint32_t limits_off = kvk_align8((uint32_t)sizeof(struct kvk_init_reply));
   uint32_t limits_bytes = (uint32_t)sizeof(VkPhysicalDeviceLimits);
   uint32_t features_off = kvk_align8(limits_off + limits_bytes);
   uint32_t features_bytes = (uint32_t)sizeof(VkPhysicalDeviceFeatures);
   uint32_t sparse_off = kvk_align8(features_off + features_bytes);
   uint32_t sparse_bytes = (uint32_t)sizeof(VkPhysicalDeviceSparseProperties);
   uint32_t fmt_off = kvk_align8(sparse_off + sparse_bytes);
   uint32_t fmt_count = KVK_FORMAT_PROPS_COUNT;
   uint32_t fmt_bytes = fmt_count * (uint32_t)sizeof(struct kvk_format_props);
   uint32_t ext_fmt_off = kvk_align8(fmt_off + fmt_bytes);
   uint32_t ext_fmt_count = vhost->ext_fmt_props_count;
   uint32_t ext_fmt_bytes = ext_fmt_count * (uint32_t)sizeof(struct kvk_ext_format_props);
   uint32_t ext_off = kvk_align8(ext_fmt_off + ext_fmt_bytes);

   if (ext_off > cap) {
      struct kvk_reply_hdr rh = {
         .vk_result = (int32_t)VK_ERROR_OUT_OF_HOST_MEMORY,
         .payload_bytes = 0,
      };
      memcpy(dst, &rh, sizeof(rh));
      *written_out = sizeof(rh);
      *res_out = VK_ERROR_OUT_OF_HOST_MEMORY;
      return;
   }

   uint32_t max_exts = (cap - ext_off) / (uint32_t)sizeof(struct kvk_ext_prop);
   uint32_t ext_count = vhost->ext_count < max_exts ? vhost->ext_count : max_exts;
   uint32_t total = ext_off + ext_count * (uint32_t)sizeof(struct kvk_ext_prop);

   memset(dst, 0, total);
   struct kvk_init_reply rep = {0};
   rep.hdr.vk_result = (int32_t)VK_SUCCESS;
   rep.hdr.payload_bytes = total - (uint32_t)sizeof(struct kvk_reply_hdr);
   rep.protocol_version = KVK_PROTOCOL_VERSION;
   rep.api_version = vhost->props.apiVersion;
   rep.driver_version = vhost->props.driverVersion;
   rep.vendor_id = vhost->props.vendorID;
   rep.device_id = vhost->props.deviceID;
   rep.device_type = (uint32_t)vhost->props.deviceType;
   memcpy(rep.device_name, vhost->props.deviceName, sizeof(rep.device_name));
   memcpy(rep.pipeline_cache_uuid, vhost->props.pipelineCacheUUID,
          sizeof(rep.pipeline_cache_uuid));

   rep.queue_family_count = vhost->qf_count;
   rep.queue_flags = vhost->qf_props[0].queueFlags;
   rep.queue_count = vhost->qf_props[0].queueCount;
   rep.timestamp_valid_bits = vhost->qf_props[0].timestampValidBits;
   rep.min_image_transfer_granularity[0] = vhost->qf_props[0].minImageTransferGranularity.width;
   rep.min_image_transfer_granularity[1] = vhost->qf_props[0].minImageTransferGranularity.height;
   rep.min_image_transfer_granularity[2] = vhost->qf_props[0].minImageTransferGranularity.depth;
   rep.buffer_align = h->dp->caps.buffer_align ? h->dp->caps.buffer_align : 256u;

   uint64_t dl_size = h->dp->caps.recommended_working_set;
   if (vhost->device_local_mem_type < vhost->mem_props.memoryTypeCount) {
      uint32_t hi = vhost->mem_props.memoryTypes[vhost->device_local_mem_type].heapIndex;
      if (hi < vhost->mem_props.memoryHeapCount && vhost->mem_props.memoryHeaps[hi].size)
         dl_size = vhost->mem_props.memoryHeaps[hi].size;
   }
   uint64_t hv_size = h->dp->caps.recommended_working_set ? h->dp->caps.recommended_working_set : dl_size;
   rep.device_local_heap_size = kosm_u64_make(dl_size);
   rep.host_visible_heap_size = kosm_u64_make(hv_size);

   rep.limits_offset = limits_off;
   rep.limits_bytes = limits_bytes;
   rep.features_offset = features_off;
   rep.features_bytes = features_bytes;
   rep.sparse_props_offset = sparse_off;
   rep.sparse_props_bytes = sparse_bytes;
   rep.format_props_offset = fmt_off;
   rep.format_props_count = fmt_count;
   rep.extensions_offset = ext_off;
   rep.extensions_count = ext_count;
   rep.max_multi_draw_count = vhost->max_multi_draw_count;
   rep.ext_feature_bits = vhost->ext_feature_bits;
   rep.ext_feature_bits2 = vhost->ext_feature_bits2;
   rep.max_xfb_streams = vhost->max_xfb_streams;
   rep.max_xfb_buffers = vhost->max_xfb_buffers;
   rep.max_push_descriptors = vhost->max_push_descriptors;
   rep.ext_feature_bits3 = vhost->ext_feature_bits3;
   rep.wsi_linear_align_B = vhost->wsi_linear_align_B ? vhost->wsi_linear_align_B : 16u;
   rep.ext_format_props_offset = ext_fmt_off;
   rep.ext_format_props_count = ext_fmt_count;
   rep.max_buffer_size = kosm_u64_make(vhost->max_buffer_size);
   rep.max_custom_border_samplers = vhost->max_custom_border_samplers;

   memcpy(dst, &rep, sizeof(rep));
   memcpy(dst + limits_off, &vhost->props.limits, limits_bytes);
   memcpy(dst + features_off, &vhost->features, features_bytes);
   memcpy(dst + sparse_off, &vhost->props.sparseProperties, sparse_bytes);
   memcpy(dst + fmt_off, vhost->fmt_props, fmt_bytes);
   if (ext_fmt_count)
      memcpy(dst + ext_fmt_off, vhost->ext_fmt_props, ext_fmt_bytes);
   if (ext_count)
      memcpy(dst + ext_off, vhost->exts, ext_count * sizeof(struct kvk_ext_prop));

   *written_out = total;
   *res_out = VK_SUCCESS;
}

uint32_t
kh_vk_ctx_init(struct kosm_host *h, struct kh_ctx *c,
               const uint32_t *rec, uint32_t words, uint64_t pos)
{
   if (!h || !h->vk)
      return KOSM_ERR_OP;
   if (pos != 0 || atomic_load_explicit(&c->is_vk_split, memory_order_relaxed))
      return KOSM_ERR_OP;
   if (words != KOSM_WORDS(struct kosm_vk_init) || kosm_hdr_arg(rec[0]) != 0)
      return KOSM_ERR_OP;

   struct kosm_vk_init init;
   memcpy(&init, rec, sizeof(init));
   if (init.vk_proto_version != KVK_PROTOCOL_VERSION || init.flags != 0)
      return KOSM_ERR_OP;
   if (init.sync_slot >= c->values_count)
      return KOSM_ERR_RANGE;

   struct kh_region *rr = kh_region_get(c, init.reply_region);
   if (!rr)
      return KOSM_ERR_REGION; /* kosm-ring will kring_drain() and retry */
   if (!rr->ptr || (init.reply_offset & 15u) ||
       (uint64_t)init.reply_offset > rr->size ||
       (uint64_t)init.reply_capacity > rr->size - init.reply_offset)
      return KOSM_ERR_RANGE;

   struct kh_vk_ctx *vk = calloc(1, sizeof(*vk));
   if (!vk)
      return KOSM_ERR_NO_MEMORY;
   vk->ctx = c;
   vk->vhost = h->vk;
   kvk_compile_stats_init(vk);
   vk->reply_region_id = init.reply_region;
   vk->tail = pos + (uint64_t)words * 4ull;
   {
      const char *copt = getenv("KOSM_VK_COALESCE_SUBMIT");
      const char *mopt = getenv("KOSM_VK_COALESCE_MAX");
      const char *gopt = getenv("GUESTHOUSE_KOSM_COALESCE");
      if (copt && strcmp(copt, "0") == 0) {
         vk->coalesce_enabled = false;
         vk->coalesce_adaptive = false;
         vk->coalesce_max = 1u;
      } else if (gopt && *gopt && strcmp(gopt, "auto") != 0) {
         long gv = strtol(gopt, NULL, 10);
         if (gv < 1) gv = 1;
         if (gv > (long)KH_COALESCE_MAX_COMMITS) gv = (long)KH_COALESCE_MAX_COMMITS;
         vk->coalesce_adaptive = false;
         vk->coalesce_enabled = gv > 1;
         vk->coalesce_max = (uint32_t)gv;
      } else if (mopt && *mopt) {
         long mv = strtol(mopt, NULL, 10);
         if (mv < 1) mv = 1;
         if (mv > 64) mv = 64;
         vk->coalesce_adaptive = false;
         vk->coalesce_enabled = mv > 1;
         vk->coalesce_max = (uint32_t)mv;
      } else {
         vk->coalesce_enabled = true;
         vk->coalesce_adaptive = true;
         vk->coalesce_max = 8u;
      }
      const char *ispin = getenv("KOSM_VK_IDLE_SPIN_US");
      long iv = (ispin && *ispin) ? strtol(ispin, NULL, 10) : 8;
      if (iv < 0) iv = 0;
      if (iv > 100) iv = 100;
      vk->idle_spin_ns = (uint64_t)iv * 1000ull;
      const char *cspin = getenv("KOSM_VK_COALESCE_SPIN_US");
      long cv = (cspin && *cspin) ? strtol(cspin, NULL, 10) : 15;
      if (cv < 0) cv = 0;
      if (cv > 100) cv = 100;
      vk->coalesce_spin_ns = (uint64_t)cv * 1000ull;
   }

   pthread_mutex_init(&vk->decode_lock, NULL);
   pthread_cond_init(&vk->decode_cond, NULL);
   pthread_cond_init(&vk->handed_cond, NULL);
   pthread_mutex_init(&vk->compile_lock, NULL);
   pthread_cond_init(&vk->compile_cond, NULL);
   pthread_mutex_init(&vk->complete_lock, NULL);
   pthread_cond_init(&vk->complete_cond, NULL);
   pthread_cond_init(&vk->complete_drain_cond, NULL);

   /* Populate kvk_init_reply in reply_region */
   uint32_t written = 0;
   VkResult res = VK_SUCCESS;
   kvk_fill_init_reply(h, rr->ptr + init.reply_offset, init.reply_capacity, &written, &res);

   /* Publish initial tail/consumed BEFORE spawning kvk-decode and completing sync */
   c->tail = vk->tail;
   atomic_store_explicit((_Atomic uint64_t *)&c->hdr->ring_tail, vk->tail, memory_order_release);
   pthread_mutex_lock(&c->compl_lock);
   c->decoded_tail = vk->tail;
   c->encoded_pos[0] = vk->tail;
   kh_update_consumed_locked(c);
   pthread_mutex_unlock(&c->compl_lock);

   c->vk = vk;
   c->vk_woken_head = c->head_seen;
   atomic_store_explicit(&c->is_vk_split, true, memory_order_release);

   /* Start kvk-complete and kvk-decode threads */
   pthread_attr_t attr;
   pthread_attr_init(&attr);
   pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0);
   if (pthread_create(&vk->complete_thread, &attr, kvk_complete_main, vk) != 0) {
      pthread_attr_destroy(&attr);
      c->vk = NULL;
      atomic_store_explicit(&c->is_vk_split, false, memory_order_release);
      pthread_cond_destroy(&vk->complete_drain_cond);
      pthread_cond_destroy(&vk->complete_cond);
      pthread_mutex_destroy(&vk->complete_lock);
      pthread_cond_destroy(&vk->compile_cond);
      pthread_mutex_destroy(&vk->compile_lock);
      pthread_cond_destroy(&vk->handed_cond);
      pthread_cond_destroy(&vk->decode_cond);
      pthread_mutex_destroy(&vk->decode_lock);
      free(vk);
      return KOSM_ERR_NO_MEMORY;
   }
   vk->complete_started = true;

   if (pthread_create(&vk->decode_thread, &attr, kvk_decode_main, vk) != 0) {
      pthread_attr_destroy(&attr);
      pthread_mutex_lock(&vk->complete_lock);
      vk->complete_stop = true;
      pthread_cond_signal(&vk->complete_cond);
      pthread_mutex_unlock(&vk->complete_lock);
      pthread_join(vk->complete_thread, NULL);
      c->vk = NULL;
      atomic_store_explicit(&c->is_vk_split, false, memory_order_release);
      pthread_cond_destroy(&vk->complete_drain_cond);
      pthread_cond_destroy(&vk->complete_cond);
      pthread_mutex_destroy(&vk->complete_lock);
      pthread_cond_destroy(&vk->compile_cond);
      pthread_mutex_destroy(&vk->compile_lock);
      pthread_cond_destroy(&vk->handed_cond);
      pthread_cond_destroy(&vk->decode_cond);
      pthread_mutex_destroy(&vk->decode_lock);
      free(vk);
      return KOSM_ERR_NO_MEMORY;
   }
   vk->decode_started = true;
   pthread_attr_destroy(&attr);

   kvk_complete_sync(c, init.sync_slot, init.sync_serial, written, res);
   kh_log(h, KOSM_HOST_LOG_INFO, "ctx %u (pid %u): vk-split activated", c->index, c->pid);
   return KOSM_ERR_NONE;
}

void
kh_vk_ctx_wake(struct kh_ctx *c)
{
   if (!c || !atomic_load_explicit(&c->is_vk_split, memory_order_acquire))
      return;
   struct kh_vk_ctx *vk = c->vk;
   if (!vk)
      return;
   pthread_mutex_lock(&vk->decode_lock);
   atomic_store_explicit((_Atomic uint32_t *)&c->hdr->vk_sleeping, 0u, memory_order_release);
   atomic_fetch_add_explicit(&vk->wake_seq, 1, memory_order_release);
   pthread_cond_signal(&vk->decode_cond);
   if (atomic_load_explicit(&vk->handed_waiters, memory_order_relaxed) > 0u)
      pthread_cond_broadcast(&vk->handed_cond);
   pthread_mutex_unlock(&vk->decode_lock);
}

void
kh_vk_wait_handed(struct kh_ctx *c, uint32_t queue_idx,
                  uint64_t commit_no, uint32_t timeout_ms)
{
   if (!c || queue_idx >= c->queues || !atomic_load_explicit(&c->is_vk_split, memory_order_acquire))
      return;
   struct kh_vk_ctx *vk = c->vk;
   if (!vk)
      return;
   struct kh_queue *q = &c->q[queue_idx];
   if (atomic_load_explicit(&q->handed, memory_order_acquire) >= commit_no)
      return;

   /* If commit_no is buffered in an open coalesced CB, ask kvk-decode to flush immediately. */
   kvk_request_flush(c, queue_idx, commit_no);

   const uint64_t deadline = kh_now_ns() + (uint64_t)timeout_ms * 1000000ull;

   pthread_mutex_lock(&vk->decode_lock);
   atomic_fetch_add_explicit(&vk->handed_waiters, 1, memory_order_seq_cst);
   atomic_thread_fence(memory_order_seq_cst);
   while (atomic_load_explicit(&q->handed, memory_order_acquire) < commit_no &&
          !atomic_load_explicit(&c->refused, memory_order_acquire) &&
          !atomic_load_explicit(&vk->stop, memory_order_acquire) &&
          !atomic_load_explicit(&c->host->stop, memory_order_acquire)) {
      uint64_t now = kh_now_ns();
      if (now >= deadline)
         break;
      uint64_t rem_ns = deadline - now;
      struct timespec rem = {
         .tv_sec = (time_t)(rem_ns / 1000000000ull),
         .tv_nsec = (long)(rem_ns % 1000000000ull),
      };
      int rc = pthread_cond_timedwait_relative_np(&vk->handed_cond, &vk->decode_lock, &rem);
      if (rc == ETIMEDOUT)
         break;
   }
   atomic_fetch_sub_explicit(&vk->handed_waiters, 1, memory_order_relaxed);
   pthread_mutex_unlock(&vk->decode_lock);
}

void
kh_vk_ctx_destroy(struct kh_ctx *c)
{
   if (!c || !c->vk)
      return;
   struct kh_vk_ctx *vk = c->vk;

   /* 1. Stop and join kvk-decode */
   pthread_mutex_lock(&vk->decode_lock);
   atomic_store_explicit(&vk->stop, true, memory_order_release);
   pthread_cond_broadcast(&vk->decode_cond);
   pthread_cond_broadcast(&vk->handed_cond);
   pthread_mutex_unlock(&vk->decode_lock);
   if (vk->decode_started) {
      pthread_join(vk->decode_thread, NULL);
      vk->decode_started = false;
   }
   if (vk->guest_submits > 0 || vk->sync_calls > 0) {
      uint32_t top_op = 0;
      uint64_t top_cnt = 0;
      for (uint32_t op = 0; op < 256u; op++) {
         if (vk->sync_op_counts[op] > top_cnt) {
            top_cnt = vk->sync_op_counts[op];
            top_op = op;
         }
      }
      kh_log(c->host, KOSM_HOST_LOG_INFO,
             "ctx %u (pid %u): vk-split stats: submits=%llu/%llu coalesced=%llu sync_calls=%llu (top_op=%u:%llu)",
             c->index, c->pid,
             (unsigned long long)vk->guest_submits,
             (unsigned long long)vk->native_submits,
             (unsigned long long)vk->coalesced_submits,
             (unsigned long long)vk->sync_calls,
             top_op, (unsigned long long)top_cnt);
   }

   /* 1b. Wait for any in-flight pipeline compile jobs for this context */
   kvk_wait_pending_compiles(vk);

   /* 2. Wait idle on all live host VkDevices so GPU submits finish */
   for (uint32_t p = 0; p < KVK_OBJ_PAGES; p++) {
      struct kvk_host_obj *page = vk->pages[p];
      if (!page)
         continue;
      for (uint32_t i = 0; i < KVK_OBJ_PAGE_SIZE; i++) {
         if (page[i].kind == KVK_OBJ_DEVICE && page[i].extra) {
            struct kvk_host_dev *hdev = page[i].extra;
            if (hdev->dev && hdev->fn.DeviceWaitIdle)
               hdev->fn.DeviceWaitIdle(hdev->dev);
         }
      }
   }

   /* 2b. Unblock and release any show_event not already cleared by ctx_finish() */
   for (uint32_t qi = 0; qi < c->queues; qi++) {
      struct kh_queue *kq = &c->q[qi];
      pthread_mutex_lock(&kq->lock);
      if (kq->show_event) {
         uint64_t target = atomic_load_explicit(&kq->handed, memory_order_acquire);
         uint64_t wmax = atomic_load_explicit(&kq->show_wait_max, memory_order_acquire);
         if (wmax > target)
            target = wmax;
         if (target > kq->show_cpu_signaled) {
            kh_x_signal_event_cpu(kq->show_event, target);
            kq->show_cpu_signaled = target;
         }
         mtl_release(kq->show_event);
         kq->show_event = NULL;
      }
      pthread_mutex_unlock(&kq->lock);
   }

   /* 3. Stop and join kvk-complete */
   pthread_mutex_lock(&vk->complete_lock);
   vk->complete_stop = true;
   pthread_cond_broadcast(&vk->complete_cond);
   pthread_cond_broadcast(&vk->complete_drain_cond);
   pthread_mutex_unlock(&vk->complete_lock);
   if (vk->complete_started) {
      pthread_join(vk->complete_thread, NULL);
      vk->complete_started = false;
   }
   while (vk->complete_head) {
      struct kvk_pending_submit *it = vk->complete_head;
      vk->complete_head = it->next;
      for (uint32_t qi = 0; qi < it->query_count; qi++)
         kvk_qp_release(it->queries[qi].hqp);
      free(it);
   }
   vk->complete_tail = NULL;
   if (vk->compile_stats.start_ns)
      kvk_compile_report(c, &vk->compile_stats, "summary", kh_now_ns());
   free(vk->blob_scratch);
   vk->blob_scratch = NULL;
   vk->blob_scratch_cap = 0;

   /* 4. Destroy all remaining devices and their child objects in reverse order */
   for (uint32_t p = 0; p < KVK_OBJ_PAGES; p++) {
      struct kvk_host_obj *page = vk->pages[p];
      if (!page)
         continue;
      for (uint32_t i = 0; i < KVK_OBJ_PAGE_SIZE; i++) {
         if (page[i].kind == KVK_OBJ_DEVICE) {
            uint32_t dev_id = (p << KVK_OBJ_PAGE_BITS) | i;
            kvk_destroy_device_and_children(vk, dev_id, false);
         }
      }
   }

   /* 5. Free object table pages and synchronization primitives */
   for (uint32_t p = 0; p < KVK_OBJ_PAGES; p++) {
      free(vk->pages[p]);
      vk->pages[p] = NULL;
   }

   pthread_cond_destroy(&vk->complete_drain_cond);
   pthread_cond_destroy(&vk->complete_cond);
   pthread_mutex_destroy(&vk->complete_lock);
   pthread_cond_destroy(&vk->compile_cond);
   pthread_mutex_destroy(&vk->compile_lock);
   pthread_cond_destroy(&vk->handed_cond);
   pthread_cond_destroy(&vk->decode_cond);
   pthread_mutex_destroy(&vk->decode_lock);

   if (vk->coalesced_submits > 0) {
      kh_log(c->host, KOSM_HOST_LOG_INFO,
             "ctx %u: vk-split submit coalescing: %llu guest -> %llu native (%llu coalesced)",
             c->index,
             (unsigned long long)vk->guest_submits,
             (unsigned long long)vk->native_submits,
             (unsigned long long)vk->coalesced_submits);
   }

   c->vk = NULL;
   free(vk);
}
