/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#include "ks_private.h"

#include <stdlib.h>
#include <string.h>

#include "vk_common_entrypoints.h"
#include "vk_extensions.h"
#include "wsi_common_entrypoints.h"

static const struct vk_instance_extension_table ks_instance_extensions = {
   .KHR_device_group_creation = true,
   .KHR_external_fence_capabilities = true,
   .KHR_external_memory_capabilities = true,
   .KHR_external_semaphore_capabilities = true,
   .KHR_get_physical_device_properties2 = true,
   .KHR_get_surface_capabilities2 = true,
   .KHR_surface = true,
   .KHR_surface_maintenance1 = true,
   .EXT_debug_report = true,
   .EXT_debug_utils = true,
   .EXT_headless_surface = true,
   .EXT_surface_maintenance1 = true,
   .EXT_swapchain_colorspace = true,
#ifdef VK_USE_PLATFORM_WAYLAND_KHR
   .KHR_wayland_surface = true,
#endif
#ifdef VK_USE_PLATFORM_XCB_KHR
   .KHR_xcb_surface = true,
#endif
#ifdef VK_USE_PLATFORM_XLIB_KHR
   .KHR_xlib_surface = true,
#endif
};

PUBLIC VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
vk_icdGetInstanceProcAddr(VkInstance instance, const char *pName)
{
   return ks_GetInstanceProcAddr(instance, pName);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL
ks_GetInstanceProcAddr(VkInstance _instance, const char *pName)
{
   KS_FROM_HANDLE(ks_instance, instance, _instance);
   return vk_instance_get_proc_addr(instance ? &instance->vk : NULL,
                                    &ks_instance_entrypoints, pName);
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_EnumerateInstanceVersion(uint32_t *pApiVersion)
{
   *pApiVersion = KS_API_VERSION;
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_EnumerateInstanceExtensionProperties(const char *pLayerName,
                                        uint32_t *pPropertyCount,
                                        VkExtensionProperties *pProperties)
{
   if (pLayerName)
      return vk_error(NULL, VK_ERROR_LAYER_NOT_PRESENT);

   return vk_enumerate_instance_extension_properties(&ks_instance_extensions,
                                                     pPropertyCount,
                                                     pProperties);
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_EnumerateInstanceLayerProperties(uint32_t *pPropertyCount,
                                    VkLayerProperties *pProperties)
{
   if (pProperties == NULL) {
      *pPropertyCount = 0;
      return VK_SUCCESS;
   }
   return vk_error(NULL, VK_ERROR_LAYER_NOT_PRESENT);
}

static void
ks_physical_device_destroy(struct vk_physical_device *vk_pdev)
{
   struct ks_physical_device *pdev =
      container_of(vk_pdev, struct ks_physical_device, vk);
   struct ks_instance *instance = pdev->instance;

   ks_wsi_finish(pdev);
   ks_ctx_close(&pdev->ctx);
   vk_physical_device_finish(&pdev->vk);
   vk_free(&instance->vk.alloc, pdev);
}

static void
ks_populate_supported_extensions(struct ks_physical_device *pdev,
                                 struct vk_device_extension_table *table,
                                 const struct kvk_ext_prop *exts,
                                 uint32_t count)
{
   memset(table, 0, sizeof(*table));
   memset(&pdev->host_extensions, 0, sizeof(pdev->host_extensions));

   for (uint32_t i = 0; i < count; i++) {
      const char *name = exts[i].name;
      for (int j = 0; j < VK_DEVICE_EXTENSION_COUNT; j++) {
         if (strcmp(name, vk_device_extensions[j].extensionName) == 0) {
            pdev->host_extensions.extensions[j] = true;
            break;
         }
      }
   }

   const struct vk_device_extension_table *h = &pdev->host_extensions;
   const uint32_t f1 = pdev->ext_feature_bits;
   const uint32_t f2 = pdev->ext_feature_bits2;
   const uint32_t f3 = pdev->ext_feature_bits3;

   /* Guest-implemented WSI, DMA-BUF, DRM, SYNC_FD, PrivateData & MemoryBudget */
   table->KHR_swapchain = true;
   table->KHR_swapchain_mutable_format = true;
   table->KHR_incremental_present = true;
   table->KHR_external_memory = true;
   table->KHR_external_memory_fd = true;
   table->EXT_external_memory_dma_buf = true;
   table->EXT_image_drm_format_modifier = true;
   table->KHR_external_semaphore = true;
   table->KHR_external_semaphore_fd = true;
   table->KHR_external_fence = true;
   table->KHR_external_fence_fd = true;
   table->EXT_physical_device_drm = true;
   table->EXT_queue_family_foreign = true;
   table->EXT_private_data = true;
   table->EXT_memory_budget = true;

   /* Vulkan 1.1 / 1.2 / 1.3 core & KHR extensions supported by host + wire */
   table->KHR_driver_properties = true;
   table->KHR_16bit_storage = h->KHR_16bit_storage;
   table->KHR_8bit_storage = h->KHR_8bit_storage;
   table->KHR_bind_memory2 = h->KHR_bind_memory2;
   table->KHR_buffer_device_address =
      h->KHR_buffer_device_address || (f1 & KVK_EXT_FEAT_BUFFER_DEV_ADDR);
   table->EXT_buffer_device_address = h->EXT_buffer_device_address;
   table->KHR_copy_commands2 = h->KHR_copy_commands2;
   table->KHR_create_renderpass2 = h->KHR_create_renderpass2;
   table->KHR_dedicated_allocation = h->KHR_dedicated_allocation;
   table->KHR_depth_stencil_resolve = h->KHR_depth_stencil_resolve;
   table->KHR_descriptor_update_template = h->KHR_descriptor_update_template;
   table->KHR_device_group = h->KHR_device_group;
   table->KHR_dynamic_rendering =
      h->KHR_dynamic_rendering || (f1 & KVK_EXT_FEAT_DYNAMIC_RENDERING);
   table->KHR_format_feature_flags2 = h->KHR_format_feature_flags2;
   table->KHR_get_memory_requirements2 = h->KHR_get_memory_requirements2;
   table->KHR_image_format_list = h->KHR_image_format_list;
   table->KHR_imageless_framebuffer = h->KHR_imageless_framebuffer;
   table->KHR_load_store_op_none = h->KHR_load_store_op_none;
   table->EXT_load_store_op_none = h->EXT_load_store_op_none;
   table->KHR_maintenance1 = h->KHR_maintenance1;
   table->KHR_maintenance2 = h->KHR_maintenance2;
   table->KHR_maintenance3 = h->KHR_maintenance3;
   table->KHR_maintenance4 = h->KHR_maintenance4;
   table->KHR_maintenance5 = h->KHR_maintenance5 && (f3 & KVK_EXT_FEAT3_MAINTENANCE5);
   table->KHR_map_memory2 = h->KHR_map_memory2;
   table->KHR_multiview = h->KHR_multiview;
   table->KHR_relaxed_block_layout = h->KHR_relaxed_block_layout;
   table->KHR_sampler_mirror_clamp_to_edge = h->KHR_sampler_mirror_clamp_to_edge;
   table->KHR_separate_depth_stencil_layouts = h->KHR_separate_depth_stencil_layouts;
   table->KHR_shader_draw_parameters =
      h->KHR_shader_draw_parameters || (f1 & KVK_EXT_FEAT_SHADER_DRAW_PARAMS);
   table->KHR_shader_float16_int8 = h->KHR_shader_float16_int8;
   table->KHR_shader_float_controls = h->KHR_shader_float_controls;
   table->KHR_shader_float_controls2 =
      h->KHR_shader_float_controls2 && (f3 & KVK_EXT_FEAT3_FLOAT_CONTROLS2);
   table->KHR_shader_integer_dot_product = h->KHR_shader_integer_dot_product;
   table->KHR_shader_non_semantic_info = h->KHR_shader_non_semantic_info;
   table->KHR_shader_subgroup_extended_types = h->KHR_shader_subgroup_extended_types;
   table->KHR_shader_subgroup_rotate =
      h->KHR_shader_subgroup_rotate && (f3 & KVK_EXT_FEAT3_SUBGROUP_ROTATE);
   table->KHR_shader_subgroup_uniform_control_flow =
      h->KHR_shader_subgroup_uniform_control_flow && (f3 & KVK_EXT_FEAT3_SUBGROUP_UNIF_CF);
   table->KHR_shader_terminate_invocation = h->KHR_shader_terminate_invocation;
   table->KHR_spirv_1_4 = h->KHR_spirv_1_4;
   table->KHR_storage_buffer_storage_class = h->KHR_storage_buffer_storage_class;
   table->KHR_synchronization2 =
      h->KHR_synchronization2 || (f1 & KVK_EXT_FEAT_SYNCHRONIZATION2);
   table->KHR_timeline_semaphore =
      h->KHR_timeline_semaphore || (f1 & KVK_EXT_FEAT_TIMELINE_SEMAPHORE);
   table->KHR_uniform_buffer_standard_layout = h->KHR_uniform_buffer_standard_layout;
   table->KHR_variable_pointers = h->KHR_variable_pointers;
   table->KHR_vulkan_memory_model = h->KHR_vulkan_memory_model;
   table->KHR_workgroup_memory_explicit_layout =
      h->KHR_workgroup_memory_explicit_layout && (f3 & KVK_EXT_FEAT3_WG_MEM_EXPLICIT);
   table->KHR_zero_initialize_workgroup_memory = h->KHR_zero_initialize_workgroup_memory;

   /* Wave 2 extensions */
   table->EXT_descriptor_indexing =
      h->EXT_descriptor_indexing && (f1 & KVK_EXT_FEAT_DESC_INDEXING);
   table->EXT_multi_draw =
      h->EXT_multi_draw && (f1 & KVK_EXT_FEAT_MULTI_DRAW);
   table->EXT_provoking_vertex =
      h->EXT_provoking_vertex && (f1 & KVK_EXT_FEAT_PROVOKING_VERTEX);

   /* Wave 3B extensions gated by host ext table + ext_feature_bits2 */
   table->EXT_transform_feedback =
      h->EXT_transform_feedback && (f2 & KVK_EXT_FEAT2_XFB);
   table->EXT_custom_border_color =
      h->EXT_custom_border_color && (f2 & KVK_EXT_FEAT2_CUSTOM_BORDER);
   table->EXT_border_color_swizzle =
      h->EXT_border_color_swizzle && (f2 & KVK_EXT_FEAT2_BORDER_SWIZZLE);
   table->EXT_vertex_attribute_divisor =
      h->EXT_vertex_attribute_divisor && (f2 & KVK_EXT_FEAT2_VERTEX_DIVISOR);
   table->KHR_vertex_attribute_divisor =
      h->KHR_vertex_attribute_divisor && (f2 & KVK_EXT_FEAT2_VERTEX_DIVISOR);
   table->KHR_push_descriptor =
      h->KHR_push_descriptor && (f2 & KVK_EXT_FEAT2_PUSH_DESCRIPTOR);
   table->EXT_extended_dynamic_state =
      h->EXT_extended_dynamic_state && (f2 & KVK_EXT_FEAT2_EDS1);
   table->EXT_extended_dynamic_state2 =
      h->EXT_extended_dynamic_state2 && (f2 & KVK_EXT_FEAT2_EDS2);
   table->EXT_extended_dynamic_state3 =
      h->EXT_extended_dynamic_state3 && (f2 & KVK_EXT_FEAT2_EDS3);
   table->EXT_color_write_enable =
      h->EXT_color_write_enable && (f2 & KVK_EXT_FEAT2_COLOR_WRITE_EN);
   table->EXT_depth_clip_control =
      h->EXT_depth_clip_control && (f2 & KVK_EXT_FEAT2_DEPTH_CLIP_CTRL);
   table->EXT_depth_clip_enable =
      h->EXT_depth_clip_enable && (f2 & KVK_EXT_FEAT2_DEPTH_CLIP_EN);
   table->EXT_line_rasterization =
      h->EXT_line_rasterization && (f2 & KVK_EXT_FEAT2_LINE_RASTER);
   table->KHR_line_rasterization =
      h->KHR_line_rasterization && (f2 & KVK_EXT_FEAT2_LINE_RASTER);
   table->EXT_robustness2 =
      h->EXT_robustness2 && (f2 & KVK_EXT_FEAT2_ROBUSTNESS2);
   table->KHR_robustness2 =
      h->KHR_robustness2 && (f2 & KVK_EXT_FEAT2_ROBUSTNESS2);
   table->KHR_draw_indirect_count =
      h->KHR_draw_indirect_count && (f2 & KVK_EXT_FEAT2_DRAW_IND_COUNT);
   table->EXT_host_query_reset =
      h->EXT_host_query_reset && (f2 & KVK_EXT_FEAT2_HOST_QUERY_RESET);
   /* Do not advertise index_type_uint8 until KVK_CMD_BIND_INDEX_BUFFER
    * preserves the 32-bit VK_INDEX_TYPE_UINT8 enum (1000265000 > 10-bit arg). */
   table->KHR_index_type_uint8 = false;
   table->EXT_index_type_uint8 = false;
   table->EXT_primitive_topology_list_restart =
      h->EXT_primitive_topology_list_restart && (f2 & KVK_EXT_FEAT2_LIST_RESTART);
   table->EXT_inline_uniform_block = false;

   /* Pure-shader / pure-state host extensions gated by host capability bits */
   table->EXT_scalar_block_layout = h->EXT_scalar_block_layout;
   table->EXT_separate_stencil_usage = h->EXT_separate_stencil_usage;
   table->EXT_4444_formats = h->EXT_4444_formats && (f3 & KVK_EXT_FEAT3_4444_FORMATS);
   table->EXT_image_robustness = h->EXT_image_robustness;
   table->EXT_pipeline_creation_cache_control = false;
   table->EXT_shader_demote_to_helper_invocation = h->EXT_shader_demote_to_helper_invocation;
   table->EXT_shader_stencil_export = h->EXT_shader_stencil_export;
   table->EXT_shader_subgroup_ballot = h->EXT_shader_subgroup_ballot;
   table->EXT_shader_subgroup_vote = h->EXT_shader_subgroup_vote;
   table->EXT_shader_viewport_index_layer = h->EXT_shader_viewport_index_layer;
   table->EXT_subgroup_size_control = h->EXT_subgroup_size_control;
   table->EXT_texel_buffer_alignment = h->EXT_texel_buffer_alignment;
   table->EXT_sampler_filter_minmax =
      h->EXT_sampler_filter_minmax && (f2 & KVK_EXT_FEAT2_SAMPLER_MINMAX);
   table->EXT_post_depth_coverage = h->EXT_post_depth_coverage;
   table->EXT_shader_atomic_float =
      h->EXT_shader_atomic_float && (f3 & KVK_EXT_FEAT3_ATOMIC_FLOAT);
   table->EXT_image_2d_view_of_3d =
      h->EXT_image_2d_view_of_3d && (f3 & KVK_EXT_FEAT3_IMAGE_2D_OF_3D);
   table->EXT_vertex_attribute_robustness =
      h->EXT_vertex_attribute_robustness && (f3 & KVK_EXT_FEAT3_VERTEX_ATTR_ROB);
   table->GOOGLE_decorate_string = h->GOOGLE_decorate_string;
   table->GOOGLE_hlsl_functionality1 = h->GOOGLE_hlsl_functionality1;
   table->GOOGLE_user_type = h->GOOGLE_user_type;
}

static void
ks_populate_features_and_props(struct ks_physical_device *pdev,
                               const struct vk_device_extension_table *exts,
                               struct vk_features *supported_features,
                               struct vk_properties *vk_props)
{
   memset(supported_features, 0, sizeof(*supported_features));
   vk_set_physical_device_features_1_0(supported_features, &pdev->features_1_0);

   /* Vulkan 1.1 features */
   supported_features->storageBuffer16BitAccess = exts->KHR_16bit_storage;
   supported_features->uniformAndStorageBuffer16BitAccess = exts->KHR_16bit_storage;
   supported_features->storagePushConstant16 = exts->KHR_16bit_storage;
   supported_features->storageInputOutput16 = exts->KHR_16bit_storage;
   supported_features->multiview = exts->KHR_multiview;
   supported_features->variablePointersStorageBuffer = exts->KHR_variable_pointers;
   supported_features->variablePointers = exts->KHR_variable_pointers;
   supported_features->shaderDrawParameters = exts->KHR_shader_draw_parameters;

   /* Vulkan 1.2 features */
   supported_features->samplerMirrorClampToEdge = exts->KHR_sampler_mirror_clamp_to_edge;
   supported_features->drawIndirectCount = exts->KHR_draw_indirect_count;
   supported_features->storageBuffer8BitAccess = exts->KHR_8bit_storage;
   supported_features->uniformAndStorageBuffer8BitAccess = exts->KHR_8bit_storage;
   supported_features->storagePushConstant8 = exts->KHR_8bit_storage;
   supported_features->shaderFloat16 = exts->KHR_shader_float16_int8;
   supported_features->shaderInt8 = exts->KHR_shader_float16_int8;

   const bool desc_idx = exts->EXT_descriptor_indexing;
   supported_features->descriptorIndexing = desc_idx;
   supported_features->shaderInputAttachmentArrayDynamicIndexing = desc_idx;
   supported_features->shaderUniformTexelBufferArrayDynamicIndexing = desc_idx;
   supported_features->shaderStorageTexelBufferArrayDynamicIndexing = desc_idx;
   supported_features->shaderUniformBufferArrayNonUniformIndexing = desc_idx;
   supported_features->shaderSampledImageArrayNonUniformIndexing = desc_idx;
   supported_features->shaderStorageBufferArrayNonUniformIndexing = desc_idx;
   supported_features->shaderStorageImageArrayNonUniformIndexing = desc_idx;
   supported_features->shaderInputAttachmentArrayNonUniformIndexing = desc_idx;
   supported_features->shaderUniformTexelBufferArrayNonUniformIndexing = desc_idx;
   supported_features->shaderStorageTexelBufferArrayNonUniformIndexing = desc_idx;
   supported_features->descriptorBindingUniformBufferUpdateAfterBind = desc_idx;
   supported_features->descriptorBindingSampledImageUpdateAfterBind = desc_idx;
   supported_features->descriptorBindingStorageImageUpdateAfterBind = desc_idx;
   supported_features->descriptorBindingStorageBufferUpdateAfterBind = desc_idx;
   supported_features->descriptorBindingUniformTexelBufferUpdateAfterBind = desc_idx;
   supported_features->descriptorBindingStorageTexelBufferUpdateAfterBind = desc_idx;
   supported_features->descriptorBindingInlineUniformBlockUpdateAfterBind =
      desc_idx && exts->EXT_inline_uniform_block;
   supported_features->descriptorBindingUpdateUnusedWhilePending = desc_idx;
   supported_features->descriptorBindingPartiallyBound = desc_idx;
   supported_features->descriptorBindingVariableDescriptorCount = desc_idx;
   supported_features->runtimeDescriptorArray = desc_idx;

   supported_features->samplerFilterMinmax = exts->EXT_sampler_filter_minmax;
   supported_features->scalarBlockLayout = exts->EXT_scalar_block_layout;
   supported_features->imagelessFramebuffer = exts->KHR_imageless_framebuffer;
   supported_features->uniformBufferStandardLayout =
      exts->KHR_uniform_buffer_standard_layout;
   supported_features->shaderSubgroupExtendedTypes =
      exts->KHR_shader_subgroup_extended_types;
   supported_features->separateDepthStencilLayouts =
      exts->KHR_separate_depth_stencil_layouts;
   supported_features->hostQueryReset = exts->EXT_host_query_reset;
   supported_features->timelineSemaphore = exts->KHR_timeline_semaphore;
   supported_features->bufferDeviceAddress = exts->KHR_buffer_device_address;
   supported_features->vulkanMemoryModel = exts->KHR_vulkan_memory_model;
   supported_features->vulkanMemoryModelDeviceScope = exts->KHR_vulkan_memory_model;
   supported_features->shaderOutputViewportIndex = exts->EXT_shader_viewport_index_layer;
   supported_features->shaderOutputLayer = exts->EXT_shader_viewport_index_layer;
   supported_features->subgroupBroadcastDynamicId = true;

   /* Vulkan 1.3 features */
   supported_features->robustImageAccess = exts->EXT_image_robustness;
   supported_features->inlineUniformBlock = exts->EXT_inline_uniform_block;
   supported_features->pipelineCreationCacheControl =
      exts->EXT_pipeline_creation_cache_control;
   supported_features->privateData = exts->EXT_private_data;
   supported_features->shaderDemoteToHelperInvocation =
      exts->EXT_shader_demote_to_helper_invocation;
   supported_features->shaderTerminateInvocation =
      exts->KHR_shader_terminate_invocation;
   supported_features->subgroupSizeControl = exts->EXT_subgroup_size_control;
   supported_features->computeFullSubgroups = exts->EXT_subgroup_size_control;
   supported_features->synchronization2 = exts->KHR_synchronization2;
   supported_features->shaderZeroInitializeWorkgroupMemory =
      exts->KHR_zero_initialize_workgroup_memory;
   supported_features->dynamicRendering = exts->KHR_dynamic_rendering;
   supported_features->shaderIntegerDotProduct = exts->KHR_shader_integer_dot_product;
   supported_features->maintenance4 = exts->KHR_maintenance4;
   supported_features->texelBufferAlignment = exts->EXT_texel_buffer_alignment;

   /* Wave 2 & Wave 3B extension features */
   supported_features->maintenance5 = exts->KHR_maintenance5;
   supported_features->multiDraw = exts->EXT_multi_draw;
   supported_features->provokingVertexLast = exts->EXT_provoking_vertex;
   supported_features->transformFeedbackPreservesProvokingVertex = false;

   supported_features->transformFeedback = exts->EXT_transform_feedback;
   supported_features->geometryStreams = exts->EXT_transform_feedback;

   supported_features->customBorderColors = exts->EXT_custom_border_color;
   supported_features->customBorderColorWithoutFormat = exts->EXT_custom_border_color;
   supported_features->borderColorSwizzle = exts->EXT_border_color_swizzle;
   supported_features->borderColorSwizzleFromImage = false;

   const bool vdiv = exts->EXT_vertex_attribute_divisor || exts->KHR_vertex_attribute_divisor;
   supported_features->vertexAttributeInstanceRateDivisor = vdiv;
   supported_features->vertexAttributeInstanceRateZeroDivisor = vdiv;

   supported_features->pushDescriptor = exts->KHR_push_descriptor;

   supported_features->extendedDynamicState = exts->EXT_extended_dynamic_state;
   supported_features->extendedDynamicState2 = exts->EXT_extended_dynamic_state2;
   supported_features->extendedDynamicState2LogicOp = false;
   supported_features->extendedDynamicState2PatchControlPoints =
      exts->EXT_extended_dynamic_state2;
   supported_features->extendedDynamicState3PolygonMode =
      exts->EXT_extended_dynamic_state3;
   supported_features->extendedDynamicState3DepthClampEnable =
      exts->EXT_extended_dynamic_state3;
   supported_features->extendedDynamicState3ProvokingVertexMode =
      exts->EXT_extended_dynamic_state3;

   supported_features->colorWriteEnable = exts->EXT_color_write_enable;
   supported_features->depthClipControl = exts->EXT_depth_clip_control;
   supported_features->depthClipEnable = exts->EXT_depth_clip_enable;

   const bool line_rast = exts->EXT_line_rasterization || exts->KHR_line_rasterization;
   supported_features->bresenhamLines = line_rast;

   const bool rob2 = exts->EXT_robustness2 || exts->KHR_robustness2;
   supported_features->robustBufferAccess2 = rob2;
   supported_features->robustImageAccess2 = rob2;
   supported_features->nullDescriptor = rob2;

   supported_features->indexTypeUint8 =
      exts->EXT_index_type_uint8 || exts->KHR_index_type_uint8;
   supported_features->primitiveTopologyListRestart =
      exts->EXT_primitive_topology_list_restart;
   supported_features->primitiveTopologyPatchListRestart = false;

   supported_features->formatA4R4G4B4 = exts->EXT_4444_formats;
   supported_features->formatA4B4G4R4 = exts->EXT_4444_formats;

   supported_features->shaderFloatControls2 = exts->KHR_shader_float_controls2;
   supported_features->shaderSubgroupRotate = exts->KHR_shader_subgroup_rotate;
   supported_features->shaderSubgroupRotateClustered = exts->KHR_shader_subgroup_rotate;
   supported_features->shaderSubgroupUniformControlFlow =
      exts->KHR_shader_subgroup_uniform_control_flow;
   supported_features->workgroupMemoryExplicitLayout =
      exts->KHR_workgroup_memory_explicit_layout;
   supported_features->workgroupMemoryExplicitLayoutScalarBlockLayout =
      exts->KHR_workgroup_memory_explicit_layout;
   supported_features->workgroupMemoryExplicitLayout8BitAccess =
      exts->KHR_workgroup_memory_explicit_layout;
   supported_features->workgroupMemoryExplicitLayout16BitAccess =
      exts->KHR_workgroup_memory_explicit_layout;
   supported_features->shaderBufferFloat32Atomics = exts->EXT_shader_atomic_float;
   supported_features->shaderBufferFloat32AtomicAdd = exts->EXT_shader_atomic_float;
   supported_features->shaderSharedFloat32Atomics = exts->EXT_shader_atomic_float;
   supported_features->image2DViewOf3D = exts->EXT_image_2d_view_of_3d;
   supported_features->vertexAttributeRobustness = exts->EXT_vertex_attribute_robustness;

   /* Properties */
   memset(vk_props, 0, sizeof(*vk_props));
   vk_props->apiVersion = pdev->props.apiVersion;
   vk_props->driverVersion = pdev->props.driverVersion;
   vk_props->vendorID = pdev->props.vendorID;
   vk_props->deviceID = pdev->props.deviceID;
   vk_props->deviceType = pdev->props.deviceType;
   memcpy(vk_props->deviceName, pdev->props.deviceName, sizeof(vk_props->deviceName));
   memcpy(vk_props->pipelineCacheUUID, pdev->props.pipelineCacheUUID, VK_UUID_SIZE);
   memcpy(vk_props->deviceUUID, pdev->props.pipelineCacheUUID, VK_UUID_SIZE);
   vk_props->deviceUUID[0] ^= 0x4bu;
   vk_props->deviceUUID[1] ^= 0x53u;
   memcpy(vk_props->driverUUID, pdev->props.pipelineCacheUUID, VK_UUID_SIZE);
   vk_props->driverUUID[0] ^= 0x56u;
   vk_props->driverUUID[1] ^= 0x33u;

   vk_props->timestampPeriod = pdev->props.limits.timestampPeriod;
   /* Populate core 1.0 limits on vk_props for Mesa common/WSI helpers */
   vk_props->maxImageDimension1D = pdev->props.limits.maxImageDimension1D;
   vk_props->maxImageDimension2D = pdev->props.limits.maxImageDimension2D;
   vk_props->maxImageDimension3D = pdev->props.limits.maxImageDimension3D;
   vk_props->maxImageDimensionCube = pdev->props.limits.maxImageDimensionCube;
   vk_props->maxImageArrayLayers = pdev->props.limits.maxImageArrayLayers;
   vk_props->maxTexelBufferElements = pdev->props.limits.maxTexelBufferElements;
   vk_props->maxUniformBufferRange = pdev->props.limits.maxUniformBufferRange;
   vk_props->maxStorageBufferRange = pdev->props.limits.maxStorageBufferRange;
   vk_props->maxPushConstantsSize = pdev->props.limits.maxPushConstantsSize;
   vk_props->maxMemoryAllocationCount = pdev->props.limits.maxMemoryAllocationCount;
   vk_props->maxSamplerAllocationCount = pdev->props.limits.maxSamplerAllocationCount;
   vk_props->bufferImageGranularity = pdev->props.limits.bufferImageGranularity;
   vk_props->maxBoundDescriptorSets = pdev->props.limits.maxBoundDescriptorSets;
   vk_props->minMemoryMapAlignment = pdev->props.limits.minMemoryMapAlignment;
   vk_props->minTexelBufferOffsetAlignment = pdev->props.limits.minTexelBufferOffsetAlignment;
   vk_props->minUniformBufferOffsetAlignment = pdev->props.limits.minUniformBufferOffsetAlignment;
   vk_props->minStorageBufferOffsetAlignment = pdev->props.limits.minStorageBufferOffsetAlignment;
   vk_props->nonCoherentAtomSize = pdev->props.limits.nonCoherentAtomSize;
   vk_props->framebufferColorSampleCounts = pdev->props.limits.framebufferColorSampleCounts;
   vk_props->framebufferDepthSampleCounts = pdev->props.limits.framebufferDepthSampleCounts;
   vk_props->framebufferStencilSampleCounts = pdev->props.limits.framebufferStencilSampleCounts;
   vk_props->framebufferNoAttachmentsSampleCounts = pdev->props.limits.framebufferNoAttachmentsSampleCounts;
   vk_props->sampledImageColorSampleCounts = pdev->props.limits.sampledImageColorSampleCounts;
   vk_props->sampledImageIntegerSampleCounts = pdev->props.limits.sampledImageIntegerSampleCounts;
   vk_props->sampledImageDepthSampleCounts = pdev->props.limits.sampledImageDepthSampleCounts;
   vk_props->sampledImageStencilSampleCounts = pdev->props.limits.sampledImageStencilSampleCounts;
   vk_props->storageImageSampleCounts = pdev->props.limits.storageImageSampleCounts;
   vk_props->driverID = VK_DRIVER_ID_MESA_KOSMICKRISP;
   snprintf(vk_props->driverName, sizeof(vk_props->driverName), "KosmicKrisp");
   snprintf(vk_props->driverInfo, sizeof(vk_props->driverInfo),
            "Kosmodrom Split-ICD (Wave 3)");
   vk_props->conformanceVersion = (VkConformanceVersion){ 1, 3, 0, 0 };

   /* Vulkan 1.1 properties */
   vk_props->subgroupSize = 32;
   vk_props->subgroupSupportedStages =
      VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
   vk_props->subgroupSupportedOperations =
      VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
      VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT |
      VK_SUBGROUP_FEATURE_CLUSTERED_BIT | VK_SUBGROUP_FEATURE_QUAD_BIT;
   if (exts->KHR_shader_subgroup_rotate) {
      vk_props->subgroupSupportedOperations |=
         VK_SUBGROUP_FEATURE_ROTATE_BIT | VK_SUBGROUP_FEATURE_ROTATE_CLUSTERED_BIT;
   }
   vk_props->subgroupQuadOperationsInAllStages = true;
   vk_props->pointClippingBehavior =
      VK_POINT_CLIPPING_BEHAVIOR_USER_CLIP_PLANES_ONLY;
   vk_props->maxMultiviewViewCount = 32;
   vk_props->maxMultiviewInstanceIndex = UINT32_MAX;
   vk_props->maxPerSetDescriptors = UINT32_MAX;
   vk_props->maxMemoryAllocationSize = pdev->device_local_heap_size;

   /* Vulkan 1.2 properties */
   vk_props->denormBehaviorIndependence =
      VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE;
   vk_props->roundingModeIndependence =
      VK_SHADER_FLOAT_CONTROLS_INDEPENDENCE_NONE;
   vk_props->shaderSignedZeroInfNanPreserveFloat16 = true;
   vk_props->shaderSignedZeroInfNanPreserveFloat32 = true;
   vk_props->shaderRoundingModeRTEFloat16 = true;
   vk_props->shaderRoundingModeRTEFloat32 = true;

   vk_props->maxUpdateAfterBindDescriptorsInAllPools = UINT32_MAX;
   vk_props->shaderUniformBufferArrayNonUniformIndexingNative = true;
   vk_props->shaderSampledImageArrayNonUniformIndexingNative = true;
   vk_props->shaderStorageBufferArrayNonUniformIndexingNative = true;
   vk_props->shaderStorageImageArrayNonUniformIndexingNative = true;
   vk_props->shaderInputAttachmentArrayNonUniformIndexingNative = true;
   vk_props->robustBufferAccessUpdateAfterBind = true;
   vk_props->quadDivergentImplicitLod = false;
   vk_props->maxPerStageDescriptorUpdateAfterBindSamplers = 500000;
   vk_props->maxPerStageDescriptorUpdateAfterBindUniformBuffers = 500000;
   vk_props->maxPerStageDescriptorUpdateAfterBindStorageBuffers = 500000;
   vk_props->maxPerStageDescriptorUpdateAfterBindSampledImages = 500000;
   vk_props->maxPerStageDescriptorUpdateAfterBindStorageImages = 500000;
   vk_props->maxPerStageDescriptorUpdateAfterBindInputAttachments = 500000;
   vk_props->maxPerStageUpdateAfterBindResources = UINT32_MAX;
   vk_props->maxDescriptorSetUpdateAfterBindSamplers = 500000;
   vk_props->maxDescriptorSetUpdateAfterBindUniformBuffers = 500000;
   vk_props->maxDescriptorSetUpdateAfterBindUniformBuffersDynamic = 32;
   vk_props->maxDescriptorSetUpdateAfterBindStorageBuffers = 500000;
   vk_props->maxDescriptorSetUpdateAfterBindStorageBuffersDynamic = 32;
   vk_props->maxDescriptorSetUpdateAfterBindSampledImages = 500000;
   vk_props->maxDescriptorSetUpdateAfterBindStorageImages = 500000;
   vk_props->maxDescriptorSetUpdateAfterBindInputAttachments = 500000;

   vk_props->supportedDepthResolveModes =
      VK_RESOLVE_MODE_SAMPLE_ZERO_BIT | VK_RESOLVE_MODE_AVERAGE_BIT |
      VK_RESOLVE_MODE_MIN_BIT | VK_RESOLVE_MODE_MAX_BIT;
   vk_props->supportedStencilResolveModes =
      VK_RESOLVE_MODE_SAMPLE_ZERO_BIT | VK_RESOLVE_MODE_MIN_BIT |
      VK_RESOLVE_MODE_MAX_BIT;
   vk_props->independentResolveNone = true;
   vk_props->independentResolve = true;
   vk_props->filterMinmaxSingleComponentFormats = exts->EXT_sampler_filter_minmax;
   vk_props->filterMinmaxImageComponentMapping = exts->EXT_sampler_filter_minmax;
   vk_props->maxTimelineSemaphoreValueDifference = UINT64_MAX;
   vk_props->framebufferIntegerColorSampleCounts =
      pdev->props.limits.framebufferColorSampleCounts
         ? pdev->props.limits.framebufferColorSampleCounts
         : (VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT);

   /* Vulkan 1.3 properties */
   vk_props->minSubgroupSize = 32;
   vk_props->maxSubgroupSize = 32;
   vk_props->maxComputeWorkgroupSubgroups = 32;
   vk_props->requiredSubgroupSizeStages = 0;
   if (exts->EXT_inline_uniform_block) {
      vk_props->maxInlineUniformBlockSize = 65536;
      vk_props->maxPerStageDescriptorInlineUniformBlocks = 32;
      vk_props->maxPerStageDescriptorUpdateAfterBindInlineUniformBlocks = 32;
      vk_props->maxDescriptorSetInlineUniformBlocks = 192;
      vk_props->maxDescriptorSetUpdateAfterBindInlineUniformBlocks = 192;
      vk_props->maxInlineUniformTotalSize = 65536;
   }
   vk_props->storageTexelBufferOffsetAlignmentBytes = 16;
   vk_props->storageTexelBufferOffsetSingleTexelAlignment = false;
   vk_props->uniformTexelBufferOffsetAlignmentBytes = 16;
   vk_props->uniformTexelBufferOffsetSingleTexelAlignment = false;
   vk_props->maxBufferSize =
      pdev->max_buffer_size ? pdev->max_buffer_size : pdev->device_local_heap_size;

   /* VK_KHR_maintenance5 properties */
   vk_props->earlyFragmentMultisampleCoverageAfterSampleCounting = true;
   vk_props->earlyFragmentSampleMaskTestBeforeSampleCounting = false;
   vk_props->depthStencilSwizzleOneSupport = true;
   vk_props->polygonModePointSize = false;
   vk_props->nonStrictSinglePixelWideLinesUseParallelogram = false;
   vk_props->nonStrictWideLinesUseParallelogram = false;

   /* Wave 2 & Wave 3B extension properties */
   vk_props->maxMultiDrawCount =
      pdev->max_multi_draw_count ? pdev->max_multi_draw_count : 2048u;
   vk_props->provokingVertexModePerPipeline = true;
   vk_props->transformFeedbackPreservesTriangleFanProvokingVertex = true;

   vk_props->maxTransformFeedbackStreams =
      pdev->max_xfb_streams ? pdev->max_xfb_streams : 4u;
   vk_props->maxTransformFeedbackBuffers =
      pdev->max_xfb_buffers ? pdev->max_xfb_buffers : 4u;
   vk_props->maxTransformFeedbackBufferSize = UINT32_MAX;
   vk_props->maxTransformFeedbackStreamDataSize = 2048;
   vk_props->maxTransformFeedbackBufferDataSize = 512;
   vk_props->maxTransformFeedbackBufferDataStride = 2048;
   vk_props->transformFeedbackQueries = true;
   vk_props->transformFeedbackStreamsLinesTriangles = false;
   vk_props->transformFeedbackRasterizationStreamSelect = true;
   vk_props->transformFeedbackDraw = true;

   vk_props->maxCustomBorderColorSamplers =
      pdev->max_custom_border_samplers ? pdev->max_custom_border_samplers : 4000u;
   vk_props->maxVertexAttribDivisor = UINT32_MAX;
   vk_props->supportsNonZeroFirstInstance = true;
   vk_props->maxPushDescriptors =
      pdev->max_push_descriptors ? pdev->max_push_descriptors : 32u;
   vk_props->dynamicPrimitiveTopologyUnrestricted = false;
   vk_props->lineSubPixelPrecisionBits = 8;
   vk_props->robustStorageBufferAccessSizeAlignment = 4;
   vk_props->robustUniformBufferAccessSizeAlignment = 64;

   vk_props->drmHasRender = true;
   vk_props->drmRenderMajor = (int64_t)pdev->ctx.render_major;
   vk_props->drmRenderMinor = (int64_t)pdev->ctx.render_minor;
}

static VkResult
ks_enumerate_physical_devices(struct vk_instance *vk_instance)
{
   struct ks_instance *instance =
      container_of(vk_instance, struct ks_instance, vk);

   struct ks_physical_device *pdev =
      vk_zalloc(&instance->vk.alloc, sizeof(*pdev), 8,
                VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!pdev)
      return VK_ERROR_OUT_OF_HOST_MEMORY;

   pdev->instance = instance;

   if (ks_ctx_open(&pdev->ctx) != 0) {
      vk_free(&instance->vk.alloc, pdev);
      return VK_SUCCESS;
   }

   void *reply_buf = NULL;
   uint32_t reply_bytes = 0;
   VkResult res = ks_send_init(&pdev->ctx, &reply_buf, &reply_bytes);
   if (res != VK_SUCCESS || !reply_buf || reply_bytes < sizeof(struct kvk_init_reply)) {
      free(reply_buf);
      ks_ctx_close(&pdev->ctx);
      vk_free(&instance->vk.alloc, pdev);
      return VK_SUCCESS;
   }

   const uint8_t *base = (const uint8_t *)reply_buf;
   const struct kvk_init_reply *rep = (const struct kvk_init_reply *)reply_buf;

   if (rep->protocol_version != KVK_PROTOCOL_VERSION) {
      free(reply_buf);
      ks_ctx_close(&pdev->ctx);
      vk_free(&instance->vk.alloc, pdev);
      return VK_SUCCESS;
   }

   pdev->props.apiVersion =
      rep->api_version ? MIN2(rep->api_version, KS_API_VERSION) : KS_API_VERSION;
   pdev->props.driverVersion = rep->driver_version;
   pdev->props.vendorID = rep->vendor_id;
   pdev->props.deviceID = rep->device_id;
   pdev->props.deviceType = (VkPhysicalDeviceType)rep->device_type;
   memcpy(pdev->props.deviceName, rep->device_name, sizeof(pdev->props.deviceName));
   pdev->props.deviceName[sizeof(pdev->props.deviceName) - 1] = '\0';
   memcpy(pdev->props.pipelineCacheUUID, rep->pipeline_cache_uuid, VK_UUID_SIZE);

   if (rep->limits_offset && rep->limits_bytes &&
       (uint64_t)rep->limits_offset + rep->limits_bytes <= reply_bytes) {
      memcpy(&pdev->props.limits, base + rep->limits_offset,
             MIN2(rep->limits_bytes, (uint32_t)sizeof(pdev->props.limits)));
   }
   if (rep->sparse_props_offset && rep->sparse_props_bytes &&
       (uint64_t)rep->sparse_props_offset + rep->sparse_props_bytes <= reply_bytes) {
      memcpy(&pdev->props.sparseProperties, base + rep->sparse_props_offset,
             MIN2(rep->sparse_props_bytes, (uint32_t)sizeof(pdev->props.sparseProperties)));
   }
   if (rep->features_offset && rep->features_bytes &&
       (uint64_t)rep->features_offset + rep->features_bytes <= reply_bytes) {
      memcpy(&pdev->features_1_0, base + rep->features_offset,
             MIN2(rep->features_bytes, (uint32_t)sizeof(pdev->features_1_0)));
   }

   if (rep->format_props_offset && rep->format_props_count) {
      uint32_t cnt = MIN2(rep->format_props_count, KVK_FORMAT_PROPS_COUNT);
      if ((uint64_t)rep->format_props_offset + (uint64_t)cnt * sizeof(struct kvk_format_props) <= reply_bytes) {
         memcpy(pdev->format_props, base + rep->format_props_offset,
                cnt * sizeof(struct kvk_format_props));
         pdev->format_props_count = cnt;
      }
   }
   if (rep->ext_format_props_offset && rep->ext_format_props_count) {
      uint32_t ecnt = MIN2(rep->ext_format_props_count, KVK_EXT_FORMAT_PROPS_MAX);
      if ((uint64_t)rep->ext_format_props_offset +
             (uint64_t)ecnt * sizeof(struct kvk_ext_format_props) <= reply_bytes) {
         memcpy(pdev->ext_format_props, base + rep->ext_format_props_offset,
                ecnt * sizeof(struct kvk_ext_format_props));
         pdev->ext_format_props_count = ecnt;
      }
   }

   pdev->queue_family_count = rep->queue_family_count ? 1 : 1;
   pdev->queue_family_props = (VkQueueFamilyProperties){
      .queueFlags = rep->queue_flags ? rep->queue_flags
                                     : (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT | VK_QUEUE_TRANSFER_BIT),
      .queueCount = rep->queue_count ? rep->queue_count : 1,
      .timestampValidBits = rep->timestamp_valid_bits ? rep->timestamp_valid_bits : 64,
      .minImageTransferGranularity = {
         rep->min_image_transfer_granularity[0] ? rep->min_image_transfer_granularity[0] : 1,
         rep->min_image_transfer_granularity[1] ? rep->min_image_transfer_granularity[1] : 1,
         rep->min_image_transfer_granularity[2] ? rep->min_image_transfer_granularity[2] : 1,
      },
   };

   pdev->buffer_align = rep->buffer_align ? rep->buffer_align : 256u;
   if (!util_is_power_of_two_nonzero(pdev->buffer_align))
      pdev->buffer_align = 256u;

   pdev->device_local_heap_size = kosm_u64_get(rep->device_local_heap_size);
   if (pdev->device_local_heap_size == 0)
      pdev->device_local_heap_size = 4ull * 1024 * 1024 * 1024;

   pdev->host_visible_heap_size = kosm_u64_get(rep->host_visible_heap_size);
   if (pdev->host_visible_heap_size == 0)
      pdev->host_visible_heap_size = 2ull * 1024 * 1024 * 1024;

   pdev->max_multi_draw_count = rep->max_multi_draw_count;
   pdev->ext_feature_bits = rep->ext_feature_bits;
   pdev->ext_feature_bits2 = rep->ext_feature_bits2;
   pdev->ext_feature_bits3 = rep->ext_feature_bits3;
   pdev->max_xfb_streams = rep->max_xfb_streams;
   pdev->max_xfb_buffers = rep->max_xfb_buffers;
   pdev->max_push_descriptors = rep->max_push_descriptors;
   pdev->wsi_linear_align_B = rep->wsi_linear_align_B ? rep->wsi_linear_align_B : 16u;
   pdev->max_buffer_size = kosm_u64_get(rep->max_buffer_size);
   pdev->max_custom_border_samplers = rep->max_custom_border_samplers;

   struct vk_device_extension_table supported_extensions;
   memset(&supported_extensions, 0, sizeof(supported_extensions));
   if (rep->extensions_offset && rep->extensions_count &&
       (uint64_t)rep->extensions_offset +
          (uint64_t)rep->extensions_count * sizeof(struct kvk_ext_prop) <= reply_bytes) {
      ks_populate_supported_extensions(
         pdev,
         &supported_extensions,
         (const struct kvk_ext_prop *)(base + rep->extensions_offset),
         rep->extensions_count);
   } else {
      ks_populate_supported_extensions(pdev, &supported_extensions, NULL, 0);
   }

   free(reply_buf);

   struct vk_features supported_features;
   struct vk_properties vk_props;
   ks_populate_features_and_props(pdev, &supported_extensions,
                                  &supported_features, &vk_props);

   struct vk_physical_device_dispatch_table dispatch_table;
   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table, &ks_physical_device_entrypoints, true);
   vk_physical_device_dispatch_table_from_entrypoints(
      &dispatch_table, &wsi_physical_device_entrypoints, false);

   res = vk_physical_device_init(&pdev->vk, &instance->vk,
                                 &supported_extensions,
                                 &supported_features,
                                 &vk_props,
                                 &dispatch_table);
   if (res != VK_SUCCESS) {
      ks_ctx_close(&pdev->ctx);
      vk_free(&instance->vk.alloc, pdev);
      return res;
   }

   res = ks_wsi_init(pdev);
   if (res != VK_SUCCESS) {
      vk_physical_device_finish(&pdev->vk);
      ks_ctx_close(&pdev->ctx);
      vk_free(&instance->vk.alloc, pdev);
      return res;
   }

   list_addtail(&pdev->vk.link, &instance->vk.physical_devices.list);
   return VK_SUCCESS;
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_CreateInstance(const VkInstanceCreateInfo *pCreateInfo,
                  const VkAllocationCallbacks *pAllocator,
                  VkInstance *pInstance)
{
   const VkAllocationCallbacks *alloc =
      pAllocator ? pAllocator : vk_default_allocator();

   struct ks_instance *instance =
      vk_zalloc(alloc, sizeof(*instance), 8, VK_SYSTEM_ALLOCATION_SCOPE_INSTANCE);
   if (!instance)
      return vk_error(NULL, VK_ERROR_OUT_OF_HOST_MEMORY);

   struct vk_instance_dispatch_table dispatch_table;
   vk_instance_dispatch_table_from_entrypoints(
      &dispatch_table, &ks_instance_entrypoints, true);
   vk_instance_dispatch_table_from_entrypoints(
      &dispatch_table, &wsi_instance_entrypoints, false);

   VkResult result = vk_instance_init(&instance->vk,
                                      &ks_instance_extensions,
                                      &dispatch_table,
                                      pCreateInfo,
                                      alloc);
   if (result != VK_SUCCESS) {
      vk_free(alloc, instance);
      return result;
   }

   instance->vk.physical_devices.enumerate = ks_enumerate_physical_devices;
   instance->vk.physical_devices.destroy = ks_physical_device_destroy;

   *pInstance = ks_instance_to_handle(instance);
   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ks_DestroyInstance(VkInstance _instance,
                   const VkAllocationCallbacks *pAllocator)
{
   KS_FROM_HANDLE(ks_instance, instance, _instance);
   if (!instance)
      return;

   const VkAllocationCallbacks *alloc =
      pAllocator ? pAllocator : &instance->vk.alloc;

   vk_instance_finish(&instance->vk);
   vk_free(alloc, instance);
}

/* Physical device query entrypoints */

VKAPI_ATTR void VKAPI_CALL
ks_GetPhysicalDeviceProperties(VkPhysicalDevice physicalDevice,
                               VkPhysicalDeviceProperties *pProperties)
{
   KS_FROM_HANDLE(ks_physical_device, pdev, physicalDevice);
   *pProperties = pdev->props;
}

VKAPI_ATTR void VKAPI_CALL
ks_GetPhysicalDeviceProperties2(VkPhysicalDevice physicalDevice,
                                VkPhysicalDeviceProperties2 *pProperties)
{
   KS_FROM_HANDLE(ks_physical_device, pdev, physicalDevice);
   vk_common_GetPhysicalDeviceProperties2(physicalDevice, pProperties);
   pProperties->properties = pdev->props;
}

VKAPI_ATTR void VKAPI_CALL
ks_GetPhysicalDeviceFeatures(VkPhysicalDevice physicalDevice,
                             VkPhysicalDeviceFeatures *pFeatures)
{
   KS_FROM_HANDLE(ks_physical_device, pdev, physicalDevice);
   *pFeatures = pdev->features_1_0;
}

VKAPI_ATTR void VKAPI_CALL
ks_GetPhysicalDeviceMemoryProperties(VkPhysicalDevice physicalDevice,
                                     VkPhysicalDeviceMemoryProperties *pMemoryProperties)
{
   KS_FROM_HANDLE(ks_physical_device, pdev, physicalDevice);

   memset(pMemoryProperties, 0, sizeof(*pMemoryProperties));

   pMemoryProperties->memoryHeapCount = 2;
   pMemoryProperties->memoryHeaps[0] = (VkMemoryHeap){
      .size = pdev->device_local_heap_size,
      .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
   };
   pMemoryProperties->memoryHeaps[1] = (VkMemoryHeap){
      .size = pdev->host_visible_heap_size,
      .flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT,
   };

   pMemoryProperties->memoryTypeCount = 2;
   pMemoryProperties->memoryTypes[0] = (VkMemoryType){
      .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
      .heapIndex = 0,
   };
   pMemoryProperties->memoryTypes[1] = (VkMemoryType){
      .propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                       VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
      .heapIndex = 1,
   };
}

VKAPI_ATTR void VKAPI_CALL
ks_GetPhysicalDeviceMemoryProperties2(VkPhysicalDevice physicalDevice,
                                      VkPhysicalDeviceMemoryProperties2 *pMemoryProperties)
{
   KS_FROM_HANDLE(ks_physical_device, pdev, physicalDevice);
   ks_GetPhysicalDeviceMemoryProperties(physicalDevice,
                                        &pMemoryProperties->memoryProperties);

   vk_foreach_struct(sType, ext, pMemoryProperties->pNext) {
      if (sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT) {
         VkPhysicalDeviceMemoryBudgetPropertiesEXT *budget = ext;
         memset(budget->heapBudget, 0, sizeof(budget->heapBudget));
         memset(budget->heapUsage, 0, sizeof(budget->heapUsage));
         budget->heapBudget[0] = pdev->device_local_heap_size;
         budget->heapBudget[1] = pdev->host_visible_heap_size;
         budget->heapUsage[0] = p_atomic_read(&pdev->heap_usage[0]);
         budget->heapUsage[1] = p_atomic_read(&pdev->heap_usage[1]);
      }
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_GetPhysicalDeviceQueueFamilyProperties2(VkPhysicalDevice physicalDevice,
                                           uint32_t *pQueueFamilyPropertyCount,
                                           VkQueueFamilyProperties2 *pQueueFamilyProperties)
{
   KS_FROM_HANDLE(ks_physical_device, pdev, physicalDevice);
   VK_OUTARRAY_MAKE_TYPED(VkQueueFamilyProperties2, out,
                          pQueueFamilyProperties, pQueueFamilyPropertyCount);

   vk_outarray_append_typed(VkQueueFamilyProperties2, &out, p) {
      p->queueFamilyProperties = pdev->queue_family_props;
   }
}

static const struct kvk_format_props *
ks_lookup_format_props(const struct ks_physical_device *pdev, VkFormat format)
{
   if ((uint32_t)format < pdev->format_props_count)
      return &pdev->format_props[format];
   for (uint32_t i = 0; i < pdev->ext_format_props_count; i++) {
      if (pdev->ext_format_props[i].format == (uint32_t)format)
         return &pdev->ext_format_props[i].props;
   }
   return NULL;
}

static VkFormatFeatureFlags2
ks_linear_modifier_features(const struct ks_physical_device *pdev,
                            VkFormat format)
{
   if (!ks_is_surface_format(format))
      return 0;

   VkFormatFeatureFlags2 base =
      VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT |
      VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
      VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
      VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BLEND_BIT |
      VK_FORMAT_FEATURE_2_BLIT_SRC_BIT |
      VK_FORMAT_FEATURE_2_BLIT_DST_BIT |
      VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT |
      VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT;

   if (format == VK_FORMAT_B8G8R8A8_UNORM || format == VK_FORMAT_R8G8B8A8_UNORM) {
      base |= VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT |
              VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |
              VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
   }

   const struct kvk_format_props *src = ks_lookup_format_props(pdev, format);
   if (src) {
      VkFormatFeatureFlags2 opt = kosm_u64_get(src->optimal_tiling_features);
      if (opt)
         base &= opt |
                 VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT |
                 VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
   }
   return base;
}

VKAPI_ATTR void VKAPI_CALL
ks_GetPhysicalDeviceFormatProperties2(VkPhysicalDevice physicalDevice,
                                      VkFormat format,
                                      VkFormatProperties2 *pFormatProperties)
{
   KS_FROM_HANDLE(ks_physical_device, pdev, physicalDevice);

   VkFormatFeatureFlags2 lin2 = 0, opt2 = 0, buf2 = 0;
   const struct kvk_format_props *src = ks_lookup_format_props(pdev, format);
   if (src) {
      lin2 = kosm_u64_get(src->linear_tiling_features);
      opt2 = kosm_u64_get(src->optimal_tiling_features);
      buf2 = kosm_u64_get(src->buffer_features);
   }

   VkFormatProperties fp = {
      .linearTilingFeatures = (VkFormatFeatureFlags)(lin2 & 0xffffffffu),
      .optimalTilingFeatures = (VkFormatFeatureFlags)(opt2 & 0xffffffffu),
      .bufferFeatures = (VkFormatFeatureFlags)(buf2 & 0xffffffffu),
   };
   pFormatProperties->formatProperties = fp;

   VkFormatFeatureFlags2 mod_features = ks_linear_modifier_features(pdev, format);

   vk_foreach_struct(sType, ext, pFormatProperties->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3: {
         VkFormatProperties3 *fp3 = ext;
         VkFormatFeatureFlags2 lin = lin2;
         VkFormatFeatureFlags2 opt = opt2;
         VkFormatFeatureFlags2 buf = buf2;
         if (pdev->features_1_0.shaderStorageImageReadWithoutFormat) {
            if (lin & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT)
               lin |= VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT;
            if (opt & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT)
               opt |= VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT;
            if (buf & VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT)
               buf |= VK_FORMAT_FEATURE_2_STORAGE_READ_WITHOUT_FORMAT_BIT;
         }
         if (pdev->features_1_0.shaderStorageImageWriteWithoutFormat) {
            if (lin & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT)
               lin |= VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
            if (opt & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT)
               opt |= VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
            if (buf & VK_FORMAT_FEATURE_2_STORAGE_TEXEL_BUFFER_BIT)
               buf |= VK_FORMAT_FEATURE_2_STORAGE_WRITE_WITHOUT_FORMAT_BIT;
         }
         fp3->linearTilingFeatures = lin;
         fp3->optimalTilingFeatures = opt;
         fp3->bufferFeatures = buf;
         break;
      }
      case VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_EXT: {
         VkDrmFormatModifierPropertiesListEXT *list = ext;
         VK_OUTARRAY_MAKE_TYPED(VkDrmFormatModifierPropertiesEXT, out,
                                list->pDrmFormatModifierProperties,
                                &list->drmFormatModifierCount);
         if (mod_features) {
            vk_outarray_append_typed(VkDrmFormatModifierPropertiesEXT, &out, p) {
               p->drmFormatModifier = DRM_FORMAT_MOD_LINEAR;
               p->drmFormatModifierPlaneCount = 1;
               p->drmFormatModifierTilingFeatures = (VkFormatFeatureFlags)mod_features;
            }
         }
         break;
      }
      case VK_STRUCTURE_TYPE_DRM_FORMAT_MODIFIER_PROPERTIES_LIST_2_EXT: {
         VkDrmFormatModifierPropertiesList2EXT *list = ext;
         VK_OUTARRAY_MAKE_TYPED(VkDrmFormatModifierProperties2EXT, out,
                                list->pDrmFormatModifierProperties,
                                &list->drmFormatModifierCount);
         if (mod_features) {
            vk_outarray_append_typed(VkDrmFormatModifierProperties2EXT, &out, p) {
               p->drmFormatModifier = DRM_FORMAT_MOD_LINEAR;
               p->drmFormatModifierPlaneCount = 1;
               p->drmFormatModifierTilingFeatures = mod_features;
            }
         }
         break;
      }
      default:
         break;
      }
   }
}

VKAPI_ATTR VkResult VKAPI_CALL
ks_GetPhysicalDeviceImageFormatProperties2(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceImageFormatInfo2 *pImageFormatInfo,
   VkImageFormatProperties2 *pImageFormatProperties)
{
   KS_FROM_HANDLE(ks_physical_device, pdev, physicalDevice);

   memset(&pImageFormatProperties->imageFormatProperties, 0,
          sizeof(pImageFormatProperties->imageFormatProperties));

   const VkPhysicalDeviceImageDrmFormatModifierInfoEXT *mod_info = NULL;
   const VkPhysicalDeviceExternalImageFormatInfo *ext_info = NULL;
   VkImageUsageFlags2KHR usage2 = pImageFormatInfo->usage;

   vk_foreach_struct_const(sType, ext, pImageFormatInfo->pNext) {
      switch (sType) {
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT:
         mod_info = ext;
         break;
      case VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO:
         ext_info = ext;
         break;
      case VK_STRUCTURE_TYPE_IMAGE_USAGE_FLAGS_2_CREATE_INFO_KHR: {
         const VkImageUsageFlags2CreateInfoKHR *u2 = ext;
         usage2 = u2->usage;
         break;
      }
      case VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO: {
         const VkImageStencilUsageCreateInfo *su = ext;
         usage2 |= su->stencilUsage;
         break;
      }
      default:
         break;
      }
   }

   bool is_drm_mod =
      (pImageFormatInfo->tiling == VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT);
   VkFormatFeatureFlags2 features = 0;

   if (is_drm_mod) {
      if (!mod_info || mod_info->drmFormatModifier != DRM_FORMAT_MOD_LINEAR ||
          pImageFormatInfo->type != VK_IMAGE_TYPE_2D ||
          !ks_is_surface_format(pImageFormatInfo->format))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      features = ks_linear_modifier_features(pdev, pImageFormatInfo->format);
   } else {
      const struct kvk_format_props *src =
         ks_lookup_format_props(pdev, pImageFormatInfo->format);
      if (src) {
         features = (pImageFormatInfo->tiling == VK_IMAGE_TILING_LINEAR)
                       ? kosm_u64_get(src->linear_tiling_features)
                       : kosm_u64_get(src->optimal_tiling_features);
      }
   }

   if (features == 0)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   const bool is_ds_fmt =
      (features & VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT) != 0;
   const bool is_color_att =
      (features & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT) != 0;

   if (pImageFormatInfo->tiling == VK_IMAGE_TILING_LINEAR) {
      if (is_ds_fmt || pImageFormatInfo->type == VK_IMAGE_TYPE_3D)
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }
   if (pImageFormatInfo->type == VK_IMAGE_TYPE_3D && is_ds_fmt)
      return VK_ERROR_FORMAT_NOT_SUPPORTED;

   if (!(pImageFormatInfo->flags & VK_IMAGE_CREATE_EXTENDED_USAGE_BIT)) {
      if ((usage2 & VK_IMAGE_USAGE_SAMPLED_BIT) &&
          !(features & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_BIT))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      if ((usage2 & VK_IMAGE_USAGE_STORAGE_BIT) &&
          !(features & VK_FORMAT_FEATURE_2_STORAGE_IMAGE_BIT))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      if ((usage2 & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) &&
          !(features & VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      if ((usage2 & VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT) &&
          !(features & VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      if ((usage2 & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) &&
          !(features & VK_FORMAT_FEATURE_2_TRANSFER_SRC_BIT))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      if ((usage2 & VK_IMAGE_USAGE_TRANSFER_DST_BIT) &&
          !(features & VK_FORMAT_FEATURE_2_TRANSFER_DST_BIT))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      if ((usage2 & VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT) &&
          !(features & (VK_FORMAT_FEATURE_2_COLOR_ATTACHMENT_BIT |
                        VK_FORMAT_FEATURE_2_DEPTH_STENCIL_ATTACHMENT_BIT)))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }

   VkExternalMemoryProperties ext_mem_props = {0};
   if (ext_info && ext_info->handleType != 0) {
      VkExternalMemoryHandleTypeFlags surf_types =
         VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT |
         VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
      if (!(ext_info->handleType & surf_types) ||
          pImageFormatInfo->type != VK_IMAGE_TYPE_2D ||
          !ks_is_surface_format(pImageFormatInfo->format))
         return VK_ERROR_FORMAT_NOT_SUPPORTED;
      ext_mem_props = (VkExternalMemoryProperties){
         .externalMemoryFeatures =
            VK_EXTERNAL_MEMORY_FEATURE_DEDICATED_ONLY_BIT |
            VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT |
            VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT,
         .exportFromImportedHandleTypes = surf_types,
         .compatibleHandleTypes = surf_types,
      };
   }

   uint32_t max_dim_2d = pdev->props.limits.maxImageDimension2D
                            ? pdev->props.limits.maxImageDimension2D
                            : 16384u;
   uint32_t max_dim_3d = pdev->props.limits.maxImageDimension3D
                            ? pdev->props.limits.maxImageDimension3D
                            : 2048u;
   uint32_t max_layers_lim = pdev->props.limits.maxImageArrayLayers
                                ? pdev->props.limits.maxImageArrayLayers
                                : 2048u;
   VkExtent3D max_ext = { max_dim_2d, max_dim_2d, 1 };
   uint32_t max_mip = util_logbase2(max_dim_2d) + 1u;
   uint32_t max_layers = max_layers_lim;
   VkSampleCountFlags samples = VK_SAMPLE_COUNT_1_BIT;

   switch (pImageFormatInfo->type) {
   case VK_IMAGE_TYPE_1D:
      max_ext = (VkExtent3D){ max_dim_2d, 1, 1 };
      break;
   case VK_IMAGE_TYPE_2D:
      max_ext = (VkExtent3D){ max_dim_2d, max_dim_2d, 1 };
      if (pImageFormatInfo->tiling == VK_IMAGE_TILING_OPTIMAL &&
          !(pImageFormatInfo->flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) &&
          !(usage2 & VK_IMAGE_USAGE_STORAGE_BIT) &&
          (is_color_att || is_ds_fmt)) {
         VkSampleCountFlags dev_samples = is_ds_fmt
            ? pdev->props.limits.framebufferDepthSampleCounts
            : pdev->props.limits.framebufferColorSampleCounts;
         samples = dev_samples ? (dev_samples | VK_SAMPLE_COUNT_1_BIT)
                               : (VK_SAMPLE_COUNT_1_BIT | VK_SAMPLE_COUNT_4_BIT);
      }
      break;
   case VK_IMAGE_TYPE_3D:
      max_ext = (VkExtent3D){ max_dim_3d, max_dim_3d, max_dim_3d };
      max_mip = util_logbase2(max_dim_3d) + 1u;
      max_layers = 1;
      break;
   default:
      return VK_ERROR_FORMAT_NOT_SUPPORTED;
   }

   if (pImageFormatInfo->tiling == VK_IMAGE_TILING_LINEAR || is_drm_mod ||
       (ext_info && ext_info->handleType != 0)) {
      max_mip = 1;
      max_layers = 1;
      samples = VK_SAMPLE_COUNT_1_BIT;
   }

   pImageFormatProperties->imageFormatProperties = (VkImageFormatProperties){
      .maxExtent = max_ext,
      .maxMipLevels = max_mip,
      .maxArrayLayers = max_layers,
      .sampleCounts = samples,
      .maxResourceSize = UINT32_MAX,
   };

   vk_foreach_struct(sType, ext, pImageFormatProperties->pNext) {
      if (sType == VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES) {
         VkExternalImageFormatProperties *eifp = ext;
         eifp->externalMemoryProperties = ext_mem_props;
      }
   }

   return VK_SUCCESS;
}

VKAPI_ATTR void VKAPI_CALL
ks_GetPhysicalDeviceExternalSemaphoreProperties(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceExternalSemaphoreInfo *pExternalSemaphoreInfo,
   VkExternalSemaphoreProperties *pExternalSemaphoreProperties)
{
   VkSemaphoreType sem_type = VK_SEMAPHORE_TYPE_BINARY;
   vk_foreach_struct_const(sType, ext, pExternalSemaphoreInfo->pNext) {
      if (sType == VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO) {
         const VkSemaphoreTypeCreateInfo *tci = ext;
         sem_type = tci->semaphoreType;
         break;
      }
   }

   if (sem_type == VK_SEMAPHORE_TYPE_BINARY &&
       pExternalSemaphoreInfo->handleType == VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT) {
      pExternalSemaphoreProperties->exportFromImportedHandleTypes =
         VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
      pExternalSemaphoreProperties->compatibleHandleTypes =
         VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
      pExternalSemaphoreProperties->externalSemaphoreFeatures =
         VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT |
         VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT;
   } else {
      pExternalSemaphoreProperties->exportFromImportedHandleTypes = 0;
      pExternalSemaphoreProperties->compatibleHandleTypes = 0;
      pExternalSemaphoreProperties->externalSemaphoreFeatures = 0;
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_GetPhysicalDeviceExternalFenceProperties(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceExternalFenceInfo *pExternalFenceInfo,
   VkExternalFenceProperties *pExternalFenceProperties)
{
   if (pExternalFenceInfo->handleType == VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT) {
      pExternalFenceProperties->exportFromImportedHandleTypes =
         VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT;
      pExternalFenceProperties->compatibleHandleTypes =
         VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT;
      pExternalFenceProperties->externalFenceFeatures =
         VK_EXTERNAL_FENCE_FEATURE_EXPORTABLE_BIT |
         VK_EXTERNAL_FENCE_FEATURE_IMPORTABLE_BIT;
   } else {
      pExternalFenceProperties->exportFromImportedHandleTypes = 0;
      pExternalFenceProperties->compatibleHandleTypes = 0;
      pExternalFenceProperties->externalFenceFeatures = 0;
   }
}

VKAPI_ATTR void VKAPI_CALL
ks_GetPhysicalDeviceExternalBufferProperties(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceExternalBufferInfo *pExternalBufferInfo,
   VkExternalBufferProperties *pExternalBufferProperties)
{
   pExternalBufferProperties->externalMemoryProperties = (VkExternalMemoryProperties){
      .externalMemoryFeatures = 0,
      .exportFromImportedHandleTypes = 0,
      .compatibleHandleTypes = 0,
   };
}

VKAPI_ATTR void VKAPI_CALL
ks_GetPhysicalDeviceSparseImageFormatProperties2(
   VkPhysicalDevice physicalDevice,
   const VkPhysicalDeviceSparseImageFormatInfo2 *pFormatInfo,
   uint32_t *pPropertyCount,
   VkSparseImageFormatProperties2 *pProperties)
{
   *pPropertyCount = 0;
}
