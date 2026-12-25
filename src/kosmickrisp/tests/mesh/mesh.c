// SPDX-License-Identifier: MIT
// Usage: ./run.sh [case ...]
// Each case runs as a separate process in the shader build directory.
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <vulkan/vulkan.h>

#define W 256
#define H 256

#define TIMEOUT_DEFAULT 5000000000ull
#define TIMEOUT_LARGE   15000000000ull

static int
check(const char *what, VkResult result)
{
   if (result != VK_SUCCESS)
      fprintf(stderr, "%s failed (%d)\n", what, result);
   return result != VK_SUCCESS;
}

static VkShaderModule
load_module(VkDevice device, const char *name)
{
   FILE *file = fopen(name, "rb");
   if (!file) {
      perror(name);
      return VK_NULL_HANDLE;
   }
   long size;
   if (fseek(file, 0, SEEK_END) || (size = ftell(file)) <= 0 || size % 4 ||
       fseek(file, 0, SEEK_SET)) {
      fclose(file);
      return VK_NULL_HANDLE;
   }
   uint32_t *words = malloc((size_t)size);
   VkShaderModule shader = VK_NULL_HANDLE;
   if (words && fread(words, 1, (size_t)size, file) == (size_t)size) {
      VkShaderModuleCreateInfo info = {
         .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
         .codeSize = (size_t)size,
         .pCode = words,
      };
      if (check(name, vkCreateShaderModule(device, &info, NULL, &shader)))
         shader = VK_NULL_HANDLE;
   }
   free(words);
   fclose(file);
   return shader;
}

struct case_reqs {
   bool need_task;
   bool need_indirect;
   uint32_t min_indirect_count;
   bool need_count;
   bool need_compute_queue;
   bool need_clip_cull;
   bool want_clip;
   bool need_multiview;
   bool need_conditional;
   bool need_mesh_queries;
   bool want_pipeline_stats;
   bool need_draw_params;
   bool want_16bit;
   uint32_t min_task_payload;
   uint32_t min_task_shared;
   uint32_t min_mesh_shared;
   uint32_t min_mesh_out_components;
   uint32_t min_frag_in_components;
   uint32_t min_task_wg_x;
   uint32_t min_task_wg_total;
   uint32_t min_mesh_wg_x;
   uint32_t min_mesh_wg_total;
   uint32_t min_mesh_verts;
   bool need_provoking_last;
};

struct ctx {
   VkInstance instance;
   VkPhysicalDevice physical;
   VkDevice device;
   VkQueue queue;
   uint32_t family;
   VkCommandPool pool;
   VkPhysicalDeviceMemoryProperties mem;
   VkPhysicalDeviceProperties props;
   VkPhysicalDeviceMeshShaderPropertiesEXT mesh_props;
   bool has_clip;
   bool has_pipeline_stats;
   bool has_count;
   bool has_16bit;
   bool has_dynamic_provoking;
   PFN_vkCmdSetProvokingVertexModeEXT cmd_set_provoking;
   PFN_vkCmdDrawMeshTasksEXT cmd_draw_mesh;
   PFN_vkCmdDrawMeshTasksIndirectEXT cmd_draw_mesh_indirect;
   PFN_vkCmdDrawMeshTasksIndirectCountEXT cmd_draw_mesh_indirect_count;
   PFN_vkCmdBeginConditionalRenderingEXT cmd_begin_cond;
   PFN_vkCmdEndConditionalRenderingEXT cmd_end_cond;
};

struct gpu_buf {
   VkBuffer buf;
   VkDeviceMemory mem;
   void *map;
   VkDeviceSize size;
};

struct gpu_img {
   VkImage img;
   VkDeviceMemory mem;
   VkImageView view;
   uint32_t layers;
};

static int
has_extension(const VkExtensionProperties *exts, uint32_t n, const char *name)
{
   for (uint32_t i = 0; i < n; ++i)
      if (!strcmp(exts[i].extensionName, name))
         return 1;
   return 0;
}

static int
select_device(VkPhysicalDevice gpu, const struct case_reqs *r,
              uint32_t *family_out, bool *has_clip_out,
              bool *has_stats_out, bool *has_count_out, bool *has_16bit_out,
              bool *has_dynamic_provoking_out,
              VkPhysicalDeviceProperties *props_out,
              VkPhysicalDeviceMeshShaderPropertiesEXT *mesh_props_out)
{
   VkPhysicalDeviceMeshShaderPropertiesEXT mp = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_PROPERTIES_EXT,
   };
   VkPhysicalDeviceProvokingVertexPropertiesEXT pvp = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_PROPERTIES_EXT,
      .pNext = &mp,
   };
   VkPhysicalDeviceVulkan11Properties p11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES,
      .pNext = &pvp,
   };
   VkPhysicalDeviceProperties2 p2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &p11,
   };
   vkGetPhysicalDeviceProperties2(gpu, &p2);
   const VkPhysicalDeviceProperties *props = &p2.properties;

   if (props->apiVersion < VK_API_VERSION_1_3)
      return 0;
   uint32_t min_indirect = r->min_indirect_count ? r->min_indirect_count : (r->need_indirect ? 2u : 0u);
   if (min_indirect && props->limits.maxDrawIndirectCount < min_indirect)
      return 0;

   uint32_t n = 0;
   if (check("count extensions", vkEnumerateDeviceExtensionProperties(gpu, NULL, &n, NULL)))
      return -1;
   if (!n)
      return 0;
   VkExtensionProperties *exts = calloc(n, sizeof(*exts));
   if (!exts)
      return -1;
   VkResult res = vkEnumerateDeviceExtensionProperties(gpu, NULL, &n, exts);
   int has_mesh_ext = (res == VK_SUCCESS) && has_extension(exts, n, VK_EXT_MESH_SHADER_EXTENSION_NAME);
   int has_cond_ext = (res == VK_SUCCESS) && has_extension(exts, n, VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME);
   int has_pv_ext = (res == VK_SUCCESS) && has_extension(exts, n, VK_EXT_PROVOKING_VERTEX_EXTENSION_NAME);
   int has_eds3_ext = (res == VK_SUCCESS) && has_extension(exts, n, VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME);
   free(exts);
   if (check("enumerate extensions", res))
      return -1;
   if (!has_mesh_ext || (r->need_conditional && !has_cond_ext) ||
       (r->need_provoking_last && !has_pv_ext))
      return 0;

   VkPhysicalDeviceConditionalRenderingFeaturesEXT cond_feat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT,
   };
   VkPhysicalDeviceMeshShaderFeaturesEXT mesh_feat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
      .pNext = has_cond_ext ? &cond_feat : NULL,
   };
   VkPhysicalDeviceProvokingVertexFeaturesEXT pv_feat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT,
   };
   if (has_pv_ext) {
      pv_feat.pNext = mesh_feat.pNext;
      mesh_feat.pNext = &pv_feat;
   }
   VkPhysicalDeviceExtendedDynamicState3FeaturesEXT eds3_feat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT,
   };
   if (has_eds3_ext) {
      eds3_feat.pNext = mesh_feat.pNext;
      mesh_feat.pNext = &eds3_feat;
   }
   VkPhysicalDeviceVulkan11Features v11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = &mesh_feat,
   };
   VkPhysicalDeviceVulkan12Features v12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &v11,
   };
   VkPhysicalDeviceVulkan13Features v13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &v12,
   };
   VkPhysicalDeviceFeatures2 f2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &v13,
   };
   vkGetPhysicalDeviceFeatures2(gpu, &f2);

   if (!mesh_feat.meshShader ||
       (r->need_task && !mesh_feat.taskShader) ||
       (r->need_indirect && !f2.features.multiDrawIndirect) ||
       (r->need_count && !v12.drawIndirectCount) ||
       !v13.dynamicRendering || !v13.synchronization2)
      return 0;
   if (r->need_clip_cull &&
       (!f2.features.shaderClipDistance || !f2.features.shaderCullDistance ||
        props->limits.maxClipDistances < 2 || props->limits.maxCullDistances < 2 ||
        props->limits.maxCombinedClipAndCullDistances < 4))
      return 0;
   if (r->need_multiview &&
       (!v11.multiview || !mesh_feat.multiviewMeshShader ||
        p11.maxMultiviewViewCount < 2 || mp.maxMeshMultiviewViewCount < 2))
      return 0;
   if (r->need_conditional && !cond_feat.conditionalRendering)
      return 0;
   if (r->need_mesh_queries && !mesh_feat.meshShaderQueries)
      return 0;
   if (r->need_provoking_last &&
       (!pv_feat.provokingVertexLast || !pvp.provokingVertexModePerPipeline))
      return 0;
   if (r->need_draw_params && !v11.shaderDrawParameters)
      return 0;
   if (r->min_task_payload && mp.maxTaskPayloadSize < r->min_task_payload)
      return 0;
   if (r->min_task_shared && mp.maxTaskSharedMemorySize < r->min_task_shared)
      return 0;
   if (r->min_mesh_shared && mp.maxMeshSharedMemorySize < r->min_mesh_shared)
      return 0;
   if (r->min_mesh_out_components && mp.maxMeshOutputComponents < r->min_mesh_out_components)
      return 0;
   if (r->min_frag_in_components && props->limits.maxFragmentInputComponents < r->min_frag_in_components)
      return 0;
   if (r->min_task_wg_x && mp.maxTaskWorkGroupCount[0] < r->min_task_wg_x)
      return 0;
   if (r->min_task_wg_total && mp.maxTaskWorkGroupTotalCount < r->min_task_wg_total)
      return 0;
   if (r->min_mesh_wg_x && mp.maxMeshWorkGroupCount[0] < r->min_mesh_wg_x)
      return 0;
   if (r->min_mesh_wg_total && mp.maxMeshWorkGroupTotalCount < r->min_mesh_wg_total)
      return 0;
   if (r->min_mesh_verts && mp.maxMeshOutputVertices < r->min_mesh_verts)
      return 0;

   uint32_t qn = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qn, NULL);
   VkQueueFamilyProperties *queues = calloc(qn, sizeof(*queues));
   if (!queues)
      return -1;
   vkGetPhysicalDeviceQueueFamilyProperties(gpu, &qn, queues);
   VkQueueFlags need_flags = VK_QUEUE_GRAPHICS_BIT |
                             (r->need_compute_queue ? VK_QUEUE_COMPUTE_BIT : 0u);
   uint32_t qi = 0;
   while (qi < qn && (queues[qi].queueFlags & need_flags) != need_flags)
      qi++;
   free(queues);
   if (qi == qn)
      return 0;

   printf("Device: %s\n", props->deviceName);
   *family_out = qi;
   *has_clip_out = f2.features.shaderClipDistance == VK_TRUE;
   *has_stats_out = f2.features.pipelineStatisticsQuery == VK_TRUE;
   *has_count_out = v12.drawIndirectCount == VK_TRUE;
   *has_16bit_out = f2.features.shaderInt16 == VK_TRUE &&
                    v12.shaderFloat16 == VK_TRUE &&
                    v11.storageInputOutput16 == VK_TRUE;
   *has_dynamic_provoking_out = has_pv_ext && pv_feat.provokingVertexLast == VK_TRUE &&
                                eds3_feat.extendedDynamicState3ProvokingVertexMode == VK_TRUE;
   *props_out = *props;
   *mesh_props_out = mp;
   return 1;
}

static int
init_ctx(struct ctx *c, const char *mode, const struct case_reqs *r)
{
   memset(c, 0, sizeof(*c));
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "mesh-draw",
      .apiVersion = VK_API_VERSION_1_3,
   };
   VkInstanceCreateInfo ii = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkResult res = vkCreateInstance(&ii, NULL, &c->instance);
   if (res == VK_ERROR_INCOMPATIBLE_DRIVER) {
      puts("SKIP: no compatible Vulkan driver");
      return 77;
   }
   if (check("vkCreateInstance", res))
      return 1;

   uint32_t count = 0;
   if (check("count devices", vkEnumeratePhysicalDevices(c->instance, &count, NULL)))
      return 1;
   if (!count) {
      vkDestroyInstance(c->instance, NULL);
      c->instance = VK_NULL_HANDLE;
      puts("SKIP: no Vulkan device");
      return 77;
   }
   VkPhysicalDevice *devs = calloc(count, sizeof(*devs));
   if (!devs || check("enumerate devices", vkEnumeratePhysicalDevices(c->instance, &count, devs))) {
      free(devs);
      return 1;
   }
   for (uint32_t i = 0; i < count; ++i) {
      int found = select_device(devs[i], r, &c->family, &c->has_clip,
                                &c->has_pipeline_stats, &c->has_count,
                                &c->has_16bit, &c->has_dynamic_provoking,
                                &c->props, &c->mesh_props);
      if (found < 0) {
         free(devs);
         return 1;
      }
      if (found) {
         c->physical = devs[i];
         break;
      }
   }
   free(devs);
   if (!c->physical) {
      vkDestroyInstance(c->instance, NULL);
      c->instance = VK_NULL_HANDLE;
      printf("SKIP: no device with required Vulkan 1.3 mesh features for %s\n", mode);
      return 77;
   }

   vkGetPhysicalDeviceMemoryProperties(c->physical, &c->mem);

   float priority = 1.0f;
   VkDeviceQueueCreateInfo qi = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = c->family,
      .queueCount = 1,
      .pQueuePriorities = &priority,
   };

   const char *exts[4];
   uint32_t ext_count = 0;
   exts[ext_count++] = VK_EXT_MESH_SHADER_EXTENSION_NAME;
   if (r->need_conditional)
      exts[ext_count++] = VK_EXT_CONDITIONAL_RENDERING_EXTENSION_NAME;
   const bool dynamic_provoking = r->need_provoking_last && c->has_dynamic_provoking;
   if (r->need_provoking_last)
      exts[ext_count++] = VK_EXT_PROVOKING_VERTEX_EXTENSION_NAME;
   if (dynamic_provoking)
      exts[ext_count++] = VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME;

   VkPhysicalDeviceConditionalRenderingFeaturesEXT cond_feat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT,
      .conditionalRendering = r->need_conditional ? VK_TRUE : VK_FALSE,
   };
   VkPhysicalDeviceMeshShaderFeaturesEXT mesh_feat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT,
      .pNext = r->need_conditional ? &cond_feat : NULL,
      .taskShader = r->need_task ? VK_TRUE : VK_FALSE,
      .meshShader = VK_TRUE,
      .multiviewMeshShader = r->need_multiview ? VK_TRUE : VK_FALSE,
      .meshShaderQueries = r->need_mesh_queries ? VK_TRUE : VK_FALSE,
   };
   VkPhysicalDeviceProvokingVertexFeaturesEXT pv_feat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT,
      .pNext = mesh_feat.pNext,
      .provokingVertexLast = VK_TRUE,
   };
   if (r->need_provoking_last)
      mesh_feat.pNext = &pv_feat;
   VkPhysicalDeviceExtendedDynamicState3FeaturesEXT eds3_feat = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT,
      .pNext = mesh_feat.pNext,
      .extendedDynamicState3ProvokingVertexMode = VK_TRUE,
   };
   if (dynamic_provoking)
      mesh_feat.pNext = &eds3_feat;
   VkPhysicalDeviceVulkan11Features v11 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES,
      .pNext = &mesh_feat,
      .storageInputOutput16 = (r->want_16bit && c->has_16bit) ? VK_TRUE : VK_FALSE,
      .multiview = r->need_multiview ? VK_TRUE : VK_FALSE,
      .shaderDrawParameters = r->need_draw_params ? VK_TRUE : VK_FALSE,
   };
   VkPhysicalDeviceVulkan12Features v12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &v11,
      .shaderFloat16 = (r->want_16bit && c->has_16bit) ? VK_TRUE : VK_FALSE,
      .drawIndirectCount = r->need_count ? VK_TRUE : VK_FALSE,
   };
   VkPhysicalDeviceVulkan13Features v13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &v12,
      .dynamicRendering = VK_TRUE,
      .synchronization2 = VK_TRUE,
   };
   VkPhysicalDeviceFeatures enabled = {
      .multiDrawIndirect = r->need_indirect ? VK_TRUE : VK_FALSE,
      .shaderClipDistance = (r->need_clip_cull || (r->want_clip && c->has_clip)) ? VK_TRUE : VK_FALSE,
      .shaderCullDistance = r->need_clip_cull ? VK_TRUE : VK_FALSE,
      .shaderInt16 = (r->want_16bit && c->has_16bit) ? VK_TRUE : VK_FALSE,
      .pipelineStatisticsQuery = (r->want_pipeline_stats && c->has_pipeline_stats) ? VK_TRUE : VK_FALSE,
   };
   VkDeviceCreateInfo di = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &v13,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qi,
      .enabledExtensionCount = ext_count,
      .ppEnabledExtensionNames = exts,
      .pEnabledFeatures = &enabled,
   };
   if (check("vkCreateDevice", vkCreateDevice(c->physical, &di, NULL, &c->device)))
      return 1;
   vkGetDeviceQueue(c->device, c->family, 0, &c->queue);

   c->cmd_draw_mesh = (PFN_vkCmdDrawMeshTasksEXT)vkGetDeviceProcAddr(
      c->device, "vkCmdDrawMeshTasksEXT");
   c->cmd_draw_mesh_indirect = (PFN_vkCmdDrawMeshTasksIndirectEXT)vkGetDeviceProcAddr(
      c->device, "vkCmdDrawMeshTasksIndirectEXT");
   c->cmd_draw_mesh_indirect_count = (PFN_vkCmdDrawMeshTasksIndirectCountEXT)vkGetDeviceProcAddr(
      c->device, "vkCmdDrawMeshTasksIndirectCountEXT");
   if (r->need_conditional) {
      c->cmd_begin_cond = (PFN_vkCmdBeginConditionalRenderingEXT)vkGetDeviceProcAddr(
         c->device, "vkCmdBeginConditionalRenderingEXT");
      c->cmd_end_cond = (PFN_vkCmdEndConditionalRenderingEXT)vkGetDeviceProcAddr(
         c->device, "vkCmdEndConditionalRenderingEXT");
      if (!c->cmd_begin_cond || !c->cmd_end_cond) {
         fprintf(stderr, "missing conditional rendering entry points\n");
         return 1;
      }
   }
   if (dynamic_provoking) {
      c->cmd_set_provoking = (PFN_vkCmdSetProvokingVertexModeEXT)vkGetDeviceProcAddr(
         c->device, "vkCmdSetProvokingVertexModeEXT");
      if (!c->cmd_set_provoking) {
         fprintf(stderr, "missing vkCmdSetProvokingVertexModeEXT\n");
         return 1;
      }
   }
   if (!c->cmd_draw_mesh || (r->need_indirect && !c->cmd_draw_mesh_indirect) ||
       (r->need_count && !c->cmd_draw_mesh_indirect_count)) {
      fprintf(stderr, "missing mesh entry point for %s\n", mode);
      return 1;
   }

   VkCommandPoolCreateInfo pi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = c->family,
   };
   if (check("vkCreateCommandPool", vkCreateCommandPool(c->device, &pi, NULL, &c->pool)))
      return 1;
   return 0;
}

static void
fini_ctx(struct ctx *c)
{
   if (c->device) {
      if (c->pool)
         vkDestroyCommandPool(c->device, c->pool, NULL);
      vkDestroyDevice(c->device, NULL);
   }
   if (c->instance)
      vkDestroyInstance(c->instance, NULL);
}

static uint32_t
find_mem_type(const struct ctx *c, uint32_t bits, VkMemoryPropertyFlags needed)
{
   for (uint32_t i = 0; i < c->mem.memoryTypeCount; ++i) {
      if ((bits & (1u << i)) && (c->mem.memoryTypes[i].propertyFlags & needed) == needed)
         return i;
   }
   return UINT32_MAX;
}

static int
create_buf(const struct ctx *c, VkDeviceSize size, VkBufferUsageFlags usage,
           bool host_visible, struct gpu_buf *out)
{
   memset(out, 0, sizeof(*out));
   out->size = size;
   VkBufferCreateInfo bi = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = size,
      .usage = usage,
   };
   if (check("vkCreateBuffer", vkCreateBuffer(c->device, &bi, NULL, &out->buf)))
      return 1;
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(c->device, out->buf, &req);
   VkMemoryPropertyFlags props = host_visible
      ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
      : 0u;
   uint32_t idx = find_mem_type(c, req.memoryTypeBits, props);
   if (idx == UINT32_MAX) {
      fprintf(stderr, "no matching memory type for buffer\n");
      return 1;
   }
   VkMemoryAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = idx,
   };
   if (check("vkAllocateMemory(buf)", vkAllocateMemory(c->device, &ai, NULL, &out->mem)) ||
       check("vkBindBufferMemory", vkBindBufferMemory(c->device, out->buf, out->mem, 0)))
      return 1;
   if (host_visible && check("vkMapMemory", vkMapMemory(c->device, out->mem, 0, VK_WHOLE_SIZE, 0, &out->map)))
      return 1;
   return 0;
}

static void
destroy_buf(const struct ctx *c, struct gpu_buf *b)
{
   if (b->map)
      vkUnmapMemory(c->device, b->mem);
   if (b->buf)
      vkDestroyBuffer(c->device, b->buf, NULL);
   if (b->mem)
      vkFreeMemory(c->device, b->mem, NULL);
   memset(b, 0, sizeof(*b));
}

static int
create_target(const struct ctx *c, uint32_t layers, struct gpu_img *out)
{
   memset(out, 0, sizeof(*out));
   out->layers = layers;
   VkImageCreateInfo ii = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_B8G8R8A8_UNORM,
      .extent = { W, H, 1 },
      .mipLevels = 1,
      .arrayLayers = layers,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
   };
   if (check("vkCreateImage", vkCreateImage(c->device, &ii, NULL, &out->img)))
      return 1;
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(c->device, out->img, &req);
   uint32_t idx = find_mem_type(c, req.memoryTypeBits, 0u);
   if (idx == UINT32_MAX)
      return 1;
   VkMemoryAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = idx,
   };
   if (check("vkAllocateMemory(img)", vkAllocateMemory(c->device, &ai, NULL, &out->mem)) ||
       check("vkBindImageMemory", vkBindImageMemory(c->device, out->img, out->mem, 0)))
      return 1;
   VkImageViewCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = out->img,
      .viewType = layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D,
      .format = ii.format,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers },
   };
   if (check("vkCreateImageView", vkCreateImageView(c->device, &vi, NULL, &out->view)))
      return 1;
   return 0;
}

static void
destroy_target(const struct ctx *c, struct gpu_img *img)
{
   if (img->view)
      vkDestroyImageView(c->device, img->view, NULL);
   if (img->img)
      vkDestroyImage(c->device, img->img, NULL);
   if (img->mem)
      vkFreeMemory(c->device, img->mem, NULL);
   memset(img, 0, sizeof(*img));
}

struct ssbo_desc {
   VkDescriptorSetLayout dsl;
   VkDescriptorPool pool;
   VkDescriptorSet set;
};

static int
create_ssbo_desc(const struct ctx *c, VkBuffer buf, VkDeviceSize size, struct ssbo_desc *out)
{
   memset(out, 0, sizeof(*out));
   VkDescriptorSetLayoutBinding bind = {
      .binding = 0,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .descriptorCount = 1,
      .stageFlags = VK_SHADER_STAGE_ALL,
   };
   VkDescriptorSetLayoutCreateInfo dli = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
      .bindingCount = 1,
      .pBindings = &bind,
   };
   if (check("vkCreateDescriptorSetLayout", vkCreateDescriptorSetLayout(c->device, &dli, NULL, &out->dsl)))
      return 1;
   VkDescriptorPoolSize ps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1 };
   VkDescriptorPoolCreateInfo dpi = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
      .maxSets = 1,
      .poolSizeCount = 1,
      .pPoolSizes = &ps,
   };
   if (check("vkCreateDescriptorPool", vkCreateDescriptorPool(c->device, &dpi, NULL, &out->pool)))
      return 1;
   VkDescriptorSetAllocateInfo dai = {
      .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
      .descriptorPool = out->pool,
      .descriptorSetCount = 1,
      .pSetLayouts = &out->dsl,
   };
   if (check("vkAllocateDescriptorSets", vkAllocateDescriptorSets(c->device, &dai, &out->set)))
      return 1;
   VkDescriptorBufferInfo dbi = { .buffer = buf, .offset = 0, .range = size };
   VkWriteDescriptorSet w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = out->set,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &dbi,
   };
   vkUpdateDescriptorSets(c->device, 1, &w, 0, NULL);
   return 0;
}

static void
destroy_ssbo_desc(const struct ctx *c, struct ssbo_desc *d)
{
   if (d->pool)
      vkDestroyDescriptorPool(c->device, d->pool, NULL);
   if (d->dsl)
      vkDestroyDescriptorSetLayout(c->device, d->dsl, NULL);
   memset(d, 0, sizeof(*d));
}

static int
create_layout(const struct ctx *c, VkDescriptorSetLayout dsl,
              uint32_t push_size, VkShaderStageFlags push_stages,
              VkPipelineLayout *out)
{
   VkPushConstantRange pcr = {
      .stageFlags = push_stages,
      .offset = 0,
      .size = push_size,
   };
   VkPipelineLayoutCreateInfo li = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
      .setLayoutCount = dsl ? 1u : 0u,
      .pSetLayouts = dsl ? &dsl : NULL,
      .pushConstantRangeCount = push_size ? 1u : 0u,
      .pPushConstantRanges = push_size ? &pcr : NULL,
   };
   return check("vkCreatePipelineLayout", vkCreatePipelineLayout(c->device, &li, NULL, out));
}

enum provoking {
   PROVOKING_DEFAULT,
   PROVOKING_FIRST,
   PROVOKING_LAST,
   PROVOKING_DYNAMIC,
};

struct raster_state {
   enum provoking provoking;
   VkCullModeFlags cull;
   bool dynamic_viewport;
   bool vertex_lines; /* mesh_spv is a vertex shader that draws a line list */
};

static VkResult
create_pipeline_state(const struct ctx *c, VkPipelineLayout layout,
                      const char *task_spv, const char *mesh_spv,
                      const char *frag_spv, uint32_t view_mask,
                      const char *mesh_entry, const struct raster_state *state,
                      VkPipeline *out)
{
   *out = VK_NULL_HANDLE;
   VkShaderModule tm = task_spv ? load_module(c->device, task_spv) : VK_NULL_HANDLE;
   VkShaderModule mm = mesh_spv ? load_module(c->device, mesh_spv) : VK_NULL_HANDLE;
   VkShaderModule fm = frag_spv ? load_module(c->device, frag_spv) : VK_NULL_HANDLE;
   if ((task_spv && !tm) || (mesh_spv && !mm) || (frag_spv && !fm)) {
      if (tm) vkDestroyShaderModule(c->device, tm, NULL);
      if (mm) vkDestroyShaderModule(c->device, mm, NULL);
      if (fm) vkDestroyShaderModule(c->device, fm, NULL);
      return VK_ERROR_INITIALIZATION_FAILED;
   }

   VkPipelineShaderStageCreateInfo stages[3];
   uint32_t sc = 0;
   if (tm) {
      stages[sc++] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_TASK_BIT_EXT,
         .module = tm,
         .pName = "main",
      };
   }
   if (mm) {
      stages[sc++] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = state->vertex_lines ? VK_SHADER_STAGE_VERTEX_BIT : VK_SHADER_STAGE_MESH_BIT_EXT,
         .module = mm,
         .pName = mesh_entry ? mesh_entry : "main",
      };
   }
   if (fm) {
      stages[sc++] = (VkPipelineShaderStageCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
         .module = fm,
         .pName = "main",
      };
   }

   VkViewport vp = { 0, 0, W, H, 0, 1 };
   VkRect2D scis = { { 0, 0 }, { W, H } };
   VkPipelineViewportStateCreateInfo vps = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1,
      .pViewports = &vp,
      .scissorCount = 1,
      .pScissors = &scis,
   };
   VkPipelineRasterizationProvokingVertexStateCreateInfoEXT pv = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT,
      .provokingVertexMode = state->provoking == PROVOKING_LAST
                                ? VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT
                                : VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT,
   };
   VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .pNext = state->provoking != PROVOKING_DEFAULT ? &pv : NULL,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = state->cull,
      .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .lineWidth = 1.0f,
   };
   VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   VkPipelineColorBlendAttachmentState ba = { .colorWriteMask = 0xf };
   VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1,
      .pAttachments = &ba,
   };
   VkFormat fmt = VK_FORMAT_B8G8R8A8_UNORM;
   VkPipelineRenderingCreateInfo ri = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .viewMask = view_mask,
      .colorAttachmentCount = 1,
      .pColorAttachmentFormats = &fmt,
   };
   VkDynamicState dynamic[2];
   VkPipelineDynamicStateCreateInfo dyn = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .pDynamicStates = dynamic,
   };
   if (state->dynamic_viewport)
      dynamic[dyn.dynamicStateCount++] = VK_DYNAMIC_STATE_VIEWPORT;
   if (state->provoking == PROVOKING_DYNAMIC)
      dynamic[dyn.dynamicStateCount++] = VK_DYNAMIC_STATE_PROVOKING_VERTEX_MODE_EXT;
   VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
   };
   VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_LINE_LIST,
   };
   VkGraphicsPipelineCreateInfo pi = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &ri,
      .stageCount = sc,
      .pStages = stages,
      .pVertexInputState = state->vertex_lines ? &vi : NULL,
      .pInputAssemblyState = state->vertex_lines ? &ia : NULL,
      .pViewportState = &vps,
      .pRasterizationState = &rs,
      .pMultisampleState = &ms,
      .pColorBlendState = &cb,
      .pDynamicState = dyn.dynamicStateCount ? &dyn : NULL,
      .layout = layout,
   };
   VkResult res = vkCreateGraphicsPipelines(c->device, VK_NULL_HANDLE, 1, &pi, NULL, out);
   if (tm) vkDestroyShaderModule(c->device, tm, NULL);
   if (mm) vkDestroyShaderModule(c->device, mm, NULL);
   if (fm) vkDestroyShaderModule(c->device, fm, NULL);
   return res;
}

static VkResult
create_mesh_pipeline_raw(const struct ctx *c, VkPipelineLayout layout,
                         const char *task_spv, const char *mesh_spv,
                         const char *frag_spv, uint32_t view_mask,
                         const char *mesh_entry, VkPipeline *out)
{
   const struct raster_state state = { .cull = VK_CULL_MODE_NONE };
   return create_pipeline_state(c, layout, task_spv, mesh_spv, frag_spv,
                                view_mask, mesh_entry, &state, out);
}

static int
create_mesh_pipeline(const struct ctx *c, VkPipelineLayout layout,
                     const char *task_spv, const char *mesh_spv,
                     const char *frag_spv, uint32_t view_mask, VkPipeline *out)
{
   return check("vkCreateGraphicsPipelines(mesh)",
                create_mesh_pipeline_raw(c, layout, task_spv, mesh_spv, frag_spv,
                                         view_mask, "main", out));
}

static int
create_compute_pipeline(const struct ctx *c, VkPipelineLayout layout,
                        const char *comp_spv, VkPipeline *out)
{
   VkShaderModule cm = load_module(c->device, comp_spv);
   if (!cm)
      return 1;
   VkComputePipelineCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
      .stage = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_COMPUTE_BIT,
         .module = cm,
         .pName = "main",
      },
      .layout = layout,
   };
   VkResult res = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, out);
   vkDestroyShaderModule(c->device, cm, NULL);
   return check("vkCreateComputePipelines", res);
}

static void
cmd_mem_barrier(VkCommandBuffer cmd,
                VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access)
{
   VkMemoryBarrier2 mb = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
      .srcStageMask = src_stage,
      .srcAccessMask = src_access,
      .dstStageMask = dst_stage,
      .dstAccessMask = dst_access,
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .memoryBarrierCount = 1,
      .pMemoryBarriers = &mb,
   };
   vkCmdPipelineBarrier2(cmd, &dep);
}

static void
cmd_img_barrier(VkCommandBuffer cmd, const struct gpu_img *img,
                VkPipelineStageFlags2 src_stage, VkAccessFlags2 src_access,
                VkPipelineStageFlags2 dst_stage, VkAccessFlags2 dst_access,
                VkImageLayout old_layout, VkImageLayout new_layout)
{
   VkImageMemoryBarrier2 ib = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = src_stage,
      .srcAccessMask = src_access,
      .dstStageMask = dst_stage,
      .dstAccessMask = dst_access,
      .oldLayout = old_layout,
      .newLayout = new_layout,
      .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
      .image = img->img,
      .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, img->layers },
   };
   VkDependencyInfo dep = {
      .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
      .imageMemoryBarrierCount = 1,
      .pImageMemoryBarriers = &ib,
   };
   vkCmdPipelineBarrier2(cmd, &dep);
}

static void
cmd_begin_pass(VkCommandBuffer cmd, const struct gpu_img *img,
               VkAttachmentLoadOp load_op, uint32_t view_mask)
{
   VkRenderingAttachmentInfo col = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO,
      .imageView = img->view,
      .imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
      .loadOp = load_op,
      .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
      .clearValue.color.float32 = { 0.0f, 0.0f, 0.0f, 1.0f },
   };
   VkRenderingInfo ri = {
      .sType = VK_STRUCTURE_TYPE_RENDERING_INFO,
      .renderArea = { { 0, 0 }, { W, H } },
      .layerCount = 1,
      .viewMask = view_mask,
      .colorAttachmentCount = 1,
      .pColorAttachments = &col,
   };
   vkCmdBeginRendering(cmd, &ri);
}

static void
cmd_copy_readback(VkCommandBuffer cmd, const struct gpu_img *img, VkBuffer dst)
{
   cmd_img_barrier(cmd, img,
                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COPY_BIT,
                   VK_ACCESS_2_TRANSFER_READ_BIT,
                   VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                   VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
   VkBufferImageCopy region = {
      .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, img->layers },
      .imageExtent = { W, H, 1 },
   };
   vkCmdCopyImageToBuffer(cmd, img->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          dst, 1, &region);
   cmd_mem_barrier(cmd,
                   VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                   VK_ACCESS_2_MEMORY_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_HOST_BIT,
                   VK_ACCESS_2_HOST_READ_BIT);
}

static int
alloc_cmd(const struct ctx *c, VkCommandBuffer *cmd)
{
   VkCommandBufferAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = c->pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   return check("vkAllocateCommandBuffers", vkAllocateCommandBuffers(c->device, &ai, cmd));
}

static int
submit_wait(const struct ctx *c, VkCommandBuffer cmd, uint64_t timeout_ns)
{
   VkFenceCreateInfo fi = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
   VkFence fence = VK_NULL_HANDLE;
   if (check("vkCreateFence", vkCreateFence(c->device, &fi, NULL, &fence)))
      return 1;
   VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   };
   int err = check("vkQueueSubmit", vkQueueSubmit(c->queue, 1, &si, fence)) ||
             check("vkWaitForFences", vkWaitForFences(c->device, 1, &fence, VK_TRUE, timeout_ns));
   vkDestroyFence(c->device, fence, NULL);
   return err;
}

/* Vertices lie on integer coordinates. The two sloping edges have even
 * slopes, so no pixel centre lies on an edge. Use doubled coordinates. */
static int
compare_tri(const uint8_t *pixels, int task, int skip)
{
   unsigned errors = 0;
   for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
         int left = task && x < W / 2;
         int centre = task ? (left ? W / 4 : 3 * W / 4) : W / 2;
         int dx = abs(2 * x + 1 - 2 * centre);
         int inside = !skip && y >= H / 8 && (task ? 4 : 2) * dx < 2 * (7 * H / 8) - (2 * y + 1);
         uint8_t expected[4] = { 0, inside && left ? 255 : 0, inside && !left ? 255 : 0, 255 };
         const uint8_t *actual = pixels + 4 * (y * W + x);
         if (!memcmp(expected, actual, 4))
            continue;
         if (++errors == 1)
            fprintf(stderr, "first difference at %d,%d: BGRA %u,%u,%u,%u, expected %u,%u,%u,%u\n",
                    x, y, actual[0], actual[1], actual[2], actual[3], expected[0], expected[1],
                    expected[2], expected[3]);
      }
   }
   printf("%u of %u pixels differ\n", errors, W * H);
   return errors != 0;
}

static int
compare_centered_color(const uint8_t *pixels, uint8_t eb, uint8_t eg, uint8_t er, const char *label)
{
   unsigned errors = 0;
   for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
         int dx = abs(2 * x + 1 - W);
         int inside = y >= H / 8 && 2 * dx < 2 * (7 * H / 8) - (2 * y + 1);
         uint8_t expected[4] = { inside ? eb : 0, inside ? eg : 0, inside ? er : 0, 255 };
         const uint8_t *actual = pixels + 4 * (y * W + x);
         if (!memcmp(expected, actual, 4))
            continue;
         if (++errors == 1)
            fprintf(stderr, "%s: first diff at %d,%d: BGRA %u,%u,%u,%u, expected %u,%u,%u,%u\n",
                    label, x, y, actual[0], actual[1], actual[2], actual[3],
                    expected[0], expected[1], expected[2], expected[3]);
      }
   }
   printf("%s: %u of %u pixels differ\n", label, errors, W * H);
   return errors != 0;
}

static int
compare_clip_cull(const uint8_t *pixels)
{
   unsigned errors = 0;
   for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
         int left = x < W / 2;
         int centre = W / 4;
         int dx = abs(2 * x + 1 - 2 * centre);
         int inside_left = left && y >= H / 2 && 4 * dx < 2 * (7 * H / 8) - (2 * y + 1);
         uint8_t expected[4] = { 0, inside_left ? 255 : 0, 0, 255 };
         const uint8_t *actual = pixels + 4 * (y * W + x);
         if (!memcmp(expected, actual, 4))
            continue;
         if (++errors == 1)
            fprintf(stderr, "clip-cull: first diff at %d,%d: BGRA %u,%u,%u,%u, expected %u,%u,%u,%u\n",
                    x, y, actual[0], actual[1], actual[2], actual[3],
                    expected[0], expected[1], expected[2], expected[3]);
      }
   }
   printf("%u of %u pixels differ\n", errors, W * H);
   return errors != 0;
}

static int
compare_quads(const uint8_t *pixels)
{
   unsigned errors = 0;
   for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
         uint8_t expected[4] = { 0, 0, 0, 255 };
         if (x >= 16 && x < 112 && y >= 16 && y < 112) {
            expected[2] = 255; /* TL: red (mesh-only) */
         } else if (x >= 144 && x < 240 && y >= 16 && y < 112) {
            expected[1] = 255; /* TR: green (vertex + VBO) */
         } else if (x >= 16 && x < 112 && y >= 144 && y < 240) {
            expected[0] = 255; /* BL: blue (task + mesh) */
         } else if (x >= 144 && x < 240 && y >= 144 && y < 240) {
            expected[1] = 255; /* BR: yellow (mesh-only) */
            expected[2] = 255;
         }
         const uint8_t *actual = pixels + 4 * (y * W + x);
         if (!memcmp(expected, actual, 4))
            continue;
         if (++errors == 1)
            fprintf(stderr, "pipeline-switch: first diff at %d,%d: BGRA %u,%u,%u,%u, expected %u,%u,%u,%u\n",
                    x, y, actual[0], actual[1], actual[2], actual[3],
                    expected[0], expected[1], expected[2], expected[3]);
      }
   }
   printf("%u of %u pixels differ\n", errors, W * H);
   return errors != 0;
}

/* ---------- Existing 5 basic modes: direct, indirect, count, count-skip, task ---------- */

static int
run_basic(const char *mode)
{
   int task_mode = !strcmp(mode, "task");
   int indirect = !task_mode && strcmp(mode, "direct") != 0;
   int count_mode = !strcmp(mode, "count") || !strcmp(mode, "count-skip");
   int skip = !strcmp(mode, "count-skip");

   struct case_reqs r = {
      .need_task = task_mode != 0,
      .need_indirect = indirect != 0,
      .need_count = count_mode != 0,
   };
   struct ctx c;
   int rc = init_ctx(&c, mode, &r);
   if (rc != 0)
      return rc;

   int failed = 1;
   struct gpu_img img = {0};
   struct gpu_buf buf = {0};
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkPipeline pipe = VK_NULL_HANDLE;
   VkCommandBuffer cmd = VK_NULL_HANDLE;

   const VkDeviceSize args_offset = W * H * 4 + 16;
   uint32_t args[] = { 0, 1, 1, 0, 1, 1, 1, 0, skip ? 1u : 2u };

   if (create_target(&c, 1, &img) ||
       create_buf(&c, args_offset + sizeof(args),
                  VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                  true, &buf) ||
       create_layout(&c, VK_NULL_HANDLE, 0, 0, &layout) ||
       create_mesh_pipeline(&c, layout, task_mode ? "emit.task.spv" : NULL,
                            task_mode ? "payload.mesh.spv" : "triangle.mesh.spv",
                            "triangle.frag.spv", 0, &pipe) ||
       alloc_cmd(&c, &cmd))
      goto out;

   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   if (check("vkBeginCommandBuffer", vkBeginCommandBuffer(cmd, &bi)))
      goto out;
   if (indirect) {
      vkCmdUpdateBuffer(cmd, buf.buf, args_offset, sizeof(args), args);
      cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                      VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
   }
   cmd_img_barrier(cmd, &img, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
   cmd_begin_pass(cmd, &img, VK_ATTACHMENT_LOAD_OP_CLEAR, 0);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   if (count_mode)
      c.cmd_draw_mesh_indirect_count(cmd, buf.buf, args_offset, buf.buf, args_offset + 32, 2, 16);
   else if (indirect)
      c.cmd_draw_mesh_indirect(cmd, buf.buf, args_offset, 2, 16);
   else
      c.cmd_draw_mesh(cmd, 1, 1, 1);
   vkCmdEndRendering(cmd);
   cmd_copy_readback(cmd, &img, buf.buf);
   if (check("vkEndCommandBuffer", vkEndCommandBuffer(cmd)) ||
       submit_wait(&c, cmd, TIMEOUT_DEFAULT))
      goto out;

   failed = compare_tri((const uint8_t *)buf.map, task_mode, skip);

out:
   if (pipe) vkDestroyPipeline(c.device, pipe, NULL);
   if (layout) vkDestroyPipelineLayout(c.device, layout, NULL);
   destroy_buf(&c, &buf);
   destroy_target(&c, &img);
   fini_ctx(&c);
   return failed;
}

/* ---------- compute-barrier: Compute -> Indirect+Task+Mesh -> Compute ---------- */

struct barrier_ssbo {
   uint32_t cmd_x, cmd_y, cmd_z, cmd_pad;
   uint32_t colour[2];
   uint32_t sentinel;
   uint32_t mesh_ack;
   uint32_t verify_ok;
};

static int
run_compute_barrier(void)
{
   struct case_reqs r = {
      .need_task = true,
      .need_indirect = true,
      .min_indirect_count = 1,
      .need_compute_queue = true,
   };
   struct ctx c;
   int rc = init_ctx(&c, "compute-barrier", &r);
   if (rc != 0)
      return rc;

   int failed = 1;
   struct gpu_img img = {0};
   struct gpu_buf readback = {0}, ssbo = {0};
   struct ssbo_desc desc = {0};
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkPipeline gen_pipe = VK_NULL_HANDLE, mesh_pipe = VK_NULL_HANDLE, ver_pipe = VK_NULL_HANDLE;
   VkCommandBuffer cmd = VK_NULL_HANDLE;

   if (create_target(&c, 1, &img) ||
       create_buf(&c, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &readback) ||
       create_buf(&c, sizeof(struct barrier_ssbo),
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                  true, &ssbo) ||
       create_ssbo_desc(&c, ssbo.buf, sizeof(struct barrier_ssbo), &desc) ||
       create_layout(&c, desc.dsl, 0, 0, &layout) ||
       create_compute_pipeline(&c, layout, "compute_gen.comp.spv", &gen_pipe) ||
       create_mesh_pipeline(&c, layout, "barrier.task.spv", "barrier.mesh.spv",
                            "triangle.frag.spv", 0, &mesh_pipe) ||
       create_compute_pipeline(&c, layout, "compute_verify.comp.spv", &ver_pipe) ||
       alloc_cmd(&c, &cmd))
      goto out;

   memset(ssbo.map, 0, sizeof(struct barrier_ssbo));

   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   if (check("vkBeginCommandBuffer", vkBeginCommandBuffer(cmd, &bi)))
      goto out;

   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gen_pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &desc.set, 0, NULL);
   vkCmdDispatch(cmd, 1, 1, 1);

   cmd_mem_barrier(cmd,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT |
                   VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT |
                   VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT,
                   VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT);

   cmd_img_barrier(cmd, &img, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
   cmd_begin_pass(cmd, &img, VK_ATTACHMENT_LOAD_OP_CLEAR, 0);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mesh_pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &desc.set, 0, NULL);
   c.cmd_draw_mesh_indirect(cmd, ssbo.buf, 0, 1, 16);
   vkCmdEndRendering(cmd);

   cmd_mem_barrier(cmd,
                   VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT, VK_ACCESS_2_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ver_pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &desc.set, 0, NULL);
   vkCmdDispatch(cmd, 1, 1, 1);

   cmd_copy_readback(cmd, &img, readback.buf);
   if (check("vkEndCommandBuffer", vkEndCommandBuffer(cmd)) ||
       submit_wait(&c, cmd, TIMEOUT_DEFAULT))
      goto out;

   const struct barrier_ssbo *res = (const struct barrier_ssbo *)ssbo.map;
   int pix_err = compare_tri((const uint8_t *)readback.map, 1, 0);
   if (res->mesh_ack != 0x00c0ffeeu || res->verify_ok != 1u) {
      fprintf(stderr, "compute-barrier: mesh_ack=0x%08x (want 0x00c0ffee), verify_ok=%u (want 1)\n",
              res->mesh_ack, res->verify_ok);
      goto out;
   }
   failed = pix_err;

out:
   if (ver_pipe) vkDestroyPipeline(c.device, ver_pipe, NULL);
   if (mesh_pipe) vkDestroyPipeline(c.device, mesh_pipe, NULL);
   if (gen_pipe) vkDestroyPipeline(c.device, gen_pipe, NULL);
   if (layout) vkDestroyPipelineLayout(c.device, layout, NULL);
   destroy_ssbo_desc(&c, &desc);
   destroy_buf(&c, &ssbo);
   destroy_buf(&c, &readback);
   destroy_target(&c, &img);
   fini_ctx(&c);
   return failed;
}

/* ---------- task-side-effects: exact once-per-workgroup SSBO & payload atomics ---------- */

struct side_effects_ssbo {
   uint32_t mx, my;
   uint32_t task_groups;
   uint32_t task_invocations;
   uint32_t mesh_groups;
   uint32_t payload_ok;
   uint32_t color_mode;
   uint32_t pad0;
   uint32_t seen[64];
};

static int
run_task_side_effects(void)
{
   struct case_reqs r = { .need_task = true };
   struct ctx c;
   int rc = init_ctx(&c, "task-side-effects", &r);
   if (rc != 0)
      return rc;

   int failed = 1;
   struct gpu_img img = {0};
   struct gpu_buf readback = {0}, ssbo = {0};
   struct ssbo_desc desc = {0};
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkPipeline pipe = VK_NULL_HANDLE;
   VkCommandBuffer cmd = VK_NULL_HANDLE;

   if (create_target(&c, 1, &img) ||
       create_buf(&c, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &readback) ||
       create_buf(&c, sizeof(struct side_effects_ssbo), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                  true, &ssbo) ||
       create_ssbo_desc(&c, ssbo.buf, sizeof(struct side_effects_ssbo), &desc) ||
       create_layout(&c, desc.dsl, 0, 0, &layout) ||
       create_mesh_pipeline(&c, layout, "side_effects.task.spv", "side_effects.mesh.spv",
                            "triangle.frag.spv", 0, &pipe) ||
       alloc_cmd(&c, &cmd))
      goto out;

   struct side_effects_ssbo *s = (struct side_effects_ssbo *)ssbo.map;
   memset(s, 0, sizeof(*s));
   s->mx = 3;
   s->my = 2;
   s->color_mode = 0;

   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   if (check("vkBeginCommandBuffer", vkBeginCommandBuffer(cmd, &bi)))
      goto out;
   cmd_img_barrier(cmd, &img, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
   cmd_begin_pass(cmd, &img, VK_ATTACHMENT_LOAD_OP_CLEAR, 0);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &desc.set, 0, NULL);
   c.cmd_draw_mesh(cmd, 16, 2, 1); /* 32 task groups * 4 invs = 128; 32 * 6 = 192 mesh groups */
   vkCmdEndRendering(cmd);
   cmd_copy_readback(cmd, &img, readback.buf);
   if (check("vkEndCommandBuffer", vkEndCommandBuffer(cmd)) ||
       submit_wait(&c, cmd, TIMEOUT_DEFAULT))
      goto out;

   int pix_err = compare_tri((const uint8_t *)readback.map, 0, 0);
   int ssbo_err = 0;
   if (s->task_groups != 32u || s->task_invocations != 128u ||
       s->mesh_groups != 192u || s->payload_ok != 192u) {
      fprintf(stderr, "task-side-effects: task_groups=%u (32) invs=%u (128) mesh=%u (192) payload_ok=%u (192)\n",
              s->task_groups, s->task_invocations, s->mesh_groups, s->payload_ok);
      ssbo_err = 1;
   }
   for (uint32_t i = 0; i < 64; ++i) {
      uint32_t want = i < 32u ? 1u : 0u;
      if (s->seen[i] != want) {
         fprintf(stderr, "task-side-effects: seen[%u]=%u (want %u)\n", i, s->seen[i], want);
         ssbo_err = 1;
         break;
      }
   }
   failed = pix_err || ssbo_err;

out:
   if (pipe) vkDestroyPipeline(c.device, pipe, NULL);
   if (layout) vkDestroyPipelineLayout(c.device, layout, NULL);
   destroy_ssbo_desc(&c, &desc);
   destroy_buf(&c, &ssbo);
   destroy_buf(&c, &readback);
   destroy_target(&c, &img);
   fini_ctx(&c);
   return failed;
}

/* ---------- payload16k: exact 16384-byte taskPayloadSharedEXT across 4 task groups ---------- */

struct payload16k_ssbo {
   uint32_t ok_groups;
   uint32_t err_groups;
};

static int
run_payload16k(void)
{
   struct case_reqs r = {
      .need_task = true,
      .min_task_payload = 16384,
      .min_mesh_shared = 128,
   };
   struct ctx c;
   int rc = init_ctx(&c, "payload16k", &r);
   if (rc != 0)
      return rc;

   int failed = 1;
   struct gpu_img img = {0};
   struct gpu_buf readback = {0}, ssbo = {0};
   struct ssbo_desc desc = {0};
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkPipeline pipe = VK_NULL_HANDLE;
   VkCommandBuffer cmd = VK_NULL_HANDLE;

   if (create_target(&c, 1, &img) ||
       create_buf(&c, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &readback) ||
       create_buf(&c, sizeof(struct payload16k_ssbo), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                  true, &ssbo) ||
       create_ssbo_desc(&c, ssbo.buf, sizeof(struct payload16k_ssbo), &desc) ||
       create_layout(&c, desc.dsl, 0, 0, &layout) ||
       create_mesh_pipeline(&c, layout, "payload16k.task.spv", "payload16k.mesh.spv",
                            "triangle.frag.spv", 0, &pipe) ||
       alloc_cmd(&c, &cmd))
      goto out;

   memset(ssbo.map, 0, sizeof(struct payload16k_ssbo));

   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   if (check("vkBeginCommandBuffer", vkBeginCommandBuffer(cmd, &bi)))
      goto out;
   cmd_img_barrier(cmd, &img, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
   cmd_begin_pass(cmd, &img, VK_ATTACHMENT_LOAD_OP_CLEAR, 0);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &desc.set, 0, NULL);
   c.cmd_draw_mesh(cmd, 4, 1, 1); /* 4 task groups * 2 mesh groups = 8 checks of 16 KiB each */
   vkCmdEndRendering(cmd);
   cmd_copy_readback(cmd, &img, readback.buf);
   if (check("vkEndCommandBuffer", vkEndCommandBuffer(cmd)) ||
       submit_wait(&c, cmd, TIMEOUT_DEFAULT))
      goto out;

   const struct payload16k_ssbo *s = (const struct payload16k_ssbo *)ssbo.map;
   int pix_err = compare_tri((const uint8_t *)readback.map, 1, 0);
   if (s->ok_groups != 8u || s->err_groups != 0u) {
      fprintf(stderr, "payload16k: ok_groups=%u (want 8) err_groups=%u (want 0)\n",
              s->ok_groups, s->err_groups);
      goto out;
   }
   failed = pix_err;

out:
   if (pipe) vkDestroyPipeline(c.device, pipe, NULL);
   if (layout) vkDestroyPipelineLayout(c.device, layout, NULL);
   destroy_ssbo_desc(&c, &desc);
   destroy_buf(&c, &ssbo);
   destroy_buf(&c, &readback);
   destroy_target(&c, &img);
   fini_ctx(&c);
   return failed;
}

/* ---------- shared32k: exact 32 KiB task shared + 28 KiB mesh shared ---------- */

static int
run_shared32k(void)
{
   struct case_reqs r = {
      .need_task = true,
      .min_task_shared = 32768,
      .min_mesh_shared = 28672,
   };
   struct ctx c;
   int rc = init_ctx(&c, "shared32k", &r);
   if (rc != 0)
      return rc;

   int failed = 1;
   struct gpu_img img = {0};
   struct gpu_buf readback = {0};
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkPipeline pipe = VK_NULL_HANDLE;
   VkCommandBuffer cmd = VK_NULL_HANDLE;

   if (create_target(&c, 1, &img) ||
       create_buf(&c, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &readback) ||
       create_layout(&c, VK_NULL_HANDLE, 0, 0, &layout) ||
       create_mesh_pipeline(&c, layout, "shared32k.task.spv", "shared32k.mesh.spv",
                            "triangle.frag.spv", 0, &pipe) ||
       alloc_cmd(&c, &cmd))
      goto out;

   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   if (check("vkBeginCommandBuffer", vkBeginCommandBuffer(cmd, &bi)))
      goto out;
   cmd_img_barrier(cmd, &img, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
   cmd_begin_pass(cmd, &img, VK_ATTACHMENT_LOAD_OP_CLEAR, 0);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   c.cmd_draw_mesh(cmd, 2, 1, 1);
   vkCmdEndRendering(cmd);
   cmd_copy_readback(cmd, &img, readback.buf);
   if (check("vkEndCommandBuffer", vkEndCommandBuffer(cmd)) ||
       submit_wait(&c, cmd, TIMEOUT_DEFAULT))
      goto out;

   failed = compare_tri((const uint8_t *)readback.map, 1, 0);

out:
   if (pipe) vkDestroyPipeline(c.device, pipe, NULL);
   if (layout) vkDestroyPipelineLayout(c.device, layout, NULL);
   destroy_buf(&c, &readback);
   destroy_target(&c, &img);
   fini_ctx(&c);
   return failed;
}

/* ---------- large-grid: multi-batch 16 KiB + >4096 streamed tiled spill ---------- */

struct large_batch_ssbo {
   uint32_t mx, my;
   uint32_t task_groups;
   uint32_t mesh_groups;
   uint32_t payload_ok;
   uint32_t xor_ids;
};

struct large_spill_ssbo {
   uint32_t mx, my;
   uint32_t task_groups;
   uint32_t mesh_groups;
   uint32_t seen[16];
};

static int
run_large_grid(void)
{
   struct case_reqs r = {
      .need_task = true,
      .min_task_payload = 16384,
      .min_mesh_out_components = 128,
      .min_frag_in_components = 124,
      .min_task_wg_x = 4101,
      .min_task_wg_total = 4101,
      .min_mesh_wg_x = 2200,
      .min_mesh_wg_total = 2200,
      .min_mesh_verts = 64,
   };
   struct ctx c;
   int rc = init_ctx(&c, "large-grid", &r);
   if (rc != 0)
      return rc;

   int failed = 1;
   struct gpu_img img = {0};
   struct gpu_buf readback = {0}, buf_batch = {0}, buf_spill = {0};
   struct ssbo_desc desc_batch = {0}, desc_spill = {0};
   VkPipelineLayout layout_batch = VK_NULL_HANDLE, layout_spill = VK_NULL_HANDLE;
   VkPipeline pipe_batch = VK_NULL_HANDLE, pipe_spill = VK_NULL_HANDLE;
   VkCommandBuffer cmd = VK_NULL_HANDLE;

   if (create_target(&c, 1, &img) ||
       create_buf(&c, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &readback) ||
       create_buf(&c, sizeof(struct large_batch_ssbo), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                  true, &buf_batch) ||
       create_buf(&c, sizeof(struct large_spill_ssbo), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                  true, &buf_spill) ||
       create_ssbo_desc(&c, buf_batch.buf, sizeof(struct large_batch_ssbo), &desc_batch) ||
       create_ssbo_desc(&c, buf_spill.buf, sizeof(struct large_spill_ssbo), &desc_spill) ||
       create_layout(&c, desc_batch.dsl, 0, 0, &layout_batch) ||
       create_layout(&c, desc_spill.dsl, 0, 0, &layout_spill) ||
       create_mesh_pipeline(&c, layout_batch, "large_batch16k.task.spv", "large_batch16k.mesh.spv",
                            "triangle.frag.spv", 0, &pipe_batch) ||
       create_mesh_pipeline(&c, layout_spill, "large_grid_spill.task.spv", "large_grid_spill.mesh.spv",
                            "large_grid_spill.frag.spv", 0, &pipe_spill) ||
       alloc_cmd(&c, &cmd))
      goto out;

   struct large_batch_ssbo *sb = (struct large_batch_ssbo *)buf_batch.map;
   memset(sb, 0, sizeof(*sb));
   sb->mx = 1;
   sb->my = 1;

   struct large_spill_ssbo *ss = (struct large_spill_ssbo *)buf_spill.map;
   memset(ss, 0, sizeof(*ss));
   ss->mx = 2200;
   ss->my = 1;

   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   if (check("vkBeginCommandBuffer", vkBeginCommandBuffer(cmd, &bi)))
      goto out;

   cmd_img_barrier(cmd, &img, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);

   /* Pass 1: 4101 task groups with 16 KiB payload (batch 0 = 4092, partial batch 1 = 9). */
   cmd_begin_pass(cmd, &img, VK_ATTACHMENT_LOAD_OP_CLEAR, 0);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_batch);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_batch, 0, 1, &desc_batch.set, 0, NULL);
   c.cmd_draw_mesh(cmd, 4101, 1, 1);
   vkCmdEndRendering(cmd);

   cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

   /* Pass 2: 3 task groups x 2200 mesh groups with 31 spilled flat vec4s (5955 streamed tiles > 4096). */
   cmd_begin_pass(cmd, &img, VK_ATTACHMENT_LOAD_OP_LOAD, 0);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_spill);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout_spill, 0, 1, &desc_spill.set, 0, NULL);
   c.cmd_draw_mesh(cmd, 3, 1, 1);
   vkCmdEndRendering(cmd);

   cmd_copy_readback(cmd, &img, readback.buf);
   if (check("vkEndCommandBuffer", vkEndCommandBuffer(cmd)) ||
       submit_wait(&c, cmd, TIMEOUT_LARGE))
      goto out;

   int pix_err = compare_tri((const uint8_t *)readback.map, 1, 0);
   int ssbo_err = 0;
   if (sb->task_groups != 4101u || sb->mesh_groups != 4101u ||
       sb->payload_ok != 4101u || sb->xor_ids != 4100u) {
      fprintf(stderr, "large-grid(batch16k): task=%u (4101) mesh=%u (4101) ok=%u (4101) xor=%u (4100)\n",
              sb->task_groups, sb->mesh_groups, sb->payload_ok, sb->xor_ids);
      ssbo_err = 1;
   }
   if (ss->task_groups != 3u || ss->mesh_groups != 6600u) {
      fprintf(stderr, "large-grid(spill): task=%u (3) mesh=%u (6600)\n",
              ss->task_groups, ss->mesh_groups);
      ssbo_err = 1;
   }
   for (uint32_t i = 0; i < 16; ++i) {
      uint32_t want = i < 3u ? 1u : 0u;
      if (ss->seen[i] != want) {
         fprintf(stderr, "large-grid(spill): seen[%u]=%u (want %u)\n", i, ss->seen[i], want);
         ssbo_err = 1;
         break;
      }
   }
   failed = pix_err || ssbo_err;

out:
   if (pipe_spill) vkDestroyPipeline(c.device, pipe_spill, NULL);
   if (pipe_batch) vkDestroyPipeline(c.device, pipe_batch, NULL);
   if (layout_spill) vkDestroyPipelineLayout(c.device, layout_spill, NULL);
   if (layout_batch) vkDestroyPipelineLayout(c.device, layout_batch, NULL);
   destroy_ssbo_desc(&c, &desc_spill);
   destroy_ssbo_desc(&c, &desc_batch);
   destroy_buf(&c, &buf_spill);
   destroy_buf(&c, &buf_batch);
   destroy_buf(&c, &readback);
   destroy_target(&c, &img);
   fini_ctx(&c);
   return failed;
}

/* ---------- spill-mixed: flat + smooth + noperspective >124 scalar output spill ---------- */

static int
run_spill_mixed(void)
{
   struct case_reqs r = {
      .min_mesh_out_components = 128,
      .min_frag_in_components = 124,
   };
   struct ctx c;
   int rc = init_ctx(&c, "spill-mixed", &r);
   if (rc != 0)
      return rc;

   int failed = 1;
   struct gpu_img img = {0};
   struct gpu_buf readback = {0};
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkPipeline pipe = VK_NULL_HANDLE;
   VkCommandBuffer cmd = VK_NULL_HANDLE;

   if (create_target(&c, 1, &img) ||
       create_buf(&c, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &readback) ||
       create_layout(&c, VK_NULL_HANDLE, 0, 0, &layout) ||
       create_mesh_pipeline(&c, layout, NULL, "spill_mixed.mesh.spv",
                            "spill_mixed.frag.spv", 0, &pipe) ||
       alloc_cmd(&c, &cmd))
      goto out;

   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   if (check("vkBeginCommandBuffer", vkBeginCommandBuffer(cmd, &bi)))
      goto out;
   cmd_img_barrier(cmd, &img, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
   cmd_begin_pass(cmd, &img, VK_ATTACHMENT_LOAD_OP_CLEAR, 0);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   c.cmd_draw_mesh(cmd, 1, 1, 1);
   vkCmdEndRendering(cmd);
   cmd_copy_readback(cmd, &img, readback.buf);
   if (check("vkEndCommandBuffer", vkEndCommandBuffer(cmd)) ||
       submit_wait(&c, cmd, TIMEOUT_DEFAULT))
      goto out;

   failed = compare_tri((const uint8_t *)readback.map, 0, 0);

out:
   if (pipe) vkDestroyPipeline(c.device, pipe, NULL);
   if (layout) vkDestroyPipelineLayout(c.device, layout, NULL);
   destroy_buf(&c, &readback);
   destroy_target(&c, &img);
   fini_ctx(&c);
   return failed;
}

/* ---------- clip-cull: gl_ClipDistance & gl_CullDistance in mesh shaders ---------- */

static int
run_clip_cull(void)
{
   struct case_reqs r = { .need_clip_cull = true };
   struct ctx c;
   int rc = init_ctx(&c, "clip-cull", &r);
   if (rc != 0)
      return rc;

   int failed = 1;
   struct gpu_img img = {0};
   struct gpu_buf readback = {0};
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkPipeline pipe = VK_NULL_HANDLE;
   VkCommandBuffer cmd = VK_NULL_HANDLE;

   if (create_target(&c, 1, &img) ||
       create_buf(&c, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &readback) ||
       create_layout(&c, VK_NULL_HANDLE, 0, 0, &layout) ||
       create_mesh_pipeline(&c, layout, NULL, "clip_cull.mesh.spv",
                            "clip_cull.frag.spv", 0, &pipe) ||
       alloc_cmd(&c, &cmd))
      goto out;

   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   if (check("vkBeginCommandBuffer", vkBeginCommandBuffer(cmd, &bi)))
      goto out;
   cmd_img_barrier(cmd, &img, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
   cmd_begin_pass(cmd, &img, VK_ATTACHMENT_LOAD_OP_CLEAR, 0);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   c.cmd_draw_mesh(cmd, 1, 1, 1);
   vkCmdEndRendering(cmd);
   cmd_copy_readback(cmd, &img, readback.buf);
   if (check("vkEndCommandBuffer", vkEndCommandBuffer(cmd)) ||
       submit_wait(&c, cmd, TIMEOUT_DEFAULT))
      goto out;

   failed = compare_clip_cull((const uint8_t *)readback.map);

out:
   if (pipe) vkDestroyPipeline(c.device, pipe, NULL);
   if (layout) vkDestroyPipelineLayout(c.device, layout, NULL);
   destroy_buf(&c, &readback);
   destroy_target(&c, &img);
   fini_ctx(&c);
   return failed;
}

/* ---------- multiview: gl_ViewIndex across task + mesh + fragment (2 layers) ---------- */

static int
run_multiview(void)
{
   struct case_reqs r = { .need_task = true, .need_multiview = true };
   struct ctx c;
   int rc = init_ctx(&c, "multiview", &r);
   if (rc != 0)
      return rc;

   int failed = 1;
   struct gpu_img img = {0};
   struct gpu_buf readback = {0};
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkPipeline pipe = VK_NULL_HANDLE;
   VkCommandBuffer cmd = VK_NULL_HANDLE;

   if (create_target(&c, 2, &img) ||
       create_buf(&c, 2 * W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &readback) ||
       create_layout(&c, VK_NULL_HANDLE, 0, 0, &layout) ||
       create_mesh_pipeline(&c, layout, "multiview.task.spv", "multiview.mesh.spv",
                            "multiview.frag.spv", 0x3u, &pipe) ||
       alloc_cmd(&c, &cmd))
      goto out;

   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   if (check("vkBeginCommandBuffer", vkBeginCommandBuffer(cmd, &bi)))
      goto out;
   cmd_img_barrier(cmd, &img, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
   cmd_begin_pass(cmd, &img, VK_ATTACHMENT_LOAD_OP_CLEAR, 0x3u);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   c.cmd_draw_mesh(cmd, 1, 1, 1);
   vkCmdEndRendering(cmd);
   cmd_copy_readback(cmd, &img, readback.buf);
   if (check("vkEndCommandBuffer", vkEndCommandBuffer(cmd)) ||
       submit_wait(&c, cmd, TIMEOUT_DEFAULT))
      goto out;

   const uint8_t *px = (const uint8_t *)readback.map;
   int err0 = compare_centered_color(px, 0, 255, 0, "multiview[layer 0]");
   int err1 = compare_centered_color(px + W * H * 4, 0, 0, 255, "multiview[layer 1]");
   failed = err0 || err1;

out:
   if (pipe) vkDestroyPipeline(c.device, pipe, NULL);
   if (layout) vkDestroyPipelineLayout(c.device, layout, NULL);
   destroy_buf(&c, &readback);
   destroy_target(&c, &img);
   fini_ctx(&c);
   return failed;
}

/* ---------- conditional: VK_EXT_conditional_rendering (normal & inverted, side effects) ---------- */

static int
run_conditional(void)
{
   struct case_reqs r = { .need_task = true, .need_conditional = true };
   struct ctx c;
   int rc = init_ctx(&c, "conditional", &r);
   if (rc != 0)
      return rc;

   int failed = 1;
   struct gpu_img img = {0};
   struct gpu_buf readback = {0}, ssbo = {0}, pred = {0};
   struct ssbo_desc desc = {0};
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkPipeline pipe = VK_NULL_HANDLE;
   VkCommandBuffer cmd = VK_NULL_HANDLE;

   if (create_target(&c, 1, &img) ||
       create_buf(&c, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &readback) ||
       create_buf(&c, sizeof(struct side_effects_ssbo),
                  VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                  true, &ssbo) ||
       create_buf(&c, 16, VK_BUFFER_USAGE_CONDITIONAL_RENDERING_BIT_EXT, true, &pred) ||
       create_ssbo_desc(&c, ssbo.buf, sizeof(struct side_effects_ssbo), &desc) ||
       create_layout(&c, desc.dsl, 0, 0, &layout) ||
       create_mesh_pipeline(&c, layout, "side_effects.task.spv", "side_effects.mesh.spv",
                            "triangle.frag.spv", 0, &pipe) ||
       alloc_cmd(&c, &cmd))
      goto out;

   struct side_effects_ssbo *s = (struct side_effects_ssbo *)ssbo.map;
   memset(s, 0, sizeof(*s));
   s->mx = 1;
   s->my = 1;
   s->color_mode = 1; /* left green */

   uint32_t *pvals = (uint32_t *)pred.map;
   pvals[0] = 0u; /* normal: skip */
   pvals[1] = 1u; /* normal: draw */
   pvals[2] = 1u; /* inverted: skip */
   pvals[3] = 0u; /* inverted: draw */

   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   if (check("vkBeginCommandBuffer", vkBeginCommandBuffer(cmd, &bi)))
      goto out;
   cmd_img_barrier(cmd, &img, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);

   /* Pass 1: normal conditional rendering (pred=0 skipped, pred=1 draws left green). */
   cmd_begin_pass(cmd, &img, VK_ATTACHMENT_LOAD_OP_CLEAR, 0);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &desc.set, 0, NULL);

   VkConditionalRenderingBeginInfoEXT cr = {
      .sType = VK_STRUCTURE_TYPE_CONDITIONAL_RENDERING_BEGIN_INFO_EXT,
      .buffer = pred.buf,
      .offset = 0,
      .flags = 0,
   };
   c.cmd_begin_cond(cmd, &cr);
   c.cmd_draw_mesh(cmd, 1, 1, 1); /* skipped */
   c.cmd_end_cond(cmd);

   cr.offset = 4;
   c.cmd_begin_cond(cmd, &cr);
   c.cmd_draw_mesh(cmd, 1, 1, 1); /* drawn */
   c.cmd_end_cond(cmd);
   vkCmdEndRendering(cmd);

   /* Update color_mode = 2 (right red) on GPU between passes. */
   cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_GRAPHICS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
   uint32_t mode2 = 2u;
   vkCmdUpdateBuffer(cmd, ssbo.buf, offsetof(struct side_effects_ssbo, color_mode), 4, &mode2);
   cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_TASK_SHADER_BIT_EXT | VK_PIPELINE_STAGE_2_MESH_SHADER_BIT_EXT |
                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT |
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

   /* Pass 2: inverted conditional rendering (pred=1 skipped, pred=0 draws right red). */
   cmd_begin_pass(cmd, &img, VK_ATTACHMENT_LOAD_OP_LOAD, 0);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &desc.set, 0, NULL);

   cr.offset = 8;
   cr.flags = VK_CONDITIONAL_RENDERING_INVERTED_BIT_EXT;
   c.cmd_begin_cond(cmd, &cr);
   c.cmd_draw_mesh(cmd, 1, 1, 1); /* skipped */
   c.cmd_end_cond(cmd);

   cr.offset = 12;
   c.cmd_begin_cond(cmd, &cr);
   c.cmd_draw_mesh(cmd, 1, 1, 1); /* drawn */
   c.cmd_end_cond(cmd);
   vkCmdEndRendering(cmd);

   cmd_copy_readback(cmd, &img, readback.buf);
   if (check("vkEndCommandBuffer", vkEndCommandBuffer(cmd)) ||
       submit_wait(&c, cmd, TIMEOUT_DEFAULT))
      goto out;

   int pix_err = compare_tri((const uint8_t *)readback.map, 1, 0);
   if (s->task_groups != 2u || s->mesh_groups != 2u || s->payload_ok != 2u) {
      fprintf(stderr, "conditional: task_groups=%u (2) mesh_groups=%u (2) payload_ok=%u (2)\n",
              s->task_groups, s->mesh_groups, s->payload_ok);
      goto out;
   }
   failed = pix_err;

out:
   if (pipe) vkDestroyPipeline(c.device, pipe, NULL);
   if (layout) vkDestroyPipelineLayout(c.device, layout, NULL);
   destroy_ssbo_desc(&c, &desc);
   destroy_buf(&c, &pred);
   destroy_buf(&c, &ssbo);
   destroy_buf(&c, &readback);
   destroy_target(&c, &img);
   fini_ctx(&c);
   return failed;
}

/* ---------- resubmit: simultaneous-use reusable cmdbuf submitted 3 times ---------- */

static int
run_resubmit(void)
{
   struct case_reqs r = { .need_task = true };
   struct ctx c;
   int rc = init_ctx(&c, "resubmit", &r);
   if (rc != 0)
      return rc;

   int failed = 1;
   struct gpu_img img = {0};
   struct gpu_buf readback = {0}, ssbo = {0};
   struct ssbo_desc desc = {0};
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkPipeline pipe = VK_NULL_HANDLE;
   VkCommandBuffer cmd = VK_NULL_HANDLE;

   if (create_target(&c, 1, &img) ||
       create_buf(&c, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &readback) ||
       create_buf(&c, sizeof(struct side_effects_ssbo), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                  true, &ssbo) ||
       create_ssbo_desc(&c, ssbo.buf, sizeof(struct side_effects_ssbo), &desc) ||
       create_layout(&c, desc.dsl, 0, 0, &layout) ||
       create_mesh_pipeline(&c, layout, "side_effects.task.spv", "side_effects.mesh.spv",
                            "triangle.frag.spv", 0, &pipe) ||
       alloc_cmd(&c, &cmd))
      goto out;

   struct side_effects_ssbo *s = (struct side_effects_ssbo *)ssbo.map;
   memset(s, 0, sizeof(*s));
   s->mx = 2;
   s->my = 1;
   s->color_mode = 0;

   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT,
   };
   if (check("vkBeginCommandBuffer", vkBeginCommandBuffer(cmd, &bi)))
      goto out;
   cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                   VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
   cmd_img_barrier(cmd, &img, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
   cmd_begin_pass(cmd, &img, VK_ATTACHMENT_LOAD_OP_CLEAR, 0);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &desc.set, 0, NULL);
   c.cmd_draw_mesh(cmd, 4, 1, 1); /* 4 task groups, 8 mesh groups per submission */
   vkCmdEndRendering(cmd);
   cmd_copy_readback(cmd, &img, readback.buf);
   if (check("vkEndCommandBuffer", vkEndCommandBuffer(cmd)))
      goto out;

   /* Submit #1, wait, verify. */
   if (submit_wait(&c, cmd, TIMEOUT_DEFAULT))
      goto out;
   if (compare_tri((const uint8_t *)readback.map, 0, 0) || s->task_groups != 4u || s->mesh_groups != 8u) {
      fprintf(stderr, "resubmit #1 failed: task=%u (4) mesh=%u (8)\n", s->task_groups, s->mesh_groups);
      goto out;
   }

   /* Submit #2 and #3 back-to-back without re-recording or waiting in between! */
   VkFenceCreateInfo fi = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
   VkFence fence = VK_NULL_HANDLE;
   if (check("vkCreateFence", vkCreateFence(c.device, &fi, NULL, &fence)))
      goto out;
   VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   };
   int sub_err = check("vkQueueSubmit(#2)", vkQueueSubmit(c.queue, 1, &si, VK_NULL_HANDLE)) ||
                 check("vkQueueSubmit(#3)", vkQueueSubmit(c.queue, 1, &si, fence)) ||
                 check("vkWaitForFences(#3)", vkWaitForFences(c.device, 1, &fence, VK_TRUE, TIMEOUT_DEFAULT));
   vkDestroyFence(c.device, fence, NULL);
   if (sub_err)
      goto out;

   int pix_err = compare_tri((const uint8_t *)readback.map, 0, 0);
   int ssbo_err = 0;
   if (s->task_groups != 12u || s->task_invocations != 48u ||
       s->mesh_groups != 24u || s->payload_ok != 24u) {
      fprintf(stderr, "resubmit #3: task=%u (12) invs=%u (48) mesh=%u (24) ok=%u (24)\n",
              s->task_groups, s->task_invocations, s->mesh_groups, s->payload_ok);
      ssbo_err = 1;
   }
   for (uint32_t i = 0; i < 4; ++i) {
      if (s->seen[i] != 3u) {
         fprintf(stderr, "resubmit #3: seen[%u]=%u (want 3)\n", i, s->seen[i]);
         ssbo_err = 1;
         break;
      }
   }
   failed = pix_err || ssbo_err;

out:
   if (pipe) vkDestroyPipeline(c.device, pipe, NULL);
   if (layout) vkDestroyPipelineLayout(c.device, layout, NULL);
   destroy_ssbo_desc(&c, &desc);
   destroy_buf(&c, &ssbo);
   destroy_buf(&c, &readback);
   destroy_target(&c, &img);
   fini_ctx(&c);
   return failed;
}

/* ---------- pipeline-switch: mesh-only -> vertex+VBO -> task+mesh -> mesh-only ---------- */

struct quad_push {
   float rect[4];
   float col[4];
};

struct quad_vertex {
   float pos[2];
   float col[4];
};

static int
create_vertex_quad_pipeline(const struct ctx *c, VkPipelineLayout layout, VkPipeline *out)
{
   VkShaderModule vm = load_module(c->device, "quad.vert.spv");
   VkShaderModule fm = load_module(c->device, "quad.frag.spv");
   if (!vm || !fm) {
      if (vm) vkDestroyShaderModule(c->device, vm, NULL);
      if (fm) vkDestroyShaderModule(c->device, fm, NULL);
      return 1;
   }
   VkPipelineShaderStageCreateInfo stages[2] = {
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vm, .pName = "main" },
      { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
        .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fm, .pName = "main" },
   };
   VkVertexInputBindingDescription vbind = {
      .binding = 0,
      .stride = sizeof(struct quad_vertex),
      .inputRate = VK_VERTEX_INPUT_RATE_VERTEX,
   };
   VkVertexInputAttributeDescription vattr[2] = {
      { .location = 0, .binding = 0, .format = VK_FORMAT_R32G32_SFLOAT,
        .offset = offsetof(struct quad_vertex, pos) },
      { .location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32A32_SFLOAT,
        .offset = offsetof(struct quad_vertex, col) },
   };
   VkPipelineVertexInputStateCreateInfo vi = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
      .vertexBindingDescriptionCount = 1,
      .pVertexBindingDescriptions = &vbind,
      .vertexAttributeDescriptionCount = 2,
      .pVertexAttributeDescriptions = vattr,
   };
   VkPipelineInputAssemblyStateCreateInfo ia = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
      .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
   };
   VkViewport vp = { 0, 0, W, H, 0, 1 };
   VkRect2D scis = { { 0, 0 }, { W, H } };
   VkPipelineViewportStateCreateInfo vps = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
      .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &scis,
   };
   VkPipelineRasterizationStateCreateInfo rs = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
      .polygonMode = VK_POLYGON_MODE_FILL,
      .cullMode = VK_CULL_MODE_NONE,
      .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
      .lineWidth = 1.0f,
   };
   VkPipelineMultisampleStateCreateInfo ms = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
      .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
   };
   VkPipelineColorBlendAttachmentState ba = { .colorWriteMask = 0xf };
   VkPipelineColorBlendStateCreateInfo cb = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
      .attachmentCount = 1, .pAttachments = &ba,
   };
   VkFormat fmt = VK_FORMAT_B8G8R8A8_UNORM;
   VkPipelineRenderingCreateInfo ri = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
      .colorAttachmentCount = 1, .pColorAttachmentFormats = &fmt,
   };
   VkGraphicsPipelineCreateInfo pi = {
      .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
      .pNext = &ri,
      .stageCount = 2, .pStages = stages,
      .pVertexInputState = &vi, .pInputAssemblyState = &ia,
      .pViewportState = &vps, .pRasterizationState = &rs,
      .pMultisampleState = &ms, .pColorBlendState = &cb,
      .layout = layout,
   };
   VkResult res = vkCreateGraphicsPipelines(c->device, VK_NULL_HANDLE, 1, &pi, NULL, out);
   vkDestroyShaderModule(c->device, vm, NULL);
   vkDestroyShaderModule(c->device, fm, NULL);
   return check("vkCreateGraphicsPipelines(vert)", res);
}

static int
run_pipeline_switch(void)
{
   struct case_reqs r = { .need_task = true };
   struct ctx c;
   int rc = init_ctx(&c, "pipeline-switch", &r);
   if (rc != 0)
      return rc;

   int failed = 1;
   struct gpu_img img = {0};
   struct gpu_buf readback = {0}, vbo = {0};
   VkPipelineLayout layout_mesh = VK_NULL_HANDLE, layout_task = VK_NULL_HANDLE, layout_vert = VK_NULL_HANDLE;
   VkPipeline pipe_mesh = VK_NULL_HANDLE, pipe_task = VK_NULL_HANDLE, pipe_vert = VK_NULL_HANDLE;
   VkCommandBuffer cmd = VK_NULL_HANDLE;

   /* TR green quad [144..240, 16..112] -> NDC [0.125..0.875, -0.875..-0.125] */
   const struct quad_vertex verts[6] = {
      { { 0.125f, -0.875f }, { 0.0f, 1.0f, 0.0f, 1.0f } },
      { { 0.875f, -0.875f }, { 0.0f, 1.0f, 0.0f, 1.0f } },
      { { 0.875f, -0.125f }, { 0.0f, 1.0f, 0.0f, 1.0f } },
      { { 0.125f, -0.875f }, { 0.0f, 1.0f, 0.0f, 1.0f } },
      { { 0.875f, -0.125f }, { 0.0f, 1.0f, 0.0f, 1.0f } },
      { { 0.125f, -0.125f }, { 0.0f, 1.0f, 0.0f, 1.0f } },
   };

   if (create_target(&c, 1, &img) ||
       create_buf(&c, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &readback) ||
       create_buf(&c, sizeof(verts), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, true, &vbo) ||
       create_layout(&c, VK_NULL_HANDLE, sizeof(struct quad_push), VK_SHADER_STAGE_MESH_BIT_EXT, &layout_mesh) ||
       create_layout(&c, VK_NULL_HANDLE, sizeof(struct quad_push), VK_SHADER_STAGE_TASK_BIT_EXT, &layout_task) ||
       create_layout(&c, VK_NULL_HANDLE, 0, 0, &layout_vert) ||
       create_mesh_pipeline(&c, layout_mesh, NULL, "quad_mesh.mesh.spv", "quad.frag.spv", 0, &pipe_mesh) ||
       create_mesh_pipeline(&c, layout_task, "quad_task.task.spv", "quad_task.mesh.spv", "quad.frag.spv", 0, &pipe_task) ||
       create_vertex_quad_pipeline(&c, layout_vert, &pipe_vert) ||
       alloc_cmd(&c, &cmd))
      goto out;

   memcpy(vbo.map, verts, sizeof(verts));

   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   if (check("vkBeginCommandBuffer", vkBeginCommandBuffer(cmd, &bi)))
      goto out;
   cmd_img_barrier(cmd, &img, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
   cmd_begin_pass(cmd, &img, VK_ATTACHMENT_LOAD_OP_CLEAR, 0);

   /* 1. Mesh-only: TL red */
   struct quad_push pc_tl = { { -0.875f, -0.875f, -0.125f, -0.125f }, { 1.0f, 0.0f, 0.0f, 1.0f } };
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_mesh);
   vkCmdPushConstants(cmd, layout_mesh, VK_SHADER_STAGE_MESH_BIT_EXT, 0, sizeof(pc_tl), &pc_tl);
   c.cmd_draw_mesh(cmd, 1, 1, 1);

   /* 2. Vertex + VBO: TR green */
   VkDeviceSize voff = 0;
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_vert);
   vkCmdBindVertexBuffers(cmd, 0, 1, &vbo.buf, &voff);
   vkCmdDraw(cmd, 6, 1, 0, 0);

   /* 3. Task + Mesh: BL blue */
   struct quad_push pc_bl = { { -0.875f, 0.125f, -0.125f, 0.875f }, { 0.0f, 0.0f, 1.0f, 1.0f } };
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_task);
   vkCmdPushConstants(cmd, layout_task, VK_SHADER_STAGE_TASK_BIT_EXT, 0, sizeof(pc_bl), &pc_bl);
   c.cmd_draw_mesh(cmd, 1, 1, 1);

   /* 4. Mesh-only again: BR yellow */
   struct quad_push pc_br = { { 0.125f, 0.125f, 0.875f, 0.875f }, { 1.0f, 1.0f, 0.0f, 1.0f } };
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_mesh);
   vkCmdPushConstants(cmd, layout_mesh, VK_SHADER_STAGE_MESH_BIT_EXT, 0, sizeof(pc_br), &pc_br);
   c.cmd_draw_mesh(cmd, 1, 1, 1);

   vkCmdEndRendering(cmd);
   cmd_copy_readback(cmd, &img, readback.buf);
   if (check("vkEndCommandBuffer", vkEndCommandBuffer(cmd)) ||
       submit_wait(&c, cmd, TIMEOUT_DEFAULT))
      goto out;

   failed = compare_quads((const uint8_t *)readback.map);

out:
   if (pipe_vert) vkDestroyPipeline(c.device, pipe_vert, NULL);
   if (pipe_task) vkDestroyPipeline(c.device, pipe_task, NULL);
   if (pipe_mesh) vkDestroyPipeline(c.device, pipe_mesh, NULL);
   if (layout_vert) vkDestroyPipelineLayout(c.device, layout_vert, NULL);
   if (layout_task) vkDestroyPipelineLayout(c.device, layout_task, NULL);
   if (layout_mesh) vkDestroyPipelineLayout(c.device, layout_mesh, NULL);
   destroy_buf(&c, &vbo);
   destroy_buf(&c, &readback);
   destroy_target(&c, &img);
   fini_ctx(&c);
   return failed;
}

/* ---------- queries: MESH_PRIMITIVES_GENERATED_EXT + optional pipeline statistics ---------- */

static int
run_queries(void)
{
   struct case_reqs r = {
      .need_task = true,
      .need_mesh_queries = true,
      .want_pipeline_stats = true,
   };
   struct ctx c;
   int rc = init_ctx(&c, "queries", &r);
   if (rc != 0)
      return rc;

   int failed = 1;
   struct gpu_img img = {0};
   struct gpu_buf readback = {0}, qbuf = {0};
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkPipeline pipe = VK_NULL_HANDLE;
   VkQueryPool prim_pool = VK_NULL_HANDLE, stats_pool = VK_NULL_HANDLE;
   VkCommandBuffer cmd = VK_NULL_HANDLE;

   if (create_target(&c, 1, &img) ||
       create_buf(&c, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &readback) ||
       create_buf(&c, 128, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &qbuf) ||
       create_layout(&c, VK_NULL_HANDLE, 0, 0, &layout) ||
       create_mesh_pipeline(&c, layout, "queries.task.spv", "queries.mesh.spv",
                            "triangle.frag.spv", 0, &pipe) ||
       alloc_cmd(&c, &cmd))
      goto out;

   VkQueryPoolCreateInfo qpi = {
      .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
      .queryType = VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT,
      .queryCount = 3,
   };
   if (check("vkCreateQueryPool(prim)", vkCreateQueryPool(c.device, &qpi, NULL, &prim_pool)))
      goto out;

   if (c.has_pipeline_stats) {
      VkQueryPoolCreateInfo spi = {
         .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
         .queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS,
         .queryCount = 3,
         .pipelineStatistics = VK_QUERY_PIPELINE_STATISTIC_TASK_SHADER_INVOCATIONS_BIT_EXT |
                               VK_QUERY_PIPELINE_STATISTIC_MESH_SHADER_INVOCATIONS_BIT_EXT,
      };
      if (check("vkCreateQueryPool(stats)", vkCreateQueryPool(c.device, &spi, NULL, &stats_pool)))
         goto out;
   } else {
      puts("Note: pipelineStatisticsQuery not enabled; testing MESH_PRIMITIVES_GENERATED_EXT only");
   }

   memset(qbuf.map, 0xaa, 128);

   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   if (check("vkBeginCommandBuffer", vkBeginCommandBuffer(cmd, &bi)))
      goto out;

   vkCmdResetQueryPool(cmd, prim_pool, 0, 3);
   if (stats_pool)
      vkCmdResetQueryPool(cmd, stats_pool, 0, 3);

   cmd_img_barrier(cmd, &img, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);

   /* Query 0: 3 task groups -> 6 mesh groups -> 12 primitives (6 task invs, 24 mesh invs). */
   cmd_begin_pass(cmd, &img, VK_ATTACHMENT_LOAD_OP_CLEAR, 0);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   vkCmdBeginQuery(cmd, prim_pool, 0, 0);
   if (stats_pool) vkCmdBeginQuery(cmd, stats_pool, 0, 0);
   c.cmd_draw_mesh(cmd, 3, 1, 1);
   if (stats_pool) vkCmdEndQuery(cmd, stats_pool, 0);
   vkCmdEndQuery(cmd, prim_pool, 0);
   vkCmdEndRendering(cmd);

   /* Query 1: 2 task groups -> 4 mesh groups -> 8 primitives (4 task invs, 16 mesh invs). */
   cmd_begin_pass(cmd, &img, VK_ATTACHMENT_LOAD_OP_CLEAR, 0);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   vkCmdBeginQuery(cmd, prim_pool, 1, 0);
   if (stats_pool) vkCmdBeginQuery(cmd, stats_pool, 1, 0);
   c.cmd_draw_mesh(cmd, 2, 1, 1);
   if (stats_pool) vkCmdEndQuery(cmd, stats_pool, 1);
   vkCmdEndQuery(cmd, prim_pool, 1);
   vkCmdEndRendering(cmd);

   /* Query 2: empty query outside render pass -> tests non-render EndQuery barrier path. */
   vkCmdBeginQuery(cmd, prim_pool, 2, 0);
   if (stats_pool) vkCmdBeginQuery(cmd, stats_pool, 2, 0);
   if (stats_pool) vkCmdEndQuery(cmd, stats_pool, 2);
   vkCmdEndQuery(cmd, prim_pool, 2);

   vkCmdCopyQueryPoolResults(cmd, prim_pool, 0, 3, qbuf.buf, 0, 8,
                             VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   if (stats_pool) {
      vkCmdCopyQueryPoolResults(cmd, stats_pool, 0, 3, qbuf.buf, 32, 16,
                                VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
   }

   cmd_copy_readback(cmd, &img, readback.buf);
   if (check("vkEndCommandBuffer", vkEndCommandBuffer(cmd)) ||
       submit_wait(&c, cmd, TIMEOUT_DEFAULT))
      goto out;

   int pix_err = compare_tri((const uint8_t *)readback.map, 1, 0);
   int q_err = 0;

   uint64_t host_prim[3] = { 99, 99, 99 };
   if (check("vkGetQueryPoolResults(prim)",
             vkGetQueryPoolResults(c.device, prim_pool, 0, 3, sizeof(host_prim), host_prim,
                                   sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT)))
      goto out;

   const uint64_t *copy_prim = (const uint64_t *)qbuf.map;
   const uint64_t want_prim[3] = { 12, 8, 0 };
   for (int i = 0; i < 3; ++i) {
      if (host_prim[i] != want_prim[i] || copy_prim[i] != want_prim[i]) {
         fprintf(stderr, "queries(prim)[%d]: host=%" PRIu64 " copy=%" PRIu64 " want=%" PRIu64 "\n",
                 i, host_prim[i], copy_prim[i], want_prim[i]);
         q_err = 1;
      }
   }

   if (stats_pool) {
      uint64_t host_stats[3][2] = {{0}};
      if (check("vkGetQueryPoolResults(stats)",
                vkGetQueryPoolResults(c.device, stats_pool, 0, 3, sizeof(host_stats), host_stats,
                                      2 * sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT)))
         goto out;
      const uint64_t *copy_stats = (const uint64_t *)((const uint8_t *)qbuf.map + 32);
      const uint64_t want_task[3] = { 6, 4, 0 };
      const uint64_t want_mesh[3] = { 24, 16, 0 };
      for (int i = 0; i < 3; ++i) {
         if (host_stats[i][0] != want_task[i] || host_stats[i][1] != want_mesh[i] ||
             copy_stats[2 * i] != want_task[i] || copy_stats[2 * i + 1] != want_mesh[i]) {
            fprintf(stderr, "queries(stats)[%d]: host=(%" PRIu64 ",%" PRIu64 ") copy=(%" PRIu64 ",%" PRIu64 ") want=(%" PRIu64 ",%" PRIu64 ")\n",
                    i, host_stats[i][0], host_stats[i][1], copy_stats[2 * i], copy_stats[2 * i + 1],
                    want_task[i], want_mesh[i]);
            q_err = 1;
         }
      }
   }
   failed = pix_err || q_err;

out:
   if (stats_pool) vkDestroyQueryPool(c.device, stats_pool, NULL);
   if (prim_pool) vkDestroyQueryPool(c.device, prim_pool, NULL);
   if (pipe) vkDestroyPipeline(c.device, pipe, NULL);
   if (layout) vkDestroyPipelineLayout(c.device, layout, NULL);
   destroy_buf(&c, &qbuf);
   destroy_buf(&c, &readback);
   destroy_target(&c, &img);
   fini_ctx(&c);
   return failed;
}

/* ---------- edge-draws: zero-count, stride=0, padded stride=64, gl_DrawID ---------- */

struct draw_id_ssbo {
   uint32_t mx, my;
   uint32_t direct_total;
   uint32_t task_total;
   uint32_t mesh_total;
   uint32_t mismatch;
   uint32_t direct_hits[8];
   uint32_t task_hits[8];
   uint32_t mesh_hits[8];
};

static int
run_edge_draws(void)
{
   struct case_reqs r = {
      .need_task = true,
      .need_indirect = true,
      .min_indirect_count = 5,
      .need_count = true,
      .need_draw_params = true,
   };
   struct ctx c;
   int rc = init_ctx(&c, "edge-draws", &r);
   if (rc != 0)
      return rc;

   int failed = 1;
   struct gpu_img img = {0};
   struct gpu_buf readback = {0}, ssbo = {0}, ind = {0};
   struct ssbo_desc desc = {0};
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkPipeline pipe_direct = VK_NULL_HANDLE, pipe_task = VK_NULL_HANDLE;
   VkCommandBuffer cmd = VK_NULL_HANDLE;

   /* Layout of ind buffer:
    *   [0..319]   5 indirect commands at stride = 64 bytes:
    *                draw 0: {1,1,1}
    *                draw 1: {0,1,1}
    *                draw 2: {2,1,1}
    *                draw 3: {1,1,1}
    *                draw 4: {3,1,1} (skipped by count=4!)
    *   [320..335] zero command {0,1,1}
    *   [336..339] count = 0
    *   [340..343] count = 1
    *   [344..347] count = 4
    */
   if (create_target(&c, 1, &img) ||
       create_buf(&c, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &readback) ||
       create_buf(&c, sizeof(struct draw_id_ssbo), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true, &ssbo) ||
       create_buf(&c, 512, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, true, &ind) ||
       create_ssbo_desc(&c, ssbo.buf, sizeof(struct draw_id_ssbo), &desc) ||
       create_layout(&c, desc.dsl, 0, 0, &layout) ||
       create_mesh_pipeline(&c, layout, NULL, "draw_id_direct.mesh.spv",
                            "triangle.frag.spv", 0, &pipe_direct) ||
       create_mesh_pipeline(&c, layout, "draw_id.task.spv", "draw_id.mesh.spv",
                            "triangle.frag.spv", 0, &pipe_task) ||
       alloc_cmd(&c, &cmd))
      goto out;

   struct draw_id_ssbo *s = (struct draw_id_ssbo *)ssbo.map;
   memset(s, 0, sizeof(*s));
   s->mx = 2;
   s->my = 1;

   uint8_t *ib = (uint8_t *)ind.map;
   memset(ib, 0, 512);
   const uint32_t cmds[5][3] = {
      { 1, 1, 1 },
      { 0, 1, 1 },
      { 2, 1, 1 },
      { 1, 1, 1 },
      { 3, 1, 1 },
   };
   for (int i = 0; i < 5; ++i)
      memcpy(ib + i * 64, cmds[i], 12);
   const uint32_t zero_cmd[3] = { 0, 1, 1 };
   memcpy(ib + 320, zero_cmd, 12);
   uint32_t c0 = 0, c1 = 1, c4 = 4;
   memcpy(ib + 336, &c0, 4);
   memcpy(ib + 340, &c1, 4);
   memcpy(ib + 344, &c4, 4);

   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   if (check("vkBeginCommandBuffer", vkBeginCommandBuffer(cmd, &bi)))
      goto out;
   cmd_img_barrier(cmd, &img, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
   cmd_begin_pass(cmd, &img, VK_ATTACHMENT_LOAD_OP_CLEAR, 0);

   /* Path A: mesh-only pipeline */
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_direct);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &desc.set, 0, NULL);
   /* Zero-count direct & indirect edge cases */
   c.cmd_draw_mesh(cmd, 0, 1, 1);
   c.cmd_draw_mesh(cmd, 1, 0, 1);
   c.cmd_draw_mesh(cmd, 1, 1, 0);
   c.cmd_draw_mesh_indirect(cmd, ind.buf, 0, 0, 64);
   c.cmd_draw_mesh_indirect(cmd, ind.buf, 320, 1, 0); /* stride=0 with drawCount=1 */
   c.cmd_draw_mesh_indirect_count(cmd, ind.buf, 0, ind.buf, 344, 0, 0); /* maxDrawCount=0 */
   c.cmd_draw_mesh_indirect_count(cmd, ind.buf, 320, ind.buf, 336, 1, 0); /* count=0, stride=0 */
   c.cmd_draw_mesh_indirect_count(cmd, ind.buf, 320, ind.buf, 340, 1, 0); /* count=1, {0,1,1}, stride=0 */
   c.cmd_draw_mesh_indirect_count(cmd, ind.buf, 0, ind.buf, 336, 4, 64); /* count=0, stride=64 */
   /* Active padded stride=64 multi-draw (4 draws: {1,0,2,1}) */
   c.cmd_draw_mesh_indirect(cmd, ind.buf, 0, 4, 64);

   /* Path B: task+mesh compute-prepass pipeline */
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe_task);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, layout, 0, 1, &desc.set, 0, NULL);
   c.cmd_draw_mesh(cmd, 0, 1, 1);
   c.cmd_draw_mesh_indirect(cmd, ind.buf, 0, 0, 64);
   c.cmd_draw_mesh_indirect_count(cmd, ind.buf, 0, ind.buf, 336, 5, 64); /* count=0 */
   /* Active indirect-count: maxDrawCount=5, count=4, stride=64 -> draw 4 skipped! */
   c.cmd_draw_mesh_indirect_count(cmd, ind.buf, 0, ind.buf, 344, 5, 64);

   vkCmdEndRendering(cmd);
   cmd_copy_readback(cmd, &img, readback.buf);
   if (check("vkEndCommandBuffer", vkEndCommandBuffer(cmd)) ||
       submit_wait(&c, cmd, TIMEOUT_DEFAULT))
      goto out;

   int pix_err = compare_tri((const uint8_t *)readback.map, 1, 0);
   int ssbo_err = 0;
   const uint32_t want_d[8] = { 1, 0, 2, 1, 0, 0, 0, 0 };
   const uint32_t want_t[8] = { 1, 0, 2, 1, 0, 0, 0, 0 };
   const uint32_t want_m[8] = { 2, 0, 4, 2, 0, 0, 0, 0 };
   if (s->direct_total != 4u || s->task_total != 4u || s->mesh_total != 8u || s->mismatch != 0u) {
      fprintf(stderr, "edge-draws: direct=%u (4) task=%u (4) mesh=%u (8) mismatch=%u (0)\n",
              s->direct_total, s->task_total, s->mesh_total, s->mismatch);
      ssbo_err = 1;
   }
   for (int i = 0; i < 8; ++i) {
      if (s->direct_hits[i] != want_d[i] || s->task_hits[i] != want_t[i] ||
          s->mesh_hits[i] != want_m[i]) {
         fprintf(stderr, "edge-draws: id=%d got (d=%u,t=%u,m=%u) want (%u,%u,%u)\n",
                 i, s->direct_hits[i], s->task_hits[i], s->mesh_hits[i],
                 want_d[i], want_t[i], want_m[i]);
         ssbo_err = 1;
      }
   }
   failed = pix_err || ssbo_err;

out:
   if (pipe_task) vkDestroyPipeline(c.device, pipe_task, NULL);
   if (pipe_direct) vkDestroyPipeline(c.device, pipe_direct, NULL);
   if (layout) vkDestroyPipelineLayout(c.device, layout, NULL);
   destroy_ssbo_desc(&c, &desc);
   destroy_buf(&c, &ind);
   destroy_buf(&c, &ssbo);
   destroy_buf(&c, &readback);
   destroy_target(&c, &img);
   fini_ctx(&c);
   return failed;
}

/* ---------- link-errors: negative link/compile error tests + recovery check ---------- */

static int
check_negative_pipe(const struct ctx *c, const char *label, VkResult res, VkPipeline pipe)
{
   if (pipe != VK_NULL_HANDLE)
      vkDestroyPipeline(c->device, pipe, NULL);
   if (res == VK_SUCCESS) {
      fprintf(stderr, "link-errors: %s unexpectedly succeeded\n", label);
      return 1;
   }
   if (res == VK_ERROR_DEVICE_LOST) {
      fprintf(stderr, "link-errors: %s caused VK_ERROR_DEVICE_LOST\n", label);
      return 1;
   }
   printf("link-errors: %s cleanly rejected (VkResult=%d)\n", label, res);
   return 0;
}

static int
run_link_errors(void)
{
   struct case_reqs r = { .need_task = true, .want_clip = true };
   struct ctx c;
   int rc = init_ctx(&c, "link-errors", &r);
   if (rc != 0)
      return rc;

   int failed = 1;
   int neg_err = 0;
   struct gpu_img img = {0};
   struct gpu_buf readback = {0};
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkPipeline valid_pipe = VK_NULL_HANDLE;
   VkCommandBuffer cmd = VK_NULL_HANDLE;

   if (create_layout(&c, VK_NULL_HANDLE, 0, 0, &layout))
      goto out;

   /* 1. Task + Fragment without Mesh stage */
   {
      VkPipeline bad = VK_NULL_HANDLE;
      VkResult res = create_mesh_pipeline_raw(&c, layout, "emit.task.spv", NULL,
                                              "triangle.frag.spv", 0, "main", &bad);
      neg_err |= check_negative_pipe(&c, "task-without-mesh", res, bad);
   }

   /* 2. Vertex + Mesh + Fragment mixed pipeline */
   {
      VkShaderModule vm = load_module(c.device, "quad.vert.spv");
      VkShaderModule mm = load_module(c.device, "triangle.mesh.spv");
      VkShaderModule fm = load_module(c.device, "triangle.frag.spv");
      if (!vm || !mm || !fm) {
         if (vm) vkDestroyShaderModule(c.device, vm, NULL);
         if (mm) vkDestroyShaderModule(c.device, mm, NULL);
         if (fm) vkDestroyShaderModule(c.device, fm, NULL);
         goto out;
      }
      VkPipelineShaderStageCreateInfo stages[3] = {
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vm, .pName = "main" },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .stage = VK_SHADER_STAGE_MESH_BIT_EXT, .module = mm, .pName = "main" },
         { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
           .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fm, .pName = "main" },
      };
      VkPipelineVertexInputStateCreateInfo vi = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO };
      VkPipelineInputAssemblyStateCreateInfo ia = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
         .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
      };
      VkViewport vp = { 0, 0, W, H, 0, 1 };
      VkRect2D scis = { { 0, 0 }, { W, H } };
      VkPipelineViewportStateCreateInfo vps = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
         .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &scis,
      };
      VkPipelineRasterizationStateCreateInfo rs = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
         .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
         .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f,
      };
      VkPipelineMultisampleStateCreateInfo ms = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
         .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
      };
      VkPipelineColorBlendAttachmentState ba = { .colorWriteMask = 0xf };
      VkPipelineColorBlendStateCreateInfo cb = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
         .attachmentCount = 1, .pAttachments = &ba,
      };
      VkFormat fmt = VK_FORMAT_B8G8R8A8_UNORM;
      VkPipelineRenderingCreateInfo ri = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
         .colorAttachmentCount = 1, .pColorAttachmentFormats = &fmt,
      };
      VkGraphicsPipelineCreateInfo pi = {
         .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
         .pNext = &ri, .stageCount = 3, .pStages = stages,
         .pVertexInputState = &vi, .pInputAssemblyState = &ia,
         .pViewportState = &vps, .pRasterizationState = &rs,
         .pMultisampleState = &ms, .pColorBlendState = &cb,
         .layout = layout,
      };
      VkPipeline bad = VK_NULL_HANDLE;
      VkResult res = vkCreateGraphicsPipelines(c.device, VK_NULL_HANDLE, 1, &pi, NULL, &bad);
      vkDestroyShaderModule(c.device, vm, NULL);
      vkDestroyShaderModule(c.device, mm, NULL);
      vkDestroyShaderModule(c.device, fm, NULL);
      neg_err |= check_negative_pipe(&c, "vertex-plus-mesh", res, bad);
   }

   /* 3. Nonexistent entrypoint name */
   {
      VkPipeline bad = VK_NULL_HANDLE;
      VkResult res = create_mesh_pipeline_raw(&c, layout, NULL, "triangle.mesh.spv",
                                              "triangle.frag.spv", 0, "does_not_exist", &bad);
      neg_err |= check_negative_pipe(&c, "missing-entrypoint", res, bad);
   }

   /* 4. Oversized 20 KiB task payload (when device maxTaskPayloadSize < 20480) */
   if (c.mesh_props.maxTaskPayloadSize < 20480u) {
      VkPipeline bad = VK_NULL_HANDLE;
      VkResult res = create_mesh_pipeline_raw(&c, layout, "neg_payload20k.task.spv",
                                              "neg_payload20k.mesh.spv", "triangle.frag.spv",
                                              0, "main", &bad);
      neg_err |= check_negative_pipe(&c, "oversized-payload-20k", res, bad);
   }

   /* 5. Oversized 40 KiB task shared memory (when device maxTaskSharedMemorySize < 40960) */
   if (c.mesh_props.maxTaskSharedMemorySize < 40960u) {
      VkPipeline bad = VK_NULL_HANDLE;
      VkResult res = create_mesh_pipeline_raw(&c, layout, "neg_shared40k.task.spv",
                                              "payload.mesh.spv", "triangle.frag.spv",
                                              0, "main", &bad);
      neg_err |= check_negative_pipe(&c, "oversized-shared-40k", res, bad);
   }

   /* 6. Fragment shader reads gl_ClipDistance[0] undeclared by mesh shader */
   if (c.has_clip) {
      VkPipeline bad = VK_NULL_HANDLE;
      VkResult res = create_mesh_pipeline_raw(&c, layout, NULL, "triangle.mesh.spv",
                                              "neg_clip_read.frag.spv", 0, "main", &bad);
      neg_err |= check_negative_pipe(&c, "undeclared-clip-distance", res, bad);
   }

   /* Finally, verify device & remote host context stay healthy with a real draw! */
   if (create_target(&c, 1, &img) ||
       create_buf(&c, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &readback) ||
       create_mesh_pipeline(&c, layout, NULL, "triangle.mesh.spv", "triangle.frag.spv", 0, &valid_pipe) ||
       alloc_cmd(&c, &cmd))
      goto out;

   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   if (check("vkBeginCommandBuffer", vkBeginCommandBuffer(cmd, &bi)))
      goto out;
   cmd_img_barrier(cmd, &img, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
   cmd_begin_pass(cmd, &img, VK_ATTACHMENT_LOAD_OP_CLEAR, 0);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, valid_pipe);
   c.cmd_draw_mesh(cmd, 1, 1, 1);
   vkCmdEndRendering(cmd);
   cmd_copy_readback(cmd, &img, readback.buf);
   if (check("vkEndCommandBuffer", vkEndCommandBuffer(cmd)) ||
       submit_wait(&c, cmd, TIMEOUT_DEFAULT))
      goto out;

   int pix_err = compare_tri((const uint8_t *)readback.map, 0, 0);
   failed = neg_err || pix_err;

out:
   if (valid_pipe) vkDestroyPipeline(c.device, valid_pipe, NULL);
   if (layout) vkDestroyPipelineLayout(c.device, layout, NULL);
   destroy_buf(&c, &readback);
   destroy_target(&c, &img);
   fini_ctx(&c);
   return failed;
}

/* ---------- cts-layouts: 256/256 dynamic indexing, perprimitiveEXT, component gl_Position, >32 KiB spill, 16-bit IO ---------- */

static int
run_cts_subcase(struct ctx *c, VkPipelineLayout layout, const struct gpu_img *img,
                const struct gpu_buf *readback, const char *mesh_spv,
                const char *frag_spv, uint8_t eb, uint8_t eg, uint8_t er,
                const char *label)
{
   VkPipeline pipe = VK_NULL_HANDLE;
   VkCommandBuffer cmd = VK_NULL_HANDLE;
   int err = 1;

   if (create_mesh_pipeline(c, layout, NULL, mesh_spv, frag_spv, 0, &pipe) ||
       alloc_cmd(c, &cmd))
      goto out;

   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   if (check("vkBeginCommandBuffer", vkBeginCommandBuffer(cmd, &bi)))
      goto out;
   cmd_img_barrier(cmd, img, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0,
                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
   cmd_begin_pass(cmd, img, VK_ATTACHMENT_LOAD_OP_CLEAR, 0);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
   c->cmd_draw_mesh(cmd, 1, 1, 1);
   vkCmdEndRendering(cmd);
   cmd_copy_readback(cmd, img, readback->buf);
   if (check("vkEndCommandBuffer", vkEndCommandBuffer(cmd)) ||
       submit_wait(c, cmd, TIMEOUT_DEFAULT))
      goto out;

   err = compare_centered_color((const uint8_t *)readback->map, eb, eg, er, label);

out:
   if (cmd) vkFreeCommandBuffers(c->device, c->pool, 1, &cmd);
   if (pipe) vkDestroyPipeline(c->device, pipe, NULL);
   return err;
}

static int
run_cts_layouts(void)
{
   struct case_reqs r = {
      .want_16bit = true,
      .min_mesh_verts = 256,
   };
   struct ctx c;
   int rc = init_ctx(&c, "cts-layouts", &r);
   if (rc != 0)
      return rc;

   int failed = 1;
   struct gpu_img img = {0};
   struct gpu_buf readback = {0};
   VkPipelineLayout layout = VK_NULL_HANDLE;

   if (create_target(&c, 1, &img) ||
       create_buf(&c, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &readback) ||
       create_layout(&c, VK_NULL_HANDLE, 0, 0, &layout))
      goto out;

   failed = 0;
   failed |= run_cts_subcase(&c, layout, &img, &readback,
                             "cts_perprim256.mesh.spv", "cts_perprim256.frag.spv",
                             0, 255, 0, "cts-layouts[perprim256]");
   failed |= run_cts_subcase(&c, layout, &img, &readback,
                             "cts_pos_comp.mesh.spv", "triangle.frag.spv",
                             0, 0, 255, "cts-layouts[pos-components]");
   failed |= run_cts_subcase(&c, layout, &img, &readback,
                             "cts_over32kb_vert.mesh.spv", "cts_over32kb_vert.frag.spv",
                             255, 0, 0, "cts-layouts[over32kb-vert]");
   failed |= run_cts_subcase(&c, layout, &img, &readback,
                             "cts_over32kb_prim.mesh.spv", "cts_over32kb_prim.frag.spv",
                             255, 255, 0, "cts-layouts[over32kb-prim]");
   if (c.has_16bit) {
      failed |= run_cts_subcase(&c, layout, &img, &readback,
                                "cts_io16.mesh.spv", "cts_io16.frag.spv",
                                0, 255, 255, "cts-layouts[io16]");
   }

out:
   if (layout) vkDestroyPipelineLayout(c.device, layout, NULL);
   destroy_buf(&c, &readback);
   destroy_target(&c, &img);
   fini_ctx(&c);
   return failed;
}

/* ---------- global-invocation-id: gl_GlobalInvocationID in task and mesh ---------- */

static void
begin_target_pass(VkCommandBuffer cmd, const struct gpu_img *img)
{
   cmd_img_barrier(cmd, img, VK_PIPELINE_STAGE_2_COPY_BIT, 0,
                   VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                   VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                   VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
   cmd_begin_pass(cmd, img, VK_ATTACHMENT_LOAD_OP_CLEAR, 0);
}

/* Counts the pixels of a rectangle that differ from expected and reports the
 * first one. */
static unsigned
count_rect(const uint8_t *pixels, int x0, int y0, int w, int h,
           const uint8_t expected[4], const char *label)
{
   unsigned errors = 0;
   for (int y = y0; y < y0 + h; ++y) {
      for (int x = x0; x < x0 + w; ++x) {
         const uint8_t *actual = pixels + 4 * (y * W + x);
         if (!memcmp(expected, actual, 4))
            continue;
         if (++errors == 1)
            fprintf(stderr, "%s: first diff at %d,%d: BGRA %u,%u,%u,%u, expected %u,%u,%u,%u\n",
                    label, x, y, actual[0], actual[1], actual[2], actual[3],
                    expected[0], expected[1], expected[2], expected[3]);
      }
   }
   return errors;
}

static int
run_global_invocation_id(void)
{
   struct case_reqs r = { .need_task = true };
   struct ctx c;
   int rc = init_ctx(&c, "global-invocation-id", &r);
   if (rc != 0)
      return rc;

   /* All draw the same 32 x 16 cells, by different ways to split the grid */
   static const struct {
      const char *name, *task, *mesh;
      uint32_t grid[3];
   } cases[] = {
      { "mesh only", NULL, "global_id.mesh.spv", { 8, 4, 2 } },
      { "task", "global_id.task.spv", "global_id_task.mesh.spv", { 2, 4, 1 } },
      { "paired grid", "global_id_pair.task.spv", "global_id_task.mesh.spv", { 2, 4, 1 } },
      { "task records", "global_id_record.task.spv", "global_id_task.mesh.spv", { 2, 4, 1 } },
   };
   const uint32_t mesh_grid[4] = { 4, 2, 1, 0 };

   int failed = 1;
   struct gpu_img img = {0};
   struct gpu_buf readback = {0};
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkPipeline pipe = VK_NULL_HANDLE;
   VkCommandBuffer cmd = VK_NULL_HANDLE;

   if (create_target(&c, 1, &img) ||
       create_buf(&c, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &readback) ||
       create_layout(&c, VK_NULL_HANDLE, sizeof(mesh_grid), VK_SHADER_STAGE_TASK_BIT_EXT, &layout) ||
       alloc_cmd(&c, &cmd))
      goto out;

   int errors = 0;
   for (uint32_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
      if (create_mesh_pipeline(&c, layout, cases[i].task, cases[i].mesh,
                               "flat.frag.spv", 0, &pipe))
         goto out;
      VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
      if (check("vkBeginCommandBuffer", vkBeginCommandBuffer(cmd, &bi)))
         goto out;
      begin_target_pass(cmd, &img);
      vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
      vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_TASK_BIT_EXT, 0, sizeof(mesh_grid), mesh_grid);
      c.cmd_draw_mesh(cmd, cases[i].grid[0], cases[i].grid[1], cases[i].grid[2]);
      vkCmdEndRendering(cmd);
      cmd_copy_readback(cmd, &img, readback.buf);
      if (check("vkEndCommandBuffer", vkEndCommandBuffer(cmd)) ||
          submit_wait(&c, cmd, TIMEOUT_DEFAULT))
         goto out;

      unsigned bad = 0;
      for (int row = 0; row < 16; ++row) {
         for (int col = 0; col < 32; ++col) {
            /* A cell that is missing or drawn elsewhere has another colour;
             * blue is off where the ID disagrees with its definition. */
            const uint8_t expected[4] = { 255, (uint8_t)(row * 16), (uint8_t)(col * 8), 255 };
            bad += count_rect(readback.map, col * 8, row * 16, 8, 16, expected, cases[i].name) != 0;
         }
      }
      printf("global-invocation-id[%s]: %u of 512 cells differ\n", cases[i].name, bad);
      errors |= bad != 0;
      vkDestroyPipeline(c.device, pipe, NULL);
      pipe = VK_NULL_HANDLE;
   }
   failed = errors;

out:
   if (pipe) vkDestroyPipeline(c.device, pipe, NULL);
   if (layout) vkDestroyPipelineLayout(c.device, layout, NULL);
   destroy_buf(&c, &readback);
   destroy_target(&c, &img);
   fini_ctx(&c);
   return failed;
}

/* ---------- provoking-last: first and last vertex modes, switched in one pass ---------- */

enum { CELL = 32, PROVOKING_COLUMNS = 5 };

static int
run_provoking_last(void)
{
   struct case_reqs r = {
      .need_provoking_last = true,
      .need_clip_cull = true,
      .min_mesh_out_components = 128,
      .min_frag_in_components = 124,
   };
   struct ctx c;
   int rc = init_ctx(&c, "provoking-last", &r);
   if (rc != 0)
      return rc;

   enum coverage { FULL, LEFT_HALF, ROW_16 };
   static const struct {
      const char *name, *mesh, *frag;
      enum coverage coverage;
   } rows[] = {
      { "triangle", "provoking_tri.mesh.spv", "flat.frag.spv", FULL },
      { "triangle, split indices", "provoking_tri_split.mesh.spv", "flat.frag.spv", FULL },
      { "clip and cull distance", "provoking_clip.mesh.spv", "flat.frag.spv", LEFT_HALF },
      { "interpolated spill", "provoking_spill.mesh.spv", "provoking_spill.frag.spv", FULL },
      { "flat spill", "provoking_spill_flat.mesh.spv", "provoking_spill_flat.frag.spv", FULL },
      { "line", "provoking_line.mesh.spv", "flat.frag.spv", ROW_16 },
      { "line, split indices", "provoking_line_split.mesh.spv", "flat.frag.spv", ROW_16 },
   };
   /* Pipelines alternate within the pass; the dynamic one is bound once and
    * draws in both modes. */
   static const struct {
      const char *name;
      enum provoking state;
      bool last;
   } columns[PROVOKING_COLUMNS] = {
      { "static first", PROVOKING_FIRST, false },
      { "static last", PROVOKING_LAST, true },
      { "dynamic first", PROVOKING_DYNAMIC, false },
      { "dynamic last", PROVOKING_DYNAMIC, true },
      { "static first again", PROVOKING_FIRST, false },
   };
   enum { ROWS = sizeof(rows) / sizeof(rows[0]) };

   int failed = 1;
   struct gpu_img img = {0};
   struct gpu_buf readback = {0};
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkPipeline pipes[ROWS][PROVOKING_DYNAMIC + 1] = {{0}};
   VkCommandBuffer cmd = VK_NULL_HANDLE;

   if (create_target(&c, 1, &img) ||
       create_buf(&c, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &readback) ||
       create_layout(&c, VK_NULL_HANDLE, 0, 0, &layout) ||
       alloc_cmd(&c, &cmd))
      goto out;
   if (!c.has_dynamic_provoking)
      puts("provoking-last: no dynamic provoking vertex mode, static only");
   for (int i = 0; i < ROWS; ++i) {
      for (int p = PROVOKING_FIRST; p <= PROVOKING_DYNAMIC; ++p) {
         if (p == PROVOKING_DYNAMIC && !c.has_dynamic_provoking)
            continue;
         /* The triangles face front, so a turned winding would cull them. */
         const struct raster_state state = {
            .provoking = (enum provoking)p,
            .cull = VK_CULL_MODE_BACK_BIT,
            .dynamic_viewport = true,
         };
         if (check(rows[i].name, create_pipeline_state(&c, layout, NULL, rows[i].mesh, rows[i].frag,
                                                       0, NULL, &state, &pipes[i][p])))
            goto out;
      }
   }

   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   if (check("vkBeginCommandBuffer", vkBeginCommandBuffer(cmd, &bi)))
      goto out;
   begin_target_pass(cmd, &img);
   for (int i = 0; i < ROWS; ++i) {
      VkPipeline bound = VK_NULL_HANDLE;
      for (int k = 0; k < PROVOKING_COLUMNS; ++k) {
         VkPipeline pipe = pipes[i][columns[k].state];
         if (!pipe)
            continue;
         if (pipe != bound)
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
         bound = pipe;
         if (columns[k].state == PROVOKING_DYNAMIC)
            c.cmd_set_provoking(cmd, columns[k].last ? VK_PROVOKING_VERTEX_MODE_LAST_VERTEX_EXT
                                                     : VK_PROVOKING_VERTEX_MODE_FIRST_VERTEX_EXT);
         VkViewport vp = { (float)(k * CELL), (float)(i * CELL), CELL, CELL, 0, 1 };
         vkCmdSetViewport(cmd, 0, 1, &vp);
         c.cmd_draw_mesh(cmd, 1, 1, 1);
      }
   }
   vkCmdEndRendering(cmd);
   cmd_copy_readback(cmd, &img, readback.buf);
   if (check("vkEndCommandBuffer", vkEndCommandBuffer(cmd)) ||
       submit_wait(&c, cmd, TIMEOUT_DEFAULT))
      goto out;

   static const uint8_t black[4] = { 0, 0, 0, 255 };
   static const uint8_t first[4] = { 0, 255, 255, 255 }; /* yellow */
   static const uint8_t last[4] = { 255, 0, 255, 255 };  /* magenta */
   int errors = 0;
   for (int i = 0; i < ROWS; ++i) {
      for (int k = 0; k < PROVOKING_COLUMNS; ++k) {
         if (!pipes[i][columns[k].state])
            continue;
         const uint8_t *want = columns[k].last ? last : first;
         const int x = k * CELL, y = i * CELL;
         char label[80];
         snprintf(label, sizeof(label), "provoking-last[%s, %s]", rows[i].name, columns[k].name);
         unsigned bad;
         if (rows[i].coverage == LEFT_HALF) {
            bad = count_rect(readback.map, x, y, CELL / 2, CELL, want, label) +
                  count_rect(readback.map, x + CELL / 2, y, CELL / 2, CELL, black, label);
         } else if (rows[i].coverage == ROW_16) {
            bad = count_rect(readback.map, x, y, CELL, 16, black, label) +
                  count_rect(readback.map, x, y + 16, CELL, 1, want, label) +
                  count_rect(readback.map, x, y + 17, CELL, CELL - 17, black, label);
         } else {
            bad = count_rect(readback.map, x, y, CELL, CELL, want, label);
         }
         if (bad)
            printf("%s: %u of %d pixels differ\n", label, bad, CELL * CELL);
         errors |= bad != 0;
      }
   }
   printf("provoking-last: %s\n", errors ? "wrong pixels" : "all cells match");
   failed = errors;

out:
   for (int i = 0; i < ROWS; ++i)
      for (int p = 0; p <= PROVOKING_DYNAMIC; ++p)
         if (pipes[i][p]) vkDestroyPipeline(c.device, pipes[i][p], NULL);
   if (layout) vkDestroyPipelineLayout(c.device, layout, NULL);
   destroy_buf(&c, &readback);
   destroy_target(&c, &img);
   fini_ctx(&c);
   return failed;
}

/* ---------- lines: which pixels a mesh shader's lines cover ---------- */

struct line_push {
   float ends[4];
   float tint[4];
};

static int
run_lines(void)
{
   struct case_reqs r = {0};
   struct ctx c;
   int rc = init_ctx(&c, "lines", &r);
   if (rc != 0)
      return rc;

   /* Each viewport's line runs from edge to edge. The heights are odd, so
    * that the line lies on the centres of the middle row, except for the
    * last, which lies on the edge between two rows. */
   static const struct {
      const char *name;
      int x, y, w, h;
      bool reverse;
      bool after_vertex; /* a vertex shader's line first, in the top row */
      bool vertical;     /* downward vertical line (x=0, y=-1..1), like max_lines */
   } lines[] = {
      { "one pixel at 0,0", 0, 0, 1, 1, false, false, false },
      { "8 x 5", 16, 16, 8, 5, false, false, false },
      { "8 x 5 reversed", 32, 16, 8, 5, true, false, false },
      { "8 x 5 after a vertex shader's", 48, 16, 8, 5, false, true, false },
      { "full width", 0, 40, W, 5, false, false, false },
      { "full width reversed", 0, 56, W, 5, true, false, false },
      { "one pixel in the last corner", W - 1, H - 1, 1, 1, false, false, false },
      { "between two rows", 16, 80, 8, 8, false, false, false },
      { "vertical 1 x 16 downward", 128, 100, 1, 16, false, false, true },
   };
   enum { LINES = sizeof(lines) / sizeof(lines[0]) };

   int failed = 1;
   struct gpu_img img = {0};
   struct gpu_buf readback = {0};
   uint8_t *want = calloc(W * H, 1); /* 0: clear, 1: line, 2: either */
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VkPipeline mesh = VK_NULL_HANDLE, vert = VK_NULL_HANDLE;
   VkCommandBuffer cmd = VK_NULL_HANDLE;
   const VkShaderStageFlags stages = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_MESH_BIT_EXT;
   const struct raster_state mesh_state = { .dynamic_viewport = true };
   const struct raster_state vert_state = { .dynamic_viewport = true, .vertex_lines = true };

   if (!want || create_target(&c, 1, &img) ||
       create_buf(&c, W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, &readback) ||
       create_layout(&c, VK_NULL_HANDLE, sizeof(struct line_push), stages, &layout) ||
       check("mesh line pipeline", create_pipeline_state(&c, layout, NULL, "line.mesh.spv", "flat.frag.spv",
                                                         0, NULL, &mesh_state, &mesh)) ||
       check("vertex line pipeline", create_pipeline_state(&c, layout, NULL, "line.vert.spv", "flat.frag.spv",
                                                           0, NULL, &vert_state, &vert)) ||
       alloc_cmd(&c, &cmd))
      goto out;

   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   if (check("vkBeginCommandBuffer", vkBeginCommandBuffer(cmd, &bi)))
      goto out;
   begin_target_pass(cmd, &img);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mesh);
   for (int i = 0; i < LINES; ++i) {
      VkViewport vp = { (float)lines[i].x, (float)lines[i].y,
                        (float)lines[i].w, (float)lines[i].h, 0, 1 };
      vkCmdSetViewport(cmd, 0, 1, &vp);
      struct line_push pc = { .ends = { -1, 0, 1, 0 }, .tint = { 0, 1, 1, 1 } };
      if (lines[i].after_vertex) {
         /* The viewport stays set, so only the change of shader can undo
          * what the driver did to it for the first line. Keep the vertex
          * line inside the viewport so the -1/256 px line_bias does not
          * spill into pixel x-1 under the full-target scissor. */
         pc.ends[0] = -0.5f;
         pc.ends[2] = 0.5f;
         pc.ends[1] = pc.ends[3] = 1.0f / (float)lines[i].h - 1.0f;
         vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, vert);
         vkCmdPushConstants(cmd, layout, stages, 0, sizeof(pc), &pc);
         vkCmdDraw(cmd, 2, 1, 0, 0);
         vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mesh);
         pc.ends[0] = -1.0f;
         pc.ends[2] = 1.0f;
         pc.ends[1] = pc.ends[3] = 0.0f;
         memset(want + lines[i].y * W + lines[i].x, 2, (size_t)lines[i].w);
      }
      if (lines[i].vertical) {
         pc.ends[0] = 0.0f;
         pc.ends[1] = -1.0f;
         pc.ends[2] = 0.0f;
         pc.ends[3] = 1.0f;
      } else if (lines[i].reverse) {
         pc.ends[0] = 1.0f;
         pc.ends[2] = -1.0f;
      }
      vkCmdPushConstants(cmd, layout, stages, 0, sizeof(pc), &pc);
      c.cmd_draw_mesh(cmd, 1, 1, 1);
   }
   vkCmdEndRendering(cmd);
   cmd_copy_readback(cmd, &img, readback.buf);
   if (check("vkEndCommandBuffer", vkEndCommandBuffer(cmd)) ||
       submit_wait(&c, cmd, TIMEOUT_DEFAULT))
      goto out;

   static const uint8_t black[4] = { 0, 0, 0, 255 }, cyan[4] = { 255, 255, 0, 255 };
   const uint8_t *px = readback.map;
   int errors = 0;
   for (int i = 0; i < LINES; ++i) {
      if (lines[i].vertical) {
         int col = lines[i].x + lines[i].w / 2;
         for (int r = 0; r < lines[i].h; ++r)
            want[(lines[i].y + r) * W + col] = 1;
         unsigned missing = count_rect(px, col, lines[i].y, 1, lines[i].h, cyan, lines[i].name);
         printf("lines[%s]: %u of %d pixels missing\n", lines[i].name, missing, lines[i].h);
         errors |= missing != 0;
         continue;
      }
      int row = lines[i].y + lines[i].h / 2;
      /* Either row will do between two, but only one, and the whole of it */
      if (!(lines[i].h & 1) && !memcmp(px + 4 * ((row - 1) * W + lines[i].x), cyan, 4))
         row--;
      memset(want + row * W + lines[i].x, 1, (size_t)lines[i].w);
      unsigned missing = count_rect(px, lines[i].x, row, lines[i].w, 1, cyan, lines[i].name);
      printf("lines[%s]: %u of %d pixels missing\n", lines[i].name, missing, lines[i].w);
      errors |= missing != 0;
   }
   unsigned stray = 0;
   for (int y = 0; y < H; ++y)
      for (int x = 0; x < W; ++x)
         if (!want[y * W + x])
            stray += count_rect(px, x, y, 1, 1, black, "lines[outside]");
   printf("lines: %u stray pixels\n", stray);
   failed = errors || stray;

out:
   if (vert) vkDestroyPipeline(c.device, vert, NULL);
   if (mesh) vkDestroyPipeline(c.device, mesh, NULL);
   if (layout) vkDestroyPipelineLayout(c.device, layout, NULL);
   free(want);
   destroy_buf(&c, &readback);
   destroy_target(&c, &img);
   fini_ctx(&c);
   return failed;
}

int
main(int argc, char **argv)
{
   if (argc != 2)
      return 2;
   const char *mode = argv[1];
   if (!strcmp(mode, "direct") || !strcmp(mode, "indirect") ||
       !strcmp(mode, "count") || !strcmp(mode, "count-skip") ||
       !strcmp(mode, "task"))
      return run_basic(mode);
   if (!strcmp(mode, "compute-barrier"))
      return run_compute_barrier();
   if (!strcmp(mode, "task-side-effects"))
      return run_task_side_effects();
   if (!strcmp(mode, "payload16k"))
      return run_payload16k();
   if (!strcmp(mode, "shared32k"))
      return run_shared32k();
   if (!strcmp(mode, "large-grid"))
      return run_large_grid();
   if (!strcmp(mode, "spill-mixed"))
      return run_spill_mixed();
   if (!strcmp(mode, "clip-cull"))
      return run_clip_cull();
   if (!strcmp(mode, "multiview"))
      return run_multiview();
   if (!strcmp(mode, "conditional"))
      return run_conditional();
   if (!strcmp(mode, "resubmit"))
      return run_resubmit();
   if (!strcmp(mode, "pipeline-switch"))
      return run_pipeline_switch();
   if (!strcmp(mode, "queries"))
      return run_queries();
   if (!strcmp(mode, "edge-draws"))
      return run_edge_draws();
   if (!strcmp(mode, "link-errors"))
      return run_link_errors();
   if (!strcmp(mode, "cts-layouts"))
      return run_cts_layouts();
   if (!strcmp(mode, "global-invocation-id"))
      return run_global_invocation_id();
   if (!strcmp(mode, "provoking-last"))
      return run_provoking_last();
   if (!strcmp(mode, "lines"))
      return run_lines();
   fprintf(stderr, "unknown mode: %s\n", mode);
   return 2;
}
