/*
 * Headless VK_KHR_ray_tracing_pipeline regression suite for KosmicKrisp.
 * SPDX-License-Identifier: MIT
 */

#include <vulkan/vulkan.h>

#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SKIP_CODE 77
#define TIMEOUT_NS (10ull * 1000ull * 1000ull * 1000ull)

static void
die(const char *msg)
{
   fprintf(stderr, "ERROR: %s\n", msg);
   exit(1);
}

#define CHECK(cond, ...)                                                       \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "FAIL (%s:%d): ", __FILE__, __LINE__);                \
         fprintf(stderr, __VA_ARGS__);                                         \
         fprintf(stderr, "\n");                                                \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

#define VK_CHECK(expr)                                                         \
   do {                                                                        \
      VkResult _r = (expr);                                                    \
      if (_r != VK_SUCCESS) {                                                  \
         fprintf(stderr, "VK_ERROR (%s:%d): %s -> %d\n", __FILE__, __LINE__,   \
                 #expr, (int)_r);                                              \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static uint64_t
align_up(uint64_t v, uint64_t a)
{
   return a ? ((v + a - 1u) & ~(a - 1u)) : v;
}

static bool
nearf(float a, float b, float eps)
{
   return fabsf(a - b) <= eps;
}

struct buf {
   VkBuffer handle;
   VkDeviceMemory mem;
   void *map;
   VkDeviceAddress addr;
   VkDeviceSize size;
};

struct accel {
   struct buf storage;
   VkAccelerationStructureKHR handle;
   VkDeviceAddress addr;
   VkDeviceSize size;
};

struct ctx {
   VkInstance instance;
   VkPhysicalDevice pdev;
   VkPhysicalDeviceProperties props;
   VkPhysicalDeviceMemoryProperties mem_props;
   VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props;
   VkPhysicalDeviceRayTracingPipelinePropertiesKHR rt_props;
   VkDevice dev;
   uint32_t gfx_family;
   VkQueue queue;
   VkCommandPool pool;
   uint32_t scratch_align;
   bool has_pipeline_library;

   PFN_vkGetAccelerationStructureBuildSizesKHR get_as_sizes;
   PFN_vkCreateAccelerationStructureKHR create_as;
   PFN_vkDestroyAccelerationStructureKHR destroy_as;
   PFN_vkGetAccelerationStructureDeviceAddressKHR get_as_addr;
   PFN_vkCmdBuildAccelerationStructuresKHR cmd_build_as;

   PFN_vkCreateRayTracingPipelinesKHR create_rt_pipelines;
   PFN_vkGetRayTracingShaderGroupHandlesKHR get_rt_handles;
   PFN_vkGetRayTracingShaderGroupStackSizeKHR get_rt_stack_size;
   PFN_vkCmdSetRayTracingPipelineStackSizeKHR cmd_set_rt_stack_size;
   PFN_vkCmdTraceRaysKHR cmd_trace_rays;
   PFN_vkCmdTraceRaysIndirectKHR cmd_trace_rays_indirect;
};

static bool
has_ext(const VkExtensionProperties *exts, uint32_t count, const char *name)
{
   for (uint32_t i = 0; i < count; i++) {
      if (strcmp(exts[i].extensionName, name) == 0)
         return true;
   }
   return false;
}

static uint32_t
find_mem_type(const struct ctx *c, uint32_t bits, VkMemoryPropertyFlags req)
{
   for (uint32_t i = 0; i < c->mem_props.memoryTypeCount; i++) {
      if ((bits & (1u << i)) &&
          (c->mem_props.memoryTypes[i].propertyFlags & req) == req)
         return i;
   }
   die("no suitable memory type");
   return 0;
}

static struct buf
buf_create(const struct ctx *c, VkDeviceSize size, VkBufferUsageFlags usage,
           bool host_visible)
{
   struct buf b = {0};
   b.size = size ? size : 16;
   VkBufferCreateInfo bi = {
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = b.size,
      .usage = usage,
      .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
   };
   VK_CHECK(vkCreateBuffer(c->dev, &bi, NULL, &b.handle));

   VkMemoryRequirements mr;
   vkGetBufferMemoryRequirements(c->dev, b.handle, &mr);

   VkMemoryPropertyFlags flags =
      host_visible ? (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)
                   : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
   VkMemoryAllocateFlagsInfo afi = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
      .flags = (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT)
                  ? VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT
                  : 0,
   };
   VkMemoryAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = afi.flags ? &afi : NULL,
      .allocationSize = mr.size,
      .memoryTypeIndex = find_mem_type(c, mr.memoryTypeBits, flags),
   };
   VK_CHECK(vkAllocateMemory(c->dev, &ai, NULL, &b.mem));
   VK_CHECK(vkBindBufferMemory(c->dev, b.handle, b.mem, 0));

   if (host_visible) {
      VK_CHECK(vkMapMemory(c->dev, b.mem, 0, b.size, 0, &b.map));
      memset(b.map, 0, b.size);
   }
   if (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) {
      VkBufferDeviceAddressInfo bdai = {
         .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
         .buffer = b.handle,
      };
      b.addr = vkGetBufferDeviceAddress(c->dev, &bdai);
      CHECK(b.addr != 0, "buffer device address is 0");
   }
   return b;
}

static void
buf_destroy(const struct ctx *c, struct buf *b)
{
   if (b->map)
      vkUnmapMemory(c->dev, b->mem);
   if (b->handle)
      vkDestroyBuffer(c->dev, b->handle, NULL);
   if (b->mem)
      vkFreeMemory(c->dev, b->mem, NULL);
   memset(b, 0, sizeof(*b));
}

static VkShaderModule
load_shader(const struct ctx *c, const char *path)
{
   FILE *f = fopen(path, "rb");
   CHECK(f != NULL, "cannot open shader %s", path);
   fseek(f, 0, SEEK_END);
   long sz = ftell(f);
   CHECK(sz > 0 && (sz % 4) == 0, "bad shader size %ld for %s", sz, path);
   fseek(f, 0, SEEK_SET);
   uint32_t *code = malloc((size_t)sz);
   CHECK(code != NULL, "oom reading shader");
   CHECK(fread(code, 1, (size_t)sz, f) == (size_t)sz, "short read %s", path);
   fclose(f);

   VkShaderModuleCreateInfo ci = {
      .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
      .codeSize = (size_t)sz,
      .pCode = code,
   };
   VkShaderModule mod;
   VK_CHECK(vkCreateShaderModule(c->dev, &ci, NULL, &mod));
   free(code);
   return mod;
}

static VkCommandBuffer
cmd_begin(const struct ctx *c)
{
   VkCommandBufferAllocateInfo ai = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = c->pool,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
      .commandBufferCount = 1,
   };
   VkCommandBuffer cmd;
   VK_CHECK(vkAllocateCommandBuffers(c->dev, &ai, &cmd));
   VkCommandBufferBeginInfo bi = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
      .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
   };
   VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
   return cmd;
}

static void
cmd_mem_barrier(VkCommandBuffer cmd, VkPipelineStageFlags2 src_stage,
                VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage,
                VkAccessFlags2 dst_access);

static void
cmd_submit_wait(const struct ctx *c, VkCommandBuffer cmd)
{
   cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                   VK_ACCESS_2_MEMORY_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_HOST_BIT,
                   VK_ACCESS_2_HOST_READ_BIT);
   VK_CHECK(vkEndCommandBuffer(cmd));
   VkFenceCreateInfo fci = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
   VkFence fence;
   VK_CHECK(vkCreateFence(c->dev, &fci, NULL, &fence));
   VkSubmitInfo si = {
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
      .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   };
   VK_CHECK(vkQueueSubmit(c->queue, 1, &si, fence));
   VK_CHECK(vkWaitForFences(c->dev, 1, &fence, VK_TRUE, TIMEOUT_NS));
   vkDestroyFence(c->dev, fence, NULL);
   vkFreeCommandBuffers(c->dev, c->pool, 1, &cmd);
}

static void
cmd_mem_barrier(VkCommandBuffer cmd, VkPipelineStageFlags2 src_stage,
                VkAccessFlags2 src_access, VkPipelineStageFlags2 dst_stage,
                VkAccessFlags2 dst_access)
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
check_default_off(void)
{
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "kosm-rt-default-off",
      .apiVersion = VK_API_VERSION_1_3,
   };
   VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VkInstance instance = VK_NULL_HANDLE;
   VK_CHECK(vkCreateInstance(&ici, NULL, &instance));

   uint32_t dev_count = 0;
   VK_CHECK(vkEnumeratePhysicalDevices(instance, &dev_count, NULL));
   if (dev_count == 0) {
      vkDestroyInstance(instance, NULL);
      exit(SKIP_CODE);
   }
   VkPhysicalDevice *devs = calloc(dev_count, sizeof(*devs));
   VK_CHECK(vkEnumeratePhysicalDevices(instance, &dev_count, devs));

   bool checked_any = false;
   for (uint32_t i = 0; i < dev_count; i++) {
      VkPhysicalDeviceDriverProperties dp = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
      };
      VkPhysicalDeviceProperties2 p2 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
         .pNext = &dp,
      };
      vkGetPhysicalDeviceProperties2(devs[i], &p2);
      if (dp.driverID != VK_DRIVER_ID_MESA_KOSMICKRISP)
         continue;

      uint32_t ec = 0;
      vkEnumerateDeviceExtensionProperties(devs[i], NULL, &ec, NULL);
      VkExtensionProperties *exts = calloc(ec, sizeof(*exts));
      vkEnumerateDeviceExtensionProperties(devs[i], NULL, &ec, exts);

      bool has_rtp =
         has_ext(exts, ec, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME);
      bool has_plib =
         has_ext(exts, ec, VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);
      free(exts);

      CHECK(!has_rtp, "device %s advertised VK_KHR_ray_tracing_pipeline by default",
            p2.properties.deviceName);
      CHECK(!has_plib, "device %s advertised VK_KHR_pipeline_library by default",
            p2.properties.deviceName);
      checked_any = true;
   }
   free(devs);
   vkDestroyInstance(instance, NULL);
   CHECK(checked_any, "no physical devices checked");
   puts("default-off verification OK (KHR_ray_tracing_pipeline & KHR_pipeline_library hidden)");
}

static void
ctx_init(struct ctx *c)
{
   memset(c, 0, sizeof(*c));
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "kosm-rt-pipeline",
      .apiVersion = VK_API_VERSION_1_3,
   };
   VkInstanceCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   };
   VK_CHECK(vkCreateInstance(&ici, NULL, &c->instance));

   uint32_t dev_count = 0;
   VK_CHECK(vkEnumeratePhysicalDevices(c->instance, &dev_count, NULL));
   if (dev_count == 0) {
      fprintf(stderr, "No Vulkan physical devices\n");
      exit(SKIP_CODE);
   }
   VkPhysicalDevice *devs = calloc(dev_count, sizeof(*devs));
   VK_CHECK(vkEnumeratePhysicalDevices(c->instance, &dev_count, devs));

   bool found = false;
   for (uint32_t i = 0; i < dev_count; i++) {
      VkPhysicalDeviceDriverProperties dp = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
      };
      VkPhysicalDeviceProperties2 dp2 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
         .pNext = &dp,
      };
      vkGetPhysicalDeviceProperties2(devs[i], &dp2);
      if (dp.driverID != VK_DRIVER_ID_MESA_KOSMICKRISP)
         continue;

      uint32_t ec = 0;
      vkEnumerateDeviceExtensionProperties(devs[i], NULL, &ec, NULL);
      VkExtensionProperties *exts = calloc(ec, sizeof(*exts));
      vkEnumerateDeviceExtensionProperties(devs[i], NULL, &ec, exts);

      bool ok = has_ext(exts, ec, VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) &&
                has_ext(exts, ec, VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME) &&
                has_ext(exts, ec, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
      bool plib = has_ext(exts, ec, VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);
      free(exts);
      if (!ok)
         continue;

      VkPhysicalDeviceAccelerationStructureFeaturesKHR asf = {
         .sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
      };
      VkPhysicalDeviceRayTracingPipelineFeaturesKHR rtpf = {
         .sType =
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR,
         .pNext = &asf,
      };
      VkPhysicalDeviceVulkan12Features f12 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
         .pNext = &rtpf,
      };
      VkPhysicalDeviceVulkan13Features f13 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
         .pNext = &f12,
      };
      VkPhysicalDeviceFeatures2 f2 = {
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
         .pNext = &f13,
      };
      vkGetPhysicalDeviceFeatures2(devs[i], &f2);
      if (!asf.accelerationStructure || !rtpf.rayTracingPipeline ||
          !rtpf.rayTracingPipelineTraceRaysIndirect ||
          !f12.bufferDeviceAddress || !f13.synchronization2)
         continue;

      c->pdev = devs[i];
      c->has_pipeline_library = plib;
      found = true;
      break;
   }
   free(devs);
   if (!found) {
      fprintf(stderr, "No physical device advertising VK_KHR_ray_tracing_pipeline\n");
      exit(SKIP_CODE);
   }

   c->as_props.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR;
   c->rt_props.sType =
      VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_PROPERTIES_KHR;
   c->rt_props.pNext = &c->as_props;
   VkPhysicalDeviceProperties2 p2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
      .pNext = &c->rt_props,
   };
   vkGetPhysicalDeviceProperties2(c->pdev, &p2);
   c->props = p2.properties;
   c->scratch_align =
      c->as_props.minAccelerationStructureScratchOffsetAlignment
         ? c->as_props.minAccelerationStructureScratchOffsetAlignment
         : 256u;
   vkGetPhysicalDeviceMemoryProperties(c->pdev, &c->mem_props);

   CHECK(c->rt_props.shaderGroupHandleSize > 0, "shaderGroupHandleSize == 0");
   CHECK(c->rt_props.shaderGroupBaseAlignment >= c->rt_props.shaderGroupHandleSize,
         "bad shaderGroupBaseAlignment");
   CHECK(c->rt_props.maxRayRecursionDepth >= 2,
         "maxRayRecursionDepth %u < 2", c->rt_props.maxRayRecursionDepth);

   printf("Device: %s (handleSize=%u, baseAlign=%u, handleAlign=%u, maxRec=%u, maxStride=%u, plib=%d)\n",
          c->props.deviceName, c->rt_props.shaderGroupHandleSize,
          c->rt_props.shaderGroupBaseAlignment,
          c->rt_props.shaderGroupHandleAlignment,
          c->rt_props.maxRayRecursionDepth,
          c->rt_props.maxShaderGroupStride, c->has_pipeline_library);

   uint32_t qfc = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(c->pdev, &qfc, NULL);
   VkQueueFamilyProperties *qfp = calloc(qfc, sizeof(*qfp));
   vkGetPhysicalDeviceQueueFamilyProperties(c->pdev, &qfc, qfp);
   c->gfx_family = UINT32_MAX;
   for (uint32_t i = 0; i < qfc; i++) {
      if ((qfp[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
          (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
         c->gfx_family = i;
         break;
      }
   }
   free(qfp);
   CHECK(c->gfx_family != UINT32_MAX, "no graphics+compute queue family");

   float prio = 1.0f;
   VkDeviceQueueCreateInfo qci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
      .queueFamilyIndex = c->gfx_family,
      .queueCount = 1,
      .pQueuePriorities = &prio,
   };

   const char *exts[8];
   uint32_t ext_count = 0;
   exts[ext_count++] = VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME;
   exts[ext_count++] = VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME;
   exts[ext_count++] = VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME;
   if (c->has_pipeline_library)
      exts[ext_count++] = VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME;

   VkPhysicalDeviceAccelerationStructureFeaturesKHR asf = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
      .accelerationStructure = VK_TRUE,
   };
   VkPhysicalDeviceRayTracingPipelineFeaturesKHR rtpf = {
      .sType =
         VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR,
      .pNext = &asf,
      .rayTracingPipeline = VK_TRUE,
      .rayTracingPipelineTraceRaysIndirect = VK_TRUE,
      .rayTraversalPrimitiveCulling = VK_TRUE,
   };
   VkPhysicalDeviceVulkan12Features f12 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
      .pNext = &rtpf,
      .bufferDeviceAddress = VK_TRUE,
   };
   VkPhysicalDeviceVulkan13Features f13 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
      .pNext = &f12,
      .synchronization2 = VK_TRUE,
   };
   VkPhysicalDeviceFeatures2 f2 = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
      .pNext = &f13,
   };
   VkDeviceCreateInfo dci = {
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .pNext = &f2,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &qci,
      .enabledExtensionCount = ext_count,
      .ppEnabledExtensionNames = exts,
   };
   VK_CHECK(vkCreateDevice(c->pdev, &dci, NULL, &c->dev));
   vkGetDeviceQueue(c->dev, c->gfx_family, 0, &c->queue);

   VkCommandPoolCreateInfo cpci = {
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
      .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
      .queueFamilyIndex = c->gfx_family,
   };
   VK_CHECK(vkCreateCommandPool(c->dev, &cpci, NULL, &c->pool));

#define LOAD(field, name)                                                      \
   c->field = (PFN_##name)vkGetDeviceProcAddr(c->dev, #name);                  \
   CHECK(c->field != NULL, "missing " #name)
   LOAD(get_as_sizes, vkGetAccelerationStructureBuildSizesKHR);
   LOAD(create_as, vkCreateAccelerationStructureKHR);
   LOAD(destroy_as, vkDestroyAccelerationStructureKHR);
   LOAD(get_as_addr, vkGetAccelerationStructureDeviceAddressKHR);
   LOAD(cmd_build_as, vkCmdBuildAccelerationStructuresKHR);
   LOAD(create_rt_pipelines, vkCreateRayTracingPipelinesKHR);
   LOAD(get_rt_handles, vkGetRayTracingShaderGroupHandlesKHR);
   LOAD(get_rt_stack_size, vkGetRayTracingShaderGroupStackSizeKHR);
   LOAD(cmd_set_rt_stack_size, vkCmdSetRayTracingPipelineStackSizeKHR);
   LOAD(cmd_trace_rays, vkCmdTraceRaysKHR);
   LOAD(cmd_trace_rays_indirect, vkCmdTraceRaysIndirectKHR);
#undef LOAD
}

static void
ctx_fini(struct ctx *c)
{
   if (c->dev) {
      vkDeviceWaitIdle(c->dev);
      if (c->pool)
         vkDestroyCommandPool(c->dev, c->pool, NULL);
      vkDestroyDevice(c->dev, NULL);
   }
   if (c->instance)
      vkDestroyInstance(c->instance, NULL);
}

static struct accel
as_build_geoms(const struct ctx *c, VkAccelerationStructureTypeKHR type,
               uint32_t geom_count,
               const VkAccelerationStructureGeometryKHR *geoms,
               const VkAccelerationStructureBuildRangeInfoKHR *ranges)
{
   uint32_t *counts = calloc(geom_count ? geom_count : 1, sizeof(uint32_t));
   for (uint32_t i = 0; i < geom_count; i++)
      counts[i] = ranges[i].primitiveCount;

   VkAccelerationStructureBuildGeometryInfoKHR bgi = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
      .type = type,
      .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
      .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
      .geometryCount = geom_count,
      .pGeometries = geom_count ? geoms : NULL,
   };
   VkAccelerationStructureBuildSizesInfoKHR sizes = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
   };
   c->get_as_sizes(c->dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
                   &bgi, geom_count ? counts : NULL, &sizes);
   free(counts);

   struct accel a = {0};
   a.size = sizes.accelerationStructureSize;
   a.storage = buf_create(c, a.size + 256,
                          VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR |
                             VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                          false);
   VkAccelerationStructureCreateInfoKHR ci = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
      .buffer = a.storage.handle,
      .offset = 0,
      .size = a.size,
      .type = type,
   };
   VK_CHECK(c->create_as(c->dev, &ci, NULL, &a.handle));
   VkAccelerationStructureDeviceAddressInfoKHR dai = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
      .accelerationStructure = a.handle,
   };
   a.addr = c->get_as_addr(c->dev, &dai);

   struct buf scratch =
      buf_create(c, sizes.buildScratchSize + c->scratch_align,
                 VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                 false);
   bgi.dstAccelerationStructure = a.handle;
   bgi.scratchData.deviceAddress = align_up(scratch.addr, c->scratch_align);

   VkCommandBuffer cmd = cmd_begin(c);
   const VkAccelerationStructureBuildRangeInfoKHR *rp =
      geom_count ? ranges : NULL;
   c->cmd_build_as(cmd, 1, &bgi, &rp);
   cmd_mem_barrier(cmd, VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR,
                   VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR,
                   VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                   VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
   cmd_submit_wait(c, cmd);
   buf_destroy(c, &scratch);
   return a;
}

static void
as_destroy(const struct ctx *c, struct accel *a)
{
   if (a->handle)
      c->destroy_as(c->dev, a->handle, NULL);
   buf_destroy(c, &a->storage);
   memset(a, 0, sizeof(*a));
}

static VkTransformMatrixKHR
mat_scale_translate(float sx, float sy, float sz, float tx, float ty, float tz)
{
   VkTransformMatrixKHR m = {.matrix = {
      {sx, 0.0f, 0.0f, tx},
      {0.0f, sy, 0.0f, ty},
      {0.0f, 0.0f, sz, tz},
   }};
   return m;
}

static VkAccelerationStructureInstanceKHR
make_inst(VkTransformMatrixKHR xform, uint32_t custom_idx, uint32_t sbt_off,
          VkDeviceAddress blas_addr)
{
   VkAccelerationStructureInstanceKHR inst = {
      .transform = xform,
      .instanceCustomIndex = custom_idx & 0xffffffu,
      .mask = 0xffu,
      .instanceShaderBindingTableRecordOffset = sbt_off & 0xffffffu,
      .flags = 0u,
      .accelerationStructureReference = blas_addr,
   };
   return inst;
}

static struct accel
build_tlas(const struct ctx *c, uint32_t count,
           const VkAccelerationStructureInstanceKHR *insts)
{
   struct buf inst_buf = {0};
   VkDeviceAddress data_addr = 0;
   if (count > 0) {
      inst_buf = buf_create(
         c, count * sizeof(VkAccelerationStructureInstanceKHR),
         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
         true);
      memcpy(inst_buf.map, insts,
             count * sizeof(VkAccelerationStructureInstanceKHR));
      data_addr = inst_buf.addr;
   }
   VkAccelerationStructureGeometryKHR geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
      .geometry.instances = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
         .arrayOfPointers = VK_FALSE,
         .data.deviceAddress = data_addr,
      },
   };
   VkAccelerationStructureBuildRangeInfoKHR range = {.primitiveCount = count};
   struct accel tlas = as_build_geoms(
      c, VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR, 1, &geom, &range);
   buf_destroy(c, &inst_buf);
   return tlas;
}

static struct accel
build_tri_blas_2geom(const struct ctx *c, const float *v0, uint32_t tri_count0,
                     const float *v1, uint32_t tri_count1,
                     VkGeometryFlagsKHR gflags)
{
   struct buf vb0 = buf_create(
      c, tri_count0 * 9 * sizeof(float),
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      true);
   memcpy(vb0.map, v0, tri_count0 * 9 * sizeof(float));

   struct buf vb1 = {0};
   uint32_t gcount = 1;
   if (v1 && tri_count1 > 0) {
      vb1 = buf_create(
         c, tri_count1 * 9 * sizeof(float),
         VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
            VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
         true);
      memcpy(vb1.map, v1, tri_count1 * 9 * sizeof(float));
      gcount = 2;
   }

   VkAccelerationStructureGeometryKHR geoms[2] = {0};
   VkAccelerationStructureBuildRangeInfoKHR ranges[2] = {0};

   geoms[0] = (VkAccelerationStructureGeometryKHR){
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .flags = gflags,
      .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
      .geometry.triangles = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
         .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
         .vertexData.deviceAddress = vb0.addr,
         .vertexStride = 12,
         .maxVertex = tri_count0 * 3 - 1,
         .indexType = VK_INDEX_TYPE_NONE_KHR,
      },
   };
   ranges[0].primitiveCount = tri_count0;

   if (gcount == 2) {
      geoms[1] = (VkAccelerationStructureGeometryKHR){
         .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
         .flags = gflags,
         .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
         .geometry.triangles = {
            .sType =
               VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
            .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
            .vertexData.deviceAddress = vb1.addr,
            .vertexStride = 12,
            .maxVertex = tri_count1 * 3 - 1,
            .indexType = VK_INDEX_TYPE_NONE_KHR,
         },
      };
      ranges[1].primitiveCount = tri_count1;
   }

   struct accel blas = as_build_geoms(
      c, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, gcount, geoms, ranges);
   buf_destroy(c, &vb1);
   buf_destroy(c, &vb0);
   return blas;
}

static VkPipelineShaderStageCreateInfo
stage_ci(VkShaderStageFlagBits stage, VkShaderModule mod)
{
   return (VkPipelineShaderStageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
      .stage = stage,
      .module = mod,
      .pName = "main",
   };
}

static VkRayTracingShaderGroupCreateInfoKHR
group_general(uint32_t stage_idx)
{
   return (VkRayTracingShaderGroupCreateInfoKHR){
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
      .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_GENERAL_KHR,
      .generalShader = stage_idx,
      .closestHitShader = VK_SHADER_UNUSED_KHR,
      .anyHitShader = VK_SHADER_UNUSED_KHR,
      .intersectionShader = VK_SHADER_UNUSED_KHR,
   };
}

static VkRayTracingShaderGroupCreateInfoKHR
group_tri_hit(uint32_t chit, uint32_t ahit)
{
   return (VkRayTracingShaderGroupCreateInfoKHR){
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
      .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_TRIANGLES_HIT_GROUP_KHR,
      .generalShader = VK_SHADER_UNUSED_KHR,
      .closestHitShader = chit,
      .anyHitShader = ahit,
      .intersectionShader = VK_SHADER_UNUSED_KHR,
   };
}

static VkRayTracingShaderGroupCreateInfoKHR
group_proc_hit(uint32_t chit, uint32_t ahit, uint32_t isec)
{
   return (VkRayTracingShaderGroupCreateInfoKHR){
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_SHADER_GROUP_CREATE_INFO_KHR,
      .type = VK_RAY_TRACING_SHADER_GROUP_TYPE_PROCEDURAL_HIT_GROUP_KHR,
      .generalShader = VK_SHADER_UNUSED_KHR,
      .closestHitShader = chit,
      .anyHitShader = ahit,
      .intersectionShader = isec,
   };
}

static struct buf
sbt_alloc(const struct ctx *c, VkDeviceSize size)
{
   return buf_create(c, size + c->rt_props.shaderGroupBaseAlignment,
                     VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR |
                        VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                     true);
}

/* ============================================================================
 * Case 1: raygen-miss (empty TLAS + Miss shader + storage buffer & image)
 * ============================================================================ */
static void
case_raygen_miss(const struct ctx *c)
{
   const uint32_t W = 8, H = 4;
   struct accel tlas = build_tlas(c, 0, NULL);

   struct buf out_buf = buf_create(c, W * H * 4 * sizeof(float),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);

   /* Storage image RGBA8 + readback buffer */
   VkImageCreateInfo ici = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .extent = {W, H, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_OPTIMAL,
      .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
      .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
   };
   VkImage img = VK_NULL_HANDLE;
   VK_CHECK(vkCreateImage(c->dev, &ici, NULL, &img));
   VkMemoryRequirements imr;
   vkGetImageMemoryRequirements(c->dev, img, &imr);
   VkMemoryAllocateInfo iai = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = imr.size,
      .memoryTypeIndex =
         find_mem_type(c, imr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
   };
   VkDeviceMemory img_mem = VK_NULL_HANDLE;
   VK_CHECK(vkAllocateMemory(c->dev, &iai, NULL, &img_mem));
   VK_CHECK(vkBindImageMemory(c->dev, img, img_mem, 0));

   VkImageViewCreateInfo ivci = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
      .image = img,
      .viewType = VK_IMAGE_VIEW_TYPE_2D,
      .format = VK_FORMAT_R8G8B8A8_UNORM,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   VkImageView iv = VK_NULL_HANDLE;
   VK_CHECK(vkCreateImageView(c->dev, &ivci, NULL, &iv));

   struct buf img_rb = buf_create(c, W * H * 4,
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);

   VkDescriptorSetLayoutBinding bindings[3] = {
      {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
      {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorSetLayout(
      c->dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 3,
         .pBindings = bindings,
      },
      NULL, &dsl));
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VK_CHECK(vkCreatePipelineLayout(
      c->dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      },
      NULL, &layout));

   VkShaderModule m_rgen = load_shader(c, "miss_test.rgen.spv");
   VkShaderModule m_rmiss = load_shader(c, "miss_test.rmiss.spv");
   VkPipelineShaderStageCreateInfo stages[2] = {
      stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen),
      stage_ci(VK_SHADER_STAGE_MISS_BIT_KHR, m_rmiss),
   };
   VkRayTracingShaderGroupCreateInfoKHR groups[2] = {
      group_general(0),
      group_general(1),
   };
   VkRayTracingPipelineCreateInfoKHR pci = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .stageCount = 2,
      .pStages = stages,
      .groupCount = 2,
      .pGroups = groups,
      .maxPipelineRayRecursionDepth = 1,
      .layout = layout,
   };
   VkPipeline pipe = VK_NULL_HANDLE;
   VK_CHECK(c->create_rt_pipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                   &pci, NULL, &pipe));

   const uint32_t hsz = c->rt_props.shaderGroupHandleSize;
   const uint32_t base_align = c->rt_props.shaderGroupBaseAlignment;
   uint8_t handles[2 * 64] = {0};
   CHECK(hsz <= 64, "unexpected handle size");
   VK_CHECK(c->get_rt_handles(c->dev, pipe, 0, 2, 2 * hsz, handles));

   struct buf sbt = sbt_alloc(c, base_align * 2);
   uint64_t sbt_off = align_up(sbt.addr, base_align) - sbt.addr;
   uint8_t *sbt_cpu = (uint8_t *)sbt.map + sbt_off;
   memcpy(sbt_cpu + 0, handles + 0, hsz);
   memcpy(sbt_cpu + base_align, handles + hsz, hsz);

   VkStridedDeviceAddressRegionKHR rgen_reg = {sbt.addr + sbt_off, base_align,
                                               base_align};
   VkStridedDeviceAddressRegionKHR miss_reg = {
      sbt.addr + sbt_off + base_align, base_align, base_align};
   VkStridedDeviceAddressRegionKHR empty_reg = {0};

   VkDescriptorPoolSize sizes[3] = {
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1},
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorPool(
      c->dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 3,
         .pPoolSizes = sizes,
      },
      NULL, &dpool));
   VkDescriptorSet ds = VK_NULL_HANDLE;
   VK_CHECK(vkAllocateDescriptorSets(
      c->dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      },
      &ds));

   VkWriteDescriptorSetAccelerationStructureKHR as_w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas.handle,
   };
   VkDescriptorBufferInfo bi = {out_buf.handle, 0, VK_WHOLE_SIZE};
   VkDescriptorImageInfo ii = {VK_NULL_HANDLE, iv, VK_IMAGE_LAYOUT_GENERAL};
   VkWriteDescriptorSet writes[3] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .pNext = &as_w,
       .dstSet = ds,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds,
       .dstBinding = 1,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &bi},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds,
       .dstBinding = 2,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
       .pImageInfo = &ii},
   };
   vkUpdateDescriptorSets(c->dev, 3, writes, 0, NULL);

   VkCommandBuffer cmd = cmd_begin(c);
   VkImageMemoryBarrier2 to_gen = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_NONE,
      .dstStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
      .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .image = img,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   vkCmdPipelineBarrier2(cmd, &(VkDependencyInfo){
                                 .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                 .imageMemoryBarrierCount = 1,
                                 .pImageMemoryBarriers = &to_gen,
                              });

   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout,
                           0, 1, &ds, 0, NULL);
   c->cmd_trace_rays(cmd, &rgen_reg, &miss_reg, &empty_reg, &empty_reg, W, H, 1);

   VkImageMemoryBarrier2 to_src = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
      .srcStageMask = VK_PIPELINE_STAGE_2_RAY_TRACING_SHADER_BIT_KHR,
      .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
      .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
      .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT,
      .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      .image = img,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   vkCmdPipelineBarrier2(cmd, &(VkDependencyInfo){
                                 .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
                                 .imageMemoryBarrierCount = 1,
                                 .pImageMemoryBarriers = &to_src,
                              });
   VkBufferImageCopy region = {
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {W, H, 1},
   };
   vkCmdCopyImageToBuffer(cmd, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          img_rb.handle, 1, &region);
   cmd_submit_wait(c, cmd);

   const float *pix = out_buf.map;
   const uint8_t *rgba = img_rb.map;
   for (uint32_t y = 0; y < H; y++) {
      for (uint32_t x = 0; x < W; x++) {
         uint32_t idx = y * W + x;
         float er = (float)x / (float)W;
         float eg = (float)y / (float)H;
         CHECK(nearf(pix[idx * 4 + 0], er, 1e-4f) &&
                  nearf(pix[idx * 4 + 1], eg, 1e-4f) &&
                  nearf(pix[idx * 4 + 2], 0.75f, 1e-4f) &&
                  nearf(pix[idx * 4 + 3], 1.0f, 1e-4f),
               "SSBO pixel (%u,%u): got (%g,%g,%g,%g), exp (%g,%g,0.75,1)", x, y,
               pix[idx * 4 + 0], pix[idx * 4 + 1], pix[idx * 4 + 2],
               pix[idx * 4 + 3], er, eg);
         int ir = (int)lrintf(er * 255.0f);
         int ig = (int)lrintf(eg * 255.0f);
         int ib = (int)lrintf(0.75f * 255.0f);
         CHECK(abs((int)rgba[idx * 4 + 0] - ir) <= 1 &&
                  abs((int)rgba[idx * 4 + 1] - ig) <= 1 &&
                  abs((int)rgba[idx * 4 + 2] - ib) <= 1 &&
                  rgba[idx * 4 + 3] == 255,
               "Image pixel (%u,%u): got (%u,%u,%u,%u), exp (%d,%d,%d,255)", x, y,
               rgba[idx * 4 + 0], rgba[idx * 4 + 1], rgba[idx * 4 + 2],
               rgba[idx * 4 + 3], ir, ig, ib);
      }
   }

   vkDestroyDescriptorPool(c->dev, dpool, NULL);
   vkDestroyPipeline(c->dev, pipe, NULL);
   vkDestroyShaderModule(c->dev, m_rgen, NULL);
   vkDestroyShaderModule(c->dev, m_rmiss, NULL);
   vkDestroyPipelineLayout(c->dev, layout, NULL);
   vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
   buf_destroy(c, &sbt);
   buf_destroy(c, &img_rb);
   vkDestroyImageView(c->dev, iv, NULL);
   vkDestroyImage(c->dev, img, NULL);
   vkFreeMemory(c->dev, img_mem, NULL);
   buf_destroy(c, &out_buf);
   as_destroy(c, &tlas);
}

/* ============================================================================
 * Case 2: triangle-hit (barycentrics, IDs, transforms, hitT, hitKind)
 * ============================================================================ */
struct tri_ray_out {
   uint32_t hit;
   uint32_t instance_id;
   uint32_t custom_index;
   uint32_t geom_index;
   uint32_t prim_id;
   uint32_t hit_kind;
   float hit_t;
   float pad0;
   float bary[2];
   float pad1[2];
   float otw_col3[4];
   float wto_col3[4];
   float obj_origin[4];
   float obj_dir[4];
};
_Static_assert(sizeof(struct tri_ray_out) == 112, "tri_ray_out layout");

static void
case_triangle_hit(const struct ctx *c)
{
   /* Geom 0: 2 triangles covering [0,2]x[0,2] at z=0.
    * Geom 1: 1 triangle covering [10,12]x[0,2] at z=0. */
   const float g0_verts[18] = {
      0.0f, 0.0f, 0.0f,  2.0f, 0.0f, 0.0f,  0.0f, 2.0f, 0.0f,
      2.0f, 0.0f, 0.0f,  2.0f, 2.0f, 0.0f,  0.0f, 2.0f, 0.0f,
   };
   const float g1_verts[9] = {
      10.0f, 0.0f, 0.0f,  12.0f, 0.0f, 0.0f,  10.0f, 2.0f, 0.0f,
   };
   struct accel blas = build_tri_blas_2geom(
      c, g0_verts, 2, g1_verts, 1, VK_GEOMETRY_OPAQUE_BIT_KHR);

   VkAccelerationStructureInstanceKHR insts[2] = {
      make_inst(mat_scale_translate(1, 1, 1, 0, 0, 0), 11, 0, blas.addr),
      make_inst(mat_scale_translate(2, 1, 1, 30, 5, 2), 22, 0, blas.addr),
   };
   struct accel tlas = build_tlas(c, 2, insts);

   struct buf out_buf = buf_create(c, 4 * sizeof(struct tri_ray_out),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);

   VkDescriptorSetLayoutBinding bindings[2] = {
      {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorSetLayout(
      c->dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings = bindings,
      },
      NULL, &dsl));
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VK_CHECK(vkCreatePipelineLayout(
      c->dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      },
      NULL, &layout));

   VkShaderModule m_rgen = load_shader(c, "tri_hit.rgen.spv");
   VkShaderModule m_rmiss = load_shader(c, "tri_hit.rmiss.spv");
   VkShaderModule m_rchit = load_shader(c, "tri_hit.rchit.spv");
   VkPipelineShaderStageCreateInfo stages[3] = {
      stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen),
      stage_ci(VK_SHADER_STAGE_MISS_BIT_KHR, m_rmiss),
      stage_ci(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, m_rchit),
   };
   VkRayTracingShaderGroupCreateInfoKHR groups[3] = {
      group_general(0),
      group_general(1),
      group_tri_hit(2, VK_SHADER_UNUSED_KHR),
   };
   const VkDynamicState dyn_stack =
      VK_DYNAMIC_STATE_RAY_TRACING_PIPELINE_STACK_SIZE_KHR;
   VkPipelineDynamicStateCreateInfo dyn_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 1,
      .pDynamicStates = &dyn_stack,
   };
   VkRayTracingPipelineCreateInfoKHR pci = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .stageCount = 3,
      .pStages = stages,
      .groupCount = 3,
      .pGroups = groups,
      .maxPipelineRayRecursionDepth = 1,
      .pDynamicState = &dyn_ci,
      .layout = layout,
   };
   VkPipeline pipe = VK_NULL_HANDLE;
   VK_CHECK(c->create_rt_pipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                   &pci, NULL, &pipe));

   const uint32_t hsz = c->rt_props.shaderGroupHandleSize;
   const uint32_t base_align = c->rt_props.shaderGroupBaseAlignment;
   uint8_t handles[3 * 64] = {0};
   VK_CHECK(c->get_rt_handles(c->dev, pipe, 0, 3, 3 * hsz, handles));

   struct buf sbt = sbt_alloc(c, base_align * 3);
   uint64_t off = align_up(sbt.addr, base_align) - sbt.addr;
   uint8_t *cpu = (uint8_t *)sbt.map + off;
   memcpy(cpu + 0 * base_align, handles + 0 * hsz, hsz);
   memcpy(cpu + 1 * base_align, handles + 1 * hsz, hsz);
   memcpy(cpu + 2 * base_align, handles + 2 * hsz, hsz);

   VkStridedDeviceAddressRegionKHR rgen = {sbt.addr + off, base_align, base_align};
   VkStridedDeviceAddressRegionKHR miss = {sbt.addr + off + base_align, base_align,
                                           base_align};
   VkStridedDeviceAddressRegionKHR hit = {sbt.addr + off + 2 * base_align,
                                          base_align, base_align};
   VkStridedDeviceAddressRegionKHR empty = {0};

   VkDescriptorPoolSize sizes[2] = {
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorPool(
      c->dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 2,
         .pPoolSizes = sizes,
      },
      NULL, &dpool));
   VkDescriptorSet ds = VK_NULL_HANDLE;
   VK_CHECK(vkAllocateDescriptorSets(
      c->dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      },
      &ds));

   VkWriteDescriptorSetAccelerationStructureKHR as_w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas.handle,
   };
   VkDescriptorBufferInfo bi = {out_buf.handle, 0, VK_WHOLE_SIZE};
   VkWriteDescriptorSet writes[2] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .pNext = &as_w,
       .dstSet = ds,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds,
       .dstBinding = 1,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &bi},
   };
   vkUpdateDescriptorSets(c->dev, 2, writes, 0, NULL);

   VkCommandBuffer cmd = cmd_begin(c);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout,
                           0, 1, &ds, 0, NULL);
   c->cmd_trace_rays(cmd, &rgen, &miss, &hit, &empty, 4, 1, 1);
   cmd_submit_wait(c, cmd);

   const struct tri_ray_out *r = out_buf.map;
   /* Ray 0: inst 0, custom 11, geom 0, prim 0, t=2.0, bary=(0.25,0.25) */
   CHECK(r[0].hit == 1 && r[0].instance_id == 0 && r[0].custom_index == 11 &&
            r[0].geom_index == 0 && r[0].prim_id == 0 &&
            (r[0].hit_kind == 0xFEu || r[0].hit_kind == 0xFFu) &&
            nearf(r[0].hit_t, 2.0f, 1e-3f) &&
            nearf(r[0].bary[0], 0.25f, 1e-3f) &&
            nearf(r[0].bary[1], 0.25f, 1e-3f),
         "ray0 mismatch: hit=%u inst=%u custom=%u geom=%u prim=%u kind=%#x t=%g bary=(%g,%g)",
         r[0].hit, r[0].instance_id, r[0].custom_index, r[0].geom_index,
         r[0].prim_id, r[0].hit_kind, r[0].hit_t, r[0].bary[0], r[0].bary[1]);

   /* Ray 1: inst 0, custom 11, geom 1, prim 0, t=3.0, bary=(0.2,0.3) */
   CHECK(r[1].hit == 1 && r[1].instance_id == 0 && r[1].custom_index == 11 &&
            r[1].geom_index == 1 && r[1].prim_id == 0 &&
            nearf(r[1].hit_t, 3.0f, 1e-3f) &&
            nearf(r[1].bary[0], 0.2f, 1e-3f) &&
            nearf(r[1].bary[1], 0.3f, 1e-3f),
         "ray1 mismatch: hit=%u geom=%u prim=%u t=%g bary=(%g,%g)",
         r[1].hit, r[1].geom_index, r[1].prim_id, r[1].hit_t, r[1].bary[0],
         r[1].bary[1]);

   /* Ray 2: inst 1, custom 22, geom 0, prim 1, t=4.0, otw=(30,5,2; sx=2), wto=(-15,-5,-2; 0.5) */
   CHECK(r[2].hit == 1 && r[2].instance_id == 1 && r[2].custom_index == 22 &&
            r[2].geom_index == 0 && r[2].prim_id == 1 &&
            nearf(r[2].hit_t, 4.0f, 1e-3f) &&
            nearf(r[2].otw_col3[0], 30.0f, 1e-3f) &&
            nearf(r[2].otw_col3[1], 5.0f, 1e-3f) &&
            nearf(r[2].otw_col3[2], 2.0f, 1e-3f) &&
            nearf(r[2].otw_col3[3], 2.0f, 1e-3f) &&
            nearf(r[2].wto_col3[0], -15.0f, 1e-3f) &&
            nearf(r[2].wto_col3[1], -5.0f, 1e-3f) &&
            nearf(r[2].wto_col3[2], -2.0f, 1e-3f) &&
            nearf(r[2].wto_col3[3], 0.5f, 1e-3f),
         "ray2 mismatch: inst=%u custom=%u prim=%u t=%g otw=(%g,%g,%g,%g) wto=(%g,%g,%g,%g)",
         r[2].instance_id, r[2].custom_index, r[2].prim_id, r[2].hit_t,
         r[2].otw_col3[0], r[2].otw_col3[1], r[2].otw_col3[2], r[2].otw_col3[3],
         r[2].wto_col3[0], r[2].wto_col3[1], r[2].wto_col3[2], r[2].wto_col3[3]);

   /* Ray 3: miss */
   CHECK(r[3].hit == 0xDEAD0002u, "ray3 expected miss, got %#x", r[3].hit);

   vkDestroyDescriptorPool(c->dev, dpool, NULL);
   vkDestroyPipeline(c->dev, pipe, NULL);
   vkDestroyShaderModule(c->dev, m_rgen, NULL);
   vkDestroyShaderModule(c->dev, m_rmiss, NULL);
   vkDestroyShaderModule(c->dev, m_rchit, NULL);
   vkDestroyPipelineLayout(c->dev, layout, NULL);
   vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
   buf_destroy(c, &sbt);
   buf_destroy(c, &out_buf);
   as_destroy(c, &tlas);
   as_destroy(c, &blas);
}

/* ============================================================================
 * Case 3: sbt-records (inline shaderRecordEXT, non-minimal strides/offsets,
 *         multiple raygen/miss/hit groups, sbtRecordOffset & sbtRecordStride,
 *         and VK_KHR_pipeline_library linking)
 * ============================================================================ */
static void
case_sbt_records(const struct ctx *c)
{
   const float g0_verts[9] = {0, 0, 0,  2, 0, 0,  0, 2, 0};
   const float g1_verts[9] = {10, 0, 0, 12, 0, 0, 10, 2, 0};
   struct accel blas =
      build_tri_blas_2geom(c, g0_verts, 1, g1_verts, 1, VK_GEOMETRY_OPAQUE_BIT_KHR);

   VkAccelerationStructureInstanceKHR insts[2] = {
      make_inst(mat_scale_translate(1, 1, 1, 0, 0, 0), 0, 0, blas.addr),
      make_inst(mat_scale_translate(1, 1, 1, 30, 0, 0), 1, 4, blas.addr),
   };
   struct accel tlas = build_tlas(c, 2, insts);

   struct buf out_buf = buf_create(c, 8 * 4 * sizeof(uint32_t),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);

   VkDescriptorSetLayoutBinding bindings[2] = {
      {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorSetLayout(
      c->dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings = bindings,
      },
      NULL, &dsl));
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VK_CHECK(vkCreatePipelineLayout(
      c->dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      },
      NULL, &layout));

   VkShaderModule m_rgen0 = load_shader(c, "sbt_rec.rgen.spv");
   VkShaderModule m_rgen1 = load_shader(c, "sbt_rec_alt.rgen.spv");
   VkShaderModule m_rmiss = load_shader(c, "sbt_rec.rmiss.spv");
   VkShaderModule m_rchit = load_shader(c, "sbt_rec.rchit.spv");

   VkPipeline lib = VK_NULL_HANDLE;
   VkPipeline pipe = VK_NULL_HANDLE;
   const uint32_t hsz = c->rt_props.shaderGroupHandleSize;
   uint8_t lib_handles[2 * 64] = {0};

   if (c->has_pipeline_library) {
      VkPipelineShaderStageCreateInfo lib_stages[2] = {
         stage_ci(VK_SHADER_STAGE_MISS_BIT_KHR, m_rmiss),
         stage_ci(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, m_rchit),
      };
      VkRayTracingShaderGroupCreateInfoKHR lib_groups[2] = {
         group_general(0),
         group_tri_hit(1, VK_SHADER_UNUSED_KHR),
      };
      VkRayTracingPipelineInterfaceCreateInfoKHR lib_iface = {
         .sType =
            VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_INTERFACE_CREATE_INFO_KHR,
         .maxPipelineRayPayloadSize = 16,
         .maxPipelineRayHitAttributeSize = 8,
      };
      VkRayTracingPipelineCreateInfoKHR lib_ci = {
         .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
         .flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
         .stageCount = 2,
         .pStages = lib_stages,
         .groupCount = 2,
         .pGroups = lib_groups,
         .maxPipelineRayRecursionDepth = 1,
         .pLibraryInterface = &lib_iface,
         .layout = layout,
      };
      VK_CHECK(c->create_rt_pipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                      &lib_ci, NULL, &lib));
      VK_CHECK(c->get_rt_handles(c->dev, lib, 0, 2, 2 * hsz, lib_handles));

      VkPipelineShaderStageCreateInfo rg_stages[2] = {
         stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen0),
         stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen1),
      };
      VkRayTracingShaderGroupCreateInfoKHR rg_groups[2] = {
         group_general(0),
         group_general(1),
      };
      VkPipelineLibraryCreateInfoKHR lib_info = {
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
         .libraryCount = 1,
         .pLibraries = &lib,
      };
      VkRayTracingPipelineCreateInfoKHR pci = {
         .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
         .stageCount = 2,
         .pStages = rg_stages,
         .groupCount = 2,
         .pGroups = rg_groups,
         .maxPipelineRayRecursionDepth = 1,
         .pLibraryInfo = &lib_info,
         .pLibraryInterface = &lib_iface,
         .layout = layout,
      };
      VK_CHECK(c->create_rt_pipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                      &pci, NULL, &pipe));
   } else {
      VkPipelineShaderStageCreateInfo stages[4] = {
         stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen0),
         stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen1),
         stage_ci(VK_SHADER_STAGE_MISS_BIT_KHR, m_rmiss),
         stage_ci(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, m_rchit),
      };
      VkRayTracingShaderGroupCreateInfoKHR groups[4] = {
         group_general(0),
         group_general(1),
         group_general(2),
         group_tri_hit(3, VK_SHADER_UNUSED_KHR),
      };
      VkRayTracingPipelineCreateInfoKHR pci = {
         .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
         .stageCount = 4,
         .pStages = stages,
         .groupCount = 4,
         .pGroups = groups,
         .maxPipelineRayRecursionDepth = 1,
         .layout = layout,
      };
      VK_CHECK(c->create_rt_pipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                      &pci, NULL, &pipe));
   }

   /* Group order: 0=rgen0, 1=rgen1, 2=miss, 3=chit */
   uint8_t handles[4 * 64] = {0};
   VK_CHECK(c->get_rt_handles(c->dev, pipe, 0, 4, 4 * hsz, handles));
   if (c->has_pipeline_library) {
      CHECK(memcmp(handles + 2 * hsz, lib_handles, 2 * hsz) == 0,
            "linked pipeline library handles did not match library handles");
      VkDeviceSize lib_miss_stack = c->get_rt_stack_size(
         c->dev, lib, 0, VK_SHADER_GROUP_SHADER_GENERAL_KHR);
      VkDeviceSize lib_chit_stack = c->get_rt_stack_size(
         c->dev, lib, 1, VK_SHADER_GROUP_SHADER_CLOSEST_HIT_KHR);
      VkDeviceSize pipe_miss_stack = c->get_rt_stack_size(
         c->dev, pipe, 2, VK_SHADER_GROUP_SHADER_GENERAL_KHR);
      VkDeviceSize pipe_chit_stack = c->get_rt_stack_size(
         c->dev, pipe, 3, VK_SHADER_GROUP_SHADER_CLOSEST_HIT_KHR);
      CHECK(lib_miss_stack > 0 && lib_miss_stack == pipe_miss_stack,
            "library miss stack %" PRIu64 " != linked %" PRIu64,
            (uint64_t)lib_miss_stack, (uint64_t)pipe_miss_stack);
      CHECK(lib_chit_stack > 0 && lib_chit_stack == pipe_chit_stack,
            "library chit stack %" PRIu64 " != linked %" PRIu64,
            (uint64_t)lib_chit_stack, (uint64_t)pipe_chit_stack);
   }

   /* Non-minimal strides: rgen=128, miss=192, hit=256 (all >= baseAlign=64). */
   const uint32_t base_align = c->rt_props.shaderGroupBaseAlignment;
   const uint32_t rg_stride = (uint32_t)align_up(128, base_align);
   const uint32_t miss_stride = (uint32_t)align_up(192, c->rt_props.shaderGroupHandleAlignment);
   const uint32_t hit_stride = (uint32_t)align_up(256, c->rt_props.shaderGroupHandleAlignment);

   const uint64_t rg_size = 2 * rg_stride;
   const uint64_t miss_off = align_up(rg_size, base_align);
   const uint64_t miss_size = 2 * miss_stride;
   const uint64_t hit_off = align_up(miss_off + miss_size, base_align);
   const uint64_t hit_size = 8 * hit_stride;

   struct buf sbt = sbt_alloc(c, hit_off + hit_size);
   uint64_t base_off = align_up(sbt.addr, base_align) - sbt.addr;
   uint8_t *cpu = (uint8_t *)sbt.map + base_off;

   /* RayGen 0: {rgTag=0xAAA0, outBase=0}; RayGen 1: {rgTag=0xBBB1, outBase=6} */
   uint32_t rec[2];
   memcpy(cpu + 0 * rg_stride, handles + 0 * hsz, hsz);
   rec[0] = 0xAAA0u; rec[1] = 0u;
   memcpy(cpu + 0 * rg_stride + hsz, rec, sizeof(rec));

   memcpy(cpu + 1 * rg_stride, handles + 1 * hsz, hsz);
   rec[0] = 0xBBB1u; rec[1] = 6u;
   memcpy(cpu + 1 * rg_stride + hsz, rec, sizeof(rec));

   /* Miss 0..1 */
   for (uint32_t i = 0; i < 2; i++) {
      memcpy(cpu + miss_off + i * miss_stride, handles + 2 * hsz, hsz);
      rec[0] = 0x900u + i;
      rec[1] = 50u + i * 7u;
      memcpy(cpu + miss_off + i * miss_stride + hsz, rec, sizeof(rec));
   }

   /* Hit 0..7 */
   for (uint32_t i = 0; i < 8; i++) {
      memcpy(cpu + hit_off + i * hit_stride, handles + 3 * hsz, hsz);
      rec[0] = 0x100u + i;
      rec[1] = i * 10u + 1u;
      memcpy(cpu + hit_off + i * hit_stride + hsz, rec, sizeof(rec));
   }

   VkStridedDeviceAddressRegionKHR rg0 = {sbt.addr + base_off, rg_stride,
                                          rg_stride};
   VkStridedDeviceAddressRegionKHR rg1 = {sbt.addr + base_off + rg_stride,
                                          rg_stride, rg_stride};
   VkStridedDeviceAddressRegionKHR miss_reg = {sbt.addr + base_off + miss_off,
                                               miss_stride, miss_size};
   VkStridedDeviceAddressRegionKHR hit_reg = {sbt.addr + base_off + hit_off,
                                              hit_stride, hit_size};
   VkStridedDeviceAddressRegionKHR empty = {0};

   VkDescriptorPoolSize sizes[2] = {
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorPool(
      c->dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 2,
         .pPoolSizes = sizes,
      },
      NULL, &dpool));
   VkDescriptorSet ds = VK_NULL_HANDLE;
   VK_CHECK(vkAllocateDescriptorSets(
      c->dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      },
      &ds));

   VkWriteDescriptorSetAccelerationStructureKHR as_w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas.handle,
   };
   VkDescriptorBufferInfo bi = {out_buf.handle, 0, VK_WHOLE_SIZE};
   VkWriteDescriptorSet writes[2] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .pNext = &as_w,
       .dstSet = ds,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds,
       .dstBinding = 1,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &bi},
   };
   vkUpdateDescriptorSets(c->dev, 2, writes, 0, NULL);

   VkCommandBuffer cmd = cmd_begin(c);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout,
                           0, 1, &ds, 0, NULL);
   /* Run two independent traces back-to-back with no user barrier between them
    * (rg0 writes slots 0..5, rg1 writes slots 6..7) to verify internal scratch
    * stack synchronization across concurrent MTL4 compute dispatches. */
   c->cmd_trace_rays(cmd, &rg0, &miss_reg, &hit_reg, &empty, 6, 1, 1);
   c->cmd_trace_rays(cmd, &rg1, &miss_reg, &hit_reg, &empty, 2, 1, 1);
   cmd_submit_wait(c, cmd);

   const uint32_t *r = out_buf.map;
   const uint32_t exp[8][4] = {
      {0xAAA0u, 0x101u, 11u, 1u},      /* inst0, geom0 -> slot 1 */
      {0xAAA0u, 0x103u, 31u, 2u},      /* inst0, geom1 -> slot 3 */
      {0xAAA0u, 0x105u, 51u, 1u},      /* inst1, geom0 -> slot 5 */
      {0xAAA0u, 0x107u, 71u, 2u},      /* inst1, geom1 -> slot 7 */
      {0xAAA0u, 0x900u, 50u, 0x2000u}, /* miss 0 */
      {0xAAA0u, 0x901u, 57u, 0x2000u}, /* miss 1 */
      {0xBBB1u, 0x100u, 1u, 1u},       /* alt rgen: inst0, geom0 -> slot 0 */
      {0xBBB1u, 0x901u, 57u, 0x2000u}, /* alt rgen: miss 1 */
   };
   for (uint32_t i = 0; i < 8; i++) {
      CHECK(r[i * 4 + 0] == exp[i][0] && r[i * 4 + 1] == exp[i][1] &&
               r[i * 4 + 2] == exp[i][2] && r[i * 4 + 3] == exp[i][3],
            "sbt-records[%u]: got (%#x,%#x,%u,%#x), exp (%#x,%#x,%u,%#x)", i,
            r[i * 4 + 0], r[i * 4 + 1], r[i * 4 + 2], r[i * 4 + 3],
            exp[i][0], exp[i][1], exp[i][2], exp[i][3]);
   }

   vkDestroyDescriptorPool(c->dev, dpool, NULL);
   vkDestroyPipeline(c->dev, pipe, NULL);
   if (lib)
      vkDestroyPipeline(c->dev, lib, NULL);
   vkDestroyShaderModule(c->dev, m_rgen0, NULL);
   vkDestroyShaderModule(c->dev, m_rgen1, NULL);
   vkDestroyShaderModule(c->dev, m_rmiss, NULL);
   vkDestroyShaderModule(c->dev, m_rchit, NULL);
   vkDestroyPipelineLayout(c->dev, layout, NULL);
   vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
   buf_destroy(c, &sbt);
   buf_destroy(c, &out_buf);
   as_destroy(c, &tlas);
   as_destroy(c, &blas);
}

/* ============================================================================
 * Case 4: anyhit (ignoreIntersectionEXT cutout + terminateRayEXT early stop)
 * ============================================================================ */
struct anyhit_out {
   uint32_t hit;
   uint32_t prim_id;
   uint32_t mode;
   uint32_t ahit_count;
   float hit_t;
   float pad[3];
};
_Static_assert(sizeof(struct anyhit_out) == 32, "anyhit_out layout");

static void
case_anyhit(const struct ctx *c)
{
   /* 3 non-opaque stacked triangles at z = 2, 4, 6 */
   const float verts[27] = {
      0, 0, 2,  4, 0, 2,  0, 4, 2,
      0, 0, 4,  4, 0, 4,  0, 4, 4,
      0, 0, 6,  4, 0, 6,  0, 4, 6,
   };
   struct accel blas = build_tri_blas_2geom(
      c, verts, 3, NULL, 0,
      VK_GEOMETRY_NO_DUPLICATE_ANY_HIT_INVOCATION_BIT_KHR);
   VkAccelerationStructureInstanceKHR inst =
      make_inst(mat_scale_translate(1, 1, 1, 0, 0, 0), 0, 0, blas.addr);
   struct accel tlas = build_tlas(c, 1, &inst);

   struct buf out_buf = buf_create(c, 4 * sizeof(struct anyhit_out),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);

   VkDescriptorSetLayoutBinding bindings[2] = {
      {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorSetLayout(
      c->dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings = bindings,
      },
      NULL, &dsl));
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VK_CHECK(vkCreatePipelineLayout(
      c->dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      },
      NULL, &layout));

   VkShaderModule m_rgen = load_shader(c, "anyhit.rgen.spv");
   VkShaderModule m_rmiss = load_shader(c, "anyhit.rmiss.spv");
   VkShaderModule m_rchit = load_shader(c, "anyhit.rchit.spv");
   VkShaderModule m_rahit = load_shader(c, "anyhit.rahit.spv");
   VkPipelineShaderStageCreateInfo stages[4] = {
      stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen),
      stage_ci(VK_SHADER_STAGE_MISS_BIT_KHR, m_rmiss),
      stage_ci(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, m_rchit),
      stage_ci(VK_SHADER_STAGE_ANY_HIT_BIT_KHR, m_rahit),
   };
   VkRayTracingShaderGroupCreateInfoKHR groups[3] = {
      group_general(0),
      group_general(1),
      group_tri_hit(2, 3),
   };
   VkRayTracingPipelineCreateInfoKHR pci = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .stageCount = 4,
      .pStages = stages,
      .groupCount = 3,
      .pGroups = groups,
      .maxPipelineRayRecursionDepth = 1,
      .layout = layout,
   };
   VkPipeline pipe = VK_NULL_HANDLE;
   VK_CHECK(c->create_rt_pipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                   &pci, NULL, &pipe));

   const uint32_t hsz = c->rt_props.shaderGroupHandleSize;
   const uint32_t base_align = c->rt_props.shaderGroupBaseAlignment;
   uint8_t handles[3 * 64] = {0};
   VK_CHECK(c->get_rt_handles(c->dev, pipe, 0, 3, 3 * hsz, handles));

   struct buf sbt = sbt_alloc(c, base_align * 3);
   uint64_t off = align_up(sbt.addr, base_align) - sbt.addr;
   uint8_t *cpu = (uint8_t *)sbt.map + off;
   memcpy(cpu + 0 * base_align, handles + 0 * hsz, hsz);
   memcpy(cpu + 1 * base_align, handles + 1 * hsz, hsz);
   memcpy(cpu + 2 * base_align, handles + 2 * hsz, hsz);

   VkStridedDeviceAddressRegionKHR rgen = {sbt.addr + off, base_align, base_align};
   VkStridedDeviceAddressRegionKHR miss = {sbt.addr + off + base_align, base_align,
                                           base_align};
   VkStridedDeviceAddressRegionKHR hit = {sbt.addr + off + 2 * base_align,
                                          base_align, base_align};
   VkStridedDeviceAddressRegionKHR empty = {0};

   VkDescriptorPoolSize sizes[2] = {
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorPool(
      c->dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 2,
         .pPoolSizes = sizes,
      },
      NULL, &dpool));
   VkDescriptorSet ds = VK_NULL_HANDLE;
   VK_CHECK(vkAllocateDescriptorSets(
      c->dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      },
      &ds));

   VkWriteDescriptorSetAccelerationStructureKHR as_w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas.handle,
   };
   VkDescriptorBufferInfo bi = {out_buf.handle, 0, VK_WHOLE_SIZE};
   VkWriteDescriptorSet writes[2] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .pNext = &as_w,
       .dstSet = ds,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds,
       .dstBinding = 1,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &bi},
   };
   vkUpdateDescriptorSets(c->dev, 2, writes, 0, NULL);

   VkCommandBuffer cmd = cmd_begin(c);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout,
                           0, 1, &ds, 0, NULL);
   c->cmd_trace_rays(cmd, &rgen, &miss, &hit, &empty, 4, 1, 1);
   cmd_submit_wait(c, cmd);

   const struct anyhit_out *r = out_buf.map;
   /* Mode 0: prim 0 ignored -> hits prim 1 at t=4 */
   CHECK(r[0].hit == 1 && r[0].prim_id == 1 && nearf(r[0].hit_t, 4.0f, 1e-3f) &&
            r[0].ahit_count >= 2,
         "anyhit mode0: hit=%u prim=%u t=%g count=%u", r[0].hit, r[0].prim_id,
         r[0].hit_t, r[0].ahit_count);
   /* Mode 1: gl_RayFlagsOpaqueEXT skips AnyHit -> hits prim 0 at t=2, ahit_count=0 */
   CHECK(r[1].hit == 1 && r[1].prim_id == 0 && nearf(r[1].hit_t, 2.0f, 1e-3f) &&
            r[1].ahit_count == 0,
         "anyhit mode1: hit=%u prim=%u t=%g count=%u", r[1].hit, r[1].prim_id,
         r[1].hit_t, r[1].ahit_count);
   /* Mode 2: all 3 triangles ignored -> Miss */
   CHECK(r[2].hit == 0xDEAD0004u && r[2].ahit_count == 3,
         "anyhit mode2: hit=%#x count=%u", r[2].hit, r[2].ahit_count);
   /* Mode 3: terminateRayEXT on first candidate -> hits valid prim with count==1 */
   CHECK(r[3].hit == 1 && r[3].prim_id < 3 && r[3].ahit_count == 1,
         "anyhit mode3: hit=%u prim=%u count=%u", r[3].hit, r[3].prim_id,
         r[3].ahit_count);

   vkDestroyDescriptorPool(c->dev, dpool, NULL);
   vkDestroyPipeline(c->dev, pipe, NULL);
   vkDestroyShaderModule(c->dev, m_rgen, NULL);
   vkDestroyShaderModule(c->dev, m_rmiss, NULL);
   vkDestroyShaderModule(c->dev, m_rchit, NULL);
   vkDestroyShaderModule(c->dev, m_rahit, NULL);
   vkDestroyPipelineLayout(c->dev, layout, NULL);
   vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
   buf_destroy(c, &sbt);
   buf_destroy(c, &out_buf);
   as_destroy(c, &tlas);
   as_destroy(c, &blas);
}

/* ============================================================================
 * Case 5: procedural-aabb (AABB BLAS + Intersection + reportIntersectionEXT +
 *         hitAttributeEXT + AnyHit ignore + ClosestHit + Miss)
 * ============================================================================ */
struct proc_out {
   uint32_t hit;
   uint32_t prim_id;
   uint32_t hit_kind;
   uint32_t mode;
   float hit_t;
   float pad[3];
   float attr[4];
};
_Static_assert(sizeof(struct proc_out) == 48, "proc_out layout");

static void
case_procedural_aabb(const struct ctx *c)
{
   const VkAabbPositionsKHR boxes[2] = {
      {-1.0f, -1.0f, 2.0f, 1.0f, 1.0f, 4.0f},
      {3.0f, -1.0f, 2.0f, 5.0f, 1.0f, 4.0f},
   };
   struct buf aabb_buf = buf_create(
      c, sizeof(boxes),
      VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      true);
   memcpy(aabb_buf.map, boxes, sizeof(boxes));

   VkAccelerationStructureGeometryKHR geom = {
      .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
      .flags = 0, /* non-opaque so AnyHit executes */
      .geometryType = VK_GEOMETRY_TYPE_AABBS_KHR,
      .geometry.aabbs = {
         .sType =
            VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR,
         .data.deviceAddress = aabb_buf.addr,
         .stride = sizeof(VkAabbPositionsKHR),
      },
   };
   VkAccelerationStructureBuildRangeInfoKHR range = {.primitiveCount = 2};
   struct accel blas = as_build_geoms(
      c, VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR, 1, &geom, &range);
   buf_destroy(c, &aabb_buf);

   VkAccelerationStructureInstanceKHR inst =
      make_inst(mat_scale_translate(1, 1, 1, 0, 0, 0), 0, 0, blas.addr);
   struct accel tlas = build_tlas(c, 1, &inst);

   struct buf out_buf = buf_create(c, 4 * sizeof(struct proc_out),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);

   VkDescriptorSetLayoutBinding bindings[2] = {
      {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorSetLayout(
      c->dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings = bindings,
      },
      NULL, &dsl));
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VK_CHECK(vkCreatePipelineLayout(
      c->dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      },
      NULL, &layout));

   VkShaderModule m_rgen = load_shader(c, "proc_aabb.rgen.spv");
   VkShaderModule m_rmiss = load_shader(c, "proc_aabb.rmiss.spv");
   VkShaderModule m_rint = load_shader(c, "proc_aabb.rint.spv");
   VkShaderModule m_rahit = load_shader(c, "proc_aabb.rahit.spv");
   VkShaderModule m_rchit = load_shader(c, "proc_aabb.rchit.spv");
   VkPipelineShaderStageCreateInfo stages[5] = {
      stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen),
      stage_ci(VK_SHADER_STAGE_MISS_BIT_KHR, m_rmiss),
      stage_ci(VK_SHADER_STAGE_INTERSECTION_BIT_KHR, m_rint),
      stage_ci(VK_SHADER_STAGE_ANY_HIT_BIT_KHR, m_rahit),
      stage_ci(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, m_rchit),
   };
   VkRayTracingShaderGroupCreateInfoKHR groups[3] = {
      group_general(0),
      group_general(1),
      group_proc_hit(4, 3, 2),
   };
   VkRayTracingPipelineCreateInfoKHR pci = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .stageCount = 5,
      .pStages = stages,
      .groupCount = 3,
      .pGroups = groups,
      .maxPipelineRayRecursionDepth = 1,
      .layout = layout,
   };
   VkPipeline pipe = VK_NULL_HANDLE;
   VK_CHECK(c->create_rt_pipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                   &pci, NULL, &pipe));

   const uint32_t hsz = c->rt_props.shaderGroupHandleSize;
   const uint32_t base_align = c->rt_props.shaderGroupBaseAlignment;
   uint8_t handles[3 * 64] = {0};
   VK_CHECK(c->get_rt_handles(c->dev, pipe, 0, 3, 3 * hsz, handles));

   struct buf sbt = sbt_alloc(c, base_align * 3);
   uint64_t off = align_up(sbt.addr, base_align) - sbt.addr;
   uint8_t *cpu = (uint8_t *)sbt.map + off;
   memcpy(cpu + 0 * base_align, handles + 0 * hsz, hsz);
   memcpy(cpu + 1 * base_align, handles + 1 * hsz, hsz);
   memcpy(cpu + 2 * base_align, handles + 2 * hsz, hsz);

   VkStridedDeviceAddressRegionKHR rgen = {sbt.addr + off, base_align, base_align};
   VkStridedDeviceAddressRegionKHR miss = {sbt.addr + off + base_align, base_align,
                                           base_align};
   VkStridedDeviceAddressRegionKHR hit = {sbt.addr + off + 2 * base_align,
                                          base_align, base_align};
   VkStridedDeviceAddressRegionKHR empty = {0};

   VkDescriptorPoolSize sizes[2] = {
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorPool(
      c->dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 2,
         .pPoolSizes = sizes,
      },
      NULL, &dpool));
   VkDescriptorSet ds = VK_NULL_HANDLE;
   VK_CHECK(vkAllocateDescriptorSets(
      c->dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      },
      &ds));

   VkWriteDescriptorSetAccelerationStructureKHR as_w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas.handle,
   };
   VkDescriptorBufferInfo bi = {out_buf.handle, 0, VK_WHOLE_SIZE};
   VkWriteDescriptorSet writes[2] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .pNext = &as_w,
       .dstSet = ds,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds,
       .dstBinding = 1,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &bi},
   };
   vkUpdateDescriptorSets(c->dev, 2, writes, 0, NULL);

   VkCommandBuffer cmd = cmd_begin(c);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout,
                           0, 1, &ds, 0, NULL);
   c->cmd_trace_rays(cmd, &rgen, &miss, &hit, &empty, 4, 1, 1);
   cmd_submit_wait(c, cmd);

   const struct proc_out *r = out_buf.map;
   /* Ray 0: sphere 0 front face: t=2.2, kind=0x42, normal=(0,0,-1), attr.w=0.5 */
   CHECK(r[0].hit == 1 && r[0].prim_id == 0 && r[0].hit_kind == 0x42u &&
            nearf(r[0].hit_t, 2.2f, 1e-3f) &&
            nearf(r[0].attr[2], -1.0f, 1e-3f) &&
            nearf(r[0].attr[3], 0.5f, 1e-3f),
         "proc ray0: hit=%u prim=%u kind=%#x t=%g attr=(%g,%g,%g,%g)",
         r[0].hit, r[0].prim_id, r[0].hit_kind, r[0].hit_t, r[0].attr[0],
         r[0].attr[1], r[0].attr[2], r[0].attr[3]);

   /* Ray 1: AnyHit ignored 0x42 -> Intersection reported back face t=3.8, kind=0x43, normal=(0,0,+1) */
   CHECK(r[1].hit == 1 && r[1].prim_id == 0 && r[1].hit_kind == 0x43u &&
            nearf(r[1].hit_t, 3.8f, 1e-3f) &&
            nearf(r[1].attr[2], 1.0f, 1e-3f) &&
            nearf(r[1].attr[3], 0.5f, 1e-3f),
         "proc ray1: hit=%u prim=%u kind=%#x t=%g attr=(%g,%g,%g,%g)",
         r[1].hit, r[1].prim_id, r[1].hit_kind, r[1].hit_t, r[1].attr[0],
         r[1].attr[1], r[1].attr[2], r[1].attr[3]);

   /* Ray 2: sphere 1 front face: t=2.2, kind=0x55, attr.w=1.5 */
   CHECK(r[2].hit == 1 && r[2].prim_id == 1 && r[2].hit_kind == 0x55u &&
            nearf(r[2].hit_t, 2.2f, 1e-3f) &&
            nearf(r[2].attr[2], -1.0f, 1e-3f) &&
            nearf(r[2].attr[3], 1.5f, 1e-3f),
         "proc ray2: hit=%u prim=%u kind=%#x t=%g attr=(%g,%g,%g,%g)",
         r[2].hit, r[2].prim_id, r[2].hit_kind, r[2].hit_t, r[2].attr[0],
         r[2].attr[1], r[2].attr[2], r[2].attr[3]);

   /* Ray 3: enters AABB 0 corner, misses sphere -> Miss */
   CHECK(r[3].hit == 0xDEAD0005u, "proc ray3 expected miss, got %#x", r[3].hit);

   vkDestroyDescriptorPool(c->dev, dpool, NULL);
   vkDestroyPipeline(c->dev, pipe, NULL);
   vkDestroyShaderModule(c->dev, m_rgen, NULL);
   vkDestroyShaderModule(c->dev, m_rmiss, NULL);
   vkDestroyShaderModule(c->dev, m_rint, NULL);
   vkDestroyShaderModule(c->dev, m_rahit, NULL);
   vkDestroyShaderModule(c->dev, m_rchit, NULL);
   vkDestroyPipelineLayout(c->dev, layout, NULL);
   vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
   buf_destroy(c, &sbt);
   buf_destroy(c, &out_buf);
   as_destroy(c, &tlas);
   as_destroy(c, &blas);
}

/* ============================================================================
 * Case 6: callable (executeCallableEXT + callableDataEXT + inline SBT records +
 *         nested callable + stack size queries & dynamic stack size)
 * ============================================================================ */
static void
case_callable(const struct ctx *c)
{
   struct buf out_buf = buf_create(c, 8 * 4 * sizeof(uint32_t),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);

   VkDescriptorSetLayoutBinding binding = {
      0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_RAYGEN_BIT_KHR,
      NULL};
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorSetLayout(
      c->dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 1,
         .pBindings = &binding,
      },
      NULL, &dsl));
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VK_CHECK(vkCreatePipelineLayout(
      c->dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      },
      NULL, &layout));

   VkShaderModule m_rgen = load_shader(c, "callable.rgen.spv");
   VkShaderModule m_add = load_shader(c, "callable_add.rcall.spv");
   VkShaderModule m_mul = load_shader(c, "callable_mul.rcall.spv");
   VkPipelineShaderStageCreateInfo stages[3] = {
      stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen),
      stage_ci(VK_SHADER_STAGE_CALLABLE_BIT_KHR, m_add),
      stage_ci(VK_SHADER_STAGE_CALLABLE_BIT_KHR, m_mul),
   };
   VkRayTracingShaderGroupCreateInfoKHR groups[3] = {
      group_general(0),
      group_general(1),
      group_general(2),
   };
   VkDynamicState dyn = VK_DYNAMIC_STATE_RAY_TRACING_PIPELINE_STACK_SIZE_KHR;
   VkPipelineDynamicStateCreateInfo dyn_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 1,
      .pDynamicStates = &dyn,
   };
   VkRayTracingPipelineCreateInfoKHR pci = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .stageCount = 3,
      .pStages = stages,
      .groupCount = 3,
      .pGroups = groups,
      .maxPipelineRayRecursionDepth = 1,
      .pDynamicState = &dyn_ci,
      .layout = layout,
   };
   VkPipeline pipe = VK_NULL_HANDLE;
   VK_CHECK(c->create_rt_pipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                   &pci, NULL, &pipe));

   /* Exercise stack size query API and dynamic stack size command. */
   VkDeviceSize s_rg = c->get_rt_stack_size(
      c->dev, pipe, 0, VK_SHADER_GROUP_SHADER_GENERAL_KHR);
   VkDeviceSize s_c0 = c->get_rt_stack_size(
      c->dev, pipe, 1, VK_SHADER_GROUP_SHADER_GENERAL_KHR);
   VkDeviceSize s_c1 = c->get_rt_stack_size(
      c->dev, pipe, 2, VK_SHADER_GROUP_SHADER_GENERAL_KHR);
   CHECK(s_rg > 0 && s_c0 > 0 && s_c1 > 0,
         "expected non-zero stack sizes, got (%" PRIu64 ", %" PRIu64 ", %" PRIu64 ")",
         (uint64_t)s_rg, (uint64_t)s_c0, (uint64_t)s_c1);
   uint32_t dyn_stack = (uint32_t)(s_rg + s_c1 + s_c0 + 256);

   const uint32_t hsz = c->rt_props.shaderGroupHandleSize;
   const uint32_t base_align = c->rt_props.shaderGroupBaseAlignment;
   const uint32_t call_stride = (uint32_t)align_up(hsz + 16, c->rt_props.shaderGroupHandleAlignment);
   uint8_t handles[3 * 64] = {0};
   VK_CHECK(c->get_rt_handles(c->dev, pipe, 0, 3, 3 * hsz, handles));

   struct buf sbt = sbt_alloc(c, base_align + 2 * call_stride);
   uint64_t off = align_up(sbt.addr, base_align) - sbt.addr;
   uint8_t *cpu = (uint8_t *)sbt.map + off;
   memcpy(cpu, handles + 0 * hsz, hsz);

   /* Callable 0 (add): addend=10, recTag=0x01 */
   uint32_t rec0[2] = {10u, 0x01u};
   memcpy(cpu + base_align + 0 * call_stride, handles + 1 * hsz, hsz);
   memcpy(cpu + base_align + 0 * call_stride + hsz, rec0, sizeof(rec0));

   /* Callable 1 (mul + nested add): factor=3, recTag=0x02 */
   uint32_t rec1[2] = {3u, 0x02u};
   memcpy(cpu + base_align + 1 * call_stride, handles + 2 * hsz, hsz);
   memcpy(cpu + base_align + 1 * call_stride + hsz, rec1, sizeof(rec1));

   VkStridedDeviceAddressRegionKHR rgen = {sbt.addr + off, base_align, base_align};
   VkStridedDeviceAddressRegionKHR call = {sbt.addr + off + base_align,
                                           call_stride, 2 * call_stride};
   VkStridedDeviceAddressRegionKHR empty = {0};

   VkDescriptorPoolSize pool_size = {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1};
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorPool(
      c->dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 1,
         .pPoolSizes = &pool_size,
      },
      NULL, &dpool));
   VkDescriptorSet ds = VK_NULL_HANDLE;
   VK_CHECK(vkAllocateDescriptorSets(
      c->dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      },
      &ds));

   VkDescriptorBufferInfo bi = {out_buf.handle, 0, VK_WHOLE_SIZE};
   VkWriteDescriptorSet write = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
      .dstSet = ds,
      .dstBinding = 0,
      .descriptorCount = 1,
      .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
      .pBufferInfo = &bi,
   };
   vkUpdateDescriptorSets(c->dev, 1, &write, 0, NULL);

   VkCommandBuffer cmd = cmd_begin(c);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe);
   c->cmd_set_rt_stack_size(cmd, dyn_stack);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout,
                           0, 1, &ds, 0, NULL);
   c->cmd_trace_rays(cmd, &rgen, &empty, &empty, &call, 8, 1, 1);
   cmd_submit_wait(c, cmd);

   const uint32_t *r = out_buf.map;
   for (uint32_t i = 0; i < 8; i++) {
      uint32_t exp_val = ((i + 1u) + 10u) * 3u;
      uint32_t exp_tag = 0x01u | 0x02u | (0x02u << 16u);
      uint32_t exp_extra = 5u + 10u; /* nested callable 0 */
      uint32_t exp_depth = 3u;       /* add(1) + nested add(1) + mul(1) */
      CHECK(r[i * 4 + 0] == exp_val && r[i * 4 + 1] == exp_tag &&
               r[i * 4 + 2] == exp_extra && r[i * 4 + 3] == exp_depth,
            "callable[%u]: got (%u,%#x,%u,%u), exp (%u,%#x,%u,%u)", i,
            r[i * 4 + 0], r[i * 4 + 1], r[i * 4 + 2], r[i * 4 + 3],
            exp_val, exp_tag, exp_extra, exp_depth);
   }

   vkDestroyDescriptorPool(c->dev, dpool, NULL);
   vkDestroyPipeline(c->dev, pipe, NULL);
   vkDestroyShaderModule(c->dev, m_rgen, NULL);
   vkDestroyShaderModule(c->dev, m_add, NULL);
   vkDestroyShaderModule(c->dev, m_mul, NULL);
   vkDestroyPipelineLayout(c->dev, layout, NULL);
   vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
   buf_destroy(c, &sbt);
   buf_destroy(c, &out_buf);
}

/* ============================================================================
 * Case 7: recursion (ClosestHit firing secondary traceRayEXT, verifying parent
 *         gl_PrimitiveID, gl_WorldRayOriginEXT, gl_HitTEXT, shaderRecordEXT
 *         survive intact across both nested hit and nested miss)
 * ============================================================================ */
struct rec_out {
   uint32_t depth;
   uint32_t mode;
   uint32_t prim_before;
   uint32_t prim_after;
   uint32_t rec_before;
   uint32_t rec_after;
   uint32_t child_hit;
   uint32_t child_prim;
   float orig_before[4];
   float orig_after[4];
};
_Static_assert(sizeof(struct rec_out) == 64, "rec_out layout");

static void
case_recursion(const struct ctx *c)
{
   /* Prim 0 at z = 2, Prim 1 at z = 5 */
   const float verts[18] = {
      0, 0, 2,  4, 0, 2,  0, 4, 2,
      0, 0, 5,  4, 0, 5,  0, 4, 5,
   };
   struct accel blas =
      build_tri_blas_2geom(c, verts, 2, NULL, 0, VK_GEOMETRY_OPAQUE_BIT_KHR);
   VkAccelerationStructureInstanceKHR inst =
      make_inst(mat_scale_translate(1, 1, 1, 0, 0, 0), 0, 0, blas.addr);
   struct accel tlas = build_tlas(c, 1, &inst);

   struct buf out_buf = buf_create(c, 2 * sizeof(struct rec_out),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);

   VkDescriptorSetLayoutBinding bindings[2] = {
      {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR | VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR,
       NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorSetLayout(
      c->dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings = bindings,
      },
      NULL, &dsl));
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VK_CHECK(vkCreatePipelineLayout(
      c->dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      },
      NULL, &layout));

   VkShaderModule m_rgen = load_shader(c, "recursion.rgen.spv");
   VkShaderModule m_rmiss = load_shader(c, "recursion.rmiss.spv");
   VkShaderModule m_rchit = load_shader(c, "recursion.rchit.spv");
   VkPipelineShaderStageCreateInfo stages[3] = {
      stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen),
      stage_ci(VK_SHADER_STAGE_MISS_BIT_KHR, m_rmiss),
      stage_ci(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, m_rchit),
   };
   VkRayTracingShaderGroupCreateInfoKHR groups[3] = {
      group_general(0),
      group_general(1),
      group_tri_hit(2, VK_SHADER_UNUSED_KHR),
   };
   VkRayTracingPipelineCreateInfoKHR pci = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .stageCount = 3,
      .pStages = stages,
      .groupCount = 3,
      .pGroups = groups,
      .maxPipelineRayRecursionDepth = 2,
      .layout = layout,
   };
   VkPipeline pipe = VK_NULL_HANDLE;
   VK_CHECK(c->create_rt_pipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                   &pci, NULL, &pipe));

   const uint32_t hsz = c->rt_props.shaderGroupHandleSize;
   const uint32_t base_align = c->rt_props.shaderGroupBaseAlignment;
   uint8_t handles[3 * 64] = {0};
   VK_CHECK(c->get_rt_handles(c->dev, pipe, 0, 3, 3 * hsz, handles));

   struct buf sbt = sbt_alloc(c, base_align * 3);
   uint64_t off = align_up(sbt.addr, base_align) - sbt.addr;
   uint8_t *cpu = (uint8_t *)sbt.map + off;
   memcpy(cpu + 0 * base_align, handles + 0 * hsz, hsz);
   memcpy(cpu + 1 * base_align, handles + 1 * hsz, hsz);
   memcpy(cpu + 2 * base_align, handles + 2 * hsz, hsz);
   uint32_t chit_rec[2] = {0x55AA1234u, 0u};
   memcpy(cpu + 2 * base_align + hsz, chit_rec, sizeof(chit_rec));

   VkStridedDeviceAddressRegionKHR rgen = {sbt.addr + off, base_align, base_align};
   VkStridedDeviceAddressRegionKHR miss = {sbt.addr + off + base_align, base_align,
                                           base_align};
   VkStridedDeviceAddressRegionKHR hit = {sbt.addr + off + 2 * base_align,
                                          base_align, base_align};
   VkStridedDeviceAddressRegionKHR empty = {0};

   VkDescriptorPoolSize sizes[2] = {
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorPool(
      c->dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 2,
         .pPoolSizes = sizes,
      },
      NULL, &dpool));
   VkDescriptorSet ds = VK_NULL_HANDLE;
   VK_CHECK(vkAllocateDescriptorSets(
      c->dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      },
      &ds));

   VkWriteDescriptorSetAccelerationStructureKHR as_w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas.handle,
   };
   VkDescriptorBufferInfo bi = {out_buf.handle, 0, VK_WHOLE_SIZE};
   VkWriteDescriptorSet writes[2] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .pNext = &as_w,
       .dstSet = ds,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds,
       .dstBinding = 1,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &bi},
   };
   vkUpdateDescriptorSets(c->dev, 2, writes, 0, NULL);

   VkCommandBuffer cmd = cmd_begin(c);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout,
                           0, 1, &ds, 0, NULL);
   c->cmd_trace_rays(cmd, &rgen, &miss, &hit, &empty, 2, 1, 1);
   cmd_submit_wait(c, cmd);

   const struct rec_out *r = out_buf.map;
   /* Ray 0: primary prim 0 -> secondary hit prim 1 -> parent state preserved */
   CHECK(r[0].prim_before == 0 && r[0].prim_after == 0 &&
            r[0].rec_before == 0x55AA1234u && r[0].rec_after == 0x55AA1234u &&
            r[0].child_hit == 1u && r[0].child_prim == 1u &&
            nearf(r[0].orig_before[0], 0.5f, 1e-3f) &&
            nearf(r[0].orig_after[0], 0.5f, 1e-3f) &&
            nearf(r[0].orig_before[3], 2.0f, 1e-3f) &&
            nearf(r[0].orig_after[3], 2.0f, 1e-3f),
         "recursion ray0: prim(%u->%u) rec(%#x->%#x) child(%#x,p=%u) ox(%g->%g) t(%g->%g)",
         r[0].prim_before, r[0].prim_after, r[0].rec_before, r[0].rec_after,
         r[0].child_hit, r[0].child_prim, r[0].orig_before[0],
         r[0].orig_after[0], r[0].orig_before[3], r[0].orig_after[3]);

   /* Ray 1: primary prim 0 -> secondary miss -> parent state preserved */
   CHECK(r[1].prim_before == 0 && r[1].prim_after == 0 &&
            r[1].rec_before == 0x55AA1234u && r[1].rec_after == 0x55AA1234u &&
            r[1].child_hit == 0xDEAD0007u && r[1].child_prim == 0x7777u &&
            nearf(r[1].orig_before[0], 0.75f, 1e-3f) &&
            nearf(r[1].orig_after[0], 0.75f, 1e-3f) &&
            nearf(r[1].orig_before[3], 2.0f, 1e-3f) &&
            nearf(r[1].orig_after[3], 2.0f, 1e-3f),
         "recursion ray1: prim(%u->%u) rec(%#x->%#x) child(%#x,p=%u) ox(%g->%g) t(%g->%g)",
         r[1].prim_before, r[1].prim_after, r[1].rec_before, r[1].rec_after,
         r[1].child_hit, r[1].child_prim, r[1].orig_before[0],
         r[1].orig_after[0], r[1].orig_before[3], r[1].orig_after[3]);

   vkDestroyDescriptorPool(c->dev, dpool, NULL);
   vkDestroyPipeline(c->dev, pipe, NULL);
   vkDestroyShaderModule(c->dev, m_rgen, NULL);
   vkDestroyShaderModule(c->dev, m_rmiss, NULL);
   vkDestroyShaderModule(c->dev, m_rchit, NULL);
   vkDestroyPipelineLayout(c->dev, layout, NULL);
   vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
   buf_destroy(c, &sbt);
   buf_destroy(c, &out_buf);
   as_destroy(c, &tlas);
   as_destroy(c, &blas);
}

/* ============================================================================
 * Case 8: indirect (vkCmdTraceRaysIndirectKHR non-zero 3D dims + zero-dim
 *         no-op for both direct and indirect)
 * ============================================================================ */
static void
case_indirect(const struct ctx *c)
{
   const float verts[9] = {0, 0, 2,  4, 0, 2,  0, 4, 2};
   struct accel blas =
      build_tri_blas_2geom(c, verts, 1, NULL, 0, VK_GEOMETRY_OPAQUE_BIT_KHR);
   VkAccelerationStructureInstanceKHR inst =
      make_inst(mat_scale_translate(1, 1, 1, 0, 0, 0), 0, 0, blas.addr);
   struct accel tlas = build_tlas(c, 1, &inst);

   const uint32_t MAX_SLOTS = 32;
   struct buf out_buf = buf_create(c, MAX_SLOTS * 4 * sizeof(uint32_t),
                                   VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
   struct buf ind_buf = buf_create(
      c, 2 * sizeof(VkTraceRaysIndirectCommandKHR),
      VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT |
         VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
      true);

   VkTraceRaysIndirectCommandKHR *cmds = ind_buf.map;
   cmds[0] = (VkTraceRaysIndirectCommandKHR){0, 4, 1};  /* zero-dim no-op */
   cmds[1] = (VkTraceRaysIndirectCommandKHR){4, 3, 2};  /* 24 invocations */

   VkDescriptorSetLayoutBinding bindings[2] = {
      {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1,
       VK_SHADER_STAGE_RAYGEN_BIT_KHR, NULL},
   };
   VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorSetLayout(
      c->dev,
      &(VkDescriptorSetLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
         .bindingCount = 2,
         .pBindings = bindings,
      },
      NULL, &dsl));
   VkPipelineLayout layout = VK_NULL_HANDLE;
   VK_CHECK(vkCreatePipelineLayout(
      c->dev,
      &(VkPipelineLayoutCreateInfo){
         .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
         .setLayoutCount = 1,
         .pSetLayouts = &dsl,
      },
      NULL, &layout));

   VkShaderModule m_rgen = load_shader(c, "indirect.rgen.spv");
   VkShaderModule m_rmiss = load_shader(c, "indirect.rmiss.spv");
   VkShaderModule m_rchit = load_shader(c, "indirect.rchit.spv");
   VkPipelineShaderStageCreateInfo stages[3] = {
      stage_ci(VK_SHADER_STAGE_RAYGEN_BIT_KHR, m_rgen),
      stage_ci(VK_SHADER_STAGE_MISS_BIT_KHR, m_rmiss),
      stage_ci(VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, m_rchit),
   };
   VkRayTracingShaderGroupCreateInfoKHR groups[3] = {
      group_general(0),
      group_general(1),
      group_tri_hit(2, VK_SHADER_UNUSED_KHR),
   };
   const VkDynamicState dyn_stack =
      VK_DYNAMIC_STATE_RAY_TRACING_PIPELINE_STACK_SIZE_KHR;
   VkPipelineDynamicStateCreateInfo dyn_ci = {
      .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
      .dynamicStateCount = 1,
      .pDynamicStates = &dyn_stack,
   };
   VkRayTracingPipelineCreateInfoKHR pci = {
      .sType = VK_STRUCTURE_TYPE_RAY_TRACING_PIPELINE_CREATE_INFO_KHR,
      .stageCount = 3,
      .pStages = stages,
      .groupCount = 3,
      .pGroups = groups,
      .maxPipelineRayRecursionDepth = 1,
      .pDynamicState = &dyn_ci,
      .layout = layout,
   };
   VkPipeline pipe = VK_NULL_HANDLE;
   VK_CHECK(c->create_rt_pipelines(c->dev, VK_NULL_HANDLE, VK_NULL_HANDLE, 1,
                                   &pci, NULL, &pipe));

   const uint32_t hsz = c->rt_props.shaderGroupHandleSize;
   const uint32_t base_align = c->rt_props.shaderGroupBaseAlignment;
   uint8_t handles[3 * 64] = {0};
   VK_CHECK(c->get_rt_handles(c->dev, pipe, 0, 3, 3 * hsz, handles));

   struct buf sbt = sbt_alloc(c, base_align * 3);
   uint64_t off = align_up(sbt.addr, base_align) - sbt.addr;
   uint8_t *cpu = (uint8_t *)sbt.map + off;
   memcpy(cpu + 0 * base_align, handles + 0 * hsz, hsz);
   memcpy(cpu + 1 * base_align, handles + 1 * hsz, hsz);
   memcpy(cpu + 2 * base_align, handles + 2 * hsz, hsz);

   VkStridedDeviceAddressRegionKHR rgen = {sbt.addr + off, base_align, base_align};
   VkStridedDeviceAddressRegionKHR miss = {sbt.addr + off + base_align, base_align,
                                           base_align};
   VkStridedDeviceAddressRegionKHR hit = {sbt.addr + off + 2 * base_align,
                                          base_align, base_align};
   VkStridedDeviceAddressRegionKHR empty = {0};

   VkDescriptorPoolSize sizes[2] = {
      {VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, 1},
      {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1},
   };
   VkDescriptorPool dpool = VK_NULL_HANDLE;
   VK_CHECK(vkCreateDescriptorPool(
      c->dev,
      &(VkDescriptorPoolCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
         .maxSets = 1,
         .poolSizeCount = 2,
         .pPoolSizes = sizes,
      },
      NULL, &dpool));
   VkDescriptorSet ds = VK_NULL_HANDLE;
   VK_CHECK(vkAllocateDescriptorSets(
      c->dev,
      &(VkDescriptorSetAllocateInfo){
         .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
         .descriptorPool = dpool,
         .descriptorSetCount = 1,
         .pSetLayouts = &dsl,
      },
      &ds));

   VkWriteDescriptorSetAccelerationStructureKHR as_w = {
      .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
      .accelerationStructureCount = 1,
      .pAccelerationStructures = &tlas.handle,
   };
   VkDescriptorBufferInfo bi = {out_buf.handle, 0, VK_WHOLE_SIZE};
   VkWriteDescriptorSet writes[2] = {
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .pNext = &as_w,
       .dstSet = ds,
       .dstBinding = 0,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR},
      {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
       .dstSet = ds,
       .dstBinding = 1,
       .descriptorCount = 1,
       .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
       .pBufferInfo = &bi},
   };
   vkUpdateDescriptorSets(c->dev, 2, writes, 0, NULL);

   /* Fill sentinel before zero-dim direct & indirect no-ops */
   uint32_t *out = out_buf.map;
   for (uint32_t i = 0; i < MAX_SLOTS * 4; i++)
      out[i] = 0xCAFEBABEu;

   VkCommandBuffer cmd = cmd_begin(c);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout,
                           0, 1, &ds, 0, NULL);
   c->cmd_trace_rays(cmd, &rgen, &miss, &hit, &empty, 0, 4, 1);
   c->cmd_trace_rays_indirect(cmd, &rgen, &miss, &hit, &empty, ind_buf.addr);
   cmd_submit_wait(c, cmd);

   for (uint32_t i = 0; i < MAX_SLOTS * 4; i++) {
      CHECK(out[i] == 0xCAFEBABEu,
            "zero-dim trace overwrote out[%u] with %#x", i, out[i]);
   }

   /* Also exercise an extreme dynamic stack size (0xFFFFFFC0) to confirm no
    * 32-bit overflow or divide-by-zero in worker stack budgeting. */
   cmd = cmd_begin(c);
   vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, pipe);
   vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_RAY_TRACING_KHR, layout,
                           0, 1, &ds, 0, NULL);
   c->cmd_set_rt_stack_size(cmd, 0xFFFFFFC0u);
   c->cmd_trace_rays_indirect(
      cmd, &rgen, &miss, &hit, &empty,
      ind_buf.addr + sizeof(VkTraceRaysIndirectCommandKHR));
   cmd_submit_wait(c, cmd);

   for (uint32_t z = 0; z < 2; z++) {
      for (uint32_t y = 0; y < 3; y++) {
         for (uint32_t x = 0; x < 4; x++) {
            uint32_t flat = (z * 3 + y) * 4 + x;
            uint32_t exp_pay = ((x & 1u) == 0u) ? 1u : 2u;
            uint32_t exp_w = (4u << 16u) | (3u << 8u) | exp_pay;
            CHECK(out[flat * 4 + 0] == x && out[flat * 4 + 1] == y &&
                     out[flat * 4 + 2] == z && out[flat * 4 + 3] == exp_w,
                  "indirect[%u]: got (%u,%u,%u,%#x), exp (%u,%u,%u,%#x)", flat,
                  out[flat * 4 + 0], out[flat * 4 + 1], out[flat * 4 + 2],
                  out[flat * 4 + 3], x, y, z, exp_w);
         }
      }
   }
   for (uint32_t i = 24 * 4; i < MAX_SLOTS * 4; i++) {
      CHECK(out[i] == 0xCAFEBABEu,
            "indirect overran into sentinel out[%u] = %#x", i, out[i]);
   }

   vkDestroyDescriptorPool(c->dev, dpool, NULL);
   vkDestroyPipeline(c->dev, pipe, NULL);
   vkDestroyShaderModule(c->dev, m_rgen, NULL);
   vkDestroyShaderModule(c->dev, m_rmiss, NULL);
   vkDestroyShaderModule(c->dev, m_rchit, NULL);
   vkDestroyPipelineLayout(c->dev, layout, NULL);
   vkDestroyDescriptorSetLayout(c->dev, dsl, NULL);
   buf_destroy(c, &sbt);
   buf_destroy(c, &ind_buf);
   buf_destroy(c, &out_buf);
   as_destroy(c, &tlas);
   as_destroy(c, &blas);
}

int
main(int argc, char **argv)
{
   if (argc != 2) {
      fprintf(stderr,
              "Usage: %s <raygen-miss|triangle-hit|sbt-records|anyhit|"
              "procedural-aabb|callable|recursion|indirect|--check-default-off>\n",
              argv[0]);
      return 2;
   }

   if (strcmp(argv[1], "--check-default-off") == 0) {
      check_default_off();
      return 0;
   }

   struct ctx c;
   ctx_init(&c);

   if (strcmp(argv[1], "raygen-miss") == 0)
      case_raygen_miss(&c);
   else if (strcmp(argv[1], "triangle-hit") == 0)
      case_triangle_hit(&c);
   else if (strcmp(argv[1], "sbt-records") == 0)
      case_sbt_records(&c);
   else if (strcmp(argv[1], "anyhit") == 0)
      case_anyhit(&c);
   else if (strcmp(argv[1], "procedural-aabb") == 0)
      case_procedural_aabb(&c);
   else if (strcmp(argv[1], "callable") == 0)
      case_callable(&c);
   else if (strcmp(argv[1], "recursion") == 0)
      case_recursion(&c);
   else if (strcmp(argv[1], "indirect") == 0)
      case_indirect(&c);
   else {
      fprintf(stderr, "Unknown case: %s\n", argv[1]);
      ctx_fini(&c);
      return 2;
   }

   ctx_fini(&c);
   return 0;
}
