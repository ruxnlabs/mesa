// SPDX-License-Identifier: MIT
// Usage: video_planes [list|dma-buf]
// The planes of a video frame as images of the LINEAR modifier. See README.md.
#include <fcntl.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <drm/drm.h>
#include <drm/drm_fourcc.h>
#include <vulkan/vulkan.h>

/* No multiple of what a driver aligns rows to. */
#define W 250u
#define H 62u

static const struct {
   VkFormat format;
   uint32_t cpp;
   const char *name;
} formats[] = {
   {VK_FORMAT_R8_UNORM, 1, "R8"},
   {VK_FORMAT_R8G8_UNORM, 2, "RG8"},
   {VK_FORMAT_R16_UNORM, 2, "R16"},
   {VK_FORMAT_R16G16_UNORM, 4, "RG16"},
};

static const char *const extensions[] = {
   VK_EXT_IMAGE_DRM_FORMAT_MODIFIER_EXTENSION_NAME,
   VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
   VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
};

static const VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_DST_BIT;

static VkPhysicalDevice gpu;
static VkDevice dev;
static VkQueue queue;
static uint32_t family;
static VkCommandPool pool;
static VkBuffer staging;
static uint8_t *staging_map;
static PFN_vkGetImageDrmFormatModifierPropertiesEXT get_modifier;

#define VK(call) do {                                                         \
   VkResult result_ = (call);                                                 \
   if (result_ != VK_SUCCESS) {                                               \
      fprintf(stderr, "line %d: %s returned %d\n", __LINE__, #call, result_); \
      exit(1);                                                                \
   }                                                                          \
} while (0)

#define CHECK(condition) do {                                                 \
   if (!(condition)) {                                                        \
      fprintf(stderr, "line %d: %s\n", __LINE__, #condition);                 \
      exit(1);                                                                \
   }                                                                          \
} while (0)

/* The byte at column x of row y. Another seed is another picture. */
static uint8_t
texel(uint32_t seed, uint32_t x, uint32_t y)
{
   uint32_t v = (x + 1) * 2654435761u ^ (y + 1) * 40503u ^ seed * 97u;
   return v ^ v >> 11 ^ v >> 19;
}

static void
fill(uint8_t *rows, size_t pitch, uint32_t cpp, uint32_t seed)
{
   for (uint32_t y = 0; y < H; ++y)
      for (uint32_t x = 0; x < W * cpp; ++x)
         rows[y * pitch + x] = texel(seed, x, y);
}

static void
compare(const char *what, const uint8_t *rows, size_t pitch, uint32_t cpp,
        uint32_t seed)
{
   uint32_t wrong = 0;
   for (uint32_t y = 0; y < H; ++y)
      for (uint32_t x = 0; x < W * cpp; ++x)
         if (rows[y * pitch + x] != texel(seed, x, y) && !wrong++)
            fprintf(stderr, "%s: byte %u of row %u is %u, not %u\n", what, x, y,
                    rows[y * pitch + x], texel(seed, x, y));
   if (wrong) {
      fprintf(stderr, "%s: %u of %u bytes are wrong\n", what, wrong, W * H * cpp);
      exit(1);
   }
}

static uint32_t
memory_type(uint32_t bits, VkMemoryPropertyFlags flags)
{
   VkPhysicalDeviceMemoryProperties mem;
   vkGetPhysicalDeviceMemoryProperties(gpu, &mem);
   for (uint32_t i = 0; i < mem.memoryTypeCount; ++i)
      if (bits & (1u << i) && (mem.memoryTypes[i].propertyFlags & flags) == flags)
         return i;
   return UINT32_MAX;
}

/* The query, with a handle type or without one (0). */
static VkResult
query(VkFormat format, VkExternalMemoryHandleTypeFlagBits handle,
      VkExternalMemoryFeatureFlags *features)
{
   VkPhysicalDeviceExternalImageFormatInfo external = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO,
      .handleType = handle,
   };
   VkPhysicalDeviceImageDrmFormatModifierInfoEXT modifier = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT,
      .pNext = handle ? &external : NULL,
      .drmFormatModifier = DRM_FORMAT_MOD_LINEAR,
   };
   VkExternalImageFormatProperties external_props = {
      .sType = VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES,
   };
   VkImageFormatProperties2 props = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2,
      .pNext = handle ? &external_props : NULL,
   };
   VkResult result = vkGetPhysicalDeviceImageFormatProperties2(
      gpu, &(VkPhysicalDeviceImageFormatInfo2){
         .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2,
         .pNext = &modifier,
         .format = format,
         .type = VK_IMAGE_TYPE_2D,
         .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
         .usage = usage,
      }, &props);
   if (features)
      *features = external_props.externalMemoryProperties.externalMemoryFeatures;
   if (result == VK_SUCCESS)
      CHECK(props.imageFormatProperties.maxExtent.width >= W &&
            props.imageFormatProperties.maxExtent.height >= H);
   return result;
}

/* An image with a layout of the caller's, or from a list of modifiers. */
static VkResult
create(VkFormat format, const VkSubresourceLayout *layout, bool external,
       VkImage *image)
{
   const uint64_t linear = DRM_FORMAT_MOD_LINEAR;
   VkExternalMemoryImageCreateInfo external_info = {
      .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
      .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
   };
   VkImageDrmFormatModifierListCreateInfoEXT list = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
      .pNext = external ? &external_info : NULL,
      .drmFormatModifierCount = 1,
      .pDrmFormatModifiers = &linear,
   };
   VkImageDrmFormatModifierExplicitCreateInfoEXT explicit = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_EXPLICIT_CREATE_INFO_EXT,
      .pNext = external ? &external_info : NULL,
      .drmFormatModifier = linear,
      .drmFormatModifierPlaneCount = 1,
      .pPlaneLayouts = layout,
   };
   return vkCreateImage(dev, &(VkImageCreateInfo){
      .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
      .pNext = layout ? (const void *)&explicit : &list,
      .imageType = VK_IMAGE_TYPE_2D,
      .format = format,
      .extent = {W, H, 1},
      .mipLevels = 1,
      .arrayLayers = 1,
      .samples = VK_SAMPLE_COUNT_1_BIT,
      .tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT,
      .usage = usage,
   }, NULL, image);
}

static VkSubresourceLayout
layout_of(VkImage image)
{
   VkImageDrmFormatModifierPropertiesEXT modifier = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_PROPERTIES_EXT,
      .drmFormatModifier = DRM_FORMAT_MOD_INVALID,
   };
   VK(get_modifier(dev, image, &modifier));
   CHECK(modifier.drmFormatModifier == DRM_FORMAT_MOD_LINEAR);
   VkSubresourceLayout layout;
   vkGetImageSubresourceLayout(dev, image, &(VkImageSubresource){
      .aspectMask = VK_IMAGE_ASPECT_MEMORY_PLANE_0_BIT_EXT,
   }, &layout);
   return layout;
}

/* Memory for the image: its own, or the dma-buf when fd is not -1. */
static VkResult
allocate(VkImage image, int fd, VkExternalMemoryHandleTypeFlags export,
         VkDeviceMemory *memory)
{
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, image, &req);
   uint32_t type = memory_type(req.memoryTypeBits,
                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                               VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
   CHECK(type != UINT32_MAX);
   VkMemoryDedicatedAllocateInfo dedicated = {
      .sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
      .image = image,
   };
   VkImportMemoryFdInfoKHR import = {
      .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
      .pNext = &dedicated,
      .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
      .fd = fd < 0 ? -1 : fcntl(fd, F_DUPFD_CLOEXEC, 0),
   };
   VkExportMemoryAllocateInfo out = {
      .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
      .pNext = &dedicated,
      .handleTypes = export,
   };
   VkResult result = vkAllocateMemory(dev, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .pNext = fd >= 0 ? (const void *)&import : export ? (const void *)&out
                                                       : &dedicated,
      .allocationSize = req.size,
      .memoryTypeIndex = type,
   }, NULL, memory);
   if (result != VK_SUCCESS && import.fd >= 0)
      close(import.fd);
   return result;
}

/* Copies the staging buffer into the image, or the image into it. */
static void
copy(VkImage image, bool in, bool foreign)
{
   VkCommandBuffer cmd;
   VK(vkAllocateCommandBuffers(dev, &(VkCommandBufferAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
      .commandPool = pool, .commandBufferCount = 1,
      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
   }, &cmd));
   VK(vkBeginCommandBuffer(cmd, &(VkCommandBufferBeginInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
   }));
   VkImageMemoryBarrier barrier = {
      .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
      .oldLayout = in ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL,
      .newLayout = VK_IMAGE_LAYOUT_GENERAL,
      .srcQueueFamilyIndex = foreign ? VK_QUEUE_FAMILY_EXTERNAL : family,
      .dstQueueFamilyIndex = family,
      .image = image,
      .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
   };
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1,
                        &barrier);
   const VkBufferImageCopy region = {
      .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
      .imageExtent = {W, H, 1},
   };
   if (in)
      vkCmdCopyBufferToImage(cmd, staging, image, VK_IMAGE_LAYOUT_GENERAL, 1, &region);
   else
      vkCmdCopyImageToBuffer(cmd, image, VK_IMAGE_LAYOUT_GENERAL, staging, 1, &region);
   vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                        VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &(VkMemoryBarrier){
      .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
      .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
      .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
   }, 0, NULL, 0, NULL);
   VK(vkEndCommandBuffer(cmd));
   VkFence fence;
   VK(vkCreateFence(dev, &(VkFenceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
   }, NULL, &fence));
   VK(vkQueueSubmit(queue, 1, &(VkSubmitInfo){
      .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1,
      .pCommandBuffers = &cmd,
   }, fence));
   VK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_C(5000000000)));
   vkDestroyFence(dev, fence, NULL);
   vkFreeCommandBuffers(dev, pool, 1, &cmd);
}

/* The layout of the images that are not made from a list. */
static const VkSubresourceLayout given = {.offset = 5 * 1280, .rowPitch = 1280};

/* An image in ordinary memory, from a list of modifiers or with a layout. */
static void
ordinary(unsigned f, const VkSubresourceLayout *wanted)
{
   const uint32_t cpp = formats[f].cpp;
   VkExternalMemoryFeatureFlags features;
   VK(query(formats[f].format, 0, NULL));
   VK(query(formats[f].format, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            &features));
   CHECK(features & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT);

   VkImage image;
   VkDeviceMemory memory;
   VK(create(formats[f].format, wanted, false, &image));
   const VkSubresourceLayout layout = layout_of(image);
   VkMemoryRequirements req;
   vkGetImageMemoryRequirements(dev, image, &req);
   if (wanted)
      CHECK(layout.offset == wanted->offset && layout.rowPitch == wanted->rowPitch);
   else
      CHECK(layout.offset == 0 && layout.rowPitch >= W * cpp);
   CHECK(req.size >= layout.offset + layout.rowPitch * (H - 1) + W * cpp);
   VK(allocate(image, -1, 0, &memory));
   VK(vkBindImageMemory(dev, image, memory, 0));

   fill(staging_map, W * cpp, cpp, f);
   copy(image, true, false);
   memset(staging_map, 0xee, W * H * cpp);
   copy(image, false, false);
   compare("copied in and out", staging_map, W * cpp, cpp, f);

   /* The rows lie where the layout says. */
   uint8_t *map;
   VK(vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, (void **)&map));
   compare("in memory", map + layout.offset, layout.rowPitch, cpp, f);
   fill(map + layout.offset, layout.rowPitch, cpp, f + 10);
   copy(image, false, false);
   compare("written by the CPU", staging_map, W * cpp, cpp, f + 10);
   vkUnmapMemory(dev, memory);
   vkDestroyImage(dev, image, NULL);

   /* The same plane 66 rows past what it asked for: more than the 16 KiB
    * its memory may have been rounded up to. */
   VkSubresourceLayout past = layout;
   past.offset = (req.size / layout.rowPitch + 66 - H) * layout.rowPitch;
   VK(create(formats[f].format, &past, false, &image));
   CHECK(vkBindImageMemory(dev, image, memory, 0) != VK_SUCCESS);
   vkDestroyImage(dev, image, NULL);
   vkFreeMemory(dev, memory, NULL);
   printf("%s %s: rows of %" PRIu64 " bytes, past the end refused, dma-buf %s\n",
          formats[f].name, wanted ? "with a layout" : "from a list", layout.rowPitch,
          features & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT ? "in and out"
                                                               : "in only");

   /* Memory that would not go out is not given as if it would. */
   if (!(features & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT)) {
      VK(create(formats[f].format, wanted, true, &image));
      CHECK(allocate(image, -1, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                     &memory) != VK_SUCCESS);
      vkDestroyImage(dev, image, NULL);
   }
}

/* A buffer of the guest's kernel driver, as its uapi/pvg_drm.h has it. */
struct pvg_bo_create {
   __u64 size;
   __u32 flags, width, height, handle, pitch, pad;
   __u64 address, offset;
};
#define PVG_BO_CREATE DRM_IOWR(DRM_COMMAND_BASE + 0x01, struct pvg_bo_create)
#define PVG_BO_SURFACE 1

struct frame {
   int node, fd;
   uint32_t handle;
   uint64_t size;
   uint8_t *map;
};

static int
open_pvg(void)
{
   for (int i = 128; i < 136; ++i) {
      char path[32], name[16] = "";
      snprintf(path, sizeof(path), "/dev/dri/renderD%d", i);
      int fd = open(path, O_RDWR | O_CLOEXEC);
      if (fd < 0)
         continue;
      struct drm_version version = {.name = name, .name_len = sizeof(name) - 1};
      if (!ioctl(fd, DRM_IOCTL_VERSION, &version) && !strcmp(name, "pvg"))
         return fd;
      close(fd);
   }
   return -1;
}

static struct frame
frame_new(int node, uint32_t width, uint32_t height)
{
   struct pvg_bo_create bo = {
      .flags = PVG_BO_SURFACE, .width = width, .height = height,
   };
   CHECK(!ioctl(node, PVG_BO_CREATE, &bo));
   struct drm_prime_handle prime = {
      .handle = bo.handle, .flags = DRM_CLOEXEC | DRM_RDWR, .fd = -1,
   };
   CHECK(!ioctl(node, DRM_IOCTL_PRIME_HANDLE_TO_FD, &prime));
   void *map = mmap(NULL, bo.size, PROT_READ | PROT_WRITE, MAP_SHARED, node, bo.offset);
   CHECK(map != MAP_FAILED);
   return (struct frame){node, prime.fd, bo.handle, bo.size, map};
}

static void
frame_free(struct frame *frame)
{
   munmap(frame->map, frame->size);
   close(frame->fd);
   struct drm_gem_close gone = {.handle = frame->handle};
   ioctl(frame->node, DRM_IOCTL_GEM_CLOSE, &gone);
}

/* A plane in the middle of a dma-buf, with the layout of who wrote it. */
static void
import(unsigned f, int node)
{
   const uint32_t cpp = formats[f].cpp;
   const VkSubresourceLayout layout = given;
   struct frame frame = frame_new(node, 1280 / 4, H + 10);
   VkImage image;
   VkDeviceMemory memory;
   memset(frame.map, 0xee, frame.size);
   fill(frame.map + layout.offset, layout.rowPitch, cpp, f + 20);

   VK(create(formats[f].format, &layout, true, &image));
   const VkSubresourceLayout told = layout_of(image);
   CHECK(told.offset == layout.offset && told.rowPitch == layout.rowPitch);
   VK(allocate(image, frame.fd, 0, &memory));
   VK(vkBindImageMemory(dev, image, memory, 0));
   copy(image, false, true);
   compare("taken in", staging_map, W * cpp, cpp, f + 20);
   fill(staging_map, W * cpp, cpp, f + 30);
   copy(image, true, false);
   compare("written to the dma-buf", frame.map + layout.offset, layout.rowPitch,
           cpp, f + 30);
   /* Nothing beside the plane was touched. */
   for (uint64_t i = 0; i < frame.size; ++i) {
      const uint64_t at = i - layout.offset;
      if (i < layout.offset || at / layout.rowPitch >= H ||
          at % layout.rowPitch >= W * cpp)
         CHECK(frame.map[i] == 0xee);
   }
   vkDestroyImage(dev, image, NULL);
   vkFreeMemory(dev, memory, NULL);

   /* The same plane where the buffer has too few rows left for it. */
   VkSubresourceLayout past = layout;
   past.offset = (frame.size / 1280 + 2 - H) * 1280;
   VK(create(formats[f].format, &past, true, &image));
   VkResult result = allocate(image, frame.fd, 0, &memory);
   if (result == VK_SUCCESS) {
      result = vkBindImageMemory(dev, image, memory, 0);
      vkFreeMemory(dev, memory, NULL);
   }
   CHECK(result == VK_ERROR_INVALID_EXTERNAL_HANDLE);
   vkDestroyImage(dev, image, NULL);
   frame_free(&frame);
   printf("%s from a dma-buf: read and written in place, past its end refused\n",
          formats[f].name);
}

/* Rows shorter than the picture is wide, but aligned. */
static void
short_rows(unsigned f)
{
   const VkSubresourceLayout layout = {.rowPitch = 128};
   VkImage image;
   CHECK(layout.rowPitch < W * formats[f].cpp);
   CHECK(create(formats[f].format, &layout, true, &image) ==
         VK_ERROR_INVALID_DRM_FORMAT_MODIFIER_PLANE_LAYOUT_EXT);
   printf("%s with rows of %" PRIu64 " bytes: refused\n", formats[f].name,
          layout.rowPitch);
}

static bool
has_extensions(VkPhysicalDevice device)
{
   uint32_t n = 0, found = 0;
   VK(vkEnumerateDeviceExtensionProperties(device, NULL, &n, NULL));
   VkExtensionProperties *all = calloc(n + 1, sizeof(*all));
   CHECK(all);
   VK(vkEnumerateDeviceExtensionProperties(device, NULL, &n, all));
   for (uint32_t i = 0; i < n; ++i)
      for (unsigned j = 0; j < 3; ++j)
         found += !strcmp(all[i].extensionName, extensions[j]);
   free(all);
   return found == 3;
}

static int
skip(const char *reason)
{
   fprintf(stderr, "SKIP: %s\n", reason);
   return 77;
}

int
main(int argc, char **argv)
{
   const bool list = argc < 2 || !strcmp(argv[1], "list");
   const bool dma_buf = argc < 2 || !strcmp(argv[1], "dma-buf");
   if (argc > 2 || (!list && !dma_buf)) {
      fprintf(stderr, "usage: video_planes [list|dma-buf]\n");
      return 2;
   }
   setvbuf(stdout, NULL, _IOLBF, 0);
   VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .apiVersion = VK_API_VERSION_1_2,
   };
   VkInstance instance;
   VK(vkCreateInstance(&(VkInstanceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
   }, NULL, &instance));
   uint32_t n = 1;
   VkResult found = vkEnumeratePhysicalDevices(instance, &n, &gpu);
   if ((found != VK_SUCCESS && found != VK_INCOMPLETE) || !n)
      return skip("no device");
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(gpu, &props);
   printf("Device: %s\n", props.deviceName);
   if (props.apiVersion < VK_API_VERSION_1_2 || !has_extensions(gpu))
      return skip("no images of a modifier, or no dma-bufs");
   for (unsigned f = 0; f < 4; ++f)
      if (query(formats[f].format, 0, NULL) == VK_ERROR_FORMAT_NOT_SUPPORTED)
         return skip("a format has no LINEAR modifier (an older kernel driver?)");

   VkQueueFamilyProperties queues[16];
   n = 16;
   vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, queues);
   while (family < n && !(queues[family].queueFlags & VK_QUEUE_GRAPHICS_BIT))
      ++family;
   CHECK(family < n);
   const float priority = 1;
   VK(vkCreateDevice(gpu, &(VkDeviceCreateInfo){
      .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
      .queueCreateInfoCount = 1,
      .pQueueCreateInfos = &(VkDeviceQueueCreateInfo){
         .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
         .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority,
      },
      .enabledExtensionCount = 3,
      .ppEnabledExtensionNames = extensions,
   }, NULL, &dev));
   vkGetDeviceQueue(dev, family, 0, &queue);
   get_modifier = (PFN_vkGetImageDrmFormatModifierPropertiesEXT)
      vkGetDeviceProcAddr(dev, "vkGetImageDrmFormatModifierPropertiesEXT");
   CHECK(get_modifier);
   VK(vkCreateCommandPool(dev, &(VkCommandPoolCreateInfo){
      .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family,
   }, NULL, &pool));
   VK(vkCreateBuffer(dev, &(VkBufferCreateInfo){
      .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
      .size = W * H * 4,
      .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
   }, NULL, &staging));
   VkMemoryRequirements req;
   vkGetBufferMemoryRequirements(dev, staging, &req);
   VkDeviceMemory staging_memory;
   VK(vkAllocateMemory(dev, &(VkMemoryAllocateInfo){
      .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
      .allocationSize = req.size,
      .memoryTypeIndex = memory_type(req.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                     VK_MEMORY_PROPERTY_HOST_COHERENT_BIT),
   }, NULL, &staging_memory));
   VK(vkBindBufferMemory(dev, staging, staging_memory, 0));
   VK(vkMapMemory(dev, staging_memory, 0, VK_WHOLE_SIZE, 0, (void **)&staging_map));

   const int node = dma_buf ? open_pvg() : -1;
   if (dma_buf && node < 0)
      return skip("no pvg device to make a dma-buf");
   for (unsigned f = 0; f < 4; ++f) {
      if (list) {
         ordinary(f, NULL);
         ordinary(f, &given);
      }
      if (dma_buf)
         import(f, node);
      short_rows(f);
   }
   if (node >= 0)
      close(node);

   vkDestroyBuffer(dev, staging, NULL);
   vkFreeMemory(dev, staging_memory, NULL);
   vkDestroyCommandPool(dev, pool, NULL);
   vkDestroyDevice(dev, NULL);
   vkDestroyInstance(instance, NULL);
   printf("PASS\n");
   return 0;
}
