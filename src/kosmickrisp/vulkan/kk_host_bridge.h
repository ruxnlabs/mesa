/*
 * SPDX-License-Identifier: MIT
 *
 * Host-embedding bridge hooks exported by native macOS libvulkan_kosmickrisp.dylib
 * for in-process use inside guesthouse-pvg-host / libkosm_host.dylib.
 */

#ifndef KK_HOST_BRIDGE_H
#define KK_HOST_BRIDGE_H

#include <stdint.h>
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Inject a shared id<MTLDevice> before vkCreateInstance / vkEnumeratePhysicalDevices. */
void kk_host_set_mtl_device(void *mtl_device);

/* Return a +1 retained id<MTLTexture> for plane 0 of a VkImage, or NULL. */
void *kk_host_image_retain_mtl_texture(VkImage image);

/* Return a +1 retained id<MTLSharedEvent> backing a timeline/binary VkSemaphore, or NULL. */
void *kk_host_semaphore_retain_mtl_shared_event(VkSemaphore semaphore);

/* Configure a VkDeviceMemory allocation to use a caller-supplied deallocator when the
 * underlying no-copy MTLBuffer is released by Metal (pass before vkAllocateMemory on the
 * current thread; consumed and cleared by vkAllocateMemory). */
void kk_host_set_next_host_mem_dealloc(void (*dealloc)(void *user), void *user);

/* Configure explicit linear row pitch (bytesPerRow) for the next linear 2D VkImage created
 * on the current thread (consumed and cleared by vkCreateImage). 0 = default alignment. */
void kk_host_set_next_linear_image_pitch(uint32_t pitch_B);

#ifdef __cplusplus
}
#endif

#endif /* KK_HOST_BRIDGE_H */
