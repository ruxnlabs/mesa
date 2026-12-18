/*
 * SPDX-License-Identifier: MIT
 *
 * Host-embedding bridge hooks exported by native macOS libvulkan_kosmickrisp.dylib
 * for in-process use inside guesthouse-pvg-host / libkosm_host.dylib.
 */

#include "kk_host_bridge.h"

#include "kk_image.h"
#include "kk_sync.h"

#include "kosmickrisp/bridge/mtl_bridge.h"

#include "util/macros.h"
#include "vk_semaphore.h"

static _Thread_local void (*tls_host_mem_dealloc)(void *user) = NULL;
static _Thread_local void *tls_host_mem_dealloc_user = NULL;
static _Thread_local uint32_t tls_linear_image_pitch_B = 0;

void kk_host_take_next_host_mem_dealloc(void (**dealloc_out)(void *user),
                                        void **user_out);
uint32_t kk_host_take_next_linear_image_pitch(void);

void
kk_host_take_next_host_mem_dealloc(void (**dealloc_out)(void *user),
                                   void **user_out)
{
   *dealloc_out = tls_host_mem_dealloc;
   *user_out = tls_host_mem_dealloc_user;
   tls_host_mem_dealloc = NULL;
   tls_host_mem_dealloc_user = NULL;
}

uint32_t
kk_host_take_next_linear_image_pitch(void)
{
   uint32_t pitch = tls_linear_image_pitch_B;
   tls_linear_image_pitch_B = 0;
   return pitch;
}

PUBLIC void
kk_host_set_mtl_device(void *mtl_device)
{
#if KK_METAL
   mtl_device_set_override(mtl_device);
#else
   (void)mtl_device;
#endif
}

PUBLIC void *
kk_host_image_retain_mtl_texture(VkImage _image)
{
   VK_FROM_HANDLE(kk_image, img, _image);
   if (!img || !img->planes[0].mtl_handle)
      return NULL;

   return mtl_retain(img->planes[0].mtl_handle);
}

PUBLIC void *
kk_host_semaphore_retain_mtl_shared_event(VkSemaphore _semaphore)
{
   VK_FROM_HANDLE(vk_semaphore, sem, _semaphore);
   if (!sem)
      return NULL;

   return kk_sync_retain_mtl_shared_event(vk_semaphore_get_active_sync(sem));
}

PUBLIC void
kk_host_set_next_host_mem_dealloc(void (*dealloc)(void *user), void *user)
{
   tls_host_mem_dealloc = dealloc;
   tls_host_mem_dealloc_user = user;
}

PUBLIC void
kk_host_set_next_linear_image_pitch(uint32_t pitch_B)
{
   tls_linear_image_pitch_B = pitch_B;
}
