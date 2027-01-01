/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * libkosm_host: surfaces of the helper's own keeping (PROTOCOL.md section
 * 7, protocol 1.9). Until 1.9 a surface was the IOSurface that the mapper of
 * Apple's paravirtualized graphics device makes over the guest's pages. Here
 * the guest's kernel names the pages itself (K_SURFACE_NEW, a table of
 * pieces as a PAGES region has), the helper shows them as one range of its
 * own addresses (kosm_host_pieces.c), and every texture over the surface is
 * a linear texture over a buffer over that range: a SURFACE region's
 * (kosm_host_surface.m) and the display's at K_SHOW. No device is needed.
 *
 * A surface's range is held by the table, by each buffer made over it (a
 * region's, the display's) until Metal has let go of that buffer, and so by
 * every texture and every command buffer that uses one. K_SURFACE_FREE takes
 * the table's hold away; when the last hold goes the range is given back and
 * the free is answered (kosm_kernel_surfaces.free_done, in the records'
 * order, vector 2), so the guest reuses the pages only after the GPU can no
 * longer read or write them.
 *
 * Threads: K_SURFACE_NEW, K_SURFACE_FREE, a region's open and K_SHOW's check
 * on the ring thread; the display's texture from whoever shows the frames
 * (kosm_host_own_surface_texture()); a buffer's end on a thread of Metal's.
 * The table is under own_lock; a surface's way back to the host under a lock
 * of the process, as a buffer may end after kosm_host_stop().
 *
 * Trust: both records are the kernel's and are copies; every word is checked
 * before use, and the table of pieces by kh_pieces_map().
 */
#include "kosm_host_priv.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "kosm_host_surface.h"
#include "kosm_host_vdec.h"
#include "mtl_bridge.h"

struct kh_own {
   struct kh_own *next, **prev;       /* every surface not yet gone, the host's */
   struct kosm_host *host;            /* NULL once the host has stopped */
   uint32_t id;                       /* without the bit */
   uint32_t width, height, pitch, format;
   uint64_t size;
   uint8_t *ptr;                      /* the helper's range over the pieces */
   void *iosurface;                   /* retained IOSurfaceRef (+1) for zero-copy scanout */
   void *iosurface_base;              /* page-aligned IOSurfaceGetBaseAddress */
   uint64_t iosurface_alloc;          /* IOSurfaceGetAllocSize */
   bool iosurface_decided;            /* true once first GPU region chose backing */
   _Atomic uint32_t refs;
   uint64_t free_seq;                 /* 0 until K_SURFACE_FREE */
   /* the display's: made at the first K_SHOW, under own_lock */
   void *show_buffer;
   void *show_texture;
};

/* A surface's way back to its host, and the hosts' lists of surfaces. */
static pthread_mutex_t own_end_lock = PTHREAD_MUTEX_INITIALIZER;

/* free_seq is answered: free_done goes as far as the frees are done in a row. */
static void
own_answer(struct kosm_host *h, uint64_t free_seq)
{
   if (free_seq <= h->own_free_done || free_seq - h->own_free_done > KOSM_SURFACES_MOST)
      return;
   h->own_done[free_seq % KOSM_SURFACES_MOST] = 1;
   uint64_t upto = h->own_free_done;
   while (h->own_done[(upto + 1) % KOSM_SURFACES_MOST]) {
      upto++;
      h->own_done[upto % KOSM_SURFACES_MOST] = 0;
   }
   if (upto == h->own_free_done)
      return;
   h->own_free_done = upto;
   atomic_store_explicit((_Atomic uint64_t *)&h->ks->free_done, upto,
                         memory_order_release);
   kh_raise_irq(h);
}

/* A hold on the surface's range goes; with the last the range does. */
static void
own_unref(void *user)
{
   struct kh_own *s = user;
   if (atomic_fetch_sub(&s->refs, 1) != 1)
      return;
   if (s->iosurface) {
      kosm_host_surface_release_cf(s->iosurface);
      s->iosurface = NULL;
   }
   kh_pieces_unmap(s->ptr, s->size);
   pthread_mutex_lock(&own_end_lock);
   if (s->host) {
      *s->prev = s->next;
      if (s->next)
         s->next->prev = s->prev;
      if (s->free_seq)
         own_answer(s->host, s->free_seq);
   }
   pthread_mutex_unlock(&own_end_lock);
   free(s);
}

bool
kh_own_init(struct kosm_host *h, uint64_t kernel_block_size)
{
   const uint32_t ko = h->kb->kring_offset;
   /* the line the frees are answered in must lie before the kernel's ring */
   if (ko < KOSM_KERNEL_BLOCK_MOST || kernel_block_size < KOSM_KERNEL_BLOCK_MOST)
      return false;
   h->own = calloc(KOSM_SURFACES_MOST, sizeof(*h->own));
   h->own_done = calloc(KOSM_SURFACES_MOST, 1);
   if (!h->own || !h->own_done) {
      free(h->own);
      free(h->own_done);
      h->own = NULL;
      h->own_done = NULL;
      return false;
   }
   pthread_mutex_init(&h->own_lock, NULL);
   h->ks = (struct kosm_kernel_surfaces *)((uint8_t *)h->kb + KOSM_KERNEL_SURFACES_OFFSET);
   const char *zc_env = getenv("GUESTHOUSE_KOSM_ZERO_COPY_SCANOUT");
   const bool env_on = !zc_env || strcmp(zc_env, "0") != 0;
   h->own_zero_copy =
      env_on && ((h->cfg.owned_scanout_flags & KOSM_HOST_OWNED_SCANOUT_ZERO_COPY) != 0);
   return true;
}

/* Lets the display's hold on a surface go. Under own_lock. */
static void
own_drop_show(struct kh_own *s)
{
   if (s->show_texture)
      mtl_release(s->show_texture);
   if (s->show_buffer)
      mtl_release(s->show_buffer);
   s->show_texture = NULL;
   s->show_buffer = NULL;
}

void
kh_own_stop(struct kosm_host *h)
{
   if (!h->own)
      return;
   /* nobody is told any more: the kernel block may go */
   pthread_mutex_lock(&own_end_lock);
   for (struct kh_own *s = h->own_all; s; s = s->next)
      s->host = NULL;
   h->own_all = NULL;
   pthread_mutex_unlock(&own_end_lock);
   pthread_mutex_lock(&h->own_lock);
   for (uint32_t i = 1; i < KOSM_SURFACES_MOST; i++) {
      struct kh_own *s = h->own[i];
      if (!s)
         continue;
      h->own[i] = NULL;
      own_drop_show(s);
      own_unref(s);
   }
   pthread_mutex_unlock(&h->own_lock);
   pthread_mutex_destroy(&h->own_lock);
   free(h->own);
   free(h->own_done);
   h->own = NULL;
   h->own_done = NULL;
}

void
kh_own_new(struct kosm_host *h, const struct kosm_k_surface_new *rec)
{
   /* one copy of the record's words */
   const uint32_t id = rec->surface, width = rec->width, height = rec->height;
   const uint32_t pitch = rec->pitch, format = rec->format, size = rec->size;
   const uint32_t pieces = rec->pieces;
   const uint64_t table = kosm_u64_get(rec->table);
   char why[160] = "";

   if (!h->own)
      return;
   const bool fp16 = format == KH_SHOW_FP16;
   const uint32_t bpp = fp16 ? 8 : 4;
   const bool packed = (format == KH_SHOW_RGB10 || format == KH_SHOW_BGR10) &&
                       (h->dp->caps.features &
                        (KOSM_FEATURE_SURFACE_HDR10 | KOSM_FEATURE_SURFACE_HDR10_V2));
   const uint8_t bgra_align_log2 = h->dp->caps.linear_align_log2[packed ? format : KH_SHOW_BGRA8];
   const uint32_t bgra_align = bgra_align_log2 < 32 ? 1u << bgra_align_log2 : 0;
   const uint32_t align = fp16 ? h->own_fp16_align : bgra_align;
   if (!id || id >= KOSM_SURFACES_MOST || kh_vdec_is_surface(KOSM_SURFACE_OWN | id) ||
       !width || !height || width > 16384 ||
       height > 16384 || (format != KH_SHOW_BGRA8 && !fp16 && !packed) ||
       pitch / bpp < width || pitch > bpp * 16384 + 64 || !align || pitch % align ||
       !size || size % KOSM_HOST_PAGE || (uint64_t)pitch * height > size ||
       size > h->dp->caps.max_region_size) {
      kh_log(h, KOSM_HOST_LOG_WARN,
             "K_SURFACE_NEW %u: %ux%u pitch %u format %u in %u bytes is not taken",
             id, width, height, pitch, format, size);
      return;
   }
   pthread_mutex_lock(&h->own_lock);
   const bool live = h->own[id] != NULL;
   pthread_mutex_unlock(&h->own_lock);
   if (live) {
      kh_log(h, KOSM_HOST_LOG_WARN, "K_SURFACE_NEW %u: the id is in use", id);
      return;
   }
   struct kh_own *s = calloc(1, sizeof(*s));
   if (!s)
      return;
   s->ptr = kh_pieces_map(h, 0, 0, table, pieces, size, why, sizeof(why));
   if (!s->ptr) {
      kh_log(h, KOSM_HOST_LOG_WARN, "K_SURFACE_NEW %u: %s", id, why);
      free(s);
      return;
   }
   s->id = id;
   s->width = width;
   s->height = height;
   s->pitch = pitch;
   s->format = format;
   s->size = size;
   atomic_init(&s->refs, 1);
   pthread_mutex_lock(&own_end_lock);
   s->host = h;
   s->next = h->own_all;
   s->prev = &h->own_all;
   if (s->next)
      s->next->prev = &s->next;
   h->own_all = s;
   pthread_mutex_unlock(&own_end_lock);
   pthread_mutex_lock(&h->own_lock);
   h->own[id] = s;
   h->own_live++;
   h->own_made++;
   pthread_mutex_unlock(&h->own_lock);
}

void
kh_own_free(struct kosm_host *h, const struct kosm_k_surface_free *rec)
{
   const uint32_t id = rec->surface;
   const uint64_t free_seq = kosm_u64_get(rec->free_seq);

   if (!h->own)
      return;
   /* the kernel counts them one by one */
   if (free_seq != h->own_free_seq + 1) {
      kh_log(h, KOSM_HOST_LOG_WARN, "K_SURFACE_FREE %u: seq %llu after %llu", id,
             (unsigned long long)free_seq, (unsigned long long)h->own_free_seq);
      return;
   }
   h->own_free_seq = free_seq;
   struct kh_own *s = NULL;
   if (id && id < KOSM_SURFACES_MOST) {
      pthread_mutex_lock(&h->own_lock);
      s = h->own[id];
      h->own[id] = NULL;
      if (s) {
         h->own_live--;
         own_drop_show(s);
      }
      pthread_mutex_unlock(&h->own_lock);
   }
   if (__builtin_expect(kh_lens_config(h) != 0, 0) && id && id < KOSM_SURFACES_MOST)
      kh_lens_forget_surface(h, id | KOSM_SURFACE_OWN);
   /* whoever shows the frames lets go of the texture it was handed */
   if (s && h->cfg.display) {
      const struct kosm_host_display_event ev = {
         .kind = KOSM_HOST_DISPLAY_UNSHOW,
         .mapping_id = id | KOSM_SURFACE_OWN,
      };
      h->cfg.display(h->cfg.user, &ev);
   }
   if (!s) {
      /* never taken: nothing of it is held */
      pthread_mutex_lock(&own_end_lock);
      own_answer(h, free_seq);
      pthread_mutex_unlock(&own_end_lock);
      return;
   }
   pthread_mutex_lock(&own_end_lock);
   s->free_seq = free_seq;
   pthread_mutex_unlock(&own_end_lock);
   own_unref(s);
}

/* A buffer over the surface's range, which holds the range until Metal has
 * let go of the buffer. */
static void *
own_buffer(struct kosm_host *h, struct kh_own *s)
{
   atomic_fetch_add(&s->refs, 1);
   void *buffer = kh_x_buffer_over(h->device, s->ptr, s->size, own_unref, s);
   if (!buffer)
      own_unref(s);
   return buffer;
}

/* A buffer over the surface's helper-owned IOSurface base address, holding
 * the kh_own reference (and thus the IOSurface) until Metal releases it. */
static void *
own_iosurface_buffer(struct kosm_host *h, struct kh_own *s)
{
   atomic_fetch_add(&s->refs, 1);
   void *buffer = kh_x_buffer_over(h->device, s->iosurface_base,
                                   s->iosurface_alloc, own_unref, s);
   if (!buffer)
      own_unref(s);
   return buffer;
}

/* Under own_lock: whether (width, height) matches a scanout mode offered to
 * the guest or the last shown display size. Also allow 4-pixel-aligned widths
 * matching a mode whose odd/unaligned width was rounded up by the display
 * allocation path. */
static bool
own_width_matches(uint32_t mode_w, uint32_t width)
{
   return mode_w == width || ((mode_w + 3u) & ~3u) == width;
}

static bool
own_matches_scanout_mode(const struct kosm_host *h, uint32_t width,
                         uint32_t height)
{
   if (h->own_mode_count > 0) {
      for (uint32_t i = 0; i < h->own_mode_count; i++) {
         if (own_width_matches(h->own_mode_w[i], width) &&
             h->own_mode_h[i] == height)
            return true;
      }
      return false;
   }
   if (h->own_last_show_w && h->own_last_show_h)
      return own_width_matches(h->own_last_show_w, width) &&
             h->own_last_show_h == height;
   /* With a custom allocator installed and no modes yet, let the allocator
    * decide eligibility. */
   return h->own_surface_alloc != NULL && width >= 64 && height >= 64;
}

static bool
own_format_direct_compatible(const struct kosm_host *h, uint32_t format)
{
   if (format == KH_SHOW_BGRA8 || format == KH_SHOW_FP16)
      return true;
   if ((format == KH_SHOW_RGB10 || format == KH_SHOW_BGR10) &&
       (h->dp->caps.features &
        (KOSM_FEATURE_SURFACE_HDR10 | KOSM_FEATURE_SURFACE_HDR10_V2)))
      return true;
   return false;
}

void
kh_own_note_modes(struct kosm_host *h, const uint64_t *modes, uint32_t count)
{
   if (!h || !h->own)
      return;
   if (count > KOSM_MODES_MOST)
      count = KOSM_MODES_MOST;
   pthread_mutex_lock(&h->own_lock);
   h->own_mode_count = count;
   for (uint32_t i = 0; i < count; i++) {
      h->own_mode_w[i] = (uint32_t)(modes[i] & 0xffffu);
      h->own_mode_h[i] = (uint32_t)((modes[i] >> 16) & 0xffffu);
   }
   pthread_mutex_unlock(&h->own_lock);
}

void
kh_own_note_show_size(struct kosm_host *h, uint32_t width, uint32_t height)
{
   if (!h || !h->own || !width || !height)
      return;
   pthread_mutex_lock(&h->own_lock);
   h->own_last_show_w = width;
   h->own_last_show_h = height;
   pthread_mutex_unlock(&h->own_lock);
}

__attribute__((visibility("default"))) void
kosm_host_set_surface_allocator(struct kosm_host *h,
                                kosm_host_surface_alloc_fn alloc, void *user)
{
   if (!h || !h->own)
      return;
   const char *zc_env = getenv("GUESTHOUSE_KOSM_ZERO_COPY_SCANOUT");
   const bool env_on = !zc_env || strcmp(zc_env, "0") != 0;
   pthread_mutex_lock(&h->own_lock);
   h->own_surface_alloc = alloc;
   h->own_surface_alloc_user = user;
   if (alloc && env_on)
      h->own_zero_copy = true;
   pthread_mutex_unlock(&h->own_lock);
}

void *
kh_own_region_open(struct kosm_host *h, const struct kosm_k_region_new *rec,
                   void **iosurface_out, char *why, size_t why_len)
{
   const uint32_t id = rec->mapping_id & ~KOSM_SURFACE_OWN;
   void *buffer = NULL;
   if (iosurface_out)
      *iosurface_out = NULL;

   if (!h->own || !id || id >= KOSM_SURFACES_MOST) {
      snprintf(why, why_len, "surface %u of the helper's own: no such id", id);
      return NULL;
   }
   pthread_mutex_lock(&h->own_lock);
   struct kh_own *s = h->own[id];
   if (!s) {
      snprintf(why, why_len, "surface %u of the helper's own is not known", id);
      pthread_mutex_unlock(&h->own_lock);
      return NULL;
   }
   if (rec->width != s->width || rec->height != s->height ||
       rec->pitch != s->pitch || rec->format != s->format ||
       rec->size != s->size) {
      snprintf(why, why_len,
               "surface %u is %ux%u pitch %u format %u in %llu bytes, the region "
               "says %ux%u pitch %u format %u in %u",
               id, s->width, s->height, s->pitch, s->format,
               (unsigned long long)s->size, rec->width, rec->height, rec->pitch,
               rec->format, rec->size);
      pthread_mutex_unlock(&h->own_lock);
      return NULL;
   }
   if (!s->iosurface_decided) {
      s->iosurface_decided = true;
      if (h->own_zero_copy && !(rec->flags & KOSM_REGION_IMPORTED) &&
          own_format_direct_compatible(h, s->format) &&
          own_matches_scanout_mode(h, s->width, s->height)) {
         void *surf = NULL;
         if (h->own_surface_alloc) {
            surf = h->own_surface_alloc(h->own_surface_alloc_user, s->width,
                                        s->height, s->pitch, s->format,
                                        s->size);
         } else {
            surf = kosm_host_surface_alloc_iosurface(s->width, s->height,
                                                     s->pitch, s->format,
                                                     s->size);
         }
         void *base = NULL;
         uint64_t alloc = 0;
         if (surf &&
             kosm_host_surface_validate_iosurface(surf, s->width, s->height,
                                                  s->pitch, s->format, s->size,
                                                  &base, &alloc)) {
            s->iosurface = surf;
            s->iosurface_base = base;
            s->iosurface_alloc = alloc;
         } else if (surf) {
            kosm_host_surface_release_cf(surf);
         }
      }
   }
   if (s->iosurface) {
      buffer = own_iosurface_buffer(h, s);
      if (buffer && iosurface_out)
         *iosurface_out = kosm_host_surface_retain_cf(s->iosurface);
   } else {
      buffer = own_buffer(h, s);
   }
   if (!buffer)
      snprintf(why, why_len, "surface %u: Metal made no buffer over it", id);
   pthread_mutex_unlock(&h->own_lock);
   return buffer;
}

void *
kh_own_region_buffer(struct kosm_host *h, const struct kosm_k_region_new *rec,
                     char *why, size_t why_len)
{
   void *iosurf = NULL;
   void *buf = kh_own_region_open(h, rec, &iosurf, why, why_len);
   if (iosurf)
      kosm_host_surface_release_cf(iosurf);
   return buf;
}

bool
kh_own_shows(struct kosm_host *h, uint32_t mapping_id, uint32_t width,
             uint32_t height, uint32_t pitch, uint32_t format)
{
   if (kh_vdec_is_surface(mapping_id))
      return format == KH_SHOW_BGRA8 && kh_vdec_shows(mapping_id, width, height);
   const uint32_t id = mapping_id & ~KOSM_SURFACE_OWN;
   bool fits = false;

   if (!h->own || !id || id >= KOSM_SURFACES_MOST)
      return false;
   pthread_mutex_lock(&h->own_lock);
   const struct kh_own *s = h->own[id];
   fits = s && s->width == width && s->height == height && s->pitch == pitch &&
          s->format == format;
   pthread_mutex_unlock(&h->own_lock);
   return fits;
}

__attribute__((visibility("default"))) void *
kosm_host_own_surface_texture(struct kosm_host *h, uint32_t mapping_id,
                              uint32_t width, uint32_t height, uint32_t pitch)
{
   if (kh_vdec_is_surface(mapping_id)) {
      if (!kh_vdec_shows(mapping_id, width, height))
         return NULL;
      return kosm_host_vdec_plane_texture(h, mapping_id, KOSM_VDEC_PLANE_BGRA);
   }
   const uint32_t id = mapping_id & ~KOSM_SURFACE_OWN;
   void *texture = NULL;

   if (!h || !h->own || !(mapping_id & KOSM_SURFACE_OWN) || !id ||
       id >= KOSM_SURFACES_MOST)
      return NULL;
   pthread_mutex_lock(&h->own_lock);
   struct kh_own *s = h->own[id];
   if (s && s->width == width && s->height == height && s->pitch == pitch) {
      if (!s->show_texture) {
         if (s->iosurface) {
            s->show_texture = kosm_host_surface_read_iosurface_texture(
               h->device, s->iosurface, s->format, s->width, s->height);
         } else {
            s->show_buffer = own_buffer(h, s);
            if (s->show_buffer)
               s->show_texture = kosm_host_surface_read_texture(
                  s->show_buffer, s->format, s->width, s->height, s->pitch);
         }
         if (!s->show_texture)
            own_drop_show(s);
      }
      if (s->show_texture)
         texture = mtl_retain(s->show_texture);
   }
   pthread_mutex_unlock(&h->own_lock);
   return texture;
}

__attribute__((visibility("default"))) void *
kosm_host_own_surface_iosurface(struct kosm_host *h, uint32_t mapping_id,
                                uint32_t width, uint32_t height,
                                uint32_t pitch)
{
   if (kh_vdec_is_surface(mapping_id))
      return NULL;
   const uint32_t id = mapping_id & ~KOSM_SURFACE_OWN;
   void *iosurface = NULL;

   if (!h || !h->own || !(mapping_id & KOSM_SURFACE_OWN) || !id ||
       id >= KOSM_SURFACES_MOST)
      return NULL;
   pthread_mutex_lock(&h->own_lock);
   struct kh_own *s = h->own[id];
   if (s && s->iosurface && s->width == width && s->height == height &&
       s->pitch == pitch)
      iosurface = kosm_host_surface_retain_cf(s->iosurface);
   pthread_mutex_unlock(&h->own_lock);
   return iosurface;
}

__attribute__((visibility("default"))) void *
kosm_host_metal_device(struct kosm_host *h)
{
   return h ? h->device : NULL;
}

void
kh_own_counts(struct kosm_host *h, uint32_t *live, uint64_t *made,
              uint64_t *freed, uint64_t *answered)
{
   *live = 0;
   *made = *freed = *answered = 0;
   if (!h->own)
      return;
   pthread_mutex_lock(&h->own_lock);
   *live = h->own_live;
   *made = h->own_made;
   pthread_mutex_unlock(&h->own_lock);
   *freed = h->own_free_seq;
   pthread_mutex_lock(&own_end_lock);
   *answered = h->own_free_done;
   pthread_mutex_unlock(&own_end_lock);
}
