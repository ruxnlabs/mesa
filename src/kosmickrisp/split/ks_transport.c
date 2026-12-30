/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

#include "ks_private.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <time.h>
#include <unistd.h>

#include "drm-uapi/drm.h"

int
ks_drm_ioctl(int fd, unsigned long request, void *arg)
{
   int ret;
   do {
      ret = ioctl(fd, request, arg);
   } while (ret == -1 && (errno == EINTR || errno == EAGAIN));
   return ret == -1 ? -errno : 0;
}

static inline int
ks_ioctl(int fd, unsigned long request, void *arg)
{
   return ks_drm_ioctl(fd, request, arg);
}

uint64_t
ks_now_ns(void)
{
   struct timespec ts;
   clock_gettime(CLOCK_MONOTONIC, &ts);
   return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

void
ks_sleep_ns(int64_t ns)
{
   if (ns <= 0)
      return;
   struct timespec ts = {
      .tv_sec = ns / 1000000000ll,
      .tv_nsec = (long)(ns % 1000000000ll),
   };
   nanosleep(&ts, NULL);
}

static inline void
ks_cpu_relax(void)
{
#if defined(__aarch64__)
   __asm__ volatile("yield");
#elif defined(__x86_64__)
   __builtin_ia32_pause();
#endif
}

static int
ks_open_pvg_render_node(uint32_t *major_out, uint32_t *minor_out)
{
   for (int minor = 128; minor < 192; minor++) {
      char path[64];
      snprintf(path, sizeof(path), "/dev/dri/renderD%d", minor);
      int fd = open(path, O_RDWR | O_CLOEXEC);
      if (fd < 0)
         continue;

      char driver[16] = {0};
      struct drm_version ver = {
         .name = driver,
         .name_len = sizeof(driver) - 1,
      };
      if (ks_ioctl(fd, DRM_IOCTL_VERSION, &ver) == 0 &&
          strcmp(driver, "pvg") == 0) {
         struct stat st;
         if (fstat(fd, &st) == 0) {
            *major_out = major(st.st_rdev);
            *minor_out = minor(st.st_rdev);
         } else {
            *major_out = 226;
            *minor_out = (uint32_t)minor;
         }
         return fd;
      }
      close(fd);
   }
   return -1;
}

static int
ks_take_layout(struct ks_ctx *ctx)
{
   if (ctx->block_size < sizeof(struct kosm_ctx_header))
      return -EPROTO;

   struct kosm_ctx_header h;
   memcpy(&h, ctx->hdr, sizeof(h));
   if (!ks_layout_valid(&h, ctx->block_size))
      return -EPROTO;

   ctx->ring = ctx->block + h.ring_offset;
   ctx->ring_size = h.ring_size;
   ctx->compl = (struct kosm_completion *)(ctx->block + h.compl_offset);
   ctx->compl_count = h.compl_count;
   ctx->values = (struct kosm_value_slot *)(ctx->block + h.values_offset);
   ctx->values_count = h.values_count;
   ctx->events = (uint64_t *)(ctx->block + h.events_offset);
   ctx->events_count = h.events_count;
   ctx->regions = (struct kosm_region_slot *)(ctx->block + h.regions_offset);
   ctx->regions_count = h.regions_count;

   ctx->usable_event_slots = ctx->events_count - KOSM_GATE_SLOTS;
   return 0;
}

int
ks_region_alloc(struct ks_ctx *ctx, uint64_t size, uint32_t flags,
                uint32_t *region_out, uint32_t *serial_out,
                void **cpu_out, uint64_t *aligned_size_out)
{
   uint64_t aligned = align64(size ? size : KOSM_HOST_PAGE, KOSM_HOST_PAGE);
   struct drm_pvg_bypass_region r = {
      .size = aligned,
      .kind = KOSM_REGION_GUEST,
      .flags = flags,
   };
   int ret = ks_ioctl(ctx->drm_fd, DRM_IOCTL_PVG_BYPASS_REGION, &r);
   if (ret != 0)
      return ret;

   void *p = mmap(NULL, (size_t)aligned, PROT_READ | PROT_WRITE, MAP_SHARED,
                  ctx->drm_fd, (off_t)r.mmap_offset);
   if (p == MAP_FAILED) {
      ret = -errno;
      struct drm_pvg_bypass_region_free f = {
         .region = r.region,
         .serial = r.serial,
      };
      ks_ioctl(ctx->drm_fd, DRM_IOCTL_PVG_BYPASS_REGION_FREE, &f);
      return ret;
   }

   *region_out = r.region;
   *serial_out = r.serial;
   *cpu_out = p;
   if (aligned_size_out)
      *aligned_size_out = aligned;
   return 0;
}

void
ks_region_free(struct ks_ctx *ctx, uint32_t region, uint32_t serial,
               void *cpu, uint64_t size)
{
   uint64_t aligned = align64(size, KOSM_HOST_PAGE);
   if (cpu && aligned)
      munmap(cpu, (size_t)aligned);
   if (region && ctx->drm_fd >= 0) {
      struct drm_pvg_bypass_region_free f = {
         .region = region,
         .serial = serial,
      };
      ks_ioctl(ctx->drm_fd, DRM_IOCTL_PVG_BYPASS_REGION_FREE, &f);
   }
}

static struct ks_stream_slab *
ks_stream_slab_alloc_locked(struct ks_ctx *ctx, bool is_small)
{
   const uint32_t chunk_size = is_small ? KS_SMALL_CHUNK_SIZE : KS_CHUNK_SIZE;
   const uint32_t chunk_count = is_small ? KS_SMALL_SLAB_CHUNKS : KS_SLAB_CHUNKS;
   const uint32_t slab_bytes =
      is_small ? KS_SMALL_STREAM_SLAB_SIZE : KS_STREAM_SLAB_SIZE;
   const size_t struct_bytes =
      sizeof(struct ks_stream_slab) +
      (size_t)chunk_count * sizeof(struct ks_retired_chunk);

   struct ks_stream_slab *slab = calloc(1, struct_bytes);
   if (!slab)
      return NULL;

   void *cpu = NULL;
   uint64_t aligned = 0;
   int ret = ks_region_alloc(ctx, slab_bytes, KOSM_REGION_STREAMS,
                             &slab->region_id, &slab->serial, &cpu, &aligned);
   if (ret != 0) {
      free(slab);
      return NULL;
   }

   slab->cpu = cpu;
   slab->size = (uint32_t)aligned;
   slab->chunk_size = chunk_size;
   slab->chunk_count = chunk_count;
   slab->free_count = chunk_count;
   slab->mask_words = (chunk_count + 63u) / 64u;
   slab->is_small = is_small;
   for (uint32_t w = 0; w < slab->mask_words; w++) {
      uint32_t rem = chunk_count - w * 64u;
      slab->free_mask[w] = (rem >= 64u) ? ~0ull : ((1ull << rem) - 1ull);
   }
   for (uint32_t i = 0; i < chunk_count; i++)
      list_inithead(&slab->retired_nodes[i].link);
   if (is_small) {
      list_addtail(&slab->link, &ctx->small_stream_slabs);
      ctx->small_stream_slab_count++;
   } else {
      list_addtail(&slab->link, &ctx->stream_slabs);
      ctx->stream_slab_count++;
   }
   return slab;
}

static void
ks_reclaim_chunk_list_locked(struct list_head *retired_list, uint64_t consumed)
{
   list_for_each_entry_safe(struct ks_retired_chunk, rc, retired_list, link) {
      if (consumed >= rc->ring_pos) {
         struct ks_stream_slab *slab = rc->slab;
         uint32_t w = rc->idx >> 6;
         uint64_t bit = 1ull << (rc->idx & 63u);
         assert(rc->idx < slab->chunk_count && (slab->free_mask[w] & bit) == 0);
         slab->free_mask[w] |= bit;
         slab->free_count++;
         list_delinit(&rc->link);
      }
   }
}

static void
ks_reclaim_retired_locked(struct ks_ctx *ctx)
{
   if (list_is_empty(&ctx->retired_chunks) &&
       list_is_empty(&ctx->retired_small_chunks) &&
       list_is_empty(&ctx->retired_regions))
      return;
   uint64_t consumed = KS_LOAD_ACQ(&ctx->hdr->consumed);

   ks_reclaim_chunk_list_locked(&ctx->retired_chunks, consumed);
   ks_reclaim_chunk_list_locked(&ctx->retired_small_chunks, consumed);

   list_for_each_entry_safe(struct ks_retired_region, rr, &ctx->retired_regions, link) {
      if (consumed >= rr->ring_pos) {
         ks_region_free(ctx, rr->region_id, rr->serial, rr->cpu, rr->size);
         list_del(&rr->link);
         free(rr);
      }
   }
}

int
ks_ctx_open(struct ks_ctx *ctx)
{
   memset(ctx, 0, sizeof(*ctx));
   ctx->drm_fd = -1;

   int fd = ks_open_pvg_render_node(&ctx->render_major, &ctx->render_minor);
   if (fd < 0)
      return -ENODEV;
   ctx->drm_fd = fd;

   struct drm_pvg_bypass_open o = {
      .version = KOSM_VERSION,
      .flags = 0,
      .queues = 1,
      .ring_size = KS_RING_SIZE,
      .values_count = KS_VALUES_COUNT,
      .events_count = KS_EVENTS_COUNT,
      .compl_count = KS_COMPL_COUNT,
   };
   int ret = ks_ioctl(fd, DRM_IOCTL_PVG_BYPASS_OPEN, &o);
   if (ret != 0)
      goto fail_fd;

   if (o.device_size < sizeof(struct kosm_device_page) ||
       o.block_size < sizeof(struct kosm_ctx_header)) {
      ret = -EPROTO;
      goto fail_fd;
   }

   ctx->page_size = o.device_size;
   ctx->block_size = o.block_size;
   long ps = sysconf(_SC_PAGESIZE);
   ctx->doorbell_size = (ps > 0) ? (size_t)ps : 4096u;

   void *dp = mmap(NULL, ctx->page_size, PROT_READ, MAP_SHARED, fd,
                   (off_t)o.device_offset);
   void *block = mmap(NULL, ctx->block_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                      fd, (off_t)o.block_offset);
   void *bell = mmap(NULL, ctx->doorbell_size, PROT_WRITE, MAP_SHARED, fd,
                     (off_t)o.doorbell_offset);

   if (dp != MAP_FAILED)
      ctx->page = dp;
   if (block != MAP_FAILED) {
      ctx->block = block;
      ctx->hdr = (struct kosm_ctx_header *)block;
   }
   if (bell != MAP_FAILED)
      ctx->doorbell = bell;

   if (dp == MAP_FAILED || block == MAP_FAILED || bell == MAP_FAILED) {
      ret = -errno;
      goto fail_maps;
   }

   if (KS_LOAD_ACQ(&ctx->page->magic) != KOSM_MAGIC ||
       (ctx->page->version >> 16) != KOSM_VERSION_MAJOR ||
       KS_LOAD_ACQ(&ctx->page->helper_state) != KOSM_HELPER_READY) {
      ret = -EPROTO;
      goto fail_maps;
   }

   if ((ctx->page->caps.features & KOSM_FEATURE_VK_SPLIT) == 0) {
      ret = -ENODEV;
      goto fail_maps;
   }

   ret = ks_take_layout(ctx);
   if (ret != 0)
      goto fail_maps;

   mtx_init(&ctx->ring_lock, mtx_plain);
   mtx_init(&ctx->batch_lock, mtx_plain);
   mtx_init(&ctx->sync_lock, mtx_plain);
   mtx_init(&ctx->stream_lock, mtx_plain);
   mtx_init(&ctx->id_lock, mtx_plain);
   mtx_init(&ctx->event_lock, mtx_plain);
   mtx_init(&ctx->query_shadow_lock, mtx_plain);

   ctx->batch_len = 0;
   ctx->fence_info_unavail = 0;
   ctx->stream_slab_count = 0;
   ctx->small_stream_slab_count = 0;

   list_inithead(&ctx->stream_slabs);
   list_inithead(&ctx->retired_chunks);
   list_inithead(&ctx->small_stream_slabs);
   list_inithead(&ctx->retired_small_chunks);
   list_inithead(&ctx->retired_regions);

   ctx->next_sync_slot = 1;
   ctx->sync_serial = 1;
   ctx->next_id = 1;
   ctx->free_ids = UTIL_DYNARRAY_INIT;
   ctx->next_event_slot = 0;
   ctx->free_event_slots = UTIL_DYNARRAY_INIT;

   void *reply_cpu = NULL;
   uint64_t reply_aligned = 0;
   ret = ks_region_alloc(ctx, KS_REPLY_REGION_SIZE, 0,
                         &ctx->reply_region, &ctx->reply_serial,
                         &reply_cpu, &reply_aligned);
   if (ret != 0)
      goto fail_locks;

   ctx->reply_cpu = reply_cpu;
   ctx->reply_size = (uint32_t)reply_aligned;

   if (!ks_stream_slab_alloc_locked(ctx, true)) {
      ret = -ENOMEM;
      goto fail_reply;
   }

   ks_query_stats_init(ctx);
   return 0;

fail_reply:
   ks_region_free(ctx, ctx->reply_region, ctx->reply_serial,
                  ctx->reply_cpu, ctx->reply_size);
fail_locks:
   util_dynarray_fini(&ctx->free_ids);
   util_dynarray_fini(&ctx->free_event_slots);
   mtx_destroy(&ctx->query_shadow_lock);
   mtx_destroy(&ctx->event_lock);
   mtx_destroy(&ctx->id_lock);
   mtx_destroy(&ctx->stream_lock);
   mtx_destroy(&ctx->sync_lock);
   mtx_destroy(&ctx->batch_lock);
   mtx_destroy(&ctx->ring_lock);
fail_maps:
   if (ctx->doorbell)
      munmap((void *)ctx->doorbell, ctx->doorbell_size);
   if (ctx->block)
      munmap(ctx->block, ctx->block_size);
   if (ctx->page)
      munmap((void *)ctx->page, ctx->page_size);
fail_fd:
   close(ctx->drm_fd);
   ctx->drm_fd = -1;
   return ret;
}

void
ks_ctx_close(struct ks_ctx *ctx)
{
   if (ctx->drm_fd < 0)
      return;

   ks_ring_publish(ctx);
   if (ctx->head > 0 && ks_ctx_ok(ctx))
      ks_wait_consumed(ctx, ctx->head);

   ks_query_stats_finish(ctx);

   mtx_lock(&ctx->stream_lock);
   list_for_each_entry_safe(struct ks_retired_chunk, rc, &ctx->retired_chunks, link)
      list_delinit(&rc->link);
   list_for_each_entry_safe(struct ks_retired_chunk, rc, &ctx->retired_small_chunks, link)
      list_delinit(&rc->link);
   list_for_each_entry_safe(struct ks_retired_region, rr, &ctx->retired_regions, link) {
      ks_region_free(ctx, rr->region_id, rr->serial, rr->cpu, rr->size);
      list_del(&rr->link);
      free(rr);
   }
   list_for_each_entry_safe(struct ks_stream_slab, s, &ctx->stream_slabs, link) {
      ks_region_free(ctx, s->region_id, s->serial, s->cpu, s->size);
      list_del(&s->link);
      free(s);
   }
   list_for_each_entry_safe(struct ks_stream_slab, s, &ctx->small_stream_slabs, link) {
      ks_region_free(ctx, s->region_id, s->serial, s->cpu, s->size);
      list_del(&s->link);
      free(s);
   }
   ctx->stream_slab_count = 0;
   ctx->small_stream_slab_count = 0;
   mtx_unlock(&ctx->stream_lock);

   if (ctx->query_shadow_region) {
      if (ctx->query_shadow_ready) {
         util_vma_heap_finish(&ctx->query_shadow_vma);
         ctx->query_shadow_ready = false;
      }
      ks_region_free(ctx, ctx->query_shadow_region, ctx->query_shadow_serial,
                     ctx->query_shadow_cpu, ctx->query_shadow_size);
      ctx->query_shadow_region = 0;
      ctx->query_shadow_cpu = NULL;
   }

   if (ctx->reply_region) {
      ks_region_free(ctx, ctx->reply_region, ctx->reply_serial,
                     ctx->reply_cpu, ctx->reply_size);
      ctx->reply_region = 0;
      ctx->reply_cpu = NULL;
   }

   util_dynarray_fini(&ctx->free_ids);
   util_dynarray_fini(&ctx->free_event_slots);

   mtx_destroy(&ctx->query_shadow_lock);
   mtx_destroy(&ctx->event_lock);
   mtx_destroy(&ctx->id_lock);
   mtx_destroy(&ctx->stream_lock);
   mtx_destroy(&ctx->sync_lock);
   mtx_destroy(&ctx->batch_lock);
   mtx_destroy(&ctx->ring_lock);

   if (ctx->doorbell)
      munmap((void *)ctx->doorbell, ctx->doorbell_size);
   if (ctx->block)
      munmap(ctx->block, ctx->block_size);
   if (ctx->page)
      munmap((void *)ctx->page, ctx->page_size);

   close(ctx->drm_fd);
   ctx->drm_fd = -1;
}

bool
ks_ctx_ok(struct ks_ctx *ctx)
{
   bool ok = ks_helper_alive(ctx->page, ctx->hdr, KS_LOAD_ACQ(&ctx->lost));
   if (!ok && ctx->hdr && ctx->page &&
       !__atomic_exchange_n(&ctx->lost_logged, true, __ATOMIC_RELAXED)) {
      const struct kosm_ctx_header *h = ctx->hdr;
      fprintf(stderr,
              "kosm-split: context lost: local=%d magic=0x%x state=%u error=%u pos=%llu op=0x%02x detail=%u helper=%u\n",
              (int)KS_LOAD_ACQ(&ctx->lost), ctx->page->magic,
              h->state, h->error, (unsigned long long)h->error_pos,
              h->error_op, h->error_detail, ctx->page->helper_state);
   }
   return ok;
}

static void
ks_ring_publish_locked(struct ks_ctx *ctx, bool force_bell)
{
   uint64_t head = ctx->head;
   if (ctx->unpublished == 0 && head == ctx->published_head && !force_bell)
      return;
   ctx->unpublished = 0;
   ctx->published_head = head;
   KS_STORE_REL(&ctx->hdr->ring_head, head);
   KS_FULL_BARRIER();
   if (ks_should_ring_doorbell(ctx->page, ctx->hdr,
                               KS_LOAD_ACQ(&ctx->vk_split_active)) &&
       ctx->doorbell)
      *ctx->doorbell = 1u;
}

static void
ks_ring_publish_raw(struct ks_ctx *ctx)
{
   mtx_lock(&ctx->ring_lock);
   ks_ring_publish_locked(ctx, false);
   mtx_unlock(&ctx->ring_lock);
}

static uint64_t ks_ring_write_raw(struct ks_ctx *ctx, const void *rec,
                                  uint32_t bytes, bool publish);
static uint64_t ks_batch_flush_locked(struct ks_ctx *ctx, bool publish);

void
ks_ring_publish(struct ks_ctx *ctx)
{
   mtx_lock(&ctx->batch_lock);
   if (ctx->batch_len > 0)
      ks_batch_flush_locked(ctx, true);
   mtx_unlock(&ctx->batch_lock);
   ks_ring_publish_raw(ctx);
}

static bool
ks_wait_cond(struct ks_ctx *ctx, uint32_t what, uint32_t index, uint64_t value)
{
   const struct kosm_ctx_header *h = ctx->hdr;
   switch (what) {
   case KOSM_WAIT_QUEUE:
      return KS_LOAD_ACQ(&h->completed[index]) >= value;
   case KOSM_WAIT_EVENT:
      return KS_LOAD_ACQ(&ctx->events[index]) >= value;
   case KOSM_WAIT_COMPL:
      return KS_LOAD_ACQ(&h->compl_head) > value;
   case KOSM_WAIT_VALUE:
      return KS_LOAD_ACQ(&h->values_seq) > value;
   case KOSM_WAIT_CONSUMED:
      return KS_LOAD_ACQ(&h->consumed) >= value;
   default:
      return true;
   }
}

static int
ks_wait_slow(struct ks_ctx *ctx, uint32_t what, uint32_t index, uint64_t value,
             const struct kosm_value_slot *vs, uint32_t serial,
             int64_t timeout_ns, int64_t spin_budget, uint64_t now0,
             struct ks_wait_stats *stats)
{
   const uint64_t end = (timeout_ns < 0) ? UINT64_MAX : (now0 + (uint64_t)timeout_ns);
   const uint64_t spin_end = (spin_budget > 0) ? MIN2(end, now0 + (uint64_t)spin_budget) : now0;

   if (spin_budget > 0) {
      for (unsigned i = 0;; i++) {
         if (vs ? (KS_LOAD_ACQ(&vs->serial) == serial)
                : ks_wait_cond(ctx, what, index, value))
            return 0;
         if (!ks_ctx_ok(ctx))
            return -EIO;
         if ((i & 255u) == 255u && ks_now_ns() >= spin_end)
            break;
         ks_cpu_relax();
      }
   }

   for (;;) {
      if (vs ? (KS_LOAD_ACQ(&vs->serial) == serial)
             : ks_wait_cond(ctx, what, index, value))
         return 0;
      if (vs && ks_wait_cond(ctx, what, index, value))
         return 0;
      if (!ks_ctx_ok(ctx))
         return -EIO;

      uint64_t now = ks_now_ns();
      if (now >= end)
         return -ETIME;

      uint64_t slice = MIN2(end - now, 100000000ull);
      struct drm_pvg_bypass_wait w = {
         .what = what,
         .index = index,
         .value = value,
         .timeout_ns = (int64_t)slice,
      };
      const uint64_t before = stats ? ks_now_ns() : 0;
      int ret = ks_ioctl(ctx->drm_fd, DRM_IOCTL_PVG_BYPASS_WAIT, &w);
      if (stats) {
         stats->ioctls++;
         stats->ioctl_ns += ks_now_ns() - before;
      }
      if (ret == -EIO || ret == -ENODEV) {
         ks_ctx_ok(ctx);
         return -EIO;
      } else if (ret == -EINVAL) {
         ks_sleep_ns(20000);
      }
   }
}

static void
ks_load_spin_budgets(int64_t *spin_out, int64_t *value_spin_out)
{
   static int64_t spin_ns = -1;
   static int64_t value_spin_ns = -1;
   int64_t sn = __atomic_load_n(&spin_ns, __ATOMIC_RELAXED);
   int64_t vn = __atomic_load_n(&value_spin_ns, __ATOMIC_RELAXED);
   if (unlikely(sn < 0 || vn < 0)) {
      const char *e = getenv("KOSM_WAIT_SPIN_US");
      const char *v = getenv("KOSM_VALUE_SPIN_US");
      vn = (v ? atoll(v) : 25) * 1000ll;
      sn = (e ? atoll(e) : 0) * 1000ll;
      if (vn < 0)
         vn = 0;
      if (sn < 0)
         sn = 0;
      __atomic_store_n(&value_spin_ns, vn, __ATOMIC_RELAXED);
      __atomic_store_n(&spin_ns, sn, __ATOMIC_RELAXED);
   }
   *spin_out = sn;
   *value_spin_out = vn;
}

static int
ks_wait_internal(struct ks_ctx *ctx, uint32_t what, uint32_t index,
                 uint64_t value, int64_t timeout_ns, bool flush_batch,
                 bool publish, const struct kosm_value_slot *vs,
                 uint32_t serial, struct ks_wait_stats *stats)
{
   if (publish) {
      if (flush_batch)
         ks_ring_publish(ctx);
      else
         ks_ring_publish_raw(ctx);
   }

   int64_t spin_ns = 0, value_spin_ns = 0;
   ks_load_spin_budgets(&spin_ns, &value_spin_ns);

   if (vs ? (KS_LOAD_ACQ(&vs->serial) == serial)
          : ks_wait_cond(ctx, what, index, value))
      return 0;
   if (!ks_ctx_ok(ctx))
      return -EIO;
   if (timeout_ns == 0)
      return -ETIME;

   const uint64_t now0 = ks_now_ns();
   const int64_t spin_budget = (what == KOSM_WAIT_VALUE) ? value_spin_ns : spin_ns;
   int ret = ks_wait_slow(ctx, what, index, value, vs, serial,
                          timeout_ns, spin_budget, now0, stats);
   if (stats) {
      stats->waits++;
      stats->wait_ns += ks_now_ns() - now0;
   }
   return ret;
}

int
ks_wait_timed(struct ks_ctx *ctx, uint32_t what, uint32_t index, uint64_t value,
              int64_t timeout_ns, struct ks_wait_stats *stats)
{
   return ks_wait_internal(ctx, what, index, value, timeout_ns, true, true,
                           NULL, 0u, stats);
}

int
ks_wait(struct ks_ctx *ctx, uint32_t what, uint32_t index, uint64_t value,
        int64_t timeout_ns)
{
   return ks_wait_timed(ctx, what, index, value, timeout_ns, NULL);
}

int
ks_wait_nopub(struct ks_ctx *ctx, uint32_t what, uint32_t index, uint64_t value,
              int64_t timeout_ns)
{
   return ks_wait_internal(ctx, what, index, value, timeout_ns, false, false,
                           NULL, 0u, NULL);
}

static void
ks_wait_consumed_raw(struct ks_ctx *ctx, uint64_t ring_pos)
{
   if (ring_pos == 0)
      return;
   if (KS_LOAD_ACQ(&ctx->hdr->consumed) >= ring_pos)
      return;
   ks_wait_internal(ctx, KOSM_WAIT_CONSUMED, 0, ring_pos, 5000000000ll,
                    false, true, NULL, 0u, NULL);
}

void
ks_wait_consumed(struct ks_ctx *ctx, uint64_t ring_pos)
{
   if (ring_pos == 0)
      return;
   if (KS_LOAD_ACQ(&ctx->hdr->consumed) >= ring_pos)
      return;
   ks_wait_internal(ctx, KOSM_WAIT_CONSUMED, 0, ring_pos, 5000000000ll,
                    true, true, NULL, 0u, NULL);
}

static uint64_t
ks_ring_write_raw(struct ks_ctx *ctx, const void *rec, uint32_t bytes, bool publish)
{
   assert((bytes & 3u) == 0 && bytes > 0 && bytes <= KS_MAX_RING_RECORD_BYTES);

   mtx_lock(&ctx->ring_lock);
   const uint32_t size = ctx->ring_size;
   const uint32_t mask = size - 1u;
   for (;;) {
      if (KS_LOAD_ACQ(&ctx->lost)) {
         uint64_t pos = ctx->head;
         mtx_unlock(&ctx->ring_lock);
         return pos;
      }
      uint64_t head = ctx->head;
      uint32_t pad = 0;
      uint32_t need = ks_ring_need(head, size, bytes, &pad);
      if (!ks_ring_has_room(head, ctx->cached_tail, size, need)) {
         uint64_t fresh_tail = KS_LOAD_ACQ(&ctx->hdr->ring_tail);
         if (fresh_tail > head) {
            KS_STORE_REL(&ctx->lost, true);
            mtx_unlock(&ctx->ring_lock);
            return head;
         }
         ctx->cached_tail = fresh_tail;
      }
      if (ks_ring_has_room(head, ctx->cached_tail, size, need)) {
         uint32_t at = (uint32_t)(head & mask);
         if (pad) {
            uint32_t pad_hdr = KOSM_HDR(KOSM_OP_PAD, 0, 0);
            memcpy(ctx->ring + at, &pad_hdr, 4);
            if (pad > 4u)
               memset(ctx->ring + at + 4u, 0, pad - 4u);
            head += pad;
            at = 0;
         }
         memcpy(ctx->ring + at, rec, bytes);
         head += bytes;
         KS_STORE_REL(&ctx->head, head);
         if (++ctx->unpublished >= 64u || publish ||
             ks_ring_should_auto_flush(head, ctx->published_head, size))
            ks_ring_publish_locked(ctx, false);
         mtx_unlock(&ctx->ring_lock);
         return head;
      }

      /* Ring is full: publish queued records (re-ringing doorbell if needed)
       * and drop ring_lock before spinning/waiting for room. */
      ks_ring_publish_locked(ctx, true);
      uint64_t wait_pos = ks_ring_wait_target(head, size, need);
      mtx_unlock(&ctx->ring_lock);

      uint64_t observed_tail = 0;
      bool got_room = false;
      for (unsigned i = 0; i < KS_ROOM_SPIN_ITERS; i++) {
         observed_tail = KS_LOAD_ACQ(&ctx->hdr->ring_tail);
         if (observed_tail > head) {
            mtx_lock(&ctx->ring_lock);
            KS_STORE_REL(&ctx->lost, true);
            mtx_unlock(&ctx->ring_lock);
            return head;
         }
         if (observed_tail <= head && observed_tail >= wait_pos) {
            got_room = true;
            break;
         }
         if (!ks_ctx_ok(ctx)) {
            mtx_lock(&ctx->ring_lock);
            KS_STORE_REL(&ctx->lost, true);
            uint64_t pos = ctx->head;
            mtx_unlock(&ctx->ring_lock);
            return pos;
         }
         ks_cpu_relax();
      }
      if (!got_room) {
         int ret = ks_wait_internal(ctx, KOSM_WAIT_CONSUMED, 0, wait_pos,
                                    1000000000ll, false, false, NULL, 0u, NULL);
         if (ret == -EIO) {
            mtx_lock(&ctx->ring_lock);
            KS_STORE_REL(&ctx->lost, true);
            uint64_t pos = ctx->head;
            mtx_unlock(&ctx->ring_lock);
            return pos;
         }
         observed_tail = KS_LOAD_ACQ(&ctx->hdr->ring_tail);
         if (observed_tail > head) {
            mtx_lock(&ctx->ring_lock);
            KS_STORE_REL(&ctx->lost, true);
            mtx_unlock(&ctx->ring_lock);
            return head;
         }
      }
      mtx_lock(&ctx->ring_lock);
      if (observed_tail > ctx->head) {
         KS_STORE_REL(&ctx->lost, true);
         uint64_t pos = ctx->head;
         mtx_unlock(&ctx->ring_lock);
         return pos;
      }
      if (observed_tail > ctx->cached_tail)
         ctx->cached_tail = observed_tail;
   }
}

uint64_t
ks_ring_write(struct ks_ctx *ctx, const void *rec, uint32_t bytes, bool publish)
{
   mtx_lock(&ctx->batch_lock);
   if (ctx->batch_len > 0)
      ks_batch_flush_locked(ctx, false);
   uint64_t pos = ks_ring_write_raw(ctx, rec, bytes, publish);
   mtx_unlock(&ctx->batch_lock);
   return pos;
}

static int
ks_wait_value_slot(struct ks_ctx *ctx, uint32_t slot_idx, uint32_t serial,
                   uint64_t *value_out, uint32_t *status_out,
                   struct ks_wait_stats *stats)
{
   struct kosm_value_slot *slot = &ctx->values[slot_idx];
   if (KS_LOAD_ACQ(&slot->serial) == serial) {
      if (value_out)
         *value_out = slot->value;
      if (status_out)
         *status_out = slot->status;
      return 0;
   }
   for (;;) {
      /* Sample values_seq strictly BEFORE re-checking slot->serial to avoid lost wakeups. */
      uint64_t seq = KS_LOAD_ACQ(&ctx->hdr->values_seq);
      if (KS_LOAD_ACQ(&slot->serial) == serial) {
         if (value_out)
            *value_out = slot->value;
         if (status_out)
            *status_out = slot->status;
         return 0;
      }
      if (!ks_ctx_ok(ctx))
         return -EIO;
      /* Caller already flushed batch and published the ring with publish=true. */
      int ret = ks_wait_internal(ctx, KOSM_WAIT_VALUE, 0, seq, 5000000000ll,
                                 false, false, slot, serial, stats);
      if (ret == -EIO)
         return -EIO;
   }
}

static void
ks_next_sync_locked(struct ks_ctx *ctx, uint32_t *slot_out, uint32_t *serial_out)
{
   uint32_t slot = ctx->next_sync_slot++;
   if (ctx->next_sync_slot >= ctx->values_count)
      ctx->next_sync_slot = 1;
   uint32_t serial = ++ctx->sync_serial;
   if (serial == 0)
      serial = ++ctx->sync_serial;
   *slot_out = slot;
   *serial_out = serial;
}

VkResult
ks_send_init(struct ks_ctx *ctx, void **reply_copy_out, uint32_t *reply_bytes_out)
{
   if (!ks_ctx_ok(ctx))
      return VK_ERROR_INITIALIZATION_FAILED;

   mtx_lock(&ctx->sync_lock);

   uint32_t slot, serial;
   ks_next_sync_locked(ctx, &slot, &serial);

   struct kosm_vk_init rec = {
      .hdr = KOSM_HDR(KOSM_OP_VK_INIT, KOSM_WORDS(struct kosm_vk_init), 0),
      .vk_proto_version = KVK_PROTOCOL_VERSION,
      .flags = 0,
      .sync_slot = slot,
      .sync_serial = serial,
      .reply_region = ctx->reply_region,
      .reply_offset = 0,
      .reply_capacity = ctx->reply_size,
   };

   ks_ring_write(ctx, &rec, sizeof(rec), true);

   uint64_t written = 0;
   uint32_t status = 0;
   int ret = ks_wait_value_slot(ctx, slot, serial, &written, &status, NULL);
   if (ret != 0) {
      mtx_unlock(&ctx->sync_lock);
      return VK_ERROR_INITIALIZATION_FAILED;
   }

   if (written < sizeof(struct kvk_init_reply) || written > ctx->reply_size) {
      mtx_unlock(&ctx->sync_lock);
      return VK_ERROR_INITIALIZATION_FAILED;
   }

   struct kvk_reply_hdr rh;
   memcpy(&rh, ctx->reply_cpu, sizeof(rh));
   if (rh.vk_result != VK_SUCCESS) {
      mtx_unlock(&ctx->sync_lock);
      return (VkResult)rh.vk_result;
   }

   void *copy = malloc((size_t)written);
   if (!copy) {
      mtx_unlock(&ctx->sync_lock);
      return VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   memcpy(copy, ctx->reply_cpu, (size_t)written);
   KS_STORE_REL(&ctx->vk_split_active, true);
   mtx_unlock(&ctx->sync_lock);

   *reply_copy_out = copy;
   *reply_bytes_out = (uint32_t)written;
   return VK_SUCCESS;
}

static int
ks_chunk_alloc_pool(struct ks_ctx *ctx, bool is_small, struct ks_chunk_ref *out)
{
   struct list_head *slab_list =
      is_small ? &ctx->small_stream_slabs : &ctx->stream_slabs;
   struct list_head *retired_list =
      is_small ? &ctx->retired_small_chunks : &ctx->retired_chunks;
   uint32_t *slab_count =
      is_small ? &ctx->small_stream_slab_count : &ctx->stream_slab_count;
   const uint32_t soft_cap =
      is_small ? KS_MAX_SMALL_STREAM_SLABS_SOFT : KS_MAX_STREAM_SLABS_SOFT;

   mtx_lock(&ctx->stream_lock);
   ks_reclaim_retired_locked(ctx);

   struct ks_stream_slab *found = NULL;
   list_for_each_entry(struct ks_stream_slab, s, slab_list, link) {
      if (s->free_count != 0) {
         found = s;
         break;
      }
   }

   if (!found && !list_is_empty(retired_list) && *slab_count >= soft_cap) {
      uint64_t wait_pos = UINT64_MAX;
      list_for_each_entry(struct ks_retired_chunk, rc, retired_list, link) {
         if (rc->ring_pos < wait_pos)
            wait_pos = rc->ring_pos;
      }
      mtx_unlock(&ctx->stream_lock);
      if (wait_pos != UINT64_MAX)
         ks_wait_consumed_raw(ctx, wait_pos);
      mtx_lock(&ctx->stream_lock);
      ks_reclaim_retired_locked(ctx);
      list_for_each_entry(struct ks_stream_slab, s, slab_list, link) {
         if (s->free_count != 0) {
            found = s;
            break;
         }
      }
   }

   if (!found) {
      found = ks_stream_slab_alloc_locked(ctx, is_small);
      if (!found) {
         mtx_unlock(&ctx->stream_lock);
         return -ENOMEM;
      }
   }

   uint32_t idx = UINT32_MAX;
   for (uint32_t w = 0; w < found->mask_words; w++) {
      if (found->free_mask[w] != 0) {
         unsigned b = (unsigned)__builtin_ctzll(found->free_mask[w]);
         found->free_mask[w] &= ~(1ull << b);
         found->free_count--;
         idx = (w << 6) | b;
         break;
      }
   }
   assert(idx < found->chunk_count);
   mtx_unlock(&ctx->stream_lock);

   out->slab = found;
   out->idx = idx;
   out->region_id = found->region_id;
   out->offset = idx * found->chunk_size;
   out->size = found->chunk_size;
   out->cpu = found->cpu + out->offset;
   return 0;
}

int
ks_chunk_alloc(struct ks_ctx *ctx, struct ks_chunk_ref *out)
{
   return ks_chunk_alloc_pool(ctx, false, out);
}

int
ks_chunk_alloc_small(struct ks_ctx *ctx, struct ks_chunk_ref *out)
{
   return ks_chunk_alloc_pool(ctx, true, out);
}

void
ks_chunk_free(struct ks_ctx *ctx, const struct ks_chunk_ref *ref,
              uint64_t wait_ring_pos)
{
   if (!ref || !ref->slab || ref->idx >= ref->slab->chunk_count)
      return;

   struct ks_stream_slab *slab = ref->slab;
   uint32_t w = ref->idx >> 6;
   uint64_t bit = 1ull << (ref->idx & 63u);

   mtx_lock(&ctx->stream_lock);
   assert((slab->free_mask[w] & bit) == 0 &&
          list_is_empty(&slab->retired_nodes[ref->idx].link));
   if (wait_ring_pos == 0 || KS_LOAD_ACQ(&ctx->hdr->consumed) >= wait_ring_pos) {
      slab->free_mask[w] |= bit;
      slab->free_count++;
   } else {
      struct ks_retired_chunk *rc = &slab->retired_nodes[ref->idx];
      rc->slab = slab;
      rc->idx = ref->idx;
      rc->ring_pos = wait_ring_pos;
      list_addtail(&rc->link,
                   slab->is_small ? &ctx->retired_small_chunks : &ctx->retired_chunks);
   }
   mtx_unlock(&ctx->stream_lock);
}

static void
ks_retire_region(struct ks_ctx *ctx, uint32_t region_id, uint32_t serial,
                 void *cpu, uint64_t size, uint64_t ring_pos)
{
   mtx_lock(&ctx->stream_lock);
   if (ring_pos == 0 || KS_LOAD_ACQ(&ctx->hdr->consumed) >= ring_pos) {
      ks_region_free(ctx, region_id, serial, cpu, size);
   } else {
      struct ks_retired_region *rr = malloc(sizeof(*rr));
      if (rr) {
         rr->region_id = region_id;
         rr->serial = serial;
         rr->cpu = cpu;
         rr->size = size;
         rr->ring_pos = ring_pos;
         list_addtail(&rr->link, &ctx->retired_regions);
      } else {
         mtx_unlock(&ctx->stream_lock);
         ks_wait_consumed_raw(ctx, ring_pos);
         ks_region_free(ctx, region_id, serial, cpu, size);
         return;
      }
   }
   mtx_unlock(&ctx->stream_lock);
}

static uint64_t
ks_emit_async_raw_locked(struct ks_ctx *ctx, const void *payload,
                         uint32_t bytes, bool publish)
{
   if (bytes <= KS_MAX_INLINE_CALL_BYTES) {
      uint32_t total = (uint32_t)sizeof(struct kosm_vk_call) + bytes;
      uint8_t buf[KS_MAX_RING_RECORD_BYTES];
      struct kosm_vk_call hdr = {
         .hdr = KOSM_HDR(KOSM_OP_VK_CALL, total / 4u, 0),
         .sync_slot = KVK_SYNC_NONE,
         .sync_serial = 0,
         .reply_offset = 0,
         .reply_capacity = 0,
      };
      memcpy(buf, &hdr, sizeof(hdr));
      memcpy(buf + sizeof(hdr), payload, bytes);
      return ks_ring_write_raw(ctx, buf, total, publish);
   }

   if (bytes <= KS_CHUNK_SIZE) {
      struct ks_chunk_ref chunk;
      if (ks_chunk_alloc(ctx, &chunk) != 0) {
         if (!__atomic_exchange_n(&ctx->lost_logged, true, __ATOMIC_RELAXED)) {
            fprintf(stderr, "kosm-split: ks_chunk_alloc failed for %u B async op; marking context lost\n",
                    bytes);
         }
         KS_STORE_REL(&ctx->lost, true);
         return KS_LOAD_ACQ(&ctx->head);
      }
      memcpy(chunk.cpu, payload, bytes);

      struct kosm_vk_blob blob = {
         .hdr = KOSM_HDR(KOSM_OP_VK_BLOB, KOSM_WORDS(struct kosm_vk_blob), 0),
         .data = { .region = chunk.region_id, .offset = chunk.offset },
         .data_bytes = bytes,
         .sync_slot = KVK_SYNC_NONE,
         .sync_serial = 0,
         .reply_offset = 0,
         .reply_capacity = 0,
      };
      uint64_t pos = ks_ring_write_raw(ctx, &blob, sizeof(blob), publish);
      ks_chunk_free(ctx, &chunk, pos);
      return pos;
   }

   uint32_t region_id = 0, serial = 0;
   void *cpu = NULL;
   uint64_t aligned = 0;
   if (ks_region_alloc(ctx, bytes, 0, &region_id, &serial, &cpu, &aligned) != 0) {
      if (!__atomic_exchange_n(&ctx->lost_logged, true, __ATOMIC_RELAXED)) {
         fprintf(stderr, "kosm-split: ks_region_alloc failed for %u B async op; marking context lost\n",
                 bytes);
      }
      KS_STORE_REL(&ctx->lost, true);
      return KS_LOAD_ACQ(&ctx->head);
   }
   memcpy(cpu, payload, bytes);

   struct kosm_vk_blob blob = {
      .hdr = KOSM_HDR(KOSM_OP_VK_BLOB, KOSM_WORDS(struct kosm_vk_blob), 0),
      .data = { .region = region_id, .offset = 0 },
      .data_bytes = bytes,
      .sync_slot = KVK_SYNC_NONE,
      .sync_serial = 0,
      .reply_offset = 0,
      .reply_capacity = 0,
   };
   uint64_t pos = ks_ring_write_raw(ctx, &blob, sizeof(blob), publish);
   ks_retire_region(ctx, region_id, serial, cpu, aligned, pos);
   return pos;
}

static uint64_t
ks_batch_flush_locked(struct ks_ctx *ctx, bool publish)
{
   if (ctx->batch_len == 0)
      return ctx->head;

   uint32_t len = ctx->batch_len;
   ctx->batch_len = 0;
   return ks_emit_async_raw_locked(ctx, ctx->batch_buf, len, publish);
}

uint64_t
ks_call_async(struct ks_ctx *ctx, const void *payload, uint32_t bytes,
              bool publish)
{
   assert((bytes & 3u) == 0 && bytes > 0);

   mtx_lock(&ctx->batch_lock);

   if (bytes <= KS_BATCH_CAP) {
      if (ctx->batch_len + bytes > KS_BATCH_CAP)
         ks_batch_flush_locked(ctx, false);

      memcpy(ctx->batch_buf + ctx->batch_len, payload, bytes);
      ctx->batch_len += bytes;

      uint64_t pos = ctx->head;
      if (publish || ctx->batch_len >= KS_BATCH_FLUSH_THRESHOLD)
         pos = ks_batch_flush_locked(ctx, publish);

      mtx_unlock(&ctx->batch_lock);
      return pos;
   }

   if (ctx->batch_len > 0)
      ks_batch_flush_locked(ctx, false);

   uint64_t pos = ks_emit_async_raw_locked(ctx, payload, bytes, true);
   mtx_unlock(&ctx->batch_lock);
   return pos;
}

VkResult
ks_call_sync(struct ks_ctx *ctx, const void *payload, uint32_t bytes,
             void *reply_out, uint32_t reply_cap, uint32_t *reply_bytes_out)
{
   return ks_call_sync_timed(ctx, payload, bytes, reply_out, reply_cap,
                             reply_bytes_out, NULL);
}

VkResult
ks_call_sync_timed(struct ks_ctx *ctx, const void *payload, uint32_t bytes,
                   void *reply_out, uint32_t reply_cap, uint32_t *reply_bytes_out,
                   struct ks_wait_stats *reply_wait)
{
   assert((bytes & 3u) == 0 && bytes > 0);
   if (!ks_ctx_ok(ctx))
      return VK_ERROR_DEVICE_LOST;

   mtx_lock(&ctx->sync_lock);

   uint32_t slot, serial;
   ks_next_sync_locked(ctx, &slot, &serial);

   uint32_t cap = MIN2(ctx->reply_size,
                       reply_cap ? MAX2(reply_cap, (uint32_t)sizeof(struct kvk_reply_hdr))
                                 : (uint32_t)sizeof(struct kvk_reply_hdr));

   struct ks_chunk_ref chunk = {0};
   bool used_chunk = false;
   uint32_t temp_region = 0, temp_serial = 0;
   void *temp_cpu = NULL;
   uint64_t temp_size = 0;

   if (bytes <= KS_MAX_INLINE_CALL_BYTES) {
      uint32_t total = (uint32_t)sizeof(struct kosm_vk_call) + bytes;
      uint8_t buf[KS_MAX_RING_RECORD_BYTES];
      struct kosm_vk_call hdr = {
         .hdr = KOSM_HDR(KOSM_OP_VK_CALL, total / 4u, KVK_CALL_FLAG_SYNC),
         .sync_slot = slot,
         .sync_serial = serial,
         .reply_offset = 0,
         .reply_capacity = cap,
      };
      memcpy(buf, &hdr, sizeof(hdr));
      memcpy(buf + sizeof(hdr), payload, bytes);
      ks_ring_write(ctx, buf, total, true);
   } else if (bytes <= KS_CHUNK_SIZE) {
      if (ks_chunk_alloc(ctx, &chunk) != 0) {
         mtx_unlock(&ctx->sync_lock);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
      used_chunk = true;
      memcpy(chunk.cpu, payload, bytes);

      struct kosm_vk_blob blob = {
         .hdr = KOSM_HDR(KOSM_OP_VK_BLOB, KOSM_WORDS(struct kosm_vk_blob),
                         KVK_CALL_FLAG_SYNC),
         .data = { .region = chunk.region_id, .offset = chunk.offset },
         .data_bytes = bytes,
         .sync_slot = slot,
         .sync_serial = serial,
         .reply_offset = 0,
         .reply_capacity = cap,
      };
      ks_ring_write(ctx, &blob, sizeof(blob), true);
   } else {
      if (ks_region_alloc(ctx, bytes, 0, &temp_region, &temp_serial,
                          &temp_cpu, &temp_size) != 0) {
         mtx_unlock(&ctx->sync_lock);
         return VK_ERROR_OUT_OF_HOST_MEMORY;
      }
      memcpy(temp_cpu, payload, bytes);

      struct kosm_vk_blob blob = {
         .hdr = KOSM_HDR(KOSM_OP_VK_BLOB, KOSM_WORDS(struct kosm_vk_blob),
                         KVK_CALL_FLAG_SYNC),
         .data = { .region = temp_region, .offset = 0 },
         .data_bytes = bytes,
         .sync_slot = slot,
         .sync_serial = serial,
         .reply_offset = 0,
         .reply_capacity = cap,
      };
      ks_ring_write(ctx, &blob, sizeof(blob), true);
   }

   uint64_t written = 0;
   uint32_t status = 0;
   int ret = ks_wait_value_slot(ctx, slot, serial, &written, &status, reply_wait);

   if (used_chunk)
      ks_chunk_free(ctx, &chunk, 0);
   if (temp_region)
      ks_region_free(ctx, temp_region, temp_serial, temp_cpu, temp_size);

   if (ret != 0) {
      mtx_unlock(&ctx->sync_lock);
      return VK_ERROR_DEVICE_LOST;
   }

   VkResult result = VK_SUCCESS;
   if (written >= sizeof(struct kvk_reply_hdr) && written <= ctx->reply_size) {
      struct kvk_reply_hdr rh;
      memcpy(&rh, ctx->reply_cpu, sizeof(rh));
      result = (VkResult)rh.vk_result;
      if (reply_out && reply_cap > 0) {
         uint32_t copy_n = MIN2((uint32_t)written, reply_cap);
         memcpy(reply_out, ctx->reply_cpu, copy_n);
      }
      if (reply_bytes_out)
         *reply_bytes_out = (uint32_t)written;
   } else if (status != 0) {
      result = (VkResult)(int32_t)status;
   }

   mtx_unlock(&ctx->sync_lock);
   return result;
}

uint64_t
ks_send_destroy(struct ks_ctx *ctx, uint32_t op, uint32_t dev_id, uint32_t obj_id)
{
   struct kvk_op_destroy_obj rec = {
      .hdr = { .op = (uint16_t)op, .flags = 0, .size = sizeof(rec) },
      .dev_id = dev_id,
      .obj_id = obj_id,
   };
   return ks_call_async(ctx, &rec, sizeof(rec), false);
}

uint32_t
ks_alloc_id(struct ks_ctx *ctx)
{
   uint32_t id = KVK_ID_NONE;
   mtx_lock(&ctx->id_lock);
   if (util_dynarray_num_elements(&ctx->free_ids, uint32_t) > 0) {
      id = util_dynarray_pop(&ctx->free_ids, uint32_t);
   } else if (ctx->next_id <= KVK_ID_MAX) {
      id = ctx->next_id++;
   }
   mtx_unlock(&ctx->id_lock);
   return id;
}

void
ks_free_id(struct ks_ctx *ctx, uint32_t id)
{
   if (id == KVK_ID_NONE)
      return;
   mtx_lock(&ctx->id_lock);
   util_dynarray_append(&ctx->free_ids, id);
   mtx_unlock(&ctx->id_lock);
}

uint32_t
ks_alloc_event_slot(struct ks_ctx *ctx)
{
   uint32_t slot = KVK_SYNC_NONE;
   mtx_lock(&ctx->event_lock);
   if (util_dynarray_num_elements(&ctx->free_event_slots, uint32_t) > 0) {
      slot = util_dynarray_pop(&ctx->free_event_slots, uint32_t);
   } else if (ctx->next_event_slot < ctx->usable_event_slots) {
      slot = ctx->next_event_slot++;
   }
   mtx_unlock(&ctx->event_lock);
   return slot;
}

void
ks_free_event_slot(struct ks_ctx *ctx, uint32_t slot)
{
   if (slot == KVK_SYNC_NONE)
      return;
   mtx_lock(&ctx->event_lock);
   util_dynarray_append(&ctx->free_event_slots, slot);
   mtx_unlock(&ctx->event_lock);
}

bool
ks_query_shadow_alloc(struct ks_ctx *ctx, uint32_t bytes,
                      uint32_t *region_out, uint32_t *offset_out,
                      struct kvk_query_shadow_entry **cpu_out)
{
   if (bytes == 0 || bytes > KS_QUERY_SHADOW_SIZE - 16u)
      return false;

   uint32_t aligned = align(bytes, 16u);
   mtx_lock(&ctx->query_shadow_lock);
   if (!ctx->query_shadow_ready) {
      void *cpu = NULL;
      uint64_t rsz = 0;
      if (ks_region_alloc(ctx, KS_QUERY_SHADOW_SIZE, 0,
                          &ctx->query_shadow_region, &ctx->query_shadow_serial,
                          &cpu, &rsz) != 0) {
         mtx_unlock(&ctx->query_shadow_lock);
         return false;
      }
      ctx->query_shadow_cpu = cpu;
      ctx->query_shadow_size = rsz;
      util_vma_heap_init(&ctx->query_shadow_vma, 16u, rsz - 16u);
      ctx->query_shadow_ready = true;
   }

   uint64_t off = util_vma_heap_alloc(&ctx->query_shadow_vma, aligned, 16u);
   if (off == 0 || off + aligned > ctx->query_shadow_size) {
      mtx_unlock(&ctx->query_shadow_lock);
      return false;
   }

   *region_out = ctx->query_shadow_region;
   *offset_out = (uint32_t)off;
   *cpu_out = (struct kvk_query_shadow_entry *)(ctx->query_shadow_cpu + off);
   memset(*cpu_out, 0, aligned);
   mtx_unlock(&ctx->query_shadow_lock);
   return true;
}

void
ks_query_shadow_free(struct ks_ctx *ctx, uint32_t offset, uint32_t bytes)
{
   if (offset == 0 || bytes == 0)
      return;
   uint32_t aligned = align(bytes, 16u);
   mtx_lock(&ctx->query_shadow_lock);
   if (ctx->query_shadow_ready)
      util_vma_heap_free(&ctx->query_shadow_vma, offset, aligned);
   mtx_unlock(&ctx->query_shadow_lock);
}
