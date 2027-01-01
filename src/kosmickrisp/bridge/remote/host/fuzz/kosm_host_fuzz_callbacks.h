/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Host callbacks and synchronization points for the close tests.
 */
#pragma once

/* close tests: map_cb holds the ring thread on this context's region */
static _Atomic int hold_ctx = -1;
static _Atomic uint32_t hold_region;
static _Atomic bool held, hold_release;
static _Atomic uint64_t nested_lines;

/* The process's line of the block that a K_CTX_OPEN is about to give the
 * helper (kput): a guest's kernel hands out a zeroed block, while an input may
 * open one block twice. It is cleared when the helper maps the block, which it
 * does on the ring thread after it took the index's context before away. */
static uint8_t *open_line;
static uint32_t open_ctx;

static void *
map_cb(void *user, uint32_t ctx, uint32_t region, uint32_t kind, uint64_t where,
       uint64_t size)
{
   (void)user;
   if ((int)ctx == atomic_load(&hold_ctx) && region == atomic_load(&hold_region)) {
      atomic_store(&held, true);
      while (!atomic_load(&hold_release)) {
         struct timespec ts = {0, 50000};
         nanosleep(&ts, NULL);
      }
   }
   /* Only the ring thread maps a context block. The async region
    * mapper can run while kput prepares the next one. */
   if (region == 0 && open_line && ctx == open_ctx) {
      memset(open_line, 0, KOSM_LINE);
      open_line = NULL;
   }
   if (kind != KOSM_REGION_GUEST || (where & (KOSM_HOST_PAGE - 1)) || !size ||
       where >= RAM_SIZE || size > RAM_SIZE - where)
      return NULL;
   /* inputs' contexts never reach the sentinel's memory, as two processes
    * never reach each other's */
   if (ctx != SENT && where + size > RAM_INPUTS)
      return NULL;
   return ram + where;
}

static _Atomic bool hold_irq, irq_held;
static _Atomic uint64_t irq_cb_count;
static void (*irq_hook)(void);

static void
irq_cb(void *user)
{
   (void)user;
   atomic_fetch_add_explicit(&irq_cb_count, 1, memory_order_relaxed);
   if (irq_hook)
      irq_hook();
   if (atomic_load(&hold_irq)) {
      atomic_store(&irq_held, true);
      while (atomic_load(&hold_irq))
         usleep(100);
   }
}

static int log_level = KOSM_HOST_LOG_WARN;
static _Atomic uint32_t lens_lines, lens_mask, lens_described;
static _Atomic uint32_t lens_order[64]; /* ctx << 24 | queue << 16 | commit, as logged */
static _Atomic uint32_t kept_lines;     /* "kept for their completions" */

static void
log_cb(void *user, int level, const char *line)
{
   (void)user;
   if (!strncmp(line, "lens: ", 6)) {
      const uint32_t at = atomic_fetch_add(&lens_lines, 1);
      const char *number = strstr(line, " commit=");
      const char *ctx = strstr(line, " ctx="), *queue = strstr(line, " queue=");
      uint32_t no = number ? strtoul(number + 8, NULL, 10) : 0;
      if (at < 64 && ctx && queue)
         atomic_store(&lens_order[at], strtoul(ctx + 5, NULL, 10) << 24 |
                                       strtoul(queue + 7, NULL, 10) << 16 | no);
      if (level == KOSM_HOST_LOG_WARN && no < 32)
         atomic_fetch_or(&lens_mask, 1u << no);
      if (strstr(line, "streams=1 parts=0 renders=1 dispatches=1 pipeline=41"))
         atomic_fetch_add(&lens_described, 1);
   }
   if (strstr(line, "while its ring was decoded"))
      atomic_fetch_add(&nested_lines, 1);
   if (strstr(line, "kept for their completions"))
      atomic_fetch_add(&kept_lines, 1);
   fprintf(stderr, "helper[%d]: %s\n", level, line);
}

static void
show_cb(void *user, uint32_t mapping_id, uint32_t width, uint32_t height,
        uint32_t pitch, uint32_t format, uint64_t seq)
{
   (void)user;
   (void)format;
   int shown = 1;
   if (mapping_id & KOSM_SURFACE_OWN) {
      void *t = kosm_host_own_surface_texture(H, mapping_id, width, height, pitch);
      if (t)
         mtl_release(t);
      else
         shown = 0;
   }
   kosm_host_shown(H, seq, shown);
}

static void
display_cb(void *user, const struct kosm_host_display_event *ev)
{
   (void)user;
   (void)ev;
}
