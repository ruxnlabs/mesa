/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * usage: kosm_host_fuzz run [--gpu] FILE.kdmp...      play dumps, one after another
 *        kosm_host_fuzz gpu-busy                      GPU interval accounting and load-to-idle
 *        kosm_host_fuzz ray-query                     AS snapshot and reference regressions
 *        kosm_host_fuzz pipeline-quit                      a wait for a slow build ends at a refusal
 *        kosm_host_fuzz closex [side|timeout|stop|reopen|late|twice]  closes side by side, over time,
 *                                                     at stop, a reopen with commits running, long work, twice
 *        kosm_host_fuzz close [nested|reopen|busy|lives]  closes in a nested drain, a reopen,
 *                                                     a close with commits running, short lives
 *                                                     beside a stats reader (all without one)
 *        kosm_host_fuzz split DUMP.kdmp OUTDIR         one seed a context's life
 *        kosm_host_fuzz fuzz --seed N --seconds S --out DIR SEED.kdmp...
 *        kosm_host_fuzz one --seed N --iter I --out FILE SEED.kdmp...  (the input of a finding)
 *        kosm_host_fuzz min IN.kdmp OUT.kdmp          the smallest input that still fails alike
 *
 * libkosm_host's decode path fed from files instead of a guest: the helper's
 * own code (kosm_host_start() and its ring thread, encode threads, decode)
 * with a real Metal device, the harness in the places of QEMU and the guest:
 *
 *  - guest RAM: one anonymous range of 5 GiB, guest physical address = offset
 *    in it (the map callback; GUEST regions and blocks, and the pieces of
 *    PAGES ones, as guest_ram.rs gives them); the guest's kernel: it writes
 *    the kernel ring of a kernel block of its own; the guest's processes: it
 *    writes their context rings, and the stream chunks and blobs a dump holds
 *    into their regions (through the helper's own mapping of the region);
 *    the gate slots a QUEUE_WAIT_GATE names are set at once;
 *  - the display: show answers at once (and takes the texture of a surface of
 *    the helper's own as the app would), display does nothing, no mapper;
 *  - commits are encoded but not committed (kh_no_gpu) unless --gpu: no
 *    damaged stream reaches the Mac's GPU.
 *
 * A dump comes from a helper with GUESTHOUSE_KOSM_DUMP set (kosm_host_dump.h).
 * After each input every context it opened is closed, and a context the
 * harness keeps open beside them all along (index 255, the sentinel) must
 * still commit: the helper and every other context carry on.
 *
 * fuzz runs a child (this program, "child") that plays inputs made from the
 * seeds by mutate() with the given seed, iteration by iteration; a crash,
 * sanitizer report, Metal assertion, a wait of more than 10 s (a hang) or a
 * sentinel that does not answer ends the child: the parent keeps the input
 * (find-I.kdmp) and the child's log of it (find-I.log), and starts the next
 * child at the iteration after. `one` remakes an iteration's input.
 *
 * Built by build.sh (address sanitizer), not by Mesa's meson.
 */
#include "../kosm_host_priv.h"
#include "../kosm_host_dump.h"
#include "../kosm_host_pipeline.h"

#include <errno.h>
#include <mach-o/dyld.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "mtl_bridge.h"

#define RAM_SIZE      (5ull << 30)
#define RAM_INPUTS    (4ull << 30)       /* inputs' guest memory; above it the sentinel */
#define SENT          255u               /* the sentinel's context index */
#define SENT_GPA      RAM_INPUTS
#define WAIT_NS       10000000000ull     /* a wait longer than this is a hang */
#define CHILD_INPUTS  400u               /* a child plays this many, then a new one */

/* ------------------------------------------------------------------------
 * Inputs
 * ------------------------------------------------------------------------ */

struct ev {
   uint32_t type, ctx, region, bytes;
   uint64_t where;
   uint8_t *p;
};

struct input {
   struct ev *e;
   uint32_t n, cap;
   uint32_t kring_size;
   uint8_t **owned;                     /* payloads this input made */
   uint32_t nowned, capowned;
};

static void
fail(const char *what)
{
   fprintf(stderr, "kosm_host_fuzz: %s\n", what);
   exit(2);
}

static void
in_push(struct input *in, const struct ev *e)
{
   if (in->n == in->cap) {
      in->cap = in->cap ? in->cap * 2 : 1024;
      in->e = realloc(in->e, in->cap * sizeof(*in->e));
      if (!in->e)
         fail("out of memory");
   }
   in->e[in->n++] = *e;
}

static uint8_t *
in_own(struct input *in, uint32_t bytes)
{
   if (in->nowned == in->capowned) {
      in->capowned = in->capowned ? in->capowned * 2 : 16;
      in->owned = realloc(in->owned, in->capowned * sizeof(*in->owned));
   }
   uint8_t *p = calloc(1, bytes + 4);
   if (!p || !in->owned)
      fail("out of memory");
   in->owned[in->nowned++] = p;
   return p;
}

static void
in_free(struct input *in)
{
   for (uint32_t i = 0; i < in->nowned; i++)
      free(in->owned[i]);
   free(in->owned);
   free(in->e);
   memset(in, 0, sizeof(*in));
}

/* The whole file stays in memory: events point into it. */
static bool
load(const char *path, struct input *in)
{
   memset(in, 0, sizeof(*in));
   int fd = open(path, O_RDONLY);
   struct stat st;
   if (fd < 0 || fstat(fd, &st) || st.st_size < (off_t)sizeof(struct kosm_dump_file)) {
      if (fd >= 0)
         close(fd);
      return false;
   }
   uint8_t *b = malloc(st.st_size);
   if (!b || read(fd, b, st.st_size) != st.st_size) {
      close(fd);
      free(b);
      return false;
   }
   close(fd);
   struct kosm_dump_file f;
   memcpy(&f, b, sizeof(f));
   if (f.magic != KOSM_DUMP_MAGIC || f.version != KOSM_DUMP_VERSION) {
      free(b);
      return false;
   }
   in->kring_size = f.kring_size;
   uint64_t o = sizeof(f);
   while (o + sizeof(struct kosm_dump_event) <= (uint64_t)st.st_size) {
      struct kosm_dump_event d;
      memcpy(&d, b + o, sizeof(d));
      o += sizeof(d);
      if (d.bytes > st.st_size - o)
         break;
      struct ev e = {d.type, d.ctx, d.region, d.bytes, d.where, b + o};
      in_push(in, &e);
      o += (d.bytes + 3u) & ~3u;
   }
   /* the file's bytes are freed with the program */
   return true;
}

static bool
save(const char *path, const struct input *in, uint32_t from, uint32_t to)
{
   FILE *f = fopen(path, "wb");
   if (!f)
      return false;
   struct kosm_dump_file h = {KOSM_DUMP_MAGIC, KOSM_DUMP_VERSION, KOSM_VERSION,
                              in->kring_size};
   fwrite(&h, sizeof(h), 1, f);
   static const uint8_t zeros[4];
   for (uint32_t i = from; i < to && i < in->n; i++) {
      const struct ev *e = &in->e[i];
      struct kosm_dump_event d = {e->type, e->ctx, e->region, e->bytes, e->where};
      fwrite(&d, sizeof(d), 1, f);
      fwrite(e->p, 1, e->bytes, f);
      fwrite(zeros, 1, (4 - (e->bytes & 3)) & 3, f);
   }
   return fclose(f) == 0;
}

/* ------------------------------------------------------------------------
 * The stand-ins: guest RAM, kernel block, callbacks
 * ------------------------------------------------------------------------ */

static uint8_t *ram;
static struct kosm_host *H;
static struct kosm_kernel_block *kb;
static uint8_t *kring;
static uint32_t kring_size;
static uint64_t khead;
static int progress_fd = -1;            /* child: lines to the parent */
static const char *waiting_for = "";
static uint64_t show_seq, surface_free_seq;

struct hctx {
   uint64_t head;                       /* bytes the harness wrote to the ring */
   bool dirty;                          /* written since the last wait */
};
static struct hctx hc[KOSM_MAX_CONTEXTS];

/* close tests: map_cb holds the ring thread on this context's region */
static _Atomic int hold_ctx = -1;
static _Atomic uint32_t hold_region;
static _Atomic bool held, hold_release;
static _Atomic uint64_t nested_lines;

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
   if (kind != KOSM_REGION_GUEST || (where & (KOSM_HOST_PAGE - 1)) || !size ||
       where >= RAM_SIZE || size > RAM_SIZE - where)
      return NULL;
   /* inputs' contexts never reach the sentinel's memory, as two processes
    * never reach each other's */
   if (ctx != SENT && where + size > RAM_INPUTS)
      return NULL;
   return ram + where;
}

static void
irq_cb(void *user)
{
   (void)user;
}

static int log_level = KOSM_HOST_LOG_WARN;
static _Atomic uint32_t kept_lines;     /* "kept for their completions" */
static uint64_t log_lines;

static void
log_cb(void *user, int level, const char *line)
{
   (void)user;
   log_lines++;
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

static uint64_t
now_ns(void)
{
   return clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
}

static void
hang(void)
{
   fprintf(stderr, "FUZZ HANG: waited 10 s for %s\n", waiting_for);
   fflush(stderr);
   if (progress_fd >= 0) {
      dprintf(progress_fd, "H\n");
      for (;;)
         pause(); /* the parent takes the stacks, then kills */
   }
   abort();
}

/* Waits until cond holds; kicks the helper now and then as a doorbell. */
#define WAIT(what, cond)                                                     \
   do {                                                                      \
      waiting_for = (what);                                                  \
      uint64_t t0_ = 0;                                                      \
      for (uint32_t n_ = 0; !(cond); n_++) {                                 \
         if (n_ < 64)                                                        \
            continue;                                                        \
         if (!t0_)                                                           \
            t0_ = now_ns();                                                  \
         if (now_ns() - t0_ > WAIT_NS)                                       \
            hang();                                                          \
         if (n_ % 32 == 0)                                                   \
            kosm_host_kick(H);                                               \
         struct timespec ts_ = {0, 20000};                                   \
         nanosleep(&ts_, NULL);                                              \
      }                                                                      \
   } while (0)

static uint64_t
ld(const uint64_t *p)
{
   return atomic_load_explicit((_Atomic uint64_t *)p, memory_order_acquire);
}

static uint32_t
ld32(const uint32_t *p)
{
   return atomic_load_explicit((_Atomic uint32_t *)p, memory_order_acquire);
}

/* ------------------------------------------------------------------------
 * The kernel ring and the context rings
 * ------------------------------------------------------------------------ */

static void
kput_raw(const void *rec, uint32_t len)
{
   uint32_t idx = (uint32_t)(khead & (kring_size - 1));
   if (len > kring_size - idx) {
      WAIT("kernel ring room", khead - ld(&kb->kring_tail) + (kring_size - idx) <= kring_size);
      *(uint32_t *)(kring + idx) = 0; /* PAD to the end */
      khead += kring_size - idx;
      idx = 0;
   }
   WAIT("kernel ring room", khead - ld(&kb->kring_tail) + len <= kring_size);
   memcpy(kring + idx, rec, len);
   khead += len;
   atomic_store_explicit((_Atomic uint64_t *)&kb->kring_head, khead,
                         memory_order_release);
   kosm_host_kick(H);
   WAIT("kernel ring drained", ld(&kb->kring_tail) == khead);
}

static struct kh_ctx *
ctx_of(uint32_t i)
{
   return i < KOSM_MAX_CONTEXTS ? H->ctx[i] : NULL;
}

static bool
ctx_dead(struct kh_ctx *c)
{
   return !c || atomic_load(&c->refused);
}

/* every record written so far decoded (ring_tail), or the context refused */
static void
ctx_read(uint32_t i)
{
   struct kh_ctx *c = ctx_of(i);
   if (!c || !hc[i].dirty)
      return;
   WAIT("ring_tail", ctx_dead(c) || ld(&c->hdr->ring_tail) == hc[i].head);
}

/* and its streams encoded (consumed) */
static void
ctx_consumed(uint32_t i)
{
   struct kh_ctx *c = ctx_of(i);
   if (!c || !hc[i].dirty)
      return;
   WAIT("consumed", ctx_dead(c) || ld(&c->hdr->consumed) == hc[i].head);
   hc[i].dirty = false;
}

static void
all_quiet(void)
{
   for (uint32_t i = 0; i < KOSM_MAX_CONTEXTS; i++)
      ctx_consumed(i);
}

/* A ring record as the process writes it: PAD to the end when it does not
 * fit, wait for room, publish the head. */
static void
rput(uint32_t i, const void *rec, uint32_t len)
{
   struct kh_ctx *c = ctx_of(i);
   if (ctx_dead(c) || len > c->ring_size)
      return;
   uint8_t *ring = c->block + c->ring_offset;
   const uint32_t rs = c->ring_size;
   uint64_t head = hc[i].head;
   uint32_t idx = (uint32_t)(head & (rs - 1));
   if (len > rs - idx) {
      WAIT("ring room", ctx_dead(c) || head - ld(&c->hdr->ring_tail) + (rs - idx) <= rs);
      if (ctx_dead(c))
         return;
      *(uint32_t *)(ring + idx) = 0;
      head += rs - idx;
      idx = 0;
   }
   WAIT("ring room", ctx_dead(c) || head - ld(&c->hdr->ring_tail) + len <= rs);
   if (ctx_dead(c))
      return;
   memcpy(ring + idx, rec, len);
   head += len;
   hc[i].head = head;
   hc[i].dirty = true;
   atomic_store_explicit((_Atomic uint64_t *)&c->hdr->ring_head, head,
                         memory_order_release);
   kosm_host_kick(H);
   /* the kernel's gate, set at once: no encode thread waits on it for good */
   const uint32_t *w = rec;
   if (len >= 16 && kosm_hdr_op(w[0]) == KOSM_OP_QUEUE_WAIT_GATE &&
       w[1] < c->events_count) {
      _Atomic uint64_t *slot = (_Atomic uint64_t *)(c->block + c->events_offset) + w[1];
      const uint64_t v = (uint64_t)w[2] | (uint64_t)w[3] << 32;
      uint64_t old = atomic_load(slot);
      while (old < v && !atomic_compare_exchange_weak(slot, &old, v))
         ;
   }
}

/* bytes into a context's region, through the helper's mapping of it */
static void
region_write(uint32_t i, uint32_t region, uint64_t offset, const void *p,
             uint32_t bytes)
{
   struct kh_ctx *c = ctx_of(i);
   if (ctx_dead(c))
      return;
   struct kh_region *r = kh_region_get(c, region);
   if (!r || !r->ptr || offset > r->size || bytes > r->size - offset)
      return;
   memcpy(r->ptr + offset, p, bytes);
}

static uint32_t surfaces[64], nsurfaces;

static void
kput(const struct ev *e)
{
   if (e->bytes < 4 || e->bytes > 1020 || (e->bytes & 3))
      return;
   uint32_t rec[256];
   memcpy(rec, e->p, e->bytes);
   const uint32_t op = kosm_hdr_op(rec[0]), arg = kosm_hdr_arg(rec[0]);
   /* the kernel's own numbers are the kernel's: its header and lengths, the
    * sentinel's index, and the seqs it counts from 1 since the helper
    * started, are kept right */
   if (kosm_hdr_words(rec[0]) * 4 != e->bytes)
      return;
   if (op >= KOSM_OP_K_CTX_OPEN && op <= KOSM_OP_K_REGION_FREE && arg == SENT)
      return;
   if (op == KOSM_OP_K_SHOW && e->bytes == sizeof(struct kosm_k_show)) {
      struct kosm_k_show *s = (void *)rec;
      s->seq.lo = (uint32_t)++show_seq;
      s->seq.hi = (uint32_t)(show_seq >> 32);
   }
   if (op == KOSM_OP_K_SURFACE_FREE && e->bytes == sizeof(struct kosm_k_surface_free)) {
      struct kosm_k_surface_free *s = (void *)rec;
      s->free_seq.lo = (uint32_t)++surface_free_seq;
      s->free_seq.hi = (uint32_t)(surface_free_seq >> 32);
      for (uint32_t k = 0; k < nsurfaces; k++)
         if (surfaces[k] == s->surface)
            surfaces[k] = surfaces[--nsurfaces];
   }
   if (op == KOSM_OP_K_SURFACE_NEW && e->bytes == sizeof(struct kosm_k_surface_new) &&
       nsurfaces < 64)
      surfaces[nsurfaces++] = ((struct kosm_k_surface_new *)rec)->surface;
   /* a region is freed only after the records that name it were read */
   for (uint32_t i = 0; i < KOSM_MAX_CONTEXTS; i++)
      ctx_read(i);
   if (op == KOSM_OP_K_CTX_OPEN && arg < KOSM_MAX_CONTEXTS) {
      all_quiet();
      hc[arg].head = 0;
      hc[arg].dirty = false;
   }
   kput_raw(rec, e->bytes);
}

/* ------------------------------------------------------------------------
 * The sentinel: a context of its own, open all along
 * ------------------------------------------------------------------------ */

static uint64_t sent_commits;

static void
sentinel_open(void)
{
   struct kosm_k_ctx_open o = {0};
   o.hdr = KOSM_OP_K_CTX_OPEN | KOSM_WORDS(o) << 8 | SENT << 16;
   o.version = KOSM_VERSION;
   o.gpa.lo = (uint32_t)SENT_GPA;
   o.gpa.hi = (uint32_t)(SENT_GPA >> 32);
   o.size = 1u << 20;
   o.pid = 1;
   o.open_serial = 1;
   o.queues = 1;
   o.ring_offset = 64u << 10;
   o.ring_size = 64u << 10;
   o.compl_offset = 128u << 10;
   o.compl_count = 64;
   o.values_offset = 192u << 10;
   o.values_count = 1024;
   o.events_offset = 448u << 10;
   o.events_count = 64;
   o.regions_offset = 512u << 10;
   o.regions_count = 16;
   o.kind = KOSM_REGION_GUEST;
   kput_raw(&o, sizeof(o));
   if (!H->ctx[SENT])
      fail("the sentinel's context was refused");
   struct kosm_k_region_new r = {0};
   r.hdr = KOSM_OP_K_REGION_NEW | KOSM_WORDS(r) << 8 | SENT << 16;
   r.region = 1;
   r.serial = 1;
   r.kind = KOSM_REGION_GUEST;
   r.flags = KOSM_REGION_STREAMS;
   r.size = 64u << 10;
   r.where.lo = (uint32_t)(SENT_GPA + (1u << 20));
   r.where.hi = (uint32_t)((SENT_GPA + (1u << 20)) >> 32);
   kput_raw(&r, sizeof(r));
   uint32_t stream[3] = {KOSM_OP_S_BEGIN | 2u << 8, 0, KOSM_OP_S_END | 1u << 8};
   region_write(SENT, 1, 0, stream, sizeof(stream));
   if (!kh_region_get(H->ctx[SENT], 1))
      fail("the sentinel's region was refused");
}

/* One empty command buffer through the sentinel: false if it is refused or
 * does not complete. */
static bool
sentinel_ok(void)
{
   struct kh_ctx *c = H->ctx[SENT];
   if (ctx_dead(c))
      return false;
   sent_commits++;
   uint32_t rec[6] = {KOSM_OP_COMMIT | 6u << 8, 0, (uint32_t)sent_commits,
                      (uint32_t)(sent_commits >> 32), 1, 0};
   rput(SENT, rec, sizeof(rec));
   waiting_for = "the sentinel's commit";
   WAIT("the sentinel's commit",
        ctx_dead(c) || ld(&c->hdr->completed[0]) >= sent_commits);
   ctx_consumed(SENT);
   return !ctx_dead(c) && ld32(&c->hdr->state) == KOSM_STATE_OK;
}

/* ------------------------------------------------------------------------
 * Playing an input
 * ------------------------------------------------------------------------ */

static void
start_helper(bool gpu)
{
   ram = mmap(NULL, RAM_SIZE, PROT_READ | PROT_WRITE,
              MAP_ANON | MAP_PRIVATE | MAP_NORESERVE, -1, 0);
   if (ram == MAP_FAILED)
      fail("no room for guest RAM");
   const uint64_t kb_size = 1u << 20;
   void *dp = NULL, *k = NULL;
   if (posix_memalign(&dp, KOSM_HOST_PAGE, KOSM_HOST_PAGE) ||
       posix_memalign(&k, KOSM_HOST_PAGE, kb_size))
      fail("out of memory");
   memset(dp, 0, KOSM_HOST_PAGE);
   memset(k, 0, kb_size);
   kb = k;
   kring_size = 64u << 10;
   kb->kring_offset = (uint32_t)(kb_size - kring_size);
   kb->kring_size = kring_size;
   kring = (uint8_t *)kb + kb->kring_offset;

   /* the switches from the environment, never a file of the user's */
   setenv("GUESTHOUSE_KOSM_LATE_BARRIER", "1", 0);
   setenv("GUESTHOUSE_KOSM_BARRIER_STAGES", "1", 0);
   setenv("GUESTHOUSE_KOSM_AHEAD", "128", 0);
   setenv("GUESTHOUSE_KOSM_CLOSE_INLINE", "0", 0);
   unsetenv("GUESTHOUSE_KOSM_DUMP");
   kh_no_gpu = !gpu;

   struct kosm_host_config cfg = {0};
   cfg.struct_size = sizeof(cfg);
   cfg.abi = KOSM_HOST_ABI;
   cfg.device_page = dp;
   cfg.kernel_block = kb;
   cfg.kernel_block_size = kb_size;
   cfg.doorbell_fd = -1;
   cfg.helper_epoch = 1;
   cfg.map = map_cb;
   cfg.raise_irq = irq_cb;
   cfg.log = log_cb;
   cfg.log_level = log_level;
   cfg.archive_path = "";
   cfg.show = show_cb;
   cfg.display = display_cb;
   H = kosm_host_start(&cfg);
   if (!H)
      fail("kosm_host_start failed");
   sentinel_open();
   if (!sentinel_ok())
      fail("the sentinel does not commit");
}

struct outcome {
   uint32_t contexts, refused, records;
   bool sentinel;
};

static struct outcome
play(const struct input *in, uint32_t from, uint32_t to)
{
   struct outcome out = {0};
   uint64_t refused0 = atomic_load(&H->st.refused);
   for (uint32_t k = from; k < to && k < in->n; k++) {
      const struct ev *e = &in->e[k];
      switch (e->type) {
      case KOSM_DUMP_G:
         if (e->where < RAM_INPUTS && e->bytes <= RAM_INPUTS - e->where)
            memcpy(ram + e->where, e->p, e->bytes);
         break;
      case KOSM_DUMP_K:
         if (e->bytes >= 4 && kosm_hdr_op(*(uint32_t *)e->p) == KOSM_OP_K_CTX_OPEN)
            out.contexts++;
         kput(e);
         break;
      case KOSM_DUMP_S:
      case KOSM_DUMP_B:
         /* the guest writes a chunk again only after consumed passed it */
         ctx_consumed(e->ctx);
         region_write(e->ctx, e->region, e->where, e->p, e->bytes);
         break;
      case KOSM_DUMP_W:
         ctx_consumed(e->ctx);
         break;
      case KOSM_DUMP_R:
         if (e->bytes >= 4 && e->bytes <= 1020 && !(e->bytes & 3) &&
             e->ctx < KOSM_MAX_CONTEXTS && e->ctx != SENT) {
            rput(e->ctx, e->p, e->bytes);
            out.records++;
            /* a few records a batch, as the guest publishes */
            if (out.records % 16 == 0)
               ctx_read(e->ctx);
         }
         break;
      }
   }
   /* the end: every context the input opened is closed, its surfaces freed */
   all_quiet();
   for (uint32_t i = 0; i < KOSM_MAX_CONTEXTS; i++) {
      if (i == SENT || !H->ctx[i])
         continue;
      struct kosm_k_ctx_close cl = {KOSM_OP_K_CTX_CLOSE | 2u << 8 | i << 16,
                                    H->ctx[i]->open_serial};
      kput_raw(&cl, sizeof(cl));
      WAIT("closed", !H->ctx[i] && ld32(&kb->ctx[i].closed) == cl.open_serial);
   }
   while (nsurfaces) {
      struct kosm_k_surface_free f = {KOSM_OP_K_SURFACE_FREE | 4u << 8,
                                      surfaces[--nsurfaces]};
      f.free_seq.lo = (uint32_t)++surface_free_seq;
      f.free_seq.hi = (uint32_t)(surface_free_seq >> 32);
      kput_raw(&f, sizeof(f));
   }
   out.refused = (uint32_t)(atomic_load(&H->st.refused) - refused0);
   out.sentinel = sentinel_ok();
   /* the inputs' guest memory as new: nothing of one input in the next */
   if (mmap(ram, RAM_INPUTS, PROT_READ | PROT_WRITE,
            MAP_ANON | MAP_PRIVATE | MAP_NORESERVE | MAP_FIXED, -1, 0) != ram)
      fail("guest RAM not renewed");
   return out;
}

/* ------------------------------------------------------------------------
 * The mutator: knows records, streams and the dump's events
 * ------------------------------------------------------------------------ */

static uint64_t
rnd(uint64_t *s)
{
   uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
   z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
   z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
   return z ^ (z >> 31);
}

static uint32_t
below(uint64_t *s, uint32_t n)
{
   return n ? (uint32_t)(rnd(s) % n) : 0;
}

static const uint32_t interesting[] = {
   0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 63, 64, 127, 128, 255, 256, 1023,
   1024, 2048, 4095, 4096, 16383, 16384, 16385, 65535, 65536, 65537,
   (1u << 20) - 1, 1u << 20, (1u << 20) + 1, 0x7fffffffu, 0x80000000u,
   0xfffffff0u, 0xfffffffeu, 0xffffffffu,
};

struct pool {
   uint32_t live[4096], nlive;          /* ids made */
   uint32_t dead[4096], ndead;          /* ids destroyed */
};

static void
pool_scan(struct pool *pl, const struct input *in, uint32_t to)
{
   memset(pl, 0, sizeof(*pl));
   for (uint32_t k = 0; k < to && k < in->n; k++) {
      const struct ev *e = &in->e[k];
      if (e->type != KOSM_DUMP_R || e->bytes < 8)
         continue;
      const uint32_t *w = (const uint32_t *)e->p;
      const uint32_t op = kosm_hdr_op(w[0]);
      if (op >= KOSM_OP_CREATE_TEXTURE && op <= KOSM_OP_CREATE_COUNTER_HEAP &&
          pl->nlive < 4096)
         pl->live[pl->nlive++] = w[1];
      if (op == KOSM_OP_DESTROY)
         for (uint32_t i = 1; i < e->bytes / 4 && pl->ndead < 4096; i++)
            pl->dead[pl->ndead++] = w[i];
   }
}

static uint32_t
word_value(uint64_t *s, const struct pool *pl, uint32_t old)
{
   switch (below(s, 8)) {
   case 0:
   case 1:
      return interesting[below(s, sizeof(interesting) / 4)];
   case 2:
      return old + 1;
   case 3:
      return old - 1;
   case 4:
      return pl->nlive ? pl->live[below(s, pl->nlive)] : old ^ 1;
   case 5:
      return pl->ndead ? pl->dead[below(s, pl->ndead)] : 0xfffff;
   case 6:
      return old ^ (1u << below(s, 32));
   default:
      return (uint32_t)rnd(s);
   }
}

/* a copy of event k's payload, room for extra more bytes */
static uint8_t *
own_payload(struct input *in, uint32_t k, uint32_t extra)
{
   struct ev *e = &in->e[k];
   uint8_t *p = in_own(in, e->bytes + extra);
   memcpy(p, e->p, e->bytes);
   e->p = p;
   return p;
}

static const uint8_t stream_ops[] = {
   0x40, 0x41, 0x42, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x50, 0x51, 0x52,
   0x53, 0x58, 0x59, 0x5a, 0x5b, 0x5c, 0x5d, 0x5e, 0x5f, 0x60, 0x61, 0x62,
   0x68, 0x69, 0x6a, 0x6b, 0x6c, 0x6d, 0x6e, 0x70, 0x71, 0x72, 0x73, 0x74,
   0x75, 0x76, 0x77, 0x78, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
};

/* One record at p (words of it): a field, its header, or bits. */
static void
mutate_record(uint64_t *s, const struct pool *pl, uint32_t *w, uint32_t words,
              bool stream)
{
   switch (below(s, 10)) {
   case 0: { /* arg */
      static const uint16_t args[] = {0, 1, 2, 3, 4, 15, 16, 17, 250, 251, 255,
                                      256, 0x7fff, 0x8000, 0xffff};
      uint32_t a = below(s, 2) ? args[below(s, sizeof(args) / 2)]
                               : (uint32_t)below(s, 65536);
      w[0] = (w[0] & 0xffffu) | a << 16;
      break;
   }
   case 1: /* op */
      w[0] = (w[0] & ~0xffu) |
             (stream ? stream_ops[below(s, sizeof(stream_ops))] : below(s, 0x20));
      break;
   case 2: { /* length word against the bytes */
      static const int d[] = {-2, -1, 1, 2, 8};
      int nw = below(s, 4) ? (int)words + d[below(s, 5)] : (int)below(s, 256);
      if (nw < 0)
         nw = 0;
      if (nw > 255)
         nw = 255;
      w[0] = (w[0] & ~0xff00u) | (uint32_t)nw << 8;
      break;
   }
   case 3:
   case 4: /* bits */
      for (uint32_t n = 1 + below(s, 4); n; n--)
         w[below(s, words)] ^= 1u << below(s, 32);
      break;
   default: /* a field */
      if (words > 1) {
         uint32_t i = 1 + below(s, words - 1);
         w[i] = word_value(s, pl, w[i]);
      } else {
         w[0] ^= 1u << (16 + below(s, 16));
      }
   }
}

/* the records of a stream chunk: their word offsets */
static uint32_t
chunk_records(const uint8_t *p, uint32_t bytes, uint32_t *at, uint32_t most)
{
   uint32_t n = 0, o = 0;
   while (o + 4 <= bytes && n < most) {
      uint32_t h;
      memcpy(&h, p + o, 4);
      uint32_t words = kosm_hdr_words(h);
      if (!words || o + words * 4 > bytes)
         break;
      at[n++] = o;
      o += words * 4;
   }
   return n;
}

static void
mutate_chunk(uint64_t *s, const struct pool *pl, struct input *in, uint32_t k)
{
   struct ev *e = &in->e[k];
   static uint32_t at[16384];
   const uint32_t n = chunk_records(e->p, e->bytes, at, 16384);
   if (!n)
      return;
   const uint32_t j = below(s, n);
   const uint32_t o = at[j];
   uint32_t h;
   memcpy(&h, e->p + o, 4);
   const uint32_t words = kosm_hdr_words(h);
   switch (below(s, 12)) {
   case 0: /* cut: the rest of the chunk is whatever the region held */
      e->bytes = o + 4 * below(s, words + 1);
      break;
   case 1: { /* a record out */
      uint8_t *p = own_payload(in, k, 0);
      memmove(p + o, p + o + words * 4, e->bytes - o - words * 4);
      e->bytes -= words * 4;
      break;
   }
   case 2: { /* a record twice */
      uint8_t *p = own_payload(in, k, words * 4);
      memmove(p + o + words * 4, p + o, e->bytes - o);
      e->bytes += words * 4;
      break;
   }
   case 3: { /* a jump: to the chunk's start, out of the region, nowhere */
      if (words < 3)
         break;
      uint32_t *w = (uint32_t *)(own_payload(in, k, 0) + o);
      w[0] = KOSM_OP_S_JUMP | 3u << 8;
      w[1] = below(s, 2) ? e->region : word_value(s, pl, e->region);
      w[2] = below(s, 2) ? (uint32_t)e->where : word_value(s, pl, (uint32_t)e->where);
      break;
   }
   case 4: { /* an early end */
      uint32_t *w = (uint32_t *)(own_payload(in, k, 0) + o);
      w[0] = (below(s, 2) ? KOSM_OP_S_END : KOSM_OP_S_END_ENCODER) | 1u << 8;
      for (uint32_t i = 1; i < words; i++)
         w[i] = 0;
      if (words > 1)
         w[1] = KOSM_OP_PAD | (words - 1) << 8;
      break;
   }
   case 5: { /* two records change places */
      const uint32_t j2 = below(s, n);
      uint32_t h2;
      memcpy(&h2, e->p + at[j2], 4);
      if (j2 == j || kosm_hdr_words(h2) != words)
         break;
      uint8_t *p = own_payload(in, k, 0);
      uint32_t tmp[256];
      memcpy(tmp, p + o, words * 4);
      memcpy(p + o, p + at[j2], words * 4);
      memcpy(p + at[j2], tmp, words * 4);
      break;
   }
   default:
      mutate_record(s, pl, (uint32_t *)(own_payload(in, k, 0) + o), words, true);
   }
}

/* The input of iteration iter: a seed's events up to a point, mutated there,
 * and a few hundred events after it. */
static void
mutate(struct input *out, const struct input *seeds, uint32_t nseeds,
       uint64_t seed, uint64_t iter)
{
   uint64_t s = seed * 0x2545f4914f6cdd1dull ^ (iter + 1) * 0x9e3779b97f4a7c15ull;
   rnd(&s);
   const struct input *in = &seeds[below(&s, nseeds)];
   memset(out, 0, sizeof(*out));
   out->kring_size = in->kring_size;
   if (!in->n)
      return;
   /* the point: mostly a ring record or a chunk */
   uint32_t p = below(&s, in->n);
   const uint32_t want = below(&s, 100);
   const uint32_t type = want < 50 ? KOSM_DUMP_R : want < 90 ? KOSM_DUMP_S
                       : want < 97 ? KOSM_DUMP_K : KOSM_DUMP_B;
   for (uint32_t t = 0; t < in->n && in->e[p].type != type; t++)
      p = (p + 1) % in->n;
   const uint32_t tail = 20 + below(&s, 400);
   uint32_t end = p + tail < in->n ? p + tail : in->n;
   for (uint32_t k = 0; k < end; k++)
      in_push(out, &in->e[k]);
   struct pool *pl = malloc(sizeof(*pl));
   pool_scan(pl, in, end);

   for (uint32_t m = 1 + below(&s, 3); m; m--) {
      if (p >= out->n)
         break;
      struct ev *e = &out->e[p];
      const uint32_t how = below(&s, 100);
      if (how < 8 && out->n > p + 1) { /* out of order: with one of the next */
         uint32_t q = p + 1 + below(&s, out->n - p - 1 < 30 ? out->n - p - 1 : 30);
         struct ev t = out->e[p];
         out->e[p] = out->e[q];
         out->e[q] = t;
      } else if (how < 12) { /* this event left out */
         memmove(&out->e[p], &out->e[p + 1], (out->n - p - 1) * sizeof(*e));
         out->n--;
      } else if (how < 16) { /* twice */
         struct ev t = *e;
         in_push(out, &t);
         memmove(&out->e[p + 1], &out->e[p], (out->n - p - 1) * sizeof(*e));
      } else if (how < 19) { /* the end comes here */
         out->n = p + 1;
      } else if (e->type == KOSM_DUMP_S) {
         mutate_chunk(&s, pl, out, p);
      } else if (e->type == KOSM_DUMP_R && e->bytes >= 4) {
         const uint32_t words = e->bytes / 4;
         const uint32_t how2 = below(&s, 10);
         if (how2 == 0 && words > 1) { /* shorter, header to match */
            e->bytes -= 4 * (1 + below(&s, words - 1));
            uint32_t *w = (uint32_t *)own_payload(out, p, 0);
            w[0] = (w[0] & ~0xff00u) | (e->bytes / 4) << 8;
         } else if (how2 == 1 && words < 250) { /* longer, header to match */
            const uint32_t add = 1 + below(&s, 4);
            uint32_t *w = (uint32_t *)own_payload(out, p, add * 4);
            for (uint32_t i = 0; i < add; i++)
               w[words + i] = word_value(&s, pl, 0);
            e->bytes += add * 4;
            w[0] = (w[0] & ~0xff00u) | (e->bytes / 4) << 8;
         } else {
            mutate_record(&s, pl, (uint32_t *)own_payload(out, p, 0), words, false);
         }
      } else if (e->type == KOSM_DUMP_K && e->bytes > 4) {
         uint32_t *w = (uint32_t *)own_payload(out, p, 0);
         uint32_t i = 1 + below(&s, e->bytes / 4 - 1);
         w[i] = word_value(&s, pl, w[i]);
      } else if (e->type == KOSM_DUMP_B && e->bytes) {
         uint8_t *b = own_payload(out, p, 0);
         if (below(&s, 4) == 0)
            e->bytes = below(&s, e->bytes);
         else
            for (uint32_t n = 1 + below(&s, 16); n; n--)
               b[below(&s, e->bytes)] ^= 1u << below(&s, 8);
      }
      /* the next mutation near this one */
      p += below(&s, 4);
   }
   free(pl);
}

/* ------------------------------------------------------------------------
 * Commands
 * ------------------------------------------------------------------------ */

static int
cmd_run(int argc, char **argv)
{
   bool gpu = false;
   int i = 0;
   if (i < argc && !strcmp(argv[i], "--gpu")) {
      gpu = true;
      i++;
   }
   start_helper(gpu);
   int bad = 0;
   for (; i < argc; i++) {
      struct input in;
      if (!load(argv[i], &in)) {
         fprintf(stderr, "%s: not a dump\n", argv[i]);
         bad = 1;
         continue;
      }
      uint64_t t0 = now_ns();
      struct outcome o = play(&in, 0, in.n);
      printf("%s: %u events, %u ring records, %u contexts, %u refused, "
             "sentinel %s, %.2f s\n", argv[i], in.n, o.records, o.contexts,
             o.refused, o.sentinel ? "ok" : "LOST", (now_ns() - t0) / 1e9);
      fflush(stdout);
      if (!o.sentinel)
         bad = 1;
   }
   kosm_host_stop(H);
   return bad;
}

/* the seeds: each context's life in a file of its own (its kernel records,
 * the G events before them, its ring records and memory, a W before each
 * DESTROY and K_REGION_FREE); the display's
 * kernel records (shows, surfaces, cursor) go with every seed's life they
 * fall into */
static int
cmd_split(int argc, char **argv)
{
   if (argc != 2)
      fail("split DUMP OUTDIR");
   struct input in;
   if (!load(argv[0], &in))
      fail("not a dump");
   mkdir(argv[1], 0755);
   int64_t open_at[KOSM_MAX_CONTEXTS];
   uint32_t lives = 0;
   for (uint32_t i = 0; i < KOSM_MAX_CONTEXTS; i++)
      open_at[i] = -1;
   for (uint32_t k = 0; k < in.n; k++) {
      const struct ev *e = &in.e[k];
      if (e->type != KOSM_DUMP_K || e->bytes < 4)
         continue;
      const uint32_t h = *(const uint32_t *)e->p;
      const uint32_t op = kosm_hdr_op(h), arg = kosm_hdr_arg(h);
      if (op == KOSM_OP_K_CTX_OPEN && arg < KOSM_MAX_CONTEXTS) {
         open_at[arg] = k;
         /* its G events lie just before it */
         while (open_at[arg] > 0 && in.e[open_at[arg] - 1].type == KOSM_DUMP_G)
            open_at[arg]--;
      }
      if (op != KOSM_OP_K_CTX_CLOSE || arg >= KOSM_MAX_CONTEXTS || open_at[arg] < 0)
         continue;
      /* the life [open_at, k] of context arg */
      struct input life = {0};
      life.kring_size = in.kring_size;
      uint32_t records = 0;
      for (uint32_t j = (uint32_t)open_at[arg]; j <= k; j++) {
         const struct ev *x = &in.e[j];
         bool mine = false;
         if (x->type == KOSM_DUMP_K && x->bytes >= 4) {
            const uint32_t xh = *(const uint32_t *)x->p;
            const uint32_t xop = kosm_hdr_op(xh);
            mine = xop > KOSM_OP_K_REGION_FREE || kosm_hdr_arg(xh) == arg;
         } else if (x->type == KOSM_DUMP_G) {
            /* with the kernel record after it */
            uint32_t y = j;
            while (y <= k && in.e[y].type == KOSM_DUMP_G)
               y++;
            if (y <= k && in.e[y].bytes >= 4) {
               const uint32_t yh = *(const uint32_t *)in.e[y].p;
               mine = kosm_hdr_op(yh) > KOSM_OP_K_REGION_FREE || kosm_hdr_arg(yh) == arg;
            }
         } else {
            mine = x->ctx == arg;
            records += mine && x->type == KOSM_DUMP_R;
         }
         /* the guest destroys and frees what its completed work used */
         if (mine && (x->type == KOSM_DUMP_R || x->type == KOSM_DUMP_K) &&
             x->bytes >= 4 &&
             kosm_hdr_op(*(const uint32_t *)x->p) ==
                (x->type == KOSM_DUMP_R ? KOSM_OP_DESTROY : KOSM_OP_K_REGION_FREE)) {
            struct ev w = {KOSM_DUMP_W, arg, 0, 0, 0, x->p};
            in_push(&life, &w);
         }
         if (mine)
            in_push(&life, x);
      }
      if (records) {
         char path[1024];
         snprintf(path, sizeof(path), "%s/ctx%u-%u.kdmp", argv[1], arg, lives++);
         save(path, &life, 0, life.n);
         printf("%s: %u events, %u ring records\n", path, life.n, records);
      }
      in_free(&life);
      open_at[arg] = -1;
   }
   return 0;
}

static void
load_seeds(int argc, char **argv, struct input **seeds, uint32_t *nseeds)
{
   *seeds = calloc(argc, sizeof(**seeds));
   *nseeds = 0;
   for (int i = 0; i < argc; i++)
      if (load(argv[i], &(*seeds)[*nseeds]))
         (*nseeds)++;
   if (!*nseeds)
      fail("no seeds");
}

/* the child: iterations from..from+count, a line to the parent before and
 * after each */
static int
cmd_child(int argc, char **argv)
{
   if (argc < 4)
      fail("child SEED FROM COUNT SEEDS...");
   const uint64_t seed = strtoull(argv[0], NULL, 0);
   const uint64_t from = strtoull(argv[1], NULL, 0);
   const uint64_t count = strtoull(argv[2], NULL, 0);
   struct input *seeds;
   uint32_t nseeds;
   load_seeds(argc - 3, argv + 3, &seeds, &nseeds);
   progress_fd = 3;
   start_helper(false);
   for (uint64_t i = from; i < from + count; i++) {
      struct input in;
      mutate(&in, seeds, nseeds, seed, i);
      fprintf(stderr, "INPUT %llu\n", (unsigned long long)i);
      dprintf(progress_fd, "B %llu\n", (unsigned long long)i);
      struct outcome o = play(&in, 0, in.n);
      if (!o.sentinel) {
         fprintf(stderr, "FUZZ SENTINEL: the sentinel context does not commit\n");
         dprintf(progress_fd, "S %llu\n", (unsigned long long)i);
         fflush(stderr);
         _exit(3);
      }
      dprintf(progress_fd, "E %llu %u\n", (unsigned long long)i, o.refused);
      in_free(&in);
   }
   kosm_host_stop(H);
   return 0;
}

static int
cmd_one(int argc, char **argv)
{
   uint64_t seed = 1, iter = 0;
   const char *out = NULL;
   int i = 0;
   for (; i + 1 < argc && argv[i][0] == '-'; i += 2) {
      if (!strcmp(argv[i], "--seed"))
         seed = strtoull(argv[i + 1], NULL, 0);
      else if (!strcmp(argv[i], "--iter"))
         iter = strtoull(argv[i + 1], NULL, 0);
      else if (!strcmp(argv[i], "--out"))
         out = argv[i + 1];
   }
   if (!out)
      fail("one --seed N --iter I --out FILE SEEDS...");
   struct input *seeds, in;
   uint32_t nseeds;
   load_seeds(argc - i, argv + i, &seeds, &nseeds);
   mutate(&in, seeds, nseeds, seed, iter);
   return save(out, &in, 0, in.n) ? 0 : 1;
}

static char self[1024];

/* the parent: children one after another until the time is up */
static int
cmd_fuzz(int argc, char **argv)
{
   uint64_t seed = 1, seconds = 60;
   const char *out = NULL;
   int i = 0;
   for (; i + 1 < argc && argv[i][0] == '-'; i += 2) {
      if (!strcmp(argv[i], "--seed"))
         seed = strtoull(argv[i + 1], NULL, 0);
      else if (!strcmp(argv[i], "--seconds"))
         seconds = strtoull(argv[i + 1], NULL, 0);
      else if (!strcmp(argv[i], "--out"))
         out = argv[i + 1];
   }
   if (!out || i >= argc)
      fail("fuzz --seed N --seconds S --out DIR SEEDS...");
   mkdir(out, 0755);
   struct input *seeds;
   uint32_t nseeds;
   load_seeds(argc - i, argv + i, &seeds, &nseeds);
   char path[2048];
   snprintf(path, sizeof(path), "%s/findings.txt", out);
   FILE *findings = fopen(path, "a");
   const uint64_t t_end = now_ns() + seconds * 1000000000ull;
   uint64_t next = 0, ran = 0, refused = 0, found = 0;
   uint32_t gen = 0;

   while (now_ns() < t_end) {
      int pfd[2];
      if (pipe(pfd))
         fail("pipe");
      snprintf(path, sizeof(path), "%s/child-%u.log", out, gen);
      int logfd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
      char a_seed[32], a_from[32], a_count[32];
      snprintf(a_seed, sizeof(a_seed), "%llu", (unsigned long long)seed);
      snprintf(a_from, sizeof(a_from), "%llu", (unsigned long long)next);
      snprintf(a_count, sizeof(a_count), "%u", CHILD_INPUTS);
      pid_t pid = fork();
      if (pid == 0) {
         dup2(logfd, 2);
         dup2(logfd, 1);
         dup2(pfd[1], 3);
         char **av = calloc(argc - i + 6, sizeof(char *));
         int n = 0;
         av[n++] = self;
         av[n++] = "child";
         av[n++] = a_seed;
         av[n++] = a_from;
         av[n++] = a_count;
         for (int k = i; k < argc; k++)
            av[n++] = argv[k];
         execv(self, av);
         _exit(127);
      }
      close(pfd[1]);
      close(logfd);
      FILE *pr = fdopen(pfd[0], "r");
      int64_t cur = -1;
      bool hung = false;
      char line[256];
      for (;;) {
         struct pollfd p = {pfd[0], POLLIN, 0};
         int r = poll(&p, 1, 30000);
         if (r == 0) {
            hung = true;
            break;
         }
         if (!fgets(line, sizeof(line), pr))
            break;
         unsigned long long it = 0;
         unsigned nref = 0;
         if (line[0] == 'B' && sscanf(line + 2, "%llu", &it) == 1)
            cur = (int64_t)it;
         else if (line[0] == 'E' && sscanf(line + 2, "%llu %u", &it, &nref) >= 1) {
            ran++;
            refused += nref;
            next = it + 1;
            cur = -1;
         } else if (line[0] == 'H') {
            hung = true;
            break;
         }
         if (now_ns() >= t_end)
            break;
      }
      if (hung && cur >= 0) {
         snprintf(path, sizeof(path), "/usr/bin/sample %d 2 -file %s/find-%lld.stacks > /dev/null 2>&1",
                  pid, out, (long long)cur);
         (void)!system(path);
      }
      kill(pid, SIGKILL);
      int status = 0;
      waitpid(pid, &status, 0);
      fclose(pr);
      if (cur >= 0) {
         /* the child died, hung or lost the sentinel inside iteration cur */
         found++;
         snprintf(path, sizeof(path), "%s/find-%lld.kdmp", out, (long long)cur);
         struct input in;
         mutate(&in, seeds, nseeds, seed, (uint64_t)cur);
         save(path, &in, 0, in.n);
         in_free(&in);
         /* its part of the child's log */
         char logp[2048], cut[2048];
         snprintf(logp, sizeof(logp), "%s/child-%u.log", out, gen);
         snprintf(cut, sizeof(cut),
                  "sed -n '/^INPUT %lld$/,$p' %s > %s/find-%lld.log", (long long)cur,
                  logp, out, (long long)cur);
         (void)!system(cut);
         fprintf(findings, "%lld %s status %d%s\n", (long long)cur,
                 hung ? "hang" : "died", status, WIFSIGNALED(status) ? " (signal)" : "");
         fflush(findings);
         next = (uint64_t)cur + 1;
         gen++;
      } else if (next == 0) {
         fail("the first child ran nothing (see child-0.log)");
      } else {
         /* the child ended its iterations: its log goes */
         char logp[2048];
         snprintf(logp, sizeof(logp), "%s/child-%u.log", out, gen);
         unlink(logp);
      }
   }
   printf("seed %llu: %llu inputs played to the end, %llu findings, %llu contexts refused; next iteration %llu\n",
          (unsigned long long)seed, (unsigned long long)ran, (unsigned long long)found,
          (unsigned long long)refused, (unsigned long long)next);
   fclose(findings);
   return 0;
}

/* Does the input fail, and how: the first line of a sanitizer report and
 * its first frame in the helper, a hang, a lost sentinel; "" if not. */
static void
failure_of(const char *file, char *sig, size_t len)
{
   char cmd[4096];
   snprintf(cmd, sizeof(cmd),
            "'%s' run '%s' > '%s.log' 2>&1; echo $? >> '%s.log'", self, file, file, file);
   (void)!system(cmd);
   snprintf(cmd, sizeof(cmd), "%s.log", file);
   FILE *f = fopen(cmd, "r");
   sig[0] = 0;
   if (!f)
      return;
   char line[2048], kind[256] = "", frame[512] = "";
   while (fgets(line, sizeof(line), f)) {
      char *x;
      if (!kind[0] && (x = strstr(line, "ERROR: AddressSanitizer: ")))
         snprintf(kind, sizeof(kind), "%.*s", (int)strcspn(x + 25, " \n"), x + 25);
      else if (!kind[0] && strstr(line, "FUZZ HANG"))
         snprintf(kind, sizeof(kind), "hang");
      else if (!kind[0] && strstr(line, "sentinel LOST"))
         snprintf(kind, sizeof(kind), "sentinel");
      else if (!kind[0] && strstr(line, "failed assertion"))
         snprintf(kind, sizeof(kind), "metal-assertion");
      if (kind[0] && !frame[0] && strstr(line, " in ") && strstr(line, "kosm_host_") &&
          !strstr(line, "kosm_host_fuzz"))
         snprintf(frame, sizeof(frame), "%.*s", (int)strcspn(strstr(line, " in ") + 4, " \n"),
                  strstr(line, " in ") + 4);
   }
   fclose(f);
   if (kind[0])
      snprintf(sig, len, "%s %s", kind, frame);
}

/* Leaves events out while it fails alike: halves, quarters, ... one by one. */
static int
cmd_min(int argc, char **argv)
{
   if (argc != 2)
      fail("min IN OUT");
   struct input in;
   if (!load(argv[0], &in))
      fail("not a dump");
   char want[1024], got[1024], tmp[1100];
   snprintf(tmp, sizeof(tmp), "%s.try", argv[1]);
   save(tmp, &in, 0, in.n);
   failure_of(tmp, want, sizeof(want));
   if (!want[0])
      fail("the input does not fail");
   printf("fails as: %s (%u events)\n", want, in.n);
   for (uint32_t chunk = in.n / 2; chunk >= 1; chunk /= 2) {
      for (uint32_t at = 0; at < in.n;) {
         uint32_t cut = in.n - at < chunk ? in.n - at : chunk;
         struct input t = in;
         t.e = malloc(in.n * sizeof(*t.e));
         memcpy(t.e, in.e, at * sizeof(*t.e));
         memcpy(t.e + at, in.e + at + cut, (in.n - at - cut) * sizeof(*t.e));
         t.n = in.n - cut;
         save(tmp, &t, 0, t.n);
         failure_of(tmp, got, sizeof(got));
         if (!strcmp(got, want)) {
            free(in.e);
            in.e = t.e;
            in.n = t.n;
            printf("  %u events\n", in.n);
            fflush(stdout);
         } else {
            free(t.e);
            at += cut;
         }
      }
      if (chunk == 1)
         break;
   }
   save(argv[1], &in, 0, in.n);
   unlink(tmp);
   printf("%s: %u events, fails as: %s\n", argv[1], in.n, want);
   return 0;
}

/* Binary fractions make both the expected union and window edges exact. */
static void
test_gpu_history(void)
{
   struct kh_gpu_history history = {.lock = PTHREAD_MUTEX_INITIALIZER};
   double now = 11.0 + 0.1;
   kh_gpu_record(&history, 0, 0);
   kh_gpu_record(&history, 10.25, NAN);
   if (kh_gpu_percent(&history, now) >= 0)
      fail("GPU usage before valid feedback");

   /* Clip both ends of [10, 11], merge duplicates and overlaps, and
    * preserve the idle gap [10.5, 10.75] between submissions. */
   kh_gpu_record(&history, 10.75, 12.0);
   kh_gpu_record(&history, 9.0, 10.25);
   kh_gpu_record(&history, 10.125, 10.5);
   kh_gpu_record(&history, 10.125, 10.5);
   if (kh_gpu_percent(&history, now) != 75.0)
      fail("GPU interval union");
   for (size_t i = 0; i < KH_GPU_HISTORY; i++)
      kh_gpu_record(&history, 10.125, 10.5);
   if (kh_gpu_percent(&history, now) >= 0 || kh_gpu_percent(&history, 14.0) != 0)
      fail("overwritten GPU history or recovery");
   pthread_mutex_destroy(&history.lock);
}

/* A real guest stream through the ring, encode thread and Metal feedback.
 * Stop submitting to check that the ring still publishes idle samples. */
static int
test_gpu_busy(void)
{
   test_gpu_history();
   start_helper(true);
   struct {
      struct kosm_s_begin begin;
      uint32_t compute;
      struct kosm_s_fill_buffer fill;
      uint32_t end_encoder, end;
   } stream = {
      .begin.hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(struct kosm_s_begin), 0),
      .compute = KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0),
      .fill = {
         .hdr = KOSM_HDR(KOSM_OP_S_FILL_BUFFER, KOSM_WORDS(struct kosm_s_fill_buffer), 42),
         .dst = {1, 4096}, .length = 32768,
      },
      .end_encoder = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0),
      .end = KOSM_HDR(KOSM_OP_S_END, 1, 0),
   };
   region_write(SENT, 1, 0, &stream, sizeof(stream));
   uint64_t deadline = now_ns() + WAIT_NS;
   uint64_t sample;
   double busy = -1;
   do {
      if (!sentinel_ok() || now_ns() >= deadline)
         fail("no GPU usage under load");
      sample = ld(&H->dp->gpu_busy_sample);
      if ((sample >> 32) == KOSM_GPU_BUSY_TAG &&
          (uint16_t)sample > 0 && (uint16_t)sample <= 10000)
         busy = kosm_host_gpu_busy_percent(H);
   } while (!(busy > 0 && busy <= 100));

   uint64_t idle;
   WAIT("idle GPU sample", ((idle = ld(&H->dp->gpu_busy_sample)) >> 32) == KOSM_GPU_BUSY_TAG &&
                           (uint16_t)(idle >> 16) != (uint16_t)(sample >> 16) &&
                           (uint16_t)idle == 0 && kosm_host_gpu_busy_percent(H) == 0);
   kosm_host_stop(H);
   printf("PASS GPU usage: device page %.2f%%, host %.2f%%, both idle at 0%%\n",
          (uint16_t)sample / 100.0, busy);
   return 0;
}

/* Known inputs on a local Metal device. Exercise invalid tokens directly
 * at the snapshot boundary, before any AS build can consume a result. */
static uint64_t
test_as_storage(struct kh_ctx *c, uint32_t id, uint32_t shape, uint32_t serial)
{
   uint64_t sizes = kh_x_geometry_sizes(H->device, shape, shape == KOSM_AS_INSTANCES ? 3 : 1);
   if (!sizes || (sizes >> 32) > 32768)
      fail("unexpected AS sizes for test");
   struct kosm_create_as_storage r = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_AS, KOSM_WORDS(r), 0),
      .id = id, .bytes = (uint32_t)sizes, .serial = serial, .token_slot = 31,
   };
   rput(SENT, &r, sizeof(r));
   ctx_read(SENT);
   struct kosm_value_slot *v = (void *)(c->block + c->values_offset);
   if (ctx_dead(c) || ld32(&v[31].serial) != serial || v[31].status || !v[31].value)
      fail("no AS token");
   return v[31].value;
}

static int
test_ray_query(void)
{
   setenv("KK_KOSM_RAY_QUERY", "1", 1);
   start_helper(true);
   struct kh_ctx *c = H->ctx[SENT];
   if (!(H->dp->caps.features & KOSM_FEATURE_RAY_QUERY))
      fail("ray tracing unavailable");
   const uint32_t short_query[] = {KOSM_HDR(KOSM_OP_QUERY_AS_SIZES, 3, 0), 30, 1};
   if (H->dp->caps.pad0 || kh_decode_ring(c, short_query, 3, 0) != KOSM_ERR_OP)
      fail("unexpected ray-query capability or record layout");
   struct kh_region *r = kh_region_get(c, 1);
   uint64_t triangle = test_as_storage(c, 1, KOSM_AS_TRIANGLES, 1);
   uint64_t box = test_as_storage(c, 2, KOSM_AS_BOXES, 2);
   uint64_t scene = test_as_storage(c, 3, KOSM_AS_INSTANCES, 3);
   uint64_t unbuilt = test_as_storage(c, 4, KOSM_AS_TRIANGLES, 4);
   struct test_instance {
      float transform[12];
      uint32_t options, mask, offset, user;
      uint64_t token;
   } *instances = (void *)(r->ptr + 8192);
   _Static_assert(sizeof(*instances) == 72, "test descriptor stride");
   instances[0].transform[0] = instances[0].transform[4] = instances[0].transform[8] = 1;
   instances[0].mask = 255;
   instances[0].token = triangle;
   instances[1] = instances[2] = instances[0];
   instances[1].token = box;

   struct {
      struct kosm_s_begin begin;
      struct kosm_s_build_geometry build[3];
      uint32_t end;
   } stream = {
      .begin.hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(struct kosm_s_begin), 0),
      .end = KOSM_HDR(KOSM_OP_S_END, 1, 0),
   };
   const uint32_t shapes[] = {KOSM_AS_TRIANGLES, KOSM_AS_BOXES, KOSM_AS_INSTANCES};
   for (unsigned i = 0; i < 3; i++) {
      stream.build[i] = (struct kosm_s_build_geometry){
         .hdr = KOSM_HDR(KOSM_OP_S_BUILD_AS, KOSM_WORDS(stream.build[i]), shapes[i]),
         .id = i + 1, .count = 1,
         .input = kosm_u64_make(r->gpu + (i == 2 ? 8192 : 4096)),
         .scratch = kosm_u64_make(r->gpu + 32768),
      };
   }
   stream.build[2].count = 3;
   region_write(SENT, 1, 0, (void *)&stream, sizeof(stream));
   if (!sentinel_ok())
      fail("building triangle, box and TLAS");
   struct kh_as_children *pinned = kh_obj_get(c, 3, KH_ACCELERATION_STRUCTURE)->as->children;
   if (!pinned || pinned->count != 3 || pinned->objects[0] != pinned->objects[2] ||
       pinned->objects[1]->as->token != box ||
       atomic_load(&pinned->objects[0]->as->refs) != 3)
      fail("TLAS did not retain all children");

   const uint32_t drop[] = {KOSM_HDR(KOSM_OP_DESTROY, 2, 1), 1};
   rput(SENT, drop, sizeof(drop));
   ctx_read(SENT);
   uint64_t replacement = test_as_storage(c, 1, KOSM_AS_TRIANGLES, 5);
   if (replacement == triangle || pinned->objects[0]->as->token != triangle)
      fail("AS token or retained allocation reused");

   /* Rebuild a scene with only inactive Vulkan instances. */
   for (unsigned i = 0; i < 3; i++)
      instances[i].token = KOSM_AS_INACTIVE;
   struct {
      struct kosm_s_begin begin;
      struct kosm_s_build_geometry build;
      uint32_t end;
   } one = {stream.begin, stream.build[2], stream.end};
   region_write(SENT, 1, 0, (void *)&one, sizeof(one));
   if (!sentinel_ok())
      fail("building an inactive TLAS");

   for (unsigned i = 0; i < 3; i++) {
      one.build = stream.build[i];
      one.build.count = 0;
      region_write(SENT, 1, 0, (void *)&one, sizeof(one));
      if (!sentinel_ok())
         fail("zero-count geometry build");
   }

   /* The new allocation at the same slot must itself be a valid built BLAS
    * when testing the stale generation. */
   one.build = stream.build[0];
   region_write(SENT, 1, 0, (void *)&one, sizeof(one));
   if (!sentinel_ok())
      fail("building replacement BLAS");

   void *pool = kh_x_pool_push();
   struct kh_batch batch = {.count = 1, .allocator = mtl_new_command_allocator(H->device)};
   batch.cmds[0] = mtl_new_command_buffer(H->device);
   mtl_begin_command_buffer(batch.cmds[0], batch.allocator);
   const uint64_t tokens[] = {box, triangle, unbuilt, scene, 0, box ^ (UINT64_C(1) << 60)};
   void *producer = NULL;
   for (unsigned i = 0; i < sizeof(tokens) / sizeof(tokens[0]); i++) {
      instances[0].token = replacement;
      instances[1] = instances[2] = instances[0];
      instances[1].token = tokens[i];
      instances[2].token = KOSM_AS_INACTIVE;
      if (i == 0) {
         /* A preceding Metal buffer in the same commit produces the
          * instance records. They do not exist at CPU encode time. */
         memcpy(r->ptr + 16384, instances, 3 * sizeof(*instances));
         memset(instances, 0, 3 * sizeof(*instances));
         producer = batch.cmds[0];
         void *enc = mtl_new_compute_command_encoder(producer);
         mtl_copy_from_buffer_to_buffer(enc, r->buffer, 16384, r->buffer, 8192,
                                       3 * sizeof(*instances));
         mtl_end_encoding(enc);
         mtl_release(enc);
         mtl_end_command_buffer(producer);
         batch.cmds[batch.count++] = mtl_new_command_buffer(H->device);
         mtl_begin_command_buffer(batch.cmds[1], batch.allocator);
      }
      void *staging = mtl_new_residency_set(H->device);
      struct kh_as_children *children = calloc(1, sizeof(*children) + 3 * sizeof(children->objects[0]));
      if (!children)
         fail("allocating test child list");
      uint32_t count = 3;
      void *snapshot = NULL;
      /* Each synchronous snapshot is a separate Metal submission. Its GPU
       * interval exists even when token validation later refuses the build. */
      pthread_mutex_lock(&H->gpu_history.lock);
      size_t previous = H->gpu_history.count;
      pthread_mutex_unlock(&H->gpu_history.lock);
      uint32_t err = kh_x_snapshot_instances(&c->q[0], &batch, r->buffer, 8192,
                                             &count, staging, children, &snapshot);
      pthread_mutex_lock(&H->gpu_history.lock);
      bool recorded = H->gpu_history.count == previous + 1;
      pthread_mutex_unlock(&H->gpu_history.lock);
      if (!recorded)
         fail("missing GPU interval for AS snapshot");
      if (i == 0) {
         if (err || !snapshot || count != 3 || children->count != 2)
            fail("valid multi-BLAS snapshot");
         /* Change the original after validation, before consuming the copy. */
         memset(instances, 0xff, 3 * sizeof(*instances));
         const struct test_instance *copy = mtl_get_contents(snapshot);
         if (copy[0].token != kh_x_as_id(kh_obj_get(c, 1, KH_ACCELERATION_STRUCTURE)->mtl) ||
             copy[1].token != kh_x_as_id(kh_obj_get(c, 2, KH_ACCELERATION_STRUCTURE)->mtl) ||
             copy[0].mask != 255 || copy[2].mask != 0 || !copy[2].token)
            fail("snapshot changed with guest input");
         memset(instances, 0, 3 * sizeof(*instances));
      } else if (err != KOSM_ERR_ID || snapshot) {
         fail("invalid instance token accepted");
      }
      free(children);
      mtl_release(staging);
   }
   mtl_end_command_buffer(batch.cmds[0]);
   mtl_release(batch.cmds[0]);
   mtl_release(producer);
   mtl_release(batch.allocator);
   kh_x_pool_drain(&pool);
   kosm_host_stop(H);
   puts("PASS ray-query snapshot, allocation generation, BLAS types and token validation");
   return 0;
}

/* ------------------------------------------------------------------------
 * Close (kosm_host_ring.c: ctx_detach, the closer thread)
 * ------------------------------------------------------------------------ */

/* A kernel record published without waiting for the drain. */
static void
kpub(const void *rec, uint32_t len)
{
   uint32_t idx = (uint32_t)(khead & (kring_size - 1));
   if (len > kring_size - idx)
      fail("kpub: the test's records must not wrap");
   WAIT("kernel ring room", khead - ld(&kb->kring_tail) + len <= kring_size);
   memcpy(kring + idx, rec, len);
   khead += len;
   atomic_store_explicit((_Atomic uint64_t *)&kb->kring_head, khead,
                         memory_order_release);
}

static void
ctx_open_rec(struct kosm_k_ctx_open *o, uint32_t index, uint64_t gpa, uint32_t serial)
{
   memset(o, 0, sizeof(*o));
   o->hdr = KOSM_OP_K_CTX_OPEN | KOSM_WORDS(*o) << 8 | index << 16;
   o->version = KOSM_VERSION;
   o->gpa.lo = (uint32_t)gpa;
   o->gpa.hi = (uint32_t)(gpa >> 32);
   o->size = 1u << 20;
   o->pid = 1000 + index;
   o->open_serial = serial;
   o->queues = 2;
   o->ring_offset = 64u << 10;
   o->ring_size = 64u << 10;
   o->compl_offset = 128u << 10;
   o->compl_count = 64;
   o->values_offset = 192u << 10;
   o->values_count = 1024;
   o->events_offset = 448u << 10;
   o->events_count = 64;
   o->regions_offset = 512u << 10;
   o->regions_count = 16;
   o->kind = KOSM_REGION_GUEST;
}

static void
region_rec(struct kosm_k_region_new *r, uint32_t index, uint32_t id, uint64_t gpa,
           uint32_t bytes)
{
   memset(r, 0, sizeof(*r));
   r->hdr = KOSM_OP_K_REGION_NEW | KOSM_WORDS(*r) << 8 | index << 16;
   r->region = id;
   r->serial = id;
   r->kind = KOSM_REGION_GUEST;
   r->flags = KOSM_REGION_STREAMS;
   r->size = bytes;
   r->where.lo = (uint32_t)gpa;
   r->where.hi = (uint32_t)(gpa >> 32);
}

/* A context at index with region 1 of bytes after its block, as the kernel
 * opens it (and waits for the drain). */
static struct kh_ctx *
ctx_open_at(uint32_t index, uint64_t gpa, uint32_t serial, uint32_t bytes)
{
   struct kosm_k_ctx_open o;
   ctx_open_rec(&o, index, gpa, serial);
   memset(ram + gpa, 0, o.size); /* a new block, as the kernel gives it */
   all_quiet();
   hc[index].head = 0;
   hc[index].dirty = false;
   kput_raw(&o, sizeof(o));
   struct kh_ctx *c = H->ctx[index];
   if (!c || c->open_serial != serial)
      fail("a test context was refused");
   struct kosm_k_region_new r;
   region_rec(&r, index, 1, gpa + (1u << 20), bytes);
   kput_raw(&r, sizeof(r));
   if (!kh_region_get(c, 1))
      fail("a test context's region was refused");
   return c;
}

static void
ctx_close_at(uint32_t index, uint32_t serial)
{
   struct kosm_k_ctx_close cl = {KOSM_OP_K_CTX_CLOSE | 2u << 8 | index << 16, serial};
   kput_raw(&cl, sizeof(cl));
   WAIT("closed", ld32(&kb->ctx[index].closed) == serial);
}

/* A ring record written and published, no kick. */
static void
rpub(uint32_t i, const void *rec, uint32_t len)
{
   struct kh_ctx *c = H->ctx[i];
   uint8_t *ring = c->block + c->ring_offset;
   memcpy(ring + (hc[i].head & (c->ring_size - 1)), rec, len);
   hc[i].head += len;
   hc[i].dirty = true;
   atomic_store_explicit((_Atomic uint64_t *)&c->hdr->ring_head, hc[i].head,
                         memory_order_release);
}

/* Stats from a thread of their own, as the app's reporter reads them. */
static _Atomic bool stats_stop;
static _Atomic uint64_t stats_reads;

static void *
stats_main(void *arg)
{
   (void)arg;
   while (!atomic_load(&stats_stop)) {
      struct kosm_host_stats st;
      kosm_host_stats(H, &st);
      atomic_fetch_add(&stats_reads, 1);
   }
   return NULL;
}

/* The ring thread decodes context X; a record of X names a region nobody
 * announced, so it drains the kernel ring again; that drain brings X's close
 * (or, reopen, a K_CTX_OPEN of X's index). The ring thread is held in the
 * pass's own drain (map_cb, a region of context Y) until the record is in
 * the ring, so the order is certain. Before the closer: X freed inside its
 * own decode, a use after free. */
static bool
close_nested_once(bool reopen, uint32_t sx)
{
   const uint32_t X = 7, Y = 8, sy = sx + 1, sr = sx + 2;
   const uint64_t xg = 64ull << 20, yg = 128ull << 20;
   ctx_open_at(X, xg, sx, 64u << 10);
   ctx_open_at(Y, yg, sy, 64u << 10);
   const uint64_t lines0 = atomic_load(&nested_lines);
   atomic_store(&held, false);
   atomic_store(&hold_release, false);
   atomic_store(&hold_region, 2);
   atomic_store(&hold_ctx, (int)Y);
   /* asleep in poll for 2 ms, no kick on the way (WAIT kicks): the next
    * pass starts at the kick below and sees both records */
   for (uint64_t t0 = now_ns(), since = 0;;) {
      if (now_ns() - t0 > WAIT_NS)
         hang();
      if (ld32(&H->dp->helper_sleeping) != 1)
         since = 0;
      else if (!since)
         since = now_ns();
      else if (now_ns() - since > 2000000)
         break;
      struct timespec ts = {0, 50000};
      nanosleep(&ts, NULL);
   }

   const struct kosm_create_library lib = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_LIBRARY, KOSM_WORDS(struct kosm_create_library),
                      KOSM_LIBRARY_METALLIB),
      .id = 1, .blob = {9, 0}, .size = 64,
   };
   rpub(X, &lib, sizeof(lib));
   struct kosm_k_region_new r;
   region_rec(&r, Y, 2, yg + (2u << 20), 64u << 10);
   kpub(&r, sizeof(r));
   kosm_host_kick(H);
   WAIT("the ring thread in the pass's drain", atomic_load(&held));
   if (reopen) {
      struct kosm_k_ctx_open o;
      memset(ram + xg + (4u << 20), 0, 1u << 20);
      ctx_open_rec(&o, X, xg + (4u << 20), sr);
      kpub(&o, sizeof(o));
   } else {
      struct kosm_k_ctx_close cl = {KOSM_OP_K_CTX_CLOSE | 2u << 8 | X << 16, sx};
      kpub(&cl, sizeof(cl));
   }
   atomic_store(&hold_release, true);
   WAIT("kernel ring drained", ld(&kb->kring_tail) == khead);
   atomic_store(&hold_ctx, -1);
   const bool hit = atomic_load(&nested_lines) == lines0 + 1;
   if (reopen) {
      WAIT("the new context", H->ctx[X] && H->ctx[X]->open_serial == sr);
      hc[X].head = 0;
      hc[X].dirty = false;
      if (!sentinel_ok())
         fail("the sentinel after a reopen");
      ctx_close_at(X, sr);
   } else {
      WAIT("closed", ld32(&kb->ctx[X].closed) == sx && !H->ctx[X]);
      if (!sentinel_ok())
         fail("the sentinel after a close");
   }
   ctx_close_at(Y, sy);
   return hit;
}

static void
test_close_nested(bool reopen)
{
   /* The pass could still start between the two records (a poll timeout
    * of the ring thread's at that moment): then the close comes in the
    * pass's own drain, and the test tries again. */
   for (uint32_t attempt = 1; attempt <= 8; attempt++) {
      if (close_nested_once(reopen, 1000 + attempt * 10)) {
         printf("PASS close in a nested drain of its own decode%s (attempt %u)\n",
                reopen ? " (reopen of the index)" : "", attempt);
         return;
      }
      fprintf(stderr, "close test: attempt %u missed the nested drain\n", attempt);
   }
   sleep(2); /* a sanitizer's report on the ring thread first */
   fail("the nested drain never brought the close (test order broken)");
}

/* Context X hands commits that keep the GPU busy, then closes with them
 * still running; the sentinel commits meanwhile. With the closer the
 * sentinel's commits complete while X's close waits; on the ring thread they
 * waited for it. */
static void
test_close_busy(void)
{
   const uint32_t X = 9;
   const uint64_t xg = 256ull << 20;
   const uint32_t bytes = 64u << 20, fill = bytes - 4096;
   struct kh_ctx *c = ctx_open_at(X, xg, 31, bytes);
   enum { FILLS = 60, COMMITS = 12 };
   struct {
      struct kosm_s_begin begin;
      uint32_t compute;
      struct kosm_s_fill_buffer fill[FILLS];
      uint32_t end_encoder, end;
   } stream = {
      .begin.hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(struct kosm_s_begin), 0),
      .compute = KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0),
      .end_encoder = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0),
      .end = KOSM_HDR(KOSM_OP_S_END, 1, 0),
   };
   for (unsigned i = 0; i < FILLS; i++)
      stream.fill[i] = (struct kosm_s_fill_buffer){
         .hdr = KOSM_HDR(KOSM_OP_S_FILL_BUFFER, KOSM_WORDS(struct kosm_s_fill_buffer), i),
         .dst = {1, 4096}, .length = fill,
      };
   _Static_assert(sizeof(stream) <= 4096, "the stream before the filled range");
   region_write(X, 1, 0, &stream, sizeof(stream));
   for (uint32_t n = 1; n <= COMMITS; n++) {
      uint32_t rec[6] = {KOSM_OP_COMMIT | 6u << 8, 0, n, 0, 1, 0};
      rput(X, rec, sizeof(rec));
   }
   ctx_consumed(X); /* every commit encoded and handed to Metal */
   const uint64_t done = ld(&c->q[0].done_upto);
   if (done >= COMMITS - 2)
      fail("the GPU finished the busy commits before the close (make them longer)");
   const uint64_t t0 = now_ns();
   struct kosm_k_ctx_close cl = {KOSM_OP_K_CTX_CLOSE | 2u << 8 | X << 16, 31};
   kpub(&cl, sizeof(cl));
   kosm_host_kick(H);
   /* the sentinel's commits, by hand: sentinel_ok waits for the kernel ring */
   struct kh_ctx *s = H->ctx[SENT];
   uint32_t during = 0;
   uint64_t worst = 0;
   while (ld32(&kb->ctx[X].closed) != 31) {
      if (now_ns() - t0 > WAIT_NS)
         hang();
      sent_commits++;
      uint32_t rec[6] = {KOSM_OP_COMMIT | 6u << 8, 0, (uint32_t)sent_commits,
                         (uint32_t)(sent_commits >> 32), 1, 0};
      const uint64_t a = now_ns();
      rput(SENT, rec, sizeof(rec));
      while (ld(&s->hdr->completed[0]) < sent_commits &&
             ld32(&kb->ctx[X].closed) != 31 && now_ns() - t0 < WAIT_NS)
         ;
      if (ld(&s->hdr->completed[0]) >= sent_commits &&
          ld32(&kb->ctx[X].closed) != 31) {
         during++;
         if (now_ns() - a > worst)
            worst = now_ns() - a;
      }
   }
   const double close_ms = (now_ns() - t0) / 1e6;
   WAIT("kernel ring drained", ld(&kb->kring_tail) == khead);
   WAIT("the sentinel's last commit", ld(&s->hdr->completed[0]) >= sent_commits);
   ctx_consumed(SENT);
   if (!sentinel_ok())
      fail("the sentinel after a busy close");
   printf("close with %llu of %u commits running: closed after %.1f ms, "
          "%u sentinel commits meanwhile, longest %.3f ms\n",
          (unsigned long long)(COMMITS - done), COMMITS, close_ms, during, worst / 1e6);
   if (during < 3)
      fail("the sentinel stood still while a close waited for its commits");
   puts("PASS close with commits running beside a context that commits");
}

/* close [nested] [reopen] [busy] [lives]: those parts, all without one */
static int
test_close(int argc, char **argv)
{
   bool want[4] = {argc == 0, argc == 0, argc == 0, argc == 0};
   static const char *const names[4] = {"nested", "reopen", "busy", "lives"};
   for (int i = 0; i < argc; i++)
      for (int k = 0; k < 4; k++)
         if (!strcmp(argv[i], names[k]))
            want[k] = true;
   /* the nested test counts the helper's INFO line */
   if (log_level < KOSM_HOST_LOG_INFO)
      log_level = KOSM_HOST_LOG_INFO;
   start_helper(true);
   pthread_t st;
   if (pthread_create(&st, NULL, stats_main, NULL))
      fail("no stats thread");
   if (want[0])
      test_close_nested(false);
   if (want[1])
      test_close_nested(true);
   if (want[2])
      test_close_busy();
   /* many short lives with the stats reader beside them */
   for (uint32_t n = 0; want[3] && n < 200; n++) {
      ctx_open_at(10 + n % 4, (512ull << 20) + (n % 4) * (8ull << 20), 100 + n, 64u << 10);
      if (n >= 3)
         ctx_close_at(10 + (n - 3) % 4, 100 + n - 3);
   }
   for (uint32_t n = 197; want[3] && n < 200; n++)
      ctx_close_at(10 + n % 4, 100 + n);
   atomic_store(&stats_stop, true);
   pthread_join(st, NULL);
   if (want[3])
      printf("PASS 200 opens and closes beside %llu stats reads\n",
             (unsigned long long)atomic_load(&stats_reads));
   if (!sentinel_ok())
      fail("the sentinel at the end");
   kosm_host_stop(H);
   return 0;
}

/* closex [side|timeout|stop|reopen|late|twice]: the closer thread's harder
 * cases (from the review of 2026-12-13, w2-close-review.md finding 7), one
 * helper each; without a name every case in a process of its own. */

static _Atomic bool sx_stop;
static _Atomic uint64_t sx_reads, sx_back, sx_worst;

/* a stats reader that looks whether encode_cpu_ns ever goes back */
static void *
sx_main(void *arg)
{
   (void)arg;
   uint64_t last = 0;
   while (!atomic_load(&sx_stop)) {
      struct kosm_host_stats st;
      kosm_host_stats(H, &st);
      atomic_fetch_add(&sx_reads, 1);
      if (st.encode_cpu_ns < last) {
         atomic_fetch_add(&sx_back, 1);
         if (last - st.encode_cpu_ns > atomic_load(&sx_worst))
            atomic_store(&sx_worst, last - st.encode_cpu_ns);
      }
      last = st.encode_cpu_ns;
   }
   return NULL;
}

/* commits that keep the GPU busy, as test_close_busy hands them */
static void
x_busy(uint32_t X, uint32_t commits)
{
   enum { FILLS = 60 };
   const uint32_t bytes = 64u << 20, fill = bytes - 4096;
   struct {
      struct kosm_s_begin begin;
      uint32_t compute;
      struct kosm_s_fill_buffer fill[FILLS];
      uint32_t end_encoder, end;
   } stream = {
      .begin.hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(struct kosm_s_begin), 0),
      .compute = KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0),
      .end_encoder = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0),
      .end = KOSM_HDR(KOSM_OP_S_END, 1, 0),
   };
   for (unsigned i = 0; i < FILLS; i++)
      stream.fill[i] = (struct kosm_s_fill_buffer){
         .hdr = KOSM_HDR(KOSM_OP_S_FILL_BUFFER, KOSM_WORDS(struct kosm_s_fill_buffer), i),
         .dst = {1, 4096}, .length = fill,
      };
   region_write(X, 1, 0, &stream, sizeof(stream));
   for (uint32_t n = 1; n <= commits; n++) {
      uint32_t rec[6] = {KOSM_OP_COMMIT | 6u << 8, 0, n, 0, 1, 0};
      rput(X, rec, sizeof(rec));
   }
   ctx_consumed(X);
}

static void
x_close_pub(uint32_t index, uint32_t serial)
{
   struct kosm_k_ctx_close cl = {KOSM_OP_K_CTX_CLOSE | 2u << 8 | index << 16, serial};
   kpub(&cl, sizeof(cl));
}

static double
x_ms(uint64_t t0)
{
   return (now_ns() - t0) / 1e6;
}

/* Four closes in the closer's list at once: A busy (12 commits), D busy (3),
 * B idle, then C idle handed while A and D still wait. B and C must be closed
 * while A still waits. */
static void
x_side(void)
{
   const uint32_t A = 20, B = 21, C = 22, D = 23;
   const uint64_t g = 1ull << 30;
   pthread_t st;
   if (pthread_create(&st, NULL, sx_main, NULL))
      fail("no stats thread");
   for (uint32_t round = 0; round < 3; round++) {
      const uint32_t s = 200 + round * 10;
      struct kh_ctx *a = ctx_open_at(A, g, s + 1, 64u << 20);
      ctx_open_at(B, g + (128ull << 20), s + 2, 64u << 10);
      ctx_open_at(C, g + (160ull << 20), s + 3, 64u << 10);
      ctx_open_at(D, g + (192ull << 20), s + 4, 64u << 20);
      x_busy(D, 3);
      x_busy(A, 12);
      const uint64_t done = ld(&a->q[0].done_upto);
      const uint64_t t0 = now_ns();
      x_close_pub(A, s + 1);
      x_close_pub(D, s + 4);
      x_close_pub(B, s + 2);
      kosm_host_kick(H);
      WAIT("B closed", ld32(&kb->ctx[B].closed) == s + 2);
      const double tb = x_ms(t0);
      const bool a_at_b = ld32(&kb->ctx[A].closed) != s + 1;
      x_close_pub(C, s + 3);
      kosm_host_kick(H);
      WAIT("C closed", ld32(&kb->ctx[C].closed) == s + 3);
      const double tc = x_ms(t0);
      const bool a_at_c = ld32(&kb->ctx[A].closed) != s + 1;
      WAIT("D closed", ld32(&kb->ctx[D].closed) == s + 4);
      const double td = x_ms(t0);
      const bool a_at_d = ld32(&kb->ctx[A].closed) != s + 1;
      WAIT("A closed", ld32(&kb->ctx[A].closed) == s + 1);
      const double ta = x_ms(t0);
      WAIT("kernel ring drained", ld(&kb->kring_tail) == khead);
      printf("side %u: A had %llu of 12 done; closed after ms: B %.2f C %.2f D %.2f A %.2f; "
             "A still closing at B %d, at C %d, at D %d\n",
             round, (unsigned long long)done, tb, tc, td, ta, a_at_b, a_at_c, a_at_d);
      if (!a_at_b || !a_at_c)
         fail("an idle close waited behind a busy one");
      if (!sentinel_ok())
         fail("the sentinel after the closes");
   }
   atomic_store(&sx_stop, true);
   pthread_join(st, NULL);
   printf("stats: %llu reads, encode_cpu_ns went back %llu times, most %llu ns\n",
          (unsigned long long)atomic_load(&sx_reads),
          (unsigned long long)atomic_load(&sx_back),
          (unsigned long long)atomic_load(&sx_worst));
   if (atomic_load(&sx_back))
      fail("encode_cpu_ns went back during a close");
   puts("PASS closes side by side, encode_cpu_ns never back");
   kosm_host_stop(H);
}

/* A commit that never completes (its queue waits for an event nobody
 * signals): the close must take its 2 s, other contexts must live and close
 * meanwhile, and the helper must stand afterwards and stop. */
static void
x_timeout(void)
{
   const uint32_t T = 24, D = 25;
   const uint64_t g = 2ull << 30;
   struct kh_ctx *t = ctx_open_at(T, g, 301, 64u << 10);
   uint32_t stream[3] = {KOSM_OP_S_BEGIN | 2u << 8, 0, KOSM_OP_S_END | 1u << 8};
   region_write(T, 1, 0, stream, sizeof(stream));
   struct kosm_create_sync cs = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_SYNC, KOSM_WORDS(struct kosm_create_sync), KOSM_SYNC_EVENT),
      .id = 5,
   };
   rput(T, &cs, sizeof(cs));
   struct kosm_queue_event qe = {
      .hdr = KOSM_HDR(KOSM_OP_QUEUE_WAIT, KOSM_WORDS(struct kosm_queue_event), 0),
      .event = 5, .value = {1, 0},
   };
   rput(T, &qe, sizeof(qe));
   uint32_t rec[6] = {KOSM_OP_COMMIT | 6u << 8, 0, 1, 0, 1, 0};
   rput(T, rec, sizeof(rec));
   ctx_consumed(T);
   usleep(50000);
   if (atomic_load(&t->refused))
      fail("the waiting context was refused");
   if (ld(&t->q[0].done_upto) != 0)
      fail("the commit behind the wait completed");
   const uint64_t t0 = now_ns();
   x_close_pub(T, 301);
   kosm_host_kick(H);
   uint32_t lives = 0;
   double worst = 0;
   while (ld32(&kb->ctx[T].closed) != 301) {
      if (now_ns() - t0 > WAIT_NS)
         hang();
      const uint64_t a = now_ns();
      ctx_open_at(D, g + (64ull << 20), 400 + lives, 64u << 10);
      ctx_close_at(D, 400 + lives);
      if (x_ms(a) > worst)
         worst = x_ms(a);
      lives++;
   }
   const double ms = x_ms(t0);
   printf("timeout: closed after %.1f ms; %u other lives opened and closed meanwhile, "
          "longest %.2f ms\n", ms, lives, worst);
   if (ms < 1900)
      fail("a close with a commit running ended before its time");
   if (lives < 10)
      fail("other closes waited behind the one that waits its 2 s");
   for (unsigned i = 0; i < 20; i++) {
      if (!sentinel_ok())
         fail("the sentinel after a timed-out close");
      usleep(20000);
   }
   puts("PASS a close over its time, others beside it");
   /* t is kept by the helper (WARN line): does a completion still come? */
   for (unsigned i = 0; i < 20 && !ld(&t->q[0].done_upto); i++)
      usleep(50000);
   printf("timeout: done_upto of the kept context 1 s later: %llu\n",
          (unsigned long long)ld(&t->q[0].done_upto));
   const uint64_t s0 = now_ns();
   kosm_host_stop(H);
   printf("stop after it: %.1f ms\n", x_ms(s0));
}

/* kosm_host_stop with a close handed on and its commits running. */
static void
x_stop(void)
{
   const uint32_t S = 26;
   struct kh_ctx *s = ctx_open_at(S, 3ull << 30, 601, 64u << 20);
   x_busy(S, 12);
   const uint64_t done = ld(&s->q[0].done_upto);
   x_close_pub(S, 601);
   kosm_host_kick(H);
   WAIT("kernel ring drained", ld(&kb->kring_tail) == khead);
   const bool closed_before = ld32(&kb->ctx[S].closed) == 601;
   const uint64_t t0 = now_ns();
   kosm_host_stop(H);
   printf("stop: %llu of 12 done at the close; closed before stop %d; stop took %.1f ms; "
          "closed after stop %d\n", (unsigned long long)done, closed_before, x_ms(t0),
          ld32(&kb->ctx[S].closed) == 601);
   puts("PASS stop with a close pending");
}

/* A reopen of an index whose context has commits running: the new context's
 * kernel lines must stay as it opened them while the old one's commits
 * complete. */
static void
x_reopen(void)
{
   const uint32_t R = 27;
   const uint64_t g = (3ull << 30) + (256ull << 20);
   for (uint32_t round = 0; round < 3; round++) {
      const uint32_t s = 700 + round * 10;
      struct kh_ctx *old = ctx_open_at(R, g, s + 1, 64u << 20);
      x_busy(R, 12);
      const uint64_t done = ld(&old->q[0].done_upto);
      struct kh_ctx *c = ctx_open_at(R, g + (128ull << 20), s + 2, 64u << 10);
      const struct kosm_kernel_ctx *k = &kb->ctx[R];
      uint32_t dirty = 0;
      const uint64_t t0 = now_ns();
      while (x_ms(t0) < 700) {
         if (ld(&k->completed[0]) || ld(&k->consumed) || ld(&k->free_done) ||
             ld32(&k->state) != KOSM_STATE_OK || ld32(&k->closed) ||
             ld(&c->hdr->completed[0]) || ld(&c->hdr->compl_head))
            dirty++;
         usleep(200);
      }
      printf("reopen %u: old had %llu of 12 done; new lines dirty in %u looks "
             "(completed %llu consumed %llu free_done %llu state %u closed %u)\n",
             round, (unsigned long long)done, dirty,
             (unsigned long long)ld(&k->completed[0]), (unsigned long long)ld(&k->consumed),
             (unsigned long long)ld(&k->free_done), ld32(&k->state), ld32(&k->closed));
      if (dirty)
         fail("the old context wrote the new one's lines");
      uint32_t stream[3] = {KOSM_OP_S_BEGIN | 2u << 8, 0, KOSM_OP_S_END | 1u << 8};
      region_write(R, 1, 0, stream, sizeof(stream));
      uint32_t rec[6] = {KOSM_OP_COMMIT | 6u << 8, 0, 1, 0, 1, 0};
      rput(R, rec, sizeof(rec));
      WAIT("the new context's commit", ld(&k->completed[0]) == 1);
      ctx_consumed(R);
      ctx_close_at(R, s + 2);
      if (!sentinel_ok())
         fail("the sentinel after a reopen with commits running");
   }
   puts("PASS reopen with commits running");
   kosm_host_stop(H);
}

/* GPU work that runs longer than 2 s in all but never 2 s without a
 * completion: the close waits for all of it (the limit counts from the last
 * completion), so the regions go back only once the GPU let go of them, and
 * nothing is kept. Then stop. (Before: closed at 2 s with half of the work
 * still running, and the late completions reached the freed host.) */
static void
x_late(void)
{
   const uint32_t L = 28;
   struct kh_ctx *l = ctx_open_at(L, 1ull << 30, 801, 64u << 20);
   x_busy(L, 110);
   const uint64_t done = ld(&l->q[0].done_upto);
   const uint64_t t0 = now_ns();
   x_close_pub(L, 801);
   kosm_host_kick(H);
   WAIT("closed", ld32(&kb->ctx[L].closed) == 801);
   const double ms = x_ms(t0);
   const uint64_t at_close = ld(&kb->ctx[L].completed[0]);
   printf("late: %llu of 110 done at the close record, closed after %.1f ms with %llu "
          "completed\n", (unsigned long long)done, ms, (unsigned long long)at_close);
   if (at_close != 110)
      fail("closed while commits still ran");
   if (ms < 2000)
      puts("late: the GPU finished within 2 s, the limit was not tried (more commits needed)");
   if (atomic_load(&kept_lines))
      fail("a context was kept although its commits completed");
   kosm_host_stop(H);
   puts("PASS a close waits for work that runs, not 2 s from the close");
}

/* A second K_CTX_CLOSE for an index whose close is still with the closer
 * (a kernel fault): no early closed (finding 5). */
static void
x_twice(void)
{
   const uint32_t X = 29;
   for (uint32_t round = 0; round < 3; round++) {
      const uint32_t s = 900 + round * 10;
      struct kh_ctx *x = ctx_open_at(X, (1ull << 30) + (256ull << 20), s, 64u << 20);
      x_busy(X, 12);
      x_close_pub(X, s);
      x_close_pub(X, s);
      kosm_host_kick(H);
      WAIT("kernel ring drained", ld(&kb->kring_tail) == khead);
      (void)x;
      const uint64_t done = ld(&kb->ctx[X].completed[0]);
      const bool early = ld32(&kb->ctx[X].closed) == s;
      printf("twice %u: after both records %llu of 12 completed, closed %d\n", round,
             (unsigned long long)done, early);
      if (early && done < 12)
         fail("a second close of a closing index was answered before the first");
      WAIT("closed", ld32(&kb->ctx[X].closed) == s);
      if (ld(&kb->ctx[X].completed[0]) != 12)
         fail("closed before its commits completed");
      if (!sentinel_ok())
         fail("the sentinel after a second close");
   }
   kosm_host_stop(H);
   puts("PASS a second close of a closing index waits for the first");
}

static int
test_closex(int argc, char **argv)
{
   static const char *const names[] = {"side", "timeout", "stop", "reopen", "late", "twice"};
   if (argc == 0) {
      for (unsigned i = 0; i < sizeof(names) / sizeof(names[0]); i++) {
         fflush(stdout);
         pid_t pid = fork();
         if (pid == 0) {
            execl(self, self, "closex", names[i], (char *)NULL);
            _exit(127);
         }
         int st = 0;
         if (pid < 0 || waitpid(pid, &st, 0) != pid || !WIFEXITED(st) || WEXITSTATUS(st))
            fail(names[i]);
      }
      return 0;
   }
   if (argc != 1)
      fail("closex side|timeout|stop|reopen|late|twice");
   if (log_level < KOSM_HOST_LOG_INFO)
      log_level = KOSM_HOST_LOG_INFO;
   start_helper(true);
   if (!strcmp(argv[0], "side"))
      x_side();
   else if (!strcmp(argv[0], "timeout"))
      x_timeout();
   else if (!strcmp(argv[0], "stop"))
      x_stop();
   else if (!strcmp(argv[0], "reopen"))
      x_reopen();
   else if (!strcmp(argv[0], "late"))
      x_late();
   else if (!strcmp(argv[0], "twice"))
      x_twice();
   else
      fail("closex side|timeout|stop|reopen|late|twice");
   return 0;
}

/* pipeline-quit: an encode thread of a closing context waits for a build
 * that takes its time (finding 3 of the close review; a CS2 compile took
 * 10 to 15 s): kosm_host_pipeline_get_unless ends that wait once the
 * context is refused, the build goes on alone; kosm_host_pipeline_get still
 * waits for it. */
extern uint32_t kosm_host_pipeline_test_hold_ms;
static _Atomic bool pq_quit;
static uint64_t pq_took;
static void *pq_result = (void *)1;

static void *
pq_main(void *arg)
{
   const uint64_t t0 = now_ns();
   pq_result = kosm_host_pipeline_get_unless(arg, &pq_quit);
   pq_took = now_ns() - t0;
   return NULL;
}

static int
test_pipeline_quit(void)
{
   start_helper(false);
   kosm_host_pipeline_test_hold_ms = 1500;
   struct kosm_create_render_pipeline rec;
   memset(&rec, 0, sizeof(rec));
   struct kosm_host_pipeline *pl = kosm_host_pipeline_render(H->pipelines, &rec, NULL, NULL);
   pthread_t t;
   if (pthread_create(&t, NULL, pq_main, pl))
      fail("no waiter thread");
   usleep(100000);
   const uint64_t q0 = now_ns();
   atomic_store(&pq_quit, true);
   pthread_join(t, NULL);
   const double after = (now_ns() - q0) / 1e6;
   printf("pipeline-quit: the waiter left %.1f ms after the refusal (%.1f ms in all), got %p\n",
          after, pq_took / 1e6, pq_result);
   if (pq_result || after > 100)
      fail("the wait for a build did not end at the refusal");
   const uint64_t t0 = now_ns();
   void *r = kosm_host_pipeline_get(pl);
   const double whole = (now_ns() - t0) / 1e6;
   printf("pipeline-quit: a plain get waited %.1f ms more for the build's end, got %p\n", whole, r);
   if (whole < 1000)
      fail("the build did not take its time (test broken)");
   kosm_host_pipeline_release(pl);
   kosm_host_pipeline_test_hold_ms = 0;
   kosm_host_stop(H);
   puts("PASS a wait for a pipeline build ends when its context is refused");
   return 0;
}

int
main(int argc, char **argv)
{
   if (argc < 2)
      fail("run|split|fuzz|child|one|min ... (see the file's head)");
   uint32_t n = sizeof(self);
   if (_NSGetExecutablePath(self, &n))
      fail("no path to self");
   const char *lv = getenv("KOSM_FUZZ_LOG");
   if (lv)
      log_level = atoi(lv);
   if (!strcmp(argv[1], "gpu-busy"))
      return test_gpu_busy();
   if (!strcmp(argv[1], "ray-query"))
      return test_ray_query();
   if (!strcmp(argv[1], "pipeline-quit"))
      return test_pipeline_quit();
   if (!strcmp(argv[1], "closex"))
      return test_closex(argc - 2, argv + 2);
   if (!strcmp(argv[1], "close"))
      return test_close(argc - 2, argv + 2);
   if (!strcmp(argv[1], "run"))
      return cmd_run(argc - 2, argv + 2);
   if (!strcmp(argv[1], "split"))
      return cmd_split(argc - 2, argv + 2);
   if (!strcmp(argv[1], "fuzz"))
      return cmd_fuzz(argc - 2, argv + 2);
   if (!strcmp(argv[1], "child"))
      return cmd_child(argc - 2, argv + 2);
   if (!strcmp(argv[1], "one"))
      return cmd_one(argc - 2, argv + 2);
   if (!strcmp(argv[1], "min"))
      return cmd_min(argc - 2, argv + 2);
   fail("unknown command");
}
