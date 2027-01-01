/*
 * Copyright 2027 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Optional, host-only observations. Included by kosm_host_ring.c.
 */
_Static_assert(sizeof(struct kosm_host_lens_row) == 96, "Lens row ABI");

/* Each commit has a reference of its own until all its parts have
 * completed, even after a timeout, a switch to light or host teardown. */
static void
lens_put_counters(struct kh_lens_counters *p)
{
   if (p && atomic_fetch_sub_explicit(&p->refs, 1, memory_order_acq_rel) == 1) {
      if (p->heap)
         mtl_release(p->heap);
      free(p);
   }
}

static void
lens_stop(struct kosm_host *h)
{
   struct kh_lens_counters *pool[KH_LENS_HEAPS];
   os_unfair_lock_lock(&h->lens.lock);
   memcpy(pool, h->lens.pool, sizeof(pool));
   memset(h->lens.pool, 0, sizeof(pool));
   os_unfair_lock_unlock(&h->lens.lock);
   for (unsigned i = 0; i < KH_LENS_HEAPS; i++)
      lens_put_counters(pool[i]);
}

__attribute__((visibility("default"))) void
kosm_host_lens_set(struct kosm_host *h, uint32_t level, uint32_t pid)
{
   if (h) {
      uint64_t config = level && level <= KOSM_HOST_LENS_DEEP ? (uint64_t)pid << 32 | level : 0;
      uint64_t old = atomic_exchange_explicit(&h->lens.config, config, memory_order_relaxed);
      if ((uint32_t)old == KOSM_HOST_LENS_DEEP && (uint32_t)config != KOSM_HOST_LENS_DEEP)
         lens_stop(h);
   }
}

static void
lens_put(struct kh_lens *l, const struct kosm_host_lens_row *row)
{
   l->rows[(l->head + l->count) % KH_LENS_ROWS] = *row;
   if (l->count == KH_LENS_ROWS) {
      l->head = (l->head + 1) % KH_LENS_ROWS;
      l->lost++;
   } else {
      l->count++;
   }
}

void
kh_lens_push(struct kosm_host *h, const struct kosm_host_lens_row *row)
{
   os_unfair_lock_lock(&h->lens.lock);
   lens_put(&h->lens, row);
   os_unfair_lock_unlock(&h->lens.lock);
}

__attribute__((visibility("default"))) uint32_t
kosm_host_lens_read(struct kosm_host *h, struct kosm_host_lens_row *rows,
                    uint32_t most, uint64_t *lost)
{
   if (!h) {
      if (lost)
         *lost = 0;
      return 0;
   }
   struct kh_lens *l = &h->lens;
   os_unfair_lock_lock(&l->lock);
   uint32_t n = !rows ? 0 : most < l->count ? most : l->count;
   if (n) {
      uint32_t first = KH_LENS_ROWS - l->head;
      if (first > n)
         first = n;
      memcpy(rows, l->rows + l->head, first * sizeof(*rows));
      if (n > first)
         memcpy(rows + first, l->rows, (n - first) * sizeof(*rows));
      l->head = (l->head + n) % KH_LENS_ROWS;
      l->count -= n;
   }
   if (lost)
      *lost = l->lost;
   os_unfair_lock_unlock(&l->lock);
   return n;
}

/* The ring thread owns the table. The answer may be on another thread
 * long after the producer or even the context at its index has gone. */
static void
lens_show(struct kosm_host *h, const struct kosm_k_show_wait *w, uint64_t seq, uint32_t mapping)
{
   struct kosm_host_lens_row r = {.kind = KOSM_HOST_LENS_SHOW, .a = seq, .b = mapping};
   r.t[0] = kh_now_ns();
   if (w && w->wait_ctx < KOSM_MAX_CONTEXTS && w->wait_queue < KOSM_MAX_QUEUES) {
      struct kh_ctx *c = h->ctx[w->wait_ctx];
      r.ctx = w->wait_ctx;
      r.queue = w->wait_queue;
      r.open_serial = w->wait_open_serial;
      r.commit_no = kosm_u64_get(w->wait_commit_no);
      if (c && c->open_serial == r.open_serial)
         r.pid = c->pid;
   }
   os_unfair_lock_lock(&h->lens.lock);
   h->lens.shows[seq % KH_LENS_SHOWS] = r;
   lens_put(&h->lens, &r);
   os_unfair_lock_unlock(&h->lens.lock);
}

static void
lens_shown(struct kosm_host *h, uint64_t seq, bool shown)
{
   uint64_t now = kh_now_ns();
   os_unfair_lock_lock(&h->lens.lock);
   struct kosm_host_lens_row r = h->lens.shows[seq % KH_LENS_SHOWS];
   if (r.a != seq)
      r = (struct kosm_host_lens_row){.a = seq};
   r.kind = KOSM_HOST_LENS_SHOWN;
   r.t[0] = now;
   r.b = shown;
   lens_put(&h->lens, &r);
   os_unfair_lock_unlock(&h->lens.lock);
}

void
kh_lens_skip(struct kh_ctx *c, uint32_t queue, uint64_t no, uint32_t op,
             uint32_t reason, uint32_t id, uint32_t count)
{
   if (!kh_lens_config(c->host))
      return;
   struct kosm_host_lens_row r = kh_lens_row(c, queue, no, KOSM_HOST_LENS_SKIP);
   r.t[0] = kh_now_ns();
   r.what = reason;
   r.op = op;
   r.a = id;
   r.b = count;
   kh_lens_push(c->host, &r);
}

static uint64_t
lens_ns(double seconds)
{
   return seconds > 0 && seconds < 0x1p64 / 1e9 ? (uint64_t)(seconds * 1e9) : 0;
}

/* Newest submissions first, across all queues of one context. A commit
 * submitted in parts has one entry which moves up with each part. Only
 * the snapshot is shared. No lock is held across Metal or the log hook. */
static void
lens_unlink(struct kh_lens_pending *p)
{
   if (p->link) {
      *p->link = p->next;
      if (p->next)
         p->next->link = p->link;
      p->link = NULL;
   }
}

static void
lens_track(struct kh_queue *q, struct kh_lens_commit *l, uint64_t submit)
{
   struct kh_lens_pending *p = &l->pending;
   lens_unlink(p);
   p->summary = (struct kh_lens_summary){
      .no = l->no, .submit = submit, .queue = q->index, .flags = l->flags,
      .streams = l->streams, .pipeline = l->pipeline, .renders = l->renders,
      .dispatches = l->dispatches, .parts = l->parts,
   };
   p->link = &q->ctx->lens_pending;
   p->next = *p->link;
   if (p->next)
      p->next->link = &p->next;
   *p->link = p;
}

void
kh_lens_prefix(struct kh_queue *q, struct kh_lens_commit *l, uint64_t submit)
{
   os_unfair_lock_lock(&q->ctx->lens_lock);
   lens_track(q, l, submit);
   os_unfair_lock_unlock(&q->ctx->lens_lock);
}

/* Once per context. Include the failing submission even if another queue
 * has more than sixteen newer ones. The caller owns the context or holds
 * callbacks and checked gone before leaving compl_lock. */
static void
lens_report(struct kh_ctx *c, const char *reason, uint32_t error,
            const struct kh_lens_pending *failed)
{
   if (!kh_lens_config(c->host))
      return;
   struct kh_lens_summary last[16];
   uint32_t n = 0;
   os_unfair_lock_lock(&c->lens_lock);
   if (!c->lens_logged) {
      if (failed && failed->link)
         last[n++] = failed->summary;
      for (struct kh_lens_pending *p = c->lens_pending; p && n < 16; p = p->next)
         if (p != failed)
            last[n++] = p->summary;
      c->lens_logged = n != 0;
   }
   os_unfair_lock_unlock(&c->lens_lock);
   for (uint32_t i = 0; i < n; i++) {
      const struct kh_lens_summary *s = &last[i];
      kh_log(c->host, KOSM_HOST_LOG_WARN,
             "lens: %s error=%u ctx=%u serial=%u pid=%u queue=%u commit=%llu "
             "submit_ns=%llu flags=%#x streams=%u parts=%u renders=%u dispatches=%u pipeline=%u",
             reason, error, c->index, c->open_serial, c->pid, s->queue,
             (unsigned long long)s->no, (unsigned long long)s->submit,
             s->flags, s->streams, s->parts, s->renders, s->dispatches, s->pipeline);
   }
}

/* Parts can complete in any order, even while the next one is encoded.
 * Their callbacks carry their own immutable ordinal and submission time. */
void
kh_lens_part(struct kh_queue *q, uint64_t no, uint32_t part, uint64_t submit,
             uint32_t error, double start, double end)
{
   if (!submit || !kh_lens_config(q->ctx->host))
      return;
   if (error)
      lens_report(q->ctx, "part", error, &q->fb[no % KH_WINDOW].lens->pending);
   struct kosm_host_lens_row r = kh_lens_row(q->ctx, q->index, no, KOSM_HOST_LENS_PART);
   r.t[2] = submit;
   r.t[3] = lens_ns(start);
   r.t[4] = lens_ns(end);
   r.what = part;
   r.a = error;
   kh_lens_push(q->ctx->host, &r);
}

void
kh_lens_submit(struct kh_queue *q, uint64_t first, uint32_t n)
{
   if (!kh_lens_config(q->ctx->host))
      return;
   uint64_t now = kh_now_ns();
   os_unfair_lock_lock(&q->ctx->lens_lock);
   for (uint32_t i = 0; i < n; i++) {
      struct kh_lens_commit *l = q->fb[(first + i) % KH_WINDOW].lens;
      if (l) {
         l->submit = now;
         lens_track(q, l, now);
      }
   }
   os_unfair_lock_unlock(&q->ctx->lens_lock);
}

/* The M6 took only 32 heaps, even small ones. Leave room for guest
 * queries. Never block a queue waiting for a heap: it might itself be
 * keeping another queue from finishing. A slot Metal refused stays empty
 * until the next deep run, so there is no storm of allocation attempts. */
struct kh_lens_counters *
kh_lens_take(struct kosm_host *h)
{
   struct kh_lens *l = &h->lens;
   struct kh_lens_counters *p = NULL;
   bool create = false;
   os_unfair_lock_lock(&l->lock);
   if ((uint32_t)kh_lens_config(h) == KOSM_HOST_LENS_DEEP) {
      for (uint32_t i = 0; i < KH_LENS_HEAPS; i++) {
         p = l->pool[i];
         if (!p) {
            p = l->pool[i] = calloc(1, sizeof(*p));
            if (p) {
               atomic_init(&p->refs, 2);
               create = true;
            }
            break;
         }
         if (atomic_load_explicit(&p->refs, memory_order_acquire) == 1) {
            atomic_fetch_add_explicit(&p->refs, 1, memory_order_relaxed);
            break;
         }
         p = NULL;
      }
   }
   os_unfair_lock_unlock(&l->lock);
   if (!p)
      return NULL;
   if (create)
      p->heap = kh_x_new_counter_heap(h->device, 3 * KH_LENS_PASSES);
   if (!p->heap) {
      lens_put_counters(p);
      return NULL;
   }
   if (p->count)
      kh_x_lens_reset(p->heap, 3 * p->count);
   p->count = 0;
   return p;
}

/* Only after the last callback, including prefixes and early parts.
 * Resolve on the CPU and count missing measurements on the COMMIT. */
static uint32_t
lens_resolve(struct kosm_host *h, const struct kosm_host_lens_row *commit,
             struct kh_lens_counters *p)
{
   uint64_t ns[3 * KH_LENS_PASSES];
   if (!kh_x_lens_resolve(p->heap, 3 * p->count, ns))
      return 0;
   uint32_t measured = 0;
   for (uint32_t i = 0; i < p->count; i++) {
      const struct kh_lens_pass *pass = &p->pass[i];
      struct kosm_host_lens_row r = *commit;
      r.kind = KOSM_HOST_LENS_PASS;
      r.what = i << 8 | pass->kind;
      r.op = pass->overlap ? KOSM_HOST_LENS_PASS_OVERLAP : 0;
      r.a = pass->hash;
      r.b = (uint64_t)pass->width << 48 | (uint64_t)pass->height << 32 | pass->draws;
      r.t[0] = ns[pass->start];
      r.t[1] = pass->kind == KOSM_HOST_LENS_RENDER ? ns[3 * i + 1] : 0;
      r.t[2] = ns[3 * i + 2];
      if (!r.t[0] || r.t[2] < r.t[0])
         continue;
      if (r.t[1] < r.t[0] || r.t[1] > r.t[2])
         r.t[1] = 0;
      kh_lens_push(h, &r);
      measured++;
   }
   return measured;
}

/* All parts are back. callbacks holds the closer, done_upto still holds the
 * feedback slots. No host lock or Metal call under compl_lock. A refused
 * queue may skip work arbitrarily far beyond the feedback window. */
static void
lens_complete(struct kh_queue *q, uint64_t no, struct kh_lens_commit *l,
              bool gone, uint32_t error, double start, double end)
{
   struct kh_ctx *c = q->ctx;
   uint64_t config = gone ? 0 : kh_lens_config(c->host);
   struct kh_lens_counters *p = l ? l->counters : NULL;
   if (config && error)
      lens_report(c, "feedback", error, l ? &l->pending : NULL);
   if (l) {
      os_unfair_lock_lock(&c->lens_lock);
      lens_unlink(&l->pending);
      os_unfair_lock_unlock(&c->lens_lock);
   }
   if (config) {
      struct kosm_host_lens_row r = kh_lens_row(c, q->index, no, KOSM_HOST_LENS_COMMIT);
      if (l) {
         if (l->deep) {
            uint32_t measured = 0;
            if (p && !error && kh_lens_deep(config, c->pid))
               measured = lens_resolve(c->host, &r, p);
            r.op = l->renders + l->dispatches - measured;
         }
         r.t[0] = l->read;
         r.t[1] = l->encode;
         r.t[2] = l->submit;
         r.what = l->parts;
         r.b = (uint64_t)l->renders << 32 | l->dispatches;
      }
      r.t[3] = lens_ns(start);
      r.t[4] = lens_ns(end);
      r.a = error;
      kh_lens_push(c->host, &r);
   }
   lens_put_counters(p);
   if (l)
      q->fb[no % KH_WINDOW].lens = NULL;
}
