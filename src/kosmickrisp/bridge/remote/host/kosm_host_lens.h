/*
 * Copyright 2027 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Optional, host-only observations. Included by kosm_host_ring.c.
 */
_Static_assert(sizeof(struct kosm_host_lens_row) == 96, "Lens row ABI");

#define KH_LENS_REPORT_NS      1000000000ull
#define KH_LENS_HEAP_WAIT      16u
#define KH_LENS_HEAP_WAIT_MOST 4096u
#define KH_LENS_TICK_NS        42u     /* of the GPU's clock, 24 MHz */

/* Heaps of Lens' that Metal counts. A late completion lets go of one after
 * its host is gone. */
static _Atomic uint32_t lens_heaps;

static void
lens_put_heap(struct kh_lens_heap *heap)
{
   if (heap && atomic_fetch_sub_explicit(&heap->refs, 1, memory_order_acq_rel) == 1) {
      mtl_release(heap->mtl);
      free(heap);
      atomic_fetch_sub_explicit(&lens_heaps, 1, memory_order_release);
   }
}

/* Each commit has a reference of its own until all its parts have
 * completed, even after a timeout, a switch to light or host teardown. */
void
kh_lens_put(struct kh_lens_counters *p)
{
   if (p && atomic_fetch_sub_explicit(&p->refs, 1, memory_order_acq_rel) == 1) {
      lens_put_heap(p->heap);
      free(p);
   }
}

static void
lens_drop(struct kosm_host *h, uint32_t wait)
{
   struct kh_lens_counters *pool[KH_LENS_SLOTS];
   os_unfair_lock_lock(&h->lens.lock);
   memcpy(pool, h->lens.pool, sizeof(pool));
   memset(h->lens.pool, 0, sizeof(pool));
   h->lens.heap_wait = h->lens.heap_step = wait;
   os_unfair_lock_unlock(&h->lens.lock);
   for (unsigned i = 0; i < KH_LENS_SLOTS; i++)
      kh_lens_put(pool[i]);
}

static void
lens_stop(struct kosm_host *h)
{
   if (h->dp)
      __atomic_store_n(&h->dp->lens_level, KOSM_HOST_LENS_OFF, __ATOMIC_RELAXED);
   lens_drop(h, 0);
}

/* Metal has 32 counter heaps for the whole Mac. When it refuses the guest one
 * in deep, Lens lets go of its own and has none made until deep begins again.
 * The idle ones are free at once, those of commits that run only when they
 * end. This is the ring thread, which must not wait for that: what they wait
 * for may be in the ring behind this record. */
void *
kh_lens_guest_heap(struct kosm_host *h, uint32_t count)
{
   void *heap = kh_x_new_counter_heap(h->device, count);
   if (heap || (uint32_t)kh_lens_config(h) != KOSM_HOST_LENS_DEEP)
      return heap;
   lens_drop(h, KH_LENS_HEAP_NEVER);
   return kh_x_new_counter_heap(h->device, count);
}

__attribute__((visibility("default"))) void
kosm_host_lens_set(struct kosm_host *h, uint32_t level, uint32_t pid)
{
   if (h) {
      uint64_t config = level && level <= KOSM_HOST_LENS_DEEP ? (uint64_t)pid << 32 | level : 0;
      os_unfair_lock_lock(&h->lens.lock);
      uint64_t old = atomic_exchange_explicit(&h->lens.config, config, memory_order_relaxed);
      if (h->dp)
         __atomic_store_n(&h->dp->lens_level, (uint32_t)config, __ATOMIC_RELAXED);
      if (!config && old)
         memset(h->lens.writers, 0, sizeof(h->lens.writers));
      os_unfair_lock_unlock(&h->lens.lock);
      if ((uint32_t)old == KOSM_HOST_LENS_DEEP && (uint32_t)config != KOSM_HOST_LENS_DEEP)
         lens_drop(h, 0);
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

/* Rows that belong together stay together. */
void
kh_lens_push(struct kosm_host *h, const struct kosm_host_lens_row *rows, uint32_t n)
{
   os_unfair_lock_lock(&h->lens.lock);
   for (uint32_t i = 0; i < n; i++)
      lens_put(&h->lens, &rows[i]);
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

/* Under lens.lock. Never keep a pointer to a producer or a surface here. */
static struct kh_lens_writer *
lens_writer(struct kh_lens *l, uint32_t mapping, bool create)
{
   if (!mapping)
      return NULL;
   struct kh_lens_writer *bucket = l->writers[(mapping * 2654435761u) >> 26];
   struct kh_lens_writer *oldest = bucket;
   for (unsigned i = 0; i < 8; i++) {
      if (bucket[i].mapping == mapping)
         return &bucket[i];
      if (bucket[i].gen < oldest->gen)
         oldest = &bucket[i];
   }
   return create ? oldest : NULL;
}

void
kh_lens_forget_surface(struct kosm_host *h, uint32_t mapping)
{
   os_unfair_lock_lock(&h->lens.lock);
   struct kh_lens_writer *w = lens_writer(&h->lens, mapping, false);
   if (w)
      *w = (struct kh_lens_writer){0};
   os_unfair_lock_unlock(&h->lens.lock);
}

/* Per commit, not per encoder. Only a commit touching more than eight
 * surfaces needs storage beyond its feedback slot. */
static struct kh_lens_access *
lens_access(struct kh_lens_commit *l, uint32_t mapping)
{
   struct kh_lens_access *a = l->access ? l->access : l->local;
   for (uint32_t i = 0; i < l->access_count; i++)
      if (a[i].mapping == mapping)
         return &a[i];
   if (l->access_count == (l->access ? l->capacity : 8)) {
      uint32_t capacity = l->access_count * 2;
      a = realloc(l->access, capacity * sizeof(*a));
      if (!a)
         return NULL;
      if (!l->capacity)
         memcpy(a, l->local, sizeof(l->local));
      l->access = a;
      l->capacity = capacity;
   }
   a[l->access_count] = (struct kh_lens_access){.mapping = mapping};
   return &a[l->access_count++];
}

void
kh_lens_surface(struct kh_queue *q, struct kh_lens_commit *l, struct kh_region *r,
                uint32_t kind, bool inferred)
{
   if (!r->mapping_id)
      return;
   struct kh_ctx *c = q->ctx;
   struct kosm_host *h = c->host;
   const bool imported = r->flags & KOSM_REGION_IMPORTED;
   const bool write = kind == KOSM_HOST_LENS_SURF_WRITE;
   if (!write && (!l->deep || !imported))
      return;
   if (write)
      l->wrote_output = true;
   /* An unchanged import needs no slot and no search of this commit. */
   struct kh_lens_access *a = inferred ? NULL : lens_access(l, r->mapping_id);
   if (!inferred && (!a || (write ? a->written : a->read_gen)))
      return;

   os_unfair_lock_lock(&h->lens.lock);
   if (!kh_lens_config(h))
      goto out;
   struct kh_lens_writer *w = lens_writer(&h->lens, r->mapping_id, write);
   if (write) {
      a->written = true;
      if (!++h->lens.surf_gen)
         ++h->lens.surf_gen;
      *w = (struct kh_lens_writer){
         .mapping = r->mapping_id, .pid = c->pid, .open_serial = c->open_serial,
         .ctx = c->index, .queue = q->index, .commit_no = l->no, .gen = h->lens.surf_gen,
         .read = l->read,
      };
      if (!l->deep)
         goto out;
   } else {
      if (!w || !w->gen || w->pid == c->pid ||
          (inferred && (w->gen <= r->last_seen_gen || (w->read && l->read && w->read > l->read))))
         goto out;
      if (inferred) {
         a = lens_access(l, r->mapping_id);
         if (!a)
            goto out;
         /* Aliases must remember the generation actually read, even if a
          * later write arrived between that read and the end of encoding. */
         if (a->read_gen) {
            if (r->last_seen_gen < a->read_gen)
               r->last_seen_gen = a->read_gen;
            goto out;
         }
      }
      a->read_gen = r->last_seen_gen = w->gen;
   }
   struct kosm_host_lens_row row = kh_lens_row(c, q->index, l->no, KOSM_HOST_LENS_SURF);
   row.t[0] = kh_now_ns();
   row.a = w->mapping;
   row.b = w->gen;
   row.what = kind;
   row.op = (imported ? KOSM_HOST_LENS_SURF_IMPORTED : 0) |
            (inferred ? KOSM_HOST_LENS_SURF_INFERRED : 0);
   lens_put(&h->lens, &row);
out:
   os_unfair_lock_unlock(&h->lens.lock);
}

/* A record that passed show()'s checks. The ring thread owns the table. The
 * answer may be on another thread long after the producer or even the context
 * at its index has gone. */
static void
lens_show(struct kosm_host *h, const struct kosm_k_show_wait *w, uint64_t seq, uint32_t mapping,
          uint64_t read)
{
   struct kosm_host_lens_row r = {.kind = KOSM_HOST_LENS_SHOW, .a = seq, .b = mapping};
   r.t[0] = read;
   if (w) {
      struct kh_ctx *c = h->ctx[w->wait_ctx];
      r.ctx = w->wait_ctx;
      r.queue = w->wait_queue;
      r.open_serial = w->wait_open_serial;
      r.commit_no = kosm_u64_get(w->wait_commit_no);
      if (c && c->open_serial == r.open_serial)
         r.pid = c->pid;
   }
   os_unfair_lock_lock(&h->lens.lock);
   if (!r.commit_no) {
      const struct kh_lens_writer *last = lens_writer(&h->lens, mapping, false);
      if (last && last->commit_no) {
         r.pid = last->pid;
         r.ctx = last->ctx;
         r.queue = last->queue;
         r.open_serial = last->open_serial;
         r.commit_no = last->commit_no;
      }
   }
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
   kh_lens_push(c->host, &r, 1);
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
lens_unlink(struct kh_ctx *c, struct kh_lens_pending *p)
{
   if (p->listed) {
      *(p->newer ? &p->newer->older : &c->lens_newest) = p->older;
      *(p->older ? &p->older->newer : &c->lens_oldest) = p->newer;
      p->listed = false;
   }
}

static void
lens_track(struct kh_queue *q, struct kh_lens_commit *l, uint64_t submit)
{
   struct kh_lens_pending *p = &l->pending;
   struct kh_ctx *c = q->ctx;
   lens_unlink(c, p);
   p->summary = (struct kh_lens_summary){
      .no = l->no, .submit = submit, .queue = q->index, .flags = l->flags,
      .streams = l->streams, .pipeline = l->pipeline, .renders = l->renders,
      .dispatches = l->dispatches, .parts = l->parts,
   };
   p->newer = NULL;
   p->older = c->lens_newest;
   *(p->older ? &p->older->newer : &c->lens_oldest) = p;
   c->lens_newest = p;
   p->listed = true;
}

static void
lens_passes_given(struct kh_lens_commit *l, uint64_t submit)
{
   struct kh_lens_counters *p = l->counters;
   for (; p && l->first_pass < p->count; l->first_pass++)
      p->pass[l->first_pass].submit = submit;
}

void
kh_lens_prefix(struct kh_queue *q, struct kh_lens_commit *l, uint64_t submit)
{
   os_unfair_lock_lock(&q->ctx->lens_lock);
   lens_track(q, l, submit);
   os_unfair_lock_unlock(&q->ctx->lens_lock);
   lens_passes_given(l, submit);
}

/* One list a second for the log, over all contexts. */
static bool
lens_may_report(struct kosm_host *h)
{
   const uint64_t now = kh_now_ns();
   uint64_t last = atomic_load_explicit(&h->lens.reported, memory_order_relaxed);
   /* another thread's may be later than now */
   return (!last || (now > last && now - last >= KH_LENS_REPORT_NS)) &&
          atomic_compare_exchange_strong_explicit(&h->lens.reported, &last, now,
                                                  memory_order_relaxed, memory_order_relaxed);
}

/* Once per context. With an error the failing submission comes first, even if
 * another queue has more than sixteen newer ones, then the newest. Without
 * one (error 0, a close whose wait was in vain) a queue hangs: that of the
 * oldest submission still out. Its commits come first, then the others', the
 * oldest first, since those after it only wait. The caller owns the context
 * or holds callbacks and checked gone before leaving compl_lock. */
static void
lens_report(struct kh_ctx *c, const char *reason, uint32_t error,
            const struct kh_lens_pending *failed)
{
   if (!kh_lens_config(c->host))
      return;
   struct kh_lens_summary last[16];
   uint32_t n = 0;
   os_unfair_lock_lock(&c->lens_lock);
   if (!c->lens_logged && c->lens_newest && lens_may_report(c->host)) {
      if (failed && failed->listed)
         last[n++] = failed->summary;
      for (const struct kh_lens_pending *p = error ? c->lens_newest : NULL; p && n < 16;
           p = p->older)
         if (p != failed)
            last[n++] = p->summary;
      const struct kh_lens_pending *first = error ? NULL : c->lens_oldest;
      for (uint32_t others = 0; first && others < 2; others++)
         for (const struct kh_lens_pending *p = first; p && n < 16; p = p->newer)
            if ((p->summary.queue != first->summary.queue) == others)
               last[n++] = p->summary;
      c->lens_logged = true;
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

/* When GPU work of this queue that ended at end began, in seconds. Metal 4
 * gives GPUStartTime 0 for a whole commit when one of its command buffers has
 * nothing but a compute encoder with a queue barrier and no work, and a
 * timestamp behind it (M6, macOS 27.3.1). The Windows driver writes a query's
 * that way. The work began after Metal got it, and as a rule after the queue's
 * work before it ended. It may have waited for an event after both, so this is
 * for a row that says what it is, and never for the busy history. Once for
 * each work, watched ones only. */
static double
lens_start(struct kh_queue *q, uint64_t submit, double start, double end, bool *estimated)
{
   *estimated = false;
   const uint64_t ended = lens_ns(end);
   uint64_t before = atomic_load_explicit(&q->lens_last, memory_order_relaxed);
   while (ended > before &&
          !atomic_compare_exchange_weak_explicit(&q->lens_last, &before, ended,
                                                 memory_order_relaxed, memory_order_relaxed))
      ;
   if (start > 0 || submit >= ended)
      return start;
   *estimated = true;
   return (before > submit && before < ended ? before : submit) / 1e9;
}

/* Parts can complete in any order, even while the next one is encoded.
 * Their callbacks carry their own immutable ordinal and submission time. */
void
kh_lens_part(struct kh_queue *q, uint64_t no, uint32_t part, uint64_t submit,
             uint32_t error, double start, double end)
{
   bool estimated;
   start = lens_start(q, submit, start, end, &estimated);
   struct kh_lens_commit *l = q->fb[no % KH_WINDOW].lens;
   const uint64_t ended = lens_ns(end);
   uint64_t before = atomic_load_explicit(&l->ended, memory_order_relaxed);
   while (ended > before &&
          !atomic_compare_exchange_weak_explicit(&l->ended, &before, ended,
                                                 memory_order_relaxed, memory_order_relaxed))
      ;
   if (error)
      lens_report(q->ctx, "part", error, &l->pending);
   struct kosm_host_lens_row r = kh_lens_row(q->ctx, q->index, no, KOSM_HOST_LENS_PART);
   r.t[2] = submit;
   r.t[3] = lens_ns(start);
   r.t[4] = lens_ns(end);
   r.what = part | (estimated ? KOSM_HOST_LENS_START_ESTIMATED : 0);
   r.a = error;
   kh_lens_push(q->ctx->host, &r, 1);
}

void
kh_lens_submit(struct kh_queue *q, uint64_t first, uint32_t n)
{
   if (!q->lens_slots)
      return;
   struct kh_lens_commit *l = NULL;
   for (uint32_t i = 0; i < n && !l; i++)
      l = q->fb[(first + i) % KH_WINDOW].lens;
   if (!l)
      return;
   uint64_t now = kh_now_ns();
   os_unfair_lock_lock(&q->ctx->lens_lock);
   for (uint32_t i = 0; i < n; i++) {
      l = q->fb[(first + i) % KH_WINDOW].lens;
      if (l) {
         l->submit = now;
         lens_track(q, l, now);
         lens_passes_given(l, now);
      }
   }
   os_unfair_lock_unlock(&q->ctx->lens_lock);
}

/* An idle slot, or with make a new one: in a heap there is, or the first of a
 * group whose heap is still to be made. While one thread makes a group's heap
 * nobody else takes a slot of that group. */
static struct kh_lens_counters *
lens_slot(struct kosm_host *h, bool make, uint32_t *slot)
{
   struct kh_lens *l = &h->lens;
   struct kh_lens_counters *p = NULL;
   struct kh_lens_heap *heap = NULL;
   uint32_t at = KH_LENS_SLOTS;
   os_unfair_lock_lock(&l->lock);
   if ((uint32_t)kh_lens_config(h) != KOSM_HOST_LENS_DEEP)
      goto out;
   for (uint32_t i = 0; i < KH_LENS_SLOTS; i++) {
      p = l->pool[i];
      if (p && atomic_load_explicit(&p->refs, memory_order_acquire) == 1) {
         atomic_fetch_add_explicit(&p->refs, 1, memory_order_relaxed);
         goto out;
      }
   }
   p = NULL;
   if (!make)
      goto out;
   for (uint32_t i = 0; i < KH_LENS_SLOTS && !heap; i += KH_LENS_HEAP_SLOTS) {
      struct kh_lens_heap *has = NULL;
      uint32_t taken = 0, empty = 0;
      for (uint32_t j = i; j < i + KH_LENS_HEAP_SLOTS; j++) {
         if (!l->pool[j]) {
            empty = j;
         } else {
            taken++;
            if (l->pool[j]->heap)
               has = l->pool[j]->heap;
         }
      }
      if (has && taken < KH_LENS_HEAP_SLOTS) {
         heap = has;
         at = empty;
      } else if (!taken && at == KH_LENS_SLOTS) {
         at = i;
      }
   }
   if (at == KH_LENS_SLOTS)
      goto out;
   if (!heap && l->heap_wait) {
      if (l->heap_wait != KH_LENS_HEAP_NEVER)
         l->heap_wait--;
      goto out;
   }
   if (!(p = calloc(1, sizeof(*p))))
      goto out;
   atomic_init(&p->refs, 2);
   p->base = at % KH_LENS_HEAP_SLOTS * KH_LENS_COUNTERS;
   if (heap) {
      atomic_fetch_add_explicit(&heap->refs, 1, memory_order_relaxed);
      p->heap = heap;
   }
   l->pool[at] = p;
   *slot = at;
out:
   os_unfair_lock_unlock(&l->lock);
   return p;
}

/* Never more than KH_LENS_HEAPS, with those that commits of a deep before
 * this one still have. */
static struct kh_lens_heap *
lens_new_heap(struct kosm_host *h)
{
   struct kh_lens_heap *heap = calloc(1, sizeof(*heap));
   if (!heap)
      return NULL;
   if (atomic_fetch_add_explicit(&lens_heaps, 1, memory_order_acq_rel) < KH_LENS_HEAPS)
      heap->mtl = kh_x_new_counter_heap(h->device, KH_LENS_HEAP_SLOTS * KH_LENS_COUNTERS);
   if (!heap->mtl) {
      atomic_fetch_sub_explicit(&lens_heaps, 1, memory_order_release);
      free(heap);
      return NULL;
   }
   atomic_init(&heap->refs, 1);
   return heap;
}

/* Never block a queue waiting for a heap: it might itself be keeping another
 * queue from finishing. A slot no heap could be made for is empty again, so
 * the heaps there are go on being used. One is asked for again after 16
 * commits that found none idle, then 32, and so on to 4096: whoever has the
 * others may let go of them, and each refusal costs time and a line. */
struct kh_lens_counters *
kh_lens_take(struct kosm_host *h)
{
   struct kh_lens *l = &h->lens;
   uint32_t slot = KH_LENS_SLOTS;
   struct kh_lens_counters *p = lens_slot(h, true, &slot);
   if (!p)
      return NULL;
   /* An idle one's heap is there to see. One made here without a heap is
    * nobody else's yet. */
   if (!p->heap) {
      struct kh_lens_heap *heap = lens_new_heap(h);
      os_unfair_lock_lock(&l->lock);
      p->heap = heap;
      /* unless it was taken out meanwhile */
      const bool there = l->pool[slot] == p;
      if (there) {
         if (!heap)
            l->pool[slot] = NULL;
         l->heap_step = heap ? 0 : !l->heap_step ? KH_LENS_HEAP_WAIT :
                        l->heap_step < KH_LENS_HEAP_WAIT_MOST ? 2 * l->heap_step : l->heap_step;
         l->heap_wait = l->heap_step;
      }
      os_unfair_lock_unlock(&l->lock);
      if (heap)
         return p;
      if (there)
         kh_lens_put(p);
      kh_lens_put(p);
      /* one may have become idle meanwhile */
      if (!(p = lens_slot(h, false, &slot)))
         return NULL;
   }
   p->count = p->used = 0;
   return p;
}

/* A counter Metal did not write still has what an earlier commit left there.
 * A slot is handed on only when that has completed, so its time is before this
 * one was given to Metal, and nothing of this one's is. 0: not written. */
static uint64_t
lens_within(uint64_t t, uint64_t submit, uint64_t ended)
{
   return t && t + KH_LENS_TICK_NS >= submit && t <= ended + KH_LENS_TICK_NS ? t : 0;
}

/* The start of a submission with its commits from first on, in seconds. If
 * Metal gives none, that of the first pass measured in it is one, for the
 * busy history in *known too. Otherwise it is an estimate for the rows. */
static double
lens_batch_start(struct kh_queue *q, uint64_t first, uint32_t count, double *known, double end,
                 bool *estimated)
{
   const struct kh_lens_commit *l = NULL;
   for (uint32_t i = 0; i < count && !l; i++)
      l = q->fb[(first + i) % KH_WINDOW].lens;
   if (!l)
      return *known;
   double start = lens_start(q, l->submit, *known, end, estimated);
   if (!*estimated)
      return start;
   uint64_t ns[KH_LENS_COUNTERS], at = 0;
   for (uint32_t i = 0; i < count; i++) {
      l = q->fb[(first + i) % KH_WINDOW].lens;
      const struct kh_lens_counters *p = l ? l->counters : NULL;
      if (!p || !p->used || !kh_x_lens_resolve(p->heap->mtl, p->base, p->used, ns))
         continue;
      /* not those of its parts, which may run after this was submitted */
      for (uint32_t k = 0; k < p->count; k++) {
         if (p->pass[k].submit != l->submit)
            continue;
         const uint64_t t = lens_within(ns[p->pass[k].start], l->submit, lens_ns(end));
         if (t && (!at || t < at))
            at = t;
      }
   }
   return at ? (*known = at / 1e9) : start;
}

/* The groups of from are in the row of to as well. */
static void
lens_join(struct kh_lens_pass *to, const struct kh_lens_pass *from)
{
   to->flags |= from->flags;
   if (from->hash != to->hash || (!to->hash && from->pipeline != to->pipeline))
      to->flags |= KOSM_HOST_LENS_PASS_MIXED;
   if (from->groups > to->groups) {
      to->hash = from->hash;
      to->pipeline = from->pipeline;
      to->groups = from->groups;
   }
   to->count += from->count;
}

static void
lens_row(struct kosm_host_lens_row *r, const struct kh_lens_pass *pass)
{
   r->a = pass->hash;
   r->b = (uint64_t)pass->width << 48 | (uint64_t)pass->height << 32 | pass->count;
   r->op = pass->flags;
}

/* Only after the last callback, including prefixes and early parts.
 * Resolve on the CPU, publish in one go and count what is not in a row on
 * the COMMIT, which comes last.
 *
 * Metal leaves out a sample when nothing ran since the one before. A group of
 * dispatches without its end has done nothing then, and is in the row of the
 * next one in its encoder that has, or of the last one. */
static void
lens_resolve(struct kosm_host *h, struct kosm_host_lens_row *commit,
             const struct kh_lens_commit *l, uint64_t end)
{
   const struct kh_lens_counters *p = l->counters;
   uint64_t ns[KH_LENS_COUNTERS];
   struct kosm_host_lens_row rows[KH_LENS_PASSES + 1];
   struct kh_lens_pass last = {0}, idle = {0}; /* count 0: none in this encoder */
   uint64_t idle_from = 0;
   uint32_t n = 0;
   const uint64_t parts = atomic_load_explicit(&l->ended, memory_order_relaxed);
   if (parts > end)
      end = parts;
   const uint32_t passes = p->used && kh_x_lens_resolve(p->heap->mtl, p->base, p->used, ns) ? p->count : 0;
   for (uint32_t i = 0; i <= passes; i++) {
      struct kh_lens_pass w = {0};
      if (i < passes)
         w = p->pass[i];
      if (!w.follows) {
         if (idle.count && last.count) {
            lens_join(&last, &idle);
            lens_row(&rows[n - 1], &last);
         }
         idle.count = last.count = 0;
      }
      if (i == passes)
         break;
      const bool render = w.kind == KOSM_HOST_LENS_RENDER;
      uint64_t from = lens_within(ns[w.start], w.submit, end);
      const uint64_t to = lens_within(ns[w.end], w.submit, end);
      if (!render && !to) {
         if (idle.count) {
            lens_join(&idle, &w);
         } else {
            idle = w;
            idle_from = from;
         }
         continue;
      }
      if (idle.count) {
         /* Its time is in here, should it have any after all. */
         if (!from || idle.groups)
            from = idle_from;
         lens_join(&w, &idle);
         idle.count = 0;
      }
      if (!from || to < from)
         continue;
      const uint64_t vertex = render ? lens_within(ns[w.end - 1], w.submit, end) : 0;
      rows[n] = (struct kosm_host_lens_row){
         .kind = KOSM_HOST_LENS_PASS, .pid = commit->pid, .ctx = commit->ctx,
         .queue = commit->queue, .open_serial = commit->open_serial,
         .commit_no = commit->commit_no,
         .t = {from, vertex >= from && vertex <= to ? vertex : 0, to},
         .what = i << 8 | w.kind,
      };
      lens_row(&rows[n++], &w);
      if (!render)
         last = w;
   }
   for (uint32_t i = 0; i < n; i++)
      commit->op -= (rows[i].what & 0xff) == KOSM_HOST_LENS_RENDER ? 1 : (uint32_t)rows[i].b;
   rows[n++] = *commit;
   kh_lens_push(h, rows, n);
}

/* All parts are back. callbacks holds the closer, done_upto still holds the
 * feedback slots. No host lock or Metal call under compl_lock. A refused
 * queue may skip work arbitrarily far beyond the feedback window. A commit
 * that was not watched from its begin has a row only for its error. */
static void
lens_complete(struct kh_queue *q, uint64_t no, struct kh_lens_commit *l,
              bool gone, uint32_t error, double start, double end, bool estimated)
{
   struct kh_ctx *c = q->ctx;
   struct kh_lens_counters *p = l ? l->counters : NULL;
   if (!gone && error)
      lens_report(c, "feedback", error, l ? &l->pending : NULL);
   if (l) {
      os_unfair_lock_lock(&c->lens_lock);
      lens_unlink(c, &l->pending);
      os_unfair_lock_unlock(&c->lens_lock);
   }
   if (!gone && (l || kh_lens_config(c->host))) {
      struct kosm_host_lens_row r = kh_lens_row(c, q->index, no, KOSM_HOST_LENS_COMMIT);
      r.t[3] = lens_ns(start);
      r.t[4] = lens_ns(end);
      r.a = error;
      if (l) {
         r.t[0] = l->read;
         r.t[1] = l->encode;
         r.t[2] = l->submit;
         r.what = l->parts;
         r.b = (uint64_t)l->renders << 32 | l->dispatches;
         r.op = l->deep ? l->renders + l->dispatches : 0;
      }
      if (estimated)
         r.what |= KOSM_HOST_LENS_START_ESTIMATED;
      if (p && !error)
         lens_resolve(c->host, &r, l, lens_ns(end));
      else
         kh_lens_push(c->host, &r, 1);
   }
   kh_lens_put(p);
   if (l)
      q->fb[no % KH_WINDOW].lens = NULL;
}
