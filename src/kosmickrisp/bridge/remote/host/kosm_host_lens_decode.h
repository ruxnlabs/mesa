/*
 * Copyright 2027 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Lens' counts and deep's timestamps in a commit's encoders. Included by
 * kosm_host_decode.c. Only the encode thread is here, until the commit goes
 * to Metal.
 *
 * Deep must not change what the GPU runs side by side, nor what the guest's
 * own samples give. In a compute encoder a precise timestamp waits for all
 * work before it, so it stands only where the guest has that work waited for
 * anyway: behind a barrier of its own in the encoder with dispatches on both
 * sides. At the encoder's two ends relaxed ones do, and where the guest has a
 * precise one itself. The dispatches between two such points are one PASS row.
 *
 * Measured 2027-01-01 on an M6 (macOS 27.3.1), GPU time of a commit, medians
 * of 15 to 80 with and without in turn:
 *  - ends: 16 dispatches of 48 us with nothing between them take 48.5 us with
 *    and without (770.8 us with a precise one behind each). The relaxed
 *    samples give what precise ones do, also behind a queue barrier and with
 *    copies in the encoder, and cost nothing.
 *  - at a barrier: 0.5 us each, whatever the dispatches take: 16 of 48 us
 *    behind one another 762.8 -> 770.9 us. In the harness (lens-gpu) up to
 *    0.8 us, between empty ones up to 3 us. Relaxed ones are free there and
 *    worthless: all of an encoder's give its end.
 *  - the order within the encoder stays: a barrier between dispatches alone
 *    holds copies back as well on this GPU (1185.8 us without the sample,
 *    1186.3 us with it).
 *  - the order of encoders does not by itself. A queue barrier with the
 *    visibility of aliased resources, as the guest's are encoded, does not
 *    hold a compute encoder that has a precise sample anywhere, behind a
 *    render encoder or another such one: both run side by side. Beside one
 *    of the same stages for the device's memory it holds, in every pair of
 *    encoders tried (lens_second). Relaxed samples do no harm.
 *  - a relaxed one right behind a precise one costs nothing more between
 *    dispatches of 48 us (772.5 us for 16 with and without).
 *  - of two samples with no work between them in one encoder the second may
 *    never be written, whatever their heaps. A precise one of ours is
 *    therefore followed by a dispatch at once, never by one of the guest's: it
 *    would read 0. A relaxed one just before a precise one is no such pair:
 *    both give the same time. In render encoders every order gave the guest
 *    the same times.
 *
 * A guest that samples compute encoders itself has that trouble with its own
 * barriers, with and without Lens. What it measures must stay what it is, so
 * from the first commit with such a sample on its context gets neither precise
 * samples nor second barriers. Its own samples are the points then.
 */

/* What the places in the decoder ask first. Off it is one load and a branch. */
#define LENS(s) __builtin_expect((s)->lens != NULL, 0)

/* A surface view must not keep a freed region alive. Verify its serial
 * before using the context's current region at the same index. */
static void
lens_texture(struct kh_stream *s, const struct kh_obj *o, uint32_t kind)
{
   if (!o)
      return;
   struct kh_region *r = o->surface_region;
   if (!r && o->view_region) {
      r = kh_region_get(s->c, o->view_region);
      if (!r || r->serial != o->view_serial)
         return;
   }
   if (r)
      kh_lens_surface(s->q, s->lens, r, kind, false);
}

/* The context's region table is the active set, even for imports made
 * before Lens was enabled. kh_bury keeps a region seen here alive through
 * encoding. Only scan it for a deep commit that wrote a surface output
 * (including GBM-imported compositor scanout surfaces). */
static void
lens_surface_end(struct kh_queue *q, struct kh_lens_commit *l, uint32_t err)
{
   struct kh_ctx *c = q->ctx;
   if (!err && l->deep && l->wrote_output && kh_lens_config(c->host)) {
      const uint32_t hi = atomic_load_explicit(&c->regions_hi, memory_order_acquire);
      for (uint32_t i = 1; i < hi; i++) {
         struct kh_region *r = kh_region_get(c, i);
         if (r && r->surface && (r->flags & KOSM_REGION_IMPORTED))
            kh_lens_surface(q, l, r, KOSM_HOST_LENS_SURF_READ, true);
      }
   }
   free(l->access);
   l->access = NULL;
}

/* This commit's counters, in deep only. Asked for once: with its first pass. */
static struct kh_lens_counters *
lens_counters(struct kh_stream *s)
{
   struct kh_lens_commit *l = s->lens;
   if (!l->deep)
      return NULL;
   if (!l->asked) {
      l->asked = true;
      l->counters = kh_lens_take(s->c->host);
      /* Deep ended before this commit had anything measured: it is light,
       * and nothing is missing from it. */
      if (!l->counters && (uint32_t)kh_lens_config(s->c->host) != KOSM_HOST_LENS_DEEP)
         l->deep = false;
   }
   return l->counters;
}

static struct kh_lens_pass *
lens_pass(struct kh_lens_counters *p, uint8_t kind)
{
   struct kh_lens_pass *pass = &p->pass[p->count++];
   *pass = (struct kh_lens_pass){.kind = kind};
   return pass;
}

/* A physical render encoder can span several guest begin/end pairs, or a
 * suspended pass can continue in a later encoder. Sample at the actual
 * encoder boundaries. */
static void
lens_render_begin(struct kh_stream *s, uint32_t width, uint32_t height)
{
   struct kh_lens_counters *p = lens_counters(s);
   if (!p || p->count == KH_LENS_PASSES || p->used + 3 > KH_LENS_COUNTERS)
      return;
   struct kh_lens_pass *pass = s->lens_render = lens_pass(p, KOSM_HOST_LENS_RENDER);
   pass->width = width;
   pass->height = height;
   pass->start = p->used;
   pass->end = p->used + 2;
   p->used += 3;
   kh_x_render_timestamp(s->enc, 1, MTL_RENDER_STAGE_VERTEX, p->heap->mtl,
                         p->base + pass->start);
}

static inline void
lens_draw(struct kh_stream *s)
{
   if (s->lens_render) {
      s->lens_render->count++;
      s->lens_render->hash = s->render_pipeline->library_hash;
   }
}

/* Whether a command buffer has a compute encoder's timestamp of the guest's,
 * by its headers alone. Its encoding checks it, and whatever is wrong with it
 * ends this look. */
static bool
lens_has_sample(struct kh_stream *s, struct kosm_ref at)
{
   while (!stream_at(s, at)) {
      for (;;) {
         const struct kh_region *r = s->r;
         if (s->pos + 4 > r->size)
            return false;
         const uint32_t h0 = *(const volatile uint32_t *)(r->ptr + s->pos);
         const uint32_t op = kosm_hdr_op(h0), words = kosm_hdr_words(h0);
         if (op == KOSM_OP_S_COMPUTE_TIMESTAMP)
            return true;
         if (op == KOSM_OP_S_END || !words || s->pos + words * 4ull > r->size)
            return false;
         if (op == KOSM_OP_S_JUMP) {
            struct kosm_s_jump j;
            if (words != KOSM_WORDS(j))
               return false;
            memcpy(&j, r->ptr + s->pos, sizeof(j));
            at = j.next;
            break;
         }
         s->pos += words * 4u;
      }
   }
   return false;
}

/* Before a deep commit is encoded: its first barrier comes before its first
 * sample, and must already be as it is without Lens. Only a guest that has a
 * counter heap can sample, and once it is known to there is no more to look. */
static void
lens_look_ahead(struct kh_queue *q, const struct kh_work *w)
{
   struct kh_ctx *c = q->ctx;
   if (!atomic_load_explicit(&c->counter_heaps, memory_order_relaxed) ||
       atomic_load_explicit(&c->samples, memory_order_relaxed))
      return;
   for (uint32_t i = 0; i < w->count; i++) {
      struct kh_stream s = {.c = c, .q = q};
      if (lens_has_sample(&s, w->chunk[i])) {
         atomic_store_explicit(&c->samples, true, memory_order_relaxed);
         return;
      }
   }
}

/* At the begin of a command buffer, watched or behind precise samples of
 * ours. Points and second barriers are decided here once: a precise sample
 * without the barrier would undo the guest's order, whatever another queue
 * finds out meanwhile. A queue barrier also gets the second, whatever the
 * level is by then, while a commit with such samples still runs: the guest
 * may have one of its own behind it. */
static void
lens_stream(struct kh_stream *s)
{
   struct kh_queue *q = s->q;
   s->lens = s->batch->lens;
   s->lens_points = s->lens && s->lens->deep &&
                    !atomic_load_explicit(&s->c->samples, memory_order_relaxed);
   if (q->lens_split && q->lens_split <= atomic_load_explicit((_Atomic uint64_t *)&q->done_upto,
                                                              memory_order_acquire))
      q->lens_split = 0;
   s->lens_second = s->lens_points || q->lens_split;
}

static void
lens_sample(struct kh_stream *s, struct kh_lens_counters *p, bool precise)
{
   if (precise)
      s->q->lens_split = s->commit_no;
   kh_x_compute_timestamp(s->enc, precise, p->heap->mtl, p->base + p->used);
   s->lens_point = p->used++;
}

/* A point between the work so far and what comes. The group or the helper's
 * dispatches since the last one kept a counter for it. If all it may end are
 * indirect dispatches without groups, Metal leaves it out, and what comes
 * starts with a sample of its own. */
static void
lens_cut(struct kh_stream *s, bool precise)
{
   struct kh_lens_pass *pass = s->lens_group;
   lens_sample(s, s->lens->counters, precise);
   if (pass)
      pass->end = s->lens_point;
   s->lens_begun = !pass || pass->groups || (pass->flags & KOSM_HOST_LENS_PASS_HELPER);
   s->lens_follows = pass != NULL;
   s->lens_group = NULL;
   s->lens_helper = s->lens_due = false;
}

/* A point for the work that comes now to start from, the last one or one
 * here, and one counter left for its end. A relaxed sample gives the begin of
 * the encoder or of what follows a precise one, also behind copies, but not
 * behind a dispatch. */
static bool
lens_start(struct kh_stream *s, struct kh_lens_counters *p)
{
   if (p->used + 1 + !s->lens_begun > KH_LENS_COUNTERS)
      return false;
   if (!s->lens_begun)
      lens_sample(s, p, false);
   s->lens_begun = true;
   return true;
}

/* A guest's dispatch is about to be encoded. groups: its threadgroups, 0 if
 * only the GPU knows. */
static void
lens_dispatch(struct kh_stream *s, uint64_t groups)
{
   struct kh_lens_commit *l = s->lens;
   l->dispatches++;
   if (!l->deep)
      return;
   if (s->lens_due)
      lens_cut(s, true);
   const struct kh_obj *o = s->compute_pipeline;
   struct kh_lens_pass *pass = s->lens_group;
   if (!pass) {
      struct kh_lens_counters *p = lens_counters(s);
      if (!p || p->count == KH_LENS_PASSES || !lens_start(s, p))
         return;
      pass = s->lens_group = lens_pass(p, KOSM_HOST_LENS_COMPUTE);
      pass->start = s->lens_point;
      pass->follows = s->lens_follows;
      pass->flags = s->lens_helper ? KOSM_HOST_LENS_PASS_HELPER : 0;
      pass->hash = o->library_hash;
      pass->pipeline = o->id;
      pass->groups = groups;
   } else if (o->library_hash != pass->hash || (!pass->hash && o->id != pass->pipeline)) {
      pass->flags |= KOSM_HOST_LENS_PASS_MIXED;
   }
   if (groups > pass->groups) {
      pass->hash = o->library_hash;
      pass->pipeline = o->id;
      pass->groups = groups;
   }
   pass->count++;
}

/* Other work in a compute encoder that may run as a dispatch does: a build
 * of the guest's, or with own the helper's dispatches. Those are in no row
 * of their own. Where no point of the guest's keeps them apart from its
 * dispatches, the row says so. An encoder without any dispatch of the guest's
 * gets a sample at its begin all the same: only behind this can one turn up,
 * and then it is too late for that. */
static void
lens_work(struct kh_stream *s, bool own)
{
   if (s->lens_due)
      lens_cut(s, true);
   if (!s->lens_group) {
      struct kh_lens_counters *p = lens_counters(s);
      if (!p || !lens_start(s, p))
         return;
   }
   if (!own)
      return;
   if (s->lens_group)
      s->lens_group->flags |= KOSM_HOST_LENS_PASS_HELPER;
   else
      s->lens_helper = true;
}

/* A barrier of the guest's with dispatches on both sides. Its point is due
 * just before the next dispatch, if there is one. Without a dispatch since
 * the last point there is nothing to end. Copies since then get no point
 * either: a sample behind them does not wait for them, but gives the time
 * before. */
static void
lens_barrier(struct kh_stream *s)
{
   if (s->lens_points && (s->lens_group || s->lens_helper))
      s->lens_due = true;
}

/* The guest is about to sample the time itself. A precise one waits for the
 * work before it, so it is a point, and a relaxed one of ours just before it
 * gets its very time. A relaxed one gives the end of what the encoder is
 * split into, and is none. */
static void
lens_guest_sample(struct kh_stream *s, bool precise)
{
   /* known since the look ahead, unless the guest wrote it since */
   s->lens_points = s->lens_due = false;
   if (precise && (s->lens_group || s->lens_helper))
      lens_cut(s, false);
}

static void
lens_encoder_end(struct kh_stream *s)
{
   if (s->lens_render) {
      const struct kh_lens_counters *p = s->lens->counters;
      void *heap = p->heap->mtl;
      const uint32_t end = p->base + s->lens_render->end;
      kh_x_render_timestamp(s->enc, 1, MTL_RENDER_STAGE_VERTEX, heap, end - 1);
      kh_x_render_timestamp(s->enc, 1, MTL_RENDER_STAGE_FRAGMENT, heap, end);
   }
   if (s->lens_group)
      lens_cut(s, false);
   s->lens_render = NULL;
   s->lens_begun = s->lens_helper = s->lens_due = s->lens_follows = false;
}
