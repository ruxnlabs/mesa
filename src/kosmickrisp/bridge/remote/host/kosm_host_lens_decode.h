/*
 * Copyright 2027 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Lens' counts and deep's timestamps in a commit's encoders. Included by
 * kosm_host_decode.c. Only the encode thread is here, until the commit goes
 * to Metal.
 *
 * Deep must not change what the GPU runs side by side. In a compute encoder a
 * precise timestamp waits for all work before it, so it stands only where the
 * guest has that work waited for anyway: just before a barrier of its own in
 * the encoder with dispatches on both sides. The dispatches between two such
 * points are one PASS row. At the encoder's two ends the relaxed ones do.
 *
 * Measured 2027-01-01 on an M6, GPU time of a commit, medians of 60 to 80
 * with and without in turn:
 *  - ends: 16 dispatches of 48 us with nothing between them take 48.5 us with
 *    and without (770.8 us with a precise one behind each). The relaxed
 *    samples give what precise ones do, also behind a queue barrier and with
 *    copies in the encoder, and cost nothing. Precise ones cost a short
 *    encoder up to 0.15 us.
 *  - at a barrier: 0.4 to 0.6 us each, whatever the dispatches take: 16 of
 *    48 us behind one another 762.8 -> 770.9 us, 64 empty ones 27.5 -> 64 us.
 *    In the harness (lens-gpu) 0.6 to 0.7 us, between empty ones up to 2.5 us.
 *    Behind the barrier instead of before it they cost more. Relaxed ones are
 *    free there and worthless: all of an encoder's give its end.
 *  - the order stays: a barrier between dispatches alone holds copies back as
 *    well on this GPU (1185.8 us without the sample, 1186.3 us with it).
 */

/* This commit's counters, in deep only. Asked for once: with its first pass. */
static struct kh_lens_counters *
lens_counters(struct kh_stream *s)
{
   struct kh_lens_commit *l = s->batch ? s->batch->lens : NULL;
   if (!l || !l->deep)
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
   kh_x_render_timestamp(s->enc, 1, MTL_RENDER_STAGE_VERTEX, p->heap, pass->start);
}

static inline void
lens_draw(struct kh_stream *s)
{
   if (s->lens_render) {
      s->lens_render->count++;
      s->lens_render->hash = s->render_pipeline->library_hash;
   }
}

static void
lens_point(struct kh_stream *s, struct kh_lens_counters *p, bool precise)
{
   kh_x_compute_timestamp(s->enc, precise, p->heap, p->used);
   s->lens_point = p->used++;
}

/* A point for the work that comes now to start from, the last barrier's or
 * the encoder's begin, and one counter left for its end. A relaxed sample
 * gives the encoder's begin also behind copies, but not behind a dispatch. */
static bool
lens_start(struct kh_stream *s, struct kh_lens_counters *p)
{
   if (p->used + 1 + !s->lens_begun > KH_LENS_COUNTERS)
      return false;
   if (!s->lens_begun)
      lens_point(s, p, false);
   s->lens_begun = true;
   return true;
}

/* A guest's dispatch is about to be encoded. groups: its threadgroups, 0 if
 * only the GPU knows. */
static inline void
lens_dispatch(struct kh_stream *s, uint64_t groups)
{
   struct kh_lens_commit *l = s->batch ? s->batch->lens : NULL;
   if (!l)
      return;
   l->dispatches++;
   if (!l->deep)
      return;
   const struct kh_obj *o = s->compute_pipeline;
   struct kh_lens_pass *pass = s->lens_group;
   if (!pass) {
      struct kh_lens_counters *p = lens_counters(s);
      if (!p || p->count == KH_LENS_PASSES || !lens_start(s, p))
         return;
      pass = s->lens_group = lens_pass(p, KOSM_HOST_LENS_COMPUTE);
      pass->start = s->lens_point;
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
 * dispatches, the row says so. */
static void
lens_work(struct kh_stream *s, bool own)
{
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

/* Before a barrier of the guest's with dispatches on both sides. Without a
 * dispatch since the last point there is nothing to end. Copies since then
 * get no point either: a sample behind them does not wait for them, but
 * gives the time before. */
static void
lens_barrier(struct kh_stream *s)
{
   if (!s->lens_group && !s->lens_helper)
      return;
   lens_point(s, s->batch->lens->counters, true);
   if (s->lens_group)
      s->lens_group->end = s->lens_point;
   s->lens_group = NULL;
   s->lens_helper = false;
}

static void
lens_encoder_end(struct kh_stream *s)
{
   if (s->lens_render) {
      void *heap = s->batch->lens->counters->heap;
      const uint32_t end = s->lens_render->end;
      kh_x_render_timestamp(s->enc, 1, MTL_RENDER_STAGE_VERTEX, heap, end - 1);
      kh_x_render_timestamp(s->enc, 1, MTL_RENDER_STAGE_FRAGMENT, heap, end);
   }
   if (s->lens_group) {
      lens_point(s, s->batch->lens->counters, false);
      s->lens_group->end = s->lens_point;
   }
   s->lens_render = s->lens_group = NULL;
   s->lens_begun = s->lens_helper = false;
}
