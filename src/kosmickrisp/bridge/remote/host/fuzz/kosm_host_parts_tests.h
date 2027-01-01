/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 */
#pragma once

/* ------------------------------------------------------------------------
 * Commits in parts (kosm_host_decode.c: commit_part)
 * ------------------------------------------------------------------------ */

#define PARTS_ENCODERS 100u
#define PARTS_BLOCK    (128u << 10)
#define PARTS_DATA     (1u << 20)
#define PARTS_BYTES    (32u << 20)

/* One command buffer of a hundred encoders. Each copies block i to i + 1
 * and every later one waits for it, so the last block has the first one's
 * bytes only if the order holds across the parts. A bad stream ends in an
 * op there is not. */
static void
parts_stream(uint32_t ctx, uint32_t off, bool bad)
{
   uint8_t buf[16384];
   uint32_t n = 0;
#define PUT(...) do { __VA_ARGS__; memcpy(buf + n, &r, sizeof(r)); n += sizeof(r); } while (0)
   PUT(struct kosm_s_begin r = {.hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(r), 0)});
   for (uint32_t i = 0; i < PARTS_ENCODERS; i++) {
      PUT(uint32_t r = KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0));
      PUT(struct kosm_s_copy_buffer r = {
         .hdr = KOSM_HDR(KOSM_OP_S_COPY_BUFFER, KOSM_WORDS(r), 0),
         .src = {1, PARTS_DATA + i * PARTS_BLOCK},
         .dst = {1, PARTS_DATA + (i + 1) * PARTS_BLOCK}, .size = PARTS_BLOCK});
      PUT(struct kosm_s_barrier r = {
         .hdr = KOSM_HDR(KOSM_OP_S_BARRIER, KOSM_WORDS(r), KOSM_BARRIER_STAGES),
         .after = MTL_STAGE_BLIT, .before = MTL_STAGE_BLIT});
      PUT(uint32_t r = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0));
   }
   PUT(uint32_t r = bad ? KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0) : KOSM_HDR(KOSM_OP_S_END, 1, 0));
#undef PUT
   region_write(ctx, 1, off, buf, n);
}

static void
parts_commit(uint32_t ctx, uint64_t no, uint32_t off)
{
   uint32_t rec[6] = {
      KOSM_HDR(KOSM_OP_COMMIT, 6, (KOSM_COMMIT_FEEDBACK << 8) | 0u), 0,
      (uint32_t)no, (uint32_t)(no >> 32), 1, off,
   };
   rstage(ctx, rec, sizeof(rec));
}

/* As long, of encoders with nothing in them: it may run after the close took
 * the context's memory. */
static void
parts_empty_stream(uint32_t ctx, uint32_t off, bool bad)
{
   uint32_t buf[2 + 2 * PARTS_ENCODERS + 1], n = 0;
   buf[n++] = KOSM_HDR(KOSM_OP_S_BEGIN, 2, 0);
   buf[n++] = 0;
   for (uint32_t i = 0; i < PARTS_ENCODERS; i++) {
      buf[n++] = KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0);
      buf[n++] = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0);
   }
   buf[n++] = bad ? KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0) : KOSM_HDR(KOSM_OP_S_END, 1, 0);
   region_write(ctx, 1, off, buf, n * 4);
}

/* Shared event 1, which nobody signals. */
static void
parts_event(uint32_t ctx)
{
   struct kosm_create_sync cs = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_SYNC, KOSM_WORDS(cs), KOSM_SYNC_SHARED_EVENT), .id = 1};
   rput(ctx, &cs, sizeof(cs));
}

static void
parts_wait_event(uint32_t ctx, uint32_t value)
{
   struct kosm_queue_event q = {
      .hdr = KOSM_HDR(KOSM_OP_QUEUE_WAIT, KOSM_WORDS(q), 0), .event = 1,
      .value = {value, 0}};
   rstage(ctx, &q, sizeof(q));
}

/* in order, whole, and complete only once: many commits in a row */
static void
parts_order(void)
{
   const uint32_t C = 60;
   uint8_t *want = malloc(PARTS_BLOCK);
   struct kh_ctx *c = ctx_open_at(C, 64ull << 20, 701, PARTS_BYTES);
   struct kh_region *r = kh_region_get(c, 1);
   if (!r || !r->ptr || r->size < PARTS_DATA + (PARTS_ENCODERS + 1) * (uint64_t)PARTS_BLOCK)
      fail("parts: region 1 is too small");
   parts_stream(C, 0, false);
   uint64_t no = 0;
   for (uint32_t round = 0; round < 20; round++) {
      uint8_t *data = r->ptr + PARTS_DATA;
      for (uint32_t i = 0; i < PARTS_BLOCK; i++)
         want[i] = (uint8_t)(i * 7 + round * 31 + 1);
      memcpy(data, want, PARTS_BLOCK);
      const uint32_t burst = 1 + round % 4;
      for (uint32_t i = 0; i < burst; i++)
         parts_commit(C, ++no, 0);
      rflush_head(C);
      WAIT("parts commit completed", ctx_dead(c) || ld(&c->hdr->completed[0]) >= no);
      if (ctx_dead(c) || ld(&c->hdr->completed[0]) != no)
         fail("parts: a commit in parts did not complete once");
      if (memcmp(data + PARTS_ENCODERS * (size_t)PARTS_BLOCK, want, PARTS_BLOCK))
         fail("parts: the last encoder ran before the ones it waits for");
   }
   ctx_consumed(C);
   if (ld(&c->hdr->compl_head) != no)
      fail("parts: not one completion record a commit");
   const struct kosm_completion *rec = (const void *)(c->block + c->compl_offset);
   for (uint32_t i = 0; i < no && i < c->compl_count; i++)
      if (rec[i].error || !rec[i].gpu_start_ns || rec[i].gpu_end_ns <= rec[i].gpu_start_ns)
         fail("parts: a completion without its times");
   const uint64_t parts = atomic_load(&H->st.parts);
   const char *most = getenv("GUESTHOUSE_KOSM_SPLIT_ENCODERS");
   const uint32_t each = most ? (uint32_t)atoi(most) : KH_SPLIT_ENCODERS;
   if (parts != (each ? no * ((PARTS_ENCODERS - 1) / each) : 0))
      fail("parts: not the number of parts expected");
   ctx_close_at(C, 701);
   free(want);
   printf("PASS parts order: %llu commits of %u encoders in %llu early parts\n",
          (unsigned long long)no, PARTS_ENCODERS, (unsigned long long)parts);
}

/* a stream refused after parts of it were submitted: the commit completes
 * only when those have, and nothing writes its memory after */
static void
parts_refused(void)
{
   const uint32_t B = 61;
   struct kh_ctx *b = ctx_open_at(B, 64ull << 20, 702, PARTS_BYTES);
   struct kh_region *rb = kh_region_get(b, 1);
   memset(rb->ptr + PARTS_DATA, 0x5a, PARTS_BLOCK);
   parts_stream(B, 0, true);
   parts_commit(B, 1, 0);
   rflush_head(B);
   WAIT("parts refused", ctx_dead(b));
   WAIT("parts refused commit completed", b->q[0].done_upto >= 1);
   uint32_t ran = 0, still = 0;
   for (uint32_t i = 1; i <= PARTS_ENCODERS; i++)
      ran += rb->ptr[PARTS_DATA + i * (size_t)PARTS_BLOCK] == 0x5a;
   usleep(50000);
   for (uint32_t i = 1; i <= PARTS_ENCODERS; i++)
      still += rb->ptr[PARTS_DATA + i * (size_t)PARTS_BLOCK] == 0x5a;
   if (ran != still)
      fail("parts: the GPU still ran a commit that had completed");
   ctx_close_at(B, 702);
   puts("PASS parts refused: a refused commit completes when its parts have");
}

/* closes with parts in flight */
static void
parts_closes(void)
{
   const uint32_t L = 62;
   for (uint32_t k = 0; k < 20; k++) {
      ctx_open_at(L, 64ull << 20, 710 + k, PARTS_BYTES);
      parts_stream(L, 0, false);
      for (uint32_t i = 0; i < 1 + k % 5; i++)
         parts_commit(L, i + 1, 0);
      rflush_head(L);
      ctx_close_at(L, 710 + k);
   }
   puts("PASS parts closes: 20 closes with parts in flight");
}

/* Long commits behind an event nobody signals: the close ends at its limit
 * and the host goes, then the parts complete. by_metal: Metal ends the wait
 * itself, after some 5 s. More than one commit, since Metal may give an
 * empty part no time, and one without is not recorded. */
static void
parts_late(bool by_metal)
{
   const uint32_t A = 61;
   struct kh_ctx *a = ctx_open_at(A, 64ull << 20, 702, PARTS_BYTES);
   parts_empty_stream(A, 0, false);
   parts_event(A);
   parts_wait_event(A, 1);
   const uint64_t most = 16;
   for (uint64_t no = 1; no <= most; no++)
      parts_commit(A, no, 0);
   rflush_head(A);
   ctx_consumed(A);
   if (!atomic_load(&H->st.parts))
      fail("parts late: no part was submitted (test broken)");
   void *ev = mtl_retain(kh_obj_get(a, 1, KH_SHARED_EVENT)->mtl);
   ctx_close_at(A, 702);
   if (a->q[0].done_upto)
      fail("parts late: the commits did not wait (test broken)");
   kosm_host_stop(H);
   if (!by_metal)
      kh_x_signal_event_cpu(ev, 1);
   /* a is kept by the helper until its commits are done, which never frees it */
   for (uint32_t i = 0; i < 1000 && ld(&a->q[0].done_upto) < most; i++)
      usleep(10000);
   if (ld(&a->q[0].done_upto) != most)
      fail("parts late: a commit never completed");
   usleep(50000);
   mtl_release(ev);
   printf("PASS parts late: parts that end after the host is gone (%s)\n",
          by_metal ? "by Metal's timeout" : "signalled");
}

/* A refused long commit behind an event nobody signals, with more commits
 * after it than a queue holds completions out of order. The encode thread is
 * through with all of them at once; they complete when the event lets the
 * parts run, each once and in order. long_one: the commit has parts. */
static void
parts_behind(bool long_one)
{
   const uint32_t A = 61;
   const uint64_t most = KH_WINDOW + 60;
   struct kh_ctx *a = ctx_open_at(A, 64ull << 20, 702, PARTS_BYTES);
   /* 0: a good long one, 32K: a long one that ends badly, 64K: only bad */
   parts_empty_stream(A, 0, false);
   parts_empty_stream(A, 32768, true);
   const uint32_t none = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0);
   region_write(A, 1, 65536, &none, sizeof(none));
   parts_event(A);
   parts_wait_event(A, 1);
   parts_commit(A, 1, 0);
   /* the gate holds the encode thread until all are handed to it */
   const uint32_t gate[4] = {KOSM_HDR(KOSM_OP_QUEUE_WAIT_GATE, 4, 0), 3, 1, 0};
   rstage(A, gate, sizeof(gate));
   parts_commit(A, 2, long_one ? 32768 : 65536);
   for (uint64_t no = 3; no <= most; no++)
      parts_commit(A, no, 0);
   rflush_head(A);
   WAIT("parts behind decoded", ld(&a->hdr->ring_tail) == hc[A].head);
   WAIT("parts behind first commit", atomic_load(&a->q[0].submitted_seq) >= 1);
   const uint64_t before = atomic_load(&H->st.parts);
   atomic_store((_Atomic uint64_t *)(a->block + a->events_offset) + 3, 1);
   WAIT("parts behind refused", ctx_dead(a));
   uint64_t t0 = now_ns();
   WAIT("parts behind given up by the encode thread", ld(&a->hdr->consumed) == hc[A].head);
   if (now_ns() - t0 > 1000000000ull)
      fail("parts behind: the encode thread waited for the parts of a refused commit");
   if ((atomic_load(&H->st.parts) > before) != long_one)
      fail("parts behind: parts or none (test broken)");
   usleep(50000);
   if (ld(&a->hdr->completed[0]) || ld(&a->hdr->compl_head))
      fail("parts behind: a commit completed while parts before it still wait");
   kh_x_signal_event_cpu(kh_obj_get(a, 1, KH_SHARED_EVENT)->mtl, 1);
   WAIT("parts behind completed", ld(&a->hdr->completed[0]) >= most);
   usleep(20000);
   if (ld(&a->hdr->completed[0]) != most || ld(&a->hdr->compl_head) != most)
      fail("parts behind: not one completion a commit");
   const struct kosm_completion *rec = (const void *)(a->block + a->compl_offset);
   for (uint64_t no = most - a->compl_count + 1; no <= most; no++) {
      const struct kosm_completion *r = &rec[(no - 1) & (a->compl_count - 1)];
      if (r->commit_no != no || r->error != MTL_COMMAND_QUEUE_ERROR_NOT_PERMITTED)
         fail("parts behind: completions out of order or without their error");
   }
   t0 = now_ns();
   ctx_close_at(A, 702);
   if (now_ns() - t0 > 1000000000ull)
      fail("parts behind: the close waited for commits that are done");
   printf("PASS parts behind: %llu commits refused behind a wait complete once, in order%s\n",
          (unsigned long long)most, long_one ? "" : " (no parts)");
}

/* Commits behind five events nobody signals, the last of them long and
 * refused: its context's close ends at its limit, and no other close waits
 * for its parts. */
static void
parts_hang(void)
{
   const uint32_t A = 61, B = 62;
   struct kh_ctx *a = ctx_open_at(A, 64ull << 20, 702, PARTS_BYTES);
   parts_empty_stream(A, 0, false);
   parts_empty_stream(A, 32768, true);
   parts_event(A);
   for (uint32_t no = 1; no <= 5; no++) {
      parts_wait_event(A, no);
      parts_commit(A, no, no < 5 ? 0 : 32768);
   }
   rflush_head(A);
   WAIT("parts hang refused", ctx_dead(a));
   const uint64_t t0 = now_ns();
   const struct kosm_k_ctx_close cl = {KOSM_OP_K_CTX_CLOSE | 2u << 8 | A << 16, 702};
   kput_raw(&cl, sizeof(cl));
   /* past the limit the closer thread is at the context's end */
   usleep(2100000);
   const uint64_t t1 = now_ns();
   ctx_open_at(B, 128ull << 20, 800, PARTS_BYTES);
   ctx_close_at(B, 800);
   const double other = (now_ns() - t1) / 1e9;
   WAIT("parts hang closed", ld32(&kb->ctx[A].closed) == 702);
   const double own = (now_ns() - t0) / 1e9;
   printf("parts hang: the refused context closed after %.2f s, another after %.2f s\n",
          own, other);
   if (own < 1.9 || own > 3)
      fail("parts hang: the close did not end at its limit");
   if (other > 0.5)
      fail("parts hang: a close waited for another context's parts");
   if (!sentinel_ok())
      fail("parts hang: the sentinel");
   puts("PASS parts hang: a refused context's waiting parts hold no other close");
}

/* A refused commit whose parts run for more than the close's limit in all,
 * though none of them alone does: the close waits for them, since the GPU
 * still writes the context's memory. */
static void
parts_slow(void)
{
   enum { ENCODERS = 400, FILLS = 16 }; /* a dozen parts of some 0.2 s */
   const uint32_t A = 61, bytes = 64u << 20, dst = 1u << 20;
   struct kh_ctx *a = ctx_open_at(A, 1ull << 30, 702, bytes);
   struct {
      uint32_t compute;
      struct kosm_s_fill_buffer fill[FILLS];
      struct kosm_s_barrier barrier;
      uint32_t end_encoder;
   } enc = {
      .compute = KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0),
      .barrier = {.hdr = KOSM_HDR(KOSM_OP_S_BARRIER, KOSM_WORDS(struct kosm_s_barrier),
                                  KOSM_BARRIER_STAGES),
                  .after = MTL_STAGE_BLIT, .before = MTL_STAGE_BLIT},
      .end_encoder = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0),
   };
   for (uint32_t i = 0; i < FILLS; i++)
      enc.fill[i] = (struct kosm_s_fill_buffer){
         .hdr = KOSM_HDR(KOSM_OP_S_FILL_BUFFER, KOSM_WORDS(struct kosm_s_fill_buffer), i + 1),
         .dst = {1, dst}, .length = bytes - dst};
   const uint32_t begin[2] = {KOSM_HDR(KOSM_OP_S_BEGIN, 2, 0), 0};
   const uint32_t bad = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0);
   uint32_t off = 0;
   region_write(A, 1, off, begin, sizeof(begin));
   off += sizeof(begin);
   for (uint32_t i = 0; i < ENCODERS; i++, off += sizeof(enc))
      region_write(A, 1, off, &enc, sizeof(enc));
   region_write(A, 1, off, &bad, sizeof(bad));
   if (off + sizeof(bad) > dst)
      fail("parts slow: the stream reaches into what it fills (test broken)");
   parts_commit(A, 1, 0);
   rflush_head(A);
   WAIT("parts slow refused", ctx_dead(a));
   const uint64_t t0 = now_ns();
   ctx_close_at(A, 702);
   const double s = (now_ns() - t0) / 1e9;
   const uint64_t done = ld(&kb->ctx[A].completed[0]);
   printf("parts slow: closed after %.2f s, %s\n", s, done == 1 ? "completed" : "still running");
   if (done != 1 || atomic_load(&kept_lines))
      fail("parts slow: closed while parts still ran");
   if (s < 2)
      puts("parts slow: the GPU finished within 2 s, the limit was not tried (more fills needed)");
   puts("PASS parts slow: a close waits for a refused commit's parts that run");
}

/* A host that stops while a long commit runs for longer than a stop may take:
 * it does not wait for all of it, and what the GPU still writes to stays. The
 * last encoder's value arrives in the guest's memory after the host is gone.
 * Two contexts do so: the limit is one for both, not one after the other. */
static void
parts_long(void)
{
   enum { ENCODERS = 900, FILLS = 16 };
   const uint32_t A = 61, bytes = 64u << 20, dst = 1u << 20;
   struct kh_ctx *a[2] = {ctx_open_at(A, 1ull << 30, 702, bytes),
                          ctx_open_at(A + 1, (1ull << 30) + (256ull << 20), 703, bytes)};
   volatile uint8_t *data[2] = {kh_region_get(a[0], 1)->ptr, kh_region_get(a[1], 1)->ptr};
   struct {
      uint32_t compute;
      struct kosm_s_fill_buffer fill[FILLS];
      struct kosm_s_barrier barrier;
      uint32_t end_encoder;
   } enc = {
      .compute = KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0),
      .barrier = {.hdr = KOSM_HDR(KOSM_OP_S_BARRIER, KOSM_WORDS(struct kosm_s_barrier),
                                  KOSM_BARRIER_STAGES),
                  .after = MTL_STAGE_BLIT, .before = MTL_STAGE_BLIT},
      .end_encoder = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0),
   };
   const uint32_t begin[2] = {KOSM_HDR(KOSM_OP_S_BEGIN, 2, 0), 0};
   const uint32_t end = KOSM_HDR(KOSM_OP_S_END, 1, 0);
   for (uint32_t k = 0; k < 2; k++) {
      uint32_t off = 0;
      region_write(A + k, 1, off, begin, sizeof(begin));
      off += sizeof(begin);
      for (uint32_t i = 0; i < ENCODERS; i++, off += sizeof(enc)) {
         for (uint32_t f = 0; f < FILLS; f++)
            enc.fill[f] = (struct kosm_s_fill_buffer){
               .hdr = KOSM_HDR(KOSM_OP_S_FILL_BUFFER, KOSM_WORDS(struct kosm_s_fill_buffer),
                               i + 1 < ENCODERS ? 1 : 0xa5),
               .dst = {1, dst}, .length = bytes - dst};
         region_write(A + k, 1, off, &enc, sizeof(enc));
      }
      region_write(A + k, 1, off, &end, sizeof(end));
      if (off + sizeof(end) > dst)
         fail("parts long: the stream reaches into what it fills (test broken)");
      parts_commit(A + k, 1, 0);
      rflush_head(A + k);
      ctx_consumed(A + k);
   }
   const uint64_t t0 = now_ns();
   kosm_host_stop(H);
   const double s = (now_ns() - t0) / 1e9;
   const bool ran = !ld(&a[0]->q[0].done_upto) && !ld(&a[1]->q[0].done_upto);
   printf("parts long: the stop took %.2f s, the commits %s\n", s, ran ? "still run" : "are done");
   if (!ran) {
      puts("parts long: the GPU was through before the limit, nothing was tried (more encoders needed)");
      return;
   }
   if (s > 4.5)
      fail("parts long: the stop waited past its limit");
   if (data[0][dst] == 0xa5 || data[1][dst] == 0xa5)
      fail("parts long: the last encoder is through (test broken)");
   for (uint32_t k = 0; k < 2; k++) {
      /* the helper, which is gone, kept it: no kick */
      for (uint32_t i = 0; i < 2000 && !ld(&a[k]->q[0].done_upto); i++)
         usleep(10000);
      if (ld(&a[k]->q[0].done_upto) != 1)
         fail("parts long: the commit never completed");
      if (a[k]->q[0].done_error[1])
         fail("parts long: the GPU's work failed after the host was gone");
      if (data[k][dst] != 0xa5 || data[k][bytes - 1] != 0xa5)
         fail("parts long: the last encoder's bytes did not arrive");
   }
   printf("PASS parts long: a stop leaves work that runs its memory (done after %.2f s)\n",
          (now_ns() - t0) / 1e9);
}

/* The queue barriers the host's encoders get, in the order of encoding: the
 * cached IMP of each encoder class is replaced by one that takes notes. */
static struct {
   _Atomic uint32_t count;
   struct { uint32_t kind, after, before; } at[4 * PARTS_ENCODERS];
} barriers;
static void (*barrier_render)(void *, void *, uint64_t, uint64_t, uint64_t);
static void (*barrier_compute)(void *, void *, uint64_t, uint64_t, uint64_t);

static void
barrier_note(uint32_t kind, uint64_t after, uint64_t before)
{
   const uint32_t i = atomic_load(&barriers.count);
   if (i < sizeof(barriers.at) / sizeof(barriers.at[0])) {
      barriers.at[i].kind = kind;
      barriers.at[i].after = (uint32_t)after;
      barriers.at[i].before = (uint32_t)before;
   }
   atomic_store(&barriers.count, i + 1); /* one encode thread */
}

static void
barrier_on_render(void *enc, void *sel, uint64_t after, uint64_t before, uint64_t options)
{
   barrier_note(1, after, before);
   barrier_render(enc, sel, after, before, options);
}

static void
barrier_on_compute(void *enc, void *sel, uint64_t after, uint64_t before, uint64_t options)
{
   barrier_note(2, after, before);
   barrier_compute(enc, sel, after, before, options);
}

/* Finds the classes with an encoder of each kind of its own, never committed. */
static void
barriers_watch(void *texture)
{
   void *alloc = mtl_new_command_allocator(H->device);
   void *cb = mtl_new_command_buffer(H->device);
   mtl_begin_command_buffer(cb, alloc);
   void *enc = mtl_new_compute_command_encoder(cb);
   struct kh_common_enc_imps *c = (void *)&kh_imp_compute_enc(enc)->common;
   mtl_end_encoding(enc);
   mtl_release(enc);
   void *d = mtl_new_render_pass_descriptor();
   mtl_render_pass_attachment_descriptor_set_texture(
      mtl_render_pass_descriptor_get_color_attachment(d, 0), texture);
   enc = mtl_new_render_command_encoder_with_descriptor(cb, d);
   struct kh_common_enc_imps *r = (void *)&kh_imp_render_enc(enc)->common;
   mtl_end_encoding(enc);
   mtl_release(enc);
   mtl_release(d);
   mtl_end_command_buffer(cb);
   mtl_release(cb);
   mtl_release(alloc);
   if (!c->barrier_after_queue_stages || !r->barrier_after_queue_stages)
      fail("parts barrier: no IMP to replace (test broken)");
   barrier_compute = c->barrier_after_queue_stages;
   c->barrier_after_queue_stages = barrier_on_compute;
   barrier_render = r->barrier_after_queue_stages;
   r->barrier_after_queue_stages = barrier_on_render;
}

/* An encoder's barrier for the encoders after it survives the end of a part:
 * whether the next encoder has its stages, or only one much later. */
static void
parts_barrier(void)
{
   const uint32_t C = 60, LATER = 40;
   struct kh_ctx *c = ctx_open_at(C, 64ull << 20, 701, PARTS_BYTES);
   struct kosm_create_texture rt = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_TEXTURE, KOSM_WORDS(rt), 0),
      .id = 10, .serial = 1, .type = MTL_TEXTURE_TYPE_2D, .pixel_format = KH_SHOW_BGRA8,
      .width = 16, .height = 16, .depth = 1, .layers = 1, .levels = 1, .samples = 1,
      .usage = 0x04 /* RenderTarget */, .memory = {KOSM_REGION_PRIVATE, 0},
   };
   rput(C, &rt, sizeof(rt));
   ctx_consumed(C);
   if (ctx_dead(c))
      fail("parts barrier: no texture");
   barriers_watch(kh_obj_get(c, 10, KH_TEXTURE)->mtl);

   /* each of a hundred encoders holds back the next one */
   parts_stream(C, 0, false);
   parts_commit(C, 1, 0);
   rflush_head(C);
   WAIT("parts barrier chain", ctx_dead(c) || ld(&c->hdr->completed[0]) >= 1);
   uint32_t n = atomic_load(&barriers.count), good = 0;
   for (uint32_t i = 0; i < n && i < PARTS_ENCODERS; i++)
      good += barriers.at[i].kind == 2 && barriers.at[i].after == MTL_STAGE_BLIT &&
              barriers.at[i].before == MTL_STAGE_BLIT;
   printf("parts barrier: %u of %u encoders wait for the one before\n", good, PARTS_ENCODERS - 1);
   if (n != PARTS_ENCODERS - 1 || good != n)
      fail("parts barrier: an encoder does not wait for the one before it");

   /* a dispatch the fragment stage waits for, compute encoders over the end
    * of a part, then the render pass (the last encoder above left a blit) */
   uint32_t buf[1024];
   n = 0;
#define PUT(...) do { __VA_ARGS__; memcpy(buf + n, &r, sizeof(r)); n += sizeof(r) / 4; } while (0)
   PUT(struct kosm_s_begin r = {.hdr = KOSM_HDR(KOSM_OP_S_BEGIN, KOSM_WORDS(r), 0)});
   for (uint32_t i = 0; i < LATER; i++) {
      PUT(uint32_t r = KOSM_HDR(KOSM_OP_S_COMPUTE_BEGIN, 1, 0));
      if (i == 0)
         PUT(struct kosm_s_barrier r = {
            .hdr = KOSM_HDR(KOSM_OP_S_BARRIER, KOSM_WORDS(r), KOSM_BARRIER_STAGES),
            .after = MTL_STAGE_DISPATCH, .before = MTL_STAGE_FRAGMENT});
      PUT(uint32_t r = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0));
   }
   PUT(struct { struct kosm_s_render_begin rb; struct kosm_attachment att; } r = {
      .rb = {.hdr = KOSM_HDR(KOSM_OP_S_RENDER_BEGIN, KOSM_WORDS(r), 1u /* color 0 */),
             .width = 16, .height = 16, .layers = 1, .samples = 1},
      .att = {.texture = 10, .actions = 1u << KOSM_ATT_STORE_SHIFT}});
   PUT(uint32_t r = KOSM_HDR(KOSM_OP_S_END_ENCODER, 1, 0));
   PUT(uint32_t r = KOSM_HDR(KOSM_OP_S_END, 1, 0));
#undef PUT
   region_write(C, 1, 65536, buf, n * 4);
   const uint64_t parts = atomic_load(&H->st.parts);
   const uint32_t from = atomic_load(&barriers.count);
   parts_commit(C, 2, 65536);
   rflush_head(C);
   WAIT("parts barrier later", ctx_dead(c) || ld(&c->hdr->completed[0]) >= 2);
   if (ctx_dead(c) || atomic_load(&H->st.parts) == parts)
      fail("parts barrier: refused, or in one part (test broken)");
   n = atomic_load(&barriers.count);
   if (n != from + 2 || barriers.at[from].kind != 2 || barriers.at[from + 1].kind != 1 ||
       barriers.at[from + 1].after != MTL_STAGE_DISPATCH ||
       barriers.at[from + 1].before != MTL_STAGE_FRAGMENT)
      fail("parts barrier: the render pass does not wait for the dispatch before it");
   ctx_close_at(C, 701);
   puts("PASS parts barrier: pending barriers go on over the end of a part");
}

/* ------------------------------------------------------------------------
 * Multi draws (kosm_host_multi_tests.h) in commits in parts
 * ------------------------------------------------------------------------ */

#define PM_ROUNDS 7u

static uint32_t pm_encoders;

static uint32_t
pm_each(void)
{
   const char *most = getenv("GUESTHOUSE_KOSM_SPLIT_ENCODERS");
   return most ? (uint32_t)atoi(most) : KH_SPLIT_ENCODERS;
}

static void
pm_empty(uint32_t n)
{
   for (uint32_t i = 0; i < n; i++, pm_encoders++) {
      md_word(KOSM_OP_S_COMPUTE_BEGIN, 0);
      md_word(KOSM_OP_S_END_ENCODER, 0);
   }
}

static void
pm_prepare(const struct md_case *k, uint32_t slot)
{
   md_compute();
   md_prepare(k, slot);
   md_word(KOSM_OP_S_END_ENCODER, 0);
   pm_encoders++;
}

/* The guest's barrier names the passes before alone: that the draw waits for
 * the prepare is the helper's to say. */
static void
pm_draw(uint32_t slot)
{
   md_render(11, 0);
   ((struct kosm_s_barrier *)(md_stream + md_at - sizeof(struct kosm_s_barrier)))->after =
      MTL_STAGE_FRAGMENT;
   const struct kosm_s_table t = {KOSM_HDR(KOSM_OP_S_RENDER_TABLE, KOSM_WORDS(t), 3), 60};
   md_put(&t, sizeof(t));
   md_word(KOSM_OP_S_RENDER_PIPELINE, 34);
   md_word(KOSM_OP_S_MULTI_DRAW, slot);
   md_word(KOSM_OP_S_END_ENCODER, 0);
   pm_encoders++;
}

/* The barriers of compute encoders that hold back the vertex stage of later
 * ones: the streams here have none, so they are the helper's, one a prepare.
 * Counted, since the images come out right without them too. */
static _Atomic uint32_t pm_barriers;
static void (*pm_barrier_after)(id, SEL, uint64_t, uint64_t, uint64_t);

static void
pm_barrier_note(id enc, SEL sel, uint64_t after, uint64_t before, uint64_t options)
{
   if ((after & MTL_STAGE_DISPATCH) && (before & MTL_STAGE_VERTEX))
      atomic_fetch_add(&pm_barriers, 1);
   pm_barrier_after(enc, sel, after, before, options);
}

static void
pm_barriers_watch(void)
{
   void *alloc = mtl_new_command_allocator(H->device);
   void *cb = mtl_new_command_buffer(H->device);
   mtl_begin_command_buffer(cb, alloc);
   void *enc = mtl_new_compute_command_encoder(cb);
   Method m = class_getInstanceMethod(
      object_getClass((id)enc),
      sel_registerName("barrierAfterStages:beforeQueueStages:visibilityOptions:"));
   if (!m)
      fail("parts multi: no barrier method to watch (test broken)");
   pm_barrier_after = (void (*)(id, SEL, uint64_t, uint64_t, uint64_t))
      method_setImplementation(m, (IMP)pm_barrier_note);
   mtl_end_encoding(enc);
   mtl_release(enc);
   mtl_end_command_buffer(cb);
   mtl_release(cb);
   mtl_release(alloc);
}

static void
pm_cases(struct md_case *k, uint32_t n)
{
   for (uint32_t i = 0; i < n; i++) {
      k[i] = (struct md_case){MTL_PRIMITIVE_TYPE_TRIANGLE, 0, true, 20, 0, 60000,
                              50000 - (int)i * 6000, 0, MD_ARGS + i * 1200000, MD_COUNTS + i * 8};
      md_fill_args(&k[i], 300000 + i);
   }
}

/* A long commit that prepares a slot in one part and draws it in the next or
 * the one after, over the same memory each round. */
static void
pm_stream(const struct md_case *k)
{
   const uint32_t each = pm_each() ? pm_each() : KH_SPLIT_ENCODERS;
   md_begin();
   md_bind();
   md_clear_texture();
   pm_encoders = 1;
   for (uint32_t i = 0; i < PM_ROUNDS; i++) {
      /* the prepare ends a part */
      pm_empty((each - 1 + each - pm_encoders % each) % each);
      pm_prepare(&k[i], 0);
      if (i & 1)
         pm_empty(each);
      pm_draw(0);
      md_read_back(11, i);
      pm_encoders++;
   }
}

/* the images of pm_stream against the same draws one by one */
static void
pm_compare(const struct md_case *k, const char *what)
{
   for (uint32_t i = 0; i < PM_ROUNDS; i++) {
      md_begin();
      md_bind();
      md_clear_texture();
      md_render(10, 33);
      md_one_by_one(&k[i]);
      md_word(KOSM_OP_S_END_ENCODER, 0);
      md_read_back(10, PM_ROUNDS);
      md_commit(32u << 20);
      md_wait();
      md_compare(PM_ROUNDS, i, what);
      if (md_drawn(i) < 10000)
         fail("parts multi: the images are empty");
   }
}

/* A slot prepared in one part and drawn in a later one; a commit refused with
 * its parts still waiting, whose slabs stay; closes with such commits running. */
static void
parts_multi(void)
{
   if (!(H->dp->caps.features & KOSM_FEATURE_MULTI_DRAW)) {
      puts("SKIP parts multi: the helper does not offer it");
      return;
   }
   struct md_case k[PM_ROUNDS];
   md_open(750);
   pm_cases(k, PM_ROUNDS);
   pm_barriers_watch();
   uint64_t parts = atomic_load(&H->st.parts);
   for (uint32_t i = 0; i < 3; i++) {
      pm_stream(k);
      md_commit(i << 20);
   }
   md_wait();
   parts = atomic_load(&H->st.parts) - parts;
   if (pm_each() ? parts < 3 * PM_ROUNDS : parts != 0)
      fail("parts multi: not the number of parts expected");
   if (atomic_load(&pm_barriers) != 3 * PM_ROUNDS)
      fail("parts multi: a draw is not held back until its prepare is done");
   if (kh_multi_commands(md_ctx->q[0].multi) > 1u << 19)
      fail("parts multi: the slabs were not used again");
   pm_compare(k, "prepared and drawn in two parts");

   /* one that ends badly, behind an event nobody signals yet */
   parts_event(MD_CTX);
   parts_wait_event(MD_CTX, 1);
   rflush_head(MD_CTX);
   const uint64_t before = md_commits;
   pm_stream(k);
   pm_prepare(&k[0], 1);
   md_word(KOSM_OP_S_END_ENCODER, 0);
   md_commit(0);
   WAIT("parts multi refused", ctx_dead(md_ctx));
   WAIT("parts multi given up", ld(&md_ctx->hdr->consumed) == hc[MD_CTX].head);
   usleep(20000);
   if (pm_each() && (ld(&md_ctx->q[0].done_upto) != before || !md_ctx->q[0].multi))
      fail("parts multi: a refused commit completed, or lost its slabs, with parts waiting");
   kh_x_signal_event_cpu(kh_obj_get(md_ctx, 1, KH_SHARED_EVENT)->mtl, 1);
   WAIT("parts multi refused commit completed", ld(&md_ctx->q[0].done_upto) == before + 1);
   ctx_close_at(MD_CTX, 750);

   for (uint32_t i = 0; i < 12; i++) {
      md_open(760 + i);
      pm_cases(k, PM_ROUNDS);
      for (uint32_t c = 0; c < 1 + i % 3; c++) {
         pm_stream(k);
         md_commit(c << 20);
      }
      usleep(i * 700);
      ctx_close_at(MD_CTX, 760 + i);
   }
   if (!sentinel_ok())
      fail("parts multi: the sentinel");
   printf("PASS parts multi: slots drawn a part later (%llu early parts), a refusal, 12 closes\n",
          (unsigned long long)parts);
}

/* A close ends at its limit with a multi draw behind an event: its slabs stay
 * until the last completion, and go with it. What else the draw uses is kept
 * alive here, so that the image shows whether it still had its commands. */
static void
parts_multi_late(void)
{
   if (!(H->dp->caps.features & KOSM_FEATURE_MULTI_DRAW)) {
      puts("SKIP parts multi-late: the helper does not offer it");
      return;
   }
   struct md_case k[PM_ROUNDS];
   md_open(750);
   pm_cases(k, PM_ROUNDS);
   struct kh_ctx *a = md_ctx;
   struct kh_queue *q = &a->q[0];
   /* the images it must make, and the same commit once more, waiting */
   pm_stream(k);
   md_commit(0);
   md_wait();
   pm_compare(k, "before the close");
   uint8_t *images = kh_region_get(a, 1)->ptr + MD_OUT;
   uint8_t *want = malloc(PM_ROUNDS * MD_IMAGE);
   memcpy(want, images, PM_ROUNDS * MD_IMAGE);
   memset(images, 0, PM_ROUNDS * MD_IMAGE);
   parts_event(MD_CTX);
   parts_wait_event(MD_CTX, 1);
   rflush_head(MD_CTX);
   pm_stream(k);
   md_commit(0);
   ctx_consumed(MD_CTX);
   const uint64_t most = md_commits;

   void *ev = mtl_retain(kh_obj_get(a, 1, KH_SHARED_EVENT)->mtl);
   void *set = mtl_new_residency_set(H->device);
   mtl_residency_set_add_allocation(set, mtl_retain(kh_region_get(a, 1)->buffer));
   for (uint32_t t = 10; t < 13; t++)
      mtl_residency_set_add_allocation(set, mtl_retain(kh_obj_get(a, t, KH_TEXTURE)->mtl));
   mtl_retain(kh_obj_get(a, 60, KH_ARG_TABLE)->mtl);
   mtl_residency_set_commit(set);
   mtl_command_queue_add_residency_set(q->mtl_queue, set);
   ctx_close_at(MD_CTX, 750);
   if (ld(&q->done_upto) != most - 1)
      fail("parts multi-late: the commit did not wait (test broken)");
   if (!q->multi)
      fail("parts multi-late: the close freed commands that wait for the GPU");
   kosm_host_stop(H);
   kh_x_signal_event_cpu(ev, 1);
   for (uint32_t i = 0; i < 1000 &&
        (ld(&q->done_upto) < most || atomic_load_explicit(&a->callbacks, memory_order_acquire));
        i++)
      usleep(10000);
   if (ld(&q->done_upto) != most || atomic_load_explicit(&a->callbacks, memory_order_acquire) ||
       q->done_error[most % KH_WINDOW])
      fail("parts multi-late: the commit failed or never completed");
   if (q->multi)
      fail("parts multi-late: the last completion left the slabs");
   if (memcmp(images, want, PM_ROUNDS * MD_IMAGE))
      fail("parts multi-late: other images than before the close");
   puts("PASS parts multi-late: slabs stay past a close's limit, until the last completion");
}

/* A host that stops while a slot prepared in the first part waits for its draw
 * in the last one, behind more work than a stop waits for. */
static void
parts_multi_long(void)
{
   if (!(H->dp->caps.features & KOSM_FEATURE_MULTI_DRAW)) {
      puts("SKIP parts multi-long: the helper does not offer it");
      return;
   }
   enum { ENCODERS = 900, FILLS = 16 };
   const uint32_t dst = 4u << 20;
   struct md_case k;
   md_open(750);
   pm_cases(&k, 1);
   struct kh_ctx *a = md_ctx;
   md_begin();
   md_bind();
   md_clear_texture();
   md_render(10, 33);
   md_one_by_one(&k);
   md_word(KOSM_OP_S_END_ENCODER, 0);
   md_read_back(10, 0);
   md_commit(0);
   md_wait();

   md_begin();
   md_bind();
   pm_prepare(&k, 0);
   for (uint32_t i = 0; i < ENCODERS; i++) {
      md_compute();
      for (uint32_t f = 0; f < FILLS; f++) {
         const struct kosm_s_fill_buffer r = {
            .hdr = KOSM_HDR(KOSM_OP_S_FILL_BUFFER, KOSM_WORDS(r), 1),
            .dst = {1, dst}, .length = MD_ARGS - dst};
         md_put(&r, sizeof(r));
      }
      md_word(KOSM_OP_S_END_ENCODER, 0);
   }
   pm_draw(0);
   md_read_back(11, 1);
   if (md_at > dst)
      fail("parts multi-long: the stream reaches into what it fills (test broken)");
   md_commit(0);
   ctx_consumed(MD_CTX);
   const uint64_t t0 = now_ns();
   kosm_host_stop(H);
   const double s = (now_ns() - t0) / 1e9;
   if (ld(&a->q[0].done_upto) == md_commits) {
      printf("parts multi-long: the GPU was through after %.2f s, nothing was tried\n", s);
      return;
   }
   if (s > 4.5)
      fail("parts multi-long: the stop waited past its limit");
   if (!a->q[0].multi)
      fail("parts multi-long: the stop freed commands that wait for the GPU");
   for (uint32_t i = 0; i < 3000 && ld(&a->q[0].done_upto) < md_commits; i++)
      usleep(10000);
   if (ld(&a->q[0].done_upto) != md_commits || a->q[0].done_error[md_commits % KH_WINDOW])
      fail("parts multi-long: the commit failed or never completed");
   const uint8_t *images = kh_region_get(a, 1)->ptr + MD_OUT;
   if (memcmp(images, images + MD_IMAGE, MD_IMAGE))
      fail("parts multi-long: the draw after the stop made another image");
   printf("PASS parts multi-long: a stop after %.2f s leaves a draw its commands\n", s);
}

/* Hitting KH_PART_ALLOCATORS early parts in flight on one queue: later
 * encoders stay undivided without blocking or refusing, and splitting
 * resumes once earlier parts complete. */
static void
parts_cap(void)
{
   const uint32_t each = pm_each();
   const uint32_t per = each ? (PARTS_ENCODERS - 1) / each : 0;
   if (!per) {
      puts("SKIP parts cap: stream does not split");
      return;
   }
   const uint32_t burst = KH_PART_ALLOCATORS / per + 3;
   const uint32_t C = 63;
   struct kh_ctx *c = ctx_open_at(C, 64ull << 20, 709, PARTS_BYTES);
   struct kh_region *r = kh_region_get(c, 1);
   if (!r || !r->ptr)
      fail("parts cap: missing region 1");
   parts_empty_stream(C, 0, false);
   parts_stream(C, 32768, false);
   parts_event(C);
   parts_wait_event(C, 1);
   const uint64_t before = atomic_load(&H->st.parts);
   for (uint32_t i = 1; i <= burst; i++)
      parts_commit(C, i, 0);
   rflush_head(C);
   ctx_consumed(C);
   if (ctx_dead(c))
      fail("parts cap: context refused at KH_PART_ALLOCATORS");
   if (atomic_load(&c->q[0].parts_out) != KH_PART_ALLOCATORS ||
       atomic_load(&H->st.parts) - before != KH_PART_ALLOCATORS)
      fail("parts cap: expected KH_PART_ALLOCATORS early parts in flight");
   kh_x_signal_event_cpu(kh_obj_get(c, 1, KH_SHARED_EVENT)->mtl, 1);
   WAIT("parts cap burst completed", ctx_dead(c) || ld(&c->hdr->completed[0]) >= burst);
   if (ctx_dead(c) || atomic_load(&c->q[0].parts_out) != 0)
      fail("parts cap: early parts did not drain");
   /* Splitting resumes immediately on the next long commit. */
   uint8_t *data = r->ptr + PARTS_DATA;
   uint8_t *want = malloc(PARTS_BLOCK);
   for (uint32_t i = 0; i < PARTS_BLOCK; i++)
      want[i] = (uint8_t)(i * 13 + 5);
   memcpy(data, want, PARTS_BLOCK);
   const uint64_t after_burst = atomic_load(&H->st.parts);
   parts_commit(C, burst + 1, 32768);
   rflush_head(C);
   WAIT("parts cap recovery completed", ctx_dead(c) || ld(&c->hdr->completed[0]) >= burst + 1);
   if (ctx_dead(c) || memcmp(data + PARTS_ENCODERS * (size_t)PARTS_BLOCK, want, PARTS_BLOCK))
      fail("parts cap: recovery commit order broken");
   if (atomic_load(&H->st.parts) - after_burst != per)
      fail("parts cap: splitting did not resume after parts drained");
   free(want);
   ctx_close_at(C, 709);
   printf("PASS parts cap: %u commits hit %u early parts in flight, overflowed cleanly, resumed (%u parts)\n",
          burst, KH_PART_ALLOCATORS, per);
}

/* parts [order|barrier|refused|closes|late|behind|behind-short|hang|cap|slow|long|multi|multi-late|multi-long|late-metal]:
 * all but the last without one, each in a helper of its own, side by side but
 * for those that keep the GPU busy */
static int
test_parts(int argc, char **argv)
{
   static const char *const names[] = {
      "order", "barrier", "refused", "closes", "late", "behind", "behind-short", "hang", "cap",
      "multi", "multi-late", "slow", "long", "multi-long",
   };
   enum { N = sizeof(names) / sizeof(names[0]), HEAVY = 3 };
   if (argc == 0) {
      pid_t pid[N];
      const char *bad = NULL;
      fflush(stdout);
      for (unsigned i = 0, from = 0; i < N; i++) {
         pid[i] = fork();
         if (pid[i] == 0) {
            execl(self, self, "parts", names[i], (char *)NULL);
            _exit(127);
         }
         /* the last ones keep the GPU busy for seconds */
         if (i + 1 < N - HEAVY)
            continue;
         for (; from <= i; from++) {
            int st = 0;
            if (pid[from] < 0 || waitpid(pid[from], &st, 0) != pid[from] || !WIFEXITED(st) ||
                WEXITSTATUS(st)) {
               fprintf(stderr, "parts %s failed\n", names[from]);
               bad = names[from];
            }
         }
      }
      if (bad)
         fail(bad);
      puts("PASS parts");
      return 0;
   }
   setenv("GUESTHOUSE_KOSM_IMP_CACHE", "1", 1); /* barriers_watch */
   start_helper(true);
   if (!strcmp(argv[0], "order"))
      parts_order();
   else if (!strcmp(argv[0], "barrier"))
      parts_barrier();
   else if (!strcmp(argv[0], "refused"))
      parts_refused();
   else if (!strcmp(argv[0], "closes"))
      parts_closes();
   else if (!strcmp(argv[0], "late") || !strcmp(argv[0], "late-metal"))
      parts_late(argv[0][4] != 0);
   else if (!strcmp(argv[0], "behind") || !strcmp(argv[0], "behind-short"))
      parts_behind(argv[0][6] == 0);
   else if (!strcmp(argv[0], "hang"))
      parts_hang();
   else if (!strcmp(argv[0], "cap"))
      parts_cap();
   else if (!strcmp(argv[0], "slow"))
      parts_slow();
   else if (!strcmp(argv[0], "long"))
      parts_long();
   else if (!strcmp(argv[0], "multi"))
      parts_multi();
   else if (!strcmp(argv[0], "multi-late"))
      parts_multi_late();
   else if (!strcmp(argv[0], "multi-long"))
      parts_multi_long();
   else
      fail("parts order|barrier|refused|closes|late|behind|behind-short|hang|cap|slow|long|multi|multi-late|multi-long|late-metal");
   return 0;
}
