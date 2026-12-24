/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Inputs made here instead of dumped from a guest. Part of kosm_host_fuzz.c.
 */

#define SB_CTX      50u
#define SB_GPA      (512ull << 20)
#define SB_STREAMS  1u                 /* region of streams, and blobs in its upper half */
#define SB_DATA     2u                 /* region of everything else */
#define SB_BYTES    (8u << 20)         /* of each */
#define SB_CHUNK    65536u

/* An input being made: one context, its regions, the stream being written. */
struct sb {
   struct input in;
   uint64_t commits[2];
   uint32_t next, blob;               /* the next stream's and blob's offset */
   uint32_t at;                       /* bytes of the stream so far */
   uint8_t stream[SB_CHUNK];
};

static void
sb_event(struct sb *b, uint32_t type, uint32_t region, uint64_t where, const void *p, uint32_t bytes)
{
   uint8_t *own = in_own(&b->in, bytes);
   memcpy(own, p, bytes);
   const struct ev e = {type, SB_CTX, region, bytes, where, own};
   in_push(&b->in, &e);
}

static struct sb *
sb_new(void)
{
   struct sb *b = calloc(1, sizeof(*b));
   if (!b)
      fail("out of memory");
   b->in.kring_size = 64u << 10;
   b->blob = SB_BYTES / 2;
   struct kosm_k_ctx_open o;
   ctx_open_rec(&o, SB_CTX, SB_GPA, 1);
   sb_event(b, KOSM_DUMP_K, 0, 0, &o, sizeof(o));
   for (uint32_t i = SB_STREAMS; i <= SB_DATA; i++) {
      struct kosm_k_region_new r;
      region_rec(&r, SB_CTX, i, SB_GPA + (1u << 20) + (i - 1) * (uint64_t)SB_BYTES, SB_BYTES);
      if (i == SB_DATA)
         r.flags = 0;
      sb_event(b, KOSM_DUMP_K, 0, 0, &r, sizeof(r));
   }
   return b;
}

static void
sb_free(struct sb *b)
{
   in_free(&b->in);
   free(b);
}

#define SB_RING(b, ...) sb_event(b, KOSM_DUMP_R, 0, 0, &(__VA_ARGS__), sizeof(__VA_ARGS__))
#define SB_PUT(b, ...)  sb_put(b, &(__VA_ARGS__), sizeof(__VA_ARGS__))

static void
sb_put(struct sb *b, const void *rec, uint32_t bytes)
{
   if (b->at + bytes + 4 > SB_CHUNK)
      fail("a made stream is too long");
   memcpy(b->stream + b->at, rec, bytes);
   b->at += bytes;
}

static void
sb_word(struct sb *b, uint32_t op, uint32_t arg)
{
   const uint32_t w = KOSM_HDR(op, 1, arg);
   sb_put(b, &w, 4);
}

static void
sb_begin(struct sb *b)
{
   const struct kosm_s_begin r = {KOSM_HDR(KOSM_OP_S_BEGIN, 2, 0), 0};
   b->at = 0;
   SB_PUT(b, r);
}

/* The stream so far as one commit. */
static void
sb_commit(struct sb *b, uint32_t queue, uint32_t flags)
{
   sb_word(b, KOSM_OP_S_END, 0);
   if (b->next + b->at > SB_BYTES / 2)
      fail("a made input has too many streams");
   sb_event(b, KOSM_DUMP_S, SB_STREAMS, b->next, b->stream, b->at);
   const uint64_t no = ++b->commits[queue];
   const uint32_t rec[6] = {KOSM_HDR(KOSM_OP_COMMIT, 6, queue | flags << 8), 0, (uint32_t)no,
                            (uint32_t)(no >> 32), SB_STREAMS, b->next};
   SB_RING(b, rec);
   b->next += (b->at + 255u) & ~255u;
   b->at = 0;
}

static void
sb_texture(struct sb *b, uint32_t id, uint32_t format, uint32_t samples, uint32_t layers,
           uint32_t usage)
{
   const struct kosm_create_texture t = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_TEXTURE, KOSM_WORDS(t), 0),
      .id = id, .serial = id, .memory = {KOSM_REGION_PRIVATE, 0},
      .type = samples > 1 ? (layers > 1 ? MTL_TEXTURE_TYPE_2D_ARRAY_MULTISAMPLE : MTL_TEXTURE_TYPE_2D_MULTISAMPLE)
                          : (layers > 1 ? MTL_TEXTURE_TYPE_2D_ARRAY : MTL_TEXTURE_TYPE_2D),
      .pixel_format = (uint16_t)format, .width = 64, .height = 64, .depth = 1, .layers = layers,
      .levels = 1, .samples = (uint8_t)samples, .usage = usage,
   };
   SB_RING(b, t);
}
