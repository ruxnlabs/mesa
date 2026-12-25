/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Render pass attachments: what Metal does not take of one must refuse the
 * context and never reach Metal, whose validation layer ends the process on
 * it (and on a store action it does not know Metal itself does). Each case is
 * an input of its own; those of regress/ are written from here:
 * kosm_host_fuzz attachments DIR. Part of kosm_host_fuzz.c.
 */

struct at_one {
   uint16_t format;                   /* 0: no such attachment */
   uint8_t samples, store, resolve;   /* resolve: 1 into its own format, 2 into BGRA8Unorm_sRGB */
   uint8_t late;                      /* 1 + the action of an S_STORE_ACTION, 0 none */
};

#define AT_LATE_ABSENT  1u             /* an S_STORE_ACTION for colour 5 */
#define AT_TWICE        2u             /* colour 0 as colour 1 too */
#define AT_TWO_DS       4u             /* the stencil in a texture of its own */
#define AT_LAYERS       8u             /* from slice 2 on four layers of four */
#define AT_NO_USAGE     16u            /* textures without RenderTarget usage */
#define AT_FILTER           32u        /* resolve filter 2 */
#define AT_FENCE            64u        /* fences with other encoders' stages */
#define AT_NO_RESOLVE_USAGE 128u       /* resolve texture without RenderTarget usage */
#define AT_TWO_DS_RESOLVE   256u       /* depth and stencil resolved into two textures */
#define AT_DESTROY_RACE     512u       /* destroy attachments right after COMMIT */

struct at_case {
   const char *name;
   bool refused;
   struct at_one color, depth, stencil;
   uint32_t how;
   const char *file;                  /* of regress/, if it has one */
};

#define Z32 252
#define S8 253
#define ZS 260
#define BG 80
#define UI 73 /* RGBA8Uint */
static const struct at_case at_cases[] = {
   {"colour store", false, {BG, 1, 1}},
   {"colour, no store", false, {BG, 1, 0}},
   {"colour unknown, then store", false, {BG, 1, 4, 0, 2}},
   {"colour resolved", false, {BG, 4, 2, 1}},
   {"colour resolved into non-render-target", false, {BG, 4, 2, 1}, {0}, {0}, AT_NO_RESOLVE_USAGE},
   {"colour kept and resolved", false, {BG, 4, 3, 1}},
   {"colour unknown, resolved late", false, {BG, 4, 4, 1, 4}},
   {"colour unknown to the end", false, {BG, 4, 4, 1}},
   {"integer colour", false, {UI, 4, 1}},
   {"depth with custom samples", false, {0}, {Z32, 4, 5}},
   {"depth and stencil", false, {BG, 1, 1}, {ZS, 1, 1}, {ZS, 1, 0}},
   {"depth and stencil apart", false, {BG, 1, 1}, {Z32, 1, 1}, {S8, 1, 1}},
   {"depth and stencil resolved", false, {0}, {ZS, 4, 2, 1}, {ZS, 4, 2, 1}},
   {"depth kept, stencil resolved late", false, {0}, {ZS, 4, 4, 1, 4}, {ZS, 4, 4, 1, 3}},
   {"fences of other stages", false, {BG, 1, 1}, {0}, {0}, AT_FENCE},

   {"colour custom depth store", true, {BG, 1, 5}, {0}, {0}, 0, "14-colour-store-5-refused"},
   {"colour resolve without a texture", true, {BG, 4, 2}, {0}, {0}, 0, "15-colour-resolve-nothing-refused"},
   {"colour store and resolve without a texture", true, {BG, 4, 3}},
   {"colour resolve of one sample", true, {BG, 1, 2}},
   {"colour resolve texture not resolved into", true, {BG, 4, 1, 1}},
   {"colour resolved into another format", true, {BG, 4, 2, 2}},
   {"integer colour resolved", true, {UI, 4, 2, 1}},
   {"depth resolve without a texture", true, {0}, {Z32, 4, 2}, {0}, 0, "16-depth-resolve-nothing-refused"},
   {"depth store and resolve without a texture", true, {0}, {Z32, 4, 3}},
   {"depth resolve texture not resolved into", true, {0}, {Z32, 4, 5, 1}},
   {"stencil custom depth store", true, {0}, {0}, {S8, 1, 5}, 0, "17-stencil-store-5-refused"},
   {"stencil resolve without a texture", true, {0}, {0}, {S8, 4, 2}},
   {"stencil resolve filter", true, {0}, {0}, {S8, 4, 2, 1}, AT_FILTER},
   {"depth resolved, stencil kept", true, {0}, {ZS, 4, 2, 1}, {ZS, 4, 1}},
   {"colour in a depth format", true, {Z32, 1, 1}},
   {"depth in a colour format", true, {0}, {BG, 1, 1}},
   {"stencil in a depth format", true, {0}, {0}, {Z32, 1, 1}},
   {"no render target", true, {BG, 1, 1}, {0}, {0}, AT_NO_USAGE},
   {"one texture as two colours", true, {BG, 1, 1}, {0}, {0}, AT_TWICE},
   {"two textures of depth and stencil", true, {0}, {ZS, 1, 1}, {ZS, 1, 1}, AT_TWO_DS},
   {"depth and stencil resolved into two places", true, {0}, {ZS, 4, 2, 1}, {ZS, 4, 2, 1}, AT_TWO_DS_RESOLVE},
   {"layers past the slices", true, {BG, 1, 1}, {0}, {0}, AT_LAYERS},
   {"late colour custom depth store", true, {BG, 1, 4, 0, 6}, {0}, {0}, 0, "18-late-store-5-refused"},
   {"late colour resolve without a texture", true, {BG, 4, 4, 0, 3}},
   {"late colour store beside a resolve texture", true, {BG, 4, 4, 1, 2}},
   {"late unknown", true, {BG, 1, 4, 0, 5}},
   {"late action of a known one", true, {BG, 1, 1, 0, 1}},
   {"late action of no attachment", true, {BG, 1, 4}, {0}, {0}, AT_LATE_ABSENT},
   {"late depth resolve without a texture", true, {0}, {Z32, 4, 4, 0, 3}},
   {"late stencil store and resolve without a texture", true, {0}, {0}, {S8, 4, 4, 0, 4}},
};

static struct sb *
at_input(const struct at_case *k)
{
   struct sb *b = sb_new();
   const struct at_one *one[3] = {&k->color, &k->depth, &k->stencil};
   const uint32_t usage = k->how & AT_NO_USAGE ? 1 : 5, layers = k->how & AT_LAYERS ? 4 : 1;
   const uint32_t resolve_usage = k->how & AT_NO_RESOLVE_USAGE ? 1 : usage;
   for (uint32_t i = 0; i < 3; i++)
      if (one[i]->format) {
         sb_texture(b, 10 + i, one[i]->format, one[i]->samples, layers, usage);
         sb_texture(b, 20 + i, one[i]->resolve == 2 ? 81 : one[i]->format, 1, layers, resolve_usage);
      }
   const struct kosm_create_sync fence = {
      .hdr = KOSM_HDR(KOSM_OP_CREATE_SYNC, KOSM_WORDS(fence), KOSM_SYNC_FENCE), .id = 30};
   SB_RING(b, fence);
   sb_begin(b);
   struct {
      struct kosm_s_render_begin b;
      struct kosm_attachment a[4];
   } r = {.b = {.width = 64, .height = 64, .layers = (uint16_t)layers, .samples = 1}};
   uint32_t n = 0, mask = 0;
   for (uint32_t i = 0; i < 3; i++) {
      if (!one[i]->format)
         continue;
      /* a depth and stencil texture is both attachments */
      const uint32_t t = i == 2 && k->depth.format == ZS && !(k->how & AT_TWO_DS) ? 1 : i;
      const uint32_t rt =
         i == 2 && k->depth.format == ZS && !(k->how & (AT_TWO_DS | AT_TWO_DS_RESOLVE)) ? 1 : i;
      const struct kosm_attachment a = {
         .texture = 10 + t, .resolve_texture = one[i]->resolve ? 20 + rt : 0,
         .slice = k->how & AT_LAYERS ? 2 : 0,
         .actions = (uint8_t)((k->how & AT_DESTROY_RACE ? 2u : 1u) << KOSM_ATT_LOAD_SHIFT |
                              one[i]->store << KOSM_ATT_STORE_SHIFT |
                              (one[i]->resolve ? KOSM_ATT_RESOLVE : 0)),
         .resolve_filter = k->how & AT_FILTER ? 2 : 0,
      };
      r.a[n++] = a;
      mask |= i ? 0x80u << i : 1u;
      if (!i && k->how & AT_TWICE) {
         r.a[n++] = a;
         mask |= 2;
      }
   }
   const uint32_t clear_words =
      k->how & AT_DESTROY_RACE
         ? (one[0]->format ? 4u : 0u) + (one[1]->format ? 1u : 0u) + (one[2]->format ? 1u : 0u)
         : 0u;
   const uint32_t bytes = sizeof(r.b) + n * sizeof(r.a[0]) + clear_words * 4u;
   r.b.hdr = KOSM_HDR(KOSM_OP_S_RENDER_BEGIN, bytes / 4, mask);
   sb_put(b, &r, sizeof(r.b) + n * sizeof(r.a[0]));
   if (clear_words) {
      uint32_t zeros[6] = {0};
      sb_put(b, zeros, clear_words * 4u);
   }
   struct kosm_s_fence f = {.fence = 30, .stages = MTL_STAGE_DISPATCH};
   if (k->how & AT_FENCE) {
      f.hdr = KOSM_HDR(KOSM_OP_S_FENCE_WAIT, KOSM_WORDS(f), 0);
      SB_PUT(b, f);
      f.hdr = KOSM_HDR(KOSM_OP_S_FENCE_UPDATE, KOSM_WORDS(f), 0);
      SB_PUT(b, f);
   }
   for (uint32_t i = 0; i < 3; i++)
      if (one[i]->late)
         sb_word(b, KOSM_OP_S_STORE_ACTION, KOSM_STORE_ARG(i, 0, one[i]->late - 1));
   if (k->how & AT_LATE_ABSENT)
      sb_word(b, KOSM_OP_S_STORE_ACTION, KOSM_STORE_ARG(0, 5, 1));
   sb_word(b, KOSM_OP_S_END_ENCODER, 0);
   sb_commit(b, 0, 0);
   if (k->how & AT_DESTROY_RACE) {
      uint32_t d[7] = {0};
      uint32_t cnt = 1;
      for (uint32_t i = 0; i < 3; i++)
         if (one[i]->format) {
            d[cnt++] = 10 + i;
            d[cnt++] = 20 + i;
         }
      d[0] = KOSM_HDR(KOSM_OP_DESTROY, cnt, cnt - 1);
      sb_event(b, KOSM_DUMP_R, 0, 0, d, cnt * 4u);
   }
   return b;
}
#undef Z32
#undef S8
#undef ZS
#undef BG
#undef UI

static int
test_attachments(const char *dir)
{
   start_helper(false);
   uint32_t bad = 0, refused = 0;
   const uint32_t n = sizeof(at_cases) / sizeof(at_cases[0]);
   for (uint32_t i = 0; i < n; i++) {
      const struct at_case *k = &at_cases[i];
      struct sb *b = at_input(k);
      if (dir && k->file) {
         char path[1024];
         snprintf(path, sizeof(path), "%s/%s.kdmp", dir, k->file);
         if (!save(path, &b->in, 0, b->in.n))
            fail("cannot write there");
      } else if (!dir) {
         const struct outcome o = play(&b->in, 0, b->in.n);
         refused += o.refused;
         if (o.refused != k->refused || !o.sentinel) {
            fprintf(stderr, "attachments: %s: %s\n", k->name,
                    !o.sentinel ? "the helper is lost" : o.refused ? "refused" : "taken");
            bad++;
         }
      }
      sb_free(b);
   }
   if (!dir) {
      /* Concurrent DESTROY of colour/depth-stencil resolve textures immediately
       * after COMMIT must not race with render_begin() / pass_check(). */
      static const struct at_case race_case = {
         "depth and stencil resolved then destroyed", false,
         {80, 4, 2, 1}, {260, 4, 2, 1}, {260, 4, 2, 1}, AT_DESTROY_RACE, NULL,
      };
      struct sb *rb = at_input(&race_case);
      for (uint32_t r = 0; r < 64; r++) {
         const struct outcome o = play(&rb->in, 0, rb->in.n);
         if (!o.sentinel) {
            fprintf(stderr, "attachments: %s (round %u): helper lost\n", race_case.name, r);
            bad++;
            break;
         }
      }
      sb_free(rb);
   }
   kosm_host_stop(H);
   if (bad)
      fail("attachments");
   if (!dir)
      printf("PASS attachments: %u passes, %u of them refused\n", n, refused);
   return 0;
}
