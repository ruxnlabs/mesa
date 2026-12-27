/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Buffers placed in a heap, with every option a guest may ask for. Metal ends
 * the process at a buffer whose cache mode is not the heap's. Part of
 * kosm_host_fuzz.c, after kosm_host_multi_tests.h.
 */

#define HT_HEAP   100u
#define HT_BUFFER 110u

static uint32_t ht_serial = 30000;

static int
test_heaps(void)
{
   static const uint32_t options[] = {0, 1, 0x20, 0x21, 0x100, 0x101, 0x120, 0x121};
   start_helper(true);
   struct kh_ctx *c = ctx_open_at(MD_CTX, MD_GPA, ++ht_serial, MD_BYTES);
   for (uint32_t storage = 0; storage <= 2; storage += 2) { /* shared and private */
      const struct kosm_create_heap h = {
         .hdr = KOSM_HDR(KOSM_OP_CREATE_HEAP, KOSM_WORDS(h), 0), .id = HT_HEAP + storage,
         .size = kosm_u64_make(1u << 20), .storage_mode = (uint8_t)storage};
      rput(MD_CTX, &h, sizeof(h));
      for (uint32_t i = 0; i < 8; i++) {
         const uint32_t id = HT_BUFFER + storage * 8 + i;
         const struct kosm_create_buffer b = {
            .hdr = KOSM_HDR(KOSM_OP_CREATE_BUFFER, KOSM_WORDS(b), 0), .id = id, .serial = id,
            .heap_id = HT_HEAP + storage, .offset = kosm_u64_make(i * 65536), .size = kosm_u64_make(65536),
            .options = options[i]};
         rput(MD_CTX, &b, sizeof(b));
         ctx_consumed(MD_CTX);
         const struct kh_obj *o = ctx_dead(c) ? NULL : kh_obj_get(c, id, KH_BUFFER);
         if (!o || !o->mtl) {
            fprintf(stderr, "heaps: storage mode %u, options %#x\n", storage, options[i]);
            fail("heaps: no buffer in a heap");
         }
      }
   }
   ctx_close_at(MD_CTX, ht_serial);
   if (!sentinel_ok())
      fail("sentinel lost after the heaps test");
   kosm_host_stop(H);
   puts("PASS heaps: buffers with every option in a shared and a private heap");
   return 0;
}
