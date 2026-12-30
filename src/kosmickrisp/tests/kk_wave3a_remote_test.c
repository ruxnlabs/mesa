/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Host unit tests for remote bridge hot paths in kosm_command.c and
 * kosm_resource.c:
 * - KOSM_OP_S_ADDR_DELTA 1-word encoding & host-exact decoding (bindings 0..3)
 * - Default full-RT scissor suppression on fresh render encoders
 * - Stream-wide S_INDEX_BASE caching & same-end slot reuse
 * - hoist_flush() dead barrier removal & S_ADDR_DELTA across hoisted dispatches
 * - mtl_wait_for_event() already-signaled host-observed elision
 * - rec_retain_obj() 2-way LRU cache under hash collisions
 * - mtl_command_queue_commit() batch lock coalescing & free_pending reuse
 * - kosm_resource.c buffer_place() unlocked W2 concurrency & atomic resource_id
 */

#include "kosm_guest.h"
#include "kosm_queue.h"
#include "kosm_sparse.h"

#include <assert.h>
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* --- minimal mock runtime for kosm_command.c & kosm_resource.c ----------- */

struct mock_ring_rec {
   uint32_t op;
   uint32_t words;
   uint32_t arg;
   uint32_t payload[64];
};

static struct mock_ring_rec g_ring[256];
static uint32_t g_ring_count;
static uint32_t g_next_id = 10;
static uint32_t g_next_serial = 1;
static uint32_t g_next_region_id = 1;

/* Concurrency rendezvous state for testing unlocked buffer_place() */
static pthread_mutex_t g_wait_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_wait_cnd = PTHREAD_COND_INITIALIZER;
static int g_wait_rendezvous_target;
static int g_wait_rendezvous_arrived;
static uint64_t g_wait_next_gpu = 0x100000000ull;
static uint64_t g_wait_forced_ret;
static int g_wait_use_forced;
static int g_wait_calls;
static int g_hobj_release_calls;

static void
mock_reset(void)
{
   g_ring_count = 0;
   g_next_id = 10;
   g_next_serial = 1;
   g_next_region_id = 1;
   g_wait_rendezvous_target = 0;
   g_wait_rendezvous_arrived = 0;
   g_wait_next_gpu = 0x100000000ull;
   g_wait_forced_ret = 0;
   g_wait_use_forced = 0;
   g_wait_calls = 0;
   g_hobj_release_calls = 0;
}

bool kosm_debug = false;

bool
kosm_reset_pool_enabled(void)
{
   return true;
}

void *
kosm_object_new(size_t size, enum kosm_type type,
                void (*destroy)(struct kosm_object *object))
{
   struct kosm_object *o = calloc(1, size);
   assert(o != NULL);
   o->type = type;
   o->refs = 1;
   o->destroy = destroy;
   return o;
}

void *
mtl_retain(void *object)
{
   if (!object)
      return NULL;
   struct kosm_object *o = object;
   __atomic_fetch_add(&o->refs, 1, __ATOMIC_RELAXED);
   return o;
}

void
mtl_release(void *object)
{
   if (!object)
      return;
   struct kosm_object *o = object;
   if (__atomic_sub_fetch(&o->refs, 1, __ATOMIC_ACQ_REL) == 0) {
      if (o->destroy)
         o->destroy(o);
      if (!(o->type & KOSM_OBJ_POOLED))
         free(o);
   }
}

uint32_t
kosm_new_id(struct kosm_device *dev, bool has_value)
{
   (void)dev;
   (void)has_value;
   return __atomic_fetch_add(&g_next_id, 1, __ATOMIC_RELAXED);
}

uint32_t
kosm_next_serial(struct kosm_device *dev)
{
   (void)dev;
   return __atomic_fetch_add(&g_next_serial, 1, __ATOMIC_RELAXED);
}

void
kosm_hobj_release(struct kosm_device *dev, struct kosm_hobj *h)
{
   (void)dev;
   if (h->id)
      __atomic_fetch_add(&g_hobj_release_calls, 1, __ATOMIC_RELAXED);
   h->id = 0;
}

bool
kosm_device_ok(struct kosm_device *dev)
{
   (void)dev;
   return true;
}

bool
kosm_device_supports_multi_draw(mtl_device *dev)
{
   (void)dev;
   return true;
}

void
kosm_device_poll(struct kosm_device *dev)
{
   (void)dev;
}

void
kosm_drain_start(struct kosm_device *dev)
{
   (void)dev;
}

void
kosm_flush_destroys_locked(struct kosm_device *dev)
{
   (void)dev;
}

void
kosm_publish(struct kosm_device *dev)
{
   (void)dev;
}

void
kosm_rec_release_retained(struct kosm_rec *rec)
{
   util_dynarray_foreach(&rec->retained, void *, p)
      mtl_release(*p);
   util_dynarray_clear(&rec->retained);
}

void
kosm_rec_done(struct kosm_device *dev, struct kosm_rec *rec)
{
   (void)dev;
   kosm_rec_release_retained(rec);
   util_dynarray_fini(&rec->retained);
   free(rec);
}

struct kosm_region *
kosm_region_new(struct kosm_device *dev, uint64_t size, uint32_t flags)
{
   size_t alloc_sz = (flags & KOSM_REGION_STREAMS)
                        ? sizeof(struct kosm_stream_region)
                        : sizeof(struct kosm_region);
   struct kosm_region *r = calloc(1, alloc_sz);
   assert(r != NULL);
   r->id = g_next_region_id++;
   r->size = size;
   r->cpu = calloc(1, size);
   assert(r->cpu != NULL);
   r->gpu = 0x200000000ull + (uint64_t)r->id * 0x10000000ull;
   if (r->id < dev->k.regions_count)
      dev->regions[r->id] = r;
   return r;
}

void
kosm_region_free(struct kosm_device *dev, struct kosm_region *r)
{
   if (!r)
      return;
   if (r->id < dev->k.regions_count && dev->regions[r->id] == r)
      dev->regions[r->id] = NULL;
   free(r->cpu);
   free(r);
}

uint64_t
kosm_region_gpu(struct kosm_device *dev, struct kosm_region *r)
{
   (void)dev;
   return r->gpu;
}

void
kosm_kernel_region_free(struct kosm_kernel *k, uint32_t region, uint32_t serial,
                        void *cpu, uint64_t size)
{
   (void)k;
   (void)region;
   (void)serial;
   (void)size;
   free(cpu);
}

void *
kosm_ring_reserve(struct kosm_device *dev, uint32_t bytes)
{
   assert(g_ring_count < ARRAY_SIZE(g_ring));
   struct mock_ring_rec *rec = &g_ring[g_ring_count];
   memset(rec, 0, sizeof(*rec));
   assert(bytes <= sizeof(rec->payload));
   dev->head += bytes;
   return rec->payload;
}

void
kosm_ring_commit(struct kosm_device *dev, bool publish)
{
   (void)dev;
   (void)publish;
   struct mock_ring_rec *rec = &g_ring[g_ring_count++];
   uint32_t h0 = rec->payload[0];
   rec->op = kosm_hdr_op(h0);
   rec->words = kosm_hdr_words(h0);
   rec->arg = kosm_hdr_arg(h0);
}

uint64_t
kosm_ring_write(struct kosm_device *dev, const void *record, uint32_t bytes,
                bool publish)
{
   pthread_mutex_lock(&dev->ring_lock);
   void *dst = kosm_ring_reserve(dev, bytes);
   memcpy(dst, record, bytes);
   kosm_ring_commit(dev, publish);
   uint64_t pos = dev->head;
   pthread_mutex_unlock(&dev->ring_lock);
   return pos;
}

void
kosm_ring_read_wait(struct kosm_device *dev, uint64_t pos)
{
   (void)dev;
   (void)pos;
}

uint64_t
kosm_value_wait(struct kosm_device *dev, uint32_t id, uint32_t serial)
{
   (void)dev;
   (void)id;
   (void)serial;
   pthread_mutex_lock(&g_wait_mtx);
   g_wait_calls++;
   if (g_wait_rendezvous_target > 0) {
      g_wait_rendezvous_arrived++;
      pthread_cond_broadcast(&g_wait_cnd);
      while (g_wait_rendezvous_arrived < g_wait_rendezvous_target)
         pthread_cond_wait(&g_wait_cnd, &g_wait_mtx);
   }
   uint64_t ret;
   if (g_wait_use_forced) {
      ret = g_wait_forced_ret;
   } else {
      ret = g_wait_next_gpu;
      g_wait_next_gpu += 0x1000000ull;
   }
   pthread_mutex_unlock(&g_wait_mtx);
   return ret;
}

int
kosm_wait(struct kosm_device *dev, uint32_t kind, uint32_t index,
          uint64_t target, int64_t timeout_ns)
{
   (void)dev;
   (void)kind;
   (void)index;
   (void)target;
   (void)timeout_ns;
   return 0;
}

int
kosm_wsi_last_fence(struct kosm_kernel *k, uint32_t queue, uint64_t commit_no)
{
   (void)k;
   (void)queue;
   (void)commit_no;
   return -1;
}

bool
kosm_wsi_wait_acquire(struct kosm_kernel *k, int fd, struct kosm_wsi_wait *out)
{
   (void)k;
   (void)fd;
   (void)out;
   return false;
}

uint32_t
kosm_wsi_waits_take(struct kosm_wsi_gates *gates, struct kosm_wsi_wait *out,
                    uint32_t cap)
{
   (void)gates;
   (void)out;
   (void)cap;
   return 0;
}

int
kosm_wsi_surface_new(struct kosm_kernel *k, uint32_t width, uint32_t height,
                     struct kosm_wsi_surface *out)
{
   (void)k;
   (void)width;
   (void)height;
   (void)out;
   return -ENODEV;
}

int
kosm_wsi_surface_import_handle(struct kosm_kernel *k, uint32_t handle,
                               struct kosm_wsi_surface *out, bool *is_surface)
{
   (void)k;
   (void)handle;
   (void)out;
   (void)is_surface;
   return -ENODEV;
}

int
kosm_wsi_memory_import_handle(struct kosm_kernel *k, uint32_t handle,
                              struct kosm_wsi_surface *out)
{
   (void)k;
   (void)handle;
   (void)out;
   return -ENODEV;
}

void *
kosm_wsi_surface_map(struct kosm_kernel *k, struct kosm_wsi_surface *s)
{
   (void)k;
   (void)s;
   return NULL;
}

int
kosm_wsi_surface_export(struct kosm_kernel *k, const struct kosm_wsi_surface *s)
{
   (void)k;
   (void)s;
   return -ENODEV;
}

void
kosm_wsi_surface_free(struct kosm_kernel *k, struct kosm_wsi_surface *s)
{
   (void)k;
   (void)s;
}

/* --- mock device harness ------------------------------------------------- */

struct mock_dev {
   struct kosm_device dev;
   struct kosm_ctx_header hdr;
   struct kosm_caps caps;
   uint64_t events[128];
   struct kosm_region *regions[64];
};

static void
mock_dev_init(struct mock_dev *md)
{
   memset(md, 0, sizeof(*md));
   struct kosm_device *dev = &md->dev;
   dev->base.type = KOSM_T_DEVICE;
   dev->base.refs = 1;
   dev->v13 = true;
   dev->v14 = true;
   dev->private_mode = KOSM_PRIVATE_OWN;
   md->caps.buffer_align = 256;
   dev->caps = &md->caps;
   dev->k.header = &md->hdr;
   dev->k.queues = 4;
   dev->k.compl_count = 32;
   dev->k.events = md->events;
   dev->k.events_count = 128;
   dev->k.regions_count = 64;
   dev->regions = md->regions;

   pthread_mutex_init(&dev->ring_lock, NULL);
   pthread_mutex_init(&dev->mem_lock, NULL);
   pthread_mutex_init(&dev->id_lock, NULL);
   pthread_mutex_init(&dev->queue_lock, NULL);
   pthread_mutex_init(&dev->life_lock, NULL);
   pthread_mutex_init(&dev->priv_lock, NULL);
   pthread_cond_init(&dev->queue_cond, NULL);
   pthread_cond_init(&dev->priv_cond, NULL);

   list_inithead(&dev->partial_streams);
   list_inithead(&dev->idle_streams);
   util_dynarray_init(&dev->returning_chunks, NULL);
   util_dynarray_init(&dev->returning_blobs, NULL);
   util_dynarray_init(&dev->free_recs, NULL);
   util_dynarray_init(&dev->free_pending, NULL);
   util_dynarray_init(&dev->free_event_slots, NULL);
   util_dynarray_init(&dev->pchunks, NULL);
   util_dynarray_init(&dev->arenas, NULL);
   util_dynarray_init(&dev->surface_heaps, NULL);
}

/* --- host-exact stream decoder (mirrors kosm_host_decode.c) -------------- */

struct decoded_stream {
   uint32_t s_addr_count;
   uint32_t s_addr_delta_count;
   uint32_t s_scissor_count;
   uint32_t s_index_base_count;
   uint32_t s_draw_indexed_short_count;
   uint32_t s_barrier_queue_count;
   uint32_t s_barrier_encoder_count;
   uint32_t s_barrier_stages_count;
   uint32_t s_dispatch_count;
   uint32_t s_render_begin_count;
   uint32_t s_compute_begin_count;
   uint32_t s_end_encoder_count;

   /* Reconstructed host argument-table state (matches kosm_host_decode.c) */
   uint32_t cur_table;
   uint64_t last_addr[16];
   uint32_t addr_set_mask;

   /* Recorded addresses at each S_DISPATCH / end of stream */
   uint64_t dispatch_root[32];
   uint32_t dispatch_root_count;

   /* Recorded effective index addresses at each S_DRAW_INDEXED_SHORT */
   uint64_t index_base_addr[4];
   uint64_t index_base_len[4];
   uint32_t index_set;
   uint64_t draw_idx_addr[32];
   uint32_t draw_idx_slot[32];
   uint32_t draw_idx_count;

   /* Recorded scissors */
   struct kosm_scissor last_scissor;
};

static void
decode_stream(struct kosm_device *dev, struct kosm_ref first,
              struct decoded_stream *out)
{
   memset(out, 0, sizeof(*out));
   struct kosm_region *r = dev->regions[first.region];
   assert(r != NULL);
   uint64_t pos = first.offset;
   uint32_t steps = 0;

   for (;;) {
      assert(++steps < 10000);
      assert(pos + 4 <= r->size);
      uint32_t h0;
      memcpy(&h0, r->cpu + pos, 4);
      uint32_t op = kosm_hdr_op(h0);
      uint32_t words = kosm_hdr_words(h0);
      uint32_t arg = kosm_hdr_arg(h0);
      assert(words > 0 && pos + words * 4ull <= r->size);
      const uint8_t *rec = r->cpu + pos;
      pos += words * 4ull;

      switch (op) {
      case KOSM_OP_S_BEGIN:
         assert(words == KOSM_WORDS(struct kosm_s_begin));
         break;
      case KOSM_OP_S_END:
         assert(words == 1);
         return;
      case KOSM_OP_S_JUMP: {
         assert(words == KOSM_WORDS(struct kosm_s_jump));
         struct kosm_s_jump j;
         memcpy(&j, rec, sizeof(j));
         r = dev->regions[j.next.region];
         assert(r != NULL);
         pos = j.next.offset;
         break;
      }
      case KOSM_OP_S_ADDR: {
         assert(words == KOSM_WORDS(struct kosm_s_addr));
         struct kosm_s_addr a;
         memcpy(&a, rec, sizeof(a));
         assert(arg < 16);
         out->cur_table = a.table;
         out->last_addr[arg] = kosm_u64_get(a.address);
         out->addr_set_mask |= 1u << arg;
         out->s_addr_count++;
         break;
      }
      case KOSM_OP_S_ADDR_DELTA: {
         /* Exact bit layout verified against kosm_records.h & kosm_host_decode.c */
         assert(words == 1);
         uint32_t binding = arg >> 14;
         uint32_t step = arg & KOSM_ADDR_DELTA_MAX_STEP;
         assert(out->cur_table != 0);
         assert(binding < 4);
         assert((out->addr_set_mask & (1u << binding)) != 0);
         out->last_addr[binding] += 16ull * step;
         out->s_addr_delta_count++;
         break;
      }
      case KOSM_OP_S_SCISSORS: {
         assert(arg >= 1 && words == 1 + 4 * arg);
         memcpy(&out->last_scissor, rec + 4, sizeof(out->last_scissor));
         out->s_scissor_count++;
         break;
      }
      case KOSM_OP_S_INDEX_BASE: {
         assert(words == KOSM_WORDS(struct kosm_s_index_base));
         assert(arg < 4);
         struct kosm_s_index_base b;
         memcpy(&b, rec, sizeof(b));
         out->index_base_addr[arg] = kosm_u64_get(b.address);
         out->index_base_len[arg] = kosm_u64_get(b.length);
         out->index_set |= 1u << arg;
         out->s_index_base_count++;
         break;
      }
      case KOSM_OP_S_DRAW_INDEXED_SHORT: {
         assert(words == KOSM_WORDS(struct kosm_s_draw_indexed_short));
         uint32_t slot = (arg >> 4) & 3;
         assert((out->index_set & (1u << slot)) != 0);
         struct kosm_s_draw_indexed_short d;
         memcpy(&d, rec, sizeof(d));
         assert(d.first_byte <= out->index_base_len[slot]);
         if (out->draw_idx_count < ARRAY_SIZE(out->draw_idx_addr)) {
            out->draw_idx_addr[out->draw_idx_count] =
               out->index_base_addr[slot] + d.first_byte;
            out->draw_idx_slot[out->draw_idx_count] = slot;
            out->draw_idx_count++;
         }
         out->s_draw_indexed_short_count++;
         break;
      }
      case KOSM_OP_S_BARRIER: {
         assert(words == KOSM_WORDS(struct kosm_s_barrier));
         if (arg == KOSM_BARRIER_QUEUE_STAGES)
            out->s_barrier_queue_count++;
         else if (arg == KOSM_BARRIER_ENCODER_STAGES)
            out->s_barrier_encoder_count++;
         else if (arg == KOSM_BARRIER_STAGES)
            out->s_barrier_stages_count++;
         else
            assert(!"invalid barrier kind");
         break;
      }
      case KOSM_OP_S_DISPATCH: {
         if (out->dispatch_root_count < ARRAY_SIZE(out->dispatch_root))
            out->dispatch_root[out->dispatch_root_count++] = out->last_addr[0];
         out->s_dispatch_count++;
         break;
      }
      case KOSM_OP_S_RENDER_BEGIN:
         out->s_render_begin_count++;
         break;
      case KOSM_OP_S_COMPUTE_BEGIN:
         out->s_compute_begin_count++;
         break;
      case KOSM_OP_S_END_ENCODER:
         out->s_end_encoder_count++;
         break;
      case KOSM_OP_S_MESH_RANGE:
      case KOSM_OP_S_MESH_NEXT:
      case KOSM_OP_S_RENDER_TABLE:
      case KOSM_OP_S_COMPUTE_TABLE:
      case KOSM_OP_S_COMPUTE_PIPELINE:
      case KOSM_OP_S_RENDER_PIPELINE:
      case KOSM_OP_S_RASTER:
      case KOSM_OP_PAD:
         break;
      default:
         fprintf(stderr, "unexpected stream op 0x%x\n", op);
         assert(!"unexpected stream op");
      }
   }
}

/* Helper to build a minimal kosm_render_pass_descriptor (defined in kosm_guest.h) */
static struct kosm_render_pass_descriptor *
make_rpd(uint32_t w, uint32_t h)
{
   struct kosm_render_pass_descriptor *d = calloc(1, sizeof(*d));
   assert(d != NULL);
   d->base.type = KOSM_T_RENDER_PASS_DESCRIPTOR;
   d->base.refs = 1;
   d->width = w;
   d->height = h;
   d->layers = 1;
   d->samples = 1;
   return d;
}

static struct kosm_named *
make_compute_pipe(struct kosm_device *dev, uint32_t id)
{
   struct kosm_named *p = calloc(1, sizeof(*p));
   assert(p != NULL);
   p->base.type = KOSM_T_PIPELINE;
   p->base.refs = 1;
   p->dev = dev;
   p->h.id = id;
   return p;
}

/* --- TEST 1: S_ADDR_DELTA encoding & host-exact decoding ----------------- */
static void
test_s_addr_delta(void)
{
   mock_reset();
   struct mock_dev md;
   mock_dev_init(&md);

   mtl_argument_table_descriptor *td = mtl_new_argument_table_descriptor();
   mtl_set_max_buffer_binding_count(td, 4);
   mtl_argument_table *tbl = mtl_new_argument_table(&md.dev, td);
   mtl_release(td);

   mtl_command_buffer *cb = mtl_new_command_buffer(&md.dev);
   mtl_begin_command_buffer(cb, NULL);
   mtl_compute_encoder *enc = mtl_new_compute_command_encoder(cb);

   /* Initial binding 0 & 2 before bind -> emitted as S_ADDR by table_bind */
   const uint64_t b0_0 = 0x300000000ull;
   const uint64_t b2_0 = 0x300010000ull;
   mtl_set_address(tbl, b0_0, 0);
   mtl_set_address(tbl, b2_0, 2);
   mtl_compute_set_argument_table(enc, tbl);

   /* Consecutive 16-byte aligned forward steps -> 1-word S_ADDR_DELTA */
   mtl_set_address(tbl, b0_0 + 1280, 0);           /* step = 80 */
   mtl_set_address(tbl, b2_0 + 144, 2);            /* step = 9 (per-draw aligned) */
   mtl_set_address(tbl, b2_0 + 144 + 144, 2);      /* step = 9 */
   /* Identical address -> suppressed completely */
   mtl_set_address(tbl, b2_0 + 288, 2);
   /* Max step (0x3fff * 16 = 262128) -> S_ADDR_DELTA */
   mtl_set_address(tbl, b0_0 + 1280 + 16ull * KOSM_ADDR_DELTA_MAX_STEP, 0);
   /* Overflow step (0x4000 * 16) -> falls back to full S_ADDR */
   const uint64_t b0_ovf =
      b0_0 + 1280 + 16ull * KOSM_ADDR_DELTA_MAX_STEP + 16ull * (KOSM_ADDR_DELTA_MAX_STEP + 1);
   mtl_set_address(tbl, b0_ovf, 0);
   /* Misaligned 8-byte step -> falls back to full S_ADDR */
   mtl_set_address(tbl, b2_0 + 288 + 136, 2);
   /* Backward address -> falls back to full S_ADDR */
   mtl_set_address(tbl, b0_0, 0);

   mtl_end_encoding(enc);
   mtl_release(enc);

   /* kosm_mesh_range resets sent_mask so next bind emits full S_ADDR */
   kosm_mesh_range(cb, 0x200000000ull);
   mtl_compute_encoder *enc2 = mtl_new_compute_command_encoder(cb);
   mtl_compute_set_argument_table(enc2, tbl);
   mtl_end_encoding(enc2);
   mtl_release(enc2);
   kosm_mesh_next(cb);

   mtl_end_command_buffer(cb);

   struct decoded_stream dec;
   decode_stream(&md.dev, ((struct kosm_cmdbuf *)cb)->first, &dec);

   /* Expected S_ADDR: 2 initial + 1 overflow + 1 misaligned + 1 backward + 2 after mesh_range = 7 */
   assert(dec.s_addr_count == 7);
   /* Expected S_ADDR_DELTA: b0(+1280) + b2(+144) + b2(+144) + b0(max_step) = 4 */
   assert(dec.s_addr_delta_count == 4);
   assert(dec.last_addr[0] == b0_0);
   assert(dec.last_addr[2] == b2_0 + 288 + 136);

   mtl_release(cb);
   mtl_release(tbl);
   printf("PASS: test_s_addr_delta\n");
}

/* --- TEST 2: Default scissor suppression --------------------------------- */
static void
test_default_scissor_elision(void)
{
   mock_reset();
   struct mock_dev md;
   mock_dev_init(&md);
   struct kosm_render_pass_descriptor *rpd = make_rpd(1920, 1080);

   mtl_command_buffer *cb = mtl_new_command_buffer(&md.dev);
   mtl_begin_command_buffer(cb, NULL);
   mtl_render_encoder *enc =
      mtl_new_render_command_encoder_with_descriptor(cb, rpd);

   /* Full-RT scissor matches Metal default -> 0 S_SCISSORS emitted */
   struct mtl_scissor_rect full = {0, 0, 1920, 1080};
   mtl_set_scissor_rects(enc, &full, 1);

   /* Sub-rect differs -> 1 S_SCISSORS emitted */
   struct mtl_scissor_rect sub = {16, 32, 640, 480};
   mtl_set_scissor_rects(enc, &sub, 1);
   /* Repeat sub-rect -> deduped (still 1) */
   mtl_set_scissor_rects(enc, &sub, 1);
   /* Restore full-RT -> 2nd S_SCISSORS emitted */
   mtl_set_scissor_rects(enc, &full, 1);

   mtl_end_encoding(enc);
   mtl_release(enc);
   mtl_end_command_buffer(cb);

   struct decoded_stream dec;
   decode_stream(&md.dev, ((struct kosm_cmdbuf *)cb)->first, &dec);
   assert(dec.s_scissor_count == 2);
   assert(dec.last_scissor.x == 0 && dec.last_scissor.y == 0 &&
          dec.last_scissor.width == 1920 && dec.last_scissor.height == 1080);

   /* Second CB: only full-RT scissor -> 0 S_SCISSORS emitted */
   mtl_begin_command_buffer(cb, NULL);
   enc = mtl_new_render_command_encoder_with_descriptor(cb, rpd);
   mtl_set_scissor_rects(enc, &full, 1);
   mtl_end_encoding(enc);
   mtl_release(enc);
   mtl_end_command_buffer(cb);

   decode_stream(&md.dev, ((struct kosm_cmdbuf *)cb)->first, &dec);
   assert(dec.s_scissor_count == 0);

   mtl_release(cb);
   free(rpd);
   printf("PASS: test_default_scissor_elision\n");
}

/* --- TEST 3: Stream-wide S_INDEX_BASE & same-end slot reuse -------------- */
static void
test_stream_wide_index_base(void)
{
   mock_reset();
   struct mock_dev md;
   mock_dev_init(&md);
   struct kosm_render_pass_descriptor *rpd = make_rpd(512, 512);

   mtl_command_buffer *cb = mtl_new_command_buffer(&md.dev);
   mtl_begin_command_buffer(cb, NULL);

   const uint64_t ib0 = 0x400000000ull;
   const uint64_t ib1 = 0x400100000ull;
   const uint64_t ib2 = 0x400200000ull;
   const uint64_t ib3 = 0x400300000ull;

   /* Pass 1: seed slots 0..3; slot 0 starts at ib0 + 1024 (end = ib0 + 4096) */
   mtl_render_encoder *enc =
      mtl_new_render_command_encoder_with_descriptor(cb, rpd);
   mtl_draw_indexed_primitives(enc, MTL_PRIMITIVE_TYPE_TRIANGLE, 6,
                               MTL_INDEX_TYPE_UINT16, ib0 + 1024, 3072, 1, 0, 0);
   mtl_draw_indexed_primitives(enc, MTL_PRIMITIVE_TYPE_TRIANGLE, 6,
                               MTL_INDEX_TYPE_UINT16, ib1, 4096, 1, 0, 0);
   mtl_draw_indexed_primitives(enc, MTL_PRIMITIVE_TYPE_TRIANGLE, 6,
                               MTL_INDEX_TYPE_UINT16, ib2, 4096, 1, 0, 0);
   mtl_draw_indexed_primitives(enc, MTL_PRIMITIVE_TYPE_TRIANGLE, 6,
                               MTL_INDEX_TYPE_UINT16, ib3, 4096, 1, 0, 0);
   mtl_end_encoding(enc);
   mtl_release(enc);

   /* Pass 2: reuse slot 0 across encoder boundary (0 new S_INDEX_BASE), then
    * lower address with same end (updates slot 0 in place without evicting
    * slots 1..3), then hit slot 0 at +512 and slot 1 at +256! */
   enc = mtl_new_render_command_encoder_with_descriptor(cb, rpd);
   mtl_draw_indexed_primitives(enc, MTL_PRIMITIVE_TYPE_TRIANGLE, 6,
                               MTL_INDEX_TYPE_UINT16, ib0 + 2048, 2048, 1, 0, 0);
   mtl_draw_indexed_primitives(enc, MTL_PRIMITIVE_TYPE_TRIANGLE, 6,
                               MTL_INDEX_TYPE_UINT16, ib0, 4096, 1, 0, 0);
   mtl_draw_indexed_primitives(enc, MTL_PRIMITIVE_TYPE_TRIANGLE, 6,
                               MTL_INDEX_TYPE_UINT16, ib0 + 512, 3584, 1, 0, 0);
   mtl_draw_indexed_primitives(enc, MTL_PRIMITIVE_TYPE_TRIANGLE, 6,
                               MTL_INDEX_TYPE_UINT16, ib1 + 256, 3840, 1, 0, 0);
   mtl_end_encoding(enc);
   mtl_release(enc);

   /* Mesh range clears index_len -> next indexed draw must re-emit S_INDEX_BASE */
   kosm_mesh_range(cb, 0x200000000ull);
   enc = mtl_new_render_command_encoder_with_descriptor(cb, rpd);
   mtl_draw_indexed_primitives(enc, MTL_PRIMITIVE_TYPE_TRIANGLE, 6,
                               MTL_INDEX_TYPE_UINT16, ib0 + 512, 3584, 1, 0, 0);
   mtl_end_encoding(enc);
   mtl_release(enc);
   kosm_mesh_next(cb);

   mtl_end_command_buffer(cb);

   struct decoded_stream dec;
   decode_stream(&md.dev, ((struct kosm_cmdbuf *)cb)->first, &dec);

   /* 4 initial + 1 same-end update on slot 0 + 1 inside mesh_range = 6 */
   assert(dec.s_index_base_count == 6);
   assert(dec.draw_idx_count == 9);
   assert(dec.draw_idx_addr[4] == ib0 + 2048 && dec.draw_idx_slot[4] == 0);
   assert(dec.draw_idx_addr[5] == ib0 && dec.draw_idx_slot[5] == 0);
   assert(dec.draw_idx_addr[6] == ib0 + 512 && dec.draw_idx_slot[6] == 0);
   assert(dec.draw_idx_addr[7] == ib1 + 256 && dec.draw_idx_slot[7] == 1);
   assert(dec.draw_idx_addr[8] == ib0 + 512);

   mtl_release(cb);
   free(rpd);
   printf("PASS: test_stream_wide_index_base\n");
}

/* --- TEST 4: hoist_flush dead barriers & S_ADDR_DELTA -------------------- */
static void
test_hoist_flush_barriers_and_delta(void)
{
   mock_reset();
   struct mock_dev md;
   mock_dev_init(&md);
   struct kosm_render_pass_descriptor *rpd = make_rpd(256, 256);

   mtl_argument_table_descriptor *td = mtl_new_argument_table_descriptor();
   mtl_set_max_buffer_binding_count(td, 3);
   mtl_argument_table *tbl = mtl_new_argument_table(&md.dev, td);
   mtl_release(td);
   struct kosm_named *pipe = make_compute_pipe(&md.dev, 99);

   /* Case A: 1 hoisted dispatch -> 0 ENCODER_STAGES barriers */
   mtl_command_buffer *cb = mtl_new_command_buffer(&md.dev);
   mtl_begin_command_buffer(cb, NULL);
   const uint64_t saved_root = 0x500000000ull;
   mtl_set_address(tbl, saved_root, 0);
   mtl_compute_encoder *pre = mtl_new_compute_command_encoder(cb);
   mtl_compute_set_argument_table(pre, tbl);
   mtl_end_encoding(pre);
   mtl_release(pre);

   mtl_render_encoder *ren =
      mtl_new_render_command_encoder_with_descriptor(cb, rpd);
   assert(kosm_hoist_dispatch(ren, tbl, 0x600000000ull, pipe,
                              (struct mtl_size){1, 1, 1},
                              (struct mtl_size){1, 1, 1}));
   mtl_end_encoding(ren);
   mtl_release(ren);
   mtl_end_command_buffer(cb);

   struct decoded_stream dec;
   decode_stream(&md.dev, ((struct kosm_cmdbuf *)cb)->first, &dec);
   assert(dec.s_dispatch_count == 1);
   assert(dec.s_barrier_encoder_count == 0);
   assert(dec.s_barrier_queue_count == 1);
   assert(dec.s_barrier_stages_count == 1);
   assert(dec.dispatch_root[0] == 0x600000000ull);
   assert(dec.last_addr[0] == saved_root);

   /* Case B: 3 hoisted dispatches with 16-byte steps -> 2 ENCODER_STAGES
    * barriers (only between items 0->1 and 1->2) and 2 S_ADDR_DELTA! */
   mtl_begin_command_buffer(cb, NULL);
   mtl_set_address(tbl, saved_root, 0);
   pre = mtl_new_compute_command_encoder(cb);
   mtl_compute_set_argument_table(pre, tbl);
   mtl_end_encoding(pre);
   mtl_release(pre);

   ren = mtl_new_render_command_encoder_with_descriptor(cb, rpd);
   assert(kosm_hoist_dispatch(ren, tbl, 0x600000000ull, pipe,
                              (struct mtl_size){1, 1, 1},
                              (struct mtl_size){1, 1, 1}));
   assert(kosm_hoist_dispatch(ren, tbl, 0x600000040ull, pipe,
                              (struct mtl_size){1, 1, 1},
                              (struct mtl_size){1, 1, 1}));
   assert(kosm_hoist_dispatch(ren, tbl, 0x6000000c0ull, pipe,
                              (struct mtl_size){1, 1, 1},
                              (struct mtl_size){1, 1, 1}));
   mtl_end_encoding(ren);
   mtl_release(ren);
   mtl_end_command_buffer(cb);

   decode_stream(&md.dev, ((struct kosm_cmdbuf *)cb)->first, &dec);
   assert(dec.s_dispatch_count == 3);
   assert(dec.s_barrier_encoder_count == 2);
   assert(dec.s_addr_delta_count == 2);
   assert(dec.dispatch_root[0] == 0x600000000ull);
   assert(dec.dispatch_root[1] == 0x600000040ull);
   assert(dec.dispatch_root[2] == 0x6000000c0ull);
   assert(dec.last_addr[0] == saved_root);

   mtl_release(cb);
   mtl_release(tbl);
   mtl_release(pipe);
   free(rpd);
   printf("PASS: test_hoist_flush_barriers_and_delta\n");
}

/* --- TEST 5: mtl_wait_for_event already-signaled elision ----------------- */
static void
test_wait_for_event_elision(void)
{
   mock_reset();
   struct mock_dev md;
   mock_dev_init(&md);

   mtl_command_queue *q = mtl_new_command_queue(&md.dev);
   mtl_shared_event *ev = mtl_new_shared_event(&md.dev);
   struct kosm_sync *s = ev;
   s->base = 100;
   md.events[s->slot] = 105; /* host has completed up to logical value 5 */
   g_ring_count = 0;

   /* Already observed on host (5 >= 5) -> elided (0 ring records) */
   mtl_wait_for_event(q, ev, 5);
   assert(g_ring_count == 0);

   /* Already observed on host (5 >= 3) -> elided */
   mtl_wait_for_event(q, ev, 3);
   assert(g_ring_count == 0);

   /* Guest set last_set=107, but host k.events[slot] is still 105 -> MUST emit */
   s->last_set = 107;
   mtl_wait_for_event(q, ev, 6);
   assert(g_ring_count == 1);
   assert(g_ring[0].op == KOSM_OP_QUEUE_WAIT);

   /* Host advances k.events[slot] to 106 -> now elided */
   STORE_REL(&md.events[s->slot], 106);
   mtl_wait_for_event(q, ev, 6);
   assert(g_ring_count == 1);

   mtl_release(ev);
   mtl_release(q);
   printf("PASS: test_wait_for_event_elision\n");
}

/* --- TEST 6: rec_retain_obj 2-way LRU collision resistance & commit ------ */
static void
test_retain_lru_and_commit_batch(void)
{
   mock_reset();
   struct mock_dev md;
   mock_dev_init(&md);

   /* Allocate three pipelines colliding to the same retained_ht index to
    * verify both collision resistance and true 2-way LRU promotion under
    * A, B, A, C access patterns. */
   uint8_t *arena = calloc(1, 512 * 1024);
   assert(arena != NULL);
   struct kosm_named *p1 = (struct kosm_named *)arena;
   struct kosm_named *p2 = NULL;
   struct kosm_named *p3 = NULL;
   uint32_t idx1 =
      (uint32_t)(((uintptr_t)p1 >> 6) ^ ((uintptr_t)p1 >> 12)) & 63u;
   uint32_t alt1 = idx1 ^ 1u;
   for (size_t off = 4096; off + sizeof(*p1) < 512 * 1024; off += 64) {
      struct kosm_named *cand = (struct kosm_named *)(arena + off);
      uint32_t idx2 =
         (uint32_t)(((uintptr_t)cand >> 6) ^ ((uintptr_t)cand >> 12)) & 63u;
      if (idx2 == idx1) {
         if (!p2) {
            p2 = cand;
         } else if ((uintptr_t)cand >= (uintptr_t)p2 + sizeof(*p2)) {
            p3 = cand;
            break;
         }
      }
   }
   assert(p2 != NULL && p3 != NULL);
   p1->base.type = KOSM_T_PIPELINE | KOSM_OBJ_POOLED;
   p1->base.refs = 1;
   p1->dev = &md.dev;
   p1->h.id = 201;
   p2->base.type = KOSM_T_PIPELINE | KOSM_OBJ_POOLED;
   p2->base.refs = 1;
   p2->dev = &md.dev;
   p2->h.id = 202;
   p3->base.type = KOSM_T_PIPELINE | KOSM_OBJ_POOLED;
   p3->base.refs = 1;
   p3->dev = &md.dev;
   p3->h.id = 203;

   mtl_command_buffer *cb = mtl_new_command_buffer(&md.dev);
   struct kosm_cmdbuf *kcb = cb;
   mtl_begin_command_buffer(cb, NULL);
   mtl_compute_encoder *enc = mtl_new_compute_command_encoder(cb);

   /* True 2-way LRU under A, B, A, C:
    * - A -> [idx]=A
    * - B -> [idx]=B, [alt]=A
    * - A (alt hit) -> promotes A to [idx]=A, [alt]=B
    * - C -> evicts LRU B, leaving [idx]=C, [alt]=A */
   const uint32_t gen = kcb->retained_gen;
   mtl_compute_set_pipeline_state(enc, p1);
   assert(kcb->retained_ht[idx1].obj == p1 && kcb->retained_ht[idx1].gen == gen);

   mtl_compute_set_pipeline_state(enc, p2);
   assert(kcb->retained_ht[idx1].obj == p2 && kcb->retained_ht[idx1].gen == gen);
   assert(kcb->retained_ht[alt1].obj == p1 && kcb->retained_ht[alt1].gen == gen);

   mtl_compute_set_pipeline_state(enc, p1);
   assert(kcb->retained_ht[idx1].obj == p1 && kcb->retained_ht[idx1].gen == gen);
   assert(kcb->retained_ht[alt1].obj == p2 && kcb->retained_ht[alt1].gen == gen);

   mtl_compute_set_pipeline_state(enc, p3);
   assert(kcb->retained_ht[idx1].obj == p3 && kcb->retained_ht[idx1].gen == gen);
   assert(kcb->retained_ht[alt1].obj == p1 && kcb->retained_ht[alt1].gen == gen);

   for (int i = 0; i < 200; i++) {
      mtl_compute_set_pipeline_state(enc, p1);
      mtl_compute_set_pipeline_state(enc, p2);
   }
   mtl_end_encoding(enc);
   mtl_release(enc);
   mtl_end_command_buffer(cb);

   /* All three retained exactly once by cb->rec (refs == 2) */
   assert(util_dynarray_num_elements(&kcb->rec->retained, void *) == 3);
   assert(p1->base.refs == 2 && p2->base.refs == 2 && p3->base.refs == 2);

   /* Also verify 16-CB commit batch increments rec->in_flight and reuses free_pending */
   mtl_command_queue *q = mtl_new_command_queue(&md.dev);
   mtl_commit_options *opts = mtl_new_commit_options();
   mtl_commit_options_add_feedback_handler(opts, (mtl_feedback_handler_callback)(void *)1, NULL);

   struct kosm_pending *recycled = calloc(1, sizeof(*recycled));
   util_dynarray_init(&recycled->callbacks, NULL);
   util_dynarray_init(&recycled->recs, NULL);
   util_dynarray_init(&recycled->stamps, NULL);
   util_dynarray_append(&md.dev.free_pending, recycled);

   mtl_command_buffer *cbs[16];
   for (int i = 0; i < 16; i++) {
      cbs[i] = mtl_new_command_buffer(&md.dev);
      mtl_begin_command_buffer(cbs[i], NULL);
      mtl_end_command_buffer(cbs[i]);
   }
   mtl_command_queue_commit(q, cbs, 16, opts);
   assert(md.dev.feedback_in_flight == 1);
   assert(util_dynarray_num_elements(&md.dev.free_pending, struct kosm_pending *) == 0);
   for (int i = 0; i < 16; i++) {
      struct kosm_cmdbuf *c = cbs[i];
      assert(c->rec->in_flight == 1);
      assert(c->committed);
   }

   /* Clean up pending record and command buffers */
   struct kosm_queue *kq = q;
   assert(util_dynarray_num_elements(&kq->pending, struct kosm_pending *) == 1);
   struct kosm_pending *p =
      *util_dynarray_element(&kq->pending, struct kosm_pending *, 0);
   assert(p == recycled);
   assert(util_dynarray_num_elements(&p->recs, struct kosm_rec *) == 16);
   for (int i = 0; i < 16; i++)
      kosm_rec_complete(&md.dev, ((struct kosm_cmdbuf *)cbs[i])->rec);
   util_dynarray_fini(&p->callbacks);
   util_dynarray_fini(&p->recs);
   util_dynarray_fini(&p->stamps);
   free(p);
   util_dynarray_clear(&kq->pending);
   for (int i = 0; i < 16; i++)
      mtl_release(cbs[i]);

   mtl_release(cb);
   assert(p1->base.refs == 1 && p2->base.refs == 1 && p3->base.refs == 1);
   mtl_release(opts);
   mtl_release(q);
   free(arena);
   printf("PASS: test_retain_lru_and_commit_batch\n");
}

/* --- TEST 7: kosm_resource.c unlocked buffer_place() & atomic resource_id - */
struct bind_arg {
   mtl_buffer *buf;
   uint64_t gpu;
};

static void *
bind_thread(void *arg)
{
   struct bind_arg *ba = arg;
   ba->gpu = mtl_buffer_get_gpu_address(ba->buf);
   return NULL;
}

static void
test_resource_unlocked_place_and_atomic_id(void)
{
   mock_reset();
   struct mock_dev md;
   mock_dev_init(&md);
   md.dev.private_mode = KOSM_PRIVATE_OWN;

   /* Part A: 2 concurrent threads binding large (> 1 MiB) private buffers.
    * The mock kosm_value_wait() requires BOTH threads to enter simultaneously
    * before either returns -> would deadlock if dev->priv_lock stayed held! */
   mtl_heap *h = mtl_new_heap_pageless(&md.dev, 8ull * 1024 * 1024);
   mtl_buffer *b1 = mtl_new_buffer_with_length(h, 2ull * 1024 * 1024, 0);
   mtl_buffer *b2 = mtl_new_buffer_with_length(h, 2ull * 1024 * 1024, 2ull * 1024 * 1024);

   g_wait_rendezvous_target = 2;
   g_wait_rendezvous_arrived = 0;
   struct bind_arg a1 = {.buf = b1}, a2 = {.buf = b2};
   pthread_t t1, t2;
   assert(pthread_create(&t1, NULL, bind_thread, &a1) == 0);
   assert(pthread_create(&t2, NULL, bind_thread, &a2) == 0);
   pthread_join(t1, NULL);
   pthread_join(t2, NULL);
   assert(a1.gpu != 0 && a2.gpu != 0 && a1.gpu != a2.gpu);

   /* Part B: 4 concurrent threads binding small (<= 1 MiB) private buffers on
    * empty pchunks -> all 4 enter pchunk_new() unlocked simultaneously, then
    * re-scan converges onto a single shared 4 MiB chunk and releases the 3
    * redundant chunks without accumulating them in dev->pchunks. */
   mtl_buffer *small_bufs[4];
   struct bind_arg small_args[4];
   pthread_t small_threads[4];
   for (int i = 0; i < 4; i++) {
      small_bufs[i] =
         mtl_new_buffer_with_length(h, 4096, 4ull * 1024 * 1024 + i * 4096ull);
      small_args[i] = (struct bind_arg){.buf = small_bufs[i], .gpu = 0};
   }
   int rel_before = __atomic_load_n(&g_hobj_release_calls, __ATOMIC_RELAXED);
   g_wait_rendezvous_target = 4;
   g_wait_rendezvous_arrived = 0;
   for (int i = 0; i < 4; i++)
      assert(pthread_create(&small_threads[i], NULL, bind_thread, &small_args[i]) == 0);
   for (int i = 0; i < 4; i++)
      pthread_join(small_threads[i], NULL);

   assert(util_dynarray_num_elements(&md.dev.pchunks, struct kosm_pchunk *) == 1);
   int rel_after = __atomic_load_n(&g_hobj_release_calls, __ATOMIC_RELAXED);
   assert(rel_after - rel_before == 3);
   struct kosm_pchunk *sole_chunk =
      *util_dynarray_element(&md.dev.pchunks, struct kosm_pchunk *, 0);
   assert(sole_chunk->used == 4u * 4096u);
   for (int i = 0; i < 4; i++) {
      assert(small_args[i].gpu >= sole_chunk->gpu &&
             small_args[i].gpu + 4096u <= sole_chunk->gpu + sole_chunk->size);
      for (int j = i + 1; j < 4; j++) {
         uint64_t diff = small_args[i].gpu > small_args[j].gpu
                            ? small_args[i].gpu - small_args[j].gpu
                            : small_args[j].gpu - small_args[i].gpu;
         assert(diff >= 4096u);
      }
   }

   /* Part C: atomic resource_id does not cache 0 on failure and caches non-0 */
   g_wait_rendezvous_target = 0;
   struct kosm_texture tex = {
      .base = {.type = KOSM_T_TEXTURE, .refs = 1},
      .dev = &md.dev,
      .h = {.id = 500},
      .serial = 1,
   };
   struct kosm_sampler samp = {
      .base = {.type = KOSM_T_SAMPLER, .refs = 1},
      .dev = &md.dev,
      .h = {.id = 501},
      .serial = 2,
   };
   g_wait_use_forced = 1;
   g_wait_forced_ret = 0;
   g_wait_calls = 0;
   assert(mtl_texture_get_gpu_resource_id(&tex) == 0);
   assert(mtl_sampler_get_gpu_resource_id(&samp) == 0);
   assert(g_wait_calls == 2);
   /* Retry with non-zero -> fetches & caches */
   g_wait_forced_ret = 0xdeadbeef1234ull;
   assert(mtl_texture_get_gpu_resource_id(&tex) == 0xdeadbeef1234ull);
   assert(mtl_sampler_get_gpu_resource_id(&samp) == 0xdeadbeef1234ull);
   assert(g_wait_calls == 4);
   /* Subsequent calls hit cached atomic value with 0 waits */
   assert(mtl_texture_get_gpu_resource_id(&tex) == 0xdeadbeef1234ull);
   assert(mtl_sampler_get_gpu_resource_id(&samp) == 0xdeadbeef1234ull);
   assert(g_wait_calls == 4);

   mtl_release(b1);
   mtl_release(b2);
   for (int i = 0; i < 4; i++)
      mtl_release(small_bufs[i]);
   mtl_release(h);
   printf("PASS: test_resource_unlocked_place_and_atomic_id\n");
}

int
main(void)
{
   test_s_addr_delta();
   test_default_scissor_elision();
   test_stream_wide_index_base();
   test_hoist_flush_barriers_and_delta();
   test_wait_for_event_elision();
   test_retain_lru_and_commit_batch();
   test_resource_unlocked_place_and_atomic_id();
   printf("ALL WAVE 3A REMOTE BRIDGE TESTS PASSED\n");
   return 0;
}
