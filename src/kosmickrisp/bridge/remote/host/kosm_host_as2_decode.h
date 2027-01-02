/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * RT v2 (KOSM_FEATURE2_RT_V2, PROTOCOL.md "Acceleration structures, second
 * version"): what the records may ask for, and the helper's own account of
 * every structure. Part of kosm_host_decode.c; the Metal calls are in
 * kosm_host_as2.h.
 *
 * Instances are read by the GPU alone, in the encoder of the build. A kernel
 * holds each token against the queue's table (struct kh_as2_table), which the
 * CPU wrote from the context's live structures under as2->lock, and sets the
 * bit of each slot it takes. So the CPU knows, when it encodes, everything the
 * build can take, and keeps all of it while the build is in flight; the
 * commit's completion reads the bits and makes children of those the build
 * did take (kh_as2_children), and nobody waits.
 *
 * Locks: as2->lock, then compl_lock. No wait for the GPU under either, and no
 * kh_obj_release() under as2->lock, which takes it. Metal's feedback thread
 * takes references, and never drops one: a structure ends on the ring thread
 * or the closer.
 */

#include <CommonCrypto/CommonDigest.h>

/* A queue's memory for checked instances and tables, all together, before
 * its encode thread waits for its earlier commits to give some back. */
#define AS2_WAITING  (256ull << 20)
#define AS2_IDLE     1024u             /* commits after which unused pages go */
#define AS2_BITS     (KOSM_AS2_STRUCTURES_MOST / 8) /* a child bitmap, at most */
#define AS2_INSTANCE sizeof(struct kosm_as_instance)
#define AS2_FLAGS    (KOSM_AS2_ALLOW_UPDATE | KOSM_AS2_ALLOW_COMPACTION |                          \
                      KOSM_AS2_PREFER_FAST_TRACE | KOSM_AS2_PREFER_FAST_BUILD | KOSM_AS2_LOW_MEMORY)

static struct kh_as2_ctx *
as2_ctx(struct kh_ctx *c)
{
   return atomic_load_explicit(&c->as2, memory_order_acquire);
}

/* ------------------------------------------------------------------------
 * Child sets and the live structures
 * ------------------------------------------------------------------------ */

static struct kh_as2_set *
as2_set_ref(struct kh_as2_set *set)
{
   if (set)
      atomic_fetch_add_explicit(&set->refs, 1, memory_order_relaxed);
   return set;
}

/* Ring thread (or closer), not under the lock: it may be the end of a structure. */
static void
as2_set_unref(struct kh_as2_set *set)
{
   if (!set || atomic_fetch_sub_explicit(&set->refs, 1, memory_order_acq_rel) != 1)
      return;
   for (uint32_t i = 0; i < set->count; i++)
      kh_obj_release(set->members[i].obj);
   as2_set_unref(set->all);            /* a table's: it has none itself */
   free(set->members);
   free(set);
}

static bool
as2_set_add(struct kh_as2_set *set, struct kh_obj *o)
{
   if (set->count == set->room) {
      const uint32_t room = set->room ? set->room * 2 : 16;
      struct kh_as2_member *m = realloc(set->members, room * sizeof(*m));
      if (!m)
         return false;
      set->members = m;
      set->room = room;
   }
   atomic_fetch_add_explicit(&o->as2->refs, 1, memory_order_relaxed);
   set->members[set->count++] = (struct kh_as2_member){o, o->as2->slot};
   return true;
}

/* A build's record and its children, of whom there are none yet. */
static struct kh_as2_taken *
as2_taken_new(void)
{
   struct kh_as2_taken *n = calloc(1, sizeof(*n));
   struct kh_as2_set *set = n ? calloc(1, sizeof(*set)) : NULL;
   if (!set) {
      free(n);
      return NULL;
   }
   atomic_init(&set->refs, 1);
   n->children = set;
   return n;
}

/* One no structure has. */
static void
as2_taken_drop(struct kh_as2_taken *n)
{
   if (n)
      free(n->children);
   free(n);
}

struct kh_as2_taken *
kh_as2_taken_out(struct kh_queue *q, uint64_t first_no, uint32_t count)
{
   struct kh_as2_taken *out = NULL, **end = &out, **p = &q->taken;
   while (*p) {
      struct kh_as2_taken *n = *p;
      if (n->commit_no - first_no >= count) {
         p = &n->next;
         continue;
      }
      *p = n->next;
      n->next = NULL;
      *end = n;
      end = &n->next;
   }
   q->taken_tail = p;
   return out;
}

void
kh_as2_children(struct kh_ctx *c, struct kh_as2_taken *list, bool failed)
{
   struct kh_as2_ctx *a = as2_ctx(c);
   pthread_mutex_lock(&a->lock);
   for (const struct kh_as2_taken *n = list; n; n = n->next) {
      /* Looked up by the table's members, not by the bits: a bit that is none
       * of theirs, which only a guest's shader could have set, is not seen. */
      bool all = failed;
      for (uint32_t i = 0; !all && i < n->count; i++) {
         const struct kh_as2_member *m = &n->table->members[i];
         if (m->slot < n->slots &&
             (atomic_load_explicit(&n->bits[m->slot / 32], memory_order_relaxed) >> (m->slot % 32) & 1))
            all = !as2_set_add(n->children, m->obj);
      }
      if (all && !n->children->all)
         n->children->all = as2_set_ref(n->table);
   }
   pthread_mutex_unlock(&a->lock);
   while (list) {
      struct kh_as2_taken *n = list;
      list = n->next;
      free(n);
   }
}

/* The closer, before it releases what the records point to. */
static void
as2_taken_end(struct kh_ctx *c)
{
   for (uint32_t i = 0; i < c->queues; i++) {
      struct kh_queue *q = &c->q[i];
      pthread_mutex_lock(&c->compl_lock);
      struct kh_as2_taken *list = q->taken;
      q->taken = NULL;
      q->taken_tail = &q->taken;
      pthread_mutex_unlock(&c->compl_lock);
      while (list) {
         struct kh_as2_taken *n = list;
         list = n->next;
         free(n);
      }
   }
}

/* A grave for what a build displaces, made before anything is encoded. */
static struct kh_grave *
as2_grave_new(void)
{
   struct kh_grave *g = calloc(1, sizeof(*g));
   struct kh_as2_grave *a = g ? calloc(1, sizeof(*a)) : NULL;
   if (!a) {
      free(g);
      return NULL;
   }
   g->as2 = a;
   return g;
}

static void
as2_grave_drop(struct kh_grave *g)
{
   if (g)
      free(g->as2);
   free(g);
}

/* Into the ground, unless there is nothing in it. */
static void
as2_bury(struct kh_ctx *c, struct kh_grave *g)
{
   if (g->as2->set || g->as2->table || g->as2->size.page || g->as2->check.page)
      bury_grave(c, g);
   else
      as2_grave_drop(g);
}

/* No commit uses it any more (ring thread; closing: nobody is told). */
static void
as2_grave_release(struct kh_ctx *c, struct kh_as2_grave *g, bool closing)
{
   if (!g)
      return;
   struct kh_as2_ctx *a = as2_ctx(c);
   uint32_t bad = 0;
   pthread_mutex_lock(&a->lock);
   if (g->check.page)
      bad = atomic_load_explicit(
         (_Atomic uint32_t *)&((struct kh_as2_check *)kh_x_as2_cell_ptr(&g->check))->bad,
         memory_order_acquire);
   kh_x_as2_cell_free(a, &g->check);
   kh_x_as2_cell_free(a, &g->size);
   pthread_mutex_unlock(&a->lock);
   if (bad && !closing) {
      kh_lens_skip(c, g->queue, g->commit_no, KOSM_OP_S_BUILD_AS2,
                   KOSM_HOST_LENS_SKIP_INSTANCE, 0, bad);
      atomic_fetch_add(&c->host->st.refusals, 1);
      atomic_fetch_add((_Atomic uint64_t *)&c->hdr->refusals, 1);
      /* the 1st, 2nd, 4th, 8th ... */
      if (!(++a->bad_builds & (a->bad_builds - 1)))
         kh_log(c->host, KOSM_HOST_LOG_WARN,
                "ctx %u: a top structure's build left out %u instances with no live bottom "
                "structure (%u such builds)", c->index, bad, a->bad_builds);
   }
   as2_set_unref(g->set);
   as2_set_unref(g->table);
   free(g);
}

/* A bottom structure has contents: instances may name it from now on. */
static void
as2_live(struct kh_as2_ctx *a, struct kh_obj *o)
{
   struct kh_as2 *as = o->as2;
   if (as->role != KOSM_AS2_BOTTOM || as->destroyed || as->live_no)
      return;
   as->live_no = ++a->live_no;
   as->live_prev = a->live_last;
   as->live_next = NULL;
   if (a->live_last)
      a->live_last->as2->live_next = o;
   else
      a->live_first = o;
   a->live_last = o;
}

static void
as2_not_live(struct kh_as2_ctx *a, struct kh_obj *o)
{
   struct kh_as2 *as = o->as2;
   if (!as->live_no)
      return;
   if (as->live_prev)
      as->live_prev->as2->live_next = as->live_next;
   else
      a->live_first = as->live_next;
   if (as->live_next)
      as->live_next->as2->live_prev = as->live_prev;
   else
      a->live_last = as->live_prev;
   as->live_prev = as->live_next = NULL;
   as->live_no = 0;
}

/* The queue's next build starts a table of its own. The set goes to g. */
static void
as2_table_end(struct kh_as2_table *t, struct kh_as2_grave *g)
{
   atomic_store(&t->page->table, false);
   g->set = t->set;
   memset(t, 0, sizeof(*t));
}

/* The ring thread reads a DESTROY: no build encoded from now on takes the
 * structure, but one of a commit being encoded, whose queue has the table
 * already. The tables that have it must go, or it would live as long as they. */
static void
as2_destroy(struct kh_ctx *c, struct kh_obj *o)
{
   struct kh_as2_ctx *a = as2_ctx(c);
   if (!o->as2)
      return;
   struct kh_grave *graves[KOSM_MAX_QUEUES];
   uint32_t n = 0;
   pthread_mutex_lock(&a->lock);
   const uint64_t no = o->as2->live_no;
   o->as2->destroyed = true;
   as2_not_live(a, o);
   for (uint32_t i = 0; no && i < c->queues; i++) {
      struct kh_as2_queue *q = &a->q[i];
      if (!q->table.page || q->table.live_no < no)
         continue;
      /* without memory for a grave it goes at a commit's end */
      if (q->encoding || !(graves[n] = as2_grave_new()))
         q->table.stale = true;
      else
         as2_table_end(&q->table, graves[n++]->as2);
   }
   pthread_mutex_unlock(&a->lock);
   while (n)
      as2_bury(c, graves[--n]);
}

/* Around the encoding of a commit with KOSM_COMMIT_AS (encode thread). */
static void
as2_commit(struct kh_queue *q, bool begin)
{
   struct kh_as2_ctx *a = as2_ctx(q->ctx);
   if (!a)
      return;
   struct kh_as2_queue *aq = &a->q[q->index];
   struct kh_grave *g = NULL;
   pthread_mutex_lock(&a->lock);
   aq->encoding = begin;
   if (!begin && aq->table.stale && (g = as2_grave_new()))
      as2_table_end(&aq->table, g->as2);
   pthread_mutex_unlock(&a->lock);
   if (g)
      as2_bury(q->ctx, g);
}

/* The last reference went: the storage goes, and the slot is free (from
 * kh_obj_release, ring thread or closer). No table has the structure: each
 * would hold a reference through its set. */
static void
as2_free(struct kh_obj *o)
{
   struct kh_as2_ctx *a = as2_ctx(o->ctx);
   struct kh_as2 *as = o->as2;
   pthread_mutex_lock(&a->lock);
   as2_not_live(a, o);
   kh_x_as2_cell_free(a, &as->size);
   a->slots[as->slot / 64] &= ~(1ull << (as->slot % 64));
   a->slots_taken--;
   pthread_mutex_unlock(&a->lock);
   as2_set_unref(as->children);
   free(as);
   o->as2 = NULL;
}

/* The context's end: its objects and graves are gone, its tables not. */
static void
as2_ctx_end(struct kh_ctx *c)
{
   struct kh_as2_ctx *a = as2_ctx(c);
   if (!a)
      return;
   for (uint32_t i = 0; i < KOSM_MAX_QUEUES; i++)
      as2_set_unref(a->q[i].table.set);
   atomic_store(&c->as2, NULL);
   kh_x_as2_ctx_free(a);
}

/* ------------------------------------------------------------------------
 * Geometries
 * ------------------------------------------------------------------------ */

/* A vertex format's bytes, and in *align its stride's divisor; 0: none. */
static uint32_t
as2_format(uint64_t formats, uint32_t format, uint32_t *align)
{
   if (format > 63 || !((formats >> format) & 1))
      return 0;
   *align = 4;
   switch (format) {
   case KOSM_AS_FORMAT_RG8_UNORM:
   case KOSM_AS_FORMAT_RG8_SNORM: *align = 1; return 2;
   case KOSM_AS_FORMAT_RGBA8_UNORM:
   case KOSM_AS_FORMAT_RGBA8_SNORM: *align = 1; return 4;
   case KOSM_AS_FORMAT_RG16_UNORM:
   case KOSM_AS_FORMAT_RG16_SNORM:
   case KOSM_AS_FORMAT_RG16_FLOAT: *align = 2; return 4;
   case KOSM_AS_FORMAT_RGBA16_UNORM:
   case KOSM_AS_FORMAT_RGBA16_SNORM:
   case KOSM_AS_FORMAT_RGBA16_FLOAT: *align = 2; return 8;
   case KOSM_AS_FORMAT_RG32_FLOAT: return 8;
   case KOSM_AS_FORMAT_RGB32_FLOAT: return 12;
   case KOSM_AS_FORMAT_RGBA32_FLOAT: return 16;
   case KOSM_AS_FORMAT_RGB10A2_UNORM: return 4;
   default: return 0;
   }
}

/* The flags and count of a query or build. */
static uint32_t
as2_shape_check(const struct kosm_rt_caps *rt, uint32_t type, uint32_t flags, uint32_t count,
                struct kosm_ref geometries)
{
   if ((flags & ~AS2_FLAGS) ||
       (type == KOSM_AS2_TOP && (geometries.region || geometries.offset)))
      return KOSM_ERR_OP;
   if ((type != KOSM_AS2_BOTTOM && type != KOSM_AS2_TOP) ||
       ((flags & KOSM_AS2_PREFER_FAST_TRACE) && (flags & KOSM_AS2_PREFER_FAST_BUILD)) ||
       count > (type == KOSM_AS2_TOP ? rt->max_instances : rt->max_geometries))
      return KOSM_ERR_RANGE;
   return KOSM_ERR_NONE;
}

/* The helper's own copy of an array of geometries, read once: to free() in
 * *out, NULL for none. */
static uint32_t
as2_geometries_copy(struct kh_ctx *c, struct kosm_ref at, uint32_t count,
                    struct kosm_as_geometry **out)
{
   *out = NULL;
   if (!count)
      return KOSM_ERR_NONE;
   if (at.offset & 3)
      return KOSM_ERR_RANGE;
   const uint64_t bytes = (uint64_t)count * sizeof(**out);
   const struct kh_region *r = at.region & KOSM_REF_BUFFER_BIT ? NULL : ref_check(c, at, bytes);
   if (!r || !r->ptr)
      return KOSM_ERR_REGION;
   struct kosm_as_geometry *g = malloc(bytes);
   if (!g)
      return KOSM_ERR_NO_MEMORY;
   memcpy(g, r->ptr + at.offset, bytes);
   *out = g;
   return KOSM_ERR_NONE;
}

/* Every word of the geometries but where addresses lead: the zero rule, and
 * all Metal asserts on. In a query there are no addresses. */
static uint32_t
as2_geometries_check(const struct kosm_rt_caps *rt, const struct kosm_as_geometry *geometries,
                     uint32_t count, bool query, char *why, size_t size)
{
   uint64_t primitives = 0;
#define BAD(cond, err)                                                                             \
   do {                                                                                            \
      if (cond) {                                                                                  \
         snprintf(why, size, "geometry %u: %s", i, #cond);                                         \
         return (err);                                                                             \
      }                                                                                            \
   } while (0)
   for (uint32_t i = 0; i < count; i++) {
      const struct kosm_as_geometry *g = &geometries[i];
      const bool boxes = g->type == KOSM_AS_BOXES;
      const uint64_t input = kosm_u64_get(g->input), bytes = kosm_u64_get(g->input_bytes);
      const uint64_t indices = kosm_u64_get(g->indices), data = kosm_u64_get(g->data);
      const uint64_t transform = kosm_u64_get(g->transform);
      BAD(g->type != KOSM_AS_TRIANGLES && !boxes, KOSM_ERR_RANGE);
      BAD(g->type != geometries[0].type, KOSM_ERR_RANGE);
      BAD(g->pad || g->pad2.lo || g->pad2.hi, KOSM_ERR_OP);
      BAD(g->flags & ~(KOSM_AS_GEOMETRY_OPAQUE | KOSM_AS_GEOMETRY_NO_DUPLICATE |
                       (boxes ? 0 : KOSM_AS_GEOMETRY_TRANSFORM)), KOSM_ERR_OP);
      BAD((query || !g->primitives) && (input || indices || transform || data), KOSM_ERR_OP);
      BAD(!g->data_bytes && (g->data_stride || data), KOSM_ERR_OP);
      BAD((g->data_bytes & 3) || g->data_bytes > rt->max_primitive_data, KOSM_ERR_RANGE);
      BAD((g->data_stride & 3) || g->data_stride < g->data_bytes, KOSM_ERR_RANGE);
      primitives += g->primitives;
      BAD(primitives > rt->max_primitives, KOSM_ERR_RANGE);
      if (boxes) {
         BAD(g->vertex_format || g->index_type || bytes || indices || transform, KOSM_ERR_OP);
         BAD(g->stride < 24 || (g->stride & 3), KOSM_ERR_RANGE);
         continue;
      }
      BAD(g->index_type == KOSM_AS_INDEX_NONE && indices, KOSM_ERR_OP);
      BAD(!(g->flags & KOSM_AS_GEOMETRY_TRANSFORM) && transform, KOSM_ERR_OP);
      BAD(g->index_type > KOSM_AS_INDEX_UINT32, KOSM_ERR_RANGE);
      uint32_t align = 1;
      const uint32_t format = as2_format(rt->vertex_formats, g->vertex_format, &align);
      BAD(!format, KOSM_ERR_RANGE);
      BAD(g->stride < format || g->stride % align, KOSM_ERR_RANGE);
      if (query || !g->primitives)
         continue;
      const uint64_t vertices = g->index_type ? 1 : 3ull * g->primitives;
      BAD(bytes < (vertices - 1) * g->stride + format, KOSM_ERR_RANGE);
   }
#undef BAD
   return KOSM_ERR_NONE;
}

/* A range a build reads or writes, whole in the context's memory. */
static uint32_t
as2_range(struct kh_stream *s, uint64_t addr, uint64_t bytes, uint32_t align, void **buffer)
{
   void *b;
   const uint32_t err = addr_resolve_aligned(s, addr, bytes, align, &b);
   if (!err && buffer)
      *buffer = b;
   return err;
}

/* Byte span validated against guest memory and scratch overlap for a checked
 * geometry with primitives > 0. Covers everything Metal is told to read. */
static uint64_t
as2_input_span(const struct kosm_as_geometry *g)
{
   if (g->type == KOSM_AS_BOXES)
      return kh_as2_box_bytes(g);
   const uint64_t passed = kh_as2_vertex_bytes(g);
   const uint64_t claimed = kosm_u64_get(g->input_bytes);
   return claimed > passed ? claimed : passed;
}

/* Where the addresses of checked geometries lead. No product here passes 64
 * bits: counts are below 2^28 and strides below 2^32. */
static uint32_t
as2_geometries_ranges(struct kh_stream *s, const struct kosm_as_geometry *geometries, uint32_t count)
{
   for (uint32_t i = 0; i < count; i++) {
      const struct kosm_as_geometry *g = &geometries[i];
      const uint64_t n = g->primitives;
      if (!n)
         continue;
      const char *what = "input";
      uint32_t err = as2_range(s, kosm_u64_get(g->input), as2_input_span(g), 4, NULL);
      if (!err && g->index_type) {
         const uint32_t size = g->index_type == KOSM_AS_INDEX_UINT32 ? 4 : 2;
         what = "indices";
         err = as2_range(s, kosm_u64_get(g->indices), 3 * n * size, size, NULL);
      }
      if (!err && (g->flags & KOSM_AS_GEOMETRY_TRANSFORM)) {
         what = "transform";
         err = as2_range(s, kosm_u64_get(g->transform), 48, 4, NULL);
      }
      if (!err && g->data_bytes) {
         what = "data";
         err = as2_range(s, kosm_u64_get(g->data), kh_as2_data_bytes(g), 4, NULL);
      }
      if (err) {
         snprintf(s->why, sizeof(s->why), "geometry %u: %s", i, what);
         return err;
      }
   }
   return KOSM_ERR_NONE;
}

static bool
as2_meet(uint64_t a, uint64_t a_bytes, uint64_t b, uint64_t b_bytes)
{
   return a_bytes && b_bytes && (a < b ? b - a < a_bytes : a - b < b_bytes);
}

/* Whether what a build needs of its scratch lies over what it reads of its
 * geometries, all of them checked: Metal would build of what it just wrote
 * there. (Instances are read before, by the check, into memory of ours.) */
static bool
as2_scratch_meets(const struct kosm_as_geometry *geometries, uint32_t count, uint64_t scratch,
                  uint64_t bytes)
{
   for (uint32_t i = 0; bytes && i < count; i++) {
      const struct kosm_as_geometry *g = &geometries[i];
      const uint64_t n = g->primitives;
      if (n && (as2_meet(scratch, bytes, kosm_u64_get(g->input), as2_input_span(g)) ||
                as2_meet(scratch, bytes, kosm_u64_get(g->indices),
                         !g->index_type ? 0 : 3 * n * (g->index_type == KOSM_AS_INDEX_UINT32 ? 4 : 2)) ||
                as2_meet(scratch, bytes, kosm_u64_get(g->transform),
                         g->flags & KOSM_AS_GEOMETRY_TRANSFORM ? 48 : 0) ||
                as2_meet(scratch, bytes, kosm_u64_get(g->data), kh_as2_data_bytes(g))))
         return true;
   }
   return false;
}

static struct kh_as2_shape
as2_shape(uint32_t flags, uint32_t count, const struct kosm_as_geometry *geometries)
{
   struct kh_as2_shape shape = {.flags = flags, .count = count};
   if (geometries && (flags & KOSM_AS2_ALLOW_UPDATE)) {
      CC_SHA256_CTX sha;
      CC_SHA256_Init(&sha);
      for (uint32_t i = 0; i < count; i++) {
         const struct kosm_as_geometry *g = &geometries[i];
         const uint32_t words[5] = {g->type, g->flags, g->primitives,
                                    g->vertex_format | (uint32_t)g->index_type << 16, g->data_bytes};
         CC_SHA256_Update(&sha, words, sizeof(words));
      }
      CC_SHA256_Final(shape.geometries, &sha);
   }
   return shape;
}

/* ------------------------------------------------------------------------
 * Ring records
 * ------------------------------------------------------------------------ */

static uint32_t
as2_query(struct kh_ctx *c, const struct kosm_query_as_sizes2 *r, uint32_t arg)
{
   const struct kosm_rt_caps *rt = &c->host->rt;
   if (arg)
      return KOSM_ERR_OP;
   uint32_t err = as2_shape_check(rt, r->type, r->flags, r->count, r->geometries);
   if (err)
      return err;
   for (uint32_t i = 0; i < 3; i++)
      if (r->slot[i] >= c->values_count || r->slot[i] == r->slot[(i + 1) % 3])
         return KOSM_ERR_RANGE;
   struct kosm_as_geometry *g = NULL;
   if (r->type == KOSM_AS2_BOTTOM)
      err = as2_geometries_copy(c, r->geometries, r->count, &g);
   if (!err && g)
      err = as2_geometries_check(rt, g, r->count, true, c->why, sizeof(c->why));
   if (err) {
      free(g);
      return err;
   }
   if (r->type == KOSM_AS2_BOTTOM)
      c->pass_extra += r->count / 128; /* 5 ms for 65,536: a pass of its own */
   uint64_t sizes[3] = {0};
   void *pool = kh_x_pool_push();
   const bool has = kh_x_as2_sizes(c->host->device,
                                   kh_x_as2_descriptor(r->type, r->flags, r->count, g, 0), sizes) &&
                    sizes[0] <= rt->max_as_bytes;
   kh_x_pool_drain(&pool);
   free(g);
   if (!(r->flags & KOSM_AS2_ALLOW_UPDATE))
      sizes[2] = 0;
   for (uint32_t i = 0; i < 3; i++)
      value_write(c, r->slot[i], r->serial, has ? sizes[i] : 0, has ? KOSM_ERR_NONE : KOSM_ERR_RANGE);
   return KOSM_ERR_NONE;
}

static bool
as2_room(const struct kh_ctx *c, const struct kh_as2_ctx *a, uint64_t bytes)
{
   const struct kosm_rt_caps *rt = &c->host->rt;
   return a->slots_taken < rt->max_structures && c->as_bytes < rt->budget_bytes &&
          bytes <= rt->budget_bytes - c->as_bytes;
}

/* The storage and account of a new structure; a status for its value slots. */
static uint32_t
as2_storage(struct kh_ctx *c, struct kh_as2_ctx *a, struct kh_obj *o, uint64_t size, uint32_t type)
{
   struct kosm_host *h = c->host;
   if (!as2_room(c, a, size)) {
      kh_reap(c); /* what is ready to go */
      if (!as2_room(c, a, size))
         return KOSM_ERR_LIMIT;
   }
   /* the last generation would make KOSM_AS_INACTIVE's upper bits */
   if (h->as_generation >= (UINT64_MAX >> 20) - 1)
      return KOSM_ERR_LIMIT;
   void *mtl = kh_x_new_as(h->device, size);
   if (!mtl)
      return KOSM_ERR_NO_MEMORY;
   const uint64_t bytes = kh_x_as_allocated(mtl);
   struct kh_as2 *as = as2_room(c, a, bytes) ? calloc(1, sizeof(*as)) : NULL;
   if (!as) {
      const uint32_t status = as2_room(c, a, bytes) ? KOSM_ERR_NO_MEMORY : KOSM_ERR_LIMIT;
      mtl_release(mtl);
      return status;
   }
   atomic_init(&as->refs, 1);
   as->role = type;
   pthread_mutex_lock(&a->lock);
   uint32_t w = 0;
   while (a->slots[w] == UINT64_MAX)
      w++;
   as->slot = w * 64 + (uint32_t)__builtin_ctzll(~a->slots[w]);
   a->slots[w] |= 1ull << (as->slot % 64);
   a->slots_taken++;
   pthread_mutex_unlock(&a->lock);
   as->token = ++h->as_generation << 20 | as->slot;
   o->as2 = as;
   o->mtl = mtl;
   o->size = size;
   o->as_bytes = bytes;
   c->as_bytes += bytes;
   o->gpu_resource_id = kh_x_as_id(mtl);
   o->resident = 1;
   mtl_residency_set_add_allocation(c->residency, mtl);
   c->residency_dirty = true;
   return KOSM_ERR_NONE;
}

static uint32_t
as2_create(struct kh_ctx *c, const struct kosm_create_as2 *r, uint32_t arg)
{
   const uint64_t size = kosm_u64_get(r->size);
   if (arg || r->pad)
      return KOSM_ERR_OP;
   if (r->type > KOSM_AS2_TOP || !size || size > c->host->rt.max_as_bytes ||
       r->id >= c->values_count || r->token_slot >= c->values_count || r->id == r->token_slot)
      return KOSM_ERR_RANGE;
   struct kh_as2_ctx *a = as2_ctx(c);
   if (!a) {
      a = kh_x_as2_ctx_new(c->host);
      if (!a)
         return KOSM_ERR_NO_MEMORY;
      atomic_store_explicit(&c->as2, a, memory_order_release);
   }
   struct kh_obj *o;
   uint32_t err = new_obj(c, r->id, KH_AS2, &o);
   if (err)
      return err;
   const uint32_t status = as2_storage(c, a, o, size, r->type);
   const uint64_t token = status ? 0 : o->as2->token, resource = o->gpu_resource_id;
   err = publish(c, o);
   if (err)
      return err;
   value_write(c, r->token_slot, r->serial, token, status);
   value_write(c, r->id, r->serial, resource, status);
   return KOSM_ERR_NONE;
}

/* ------------------------------------------------------------------------
 * A queue's memory
 * ------------------------------------------------------------------------ */

static uint64_t
as2_done(const struct kh_queue *q)
{
   return atomic_load_explicit((const _Atomic uint64_t *)&q->done_upto, memory_order_acquire);
}

/* Frees the pages no commit and no table uses. */
static void
as2_trim(struct kh_queue *q)
{
   struct kh_as2_ctx *a = as2_ctx(q->ctx);
   struct kh_as2_queue *aq = &a->q[q->index];
   for (struct kh_as2_page **p = &aq->pages; *p;) {
      struct kh_as2_page *g = *p;
      if (atomic_load(&g->table) || g->last > as2_done(q)) {
         p = &g->next;
         continue;
      }
      *p = g->next;
      aq->bytes -= g->size;
      kh_x_as2_page_free(a, g);
   }
}

void
kh_as2_idle(struct kh_queue *q, uint64_t commit_no)
{
   struct kh_as2_ctx *a = as2_ctx(q->ctx);
   if (a && a->q[q->index].pages && commit_no - a->q[q->index].used > AS2_IDLE) {
      as2_trim(q);
      a->q[q->index].used = commit_no;
   }
}

/* Waits for a commit before the one being encoded; false when the context
 * was refused or closes meanwhile. */
static bool
as2_wait(struct kh_queue *q, uint64_t commit_no)
{
   struct kh_ctx *c = q->ctx;
   if (q->coalesce.commit_count > 0)
      kh_coalesce_flush(q, KH_FLUSH_AHEAD); /* it may be among them */
   bool ok = true;
   pthread_mutex_lock(&c->compl_lock);
   q->done_waiting = true;
   while (as2_done(q) < commit_no) {
      if (atomic_load(&c->refused) || atomic_load(&q->stop)) {
         ok = false;
         break;
      }
      struct timespec ts;
      clock_gettime(CLOCK_REALTIME, &ts);
      ts.tv_nsec += 20000000; /* 20 ms, as at KH_AHEAD */
      if (ts.tv_nsec >= 1000000000) {
         ts.tv_sec += 1;
         ts.tv_nsec -= 1000000000;
      }
      pthread_cond_timedwait(&q->done_cond, &c->compl_lock, &ts);
   }
   q->done_waiting = false;
   pthread_mutex_unlock(&c->compl_lock);
   return ok;
}

/* Memory for this commit, at least bytes. With *again the commit may get a
 * page it used before, when it alone holds all a queue may have: then the
 * GPU's work so far must be waited for, on the GPU. A page the CPU writes
 * (again NULL) is never one the GPU still reads. */
static struct kh_as2_page *
as2_page(struct kh_stream *s, uint64_t bytes, bool *again, uint32_t *err)
{
   struct kh_queue *q = s->q;
   struct kh_as2_ctx *a = as2_ctx(s->c);
   struct kh_as2_queue *aq = &a->q[q->index];
   uint64_t size = (bytes + bytes / 4 + 0xffffu) & ~0xffffull;
   if (again)
      *again = false;
   aq->used = s->commit_no;
   for (;;) {
      struct kh_as2_page *best = NULL, *mine = NULL, *first = NULL;
      for (struct kh_as2_page *p = aq->pages; p; p = p->next) {
         if (atomic_load(&p->table))
            continue;
         if (p->last <= as2_done(q)) {
            /* not a large page for little: the next one may need it */
            if (p->size >= bytes && p->size / 8 <= size && (!best || p->size < best->size))
               best = p;
         } else if (p->last == s->commit_no) {
            if (!p->bits && (!mine || p->size > mine->size))
               mine = p;
         } else if (!first || p->last < first->last) {
            first = p;
         }
      }
      if (best) {
         best->last = s->commit_no;
         best->bits = false;
         return best;
      }
      if (aq->bytes + size > AS2_WAITING)
         as2_trim(q);
      if (aq->bytes + size > AS2_WAITING && first) {
         if (!as2_wait(q, first->last)) {
            *err = KOSM_ERR_STREAM;
            return NULL;
         }
         continue;
      }
      if (aq->bytes + size > AS2_WAITING && again && mine) {
         if (mine->size >= bytes) {
            *again = true;
            return mine;
         }
         /* one more, so large that there are few of them */
         const uint64_t most = (AS2_INSTANCE * KOSM_AS2_INSTANCES_MOST + 0xffffu) & ~0xffffull;
         size = size > 2 * mine->size ? size : 2 * mine->size;
         size = size < most ? size : most;
      }
      struct kh_as2_page *p = kh_x_as2_page_new(a, q, size);
      if (!p) {
         *err = KOSM_ERR_NO_MEMORY;
         return NULL;
      }
      p->last = s->commit_no;
      p->next = aq->pages;
      aq->pages = p;
      aq->bytes += size;
      return p;
   }
}

/* Room for one more child bitmap, whatever the table. */
static uint32_t
as2_bits_room(struct kh_stream *s)
{
   struct kh_as2_bits *b = &as2_ctx(s->c)->q[s->q->index].bits;
   if (b->commit_no != s->commit_no)
      *b = (struct kh_as2_bits){.commit_no = s->commit_no};
   if (b->page && b->page->size - b->used >= AS2_BITS)
      return KOSM_ERR_NONE;
   uint32_t err = KOSM_ERR_NONE;
   struct kh_as2_page *p = as2_page(s, AS2_BITS, NULL, &err);
   if (!p)
      return err;
   p->bits = true;
   b->page = p;
   b->used = 0;
   return KOSM_ERR_NONE;
}

/* The record of a build against t, its bitmap in the room there is, for the
 * commit's completion: n, or the one the commit's builds share by now.
 * Its children are the caller's to give to the structure. as2->lock held. */
static struct kh_as2_taken *
as2_taken_in(struct kh_stream *s, const struct kh_as2_table *t, struct kh_as2_taken *n, uint64_t *bits)
{
   struct kh_queue *q = s->q;
   struct kh_as2_bits *b = &as2_ctx(s->c)->q[q->index].bits;
   if (b->shared) {
      as2_taken_drop(n);
      n = b->shared;
      as2_set_ref(n->children);
   } else {
      const bool shared = b->total >= KH_AS2_BITS_MOST;
      const uint32_t bytes = shared ? AS2_BITS : ((t->slots + 31) / 32 * 4 + 15) & ~15u;
      n->bits = (_Atomic uint32_t *)(b->page->ptr + b->used);
      memset((void *)n->bits, 0, bytes);
      n->commit_no = s->commit_no;
      n->table = t->set;
      if (shared)
         b->shared = n;                /* and stays the last in its page */
      else
         b->used += bytes;
      b->total += bytes;
      pthread_mutex_lock(&s->c->compl_lock);
      if (!q->taken_tail)
         q->taken_tail = &q->taken;
      *q->taken_tail = n;
      q->taken_tail = &n->next;
      pthread_mutex_unlock(&s->c->compl_lock);
   }
   /* a commit has one table, which may have grown */
   n->count = t->set->count;
   n->slots = t->slots;
   *bits = b->page->gpu + (uint64_t)((uint8_t *)n->bits - b->page->ptr);
   return n;
}

/* The queue's table with every live structure in it, as2->lock held when it
 * returns 0. */
static uint32_t
as2_table(struct kh_stream *s, struct kh_as2_table **out)
{
   struct kh_as2_ctx *a = as2_ctx(s->c);
   struct kh_as2_table *t = &a->q[s->q->index].table;
   struct kh_as2_page *page = NULL;
   uint32_t err = KOSM_ERR_NONE;
   for (;;) {
      pthread_mutex_lock(&a->lock);
      /* As as2_commit() has it, unless this is the commit during which the
       * first CREATE_AS2 was read: then there was nothing to mark when it
       * began. Unmarked, a DESTROY would end the table under the commit's
       * records, which count the members of the one set they name. */
      a->q[s->q->index].encoding = true;
      uint32_t slots = t->slots;
      struct kh_obj *from = NULL;      /* the first that is not in it */
      for (struct kh_obj *o = a->live_last; o && o->as2->live_no > t->live_no; o = o->as2->live_prev) {
         slots = o->as2->slot >= slots ? o->as2->slot + 1 : slots;
         from = o;
      }
      const uint64_t bytes = (uint64_t)(slots ? slots : 1) * 16;
      if (t->page && bytes <= t->page->size) {
         page = t->page;
      } else if (page && bytes <= page->size) {
         /* a new one, or the same in more room; its set stays */
         if (!t->set) {
            t->set = calloc(1, sizeof(*t->set));
            if (!t->set) {
               pthread_mutex_unlock(&a->lock);
               return KOSM_ERR_NO_MEMORY;
            }
            atomic_init(&t->set->refs, 1);
         }
         memset(page->ptr, 0, page->size);
         if (t->page) {
            memcpy(page->ptr, t->page->ptr, (size_t)t->slots * 16);
            atomic_store(&t->page->table, false);
         }
         t->page = page;
         atomic_store(&page->table, true);
      } else {
         pthread_mutex_unlock(&a->lock);
         page = as2_page(s, bytes, NULL, &err);
         if (!page)
            return err;
         continue;
      }
      for (struct kh_obj *o = from; o; o = o->as2->live_next) {
         if (!as2_set_add(t->set, o)) {
            pthread_mutex_unlock(&a->lock);
            return KOSM_ERR_NO_MEMORY;
         }
         /* A build in flight may read here: the ID first. A slot is free
          * only when no set has its structure, so this one was empty. */
         _Atomic uint64_t *e = (_Atomic uint64_t *)page->ptr + o->as2->slot * 2;
         atomic_store_explicit(&e[1], o->gpu_resource_id, memory_order_relaxed);
         atomic_store_explicit(&e[0], o->as2->token, memory_order_release);
         if (o->as2->slot + 1 > t->slots)
            t->slots = o->as2->slot + 1;
         t->live_no = o->as2->live_no;
      }
      if (slots > t->slots)
         t->slots = slots;
      page->last = s->commit_no;
      *out = t;
      return KOSM_ERR_NONE;
   }
}

/* ------------------------------------------------------------------------
 * Stream records
 * ------------------------------------------------------------------------ */

/* Where a record of ours may stand; its context's as2 in *a. */
static uint32_t
as2_stands(struct kh_stream *s, struct kh_as2_ctx **a)
{
   if (!(s->c->host->dp->caps.features2 & KOSM_FEATURE2_RT_V2))
      return KOSM_ERR_OP;
   if (s->enc_kind != 2 || !s->q || !s->batch || !s->batch->as) {
      snprintf(s->why, sizeof(s->why), s->enc_kind != 2 ? "no compute encoder"
                                                        : "a COMMIT without KOSM_COMMIT_AS");
      return KOSM_ERR_STREAM;
   }
   *a = as2_ctx(s->c);
   return KOSM_ERR_NONE;
}

static struct kh_obj *
as2_get(struct kh_ctx *c, uint32_t id)
{
   struct kh_obj *o = kh_obj_get(c, id, KH_AS2);
   return o && o->as2 ? o : NULL;     /* not an empty one */
}

/* New contents for o, encoded: children is a reference to keep, g has what the
 * build itself needs until it is done. What was there goes with that when no
 * commit uses it. as2->lock held. */
static void
as2_becomes(struct kh_ctx *c, struct kh_obj *o, uint32_t role, const struct kh_as2_shape *shape,
            struct kh_as2_set *children, struct kh_grave *g)
{
   struct kh_as2 *as = o->as2;
   g->as2->set = as->children;
   g->as2->size = as->size;
   as->children = children;
   as->size.page = NULL;
   as->shape = *shape;
   as->role = role;
   as->built = true;
   as2_live(as2_ctx(c), o);
   as2_bury(c, g);
}

static bool
as2_role_ok(const struct kh_obj *o, uint32_t role)
{
   return o->as2->role == KOSM_AS2_GENERIC || o->as2->role == role;
}

/* Under the lock: whether the structures are what the build says. */
static uint32_t
as2_build_check(struct kh_stream *s, const struct kh_obj *dst, const struct kh_obj *src, uint32_t type,
                const struct kh_as2_shape *shape, uint64_t size)
{
   if (!as2_role_ok(dst, type) || (src && (!src->as2->built || src->as2->role != type)))
      return KOSM_ERR_ID;
   const char *why = NULL;
   if (!src) {
      if (dst->size < size)
         why = "the structure's size";
   } else if (!(src->as2->shape.flags & KOSM_AS2_ALLOW_UPDATE)) {
      why = "no ALLOW_UPDATE";
   } else if (memcmp(&src->as2->shape, shape, sizeof(*shape))) {
      why = "not the shape of the last build";
   } else if (dst->size < src->size) {
      why = "the structure's size below its source's";
   }
   if (!why)
      return KOSM_ERR_NONE;
   snprintf(s->why, sizeof(s->why), "%s", why);
   return KOSM_ERR_RANGE;
}

static uint32_t
as2_build(struct kh_stream *s, const struct kosm_s_build_as2 *r, uint32_t arg)
{
   struct kh_ctx *c = s->c;
   struct kosm_host *h = c->host;
   struct kh_as2_ctx *a;
   uint32_t err = as2_stands(s, &a);
   if (err)
      return err;
   const bool update = arg == KOSM_AS2_UPDATE, top = r->type == KOSM_AS2_TOP;
   const uint64_t instances = kosm_u64_get(r->instances);
   const uint64_t scratch = kosm_u64_get(r->scratch), scratch_bytes = kosm_u64_get(r->scratch_bytes);
   if (arg > KOSM_AS2_UPDATE || r->pad.lo || r->pad.hi || (!update && r->src) || (!top && instances))
      return KOSM_ERR_OP;
   err = as2_shape_check(&h->rt, r->type, r->flags, r->count, r->geometries);
   if (err)
      return err;
   struct kh_obj *dst = as2_get(c, r->dst), *src = update ? as2_get(c, r->src) : NULL;
   if (!dst || (update && !src))
      return KOSM_ERR_ID;
   /* an empty structure and a top one are a geometry's worth of Metal's memory */
   const uint32_t geometries = top || !r->count ? 1 : r->count;
   if (geometries > KOSM_AS2_COMMIT_GEOMETRIES_MOST - s->batch->geometries)
      return KOSM_ERR_LIMIT;
   s->batch->geometries += geometries;

   struct kosm_as_geometry *g = NULL;
   if (!top)
      err = as2_geometries_copy(c, r->geometries, r->count, &g);
   if (!err && g)
      err = as2_geometries_check(&h->rt, g, r->count, false, s->why, sizeof(s->why));
   if (!err && g)
      err = as2_geometries_ranges(s, g, r->count);
   if (!err && top && r->count)
      err = as2_range(s, instances, AS2_INSTANCE * r->count, 8, NULL);
   if (!err && scratch_bytes)
      err = as2_range(s, scratch, scratch_bytes, h->rt.scratch_align, NULL);
   if (err) {
      free(g);
      return err;
   }

   void *pool = kh_x_pool_push();
   const struct kh_as2_shape shape = as2_shape(r->flags, r->count, g);
   void *d = kh_x_as2_descriptor(r->type, r->flags, r->count, g, 0);
   uint64_t sizes[3];
   struct kh_grave *grave = NULL;
   struct kh_as2_taken *taken = NULL;
   struct kh_as2_page *out = NULL;
   bool again = false;
   if (!kh_x_as2_sizes(h->device, d, sizes) || sizes[0] > h->rt.max_as_bytes ||
       scratch_bytes < sizes[update ? 2 : 1]) {
      snprintf(s->why, sizeof(s->why), "scratch of %llu bytes", (unsigned long long)scratch_bytes);
      err = KOSM_ERR_RANGE;
   } else if (g && as2_scratch_meets(g, r->count, scratch, sizes[update ? 2 : 1])) {
      snprintf(s->why, sizeof(s->why), "scratch over a geometry's input");
      err = KOSM_ERR_RANGE;
   } else if (!(grave = as2_grave_new()) || (top && r->count && !(taken = as2_taken_new()))) {
      err = KOSM_ERR_NO_MEMORY;
   }
   free(g);
   struct kh_as2_table *t = NULL;
   if (!err && LENS(s))
      lens_work(s, top && r->count);  /* the check is a dispatch of the helper's */
   if (!err && !kh_x_as2_attach(a, s->q))
      err = KOSM_ERR_NO_MEMORY;
   if (!err && top) {
      out = as2_page(s, AS2_INSTANCE * (r->count ? r->count : 1), &again, &err);
      if (out && taken)
         err = as2_bits_room(s);
      if (!err)
         err = as2_table(s, &t);
      if (!err)
         d = kh_x_as2_descriptor(r->type, r->flags, r->count, NULL, out->gpu);
   }
   if (err) {
      as2_grave_drop(grave);
      as2_taken_drop(taken);
      kh_x_pool_drain(&pool);
      return err;
   }
   if (!t)
      pthread_mutex_lock(&a->lock);
   err = as2_build_check(s, dst, src, r->type, &shape, sizes[0]);
   grave->as2->queue = s->q->index;
   grave->as2->commit_no = s->commit_no;
   struct kh_as2_cell *check = &grave->as2->check;
   if (!err && top && !kh_x_as2_cell_new(h, a, check))
      err = KOSM_ERR_NO_MEMORY;
   if (err) {
      pthread_mutex_unlock(&a->lock);
      as2_grave_drop(grave);
      as2_taken_drop(taken);
      kh_x_pool_drain(&pool);
      return err;
   }
   if (top) {
      struct kh_as2_queue *aq = &a->q[s->q->index];
      const uint64_t empty = kh_x_as_id(a->empty);
      *(struct kh_as2_check *)kh_x_as2_cell_ptr(check) = (struct kh_as2_check){
         .count = r->count, .slots = t->slots, .empty = {(uint32_t)empty, (uint32_t)(empty >> 32)}};
      if (r->count) {
         uint64_t bits;
         taken = as2_taken_in(s, t, taken, &bits);
         grave->as2->table = as2_set_ref(t->set);
         kh_x_as2_check(aq, s->enc, check, r->count, instances, out->gpu, t->page->gpu, bits, again,
                        s->compute_table);
      }
      s->compute_pipeline = NULL; /* whatever the count */
      s->compute_pipeline_set = false;
   }
   kh_x_as2_build(s->enc, d, dst->mtl, src ? src->mtl : NULL, scratch_bytes ? scratch : 0, scratch_bytes);
   as2_becomes(c, dst, r->type, &shape, taken ? taken->children : NULL, grave);
   pthread_mutex_unlock(&a->lock);
   kh_x_pool_drain(&pool);
   return KOSM_ERR_NONE;
}

/* What a structure's present contents take compacted, as the GPU told the
 * helper's own word, or 0: not known. Never more than it has. */
static uint64_t
as2_compacted(const struct kh_obj *o)
{
   if (!o->as2->size.page)
      return 0;
   const uint64_t v = atomic_load_explicit((_Atomic uint64_t *)kh_x_as2_cell_ptr(&o->as2->size),
                                           memory_order_acquire);
   return v <= o->size ? v : 0;
}

static uint32_t
as2_copy(struct kh_stream *s, const struct kosm_s_copy_as *r, uint32_t arg)
{
   struct kh_ctx *c = s->c;
   struct kh_as2_ctx *a;
   uint32_t err = as2_stands(s, &a);
   if (err)
      return err;
   const bool compact = arg == KOSM_AS2_COMPACT;
   if (arg > KOSM_AS2_COMPACT)
      return KOSM_ERR_OP;
   struct kh_obj *src = as2_get(c, r->src), *dst = as2_get(c, r->dst);
   if (!src || !dst)
      return KOSM_ERR_ID;
   if (src == dst)
      return KOSM_ERR_RANGE;
   struct kh_grave *grave = as2_grave_new();
   if (!grave)
      return KOSM_ERR_NO_MEMORY;
   if (LENS(s))
      lens_work(s, false);
   pthread_mutex_lock(&a->lock);
   if (!src->as2->built || !as2_role_ok(dst, src->as2->role)) {
      err = KOSM_ERR_ID;
   } else if (compact && !(src->as2->shape.flags & KOSM_AS2_ALLOW_COMPACTION)) {
      snprintf(s->why, sizeof(s->why), "no ALLOW_COMPACTION");
      err = KOSM_ERR_RANGE;
   } else if (dst->size < src->size) {
      /* nothing of Metal's looks at the size: the GPU would write past it */
      const uint64_t bytes = compact ? as2_compacted(src) : 0;
      if (!bytes || dst->size < bytes) {
         snprintf(s->why, sizeof(s->why), "%llu bytes for %llu, %llu compacted",
                  (unsigned long long)dst->size, (unsigned long long)src->size,
                  (unsigned long long)bytes);
         err = KOSM_ERR_RANGE;
      }
   }
   if (!err) {
      kh_x_as2_copy(s->enc, src->mtl, dst->mtl, compact);
      /* children that a build in flight has yet to take, too: it is one set */
      as2_becomes(c, dst, src->as2->role, &src->as2->shape, as2_set_ref(src->as2->children), grave);
   }
   pthread_mutex_unlock(&a->lock);
   if (err)
      as2_grave_drop(grave);
   return err;
}

static uint32_t
as2_write_size(struct kh_stream *s, const struct kosm_s_write_as_size *r, uint32_t arg)
{
   struct kh_ctx *c = s->c;
   struct kh_as2_ctx *a;
   uint32_t err = as2_stands(s, &a);
   if (err)
      return err;
   if (arg)
      return KOSM_ERR_OP;
   struct kh_obj *o = as2_get(c, r->id);
   if (!o)
      return KOSM_ERR_ID;
   const uint64_t at = kosm_u64_get(r->dst);
   void *buffer;
   err = as2_range(s, at, 8, 8, &buffer);
   if (err)
      return err;
   if (!kh_x_as2_attach(a, s->q))
      return KOSM_ERR_NO_MEMORY;
   if (LENS(s))
      lens_work(s, false);
   pthread_mutex_lock(&a->lock);
   if (!o->as2->built)
      err = KOSM_ERR_ID;
   else if (!(o->as2->shape.flags & KOSM_AS2_ALLOW_COMPACTION))
      err = KOSM_ERR_RANGE;
   else if (!o->as2->size.page && !kh_x_as2_cell_new(c->host, a, &o->as2->size))
      err = KOSM_ERR_NO_MEMORY;
   if (!err)
      kh_x_as2_size(s->enc, o->mtl, &o->as2->size, buffer, at - mtl_buffer_get_gpu_address(buffer));
   pthread_mutex_unlock(&a->lock);
   return err;
}
