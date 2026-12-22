/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Many indirect draws in two records (KOSM_FEATURE_MULTI_DRAW, PROTOCOL.md).
 * Part of kosm_host_extra.m.
 *
 * S_MULTI_PREPARE encodes two kernels: one reads the count and writes the
 * ranges to execute, the other builds that many commands in an indirect
 * command buffer (ICB). S_MULTI_DRAW executes the ranges, one call for each
 * 16384 commands there can be.
 *
 * Metal takes about 700 bytes a command, and a guest gives only the most
 * commands there can be, so the ICBs of a queue (slabs) are used again and
 * again. They are handed out in blocks of 256 commands. A block is free once
 * its draw is encoded or its slot prepared again; what is written into it then
 * waits behind a barrier for the queue's work so far. A prepare gets one run of
 * blocks, or several pieces when no run is long enough and the slabs hold as
 * much as they may: so whatever the guest may have waiting (2^20 commands in
 * 1024 slots) fits, in any split.
 *
 * Metal takes no indirect command buffer with some pipelines. So the second
 * kernel also copies the arguments, those past the count as zeros, and such a
 * pipeline's S_MULTI_DRAW is one indirect draw after another from the copy, as
 * many as there can be.
 *
 * The guest writes the arguments and the count at any time. What the kernels
 * check they have read once; ranges and commands are in memory of ours.
 */

#define MULTI_CHUNK       16384u      /* commands to one execute call */
#define MULTI_BLOCK       256u        /* commands */
#define MULTI_SLAB        16384u      /* a slab's commands are a multiple of it */
/* commands of all slabs: a block more for each slot, for what its last one
 * leaves over, and a slab, since they grow by whole ones; and room to spare,
 * so that prepares are seldom cut */
#define MULTI_MOST        (KOSM_MULTI_COMMIT_MOST + KOSM_MULTI_COMMIT_MOST / 2)
#define MULTI_SLABS       (MULTI_MOST / MULTI_SLAB)
#define MULTI_PARAMS      256u        /* pieces to a page of parameters */
#define MULTI_IDLE        1024u       /* commits after which unused slabs go */
#define MULTI_PLAN        32u         /* bytes of a plan for each block */
#define MULTI_PLAN_HEAD   16u         /* bytes: the commands to draw, 12 unused */
#define MULTI_ARGS        20u         /* bytes of a command's copied arguments */
KOSM_STATIC_ASSERT(KOSM_MULTI_COUNT_MOST % MULTI_CHUNK == 0, "multi draw chunks");
KOSM_STATIC_ASSERT(MULTI_MOST % MULTI_SLAB == 0 && MULTI_SLAB % MULTI_BLOCK == 0 &&
                   MULTI_MOST >= KOSM_MULTI_COMMIT_MOST + KOSM_MULTI_SLOTS * MULTI_BLOCK + MULTI_SLAB,
                   "multi draw slabs hold what a commit may have waiting");
/* a plan has two words for each chunk a piece begins */
KOSM_STATIC_ASSERT(MULTI_PLAN >= MULTI_PLAN_HEAD + 8 && MULTI_CHUNK / MULTI_BLOCK * MULTI_PLAN >= 8,
                   "multi draw plans");

/* as in the kernels' source below */
struct multi_params {
   uint32_t base, max, first, has_count;
   uint32_t stride, primitive, indexed, index32;
   uint32_t index_limit, pad;
   MTLResourceID icb;                 /* at byte 40, an argument buffer of its own */
   uint8_t rest[208];
};
KOSM_STATIC_ASSERT(sizeof(struct multi_params) == 256, "multi params");
KOSM_STATIC_ASSERT(offsetof(struct multi_params, icb) == 40, "multi params icb");

/* Of a piece, its first block has count and the next piece. */
struct multi_block {
   uint64_t last;                     /* the last commit that used it */
   struct multi_slab *next;
   uint32_t next_at, count;
   bool waiting;                      /* of a slot of commit last, not drawn yet */
};

struct multi_slab {
   id<MTLIndirectCommandBuffer> icb;
   id<MTLBuffer> plans, args;
   uint64_t last;                     /* the last commit that used it */
   uint32_t blocks;
   struct multi_block block[];
};

struct multi_page {
   id<MTLBuffer> buffer;
   uint32_t used;
   uint64_t last;
   struct multi_page *next;
};

struct multi_slot {
   uint64_t commit_no;                /* the commit it was prepared in */
   struct multi_slab *slab;           /* the first piece; NULL: no memory, its draw is left out */
   uint32_t at, count;
   uint32_t flags;
   uint64_t index, index_bytes;
   bool ready;
};

struct kh_multi {
   id<MTLResidencySet> set;
   id<MTL4ArgumentTable> table, empty;
   struct multi_slab *slabs[MULTI_SLABS];
   uint32_t slab_count;
   uint32_t commands;                 /* of all slabs */
   struct multi_page *pages;          /* the first is being filled */
   uint64_t commit_no;                /* the last commit with a prepare */
   uint32_t waiting;                  /* commands prepared in it, not drawn yet */
   bool complained;
   struct multi_slot slots[KOSM_MULTI_SLOTS];
};

/* 16384 in it is MULTI_CHUNK */
static NSString *const multi_source = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct params { uint base, max, first, has_count, stride, primitive, indexed, index32, index_limit, pad; };\n"
"struct commands { command_buffer icb [[id(0)]]; };\n"
"kernel void multi_plan(constant params &p [[buffer(0)]], device const volatile uint *count [[buffer(3)]],\n"
"                       device uint *plan [[buffer(4)]]) {\n"
"  uint n = p.max;\n"
"  if (p.has_count) { const uint c = *count; n = c > p.first ? min(c - p.first, p.max) : 0; }\n"
"  plan[0] = n;\n"
"  for (uint s = 0, k = 4; s < p.max; s += 16384, k += 2) {\n"
"    plan[k] = p.base + s;\n"
"    plan[k + 1] = n > s ? min(n - s, 16384u) : 0;\n"
"  }\n"
"}\n"
"kernel void multi_fill(constant params &p [[buffer(0)]], constant commands &out [[buffer(1)]],\n"
"                       device const volatile uint *args [[buffer(2)]], device uint *copies [[buffer(3)]],\n"
"                       device const uint *plan [[buffer(4)]], device const uchar *indices [[buffer(5)]],\n"
"                       uint i [[thread_position_in_grid]]) {\n"
"  device uint *copy = copies + ulong(p.base + i) * 5;\n"
"  if (i >= plan[0]) { for (uint k = 0; k < 5; k++) copy[k] = 0; return; }\n"
"  device const volatile uint *a = args + ulong(i) * p.stride;\n"
"  uint n = a[0]; const uint instances = a[1], start = a[2], w3 = a[3], w4 = p.indexed ? a[4] : 0;\n"
"  if (p.indexed) n = start < p.index_limit ? min(n, p.index_limit - start) : 0;\n"
"  const bool none = !n || !instances;\n"
"  copy[0] = none ? 0 : n; copy[1] = none ? 0 : instances; copy[2] = start; copy[3] = w3; copy[4] = w4;\n"
"  render_command c(out.icb, p.base + i);\n"
"  const primitive_type prim = primitive_type(p.primitive);\n"
"  if (none)\n"
"    c.reset();\n"
"  else if (!p.indexed)\n"
"    c.draw_primitives(prim, start, n, instances, w3);\n"
"  else if (p.index32)\n"
"    c.draw_indexed_primitives(prim, n, (device const uint *)indices + start, instances, int(w3), w4);\n"
"  else\n"
"    c.draw_indexed_primitives(prim, n, (device const ushort *)indices + start, instances, int(w3), w4);\n"
"}\n";
KOSM_STATIC_ASSERT(MULTI_CHUNK == 16384u, "the kernels' chunk");

/* One pair for the process: it has one device. */
static id<MTLComputePipelineState> multi_plan_kernel, multi_fill_kernel;

static bool
multi_kernels(id<MTLDevice> dev)
{
   static dispatch_once_t once;
   dispatch_once(&once, ^{
      @autoreleasepool {
         NSError *err = nil;
         id<MTLLibrary> lib = [[dev newLibraryWithSource:multi_source options:nil error:&err] autorelease];
         id<MTLFunction> plan = [[lib newFunctionWithName:@"multi_plan"] autorelease];
         id<MTLFunction> fill = [[lib newFunctionWithName:@"multi_fill"] autorelease];
         if (plan && fill) {
            multi_plan_kernel = [dev newComputePipelineStateWithFunction:plan error:&err];
            multi_fill_kernel = [dev newComputePipelineStateWithFunction:fill error:&err];
         }
         if (!multi_plan_kernel || !multi_fill_kernel)
            NSLog(@"kosm_host: no kernels for multi draws: %@", err.localizedDescription);
      }
   });
   return multi_plan_kernel && multi_fill_kernel;
}

/* GUESTHOUSE_KOSM_MULTI_DRAW=0 leaves the feature out. */
bool
kh_x_multi_supported(void *device)
{
   const char *e = getenv("GUESTHOUSE_KOSM_MULTI_DRAW");
   return !(e && !strcmp(e, "0")) && [(id<MTLDevice>)device supportsFamily:MTLGPUFamilyApple7];
}

static struct kh_multi *
multi_get(struct kh_queue *q)
{
   if (q->multi)
      return q->multi;
   id<MTLDevice> dev = q->ctx->host->device;
   if (!q->mtl_queue || !multi_kernels(dev))
      return NULL;
   struct kh_multi *m = calloc(1, sizeof(*m));
   if (!m)
      return NULL;
   MTLResidencySetDescriptor *sd = [[MTLResidencySetDescriptor new] autorelease];
   MTL4ArgumentTableDescriptor *td = [[MTL4ArgumentTableDescriptor new] autorelease];
   td.maxBufferBindCount = 6;
   m->set = [dev newResidencySetWithDescriptor:sd error:NULL];
   m->table = [dev newArgumentTableWithDescriptor:td error:NULL];
   m->empty = [dev newArgumentTableWithDescriptor:td error:NULL];
   if (!m->set || !m->table || !m->empty) {
      [m->set release];
      [m->table release];
      [m->empty release];
      free(m);
      return NULL;
   }
   [(id<MTL4CommandQueue>)q->mtl_queue addResidencySet:m->set];
   q->multi = m;
   return m;
}

static bool
multi_done(struct kh_queue *q, uint64_t commit_no)
{
   return atomic_load_explicit((_Atomic uint64_t *)&q->done_upto, memory_order_acquire) >= commit_no;
}

static void
multi_slab_free(struct kh_multi *m, uint32_t i)
{
   struct multi_slab *b = m->slabs[i];
   [m->set removeAllocation:b->icb];
   [m->set removeAllocation:b->plans];
   [m->set removeAllocation:b->args];
   m->commands -= b->blocks * MULTI_BLOCK;
   m->slabs[i] = m->slabs[--m->slab_count];
   [b->icb release];
   [b->plans release];
   [b->args release];
   free(b);
}

/* Frees the slabs the GPU is done with that the commit being encoded has not
 * used and no commit used for the last idle ones. */
static void
multi_trim(struct kh_queue *q, uint64_t commit_no, uint64_t idle)
{
   struct kh_multi *m = q->multi;
   bool freed = false;
   for (uint32_t i = m->slab_count; i-- > 0;) {
      const struct multi_slab *b = m->slabs[i];
      if (b->last < commit_no && commit_no - b->last > idle && multi_done(q, b->last)) {
         multi_slab_free(m, i);
         freed = true;
      }
   }
   if (freed)
      [m->set commit];
}

void
kh_multi_idle(struct kh_queue *q, uint64_t commit_no)
{
   if (q->multi->slab_count && commit_no - q->multi->commit_no > MULTI_IDLE)
      multi_trim(q, commit_no, MULTI_IDLE);
}

/* A new slab for commands, NULL when there is no memory or the slabs would
 * hold more than they may. */
static struct multi_slab *
multi_slab_new(struct kh_queue *q, uint32_t commands)
{
   struct kh_multi *m = q->multi;
   id<MTLDevice> dev = q->ctx->host->device;
   const uint32_t cap = (commands + MULTI_SLAB - 1) / MULTI_SLAB * MULTI_SLAB;
   if (m->commands + cap > MULTI_MOST)
      multi_trim(q, m->commit_no, 0);
   if (m->commands + cap > MULTI_MOST)
      return NULL;
   const uint32_t blocks = cap / MULTI_BLOCK;
   struct multi_slab *b = calloc(1, sizeof(*b) + blocks * sizeof(b->block[0]));
   if (!b)
      return NULL;
   MTLIndirectCommandBufferDescriptor *d = [[MTLIndirectCommandBufferDescriptor new] autorelease];
   d.commandTypes = MTLIndirectCommandTypeDraw | MTLIndirectCommandTypeDrawIndexed;
   d.inheritPipelineState = YES;
   d.inheritBuffers = YES;
   d.maxVertexBufferBindCount = 0;
   d.maxFragmentBufferBindCount = 0;
   const MTLResourceOptions options =
      MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;
   b->blocks = blocks;
   b->icb = [dev newIndirectCommandBufferWithDescriptor:d maxCommandCount:cap options:options];
   b->plans = [dev newBufferWithLength:(NSUInteger)blocks * MULTI_PLAN options:options];
   b->args = [dev newBufferWithLength:(NSUInteger)cap * MULTI_ARGS options:options];
   if (!b->icb || !b->plans || !b->args) {
      [b->icb release];
      [b->plans release];
      [b->args release];
      free(b);
      return NULL;
   }
   [m->set addAllocation:b->icb];
   [m->set addAllocation:b->plans];
   [m->set addAllocation:b->args];
   [m->set commit];
   m->slabs[m->slab_count++] = b;
   m->commands += cap;
   return b;
}

/* The next free blocks of a slab in a row, from *at on: how many, at most
 * most, and *at where. Only those last used in commits up to done. */
static uint32_t
multi_run(const struct kh_multi *m, const struct multi_slab *b, uint32_t *at, uint32_t most,
          uint64_t done)
{
   uint32_t n = 0;
   for (uint32_t i = *at; i < b->blocks && n < most; i++) {
      const struct multi_block *k = &b->block[i];
      if (k->last <= done && !(k->waiting && k->last == m->commit_no)) {
         if (!n++)
            *at = i;
      } else if (n) {
         break;
      }
   }
   return n;
}

/* Blocks for a slot: its next piece, behind *tail. *over: the GPU may still
 * use one of them. */
static void
multi_take(struct kh_queue *q, struct multi_slot *s, struct multi_block **tail, struct multi_slab *b,
           uint32_t at, uint32_t blocks, uint32_t count, bool *over)
{
   const uint64_t commit_no = q->multi->commit_no;
   for (uint32_t i = at; i < at + blocks; i++) {
      *over |= b->block[i].last == commit_no || !multi_done(q, b->block[i].last);
      b->block[i] = (struct multi_block){.last = commit_no, .waiting = true};
   }
   b->last = commit_no;
   b->block[at].count = count;
   if (*tail) {
      (*tail)->next = b;
      (*tail)->next_at = at;
   } else {
      s->slab = b;
      s->at = at;
   }
   *tail = &b->block[at];
}

static uint32_t
multi_blocks(uint32_t commands)
{
   return (commands + MULTI_BLOCK - 1) / MULTI_BLOCK;
}

/* The slot's draws are encoded, or never will be: its blocks are free. */
static void
multi_drop(struct multi_slot *s)
{
   struct multi_slab *b = s->slab;
   uint32_t at = s->at;
   while (b) {
      const struct multi_block k = b->block[at];
      for (uint32_t i = 0; i < multi_blocks(k.count); i++)
         b->block[at + i].waiting = false;
      b = k.next;
      at = k.next_at;
   }
   s->slab = NULL;
   s->ready = false;
}

/* Room for the slot's commands: in a run the GPU is done with, in any free
 * one, in a new slab, or in pieces of what is free. */
static bool
multi_room(struct kh_queue *q, struct multi_slot *s, uint32_t commands, bool *over)
{
   struct kh_multi *m = q->multi;
   const uint32_t blocks = multi_blocks(commands);
   const uint64_t idle =
      atomic_load_explicit((_Atomic uint64_t *)&q->done_upto, memory_order_acquire);
   struct multi_block *tail = NULL;
   uint32_t at, n;
   for (uint32_t any = 0; any < 2; any++)
      for (uint32_t i = 0; i < m->slab_count; i++)
         for (at = 0; (n = multi_run(m, m->slabs[i], &at, blocks, any ? UINT64_MAX : idle)); at += n)
            if (n == blocks) {
               multi_take(q, s, &tail, m->slabs[i], at, blocks, commands, over);
               return true;
            }
   struct multi_slab *b = multi_slab_new(q, commands);
   if (b) {
      multi_take(q, s, &tail, b, 0, blocks, commands, over);
      return true;
   }
   /* long runs first */
   for (uint32_t least = 64; least; least /= 8)
      for (uint32_t i = 0; i < m->slab_count; i++)
         for (at = 0; commands && (n = multi_run(m, m->slabs[i], &at, multi_blocks(commands),
                                                 UINT64_MAX)); at += n)
            if (n >= MIN(least, multi_blocks(commands))) {
               const uint32_t count = MIN(commands, n * MULTI_BLOCK);
               multi_take(q, s, &tail, m->slabs[i], at, n, count, over);
               commands -= count;
            }
   if (commands && (b = multi_slab_new(q, commands))) {
      multi_take(q, s, &tail, b, 0, multi_blocks(commands), commands, over);
      commands = 0;
   }
   if (commands)
      multi_drop(s);
   return !commands;
}

/* The parameters are read by the GPU later, so a page is written again only
 * when the last commit that used it is done. */
static struct multi_params *
multi_params_new(struct kh_queue *q, uint64_t *gpu)
{
   struct kh_multi *m = q->multi;
   struct multi_page *g = m->pages;
   if (!g || g->used == MULTI_PARAMS) {
      struct multi_page **p = &m->pages;
      while (*p && !multi_done(q, (*p)->last))
         p = &(*p)->next;
      g = *p;
      if (g) {
         *p = g->next;
      } else {
         g = calloc(1, sizeof(*g));
         if (!g)
            return NULL;
         g->buffer = [(id<MTLDevice>)q->ctx->host->device
            newBufferWithLength:MULTI_PARAMS * sizeof(struct multi_params)
                        options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
         if (!g->buffer) {
            free(g);
            return NULL;
         }
         [m->set addAllocation:g->buffer];
         [m->set commit];
      }
      g->used = 0;
      g->next = m->pages;
      m->pages = g;
   }
   g->last = m->commit_no;
   const uint64_t at = (uint64_t)g->used++ * sizeof(struct multi_params);
   *gpu = g->buffer.gpuAddress + at;
   struct multi_params *out = (struct multi_params *)((uint8_t *)g->buffer.contents + at);
   memset(out, 0, sizeof(*out));
   return out;
}

uint32_t
kh_multi_prepare(struct kh_queue *q, uint64_t commit_no, void *encoder, void *table, uint32_t slot,
                 const struct kosm_s_multi_prepare *r)
{
   @autoreleasepool {
      struct kh_multi *m = multi_get(q);
      if (!m)
         return KOSM_ERR_NO_MEMORY;
      if (m->commit_no != commit_no) {
         m->commit_no = commit_no;
         m->waiting = 0;
      }
      struct multi_slot *s = &m->slots[slot];
      if (s->ready && s->commit_no == commit_no) {
         /* its draws can't be asked for any more */
         m->waiting -= s->count;
         multi_drop(s);
      }
      if (r->max_count > KOSM_MULTI_COMMIT_MOST - m->waiting)
         return KOSM_ERR_LIMIT;
      m->waiting += r->max_count;
      const bool indexed = r->flags & KOSM_MULTI_INDEXED;
      const uint32_t index32 = (r->flags >> 3) & 1;
      const uint64_t index = kosm_u64_get(r->index_address), count = kosm_u64_get(r->count);
      *s = (struct multi_slot){.commit_no = commit_no, .count = r->max_count, .flags = r->flags,
                               .index = index, .index_bytes = kosm_u64_get(r->index_length),
                               .ready = true};
      const uint64_t indices = s->index_bytes >> (1 + index32);
      id<MTL4ComputeCommandEncoder> enc = encoder;
      bool over = false;
      bool room = multi_room(q, s, r->max_count, &over);
      if (room && over) {
         /* the draws of passes so far, and prepares: of this encoder too, when
          * a slot was prepared again */
         [enc barrierAfterQueueStages:MTLStageVertex | MTLStageFragment | MTLStageDispatch
                         beforeStages:MTLStageDispatch
                    visibilityOptions:MTL4VisibilityOptionDevice];
         [enc barrierAfterEncoderStages:MTLStageDispatch
                    beforeEncoderStages:MTLStageDispatch
                      visibilityOptions:MTL4VisibilityOptionDevice];
      }
      uint32_t from = 0;
      const struct multi_slab *b = room ? s->slab : NULL;
      for (uint32_t at = s->at; b;) {
         const struct multi_block *k = &b->block[at];
         uint64_t params = 0;
         struct multi_params *p = multi_params_new(q, &params);
         if (!p) {
            room = false;
            break;
         }
         p->base = at * MULTI_BLOCK;
         p->max = k->count;
         p->first = r->first > UINT32_MAX - from ? UINT32_MAX : r->first + from;
         p->has_count = count != 0;
         p->stride = r->stride / 4;
         p->primitive = r->flags & 7;
         p->indexed = indexed;
         p->index32 = index32;
         p->index_limit = (uint32_t)MIN(indices, UINT32_MAX);
         p->icb = b->icb.gpuResourceID;
         [m->table setAddress:params atIndex:0];
         [m->table setAddress:params + offsetof(struct multi_params, icb) atIndex:1];
         [m->table setAddress:kosm_u64_get(r->args) + (uint64_t)from * r->stride atIndex:2];
         [m->table setAddress:count ? count : params atIndex:3];
         [m->table setAddress:b->plans.gpuAddress + (uint64_t)at * MULTI_PLAN atIndex:4];
         [m->table setAddress:indexed ? index : params atIndex:5];
         [enc setArgumentTable:m->table];
         [enc setComputePipelineState:multi_plan_kernel];
         [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
         [m->table setAddress:b->args.gpuAddress atIndex:3];
         [enc barrierAfterEncoderStages:MTLStageDispatch
                    beforeEncoderStages:MTLStageDispatch
                      visibilityOptions:MTL4VisibilityOptionDevice];
         [enc setComputePipelineState:multi_fill_kernel];
         [enc dispatchThreads:MTLSizeMake(k->count, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
         from += k->count;
         b = k->next;
         at = k->next_at;
      }
      if (!room) {
         multi_drop(s);
         s->ready = true;
         if (!m->complained)
            NSLog(@"kosm_host: no memory for %u indirect draws, left out", r->max_count);
         m->complained = true;
      }
      [enc barrierAfterStages:MTLStageDispatch
            beforeQueueStages:MTLStageVertex
            visibilityOptions:MTL4VisibilityOptionDevice];
      /* none of our addresses for a dispatch of the guest's */
      [enc setArgumentTable:table ? (id<MTL4ArgumentTable>)table : m->empty];
      return KOSM_ERR_NONE;
   }
}

/* The slot's draws, if draw; one by one if not whole. *drawn: false when there
 * are none for lack of memory. */
uint32_t
kh_multi_draw(struct kh_queue *q, uint64_t commit_no, void *encoder, uint32_t slot, bool draw,
              bool whole, bool *drawn)
{
   struct kh_multi *m = q->multi;
   struct multi_slot *s = m ? &m->slots[slot] : NULL;
   if (!s || !s->ready || s->commit_no != commit_no)
      return KOSM_ERR_STREAM;
   m->waiting -= s->count;
   *drawn = s->slab != NULL;
   id<MTL4RenderCommandEncoder> enc = encoder;
   const struct multi_slab *b = draw ? s->slab : NULL;
   for (uint32_t at = s->at; b;) {
      const struct multi_block *k = &b->block[at];
      if (whole) {
         const uint64_t ranges = b->plans.gpuAddress + (uint64_t)at * MULTI_PLAN + MULTI_PLAN_HEAD;
         for (uint32_t i = 0; i * MULTI_CHUNK < k->count; i++)
            [enc executeCommandsInBuffer:b->icb indirectBuffer:ranges + 8 * i];
      } else {
         const uint64_t args = b->args.gpuAddress + (uint64_t)at * MULTI_BLOCK * MULTI_ARGS;
         for (uint32_t i = 0; i < k->count; i++) {
            if (s->flags & KOSM_MULTI_INDEXED)
               [enc drawIndexedPrimitives:(MTLPrimitiveType)(s->flags & 7)
                                indexType:(MTLIndexType)((s->flags >> 3) & 1)
                              indexBuffer:s->index
                        indexBufferLength:s->index_bytes
                           indirectBuffer:args + (uint64_t)i * MULTI_ARGS];
            else
               [enc drawPrimitives:(MTLPrimitiveType)(s->flags & 7)
                    indirectBuffer:args + (uint64_t)i * MULTI_ARGS];
         }
      }
      b = k->next;
      at = k->next_at;
   }
   multi_drop(s);
   return KOSM_ERR_NONE;
}

uint64_t
kh_multi_commands(const struct kh_multi *m)
{
   return m ? m->commands : 0;
}

/* The queue's commits are done or were never given to Metal: at its close, or
 * at the last completion when the close ended at its limit before. The GPU
 * takes commands from this memory, so it never goes back earlier. */
void
kh_multi_release(struct kh_queue *q, void *mtl_queue)
{
   struct kh_multi *m = q->multi;
   if (!m)
      return;
   q->multi = NULL;
   if (mtl_queue)
      [(id<MTL4CommandQueue>)mtl_queue removeResidencySet:m->set];
   while (m->slab_count)
      multi_slab_free(m, m->slab_count - 1);
   while (m->pages) {
      struct multi_page *g = m->pages;
      m->pages = g->next;
      [g->buffer release];
      free(g);
   }
   [m->table release];
   [m->empty release];
   [m->set release];
   free(m);
}
