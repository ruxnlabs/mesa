/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * RT v2 (KOSM_FEATURE2_RT_V2, PROTOCOL.md): the Metal calls. What may reach
 * them is decided in kosm_host_as2_decode.h. Part of kosm_host_extra.m.
 *
 * Nothing here submits or waits, but kh_x_as2_start() once, before there is a
 * guest: builds, copies and the check of instances go into the encoder the
 * guest's record is in.
 */

/* As in the kernel's source below. The table and the cell are written by the
 * CPU; an entry's ID before its token, so an entry whose ID is not there
 * yet is one that is not there. */
static NSString *const as2_source = @
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct check { uint count, slots; uint2 empty; };\n"
"kernel void as2_check(constant check &c [[buffer(0)]], device const volatile uint *in [[buffer(1)]],\n"
"                      device uint *out [[buffer(2)]], device const volatile uint *table [[buffer(3)]],\n"
"                      device atomic_uint *bad [[buffer(4)]], device atomic_uint *taken [[buffer(5)]],\n"
"                      uint i [[thread_position_in_grid]]) {\n"
"  uint w[18];\n"
"  for (uint k = 0; k < 18; k++) w[k] = in[ulong(i) * 18 + k];\n"
"  const uint2 token = uint2(w[16], w[17]);\n"
"  const uint slot = token.x & 0xfffffu;\n"
"  uint2 id = 0;\n"
"  if (slot < c.slots && any(token != 0)) {\n"
"    device const volatile uint *e = table + slot * 4;\n"
"    if (e[0] == token.x && e[1] == token.y) id = uint2(e[2], e[3]);\n"
"  }\n"
"  if ((w[12] & 12u) == 12u) id = 0;\n"
"  if (any(id != 0)) {\n"
"    w[12] &= 15u; w[13] &= 255u;\n"
"    atomic_fetch_or_explicit(&taken[slot >> 5], 1u << (slot & 31u), memory_order_relaxed);\n"
"  } else {\n"
"    if (any(token != 0xffffffffu)) atomic_fetch_add_explicit(bad, 1u, memory_order_relaxed);\n"
"    for (uint k = 0; k < 14; k++) w[k] = 0;\n"
"    w[0] = w[4] = w[8] = 0x3f800000u;\n"
"    id = c.empty;\n"
"  }\n"
"  w[16] = id.x; w[17] = id.y;\n"
"  for (uint k = 0; k < 18; k++) out[ulong(i) * 18 + k] = w[k];\n"
"}\n";
KOSM_STATIC_ASSERT(offsetof(struct kh_as2_check, empty) == 8 &&
                   offsetof(struct kh_as2_check, bad) == 16 &&
                   sizeof(struct kh_as2_check) <= KH_AS2_CELL, "as2 check");
KOSM_STATIC_ASSERT(sizeof(struct kosm_as_instance) == 18 * 4 &&
                   sizeof(MTLIndirectAccelerationStructureInstanceDescriptor) == 72, "as2 instance");

/* One for the process: it has one device. */
static id<MTLComputePipelineState> as2_check_kernel;
/* What a geometry without boxes names: Metal asserts on no address at all. */
static id<MTLBuffer> as2_nothing;

#define AS2_CELLS 1024u                /* to a page */
struct kh_as2_cells {
   struct kh_as2_cells *next;
   id<MTLBuffer> buffer;
   uint64_t taken[AS2_CELLS / 64];
   uint32_t left;
};

static MTLAccelerationStructureUsage
as2_usage(uint32_t flags)
{
   MTLAccelerationStructureUsage u = MTLAccelerationStructureUsageNone;
   if (flags & KOSM_AS2_ALLOW_UPDATE)
      u |= MTLAccelerationStructureUsageRefit;
   if (flags & KOSM_AS2_PREFER_FAST_TRACE)
      u |= MTLAccelerationStructureUsagePreferFastIntersection;
   if (flags & KOSM_AS2_PREFER_FAST_BUILD)
      u |= MTLAccelerationStructureUsagePreferFastBuild;
   if (flags & KOSM_AS2_LOW_MEMORY)
      u |= MTLAccelerationStructureUsageMinimizeMemory;
   return u;
}

/* A query has no addresses, and Metal asserts on a length without one. The
 * sizes are the same with and without the ranges (read off an M6). */
static MTL4BufferRange
as2_at(struct kosm_u64 address, uint64_t bytes)
{
   const uint64_t at = kosm_u64_get(address);
   return (MTL4BufferRange){at, at ? bytes : 0};
}

static MTL4AccelerationStructureGeometryDescriptor *
as2_geometry(const struct kosm_as_geometry *g)
{
   const uint64_t primitives = g->primitives;
   MTL4AccelerationStructureGeometryDescriptor *out;
   if (g->type == KOSM_AS_BOXES) {
      MTL4AccelerationStructureBoundingBoxGeometryDescriptor *d =
         [[MTL4AccelerationStructureBoundingBoxGeometryDescriptor new] autorelease];
      d.boundingBoxCount = primitives;
      d.boundingBoxStride = g->stride;
      d.boundingBoxBuffer = primitives ? as2_at(g->input, primitives * g->stride)
                                       : (MTL4BufferRange){as2_nothing.gpuAddress, as2_nothing.length};
      out = d;
   } else {
      MTL4AccelerationStructureTriangleGeometryDescriptor *d =
         [[MTL4AccelerationStructureTriangleGeometryDescriptor new] autorelease];
      d.triangleCount = primitives;
      d.vertexFormat = (MTLAttributeFormat)g->vertex_format;
      d.vertexStride = g->stride;
      if (primitives) {
         /* in whole strides, which the validation layer wants */
         const uint64_t bytes = kosm_u64_get(g->input_bytes);
         const uint64_t rem = g->stride ? bytes % g->stride : 0;
         const uint64_t pad = rem ? g->stride - rem : 0;
         const uint64_t vlen = bytes <= UINT64_MAX - pad ? bytes + pad : bytes;
         d.vertexBuffer = as2_at(g->input, vlen);
         if (g->index_type != KOSM_AS_INDEX_NONE) {
            const bool wide = g->index_type == KOSM_AS_INDEX_UINT32;
            d.indexType = wide ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16;
            d.indexBuffer = as2_at(g->indices, 3 * primitives * (wide ? 4 : 2));
         }
         if (g->flags & KOSM_AS_GEOMETRY_TRANSFORM) {
            d.transformationMatrixBuffer = as2_at(g->transform, 48);
            d.transformationMatrixLayout = MTLMatrixLayoutRowMajor;
         }
      }
      out = d;
   }
   if (g->data_bytes) {
      out.primitiveDataBuffer = as2_at(g->data, primitives * g->data_stride);
      out.primitiveDataStride = g->data_stride;
      out.primitiveDataElementSize = g->data_bytes;
   }
   out.opaque = (g->flags & KOSM_AS_GEOMETRY_OPAQUE) != 0;
   out.allowDuplicateIntersectionFunctionInvocation = !(g->flags & KOSM_AS_GEOMETRY_NO_DUPLICATE);
   return out;
}

void *
kh_x_as2_descriptor(uint32_t type, uint32_t flags, uint32_t count,
                    const struct kosm_as_geometry *geometries, uint64_t instances)
{
   if (type == KOSM_AS2_TOP) {
      MTL4InstanceAccelerationStructureDescriptor *d =
         [[MTL4InstanceAccelerationStructureDescriptor new] autorelease];
      d.instanceCount = count;
      d.instanceDescriptorType = MTLAccelerationStructureInstanceDescriptorTypeIndirect;
      d.instanceDescriptorStride = sizeof(MTLIndirectAccelerationStructureInstanceDescriptor);
      /* a range that is not empty, whatever the count */
      d.instanceDescriptorBuffer = (MTL4BufferRange){
         instances, (uint64_t)MAX(count, 1u) * sizeof(MTLIndirectAccelerationStructureInstanceDescriptor)};
      d.usage = as2_usage(flags);
      return d;
   }
   /* Metal asserts on no geometry: one without triangles then */
   static const struct kosm_as_geometry none = {
      .type = KOSM_AS_TRIANGLES, .vertex_format = KOSM_AS_FORMAT_RGB32_FLOAT, .stride = 12};
   NSMutableArray *a = [NSMutableArray arrayWithCapacity:MAX(count, 1u)];
   for (uint32_t i = 0; i < count; i++)
      [a addObject:as2_geometry(&geometries[i])];
   if (!count)
      [a addObject:as2_geometry(&none)];
   MTL4PrimitiveAccelerationStructureDescriptor *d =
      [[MTL4PrimitiveAccelerationStructureDescriptor new] autorelease];
   d.geometryDescriptors = a;
   d.usage = as2_usage(flags);
   return d;
}

bool
kh_x_as2_sizes(void *device, void *descriptor, uint64_t sizes[3])
{
   const MTLAccelerationStructureSizes s = [(id<MTLDevice>)device
      accelerationStructureSizesWithDescriptor:(MTL4AccelerationStructureDescriptor *)descriptor];
   sizes[0] = s.accelerationStructureSize;
   sizes[1] = s.buildScratchBufferSize;
   sizes[2] = s.refitScratchBufferSize;
   return sizes[0] != 0;
}

void
kh_x_as2_build(void *encoder, void *descriptor, void *dst, void *refit_from, uint64_t scratch,
               uint64_t scratch_bytes)
{
   id<MTL4ComputeCommandEncoder> enc = encoder;
   MTL4AccelerationStructureDescriptor *d = descriptor;
   const MTL4BufferRange room = {scratch, scratch_bytes};
   if (refit_from)
      [enc refitAccelerationStructure:refit_from descriptor:d destination:dst scratchBuffer:room];
   else
      [enc buildAccelerationStructure:dst descriptor:d scratchBuffer:room];
}

void
kh_x_as2_copy(void *encoder, void *src, void *dst, bool compact)
{
   id<MTL4ComputeCommandEncoder> enc = encoder;
   if (compact)
      [enc copyAndCompactAccelerationStructure:src toAccelerationStructure:dst];
   else
      [enc copyAccelerationStructure:src toAccelerationStructure:dst];
}

uint64_t
kh_x_as_allocated(void *as)
{
   return ((id<MTLAccelerationStructure>)as).allocatedSize;
}

/* The empty structure's one build, on a queue of its own, waited for: long
 * for so little work, but not for ever. Every helper does this at its start, and
 * one whose GPU does not answer goes on without RT v2. */
#define AS2_START_WAIT_S 5
static bool
as2_build_empty(id<MTLDevice> dev, id<MTLAccelerationStructure> as, void *descriptor, uint64_t scratch_bytes)
{
   id<MTL4CommandQueue> queue = [[dev newMTL4CommandQueue] autorelease];
   id<MTL4CommandAllocator> allocator = [[dev newCommandAllocator] autorelease];
   id<MTL4CommandBuffer> cb = [[dev newCommandBuffer] autorelease];
   id<MTLBuffer> scratch = [[dev newBufferWithLength:MAX(scratch_bytes, 256u)
                                             options:MTLResourceStorageModePrivate] autorelease];
   id<MTLResidencySet> set = [[dev newResidencySetWithDescriptor:
      [[MTLResidencySetDescriptor new] autorelease] error:NULL] autorelease];
   MTL4CommitOptions *options = [[MTL4CommitOptions new] autorelease];
   if (!queue || !allocator || !cb || !scratch || !set || !options)
      return false;
   [set addAllocation:as];
   [set addAllocation:scratch];
   [set commit];
   [queue addResidencySet:set];
   [cb beginCommandBufferWithAllocator:allocator];
   id<MTL4ComputeCommandEncoder> enc = [cb computeCommandEncoder];
   kh_x_as2_build(enc, descriptor, as, NULL, scratch.gpuAddress, scratch.length);
   [enc endEncoding];
   [cb endCommandBuffer];
   dispatch_semaphore_t done = dispatch_semaphore_create(0);
   __block bool ok = false;
   [options addFeedbackHandler:^(id<MTL4CommitFeedback> f) {
      ok = f.error == nil;
      dispatch_semaphore_signal(done);
   }];
   [queue commit:&cb count:1 options:options];
   if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, AS2_START_WAIT_S * NSEC_PER_SEC))) {
      /* the GPU may still come to it: what it uses stays */
      for (id o in @[queue, allocator, cb, scratch, set, as])
         [o retain];
      return false;
   }
   dispatch_release(done);
   return ok;
}

/* GUESTHOUSE_KOSM_AS_BUDGET_MB, or half of the working set */
static uint64_t
as2_budget(uint64_t working_set)
{
   const uint64_t least = 64ull << 20;
   const char *e = getenv("GUESTHOUSE_KOSM_AS_BUDGET_MB");
   uint64_t bytes = working_set / 2;
   if (e && *e) {
      const uint64_t mb = strtoull(e, NULL, 10);
      bytes = mb > UINT64_MAX >> 20 ? UINT64_MAX : mb << 20;
      bytes = MAX(bytes, least);
   }
   return MAX(MIN(bytes, working_set), least);
}

void
kh_x_as2_start(struct kosm_host *h)
{
   id<MTLDevice> dev = h->device;
   if (!kh_x_rt_offered(dev))
      return;
   @autoreleasepool {
      static dispatch_once_t once;
      dispatch_once(&once, ^{
         NSError *err = nil;
         id<MTLLibrary> lib = [[dev newLibraryWithSource:as2_source options:nil error:&err] autorelease];
         id<MTLFunction> f = [[lib newFunctionWithName:@"as2_check"] autorelease];
         if (f)
            as2_check_kernel = [dev newComputePipelineStateWithFunction:f error:&err];
         as2_nothing = [dev newBufferWithLength:256 options:MTLResourceStorageModeShared];
         if (!as2_check_kernel)
            NSLog(@"kosm_host: no kernel for acceleration structures: %@", err.localizedDescription);
      });
      void *d = kh_x_as2_descriptor(KOSM_AS2_BOTTOM, 0, 0, NULL, 0);
      uint64_t sizes[3];
      if (!as2_check_kernel || !as2_nothing || !kh_x_as2_sizes(dev, d, sizes))
         return;
      id<MTLAccelerationStructure> empty = [dev newAccelerationStructureWithSize:sizes[0]];
      if (!empty || (!kh_no_gpu && !as2_build_empty(dev, empty, d, sizes[1]))) {
         kh_log(h, KOSM_HOST_LOG_ERROR, "no empty acceleration structure: RT v2 is not offered");
         [empty release];
         return;
      }
      h->as2_empty = empty;
      static const uint8_t formats[] = {
         KOSM_AS_FORMAT_RG8_UNORM, KOSM_AS_FORMAT_RGBA8_UNORM, KOSM_AS_FORMAT_RG8_SNORM,
         KOSM_AS_FORMAT_RGBA8_SNORM, KOSM_AS_FORMAT_RG16_UNORM, KOSM_AS_FORMAT_RGBA16_UNORM,
         KOSM_AS_FORMAT_RG16_SNORM, KOSM_AS_FORMAT_RGBA16_SNORM, KOSM_AS_FORMAT_RG16_FLOAT,
         KOSM_AS_FORMAT_RGBA16_FLOAT, KOSM_AS_FORMAT_RG32_FLOAT, KOSM_AS_FORMAT_RGB32_FLOAT,
         KOSM_AS_FORMAT_RGBA32_FLOAT, KOSM_AS_FORMAT_RGB10A2_UNORM};
      h->rt = (struct kosm_rt_caps){
         .bytes = sizeof(h->rt),
         .max_geometries = KOSM_AS2_GEOMETRIES_MOST,
         .max_instances = KOSM_AS2_INSTANCES_MOST,
         .max_primitives = KOSM_AS2_PRIMITIVES_MOST,
         .max_structures = KOSM_AS2_STRUCTURES_MOST,
         .max_primitive_data = KOSM_AS2_PRIMITIVE_DATA_MOST,
         .scratch_align = KOSM_AS2_SCRATCH_ALIGN,
         .max_as_bytes = dev.maxBufferLength, /* Metal makes none above it */
         .budget_bytes = as2_budget(dev.recommendedMaxWorkingSetSize),
      };
      for (uint32_t i = 0; i < sizeof(formats); i++)
         h->rt.vertex_formats |= 1ull << formats[i];
   }
}

struct kh_as2_ctx *
kh_x_as2_ctx_new(struct kosm_host *h)
{
   struct kh_as2_ctx *a = calloc(1, sizeof(*a));
   if (!a)
      return NULL;
   @autoreleasepool {
      a->residency = [(id<MTLDevice>)h->device
         newResidencySetWithDescriptor:[[MTLResidencySetDescriptor new] autorelease] error:NULL];
   }
   if (!a->residency) {
      free(a);
      return NULL;
   }
   a->empty = [(id)h->as2_empty retain];
   [(id<MTLResidencySet>)a->residency addAllocation:a->empty];
   [(id<MTLResidencySet>)a->residency addAllocation:as2_nothing];
   [(id<MTLResidencySet>)a->residency commit];
   pthread_mutex_init(&a->lock, NULL);
   return a;
}

void
kh_x_as2_ctx_free(struct kh_as2_ctx *a)
{
   while (a->cells) {
      struct kh_as2_cells *p = a->cells;
      a->cells = p->next;
      [p->buffer release];
      free(p);
   }
   for (uint32_t i = 0; i < KOSM_MAX_QUEUES; i++) {
      while (a->q[i].pages) {
         struct kh_as2_page *p = a->q[i].pages;
         a->q[i].pages = p->next;
         [(id)p->buffer release];
         free(p);
      }
      [(id)a->q[i].arguments release];
      [(id)a->q[i].no_arguments release];
   }
   [(id)a->empty release];
   [(id)a->residency release];
   pthread_mutex_destroy(&a->lock);
   free(a);
}

bool
kh_x_as2_attach(struct kh_as2_ctx *a, struct kh_queue *q)
{
   struct kh_as2_queue *aq = &a->q[q->index];
   if (aq->attached)
      return true;
   id<MTLDevice> dev = q->ctx->host->device;
   MTL4ArgumentTableDescriptor *d = [[MTL4ArgumentTableDescriptor new] autorelease];
   d.maxBufferBindCount = 6;
   if (!aq->arguments)
      aq->arguments = [dev newArgumentTableWithDescriptor:d error:NULL];
   if (!aq->no_arguments)
      aq->no_arguments = [dev newArgumentTableWithDescriptor:d error:NULL];
   if (!aq->arguments || !aq->no_arguments || !q->mtl_queue)
      return false;
   [(id<MTL4CommandQueue>)q->mtl_queue addResidencySet:a->residency];
   aq->attached = true;
   return true;
}

void
kh_x_as2_detach(struct kh_as2_ctx *a, struct kh_queue *q)
{
   if (a->q[q->index].attached)
      [(id<MTL4CommandQueue>)q->mtl_queue removeResidencySet:a->residency];
   a->q[q->index].attached = false;
}

bool
kh_x_as2_cell_new(struct kosm_host *h, struct kh_as2_ctx *a, struct kh_as2_cell *cell)
{
   struct kh_as2_cells *p = a->cells;
   while (p && !p->left)
      p = p->next;
   if (!p) {
      p = calloc(1, sizeof(*p));
      if (!p)
         return false;
      p->buffer = [(id<MTLDevice>)h->device
         newBufferWithLength:AS2_CELLS * KH_AS2_CELL
                     options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
      if (!p->buffer) {
         free(p);
         return false;
      }
      p->left = AS2_CELLS;
      p->next = a->cells;
      a->cells = p;
      [(id<MTLResidencySet>)a->residency addAllocation:p->buffer];
      [(id<MTLResidencySet>)a->residency commit];
   }
   uint32_t w = 0;
   while (p->taken[w] == UINT64_MAX)
      w++;
   const uint32_t b = (uint32_t)__builtin_ctzll(~p->taken[w]);
   p->taken[w] |= 1ull << b;
   p->left--;
   *cell = (struct kh_as2_cell){p, w * 64 + b};
   memset(kh_x_as2_cell_ptr(cell), 0, KH_AS2_CELL);
   return true;
}

void
kh_x_as2_cell_free(struct kh_as2_ctx *a, struct kh_as2_cell *cell)
{
   (void)a;
   if (cell->page) {
      cell->page->taken[cell->index / 64] &= ~(1ull << (cell->index % 64));
      cell->page->left++;
   }
   cell->page = NULL;
}

void *
kh_x_as2_cell_ptr(const struct kh_as2_cell *cell)
{
   return (uint8_t *)cell->page->buffer.contents + (size_t)cell->index * KH_AS2_CELL;
}

static uint64_t
as2_cell_gpu(const struct kh_as2_cell *cell)
{
   return cell->page->buffer.gpuAddress + (uint64_t)cell->index * KH_AS2_CELL;
}

struct kh_as2_page *
kh_x_as2_page_new(struct kh_as2_ctx *a, struct kh_queue *q, uint64_t bytes)
{
   struct kh_as2_page *p = calloc(1, sizeof(*p));
   if (!p)
      return NULL;
   id<MTLBuffer> b = [(id<MTLDevice>)q->ctx->host->device
      newBufferWithLength:bytes
                  options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
   if (!b) {
      free(p);
      return NULL;
   }
   p->buffer = b;
   p->ptr = b.contents;
   p->gpu = b.gpuAddress;
   p->size = bytes;
   pthread_mutex_lock(&a->lock);
   [(id<MTLResidencySet>)a->residency addAllocation:b];
   [(id<MTLResidencySet>)a->residency commit];
   pthread_mutex_unlock(&a->lock);
   return p;
}

void
kh_x_as2_page_free(struct kh_as2_ctx *a, struct kh_as2_page *page)
{
   pthread_mutex_lock(&a->lock);
   [(id<MTLResidencySet>)a->residency removeAllocation:page->buffer];
   [(id<MTLResidencySet>)a->residency commit];
   pthread_mutex_unlock(&a->lock);
   [(id)page->buffer release];
   free(page);
}

void
kh_x_as2_check(struct kh_as2_queue *aq, void *encoder, const struct kh_as2_cell *cell, uint32_t count,
               uint64_t instances, uint64_t out, uint64_t table, uint64_t taken, bool again,
               void *guest_arguments)
{
   id<MTL4ComputeCommandEncoder> enc = encoder;
   id<MTL4ArgumentTable> t = aq->arguments;
   if (again) {
      /* earlier builds read out, of this encoder and of those before */
      const MTLStages all = MTLStageAccelerationStructure | MTLStageDispatch;
      [enc barrierAfterQueueStages:all beforeStages:MTLStageDispatch
                 visibilityOptions:MTL4VisibilityOptionDevice];
      [enc barrierAfterEncoderStages:all beforeEncoderStages:MTLStageDispatch
                   visibilityOptions:MTL4VisibilityOptionDevice];
   }
   const uint64_t check = as2_cell_gpu(cell);
   [t setAddress:check atIndex:0];
   [t setAddress:instances atIndex:1];
   [t setAddress:out atIndex:2];
   [t setAddress:table atIndex:3];
   [t setAddress:check + offsetof(struct kh_as2_check, bad) atIndex:4];
   [t setAddress:taken atIndex:5];
   [enc setArgumentTable:t];
   [enc setComputePipelineState:as2_check_kernel];
   [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
   [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageAccelerationStructure
                visibilityOptions:MTL4VisibilityOptionDevice];
   /* none of our addresses for a dispatch of the guest's */
   [enc setArgumentTable:guest_arguments ? guest_arguments : aq->no_arguments];
}

void
kh_x_as2_size(void *encoder, void *as, const struct kh_as2_cell *cell, void *dst, uint64_t dst_offset)
{
   id<MTL4ComputeCommandEncoder> enc = encoder;
   [enc writeCompactedAccelerationStructureSize:as toBuffer:(MTL4BufferRange){as2_cell_gpu(cell), 8}];
   [enc barrierAfterEncoderStages:MTLStageAccelerationStructure beforeEncoderStages:MTLStageBlit
                visibilityOptions:MTL4VisibilityOptionDevice];
   [enc copyFromBuffer:cell->page->buffer sourceOffset:(NSUInteger)cell->index * KH_AS2_CELL
              toBuffer:dst destinationOffset:dst_offset size:8];
}
