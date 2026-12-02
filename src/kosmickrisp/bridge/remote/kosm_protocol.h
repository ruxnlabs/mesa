/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom: KosmicKrisp remote. The wire between a Linux guest's KosmicKrisp
 * (bridge/remote/, the guest side) and the Mac helper that runs the
 * upstream bridge/ *.m files against Metal (bridge/remote/host/, loaded by
 * guesthouse-pvg-host). PROTOCOL.md beside this file is the text; this
 * header is the bytes.
 *
 * Version 1.3: changelog at the top of PROTOCOL.md.
 *
 * The zero rule (1.2): every pad field, every reserved word and every arg
 * bit an op does not define is written as 0; the helper refuses a record
 * with anything else there (KOSM_ERR_OP). Later versions give such bits a
 * meaning only where 0 keeps today's meaning.
 *
 * Rules for this file: plain C11, fixed-width little-endian fields, no
 * pointers, no enums or bools as field types, no bitfields, explicit
 * padding, every structure's size and every field's offset asserted. The
 * same bytes come out of an aarch64 and an x86_64 build (the x86_64 build
 * is the guest driver under FEX's thunk-less path and the checker's).
 *
 * Two kinds of memory carry these structures:
 *  - shared pages (device page, kernel block, context block): naturally
 *    aligned, 64-bit fields at 8-byte offsets, read and written with
 *    atomics where PROTOCOL.md says so;
 *  - records (context ring, kernel ring, command streams): 4-byte aligned
 *    only. A 64-bit value in a record is a struct kosm_u64 (two words) so
 *    that no record needs 8-byte alignment.
 *
 * "Final" records (the vkcube subset) have their layout here and may not
 * change within KOSM_VERSION_MAJOR. "Planned" op numbers are reserved; their
 * forms are in PROTOCOL.md and get a structure here when they are built
 * (a minor version step).
 */

#ifndef KOSM_PROTOCOL_H
#define KOSM_PROTOCOL_H 1

#ifdef __KERNEL__
/* The guest kernel driver (linux-pvg) builds this header unchanged:
 * <linux/types.h> gives uint8_t..uint64_t, int32_t and int64_t, and
 * <linux/stddef.h> offsetof. The float fields are only carried, never
 * computed with, in the kernel. */
#include <linux/stddef.h>
#include <linux/types.h>
#else
#include <stddef.h>
#include <stdint.h>
#endif

#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "kosm: the wire is little-endian and so must be the build"
#endif

#ifdef __cplusplus
#define KOSM_STATIC_ASSERT(c, m) static_assert(c, m)
#else
#define KOSM_STATIC_ASSERT(c, m) _Static_assert(c, m)
#endif

KOSM_STATIC_ASSERT(sizeof(float) == 4, "float is IEEE single");

/* ------------------------------------------------------------------------
 * Constants
 * ------------------------------------------------------------------------ */

/* "KKR1" in ASCII, from the protocol's working name; the wire keeps it. */
#define KOSM_MAGIC         0x31524b4bu
#define KOSM_VERSION_MAJOR 1u
#define KOSM_VERSION_MINOR 3u
#define KOSM_VERSION       ((KOSM_VERSION_MAJOR << 16) | KOSM_VERSION_MINOR)

#define KOSM_HOST_PAGE     16384u /* regions and blocks are aligned to it */
#define KOSM_LINE          128u   /* cache line of the Mac's cores */
#define KOSM_MAX_CONTEXTS  256u   /* processes with a device open, per guest (1.2) */
#define KOSM_MAX_QUEUES    16u    /* queues a context may use (1.2) */
#define KOSM_MAX_COLOR     8u     /* colour attachments */
#define KOSM_MAX_VIEWPORTS 16u
#define KOSM_PIXEL_FORMATS 640u   /* MTLPixelFormat values tabled in caps */
#define KOSM_VALUES_DEFAULT 65536u /* value slots a context (1 MiB) */
#define KOSM_GATE_SLOTS    64u    /* the last event slots of a context: the kernel's gates (§7) */
#define KOSM_MAX_STREAM_CHUNKS 1024u /* chunks a command buffer's stream may chain */
#define KOSM_FENCE_TIMEOUT_NS 30000000000ull /* exported fences: error after it */

/* Object ids: chosen by the guest, per context, 1..KOSM_ID_MAX. 0 is "none".
 * Objects with a value the guest reads back (textures, views, samplers)
 * take ids below the context's values_count (K_CTX_OPEN, KOSM_VALUES_DEFAULT);
 * the low range is "values and stream-named objects": pipelines and
 * depth-stencil states take low ids too, for the 4-byte stream forms, and
 * leave their value slots unused;
 * when none is left the guest fails the create with
 * VK_ERROR_OUT_OF_DEVICE_MEMORY. */
#define KOSM_ID_NONE       0u
#define KOSM_ID_MAX        0x000fffffu

/* Region ids: chosen by the guest kernel, per context, 1..regions_count-1.
 * KOSM_REGION_PRIVATE stands for memory the helper owns alone (optimal
 * textures: no guest pages, no offset). */
#define KOSM_REGION_NONE   0u
#define KOSM_REGION_PRIVATE 0xffffffffu

/* ------------------------------------------------------------------------
 * Scalars in records
 * ------------------------------------------------------------------------ */

struct kosm_u64 {
   uint32_t lo, hi;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_u64) == 8, "kosm_u64");

static inline struct kosm_u64
kosm_u64_make(uint64_t v)
{
   struct kosm_u64 r = {(uint32_t)v, (uint32_t)(v >> 32)};
   return r;
}

static inline uint64_t
kosm_u64_get(struct kosm_u64 v)
{
   return (uint64_t)v.lo | ((uint64_t)v.hi << 32);
}

/* A place in guest-visible memory: region and byte offset in it. Regions are
 * at most 4 GiB - KOSM_HOST_PAGE, so 32 bits of offset are enough. The GPU
 * address of the place is region base + offset (kosm_region_slot). */
struct kosm_ref {
   uint32_t region;
   uint32_t offset;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_ref) == 8, "kosm_ref");

/* ------------------------------------------------------------------------
 * Record header (rings and streams alike)
 *
 *   bits  0..7   op
 *   bits  8..15  length of the record in 4-byte words, header included,
 *                1..255; 0 only for KOSM_OP_PAD meaning "to the ring's end"
 *   bits 16..31  arg: a small operand of the op (PROTOCOL.md, per op)
 * ------------------------------------------------------------------------ */

#define KOSM_HDR(op, words, arg)                                              \
   ((uint32_t)(op) | ((uint32_t)(words) << 8) | ((uint32_t)(arg) << 16))

static inline uint32_t kosm_hdr_op(uint32_t h) { return h & 0xffu; }
static inline uint32_t kosm_hdr_words(uint32_t h) { return (h >> 8) & 0xffu; }
static inline uint32_t kosm_hdr_arg(uint32_t h) { return h >> 16; }

#define KOSM_WORDS(type) ((uint32_t)(sizeof(type) / 4u))

/* ------------------------------------------------------------------------
 * Ops, and the policy for new ones (1.2)
 *
 * 0x00        padding, everywhere
 * 0x01..0x2f  context ring (guest process -> helper)
 * 0x30..0x3f  kernel ring (guest kernel -> helper)
 * 0x40..0x7f  command streams, KosmicKrisp's seam (Vulkan)
 * 0x80..0xbf  API additions (ring or stream records another guest API
 *             needs, e.g. a D3D executor's), given out by minor versions
 * 0xc0..0xfe  reserved, refused
 * 0xff        escape: the record's second word holds a 16-bit extended op
 *             in bits 0..15 (bits 16..31 zero); its length counts that word
 *
 * A stream's dialect is S_BEGIN's arg: 0 is the records of this header;
 * another dialect is a later version's, and the helper refuses one it does
 * not know.
 * ------------------------------------------------------------------------ */

enum kosm_op {
   KOSM_OP_PAD = 0x00,

   /* context ring: objects (final) */
   KOSM_OP_CREATE_TEXTURE = 0x01,
   KOSM_OP_CREATE_VIEW = 0x02,
   KOSM_OP_CREATE_SAMPLER = 0x03,
   KOSM_OP_CREATE_LIBRARY = 0x04,
   KOSM_OP_CREATE_FUNCTION = 0x05,
   KOSM_OP_CREATE_RENDER_PIPELINE = 0x06,
   KOSM_OP_CREATE_COMPUTE_PIPELINE = 0x07,
   KOSM_OP_CREATE_DEPTH_STENCIL = 0x08,
   KOSM_OP_CREATE_ARGUMENT_TABLE = 0x09,
   KOSM_OP_CREATE_SYNC = 0x0a,
   /* context ring: objects (planned) */
   KOSM_OP_CREATE_COUNTER_HEAP = 0x0b,
   /* context ring: lifetime and queues (final) */
   KOSM_OP_DESTROY = 0x10,
   KOSM_OP_COMMIT = 0x11,
   KOSM_OP_QUEUE_SIGNAL = 0x12,
   KOSM_OP_QUEUE_WAIT = 0x13,
   KOSM_OP_EVENT_SET = 0x14,
   KOSM_OP_QUEUE_WAIT_GATE = 0x15, /* kosm_queue_event, event = gate slot */
   /* context ring: planned */
   KOSM_OP_TEXTURE_WRITE = 0x16,
   KOSM_OP_TEXTURE_READ = 0x17,
   KOSM_OP_TIME_SAMPLE = 0x18, /* not needed since 1.1 (clock line) */
   KOSM_OP_CAPTURE = 0x19,
   KOSM_OP_CHUNKS_READY = 0x1a,

   /* kernel ring (final) */
   KOSM_OP_K_CTX_OPEN = 0x30,
   KOSM_OP_K_CTX_CLOSE = 0x31,
   KOSM_OP_K_REGION_NEW = 0x32,
   KOSM_OP_K_REGION_FREE = 0x33,

   /* streams: command buffer level (final) */
   KOSM_OP_S_BEGIN = 0x40,
   KOSM_OP_S_END = 0x41,
   KOSM_OP_S_JUMP = 0x42,
   KOSM_OP_S_RENDER_BEGIN = 0x43,
   KOSM_OP_S_COMPUTE_BEGIN = 0x44,
   KOSM_OP_S_END_ENCODER = 0x45,
   KOSM_OP_S_BARRIER = 0x46,
   /* streams: command buffer level (planned) */
   KOSM_OP_S_FENCE_UPDATE = 0x47,
   KOSM_OP_S_FENCE_WAIT = 0x48,
   KOSM_OP_S_RESOLVE_COUNTERS = 0x49,
   KOSM_OP_S_DEBUG = 0x4a,

   /* streams: argument tables (final) */
   KOSM_OP_S_ADDR = 0x50,
   KOSM_OP_S_ADDR_DELTA = 0x51,
   KOSM_OP_S_RENDER_TABLE = 0x52,
   KOSM_OP_S_COMPUTE_TABLE = 0x53,

   /* streams: render state (final) */
   KOSM_OP_S_RENDER_PIPELINE = 0x58,
   KOSM_OP_S_DEPTH_STENCIL = 0x59,
   KOSM_OP_S_RASTER = 0x5a,
   KOSM_OP_S_STENCIL_REF = 0x5b,
   KOSM_OP_S_DEPTH_BIAS = 0x5c,
   KOSM_OP_S_VIEWPORTS = 0x5d,
   KOSM_OP_S_SCISSORS = 0x5e,
   KOSM_OP_S_AMPLIFICATION = 0x5f,
   KOSM_OP_S_STORE_ACTION = 0x60,
   /* streams: render state (final in 1.3) */
   KOSM_OP_S_DEPTH_BOUNDS = 0x61,
   KOSM_OP_S_VISIBILITY_MODE = 0x62,
   /* streams: render state (planned) */
   KOSM_OP_S_VISIBILITY_BUFFER = 0x63, /* not needed: S_VISIBILITY_MODE names its place (1.3) */
   KOSM_OP_S_RENDER_TIMESTAMP = 0x64,

   /* streams: draws (final) */
   KOSM_OP_S_DRAW = 0x68,
   KOSM_OP_S_DRAW_SHORT = 0x69,
   KOSM_OP_S_DRAW_INDEXED = 0x6a,
   KOSM_OP_S_DRAW_INDEXED_SHORT = 0x6b,
   KOSM_OP_S_INDEX_BASE = 0x6c,
   /* streams: draws (final in 1.3) */
   KOSM_OP_S_DRAW_INDIRECT = 0x6d,
   KOSM_OP_S_DRAW_INDEXED_INDIRECT = 0x6e,

   /* streams: compute and copies (final) */
   KOSM_OP_S_COMPUTE_PIPELINE = 0x70,
   KOSM_OP_S_DISPATCH = 0x71,
   KOSM_OP_S_COPY_BUFFER = 0x72,
   KOSM_OP_S_COPY_BUFFER_TEXTURE = 0x73,
   KOSM_OP_S_COPY_TEXTURE_BUFFER = 0x77, /* final in 1.2: kosm_s_copy_buffer_texture */
   /* streams: compute and copies (final in 1.3) */
   KOSM_OP_S_DISPATCH_INDIRECT = 0x75,
   KOSM_OP_S_DISPATCH_THREADS_INDIRECT = 0x76,
   KOSM_OP_S_COPY_TEXTURE = 0x78,
   /* streams: compute and copies (planned) */
   KOSM_OP_S_THREADGROUP_MEMORY = 0x74,
   KOSM_OP_S_COMPUTE_TIMESTAMP = 0x79,

   /* 0x80..0xbf API additions, 0xc0..0xfe reserved (1.2) */
   KOSM_OP_EXTENDED = 0xff,
};

#define KOSM_OP_API_FIRST  0x80u
#define KOSM_OP_API_LAST   0xbfu
#define KOSM_STREAM_DIALECT_KK 0u /* S_BEGIN arg: this header's stream records */

/* KOSM_OP_EXTENDED: header, then this word, then the extended op's fields */
static inline uint32_t kosm_ext_op(uint32_t second_word) { return second_word & 0xffffu; }

/* ------------------------------------------------------------------------
 * Shared page 1: the device page. One per guest, 16 KiB, written by the
 * helper, mapped read-only into every process and read by the kernel.
 * ------------------------------------------------------------------------ */

/* kosm_caps.features */
#define KOSM_FEATURE_BC                (1u << 0)
#define KOSM_FEATURE_FLOAT32_FILTERING (1u << 1)
#define KOSM_FEATURE_BC_3D             (1u << 2)
#define KOSM_FEATURE_PRIVATE_TEXTURES  (1u << 3) /* pageless memory type */
#define KOSM_FEATURE_METALLIB          (1u << 4) /* libraries as AIR/metallib */
#define KOSM_FEATURE_MSL               (1u << 5) /* libraries as MSL text */

struct kosm_caps {
   char name[64];                      /* mtl_device_get_name, NUL padded */
   char architecture[32];              /* mtl_device_get_architecture_name */
   uint64_t registry_id;
   uint64_t max_buffer_length;
   uint64_t recommended_working_set;
   uint64_t timestamp_frequency;
   uint32_t apple_family;              /* mtl_device_get_gpu_apple_family */
   uint32_t max_threads_per_group[3];
   uint32_t max_threadgroup_memory;
   uint32_t max_argument_sampler_count;
   uint32_t sample_counts;             /* bit n: sample count n supported */
   uint32_t features;                  /* KOSM_FEATURE_* */
   uint32_t sparse_tile_bytes;         /* 0: no sparse */
   uint32_t buffer_align;              /* guest rule for buffers in regions */
   uint32_t region_align;              /* KOSM_HOST_PAGE */
   uint32_t max_region_size;           /* bytes, <= 4 GiB - KOSM_HOST_PAGE */
   uint32_t os_version;                /* the Mac's macOS: major << 16 |
                                          minor << 8 | patch (1.1) */
   uint32_t pad0;
   /* log2 of minimumLinearTextureAlignmentForPixelFormat, by MTLPixelFormat;
    * 0xff: no linear texture of that format. */
   uint8_t linear_align_log2[KOSM_PIXEL_FORMATS];
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_caps) == 824, "kosm_caps size");
KOSM_STATIC_ASSERT(offsetof(struct kosm_caps, registry_id) == 96, "caps");
KOSM_STATIC_ASSERT(offsetof(struct kosm_caps, apple_family) == 128, "caps");
KOSM_STATIC_ASSERT(offsetof(struct kosm_caps, max_region_size) == 172, "caps");
KOSM_STATIC_ASSERT(offsetof(struct kosm_caps, os_version) == 176, "caps");
KOSM_STATIC_ASSERT(offsetof(struct kosm_caps, linear_align_log2) == 184, "caps");

/* kosm_device_page.helper_state */
#define KOSM_HELPER_STARTING 0u
#define KOSM_HELPER_READY   1u
#define KOSM_HELPER_GONE    2u /* set by the kernel when the helper goes */

struct kosm_device_page {
   /* line 0: helper-written, rarely */
   uint32_t magic;            /* KOSM_MAGIC once caps are filled */
   uint32_t version;          /* KOSM_VERSION of the helper */
   uint32_t helper_epoch;     /* +1 at each helper start */
   uint32_t helper_state;     /* KOSM_HELPER_* */
   uint32_t pad0[28];
   /* line 1: helper-written, often: the doorbell decision */
   uint32_t helper_sleeping;  /* 1: ring thread sleeps, ring the doorbell */
   uint32_t pad1[31];
   /* line 2: helper-written: the device-wide memory budget (1.1) */
   uint64_t allocated_bytes;  /* all contexts, Metal's currentAllocatedSize */
   uint64_t private_bytes;    /* of it: private textures the helper placed */
   uint64_t pad2[14];
   /* line 3: helper-written: the clock (1.1), a seqlock: clock_seq odd while
    * written. GPU time of a guest counter value c (CNTVCT_EL0):
    *   gpu_ts + (c + counter_offset - host_counter)
    *            * caps.timestamp_frequency / counter_frequency */
   uint32_t clock_seq;
   uint32_t pad3;
   uint64_t host_counter;     /* Mac's counter at the sample */
   uint64_t gpu_ts;           /* Metal's GPU timestamp at the sample */
   int64_t counter_offset;    /* Mac counter - guest counter (QEMU's vtimer) */
   uint64_t counter_frequency;
   uint64_t pad4[11];
   /* from 512 */
   struct kosm_caps caps;
};
KOSM_STATIC_ASSERT(offsetof(struct kosm_device_page, helper_sleeping) == 128,
                  "doorbell word on its own line");
KOSM_STATIC_ASSERT(offsetof(struct kosm_device_page, allocated_bytes) == 256, "dp");
KOSM_STATIC_ASSERT(offsetof(struct kosm_device_page, clock_seq) == 384, "dp");
KOSM_STATIC_ASSERT(offsetof(struct kosm_device_page, counter_frequency) == 416, "dp");
KOSM_STATIC_ASSERT(offsetof(struct kosm_device_page, caps) == 512, "caps at 512");
KOSM_STATIC_ASSERT(sizeof(struct kosm_device_page) <= KOSM_HOST_PAGE, "one page");

/* ------------------------------------------------------------------------
 * Shared page 2: the kernel block. One per guest, kernel-only (never mapped
 * into a process). Holds the kernel ring and what the kernel trusts for
 * fences and sleeping threads.
 * ------------------------------------------------------------------------ */

/* kosm_kernel_block.ctx_wait[] bits, kernel-written */
#define KOSM_WAIT_QUEUE  (1u << 0) /* a thread or a fence waits for a commit */
#define KOSM_WAIT_EVENT  (1u << 1) /* a thread waits for an event slot */
#define KOSM_WAIT_COMPL  (1u << 2) /* the drain thread waits for records */
#define KOSM_WAIT_VALUE  (1u << 3) /* a thread waits for a value or region slot (1.1) */
#define KOSM_WAIT_CONSUMED (1u << 4) /* a thread waits for ring or chunk room (1.1) */
#define KOSM_WAIT_CLOSE  (1u << 5) /* the kernel waits for closed or free_done (1.1) */

/* per context, helper-written: the copy the kernel trusts */
struct kosm_kernel_ctx {
   /* line 0 */
   uint64_t completed[KOSM_MAX_QUEUES]; /* highest commit_no done, per queue */
   /* line 1 */
   uint64_t events_seq;                /* +1 whenever an event slot moved */
   uint64_t values_seq;                /* +1 whenever a value or region slot
                                          was written (1.1) */
   uint64_t consumed;                  /* copy of the header's consumed, written
                                          when KOSM_WAIT_CONSUMED is set (1.1) */
   uint64_t free_done;                 /* highest K_REGION_FREE free_seq whose
                                          pages Metal no longer uses (1.1) */
   uint32_t state;                     /* KOSM_STATE_* */
   uint32_t closed;                    /* open_serial of K_CTX_OPEN, written
                                          when the helper writes nothing more
                                          into the block (1.1) */
   uint32_t pad[22];
};
KOSM_STATIC_ASSERT(offsetof(struct kosm_kernel_ctx, events_seq) == 128, "kctx");
KOSM_STATIC_ASSERT(offsetof(struct kosm_kernel_ctx, free_done) == 152, "kctx");
KOSM_STATIC_ASSERT(offsetof(struct kosm_kernel_ctx, state) == 160, "kctx");
KOSM_STATIC_ASSERT(offsetof(struct kosm_kernel_ctx, closed) == 164, "kctx");
KOSM_STATIC_ASSERT(sizeof(struct kosm_kernel_ctx) == 2 * KOSM_LINE, "kernel ctx lines");

struct kosm_kernel_block {
   /* line 0: kernel-written at probe */
   uint32_t magic;
   uint32_t version;
   uint32_t kring_offset;     /* bytes from the block's start */
   uint32_t kring_size;       /* bytes, power of two */
   uint32_t pad0[28];
   /* line 1: kernel-written */
   uint64_t kring_head;
   uint64_t pad1[15];
   /* line 2: helper-written */
   uint64_t kring_tail;
   uint64_t pad2[15];
   /* lines 3..10: kernel-written, one word a context */
   uint32_t ctx_wait[KOSM_MAX_CONTEXTS];
   /* from 1408: helper-written, two lines a context */
   struct kosm_kernel_ctx ctx[KOSM_MAX_CONTEXTS];
   /* then the kernel ring at kring_offset */
};
KOSM_STATIC_ASSERT(offsetof(struct kosm_kernel_block, kring_head) == 128, "kb");
KOSM_STATIC_ASSERT(offsetof(struct kosm_kernel_block, kring_tail) == 256, "kb");
KOSM_STATIC_ASSERT(offsetof(struct kosm_kernel_block, ctx_wait) == 384, "kb");
KOSM_STATIC_ASSERT(offsetof(struct kosm_kernel_block, ctx) == 1408, "kb");
KOSM_STATIC_ASSERT(sizeof(struct kosm_kernel_block) == 1408 + 256 * 256, "kb");

/* ------------------------------------------------------------------------
 * Shared page 3: the context block. One per process with a device open,
 * allocated by the kernel, mapped read-write into that process alone,
 * announced to the helper by KOSM_OP_K_CTX_OPEN.
 * ------------------------------------------------------------------------ */

/* kosm_ctx_header.state and kosm_kernel_ctx.state */
#define KOSM_STATE_OK         0u
#define KOSM_STATE_REFUSED    1u /* the helper refused a record: error_* */
#define KOSM_STATE_LOST       2u /* Metal lost a command buffer: error_* */
#define KOSM_STATE_HELPER_GONE 3u /* set by the kernel */
#define KOSM_STATE_CLOSED     4u

/* kosm_ctx_header.error */
#define KOSM_ERR_NONE         0u
#define KOSM_ERR_OP           1u  /* unknown op or bad length */
#define KOSM_ERR_ID           2u  /* id out of range, unknown, or wrong kind */
#define KOSM_ERR_REGION       3u  /* region unknown, or a ref past its end */
#define KOSM_ERR_RANGE        4u  /* a value outside what Metal takes */
#define KOSM_ERR_STREAM       5u  /* a chunk or jump out of bounds */
#define KOSM_ERR_RING         6u  /* head behind tail or past the room */
#define KOSM_ERR_NO_MEMORY    7u  /* the helper could not make the object */
#define KOSM_ERR_METAL        8u  /* command buffer error: error_detail */
#define KOSM_ERR_LIMIT        9u  /* a per-context limit (objects, bytes) */
#define KOSM_ERR_TIMEOUT      10u /* kernel: an exported fence ran out (1.1) */

struct kosm_ctx_header {
   /* line 0: kernel-written at open, for the process. The helper never reads
    * it: it takes the layout from K_CTX_OPEN (1.1). */
   uint32_t magic;
   uint32_t version;          /* KOSM_VERSION the kernel agreed on */
   uint32_t ctx_index;        /* 0..KOSM_MAX_CONTEXTS-1 */
   uint32_t queues;           /* 1..KOSM_MAX_QUEUES */
   uint32_t ring_offset;      /* context ring: offset, size (power of two) */
   uint32_t ring_size;
   uint32_t compl_offset;     /* completion ring: records of 32 B */
   uint32_t compl_count;      /* power of two */
   uint32_t values_offset;    /* value table: kosm_value_slot */
   uint32_t values_count;
   uint32_t events_offset;    /* event slots: uint64_t */
   uint32_t events_count;
   uint32_t regions_offset;   /* region table: kosm_region_slot */
   uint32_t regions_count;
   uint32_t block_size;       /* bytes of the whole block */
   uint32_t pad0[17];
   /* line 1: guest-written (the process) */
   uint64_t ring_head;        /* bytes produced, monotonic; store-release */
   uint64_t compl_tail;       /* completion records taken */
   uint64_t pad1[14];
   /* line 2: helper-written */
   uint64_t ring_tail;        /* bytes read: room; store-release */
   uint64_t consumed;         /* ring position decoded with its streams */
   uint32_t state;            /* KOSM_STATE_* */
   uint32_t error;            /* KOSM_ERR_* */
   uint64_t error_pos;        /* ring position of the failed record */
   uint32_t error_op;         /* its op, or a stream op */
   uint32_t error_detail;     /* Metal's MTLCommandBufferError and the like */
   uint64_t allocated_bytes;  /* mtl_device_current_allocated_size */
   uint64_t refusals;         /* non-fatal: records skipped (failed pipelines) */
   uint64_t pad2[9];
   /* line 3: helper-written */
   uint64_t completed[KOSM_MAX_QUEUES]; /* highest commit_no done, per queue */
   /* line 4: helper-written */
   uint64_t compl_head;       /* completion records written */
   uint64_t values_seq;       /* as kosm_kernel_ctx.values_seq (1.1) */
   uint64_t pad4[14];
};
KOSM_STATIC_ASSERT(offsetof(struct kosm_ctx_header, ring_head) == 128, "ctx");
KOSM_STATIC_ASSERT(offsetof(struct kosm_ctx_header, ring_tail) == 256, "ctx");
KOSM_STATIC_ASSERT(offsetof(struct kosm_ctx_header, error_pos) == 280, "ctx");
KOSM_STATIC_ASSERT(offsetof(struct kosm_ctx_header, allocated_bytes) == 296, "ctx");
KOSM_STATIC_ASSERT(offsetof(struct kosm_ctx_header, completed) == 384, "ctx");
KOSM_STATIC_ASSERT(offsetof(struct kosm_ctx_header, compl_head) == 512, "ctx");
KOSM_STATIC_ASSERT(offsetof(struct kosm_ctx_header, values_seq) == 520, "ctx");
KOSM_STATIC_ASSERT(sizeof(struct kosm_ctx_header) == 640, "ctx header");

/* A value the helper made for an object (a texture's, view's or sampler's
 * MTLResourceID), at the object's id. Valid when serial equals the serial
 * the guest put in the create record; written serial last, release. */
struct kosm_value_slot {
   uint64_t value;
   uint32_t serial;
   uint32_t status;           /* 0 pending/ok, else KOSM_ERR_* */
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_value_slot) == 16, "value slot");

/* A region as the helper sees it, at the region's id. gpu_base is the
 * region's MTLBuffer gpuAddress (0 for surfaces and private memory). Valid
 * when serial equals the one in KOSM_OP_K_REGION_NEW. */
struct kosm_region_slot { /* written before values_seq is bumped */
   uint64_t gpu_base;
   uint64_t size;
   uint32_t serial;
   uint32_t status;           /* 0 ok, else KOSM_ERR_*; for the process only,
                                 the kernel reads free_done (1.1) */
   uint64_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_region_slot) == 32, "region slot");

/* A command buffer commit that is done (helper -> guest). */
struct kosm_completion {
   uint64_t commit_no;
   uint32_t queue;
   uint32_t error;            /* mtl_command_queue_error, 0 none */
   uint64_t gpu_start_ns;
   uint64_t gpu_end_ns;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_completion) == 32, "completion");

/* ------------------------------------------------------------------------
 * Kernel ring records (guest kernel -> helper), final
 * ------------------------------------------------------------------------ */

/* KOSM_OP_K_CTX_OPEN, arg = ctx index. Carries the block's layout (1.1):
 * the helper uses these numbers, never the process-writable header, and
 * checks each area lies inside size and none overlaps another. */
struct kosm_k_ctx_open {
   uint32_t hdr;
   uint32_t version;          /* the agreed KOSM_VERSION */
   struct kosm_u64 gpa;        /* where the block is, by kind (below) */
   uint32_t size;             /* bytes */
   uint32_t pid;              /* for the helper's log only */
   uint32_t open_serial;      /* echoed in kosm_kernel_ctx.closed */
   uint32_t queues;
   uint32_t ring_offset, ring_size;
   uint32_t compl_offset, compl_count;
   uint32_t values_offset, values_count;
   uint32_t events_offset, events_count;
   uint32_t regions_offset, regions_count;
   uint32_t kind;             /* KOSM_REGION_GUEST: gpa is a guest physical
                                 address; KOSM_REGION_WINDOW: gpa is an offset
                                 in the BAR window (1.2) */
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_k_ctx_open) == 80, "k ctx open");
KOSM_STATIC_ASSERT(offsetof(struct kosm_k_ctx_open, kind) == 72, "kco");
KOSM_STATIC_ASSERT(offsetof(struct kosm_k_ctx_open, ring_offset) == 32, "kco");

/* KOSM_OP_K_CTX_CLOSE, arg = ctx index. The helper stops reading the ring,
 * lets the context's commits finish, releases its objects and regions, then
 * writes kosm_kernel_ctx.closed = open_serial; only then the kernel frees the
 * block (1.1). */
struct kosm_k_ctx_close {
   uint32_t hdr;
   uint32_t open_serial;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_k_ctx_close) == 8, "k ctx close");

/* kosm_k_region_new.kind */
#define KOSM_REGION_GUEST  1u /* contiguous guest RAM at gpa */
#define KOSM_REGION_WINDOW 2u /* helper memory shown as BAR (pattern 2) */
#define KOSM_REGION_SURFACE 3u /* a mapper surface (display), by mapping id */

/* kosm_k_region_new.flags */
#define KOSM_REGION_WRITE_COMBINED (1u << 0)
#define KOSM_REGION_STREAMS       (1u << 1) /* holds command stream chunks */
#define KOSM_REGION_IMPORTED      (1u << 2) /* from a dma-buf */

/* KOSM_OP_K_REGION_NEW, arg = ctx index */
struct kosm_k_region_new {
   uint32_t hdr;
   uint32_t region;           /* id in the context */
   uint32_t serial;           /* echoed in kosm_region_slot */
   uint32_t kind;             /* KOSM_REGION_GUEST .. SURFACE */
   uint32_t flags;
   uint32_t size;             /* bytes, multiple of KOSM_HOST_PAGE */
   struct kosm_u64 where;      /* GUEST: gpa. WINDOW: offset in the BAR. */
   uint32_t mapping_id;       /* SURFACE: the mapper's mapping id */
   uint32_t width;            /* SURFACE: pixels */
   uint32_t height;
   uint32_t pitch;            /* SURFACE: bytes a row */
   uint32_t format;           /* SURFACE: MTLPixelFormat */
   uint32_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_k_region_new) == 56, "k region new");
KOSM_STATIC_ASSERT(offsetof(struct kosm_k_region_new, where) == 24, "krn");

/* KOSM_OP_K_REGION_FREE, arg = ctx index. free_seq counts frees per context
 * from 1; the kernel keeps the pages until kosm_kernel_ctx.free_done reaches
 * it (1.1). */
struct kosm_k_region_free {
   uint32_t hdr;
   uint32_t region;
   uint32_t serial;
   uint32_t free_seq;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_k_region_free) == 16, "k region free");

/* ------------------------------------------------------------------------
 * Context ring records, final (vkcube subset)
 * ------------------------------------------------------------------------ */

/* kosm_create_texture.flags */
#define KOSM_TEXTURE_LINEAR    (1u << 0) /* over region+offset, bytes shared */
#define KOSM_TEXTURE_OPTIMIZED (1u << 1) /* allowGPUOptimizedContents */

/* KOSM_OP_CREATE_TEXTURE. region KOSM_REGION_PRIVATE: the helper places it
 * (optimal tiling). A GUEST/WINDOW region: linear over the region's buffer
 * at offset with linear_stride. A SURFACE region: the surface's texture,
 * offset 0. Its resource id comes back in the value slot at id. */
struct kosm_create_texture {
   uint32_t hdr;
   uint32_t id;
   uint32_t serial;
   struct kosm_ref memory;
   uint32_t width, height, depth, layers;
   uint16_t pixel_format;     /* MTLPixelFormat */
   uint8_t type;              /* mtl_texture_type */
   uint8_t samples;
   uint8_t levels;
   uint8_t flags;             /* KOSM_TEXTURE_* */
   uint16_t pad;
   uint32_t usage;            /* mtl_texture_usage */
   uint32_t linear_stride;    /* bytes a row, LINEAR only */
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_create_texture) == 52, "create texture");
KOSM_STATIC_ASSERT(offsetof(struct kosm_create_texture, width) == 20, "ct");
KOSM_STATIC_ASSERT(offsetof(struct kosm_create_texture, pixel_format) == 36, "ct");
KOSM_STATIC_ASSERT(offsetof(struct kosm_create_texture, usage) == 44, "ct");

/* kosm_create_view.flags */
#define KOSM_VIEW_SWIZZLE (1u << 0)

/* KOSM_OP_CREATE_VIEW: mtl_new_texture_view_with. Resource id comes back in
 * the value slot at id. */
struct kosm_create_view {
   uint32_t hdr;
   uint32_t id;
   uint32_t serial;
   uint32_t texture;          /* parent id */
   uint32_t view_type;        /* VkImageViewType */
   uint16_t pixel_format;     /* MTLPixelFormat */
   uint8_t samples;
   uint8_t flags;             /* KOSM_VIEW_* */
   uint8_t base_level;
   uint8_t num_levels;
   uint16_t base_layer;
   uint16_t num_layers;
   uint8_t swizzle[4];        /* pipe_swizzle r, g, b, a */
   uint16_t pad;
   float min_lod_clamp;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_create_view) == 40, "create view");
KOSM_STATIC_ASSERT(offsetof(struct kosm_create_view, swizzle) == 30, "cv");
KOSM_STATIC_ASSERT(offsetof(struct kosm_create_view, min_lod_clamp) == 36, "cv");

/* KOSM_OP_CREATE_SAMPLER: the whole sampler descriptor. Resource id comes
 * back in the value slot at id. */
struct kosm_create_sampler {
   uint32_t hdr;
   uint32_t id;
   uint32_t serial;
   uint8_t normalized;
   uint8_t address[3];        /* mtl_sampler_address_mode u, v, w */
   uint8_t border;            /* mtl_sampler_border_color */
   uint8_t min_filter, mag_filter, mip_filter;
   uint8_t compare;           /* mtl_compare_function, 0xff none */
   uint8_t reduction;         /* mtl_sampler_reduction_mode */
   uint8_t max_anisotropy;
   uint8_t pad;
   float lod_min, lod_max, lod_bias;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_create_sampler) == 36, "create sampler");

/* kosm_create_library: arg */
#define KOSM_LIBRARY_METALLIB 0u /* mtl_new_library_with_data: AIR in a metallib */
#define KOSM_LIBRARY_MSL     1u /* mtl_new_library: MSL text */

/* KOSM_OP_CREATE_LIBRARY, arg = KOSM_LIBRARY_*. The bytes lie in a guest region
 * (a blob), not in the ring; the guest may reuse them once consumed passes
 * this record. */
struct kosm_create_library {
   uint32_t hdr;
   uint32_t id;
   struct kosm_ref blob;
   uint32_t size;
   uint32_t msl_version;      /* mtl_language_version, MSL only */
   uint8_t math_mode;         /* MSL only */
   uint8_t math_fp_functions; /* MSL only */
   uint16_t pad;
   uint32_t hash_lo, hash_hi; /* of the bytes: the helper's cache key */
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_create_library) == 36, "create library");

/* KOSM_OP_CREATE_FUNCTION: an entry point; the name follows, NUL-terminated,
 * padded to a word, at most 128 bytes. */
struct kosm_create_function {
   uint32_t hdr;
   uint32_t id;
   uint32_t library;
   uint32_t name_bytes;       /* with the NUL */
   /* char name[] */
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_create_function) == 16, "create function");

/* one colour attachment of a render pipeline */
struct kosm_blend {
   uint8_t enabled;
   uint8_t src_rgb, dst_rgb, op_rgb;     /* MTLBlendFactor / MTLBlendOperation */
   uint8_t src_alpha, dst_alpha, op_alpha;
   uint8_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_blend) == 8, "blend");

/* KOSM_OP_CREATE_RENDER_PIPELINE: the whole render pipeline descriptor. The
 * helper builds it asynchronously; the id is usable at once. */
struct kosm_create_render_pipeline {
   uint32_t hdr;
   uint32_t id;
   uint32_t vertex;           /* function ids, 0 none */
   uint32_t fragment;
   uint8_t topology_class;    /* mtl_primitive_topology_class */
   uint8_t raster_samples;
   uint8_t rasterization;     /* 0 off */
   uint8_t max_amplification;
   uint16_t depth_format;     /* MTLPixelFormat, 0 none */
   uint16_t stencil_format;
   uint16_t color_format[KOSM_MAX_COLOR];
   struct kosm_blend blend[KOSM_MAX_COLOR];
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_create_render_pipeline) == 104, "crp");
KOSM_STATIC_ASSERT(offsetof(struct kosm_create_render_pipeline, blend) == 40, "crp");

/* KOSM_OP_CREATE_COMPUTE_PIPELINE: built asynchronously too. */
struct kosm_create_compute_pipeline {
   uint32_t hdr;
   uint32_t id;
   uint32_t function;
   uint32_t max_threads;      /* max total threads per threadgroup */
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_create_compute_pipeline) == 16, "ccp");

struct kosm_stencil_face {
   uint8_t fail, depth_fail, pass; /* VkStencilOp */
   uint8_t compare;                /* VkCompareOp */
   uint8_t read_mask, write_mask;
   uint8_t pad[2];
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_stencil_face) == 8, "stencil face");

/* KOSM_OP_CREATE_DEPTH_STENCIL, arg bit 0 front stencil set, bit 1 back */
struct kosm_create_depth_stencil {
   uint32_t hdr;
   uint32_t id;
   uint8_t depth_compare;     /* VkCompareOp */
   uint8_t depth_write;
   uint8_t pad[2];
   struct kosm_stencil_face front, back;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_create_depth_stencil) == 28, "cds");

/* KOSM_OP_CREATE_ARGUMENT_TABLE */
struct kosm_create_argument_table {
   uint32_t hdr;
   uint32_t id;
   uint32_t max_buffers;      /* set_max_buffer_binding_count */
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_create_argument_table) == 12, "cat");

/* KOSM_OP_CREATE_SYNC, arg = KOSM_SYNC_* */
#define KOSM_SYNC_FENCE       0u /* MTLFence, encoder level */
#define KOSM_SYNC_EVENT       1u /* MTLEvent, queue level */
#define KOSM_SYNC_SHARED_EVENT 2u /* MTLSharedEvent, mirrored in a slot */
struct kosm_create_sync {
   uint32_t hdr;
   uint32_t id;
   uint32_t slot;             /* SHARED_EVENT: event slot it mirrors into */
   uint32_t pad;
   struct kosm_u64 initial;    /* SHARED_EVENT: first value */
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_create_sync) == 24, "create sync");

/* KOSM_OP_DESTROY, arg = count (1..250): ids follow */
struct kosm_destroy {
   uint32_t hdr;
   /* uint32_t id[count] */
};

/* kosm_commit.flags (in arg bits 8..15) */
#define KOSM_COMMIT_FEEDBACK (1u << 0) /* write a kosm_completion when done; the
                                         guest keeps at most compl_count such
                                         commits in flight (1.1) */

/* KOSM_OP_COMMIT, arg bits 0..3 queue, 4..7 count-1 (1..16 command buffers),
 * 8..15 KOSM_COMMIT_*. Each command buffer by the place of its first chunk. */
struct kosm_commit {
   uint32_t hdr;
   uint32_t pad;
   struct kosm_u64 commit_no;  /* per queue, +1 each commit, from 1 */
   /* struct kosm_ref first_chunk[count] */
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_commit) == 16, "commit");

/* KOSM_OP_QUEUE_SIGNAL and KOSM_OP_QUEUE_WAIT, arg = queue. KOSM_OP_QUEUE_WAIT_GATE
 * too, with event = an event slot the guest kernel writes (a sync_file's
 * gate): the helper holds that queue's later commits until slot >= value. */
struct kosm_queue_event {
   uint32_t hdr;
   uint32_t event;            /* KOSM_SYNC_EVENT or SHARED_EVENT id */
   struct kosm_u64 value;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_queue_event) == 16, "queue event");

/* KOSM_OP_EVENT_SET: mtl_shared_event_set_signaled_value from the CPU */
struct kosm_event_set {
   uint32_t hdr;
   uint32_t event;
   struct kosm_u64 value;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_event_set) == 16, "event set");

/* ------------------------------------------------------------------------
 * Stream records, final (vkcube subset)
 * ------------------------------------------------------------------------ */

/* KOSM_OP_S_BEGIN: first record of a command buffer's stream. arg = the
 * stream's dialect, KOSM_STREAM_DIALECT_KK (0) (1.2). */
struct kosm_s_begin {
   uint32_t hdr;
   uint32_t pad;
};

/* KOSM_OP_S_END: last record. KOSM_OP_S_END_ENCODER: end of an encoder. Both
 * are the header alone. */

/* KOSM_OP_S_JUMP: the stream goes on at another chunk; the rest of this one
 * is unused. A stream has at most KOSM_MAX_STREAM_CHUNKS chunks; the helper
 * refuses the context at the next jump (KOSM_ERR_STREAM), so a cycle ends. */
struct kosm_s_jump {
   uint32_t hdr;
   struct kosm_ref next;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_jump) == 12, "jump");

/* render pass attachment, inside kosm_s_render_begin */
#define KOSM_ATT_LOAD_SHIFT     0  /* 2 bits mtl_load_action */
#define KOSM_ATT_STORE_SHIFT    2  /* 3 bits mtl_store_action */
#define KOSM_ATT_CLEAR          (1u << 5) /* a clear value follows */
#define KOSM_ATT_RESOLVE        (1u << 6) /* resolve fields are valid */
struct kosm_attachment {
   uint32_t texture;          /* id */
   uint32_t resolve_texture;  /* id, 0 none */
   uint16_t slice;
   uint16_t resolve_slice;
   uint8_t level;
   uint8_t resolve_level;
   uint8_t actions;           /* KOSM_ATT_* */
   uint8_t resolve_filter;    /* depth or stencil resolve filter */
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_attachment) == 16, "attachment");

/* kosm_s_render_begin: arg bits 0..7 colour mask (attachment i present),
 * bit 8 depth present, bit 9 stencil present, bit 10 visibility buffer,
 * bits 11..15 sample position count. After the fixed part come, in order:
 * the colour attachments in index order, depth, stencil (each a
 * kosm_attachment); then the clear values of those with KOSM_ATT_CLEAR in the
 * same order (colour: 4 x 32-bit raw, as VkClearColorValue; depth: float;
 * stencil: uint32); then the sample positions (2 floats each). */
struct kosm_s_render_begin {
   uint32_t hdr;
   uint16_t width, height;    /* render target size */
   uint16_t layers;           /* render target array length */
   uint8_t samples;           /* default raster sample count */
   uint8_t pad;
   struct kosm_ref visibility; /* visibility result buffer, if arg bit 10 */
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_render_begin) == 20, "render begin");

/* KOSM_OP_S_COMPUTE_BEGIN: the header alone (compute encoder, also copies) */

/* KOSM_OP_S_BARRIER, arg = KOSM_BARRIER_* */
#define KOSM_BARRIER_STAGES        0u /* mtl_barrier_after_stages */
#define KOSM_BARRIER_ENCODER_STAGES 1u /* mtl_barrier_after_encoder_stages */
#define KOSM_BARRIER_QUEUE_STAGES  2u /* mtl_barrier_after_queue_stages */
struct kosm_s_barrier {
   uint32_t hdr;
   uint32_t after;            /* mtl_stages */
   uint32_t before;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_barrier) == 12, "barrier");

/* KOSM_OP_S_ADDR, arg = binding: mtl_set_address on a table. It also makes
 * the table the stream's current table for KOSM_OP_S_ADDR_DELTA. */
struct kosm_s_addr {
   uint32_t hdr;
   uint32_t table;
   struct kosm_u64 address;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_addr) == 16, "addr");

/* KOSM_OP_S_ADDR_DELTA, header alone: arg bits 14..15 binding, bits 0..13 the
 * step in 16-byte units from that binding's last address on the current
 * table (address = last + 16 * step). The root table's per-draw rebind. */
#define KOSM_ADDR_DELTA_ARG(binding, step) \
   ((uint32_t)((binding) << 14) | (uint32_t)(step))
#define KOSM_ADDR_DELTA_MAX_STEP 0x3fffu

/* KOSM_OP_S_RENDER_TABLE, arg = mtl_render_stages; KOSM_OP_S_COMPUTE_TABLE */
struct kosm_s_table {
   uint32_t hdr;
   uint32_t table;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_table) == 8, "table");

/* KOSM_OP_S_RENDER_PIPELINE, KOSM_OP_S_DEPTH_STENCIL,
 * KOSM_OP_S_COMPUTE_PIPELINE: one word with the id in arg when the id is
 * below 0x10000, else two words with the id in the second. */
struct kosm_s_object {
   uint32_t hdr;
   uint32_t id;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_object) == 8, "object");

/* KOSM_OP_S_RASTER, header alone: arg bits 0..1 mtl_cull_mode, bit 2
 * mtl_winding, bit 3 mtl_depth_clip_mode. */
#define KOSM_RASTER_ARG(cull, winding, clip) \
   ((uint32_t)(cull) | ((uint32_t)(winding) << 2) | ((uint32_t)(clip) << 3))

/* KOSM_OP_S_STENCIL_REF: header alone with arg = front | back << 8 when both
 * fit in 8 bits, else this form with arg 0. */
struct kosm_s_stencil_ref {
   uint32_t hdr;
   uint32_t front, back;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_stencil_ref) == 12, "stencil ref");

/* KOSM_OP_S_DEPTH_BIAS */
struct kosm_s_depth_bias {
   uint32_t hdr;
   float bias, slope_scale, clamp;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_depth_bias) == 16, "depth bias");

/* KOSM_OP_S_VIEWPORTS, arg = count (1..16); count of these follow */
struct kosm_viewport {
   float x, y, width, height, znear, zfar;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_viewport) == 24, "viewport");

/* KOSM_OP_S_SCISSORS, arg = count (1..16); count of these follow */
struct kosm_scissor {
   uint32_t x, y, width, height;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_scissor) == 16, "scissor");

/* KOSM_OP_S_AMPLIFICATION, arg = count (0..8): layer ids follow, uint32 each */

/* KOSM_OP_S_STORE_ACTION, header alone: arg bits 0..1 which (0 colour, 1
 * depth, 2 stencil), bits 2..4 colour index, bits 5..7 mtl_store_action. */
#define KOSM_STORE_ARG(which, index, action) \
   ((uint32_t)(which) | ((uint32_t)(index) << 2) | ((uint32_t)(action) << 5))

/* Draws. arg bits 0..2 mtl_primitive_type; indexed: bit 3 mtl_index_type,
 * bits 4..5 the index base slot (KOSM_OP_S_INDEX_BASE). */
#define KOSM_DRAW_ARG(prim, index_type, slot) \
   ((uint32_t)(prim) | ((uint32_t)(index_type) << 3) | ((uint32_t)(slot) << 4))

/* KOSM_OP_S_DRAW: mtl_draw_primitives */
struct kosm_s_draw {
   uint32_t hdr;
   uint32_t vertex_start, vertex_count;
   uint32_t instance_count, base_instance;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_draw) == 20, "draw");

/* KOSM_OP_S_DRAW_SHORT: one instance, base instance 0 */
struct kosm_s_draw_short {
   uint32_t hdr;
   uint32_t vertex_start, vertex_count;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_draw_short) == 12, "draw short");

/* KOSM_OP_S_DRAW_INDEXED: mtl_draw_indexed_primitives, everything given */
struct kosm_s_draw_indexed {
   uint32_t hdr;
   uint32_t index_count;
   uint32_t instance_count;
   int32_t base_vertex;
   uint32_t base_instance;
   struct kosm_u64 index_address;
   struct kosm_u64 index_length;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_draw_indexed) == 36, "draw indexed");

/* KOSM_OP_S_INDEX_BASE, arg = slot (0..3): an index buffer's address and
 * length that short indexed draws name by slot. */
struct kosm_s_index_base {
   uint32_t hdr;
   struct kosm_u64 address;
   struct kosm_u64 length;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_index_base) == 20, "index base");

/* KOSM_OP_S_DRAW_INDEXED_SHORT: one instance, base instance 0; index
 * address = slot's address + first_byte, index length = slot's length -
 * first_byte. */
struct kosm_s_draw_indexed_short {
   uint32_t hdr;
   uint32_t index_count;
   uint32_t first_byte;
   int32_t base_vertex;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_draw_indexed_short) == 16, "dis");

/* KOSM_OP_S_DISPATCH: mtl_dispatch_threads */
struct kosm_s_dispatch {
   uint32_t hdr;
   uint32_t grid[3];
   uint16_t local[3];
   uint16_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_dispatch) == 24, "dispatch");

/* KOSM_OP_S_COPY_BUFFER: mtl_copy_from_buffer_to_buffer */
struct kosm_s_copy_buffer {
   uint32_t hdr;
   struct kosm_ref src;
   struct kosm_ref dst;
   uint32_t size;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_copy_buffer) == 24, "copy buffer");

/* KOSM_OP_S_COPY_BUFFER_TEXTURE (mtl_copy_from_buffer_to_texture) and
 * KOSM_OP_S_COPY_TEXTURE_BUFFER (mtl_copy_from_texture_to_buffer, final in
 * 1.2), the same form: struct mtl_buffer_image_copy; arg = mtl_blit_options. */
struct kosm_s_copy_buffer_texture {
   uint32_t hdr;
   struct kosm_ref buffer;
   uint32_t stride;           /* bytes a row */
   uint32_t image_2d_bytes;   /* bytes a 2D image */
   uint32_t texture;
   uint16_t slice;
   uint16_t level;
   uint32_t origin[3];
   uint32_t size[3];
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_copy_buffer_texture) == 52, "cbt");

/* ------------------------------------------------------------------------
 * Stream records, final in 1.3 (what the CTS's draw, query and copy
 * groups need). A GPU address in them (indirect arguments) must lie inside
 * one of the context's GUEST or WINDOW regions with room for the arguments
 * (the helper checks it, unlike draw and index addresses).
 * ------------------------------------------------------------------------ */

/* KOSM_OP_S_DRAW_INDIRECT (mtl_draw_primitives_indirect), arg =
 * mtl_primitive_type; KOSM_OP_S_DISPATCH_THREADS_INDIRECT
 * (mtl_dispatch_threads_with_indirect_buffer), arg 0. indirect: 4-byte
 * aligned; 16 bytes of MTLDrawPrimitivesIndirectArguments, or 12 of the
 * grid. */
struct kosm_s_indirect {
   uint32_t hdr;
   struct kosm_u64 indirect;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_indirect) == 12, "indirect");

/* KOSM_OP_S_DRAW_INDEXED_INDIRECT (mtl_draw_indexed_primitives_indirect):
 * arg as KOSM_DRAW_ARG(prim, index_type, 0); 20 bytes of
 * MTLDrawIndexedPrimitivesIndirectArguments at indirect. */
struct kosm_s_draw_indexed_indirect {
   uint32_t hdr;
   struct kosm_u64 index_address;
   struct kosm_u64 index_length;
   struct kosm_u64 indirect;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_draw_indexed_indirect) == 28, "dii");

/* KOSM_OP_S_DISPATCH_INDIRECT (mtl_dispatch_threadgroups_with_indirect_buffer),
 * arg 0: 12 bytes of threadgroup counts at indirect. */
struct kosm_s_dispatch_indirect {
   uint32_t hdr;
   struct kosm_u64 indirect;
   uint16_t local[3];
   uint16_t pad;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_dispatch_indirect) == 20, "dispatch indirect");

/* KOSM_OP_S_VISIBILITY_MODE (mtl_set_visibility_result_mode), arg =
 * mtl_visibility_result_mode (0 disabled, 1 boolean, 2 counting). result is
 * where the mode's 8-byte result goes: inside the pass's visibility region
 * (S_RENDER_BEGIN arg bit 10), 8-byte aligned; {0, 0} with mode 0. The
 * helper sets the pass's visibility buffer to that whole region. */
struct kosm_s_visibility_mode {
   uint32_t hdr;
   struct kosm_ref result;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_visibility_mode) == 12, "visibility mode");

/* KOSM_OP_S_DEPTH_BOUNDS (mtl_set_depth_test_bounds), arg 0: 0 <= min <= max
 * <= 1 (Metal's rule; 0 and 1 turn the test off). */
struct kosm_s_depth_bounds {
   uint32_t hdr;
   float min, max;
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_depth_bounds) == 12, "depth bounds");

/* KOSM_OP_S_COPY_TEXTURE (mtl_copy_from_texture_to_texture), arg 0: one
 * region of one slice. The helper takes the same pixel format size class
 * and one sample only (no copies of multisampled textures), the region
 * inside both levels, block aligned for compressed formats. */
struct kosm_s_copy_texture {
   uint32_t hdr;
   uint32_t src, dst;         /* texture ids */
   uint16_t src_slice, src_level;
   uint16_t dst_slice, dst_level;
   uint32_t src_origin[3];
   uint32_t size[3];
   uint32_t dst_origin[3];
};
KOSM_STATIC_ASSERT(sizeof(struct kosm_s_copy_texture) == 56, "copy texture");

#endif /* KOSM_PROTOCOL_H */
