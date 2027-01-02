/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * libkosm_host: the helper's half of Kosmodrom (PROTOCOL.md section 12), as the C
 * interface the Rust helper (guesthouse-pvg-host, crates/pvg-host/src/
 * bypass/dylib.rs) loads with dlopen.
 *
 * The Rust side keeps what it has: QEMU's socket, guest RAM, interrupts, the
 * IOSurface mapper. It hands the dylib, once SETUP arrived:
 *  - host pointers to the device page and the kernel block (both guest RAM
 *    the guest kernel allocated, mapped through guest_ram.rs);
 *  - the doorbell's read end (QEMU's ioeventfd for BAR 4 page 0: an eventfd
 *    or the read end of a pipe; any byte or count readable means "rung");
 *  - a callback that turns guest memory (a context block or a region) into a
 *    host pointer;
 *  - a callback that raises MSI vector 2.
 *
 *  - optionally (protocol 1.7) a callback that shows a mapper surface on the
 *    display, where the helper's frames for the screen go.
 *    Since protocol 1.9 the surface may be one the dylib keeps itself, over
 *    pages the guest's kernel named, with no mapper: the callee then asks
 *    for its texture with kosm_host_own_surface_texture().
 *  - optionally (protocol 1.8) a callback for the rest of the display: whose
 *    it is, the cursor, a surface given up; the mode list goes the other way
 *    through kosm_host_modes().
 *
 * The dylib then fills the device page (caps, magic last), runs one ring
 * thread (polls every context and the kernel ring, sleeps on the doorbell as
 * PROTOCOL.md section 5 says) and one encode thread per context queue, and
 * calls Metal through this tree's bridge/ *.m files.
 *
 * GUESTHOUSE_KOSM_MAP_ASYNC (default 1; set 0 to disable) enables one mapping
 * worker for data regions of 8 MiB and above. The ring thread still publishes
 * the GPU addresses and residency changes before decoding the affected context.
 * Surfaces, record dumps and requests that do not fit the queue stay synchronous.
 *
 * GUESTHOUSE_KOSM_BG_QOS (default utility; overrides background|default|
 * initiated|inherit) sets the QoS class of the worker threads
 * (kosm-pipe-*, kosm-map, kosm-close, kvk-compile, kosm.pipelines); blocking
 * draws temporarily boost pipeline workers to user-initiated.
 *
 * GUESTHOUSE_KOSM_RAISE (default 1; 0 disables, 2 selects time-constraint RT)
 * raises the ring thread to bounded timeshare priority 63 while it sleeps most
 * of its 20 ms window and drops it to base priority under continuous flood.
 *
 * GUESTHOUSE_KOSM_PIPE_ASYNC (default 1; set 0 to disable) offloads library
 * compilation cache misses and dependent function/pipeline creation to a
 * dedicated worker pool so the ring thread, display flips and other contexts
 * are not stalled during shader compilation.
 *
 * GUESTHOUSE_KOSM_COALESCE (default auto; numeric 1..16 overrides) controls
 * adaptive submit coalescing on queues based on in-flight GPU work
 * (submitted_seq - completed_seq): idle GPU flushes immediately (1), 1 in
 * flight batches up to 2, >=2 in flight batches up to 4 (or 8 in Split-ICD
 * when semaphore-chained).
 *
 * GUESTHOUSE_KOSM_RP_MERGE (default 1; set 0 to disable) enables conservative
 * driver-side merging of back-to-back compatible render passes within the same
 * command buffer.
 *
 * Every pointer handed in stays owned by the caller and must stay mapped
 * until kosm_host_stop() returned. All callbacks may be called from the
 * dylib's own threads, concurrently.
 */
#ifndef KOSM_HOST_H
#define KOSM_HOST_H 1

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Bumped when this interface changes; the Rust side compares it with
 * kosm_host_abi() before it calls anything else. */
#define KOSM_HOST_ABI 2u /* 2: retain_surface */

/* Guest memory -> host pointer, or NULL if the range is not guest RAM the
 * helper may touch (the dylib then refuses the context or the region).
 *  ctx    context index 0..63
 *  region region id in the context; 0 for the context block itself
 *  kind   KOSM_REGION_GUEST (where = guest physical address) or
 *         KOSM_REGION_WINDOW (where = offset in BAR 4's window), for regions
 *         and context blocks alike (K_CTX_OPEN's kind, protocol 1.2);
 *         KOSM_REGION_SURFACE is not asked here (surface module); for a
 *         KOSM_REGION_PAGES region the dylib asks for its table and for each
 *         piece as GUEST and maps the pieces in a row itself
 *  where  see kind
 *  size   bytes, a multiple of KOSM_HOST_PAGE
 * The pointer must stay valid until the matching unmap (or kosm_host_stop()).
 * It must be KOSM_HOST_PAGE aligned for GUEST and WINDOW regions (the dylib
 * wraps them as an MTLBuffer without a copy). */
typedef void *(*kosm_host_map_fn)(void *user, uint32_t ctx, uint32_t region,
                                 uint32_t kind, uint64_t where, uint64_t size);

/* The dylib no longer uses what map returned for (ctx, region); optional. */
typedef void (*kosm_host_unmap_fn)(void *user, uint32_t ctx, uint32_t region,
                                  void *ptr, uint64_t size);

/* Raise MSI vector 2 towards the guest (through QEMU's socket). Called at
 * most once per pass of the ring thread or per completion batch, only when
 * the kernel block's ctx_wait[] asks for it. Must not block for long. */
typedef void (*kosm_host_irq_fn)(void *user);

/* Mapping id -> the IOSurface mapper's IOSurfaceRef, retained for the caller
 * (+1), or NULL. Same type as kosm_host_surface.h's kosm_host_surface_retain_fn.
 * Called from the dylib's ring thread at K_REGION_NEW of kind SURFACE. */
typedef void *(*kosm_host_retain_surface_fn)(void *user, uint32_t mapping_id);

/* K_SHOW (protocol 1.7): the display shows the surface under this mapping
 * id. For a mapper surface the dylib checks a nonzero id, size within
 * 16384, BGRA8 and a pitch that holds the width. The callee checks the
 * mapper's surface. For an owned surface the dylib checks the record
 * against the stored layout and format, including linear RGBA16Float if
 * the exporter opted in. Called on the ring thread, in the kernel ring's
 * order; must not block for long. Every call is answered with
 * kosm_host_shown(seq), at once or later, from any thread; of several
 * outstanding calls the callee may show the last and answer its seq alone. */
typedef void (*kosm_host_show_fn)(void *user, uint32_t mapping_id,
                                 uint32_t width, uint32_t height,
                                 uint32_t pitch, uint32_t format,
                                 uint64_t seq);

/* K_SHOW with optional GPU wait event (KOSM_FEATURE_SHOW_WAIT): like
 * kosm_host_show_fn, plus wait_event (a retained id<MTLSharedEvent> (+1) that
 * the callee releases via CFRelease/mtl_release, or NULL when no wait is
 * needed) and wait_value (nonzero iff wait_event != NULL). */
typedef void (*kosm_host_show_wait_fn)(void *user, uint32_t mapping_id,
                                      uint32_t width, uint32_t height,
                                      uint32_t pitch, uint32_t format,
                                      uint64_t seq, void *wait_event,
                                      uint64_t wait_value);

/* The rest of the display (protocol 1.8): what the guest's kernel says of it
 * besides its frames, in the kernel ring's order, on the ring thread; must
 * not block for long. The dylib has checked each record's own words. */
#define KOSM_HOST_DISPLAY_TAKE 1u   /* K_DISPLAY: flags 1 the display is
                                       Kosmodrom's from now on, 0 the device's
                                       again (a guest that set up anew has
                                       taken nothing: the caller's to know) */
#define KOSM_HOST_DISPLAY_CURSOR 2u /* K_CURSOR: flags KOSM_CURSOR_*, x, y;
                                       with a glyph also width, height, hot_x,
                                       hot_y and glyph */
#define KOSM_HOST_DISPLAY_UNSHOW 3u /* K_UNSHOW: mapping_id is given up */
struct kosm_host_display_event {
   uint32_t kind;               /* KOSM_HOST_DISPLAY_* */
   uint32_t flags;
   int32_t x, y;
   uint32_t width, height;
   uint32_t hot_x, hot_y;
   uint32_t mapping_id;
   uint32_t pad;
   const void *glyph;           /* width * height * 4 bytes, BGRA, rows with no
                                   gap: the dylib's copy, valid for the call */
};
typedef void (*kosm_host_display_fn)(void *user,
                                    const struct kosm_host_display_event *event);

/* A log line (no newline at its end), optional; NULL logs to stderr. */
typedef void (*kosm_host_log_fn)(void *user, int level, const char *line);

#define KOSM_HOST_LOG_ERROR 0
#define KOSM_HOST_LOG_WARN 1
#define KOSM_HOST_LOG_INFO 2
#define KOSM_HOST_LOG_DEBUG 3

/* The exporter can show a linear scRGB frame directly from RGBA16Float
 * (Metal format 115). With show and no mapper, opt in to advertising
 * KOSM_FEATURE_SURFACE_FP16 for owned surfaces on capable devices. */
#define KOSM_HOST_OWNED_SCANOUT_LINEAR_FP16 (1ull << 0)
/* Opt in to packed 10-bit textures; the callback receives the storage
 * format with KOSM_HOST_SHOW_PQ set only for a PQ/BT.2020 SHOW. */
#define KOSM_HOST_OWNED_SCANOUT_HDR10 (1ull << 1)
/* Opt in to zero-copy helper-owned IOSurface backing for scanout-eligible
 * owned surfaces (kosm_host_own_surface_iosurface). */
#define KOSM_HOST_OWNED_SCANOUT_ZERO_COPY (1ull << 2)
/* Opt in to packed 10-bit HDR10 via KOSM_FEATURE_SURFACE_HDR10_V2 (bit 28),
 * leaving legacy bit 17 clear so pre-0.4.6.0 Windows guests stay on SDR. */
#define KOSM_HOST_OWNED_SCANOUT_HDR10_V2 (1ull << 3)
#define KOSM_HOST_SHOW_PQ (1u << 31)

struct kosm_host_config {
   uint32_t struct_size;        /* sizeof(struct kosm_host_config) */
   uint32_t abi;                /* KOSM_HOST_ABI */

   void *device_page;           /* struct kosm_device_page, KOSM_HOST_PAGE */
   void *kernel_block;          /* struct kosm_kernel_block + kernel ring */
   uint64_t kernel_block_size;  /* bytes mapped at kernel_block */
   int32_t doorbell_fd;         /* read end; -1: no doorbell, poll with naps */
   uint32_t helper_epoch;       /* written to the device page (+1 a start) */
   int64_t counter_offset;      /* Mac counter - guest counter (clock line) */

   void *user;                  /* passed to every callback */
   kosm_host_map_fn map;
   kosm_host_unmap_fn unmap;     /* optional */
   kosm_host_irq_fn raise_irq;
   kosm_host_log_fn log;         /* optional */
   int32_t log_level;           /* KOSM_HOST_LOG_*, lines above it dropped */

   /* Tuning, 0 = default. */
   uint32_t spin_us;            /* ring thread busy polling after work, 20 */
   uint32_t nap_us;             /* naps after the spin, 50 */
   uint32_t naps;               /* naps before it sleeps on the doorbell, 20 */
   uint32_t pad0;

   const char *archive_path;    /* pipeline archive (kosm_host_pipeline.h);
                                   NULL: its default, "": none */
   kosm_host_retain_surface_fn retain_surface; /* NULL: SURFACE regions are
                                   refused (ABI 2) */
   /* From here on a caller may leave fields out: struct_size says how far
    * its structure goes, and what lies past it counts as 0. */
   kosm_host_show_fn show;      /* NULL: no display, the device page does not
                                   offer KOSM_FEATURE_DISPLAY */
   kosm_host_display_fn display; /* NULL (or no show): the device page does not
                                   offer KOSM_FEATURE_DISPLAY_ALL. With it,
                                   show takes a surface of any size. */
   uint64_t owned_scanout_flags; /* With show: KOSM_HOST_OWNED_SCANOUT_*.
                                   Omitted or zero: BGRA8 only. */
   kosm_host_show_wait_fn show_wait; /* Optional: enables KOSM_FEATURE_SHOW_WAIT
                                   and receives all K_SHOW calls with an
                                   optional retained MTLSharedEvent to wait on. */
   uint64_t hostmem_bytes;      /* Optional: BAR 2 host-memory window size in
                                   bytes; nonzero advertises
                                   KOSM_FEATURE_HOSTMEM_BAR and hostmem_bytes
                                   on the device page. */
};

/* struct_size of a caller that knows nothing after retain_surface. */
#define KOSM_HOST_CONFIG_SIZE_2 \
   (offsetof(struct kosm_host_config, retain_surface) + sizeof(void *))

struct kosm_host;

/* The interface version the dylib was built with (KOSM_HOST_ABI). */
uint32_t kosm_host_abi(void);

/* Fills the device page (caps, then version and magic, helper_state READY),
 * starts the ring thread. NULL on failure (no Metal device, a config the
 * dylib does not understand, a kernel block too small); the reason is
 * logged. */
struct kosm_host *kosm_host_start(const struct kosm_host_config *config);

/* Wakes the ring thread at once (as the doorbell would), e.g. after the
 * guest kernel resent SETUP. Safe from any thread. */
void kosm_host_kick(struct kosm_host *host);

/* The answer to a show callback: the surface's picture is on its way to the
 * screen (shown != 0) or nothing was shown for the record (shown == 0).
 * Writes the kernel block's shown_seq (it never goes back) and show_refused
 * and raises vector 2. Any thread, but not after kosm_host_stop() began. A
 * dylib without this symbol has no display: leave `show` NULL. */
void kosm_host_shown(struct kosm_host *host, uint64_t seq, int shown);

/* The display's mode list for a guest that took the display (protocol 1.8):
 * written into the kernel block, vector 2 raised. A mode is width | height
 * << 16 | hertz << 32, the first the window's size; at most KOSM_MODES_MOST
 * are taken. One caller at a time, not after kosm_host_stop() began. A dylib
 * without this symbol has no such display: leave `display` NULL. */
void kosm_host_modes(struct kosm_host *host, const uint64_t *modes,
                     uint32_t count);

/* A texture over a surface of the helper's own keeping (protocol 1.9: the
 * mapping id of a show callback has KOSM_SURFACE_OWN, bit 31), to read the
 * surface's picture through: the stored show format, 2D, shader read, on
 * the system's default Metal device. An id<MTLTexture> retained for the
 * caller (+1), or NULL if no such surface of that width, height and pitch is
 * kept. Any thread, between kosm_host_start() and kosm_host_stop(). The
 * texture holds the surface's pages: the guest's free of the surface is
 * answered only after the caller released it and Metal is done with every
 * command buffer that used it. A dylib without this symbol keeps no surfaces. */
void *kosm_host_own_surface_texture(struct kosm_host *host, uint32_t mapping_id,
                                    uint32_t width, uint32_t height,
                                    uint32_t pitch);

/* Optional custom IOSurface allocator for zero-copy helper-owned scanout
 * surfaces. Returns a retained IOSurfaceRef (+1) matching width, height,
 * pitch, format and size, or NULL to decline zero-copy for this surface. */
typedef void *(*kosm_host_surface_alloc_fn)(void *user, uint32_t width,
                                            uint32_t height, uint32_t pitch,
                                            uint32_t format, uint64_t size);

/* Installs (or clears when alloc == NULL) a custom IOSurface allocator for
 * scanout-eligible owned surfaces. Safe to call after kosm_host_start(). */
void kosm_host_set_surface_allocator(struct kosm_host *host,
                                     kosm_host_surface_alloc_fn alloc,
                                     void *user);

/* Returns a retained IOSurfaceRef (+1, caller CFReleases) backing an owned
 * surface when zero-copy scanout backing is active for mapping_id and matches
 * width, height and pitch; NULL if backed by guest RAM or not found. */
void *kosm_host_own_surface_iosurface(struct kosm_host *host,
                                      uint32_t mapping_id, uint32_t width,
                                      uint32_t height, uint32_t pitch);

/* The dylib's id<MTLDevice>, not retained: valid until kosm_host_stop(). */
void *kosm_host_metal_device(struct kosm_host *host);

/* Updates the device page's clock seqlock with a new counter_offset
 * (Mac counter - guest counter). Optional symbol; safe from any thread
 * between kosm_host_start() and kosm_host_stop(). */
void kosm_host_set_clock(struct kosm_host *host, int64_t counter_offset);

/* Stops the threads, lets running commits finish, releases every Metal
 * object, sets helper_state to KOSM_HELPER_GONE in the device page, calls
 * unmap for what is still mapped. The doorbell fd stays the caller's. */
void kosm_host_stop(struct kosm_host *host);

/* Optional Lens entry points (ABI 2). Any thread until stop begins. Changing
 * level leaves unread rows alone. Only pid gets deep measurements (0: all).
 * A commit keeps the level it began to be encoded with: its PART, PASS and
 * COMMIT rows come whole also after a switch to another level or pid, or off.
 * (If deep ends before its first pass is encoded, it is a light one.)
 * Off and light change nothing in what the GPU gets, with one exception: as
 * long as a commit with deep's samples runs, later ones of its queue get the
 * second barriers named below, whatever the level is by then.
 * Deep has up to 4 of the 32 counter heaps there are for the whole Mac. When
 * the guest is refused one, they go back, and deep measures no pass until it
 * is switched on anew. Those of commits that still run cannot: a guest that
 * wants the last 4 heaps in that moment is refused, and its context ends, as
 * without Lens with 32 taken.
 * Native Vulkan (Split-ICD) submits through a separate ICD. Its timeline
 * signals carry no Metal feedback, so it has no COMMIT or PASS rows here. */
#define KOSM_HOST_LENS_OFF   0u
#define KOSM_HOST_LENS_LIGHT 1u
#define KOSM_HOST_LENS_DEEP  2u
void kosm_host_lens_set(struct kosm_host *host, uint32_t level, uint32_t pid);

enum {
   KOSM_HOST_LENS_COMMIT = 1,
   KOSM_HOST_LENS_WAIT   = 2,
   KOSM_HOST_LENS_SHOW   = 3,
   KOSM_HOST_LENS_SHOWN  = 4,
   KOSM_HOST_LENS_SKIP   = 5,
   KOSM_HOST_LENS_PIPE   = 6,
   KOSM_HOST_LENS_PASS   = 7,
   KOSM_HOST_LENS_PART   = 8,
   KOSM_HOST_LENS_SURF   = 9,
};
enum {
   KOSM_HOST_LENS_SURF_WRITE = 1,
   KOSM_HOST_LENS_SURF_READ  = 2,
};
#define KOSM_HOST_LENS_SURF_IMPORTED (1u << 0)
#define KOSM_HOST_LENS_SURF_INFERRED (1u << 1)

enum {
   KOSM_HOST_LENS_SKIP_PIPELINE = 1,
   KOSM_HOST_LENS_SKIP_LIBRARY  = 2,
   KOSM_HOST_LENS_SKIP_GROUP    = 3,
   KOSM_HOST_LENS_SKIP_RENDER   = 4,
   KOSM_HOST_LENS_SKIP_MULTI    = 5,
   KOSM_HOST_LENS_SKIP_INSTANCE = 6,
};
enum {
   KOSM_HOST_LENS_RENDER = 1,   /* PASS and PIPE, low byte of what */
   KOSM_HOST_LENS_COMPUTE = 2,
   KOSM_HOST_LENS_MESH = 3,     /* PIPE only */
   KOSM_HOST_LENS_PIPE_FAILED = 1u << 8,
   KOSM_HOST_LENS_PIPE_WAIT = 1u << 9,
};

/* One PASS row is a physical render encoder (merged passes together, a new
 * encoder after resuming separately), or a group of guest dispatches: those
 * of one compute encoder between two points where the guest orders them. The
 * points are its begin, its end, each of the guest's barriers in it
 * (KOSM_BARRIER_ENCODER_STAGES) with dispatches on both sides, and each
 * precise timestamp of the guest's own. (From a context's first commit with a
 * timestamp in a compute encoder on, its barriers give none: ours there would
 * change what it measures.) Dispatches of one group may have run side by side:
 * nothing tells their times apart, and to measure each would put them in a
 * row. Copies, fills and builds of the guest's between the same points are in
 * the group's time, not in its count, also those a barrier keeps before its
 * dispatches. At most 256 rows per commit, 20 commits in flight. What has no
 * row counts as unmeasured. Where barriers are points, each of the guest's
 * queue barriers in a compute encoder gets a second of the same stages, which
 * its order needs then and which adds none. A point at a barrier costs the GPU
 * 0.5 to 5 us, the most between very short dispatches. Raw timestamp
 * boundaries can differ from Metal feedback by one GPU tick.
 * A group in which nothing ran, as of indirect dispatches without threadgroups,
 * has no time. It counts in the row of the next group of its encoder that has
 * one, or of the last, so indices may skip and MIXED may tell of a shader that
 * did nothing. In an encoder where nothing ran at all it counts as unmeasured.
 * No time of a row lies outside the submission its pass was in.
 * Bits of a PASS row's op (1 is not used): */
#define KOSM_HOST_LENS_PASS_MIXED  2u   /* dispatches with more than one shader */
#define KOSM_HOST_LENS_PASS_HELPER 4u   /* the time includes dispatches the helper added
                                           (multi draws, checks of instances) */

/* In what of a COMMIT and of a PART: Metal gave the GPU's end but no start.
 * t[3] is the best that is known: in deep the start of the submission's first
 * pass (COMMIT only), else the later of t[2] and the end of the queue's
 * watched work before it. That one may include a wait for an event, so
 * kosm_host_gpu_busy_percent() goes without it. */
#define KOSM_HOST_LENS_START_ESTIMATED (1u << 31)

/* 96 bytes. Times in ns on the mach_absolute_time clock, 0 if unknown.
 * Exactly one COMMIT per completed guest commit observed throughout. Its GPU
 * interval is the final Metal submission alone, shared by coalesced commits.
 * Each earlier part or synchronous prefix adds a PART with the same identity
 * and its own interval. Take the union of COMMIT and PART intervals per pid,
 * including across queues. Gaps between submissions need not be GPU work. */
struct kosm_host_lens_row {
   uint32_t kind;
   uint32_t pid;
   uint16_t ctx, queue;
   uint32_t open_serial;
   uint64_t commit_no;          /* SHOW, SHOWN: producer if known. WAIT: next consumer */
   uint64_t t[5];               /* COMMIT: read, encode, submit, GPU start, GPU end
                                   PART: [2..4] submit, GPU start, GPU end
                                   SURF: [0] encode
                                   WAIT, SHOW: [0] read. SHOWN, SKIP: [0] when
                                   (SHOW: only what was accepted)
                                   PIPE: queued, build start, build end, wait start, wait end
                                   PASS: [0] start, [1] vertex end (render), [2] end */
   uint64_t a, b;               /* COMMIT: error, render passes << 32 | dispatches
                                   PART: error, 0
                                   SURF: mapping id, generation assigned at write
                                   WAIT: producer ctx << 48 | queue << 32 | open_serial, commit
                                   SHOW, SHOWN: seq, mapping id (SHOW) or shown (SHOWN)
                                   SKIP: pipeline or library id if any, count
                                   PIPE: shader library hash, guest pipeline id
                                   PASS, render: last shader library hash, width << 48 | height << 32 | draws
                                   PASS, compute: shader library hash of the dispatch with the most
                                   threadgroups (indirect ones are not known and lose), dispatches */
   uint32_t what;               /* COMMIT: number of PARTs. PART: ordinal from 1
                                   Both: | START_ESTIMATED
                                   SURF: SURF_WRITE or SURF_READ
                                   SKIP: SKIP_*. PIPE: kind | PIPE_* bits
                                   PASS: kind | zero-based index in commit << 8 */
   uint32_t op;                 /* SKIP: record op. PASS: PASS_* bits
                                   SURF: SURF_IMPORTED and SURF_INFERRED bits
                                   COMMIT: of the render passes and dispatches in b, those
                                   in no PASS row though deep was to measure them */
   uint32_t pad[2];             /* 0 */
};
/* Takes up to most oldest rows in publication order. Concurrent readers
 * divide the rows. *lost, if requested, is the cumulative number overwritten. */
uint32_t kosm_host_lens_read(struct kosm_host *host, struct kosm_host_lens_row *rows,
                             uint32_t most, uint64_t *lost);

/* Counters for the helper's log and the scope tool; any time, any thread. */
struct kosm_host_stats {
   uint64_t passes;             /* ring thread passes */
   uint64_t sleeps;             /* times it slept on the doorbell */
   uint64_t doorbells;          /* wakes by the doorbell */
   uint64_t records;            /* context ring records decoded */
   uint64_t kernel_records;     /* kernel ring records */
   uint64_t stream_records;     /* stream records encoded */
   uint64_t commits;            /* COMMITs handed to encode threads */
   uint64_t completed;          /* commits whose completion was written */
   uint64_t irqs;               /* raise_irq calls */
   uint64_t refused;            /* contexts refused */
   uint64_t refusals;           /* non-fatal skips (draws of failed pipelines) */
   uint64_t contexts;           /* open now */
   uint64_t ring_cpu_ns;        /* the ring thread's CPU (user + system) */
   uint64_t encode_cpu_ns;      /* every encode thread's CPU, summed */
   uint64_t threads_cpu_ns;     /* every other thread of the dylib (feedback,
                                   creation workers), summed when known */
};
void kosm_host_stats(struct kosm_host *host, struct kosm_host_stats *out);

/* Percentage of one recent second covered by completed guest GPU work.
 * Negative until measured, or when the feedback history is incomplete. */
double kosm_host_gpu_busy_percent(struct kosm_host *host);

/* Telemetry for adaptive submit coalescing and conservative render-pass merging. */
struct kosm_host_refine_stats {
   uint64_t adaptive_flush_idle;
   uint64_t adaptive_coalesced_batches;
   uint64_t adaptive_max_batch;
   uint64_t rp_total;
   uint64_t rp_merged;
};
void kosm_host_refine_stats(struct kosm_host *host,
                            struct kosm_host_refine_stats *out);

/* What became of the pipelines the guest asked for, and what waiting for them
 * cost, since kosm_host_start(). Optional symbol; any time, any thread, until
 * kosm_host_stop() begins. */
struct kosm_host_pipeline_counts {
   uint64_t queued;             /* handed to the queue */
   uint64_t built;
   uint64_t refused;            /* by Metal: their draws are left out */
   uint64_t libraries_refused;
   uint64_t archive_hits;       /* built, and an opened archive had them */
   uint64_t build_ns;           /* builds, from handed to Metal to ended, summed */
   uint64_t build_max_ns;
   uint64_t waits;              /* times something had to wait for a build */
   uint64_t wait_ns;            /* those waits, summed */
   uint64_t wait_max_ns;
   uint64_t archive_open_ns;    /* checking and opening the store; 0 until done */
};
void kosm_host_pipeline_counts(struct kosm_host *host,
                               struct kosm_host_pipeline_counts *out);

/* Zero-copy video decode IOSurface binding (KOSM_FEATURE_VDEC_IOSURFACE).
 * FourCC matches DRM_FORMAT_NV12 ('NV12') and DRM_FORMAT_P010 ('P010'). */
#define KOSM_VDEC_FMT_NV12 0x3231564eu
#define KOSM_VDEC_FMT_P010 0x30313050u

struct kosm_host_vdec_info {
   uint32_t surface_id;       /* KOSM_SURFACE_OWN | (KOSM_VDEC_SURFACE_BASE + slot) */
   uint32_t width;
   uint32_t height;
   uint32_t fourcc;           /* KOSM_VDEC_FMT_NV12 or KOSM_VDEC_FMT_P010 */
   uint32_t plane_count;      /* 2 */
   uint32_t y_stride;
   uint32_t uv_stride;
   uint32_t iosurface_id;
   uint64_t pts;
};

/* Binds a hardware-decoded IOSurfaceRef into the vdec surface slot named by
 * surface_id (either raw 16000..16031 or with KOSM_SURFACE_OWN set). Retains
 * the IOSurface, increments its use count, and creates zero-copy read-only
 * Metal textures for its Y and UV planes. host may be NULL to bind into the
 * process-wide device registry shared with kosm_host instances. Returns 0 on
 * success, negative errno-like code on error. */
int kosm_host_vdec_bind_iosurface(struct kosm_host *host, uint32_t surface_id,
                                  void *iosurface_ref, uint32_t width,
                                  uint32_t height, uint32_t fourcc,
                                  uint64_t pts);

/* Unbinds surface_id, dropping the table's reference to the IOSurface and its
 * cached Metal textures. Existing MTLTextures held by callers stay valid until
 * released. Returns 0 on success, negative if not bound. */
int kosm_host_vdec_unbind_iosurface(struct kosm_host *host, uint32_t surface_id);

/* Returns a retained (+1) id<MTLTexture> for a bound vdec surface:
 *   plane == 0: Y plane (R8Unorm for NV12, R16Unorm for P010), ShaderRead
 *   plane == 1: UV plane (RG8Unorm for NV12, RG16Unorm for P010), ShaderRead
 *   plane == 2: GPU-converted BGRA8Unorm texture (BT.709 video range, zero CPU copy)
 * Caller releases with CFRelease / mtl_release. Returns NULL if absent. */
void *kosm_host_vdec_plane_texture(struct kosm_host *host, uint32_t surface_id,
                                   uint32_t plane);

/* Copies metadata for a bound vdec surface into *out. Returns 0 on success. */
int kosm_host_vdec_query(struct kosm_host *host, uint32_t surface_id,
                         struct kosm_host_vdec_info *out);

/* Number of currently bound vdec IOSurface slots (for diagnostics/leak checks). */
uint32_t kosm_host_vdec_count(struct kosm_host *host);

#ifdef __cplusplus
}
#endif

#endif /* KOSM_HOST_H */
