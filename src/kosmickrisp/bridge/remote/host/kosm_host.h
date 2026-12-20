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
 * GUESTHOUSE_KOSM_MAP_ASYNC=1 enables one mapping worker for data regions
 * of 8 MiB and above. The ring thread still publishes the GPU addresses
 * and residency changes before decoding the affected context. Surfaces,
 * record dumps and requests that do not fit the queue stay synchronous.
 *
 * GUESTHOUSE_KOSM_PIPE_ASYNC (default 1; set 0 to disable) offloads library
 * compilation cache misses and dependent function/pipeline creation to a
 * dedicated worker pool so the ring thread, display flips and other contexts
 * are not stalled during shader compilation.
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

#ifdef __cplusplus
}
#endif

#endif /* KOSM_HOST_H */
