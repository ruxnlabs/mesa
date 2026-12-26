// SPDX-License-Identifier: MIT
//
// The private data of ruxnwddm's escapes, shared by the driver and
// wddmtool. A program reaches the driver with D3DKMTEscape on the adapter;
// the private data starts with this header and the driver answers in the
// same buffer. Nothing here is a stable interface yet.

#ifndef RUXNWDDM_ESCAPE_H
#define RUXNWDDM_ESCAPE_H

// The task controls' structures. In user mode their codes need winioctl.h.
#ifndef _KERNEL_MODE
#include <winioctl.h>
#endif
#include "ruxnpvg_ioctl.h"

// "RXWD", so that a stray escape from another program is refused.
#define RUXNWDDM_ESCAPE_MAGIC		0x44575852u
#define RUXNWDDM_ESCAPE_VERSION		1

// What the escape asks.
#define RUXNWDDM_ESCAPE_INFO		1	// the counters below, no device access
#define RUXNWDDM_ESCAPE_RING_START	2	// turn the first ring on (not at start)
#define RUXNWDDM_ESCAPE_RING_NOP	3	// send count command 30s, each waited for
#define RUXNWDDM_ESCAPE_UMD_NOTE	4	// the user-mode driver reports an event
#define RUXNWDDM_ESCAPE_PVG		5	// one of ruxnpvg's task controls (pvg_client.c)
#define RUXNWDDM_ESCAPE_PVG_INFO	6	// the tasks', surfaces' and display's counters
#define RUXNWDDM_ESCAPE_BLT_DEST	7	// where this process's blt presents of a surface go
#define RUXNWDDM_ESCAPE_ALLOCATIONS	8	// the live allocations, made and opened (alloc_list.c)
#define RUXNWDDM_ESCAPE_LOG		9	// a line of a process that cannot write a log (klog.c)
#define RUXNWDDM_ESCAPE_LOG_READ	10	// those lines read back; administrators only
#define RUXNWDDM_ESCAPE_MY_SURFACES	11	// live surface tokens of the calling process (alloc_list.c)
#define RUXNWDDM_ESCAPE_CHILD_RINGS	12	// active child rings and their unstamped jobs; administrators only
#define RUXNWDDM_ESCAPE_KOSM_INFO	13	// Kosmodrom BAR 4 & kernel transport counters
#define RUXNWDDM_ESCAPE_KOSM_OPEN	14	// open Kosmodrom context + map blocks/doorbell
#define RUXNWDDM_ESCAPE_KOSM_REGION	15	// allocate/import GUEST or SURFACE Kosmodrom region
#define RUXNWDDM_ESCAPE_KOSM_REGION_FREE 16	// release a Kosmodrom region
#define RUXNWDDM_ESCAPE_KOSM_WAIT	17	// wait on queue/event/compl/values_seq/consumed
#define RUXNWDDM_ESCAPE_KOSM_EVENT_BIND	18	// bind a Win32 event HANDLE to a queue commit or event slot
#define RUXNWDDM_ESCAPE_KOSM_CLOSE	19	// close the calling device's Kosmodrom context
#define RUXNWDDM_ESCAPE_KOSM_DOORBELL	20	// kernel-side BAR 4 doorbell ring fallback
#define RUXNWDDM_ESCAPE_VIDEO		21	// video_request and inline data (vdec_request.h)
#define RUXNWDDM_ESCAPE_KOSM_SURFACE_COMMIT 22	// record producer commit_no on a surface for K_SHOW wait

// What the user-mode driver reports: which event (UMD_NOTE_* in umd.h), a
// value, and the process it happened in. Kept as counters and last values.
#define RUXNWDDM_UMD_NOTES		8

struct ruxnwddm_escape_header {
	unsigned int magic;
	unsigned int version;
	unsigned int command;
	unsigned int status;		// the driver's NTSTATUS for this escape
};

// Where the desktop's pixels go. Every way is a CPU copy for now: the
// display-only driver model hands the driver a picture in system memory.
#define RUXNWDDM_SCANOUT_NONE		0
#define RUXNWDDM_SCANOUT_POST		1	// the framebuffer Windows handed over
#define RUXNWDDM_SCANOUT_EFB		2	// the early framebuffer found by its registers

struct ruxnwddm_escape_info {
	struct ruxnwddm_escape_header header;
	unsigned int driver_version;	// 0xMMmmpppp
	unsigned int scanout;		// RUXNWDDM_SCANOUT_*
	unsigned int post_status;	// what DxgkCbAcquirePostDisplayOwnership returned
	unsigned int post_width, post_height, post_pitch, post_format;
	unsigned long long post_address;
	unsigned int width, height, pitch;	// the mode in use
	unsigned int efb_page, efb_bytes, efb_depth, efb_mode;	// the bank as read at start
	unsigned int bar0_length, bar2_length;
	unsigned int interrupt_messages;
	unsigned int source_visible;
	unsigned int commits;		// CommitVidPn calls that set a mode
	unsigned int power_state;	// DEVICE_POWER_STATE of the adapter
	unsigned long long presents;	// PresentDisplayOnly calls
	unsigned long long presents_skipped;	// while not visible or not set up
	unsigned long long moves, dirty_rects;
	unsigned long long bytes_copied;
	unsigned long long irq_taken, irq_done, irq_events, irq_faults, irq_empty, irq_other;
	unsigned int ring_on, ring_version;
	unsigned long long ring_sent, ring_late, ring_refused;
	// The full driver's (milestone 2), zero for the display-only one.
	unsigned int model;		// 1 display-only, 2 full
	unsigned int vsync_enabled;
	unsigned long long devices, contexts, processes;
	unsigned long long allocations, allocations_freed, primaries;
	unsigned long long submits, paging_submits, paging_ops, paging_skipped;
	unsigned long long fences_written, fences_lost, kernel_presents;
	unsigned long long flips, vsyncs;
	unsigned int umd_count[RUXNWDDM_UMD_NOTES];
	unsigned int umd_value[RUXNWDDM_UMD_NOTES];
	unsigned int umd_process[RUXNWDDM_UMD_NOTES];
};

struct ruxnwddm_escape_ring {
	struct ruxnwddm_escape_header header;
	unsigned int count;		// in: commands to send, 1 to 100000
	unsigned int sent;		// out: how many went through
	unsigned int late;		// out: found by looking, not by interrupt
	unsigned int first_error;	// out: the first failure's NTSTATUS, or 0
	unsigned long long microseconds;	// out: time taken
};


struct ruxnwddm_escape_note {
	struct ruxnwddm_escape_header header;
	unsigned int what;
	unsigned int value;
	unsigned int process;
	unsigned int reserved;
};

// Where the kernel's blt presents of one of this process's surfaces went:
// the compositor's surface for the window (blt_present.c), so that the
// user-mode driver copies into it on the device (umd_blt.c).
struct ruxnwddm_escape_blt_dest {
	struct ruxnwddm_escape_header header;
	unsigned long long src_token;	// in: the presented surface's token
	unsigned long long dst_token;	// out: 0 if no blt of it was seen
	unsigned int width, height, format;	// out: the destination's
	unsigned int reserved;
};

// A task control of ruxnpvg's (RUXNPVG_IOCTL_* of ruxnpvg_ioctl.h), sent on
// a kernel device the program made on our adapter. data holds the
// control's input, in_length bytes of it; the driver writes the control's
// output over it and says how long it is. The private data's size is this
// structure's and capacity's together. The control's own NTSTATUS comes
// back in header.status.
struct ruxnwddm_escape_pvg {
	struct ruxnwddm_escape_header header;
	unsigned int code;		// in: RUXNPVG_IOCTL_*
	unsigned int in_length;		// in
	unsigned int out_length;	// out
	unsigned int capacity;		// in: bytes of data
	unsigned char data[];
};

// The counters ruxnpvg's TASK_INFO and DISPLAY_INFO gave, and what the
// flips did with surfaces.
#define RUXNWDDM_SUBMIT_PROCESSES	32
#define RUXNWDDM_IMAGE_NAME		16	// as the kernel keeps it, 15 characters

struct ruxnwddm_escape_child_stats {
	unsigned long long queue_calls, queue_stalled, space_waits, space_us, space_max_us;
	unsigned long long lock_waits, lock_us, wait_calls, wait_us, wait_max_us;
	unsigned long long irq_children, irq_stamps, irq_first_qpc, irq_last_qpc;
	unsigned long long latency[7];
	unsigned long long latency_max_us, qpc_frequency;
};

struct ruxnwddm_escape_pvg_info {
	struct ruxnwddm_escape_header header;
	struct ruxnpvg_task_info tasks;
	struct ruxnpvg_display_info display;
	unsigned long long flips_shown;		// flips turned into a swap of a surface
	unsigned long long flips_copied;	// flips of a primary with no surface (stepping stone)
	unsigned long long flip_failures;	// swaps that failed
	unsigned long long surface_allocations;	// allocations made over a surface
	unsigned long long surface_imports_failed;
	unsigned long long present_flips, present_blts, present_to_primary;	// kernel presents by kind
	unsigned int shown_surface_pid;		// the process whose surface was shown last
	unsigned int efb_marked;		// the early framebuffer was painted the marker colour
	// Timing of the vertical blank and the swaps, by KeQueryPerformanceCounter
	// (counts in qpc_frequency a second); buckets as in full.h.
	long long first_vsync, last_vsync, first_swap, last_swap, qpc_frequency;
	unsigned long long vsyncs, flips;
	unsigned long long vsync_gaps[4];	// <12, <20, <28, more ms
	unsigned long long swap_times[5];	// <2, <4, <8, <16, more ms
	unsigned long long swap_most_us, superseded;
	unsigned int high_res_vsync;
	// Power cycles: a resume may come back on a new device (app3), after
	// which the mapper is told of its ring again (mapper_started grows).
	unsigned long long power_downs, power_ups, mapper_power_downs, mapper_started;
	unsigned long long flip_failures_before_power_up;
	// Submits (command 67) by the process that sent them: the first
	// RUXNWDDM_SUBMIT_PROCESSES processes to submit, with how many went
	// through and how many the device refused.
	unsigned int submit_pid[RUXNWDDM_SUBMIT_PROCESSES];
	unsigned int submit_done[RUXNWDDM_SUBMIT_PROCESSES];
	unsigned int submit_refused[RUXNWDDM_SUBMIT_PROCESSES];
	char submit_image[RUXNWDDM_SUBMIT_PROCESSES][RUXNWDDM_IMAGE_NAME];
	// The child rings' waits and delays (RUXNWDDM_CHILD_STATS, ruxnwddm.h).
	struct ruxnwddm_escape_child_stats child;
	// The child rings' wakes (ring_wake.c): wakes by the waiters they
	// found (none, 1, 2, 3, 4 or more), sleeps, and sleeps whose
	// safety-net timeout found the condition already true (a missed wake
	// or a late interrupt), with the time slept; for stamps and for room.
	unsigned long long wake_none, wake_waiters[4];
	unsigned long long wake_sleeps, wake_missed, wake_missed_us;
	unsigned long long wake_space_missed, wake_space_missed_us;
};

// RUXNWDDM_ESCAPE_ALLOCATIONS: the first RUXNWDDM_ALLOCATIONS_MOST live
// allocations, made ones (opener 0) and opened copies (opener set).
#define RUXNWDDM_ALLOCATIONS_MOST	512

struct ruxnwddm_escape_allocation {
	unsigned int process;		// the maker, or for a copy the opener
	unsigned int opened;		// 1 for a copy a device opened
	unsigned int flags, format, width, height;
	unsigned int surface_holders;	// of the surface it holds, 0 if none
	unsigned int reserved;
	unsigned long long surface_token;
};

struct ruxnwddm_escape_allocations {
	struct ruxnwddm_escape_header header;
	unsigned int live, returned;
	struct ruxnwddm_escape_allocation list[RUXNWDDM_ALLOCATIONS_MOST];
};

// RUXNWDDM_ESCAPE_LOG: one line, kept with its process id while
// Parameters\SandboxLog is 1; STATUS_NOT_SUPPORTED in the status when not,
// after which the sender stops sending.
struct ruxnwddm_escape_log {
	struct ruxnwddm_escape_header header;
	unsigned int length;
	unsigned int reserved;
	char text[496];
};

// RUXNWDDM_ESCAPE_LOG_READ: what was written after byte `from` of the log
// (or from the oldest byte kept), `length` bytes of it, and how many bytes
// were ever written.
struct ruxnwddm_escape_log_read {
	struct ruxnwddm_escape_header header;
	unsigned long long from;
	unsigned long long total;
	unsigned int length;
	unsigned int reserved;
	char text[8192];
};

// RUXNWDDM_ESCAPE_MY_SURFACES: live surface-backed allocations created by
// the calling process itself (sandbox-safe, not opened copies), in creation
// order (newest RUXNWDDM_MY_SURFACES_MOST entries if more than that live).
#define RUXNWDDM_MY_SURFACES_MOST	64

struct ruxnwddm_my_surface {
	unsigned long long surface_token;
	unsigned int width, height, format, flags;
};

struct ruxnwddm_escape_my_surfaces {
	struct ruxnwddm_escape_header header;
	unsigned int total;		// total matching live surfaces of this process
	unsigned int count;		// returned entries in entries[]
	struct ruxnwddm_my_surface entries[RUXNWDDM_MY_SURFACES_MOST];
};

// RUXNWDDM_ESCAPE_CHILD_RINGS: live child rings, their descriptors, stamp
// cells, and up to 8 unstamped jobs each (ring_child_stats.c).
struct ruxnwddm_escape_child_job {
	unsigned long long stamp;
	unsigned int start;
	unsigned int length;
	unsigned int words[6];
};

struct ruxnwddm_escape_child_ring {
	unsigned int id;
	unsigned int written;
	unsigned int desc[5];
	unsigned int cell_stamp;
	unsigned long long last_stamp;
	unsigned long long completed_stamp;
	unsigned int irq_stamp;
	unsigned int resumed_at;
	unsigned long long refusal_count;
	unsigned int job_count;
	unsigned int reserved;
	struct ruxnwddm_escape_child_job jobs[8];
};

struct ruxnwddm_escape_child_rings {
	struct ruxnwddm_escape_header header;
	unsigned int ring0_written;
	unsigned int ring0_waited;
	unsigned int ring0_last_stamp;
	unsigned int ring0_irq_stamp;
	unsigned int ring0_cell;
	unsigned int count;
	struct ruxnwddm_escape_child_ring rings[63];
};

// Kosmodrom BAR 4 bypass escapes (pvg_kosm.c / pvg_kosm_ctx.c / pvg_kosm_wait.c).
// Fixed-width 32/64-bit fields only so ARM64, ARM64EC, and x86 WoW64 match.
struct ruxnwddm_escape_kosm_info {
	struct ruxnwddm_escape_header header;
	unsigned int ready;
	unsigned int helper_gone;
	unsigned int helper_version;
	unsigned int helper_epoch;
	unsigned int bar4_length;
	unsigned int interrupt_messages;
	unsigned long long pool_bytes;
	unsigned long long pool_used_bytes;
	unsigned int contexts_open;
	unsigned int pad0;
	unsigned long long kring_head;
	unsigned long long kring_tail;
	unsigned long long irqs;
	unsigned long long woken;
	unsigned long long waits;
	unsigned long long slept;
	unsigned long long timeouts;
	unsigned long long doorbells;
	unsigned long long regions;
	unsigned long long region_bytes;
	unsigned long long region_fails;
	unsigned long long kring_records;
	unsigned long long kring_room_waits;
	unsigned long long event_binds;
	unsigned long long event_signalled;
};

struct ruxnwddm_escape_kosm_open {
	struct ruxnwddm_escape_header header;
	unsigned int version;		// in: caller's KOSM_VERSION; out: agreed
	unsigned int flags;		// in: 0
	unsigned int queues;		// in/out
	unsigned int ring_size;		// in/out
	unsigned int values_count;	// in/out
	unsigned int events_count;	// in/out
	unsigned int compl_count;	// in/out
	unsigned int regions_count;	// out
	unsigned int ctx_index;		// out
	unsigned int block_size;	// out
	unsigned long long block_va;	// out: RW user mapping of context block
	unsigned long long device_va;	// out: RO user mapping of device page
	unsigned long long device_size;	// out
	unsigned long long doorbell_va;	// out: WO user mapping of doorbell (0 -> use escape)
	unsigned int open_serial;	// out: context generation for cross-context/display GPU waits
	unsigned int pad_open;
};

struct ruxnwddm_escape_kosm_region {
	struct ruxnwddm_escape_header header;
	unsigned long long size;	// in (GUEST); 0 in / bytes out (SURFACE)
	unsigned int kind;		// in: KOSM_REGION_GUEST or KOSM_REGION_SURFACE
	unsigned int flags;		// in: KOSM_REGION_*
	unsigned int surface_handle;	// in: SURFACE (when not IMPORTED)
	unsigned int surface_format;	// in: SURFACE optional Metal pixel format (0 = default)
	unsigned long long surface_token;	// in: SURFACE with KOSM_REGION_IMPORTED
	unsigned int region;		// out: 1..regions_count-1
	unsigned int serial;		// out
	unsigned long long user_va;	// out (GUEST only)
	unsigned int width;		// out (SURFACE only)
	unsigned int height;		// out (SURFACE only)
	unsigned int pitch;		// out (SURFACE only)
	unsigned int pad1;
};

struct ruxnwddm_escape_kosm_region_free {
	struct ruxnwddm_escape_header header;
	unsigned int region;
	unsigned int serial;
};

struct ruxnwddm_escape_kosm_wait {
	struct ruxnwddm_escape_header header;
	unsigned int what;		// KOSM_WAIT_*
	unsigned int index;		// queue or event index
	unsigned long long value;
	long long timeout_ns;		// relative; <= 0 polls once
	unsigned long long seen;	// out
};

struct ruxnwddm_escape_kosm_event_bind {
	struct ruxnwddm_escape_header header;
	unsigned int what;		// KOSM_WAIT_QUEUE or KOSM_WAIT_EVENT
	unsigned int index;
	unsigned long long value;
	unsigned long long event_handle;	// Win32 Event HANDLE
};

struct ruxnwddm_escape_kosm_close {
	struct ruxnwddm_escape_header header;
};

struct ruxnwddm_escape_kosm_doorbell {
	struct ruxnwddm_escape_header header;
};

struct ruxnwddm_escape_kosm_surface_commit {
	struct ruxnwddm_escape_header header;
	unsigned long long surface_token;	// in: exported surface token
	unsigned long long commit_no;		// in: producer commit_no on this context
	unsigned int queue;			// in: producer queue index (0)
	unsigned int pad;
};

#endif
