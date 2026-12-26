/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom, Windows guest side: WSI surface/fence shims matching
 * kosm_guest_wsi.h, plus cross-process Local\RuxnSurfSync2 v2 GPU-to-GPU
 * synchronization with DWM / ruxnwddm so Vulkan swapchain acquires wait on
 * DWM's read commits via KOSM_OP_QUEUE_WAIT_CTX and presents publish Vulkan's
 * real Kosmodrom context tuple.
 */

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "kosm_guest.h"
#include "kosm_guest_wsi.h"

#include <errno.h>
#include <stddef.h>
#include <string.h>

/* Matches guest/drivers/windows-pvg/ruxnwddm/umd_surfsync.c (SURFSYNC_VERSION 2). */
#define SURFSYNC_MAGIC      0x53465352u
#define SURFSYNC_VERSION    2u
#define SURFSYNC_SLOTS      128u
#define SURFSYNC_READ_MASK  0x0000FFFFL
#define SURFSYNC_WRITE_MASK 0x7FFF0000L
#define SURFSYNC_RECLAIM_MS 2000u

struct surfsync_slot {
   volatile LONG64 token;        /*  0: surface_token (0 = unused) */
   volatile LONG state;          /*  8: CPU-fallback bits 0..15 readers, 16..30 writers */
   volatile LONG read_pid;       /* 12: last reader PID */
   volatile LONG write_pid;      /* 16: last writer PID */
   volatile ULONG read_ms;       /* 20 */
   volatile ULONG write_ms;      /* 24 */
   volatile ULONG last_ms;       /* 28 */
   volatile LONG gpu_pending;    /* 32: uncommitted GPU frames (same bit mask as state) */
   ULONG reserved[7];            /* 36..63 */
   volatile LONG gpu_seq;        /* 64: odd while updating writer/reader tuple */
   ULONG write_ctx;              /* 68 */
   ULONG write_serial;           /* 72 */
   ULONG write_epoch;            /* 76 */
   ULONG64 write_commit;         /* 80 */
   ULONG read_ctx;               /* 88 */
   ULONG read_serial;            /* 92 */
   ULONG read_epoch;             /* 96 */
   ULONG gpu_pad0;               /* 100 */
   ULONG64 read_commit;          /* 104 */
   volatile LONG gpu_owner_pid;  /* 112 */
   ULONG write_queue;            /* 116 */
   ULONG read_queue;             /* 120 */
   ULONG gpu_reserved;           /* 124 */
};

struct surfsync_table {
   volatile ULONG magic;         /*  0 */
   ULONG version;                /*  4 */
   volatile LONG read_begins;    /*  8 */
   volatile LONG read_waits;     /* 12 */
   volatile LONG write_begins;   /* 16 */
   volatile LONG write_waits;    /* 20 */
   volatile LONG timeouts;       /* 24 */
   volatile LONG stale_clears;   /* 28 */
   volatile LONG gpu_read_waits; /* 32 */
   volatile LONG gpu_write_waits;/* 36 */
   volatile LONG gpu_show_marks; /* 40 */
   ULONG reserved[5];            /* 44..63 */
   struct surfsync_slot slots[SURFSYNC_SLOTS];
};

_Static_assert(sizeof(struct surfsync_slot) == 128, "surfsync_slot size");
_Static_assert(offsetof(struct surfsync_table, slots) == 64, "surfsync_table layout");

typedef BOOL(WINAPI *PFN_CONVERT_SDDL)(LPCWSTR, DWORD, PSECURITY_DESCRIPTOR *, PULONG);

static INIT_ONCE ss_once = INIT_ONCE_STATIC_INIT;
static struct surfsync_table *ss_table;
static LONG ss_ready;
static LONG ss_gpu_disabled;
static LONG ss_my_pid;
static LONG64 ss_spin_ticks;
static LONG64 ss_timeout_ticks;

static LONG64
ss_qpc_now(void)
{
   LARGE_INTEGER q;
   QueryPerformanceCounter(&q);
   return q.QuadPart;
}

static BOOL
ss_process_dead(LONG pid)
{
   if (pid <= 0)
      return TRUE;
   HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD)pid);
   if (!h)
      return GetLastError() == ERROR_INVALID_PARAMETER;
   DWORD code = 0;
   BOOL dead = GetExitCodeProcess(h, &code) && code != STILL_ACTIVE;
   CloseHandle(h);
   return dead;
}

static void
ss_wait_pause(LONG64 start, UINT *spins)
{
   if (*spins < 64) {
      (*spins)++;
      YieldProcessor();
   } else if (ss_qpc_now() - start < ss_spin_ticks) {
      SwitchToThread();
   } else {
      Sleep(1);
   }
}

static HANDLE
ss_open_or_create_section(void)
{
   static const WCHAR name[] = L"Local\\RuxnSurfSync2";
   static const WCHAR sddl[] = L"D:(A;;GA;;;WD)(A;;GA;;;AC)S:(ML;;NW;;;LW)";
   HANDLE h = OpenFileMappingW(FILE_MAP_ALL_ACCESS, FALSE, name);
   if (h)
      return h;

   HMODULE adv = LoadLibraryA("advapi32.dll");
   PFN_CONVERT_SDDL conv =
      adv ? (PFN_CONVERT_SDDL)(void *)GetProcAddress(
               adv, "ConvertStringSecurityDescriptorToSecurityDescriptorW")
          : NULL;
   if (conv) {
      PSECURITY_DESCRIPTOR sd = NULL;
      if (conv(sddl, 1 /* SDDL_REVISION_1 */, &sd, NULL)) {
         SECURITY_ATTRIBUTES sa = {
            .nLength = sizeof(sa),
            .lpSecurityDescriptor = sd,
            .bInheritHandle = FALSE,
         };
         h = CreateFileMappingW(INVALID_HANDLE_VALUE, &sa, PAGE_READWRITE, 0,
                                (DWORD)sizeof(struct surfsync_table), name);
         LocalFree(sd);
      }
   }
   if (adv)
      FreeLibrary(adv);
   if (!h)
      h = OpenFileMappingW(FILE_MAP_ALL_ACCESS, FALSE, name);
   if (!h)
      h = CreateFileMappingW(INVALID_HANDLE_VALUE, NULL, PAGE_READWRITE, 0,
                             (DWORD)sizeof(struct surfsync_table), name);
   return h;
}

static BOOL CALLBACK
ss_init(INIT_ONCE *once, void *arg, void **ctx)
{
   (void)once;
   (void)arg;
   (void)ctx;
   char env[4];
   if (GetEnvironmentVariableA("RUXNUMD_SURFSYNC", env, sizeof(env)) == 1 &&
       env[0] == '0') {
      __atomic_store_n(&ss_ready, 1, __ATOMIC_RELEASE);
      return TRUE;
   }
   if (GetEnvironmentVariableA("RUXNUMD_GPU_SURFSYNC", env, sizeof(env)) == 1 &&
       env[0] == '0')
      __atomic_store_n(&ss_gpu_disabled, 1, __ATOMIC_RELEASE);

   ss_my_pid = (LONG)GetCurrentProcessId();
   LARGE_INTEGER freq;
   QueryPerformanceFrequency(&freq);
   ss_spin_ticks = freq.QuadPart >> 10;
   ss_timeout_ticks = freq.QuadPart >> 4;
   if (ss_spin_ticks < 1)
      ss_spin_ticks = 1;
   if (ss_timeout_ticks < 1)
      ss_timeout_ticks = 1;

   HANDLE sec = ss_open_or_create_section();
   if (!sec) {
      __atomic_store_n(&ss_ready, 1, __ATOMIC_RELEASE);
      return TRUE;
   }
   struct surfsync_table *t = (struct surfsync_table *)MapViewOfFile(
      sec, FILE_MAP_ALL_ACCESS, 0, 0, sizeof(struct surfsync_table));
   if (!t) {
      CloseHandle(sec);
      __atomic_store_n(&ss_ready, 1, __ATOMIC_RELEASE);
      return TRUE;
   }
   if (__atomic_load_n(&t->magic, __ATOMIC_ACQUIRE) != SURFSYNC_MAGIC) {
      t->version = SURFSYNC_VERSION;
      __atomic_store_n(&t->magic, SURFSYNC_MAGIC, __ATOMIC_RELEASE);
   }
   ss_table = t;
   __atomic_store_n(&ss_ready, 1, __ATOMIC_RELEASE);
   return TRUE;
}

static struct surfsync_table *
ss_table_get(void)
{
   if (!__atomic_load_n(&ss_ready, __ATOMIC_ACQUIRE))
      InitOnceExecuteOnce(&ss_once, ss_init, NULL, NULL);
   return ss_table;
}

static BOOL
ss_slot_gpu_try_lock(struct surfsync_table *t, struct surfsync_slot *s)
{
   LONG64 start = 0;
   UINT spins = 0;
   for (;;) {
      LONG cur = __atomic_load_n(&s->gpu_seq, __ATOMIC_ACQUIRE);
      if ((cur & 1) == 0) {
         if (InterlockedCompareExchange(&s->gpu_seq, cur + 1, cur) == cur) {
            __atomic_store_n(&s->gpu_owner_pid, ss_my_pid, __ATOMIC_RELEASE);
            return TRUE;
         }
         continue;
      }
      if (spins == 0)
         start = ss_qpc_now();
      if (spins < 64) {
         spins++;
         YieldProcessor();
         continue;
      }
      if (ss_qpc_now() - start < ss_spin_ticks) {
         SwitchToThread();
         continue;
      }
      if (ss_process_dead(__atomic_load_n(&s->gpu_owner_pid, __ATOMIC_ACQUIRE))) {
         if (InterlockedCompareExchange(&s->gpu_seq, cur + 2, cur) == cur) {
            __atomic_store_n(&s->gpu_owner_pid, ss_my_pid, __ATOMIC_RELEASE);
            if (t)
               InterlockedIncrement(&t->stale_clears);
            return TRUE;
         }
         continue;
      }
      return FALSE;
   }
}

static void
ss_slot_gpu_unlock(struct surfsync_slot *s)
{
   __atomic_store_n(&s->gpu_owner_pid, 0, __ATOMIC_RELEASE);
   __atomic_fetch_add(&s->gpu_seq, 1, __ATOMIC_RELEASE);
}

static void
ss_slot_clear_gpu(struct surfsync_table *t, struct surfsync_slot *s)
{
   if (!ss_slot_gpu_try_lock(t, s))
      return;
   s->write_ctx = s->write_serial = s->write_epoch = s->write_queue = 0;
   s->write_commit = 0;
   s->read_ctx = s->read_serial = s->read_epoch = s->read_queue = 0;
   s->read_commit = 0;
   ss_slot_gpu_unlock(s);
}

static struct surfsync_slot *
ss_find_slot(struct surfsync_table *t, uint64_t token, BOOL create)
{
   UINT start = (UINT)((token ^ (token >> 16) ^ (token >> 32)) & (SURFSYNC_SLOTS - 1));
   for (UINT i = 0; i < SURFSYNC_SLOTS; i++) {
      struct surfsync_slot *s = &t->slots[(start + i) & (SURFSYNC_SLOTS - 1)];
      if ((uint64_t)InterlockedCompareExchange64(&s->token, 0, 0) == token)
         return s;
   }
   if (!create)
      return NULL;
   DWORD now = GetTickCount();
   for (UINT i = 0; i < SURFSYNC_SLOTS; i++) {
      struct surfsync_slot *s = &t->slots[(start + i) & (SURFSYNC_SLOTS - 1)];
      LONG64 cur = InterlockedCompareExchange64(&s->token, 0, 0);
      if (cur == (LONG64)token)
         return s;
      if (cur == 0) {
         if (InterlockedCompareExchange64(&s->token, (LONG64)token, 0) == 0) {
            __atomic_store_n(&s->gpu_pending, 0, __ATOMIC_RELEASE);
            ss_slot_clear_gpu(t, s);
            s->last_ms = now ? now : 1;
            return s;
         }
         if ((uint64_t)InterlockedCompareExchange64(&s->token, 0, 0) == token)
            return s;
      } else if (InterlockedCompareExchange(&s->state, 0, 0) == 0 &&
                 __atomic_load_n(&s->gpu_pending, __ATOMIC_ACQUIRE) == 0 &&
                 s->last_ms != 0 &&
                 (DWORD)(now - s->last_ms) >= SURFSYNC_RECLAIM_MS) {
         if (InterlockedCompareExchange64(&s->token, (LONG64)token, cur) == cur) {
            ss_slot_clear_gpu(t, s);
            s->last_ms = now ? now : 1;
            return s;
         }
      }
   }
   return NULL;
}

static bool
ss_slot_read_reader(struct surfsync_slot *s, uint32_t *ctx, uint32_t *queue,
                    uint32_t *serial, uint32_t *epoch, uint64_t *commit)
{
   for (UINT tries = 0; tries < 8; tries++) {
      LONG seq1 = __atomic_load_n(&s->gpu_seq, __ATOMIC_ACQUIRE);
      if (seq1 & 1) {
         YieldProcessor();
         continue;
      }
      *ctx = s->read_ctx;
      *queue = s->read_queue;
      *serial = s->read_serial;
      *epoch = s->read_epoch;
      *commit = s->read_commit;
      __atomic_thread_fence(__ATOMIC_ACQUIRE);
      if (__atomic_load_n(&s->gpu_seq, __ATOMIC_RELAXED) == seq1)
         return *commit != 0 && *serial != 0;
   }
   return false;
}

bool
kosm_wsi_win_surfsync_acquire(struct kosm_kernel *k, uint64_t surface_token,
                              uint32_t *prod_ctx, uint32_t *prod_queue,
                              uint32_t *prod_serial, uint64_t *prod_commit)
{
   if (!k || !surface_token || !k->page || !k->open_serial)
      return false;
   if (__atomic_load_n(&ss_gpu_disabled, __ATOMIC_ACQUIRE))
      return false;
   if (!(k->page->caps.features & KOSM_FEATURE_QUEUE_WAIT_CTX))
      return false;

   struct surfsync_table *t = ss_table_get();
   if (!t)
      return false;
   struct surfsync_slot *s = ss_find_slot(t, surface_token, TRUE);
   if (!s)
      return false;
   InterlockedIncrement(&t->write_begins);

   /* Wait briefly if a peer reader (DWM) has an uncommitted GPU frame in flight
    * on this surface, so we read its true read_commit instead of a stale N-1. */
   LONG64 start = 0;
   UINT spins = 0;
   bool waited = false;
   for (;;) {
      LONG pend = __atomic_load_n(&s->gpu_pending, __ATOMIC_ACQUIRE);
      if ((pend & SURFSYNC_READ_MASK) == 0 || s->read_pid == ss_my_pid)
         break;
      if (!waited) {
         waited = true;
         start = ss_qpc_now();
         InterlockedIncrement(&t->write_waits);
      }
      if (ss_qpc_now() - start >= ss_timeout_ticks) {
         if (ss_process_dead(s->read_pid)) {
            LONG cleared = pend & ~SURFSYNC_READ_MASK;
            if (InterlockedCompareExchange(&s->gpu_pending, cleared, pend) == pend) {
               InterlockedIncrement(&t->stale_clears);
               continue;
            }
         }
         InterlockedIncrement(&t->timeouts);
         break;
      }
      ss_wait_pause(start, &spins);
   }

   uint32_t rctx = 0, rqueue = 0, rser = 0, repoch = 0;
   uint64_t rcno = 0;
   uint32_t my_epoch = LOAD_ACQ(&k->page->helper_epoch);
   if (ss_slot_read_reader(s, &rctx, &rqueue, &rser, &repoch, &rcno) &&
       repoch == my_epoch) {
      s->write_pid = ss_my_pid;
      s->write_ms = GetTickCount();
      if (rctx == k->ctx_index && rser == k->open_serial)
         return false;
      *prod_ctx = rctx;
      *prod_queue = rqueue;
      *prod_serial = rser;
      *prod_commit = rcno;
      InterlockedIncrement(&t->gpu_write_waits);
      return true;
   }

   /* CPU-fallback reader check if DWM is running with RUXNUMD_GPU_SURFSYNC=0. */
   start = 0;
   spins = 0;
   waited = false;
   for (;;) {
      LONG cur = InterlockedCompareExchange(&s->state, 0, 0);
      if ((cur & SURFSYNC_READ_MASK) == 0 || s->read_pid == ss_my_pid)
         break;
      if (!waited) {
         waited = true;
         start = ss_qpc_now();
         InterlockedIncrement(&t->write_waits);
      }
      if (ss_qpc_now() - start >= ss_timeout_ticks) {
         if (ss_process_dead(s->read_pid)) {
            LONG cleared = cur & ~SURFSYNC_READ_MASK;
            if (InterlockedCompareExchange(&s->state, cleared, cur) == cur) {
               InterlockedIncrement(&t->stale_clears);
               continue;
            }
         }
         InterlockedIncrement(&t->timeouts);
         break;
      }
      ss_wait_pause(start, &spins);
   }
   s->write_pid = ss_my_pid;
   s->write_ms = GetTickCount();
   return false;
}

void
kosm_wsi_win_surfsync_present(struct kosm_kernel *k, uint64_t surface_token,
                              uint32_t queue, uint64_t commit_no)
{
   if (!k || !surface_token || !commit_no || !k->page || !k->open_serial)
      return;
   if (__atomic_load_n(&ss_gpu_disabled, __ATOMIC_ACQUIRE))
      return;
   const uint32_t features = k->page->caps.features;
   const uint32_t my_epoch = LOAD_ACQ(&k->page->helper_epoch);
   struct surfsync_table *t = ss_table_get();
   if (t && (features & KOSM_FEATURE_QUEUE_WAIT_CTX)) {
      struct surfsync_slot *s = ss_find_slot(t, surface_token, TRUE);
      if (s && ss_slot_gpu_try_lock(t, s)) {
         s->write_ctx = k->ctx_index;
         s->write_serial = k->open_serial;
         s->write_epoch = my_epoch;
         s->write_commit = commit_no;
         s->write_queue = queue;
         ss_slot_gpu_unlock(s);
         s->write_pid = ss_my_pid;
         DWORD now = GetTickCount();
         s->last_ms = now ? now : 1;
      }
   }
   if ((features & KOSM_FEATURE_SHOW_WAIT) &&
       kosm_kernel_mark_surface_commit(k, surface_token, queue, commit_no) == 0 &&
       t)
      InterlockedIncrement(&t->gpu_show_marks);
}

int
kosm_wsi_surface_new(struct kosm_kernel *k, uint32_t width, uint32_t height,
                     struct kosm_wsi_surface *out)
{
   (void)k;
   (void)width;
   (void)height;
   if (out)
      memset(out, 0, sizeof(*out));
   return -ENOTSUP;
}

int
kosm_wsi_surface_import_handle(struct kosm_kernel *k, uint32_t handle,
                              struct kosm_wsi_surface *out, bool *is_surface)
{
   (void)k;
   (void)handle;
   if (is_surface)
      *is_surface = false;
   if (out)
      memset(out, 0, sizeof(*out));
   return -ENOTSUP;
}

int
kosm_wsi_surface_import(struct kosm_kernel *k, int dmabuf_fd,
                        struct kosm_wsi_surface *out, bool *is_surface)
{
   (void)k;
   (void)dmabuf_fd;
   if (is_surface)
      *is_surface = false;
   if (out)
      memset(out, 0, sizeof(*out));
   return -ENOTSUP;
}

bool
kosm_wsi_takes_memory(struct kosm_kernel *k)
{
   (void)k;
   return false;
}

void *
kosm_wsi_surface_map(struct kosm_kernel *k, struct kosm_wsi_surface *s)
{
   (void)k;
   return s ? s->cpu : NULL;
}

int
kosm_wsi_surface_export(struct kosm_kernel *k, const struct kosm_wsi_surface *s)
{
   (void)k;
   (void)s;
   return -ENOTSUP;
}

void
kosm_wsi_surface_free(struct kosm_kernel *k, struct kosm_wsi_surface *s)
{
   if (!s || !s->region)
      return;
   kosm_kernel_region_free(k, s->region, s->serial, s->cpu, s->size);
   s->region = 0;
   s->serial = 0;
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
kosm_wsi_gate_acquire(struct kosm_kernel *k, int fd, uint32_t *slot,
                     uint64_t *value)
{
   (void)k;
   (void)fd;
   (void)slot;
   (void)value;
   return false;
}

bool
kosm_wsi_wait_acquire(struct kosm_kernel *k, int fd, struct kosm_wsi_wait *out)
{
   (void)k;
   (void)fd;
   if (out)
      memset(out, 0, sizeof(*out));
   return false;
}

bool
kosm_wsi_fence_in(struct kosm_kernel *k, struct kosm_wsi_gates *gates, int fd)
{
   (void)k;
   (void)gates;
   (void)fd;
   return false;
}

bool
kosm_wsi_wait_ctx_add(struct kosm_wsi_gates *gates, uint32_t prod_ctx,
                      uint32_t prod_queue, uint32_t prod_serial,
                      uint64_t prod_commit)
{
   if (!gates || !prod_serial || !prod_commit)
      return false;
   for (uint32_t i = 0; i < gates->count; i++) {
      struct kosm_wsi_wait *w = &gates->wait[i];
      if (w->kind == KOSM_WSI_WAIT_CTX && w->slot == prod_ctx &&
          w->producer_queue == prod_queue &&
          w->producer_serial == prod_serial) {
         if (prod_commit > w->value)
            w->value = prod_commit;
         return true;
      }
   }
   if (gates->count >= KOSM_WSI_MAX_GATES)
      return false;
   gates->wait[gates->count++] = (struct kosm_wsi_wait){
      .kind = KOSM_WSI_WAIT_CTX,
      .slot = prod_ctx,
      .producer_queue = prod_queue,
      .producer_serial = prod_serial,
      .value = prod_commit,
   };
   return true;
}

uint32_t
kosm_wsi_waits_take(struct kosm_wsi_gates *gates, struct kosm_wsi_wait *out,
                    uint32_t room)
{
   if (!gates || !gates->count || !room)
      return 0;
   uint32_t n = gates->count < room ? gates->count : room;
   memcpy(out, gates->wait, n * sizeof(*out));
   if (n < gates->count) {
      memmove(gates->wait, gates->wait + n,
              (gates->count - n) * sizeof(*out));
      gates->count -= n;
   } else {
      gates->count = 0;
   }
   return n;
}

uint32_t
kosm_wsi_gates_take(struct kosm_wsi_gates *gates, uint32_t queue,
                    struct kosm_queue_event *out, uint32_t room)
{
   (void)gates;
   (void)queue;
   (void)out;
   (void)room;
   return 0;
}
