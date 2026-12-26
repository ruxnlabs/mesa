/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Kosmodrom, Windows guest side: implements kosm_guest_kernel.h over
 * ruxnwddm's D3DKMTEscape KOSM ABI (wire/ruxnwddm_escape.h). Dynamically
 * loads gdi32.dll so ARM64, ARM64EC, and i686 WoW64 processes share one path
 * without extra import DLLs.
 */

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "kosm_guest.h"
#include "wire/ruxnwddm_escape.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

typedef LONG NTSTATUS;
typedef UINT D3DKMT_HANDLE;

#define MOST_ADAPTERS 16
#define ESCAPE_DRIVER_PRIVATE 0

typedef struct {
   D3DKMT_HANDLE hAdapter;
   LUID AdapterLuid;
   ULONG NumOfSources;
   BOOL bPrecisePresentRegionsPreferred;
} KMT_ADAPTERINFO;

typedef struct {
   ULONG NumAdapters;
   KMT_ADAPTERINFO *pAdapters;
} KMT_ENUMADAPTERS2;

typedef struct {
   D3DKMT_HANDLE hAdapter;
} KMT_CLOSEADAPTER;

typedef struct {
   union {
      D3DKMT_HANDLE hAdapter;
      VOID *pAdapter;
   };
   UINT Flags;
   D3DKMT_HANDLE hDevice;
   VOID *pCommandBuffer;
   UINT CommandBufferSize;
   VOID *pAllocationList;
   UINT AllocationListSize;
   VOID *pPatchLocationList;
   UINT PatchLocationListSize;
} KMT_CREATEDEVICE;

typedef struct {
   D3DKMT_HANDLE hDevice;
} KMT_DESTROYDEVICE;

typedef struct {
   D3DKMT_HANDLE hAdapter;
   D3DKMT_HANDLE hDevice;
   UINT Type;
   UINT Flags;
   VOID *pPrivateDriverData;
   UINT PrivateDriverDataSize;
   D3DKMT_HANDLE hContext;
} KMT_ESCAPE;

typedef NTSTATUS(APIENTRY *PFN_ENUMADAPTERS2)(KMT_ENUMADAPTERS2 *);
typedef NTSTATUS(APIENTRY *PFN_CLOSEADAPTER)(const KMT_CLOSEADAPTER *);
typedef NTSTATUS(APIENTRY *PFN_CREATEDEVICE)(KMT_CREATEDEVICE *);
typedef NTSTATUS(APIENTRY *PFN_DESTROYDEVICE)(const KMT_DESTROYDEVICE *);
typedef NTSTATUS(APIENTRY *PFN_ESCAPE)(const KMT_ESCAPE *);

struct kosm_win {
   HMODULE gdi;
   PFN_CLOSEADAPTER close_adapter;
   PFN_DESTROYDEVICE destroy_device;
   PFN_ESCAPE escape;
   D3DKMT_HANDLE adapter;
   D3DKMT_HANDLE device;
   LUID luid;
   bool opened;
};

static int
ntstatus_to_errno(NTSTATUS st)
{
   switch ((uint32_t)st) {
   case 0x00000000u:
      return 0;
   case 0x00000102u: /* STATUS_TIMEOUT */
   case 0xC00000B5u: /* STATUS_IO_TIMEOUT */
      return -ETIME;
   case 0xC00000C0u: /* STATUS_DEVICE_DOES_NOT_EXIST */
   case 0xC000000Eu: /* STATUS_NO_SUCH_DEVICE */
   case 0xC00002B6u: /* STATUS_DEVICE_REMOVED */
   case 0xC0000008u: /* STATUS_INVALID_HANDLE */
      return -ENODEV;
   case 0xC0000059u: /* STATUS_REVISION_MISMATCH */
      return -EPROTO;
   case 0xC000000Du: /* STATUS_INVALID_PARAMETER */
   case 0xC0000010u: /* STATUS_INVALID_DEVICE_REQUEST */
      return -EINVAL;
   case 0xC0000017u: /* STATUS_NO_MEMORY */
   case 0xC000009Au: /* STATUS_INSUFFICIENT_RESOURCES */
      return -ENOMEM;
   case 0xC0000225u: /* STATUS_NOT_FOUND */
   case 0xC0000034u: /* STATUS_OBJECT_NAME_NOT_FOUND */
      return -ENOENT;
   case 0x80000011u: /* STATUS_DEVICE_BUSY */
      return -EBUSY;
   case 0xC00000BBu: /* STATUS_NOT_SUPPORTED */
      return -EOPNOTSUPP;
   case 0xC000009Cu: /* STATUS_DEVICE_DATA_ERROR */
   case 0xC0000185u: /* STATUS_IO_DEVICE_ERROR */
   default:
      return -EIO;
   }
}

static void
fill_header(struct ruxnwddm_escape_header *h, unsigned int command)
{
   h->magic = RUXNWDDM_ESCAPE_MAGIC;
   h->version = RUXNWDDM_ESCAPE_VERSION;
   h->command = command;
   h->status = 0;
}

static int
send_escape(PFN_ESCAPE fn, D3DKMT_HANDLE adapter, D3DKMT_HANDLE device,
            void *data, UINT size)
{
   KMT_ESCAPE e;
   memset(&e, 0, sizeof(e));
   e.hAdapter = adapter;
   e.hDevice = device;
   e.Type = ESCAPE_DRIVER_PRIVATE;
   e.pPrivateDriverData = data;
   e.PrivateDriverDataSize = size;
   NTSTATUS kmt = fn(&e);
   if (kmt < 0)
      return ntstatus_to_errno(kmt);
   const struct ruxnwddm_escape_header *h = data;
   if (h->status != 0)
      return ntstatus_to_errno((NTSTATUS)h->status);
   return 0;
}

/* The escape ABI carries 64-bit addresses even for a WoW64 caller. */
static bool
mapping_fits(uint64_t va, uint64_t size)
{
   return va && va <= UINTPTR_MAX && size && size - 1 <= UINTPTR_MAX - va;
}

static bool
layout_span_ok(uint64_t off, uint64_t len, uint64_t total)
{
   return off >= sizeof(struct kosm_ctx_header) && (off & 7u) == 0 && len > 0 &&
          off <= total && len <= total - off;
}

static int
take_layout(struct kosm_kernel *k)
{
   if (!k->header)
      return -EPROTO;
   const struct kosm_ctx_header h = *k->header;
   if (h.magic != KOSM_MAGIC ||
       (h.version >> 16) != KOSM_VERSION_MAJOR)
      return -EPROTO;
   const uint64_t size = k->block_size;
   if (h.queues == 0 || h.queues > KOSM_MAX_QUEUES ||
       (h.ring_size & (h.ring_size - 1)) || h.ring_size < 4096 ||
       !h.compl_count || (h.compl_count & (h.compl_count - 1)) ||
       !h.values_count || !h.events_count || h.regions_count < 2)
      return -EPROTO;
   const uint64_t offs[5] = {
      h.ring_offset,
      h.compl_offset,
      h.values_offset,
      h.events_offset,
      h.regions_offset,
   };
   const uint64_t lens[5] = {
      (uint64_t)h.ring_size,
      (uint64_t)h.compl_count * 32u,
      (uint64_t)h.values_count * 16u,
      (uint64_t)h.events_count * 8u,
      (uint64_t)h.regions_count * 32u,
   };
   for (unsigned i = 0; i < 5; i++) {
      if (!layout_span_ok(offs[i], lens[i], size))
         return -EPROTO;
      for (unsigned j = i + 1; j < 5; j++) {
         if (offs[i] < offs[j] + lens[j] && offs[j] < offs[i] + lens[i])
            return -EPROTO;
      }
   }
   k->version = h.version;
   k->ctx_index = h.ctx_index;
   k->queues = h.queues;
   k->ring_size = h.ring_size;
   k->compl_count = h.compl_count;
   k->values_count = h.values_count;
   k->events_count = h.events_count;
   k->regions_count = h.regions_count;
   k->ring = k->block + h.ring_offset;
   k->compl = (struct kosm_completion *)(k->block + h.compl_offset);
   k->values = (struct kosm_value_slot *)(k->block + h.values_offset);
   k->events = (uint64_t *)(k->block + h.events_offset);
   k->regions = (struct kosm_region_slot *)(k->block + h.regions_offset);
   return 0;
}

static bool
probe_kosm_adapter(PFN_ESCAPE fn, D3DKMT_HANDLE adapter, uint64_t *pool_bytes)
{
   struct ruxnwddm_escape_kosm_info info;
   memset(&info, 0, sizeof(info));
   fill_header(&info.header, RUXNWDDM_ESCAPE_KOSM_INFO);
   if (send_escape(fn, adapter, 0, &info, sizeof(info)) != 0)
      return false;
   if (info.header.magic == RUXNWDDM_ESCAPE_MAGIC && info.ready == 1) {
      if (pool_bytes)
         *pool_bytes = info.pool_bytes;
      return true;
   }
   return false;
}

int
kosm_kernel_open(struct kosm_kernel *k)
{
   memset(k, 0, sizeof(*k));
   k->fd = -1;

   HMODULE gdi = LoadLibraryW(L"gdi32.dll");
   if (!gdi)
      return -ENODEV;

   PFN_ENUMADAPTERS2 enum_fn =
      (PFN_ENUMADAPTERS2)(void *)GetProcAddress(gdi, "D3DKMTEnumAdapters2");
   PFN_CLOSEADAPTER close_fn =
      (PFN_CLOSEADAPTER)(void *)GetProcAddress(gdi, "D3DKMTCloseAdapter");
   PFN_CREATEDEVICE create_fn =
      (PFN_CREATEDEVICE)(void *)GetProcAddress(gdi, "D3DKMTCreateDevice");
   PFN_DESTROYDEVICE destroy_fn =
      (PFN_DESTROYDEVICE)(void *)GetProcAddress(gdi, "D3DKMTDestroyDevice");
   PFN_ESCAPE escape_fn =
      (PFN_ESCAPE)(void *)GetProcAddress(gdi, "D3DKMTEscape");
   if (!enum_fn || !close_fn || !create_fn || !destroy_fn || !escape_fn) {
      FreeLibrary(gdi);
      return -ENODEV;
   }

   KMT_ENUMADAPTERS2 en = {
      .NumAdapters = 0,
      .pAdapters = NULL,
   };
   if (enum_fn(&en) < 0 || en.NumAdapters == 0) {
      FreeLibrary(gdi);
      return -ENODEV;
   }
   KMT_ADAPTERINFO stack_adapters[MOST_ADAPTERS];
   KMT_ADAPTERINFO *adapters = stack_adapters;
   if (en.NumAdapters > MOST_ADAPTERS) {
      if (en.NumAdapters > 256)
         en.NumAdapters = 256;
      adapters = calloc(en.NumAdapters, sizeof(*adapters));
      if (!adapters) {
         FreeLibrary(gdi);
         return -ENOMEM;
      }
   }
   en.pAdapters = adapters;
   if (enum_fn(&en) < 0) {
      if (adapters != stack_adapters)
         free(adapters);
      FreeLibrary(gdi);
      return -ENODEV;
   }

   D3DKMT_HANDLE chosen = 0;
   LUID luid = {0, 0};
   uint64_t pool_bytes = 0;
   for (ULONG i = 0; i < en.NumAdapters; i++) {
      if (!chosen &&
          probe_kosm_adapter(escape_fn, adapters[i].hAdapter, &pool_bytes)) {
         chosen = adapters[i].hAdapter;
         luid = adapters[i].AdapterLuid;
         continue;
      }
      KMT_CLOSEADAPTER cl = {.hAdapter = adapters[i].hAdapter};
      close_fn(&cl);
   }
   if (adapters != stack_adapters)
      free(adapters);
   if (!chosen) {
      FreeLibrary(gdi);
      return -ENODEV;
   }

   KMT_CREATEDEVICE cd;
   memset(&cd, 0, sizeof(cd));
   cd.hAdapter = chosen;
   if (create_fn(&cd) < 0) {
      KMT_CLOSEADAPTER cl = {.hAdapter = chosen};
      close_fn(&cl);
      FreeLibrary(gdi);
      return -ENODEV;
   }

   struct kosm_win *win = calloc(1, sizeof(*win));
   if (!win) {
      KMT_DESTROYDEVICE dd = {.hDevice = cd.hDevice};
      KMT_CLOSEADAPTER cl = {.hAdapter = chosen};
      destroy_fn(&dd);
      close_fn(&cl);
      FreeLibrary(gdi);
      return -ENOMEM;
   }
   win->gdi = gdi;
   win->close_adapter = close_fn;
   win->destroy_device = destroy_fn;
   win->escape = escape_fn;
   win->adapter = chosen;
   win->device = cd.hDevice;
   win->luid = luid;
   k->win = win;

   const char *qs = getenv("KOSM_QUEUES");
#if defined(_WIN32) && !defined(_WIN64)
   unsigned def_queues = 2u;
   unsigned def_values = 65536u;
#else
   unsigned def_queues = KOSM_MAX_QUEUES;
   unsigned def_values = 262144u;
#endif
   unsigned queues = qs && qs[0] ? (unsigned)atoi(qs) : def_queues;
   if (queues < 1 || queues > KOSM_MAX_QUEUES)
      queues = def_queues;
   const char *vs = getenv("KOSM_VALUES");
   unsigned values = vs && vs[0] ? (unsigned)strtoul(vs, NULL, 0) : def_values;
   if (values > KOSM_ID_MAX + 1u)
      values = KOSM_ID_MAX + 1u;

   struct ruxnwddm_escape_kosm_open o;
   memset(&o, 0, sizeof(o));
   fill_header(&o.header, RUXNWDDM_ESCAPE_KOSM_OPEN);
   o.version = KOSM_VERSION;
   o.queues = queues;
   o.values_count = values;
   int ret = send_escape(win->escape, win->adapter, win->device, &o, sizeof(o));
   if (ret && values && values != KOSM_VALUES_DEFAULT) {
      memset(&o, 0, sizeof(o));
      fill_header(&o.header, RUXNWDDM_ESCAPE_KOSM_OPEN);
      o.version = KOSM_VERSION;
      o.queues = queues;
      ret = send_escape(win->escape, win->adapter, win->device, &o, sizeof(o));
   }
   if (ret)
      goto fail;
   win->opened = true;

   if (o.device_size < sizeof(struct kosm_device_page) ||
       o.block_size < sizeof(struct kosm_ctx_header) ||
       !mapping_fits(o.device_va, o.device_size) ||
       !mapping_fits(o.block_va, o.block_size) ||
       (o.doorbell_va && !mapping_fits(o.doorbell_va, sizeof(uint32_t)))) {
      ret = -EPROTO;
      goto fail;
   }
   k->pool_bytes = pool_bytes;
   k->ctx_index = o.ctx_index;
   k->open_serial = o.open_serial;
   k->page = (const struct kosm_device_page *)(uintptr_t)o.device_va;
   k->block = (uint8_t *)(uintptr_t)o.block_va;
   k->block_size = o.block_size;
   k->header = (struct kosm_ctx_header *)k->block;
   k->doorbell = (volatile uint32_t *)(uintptr_t)o.doorbell_va;
   if (LOAD_ACQ(&k->page->magic) != KOSM_MAGIC ||
       (k->page->version >> 16) != KOSM_VERSION_MAJOR ||
       ((k->page->caps.features2 & KOSM_FEATURE2_RT_V2) &&
        o.device_size < KOSM_RT_CAPS_OFFSET + sizeof(struct kosm_rt_caps))) {
      ret = -EPROTO;
      goto fail;
   }
   ret = take_layout(k);
   if (ret)
      goto fail;
   win->opened = true;
   return 0;

fail:
   kosm_kernel_close(k);
   return ret;
}

void
kosm_kernel_close(struct kosm_kernel *k)
{
   struct kosm_win *win = k->win;
   if (!win)
      return;
   k->win = NULL;
   k->page = NULL;
   k->block = NULL;
   k->block_size = 0;
   k->header = NULL;
   k->doorbell = NULL;
   k->ring = NULL;
   k->compl = NULL;
   k->values = NULL;
   k->events = NULL;
   k->regions = NULL;

   if (win->opened) {
      struct ruxnwddm_escape_kosm_close cl;
      memset(&cl, 0, sizeof(cl));
      fill_header(&cl.header, RUXNWDDM_ESCAPE_KOSM_CLOSE);
      send_escape(win->escape, win->adapter, win->device, &cl, sizeof(cl));
   }

   KMT_DESTROYDEVICE dd = {.hDevice = win->device};
   KMT_CLOSEADAPTER cl_ad = {.hAdapter = win->adapter};
   win->destroy_device(&dd);
   win->close_adapter(&cl_ad);
   FreeLibrary(win->gdi);
   free(win);
}

int
kosm_kernel_region(struct kosm_kernel *k, uint64_t size, uint32_t flags,
                   uint32_t *region, uint32_t *serial, void **cpu)
{
   struct kosm_win *win = k->win;
   if (!win)
      return -ENODEV;
   if (!size || size > UINT32_MAX - (KOSM_HOST_PAGE - 1))
      return -EINVAL;
   size = (size + KOSM_HOST_PAGE - 1) & ~(uint64_t)(KOSM_HOST_PAGE - 1);

   struct ruxnwddm_escape_kosm_region r;
   memset(&r, 0, sizeof(r));
   fill_header(&r.header, RUXNWDDM_ESCAPE_KOSM_REGION);
   r.size = size;
   r.kind = KOSM_REGION_GUEST;
   r.flags = flags;
   int ret = send_escape(win->escape, win->adapter, win->device, &r, sizeof(r));
   if (ret)
      return ret;
   if (!mapping_fits(r.user_va, size)) {
      kosm_kernel_region_free(k, r.region, r.serial, NULL, size);
      return -ENOMEM;
   }
   *region = r.region;
   *serial = r.serial;
   *cpu = (void *)(uintptr_t)r.user_va;
   return 0;
}

void
kosm_kernel_region_free(struct kosm_kernel *k, uint32_t region, uint32_t serial,
                        void *cpu, uint64_t size)
{
   (void)cpu;
   (void)size;
   struct kosm_win *win = k->win;
   if (!win)
      return;
   struct ruxnwddm_escape_kosm_region_free f;
   memset(&f, 0, sizeof(f));
   fill_header(&f.header, RUXNWDDM_ESCAPE_KOSM_REGION_FREE);
   f.region = region;
   f.serial = serial;
   send_escape(win->escape, win->adapter, win->device, &f, sizeof(f));
}

int
kosm_kernel_wait(struct kosm_kernel *k, uint32_t what, uint32_t index,
                 uint64_t value, int64_t timeout_ns)
{
   struct kosm_win *win = k->win;
   if (!win)
      return -ENODEV;
   struct ruxnwddm_escape_kosm_wait w;
   memset(&w, 0, sizeof(w));
   fill_header(&w.header, RUXNWDDM_ESCAPE_KOSM_WAIT);
   w.what = what;
   w.index = index;
   w.value = value;
   w.timeout_ns = timeout_ns;
   int ret = send_escape(win->escape, win->adapter, win->device, &w, sizeof(w));
   if (ret == -EIO && k->page &&
       LOAD_ACQ(&k->page->helper_state) == KOSM_HELPER_GONE)
      return -ENODEV;
   return ret;
}

int
kosm_kernel_fence(struct kosm_kernel *k, uint32_t queue, uint64_t commit_no)
{
   (void)k;
   (void)queue;
   (void)commit_no;
   return -EOPNOTSUPP;
}

int
kosm_kernel_gate(struct kosm_kernel *k, int fd, uint32_t *event,
                 uint64_t *value)
{
   (void)k;
   (void)fd;
   (void)event;
   (void)value;
   return -EOPNOTSUPP;
}

int
kosm_kernel_fence_info(struct kosm_kernel *k, int fd, uint32_t *flags_out,
                       uint32_t *ctx_index, uint32_t *queue,
                       uint32_t *open_serial, uint64_t *commit_no)
{
   (void)k;
   (void)fd;
   (void)flags_out;
   (void)ctx_index;
   (void)queue;
   (void)open_serial;
   (void)commit_no;
   return -EOPNOTSUPP;
}

void
kosm_kernel_ring_doorbell(struct kosm_kernel *k)
{
   if (k->doorbell) {
      *k->doorbell = 1;
      return;
   }
   struct kosm_win *win = k->win;
   if (!win)
      return;
   struct ruxnwddm_escape_kosm_doorbell d;
   memset(&d, 0, sizeof(d));
   fill_header(&d.header, RUXNWDDM_ESCAPE_KOSM_DOORBELL);
   send_escape(win->escape, win->adapter, win->device, &d, sizeof(d));
}

bool
kosm_kernel_get_luid(struct kosm_kernel *k, uint8_t luid[8])
{
   struct kosm_win *win = k->win;
   if (!win || !luid)
      return false;
   memcpy(luid, &win->luid, sizeof(win->luid));
   return true;
}

int
kosm_kernel_query_my_surfaces(struct kosm_kernel *k, void *entries_void,
                              uint32_t max_entries, uint32_t *total_out)
{
   struct kosm_win *win = k->win;
   if (!win)
      return -ENODEV;
   struct pvg_my_surface_entry {
      uint64_t surface_token;
      uint32_t width;
      uint32_t height;
      uint32_t format;
      uint32_t flags;
   } *entries = entries_void;

   struct ruxnwddm_escape_my_surfaces q;
   memset(&q, 0, sizeof(q));
   fill_header(&q.header, RUXNWDDM_ESCAPE_MY_SURFACES);
   int ret = send_escape(win->escape, win->adapter, 0, &q, sizeof(q));
   if (ret)
      return ret;

   uint32_t n = q.count < max_entries ? q.count : max_entries;
   if (n > RUXNWDDM_MY_SURFACES_MOST)
      n = RUXNWDDM_MY_SURFACES_MOST;
   for (uint32_t i = 0; i < n; i++) {
      entries[i].surface_token = q.entries[i].surface_token;
      entries[i].width = q.entries[i].width;
      entries[i].height = q.entries[i].height;
      entries[i].format = q.entries[i].format;
      entries[i].flags = q.entries[i].flags;
   }
   if (total_out)
      *total_out = q.total;
   return (int)n;
}

int
kosm_kernel_mark_surface_commit(struct kosm_kernel *k, uint64_t surface_token,
                                uint32_t queue, uint64_t commit_no)
{
   struct kosm_win *win = k->win;
   if (!win || !surface_token || !commit_no)
      return -EINVAL;
   struct ruxnwddm_escape_kosm_surface_commit sc;
   memset(&sc, 0, sizeof(sc));
   fill_header(&sc.header, RUXNWDDM_ESCAPE_KOSM_SURFACE_COMMIT);
   sc.surface_token = surface_token;
   sc.commit_no = commit_no;
   sc.queue = queue;
   return send_escape(win->escape, win->adapter, win->device, &sc, sizeof(sc));
}

int
kosm_wsi_surface_import_token(struct kosm_kernel *k, uint64_t token,
                              struct kosm_wsi_surface *out)
{
   struct kosm_win *win = k->win;
   if (!win || !token)
      return -EINVAL;
   memset(out, 0, sizeof(*out));
   struct ruxnwddm_escape_kosm_region r;
   memset(&r, 0, sizeof(r));
   fill_header(&r.header, RUXNWDDM_ESCAPE_KOSM_REGION);
   r.kind = KOSM_REGION_SURFACE;
   r.flags = KOSM_REGION_IMPORTED;
   r.surface_token = token;
   int ret = send_escape(win->escape, win->adapter, win->device, &r, sizeof(r));
   if (ret)
      return ret;
   out->region = r.region;
   out->serial = r.serial;
   out->size = r.size;
   out->width = r.width;
   out->height = r.height;
   out->pitch = r.pitch;
   out->imported = true;
   return 0;
}
