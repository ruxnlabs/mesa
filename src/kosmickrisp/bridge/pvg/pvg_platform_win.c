/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Windows implementation of pvg_platform.h over ruxnwddm D3DKMTEscape.
 * Each pvg_platform opens its own D3DKMT kernel device on the ruxnwddm
 * adapter so independent VkDevice/physical-device tasks do not alias.
 */

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <winioctl.h>

#include "pvg_platform.h"
#include "pvg_waits.h"
#include "wire/ruxnwddm_escape.h"
#include "util/os_time.h"

#include <errno.h>
#include <stdio.h>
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

struct pvg_platform {
   HMODULE gdi;
   PFN_CLOSEADAPTER close_adapter;
   PFN_DESTROYDEVICE destroy_device;
   PFN_ESCAPE escape;
   D3DKMT_HANDLE adapter;
   D3DKMT_HANDLE device;
   LUID luid;
   CRITICAL_SECTION lock;
};

static int
ntstatus_to_errno(NTSTATUS st)
{
   switch ((uint32_t)st) {
   case 0x00000000u:
      return 0;
   case 0xC000000Du: /* STATUS_INVALID_PARAMETER */
   case 0xC0000010u: /* STATUS_INVALID_DEVICE_REQUEST */
      return -EINVAL;
   case 0xC0000017u: /* STATUS_NO_MEMORY */
   case 0xC000009Au: /* STATUS_INSUFFICIENT_RESOURCES */
      return -ENOMEM;
   case 0xC0000035u: /* STATUS_OBJECT_NAME_COLLISION */
      return -EEXIST;
   case 0xC0000034u: /* STATUS_OBJECT_NAME_NOT_FOUND */
      return -ENOENT;
   case 0x80000011u: /* STATUS_DEVICE_BUSY */
   case 0xC000009Fu: /* STATUS_UNSUCCESSFUL */
      return -EBUSY;
   case 0xC00000BBu: /* STATUS_NOT_SUPPORTED */
      return -ENOSYS;
   case 0x00000102u: /* STATUS_TIMEOUT */
   case 0xC00000B5u: /* STATUS_IO_TIMEOUT */
      return -ETIMEDOUT;
   case 0xC000009Cu: /* STATUS_DEVICE_DATA_ERROR */
   case 0xC0000185u: /* STATUS_IO_DEVICE_ERROR */
   case 0xC000000Eu: /* STATUS_NO_SUCH_DEVICE */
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

static NTSTATUS
send_escape_raw(PFN_ESCAPE fn, D3DKMT_HANDLE adapter, D3DKMT_HANDLE device,
                void *data, UINT size)
{
   KMT_ESCAPE e;
   memset(&e, 0, sizeof(e));
   e.hAdapter = adapter;
   e.hDevice = device;
   e.Type = ESCAPE_DRIVER_PRIVATE;
   e.pPrivateDriverData = data;
   e.PrivateDriverDataSize = size;
   return fn(&e);
}

static bool
is_ruxnwddm_adapter(PFN_ESCAPE fn, D3DKMT_HANDLE adapter)
{
   struct ruxnwddm_escape_pvg_info info;
   memset(&info, 0, sizeof(info));
   fill_header(&info.header, RUXNWDDM_ESCAPE_PVG_INFO);
   NTSTATUS st = send_escape_raw(fn, adapter, 0, &info, sizeof(info));
   return st >= 0 && info.header.status == 0 &&
          info.header.magic == RUXNWDDM_ESCAPE_MAGIC;
}

static int
pvg_control_ex(struct pvg_platform *p, DWORD code, const void *in,
               DWORD in_size, void *out, DWORD out_size, bool take_lock)
{
   DWORD capacity = in_size > out_size ? in_size : out_size;
   UINT total = (UINT)(sizeof(struct ruxnwddm_escape_pvg) + capacity);
   uint8_t stack_buf[4096];
   struct ruxnwddm_escape_pvg *esc =
      total <= sizeof(stack_buf) ? (struct ruxnwddm_escape_pvg *)stack_buf
                                 : calloc(1, total);
   if (!esc)
      return -ENOMEM;
   if (total <= sizeof(stack_buf))
      memset(esc, 0, total);
   fill_header(&esc->header, RUXNWDDM_ESCAPE_PVG);
   esc->code = code;
   esc->in_length = in_size;
   esc->capacity = capacity;
   if (in_size)
      memcpy(esc->data, in, in_size);

   if (take_lock)
      EnterCriticalSection(&p->lock);
   NTSTATUS kmt =
      send_escape_raw(p->escape, p->adapter, p->device, esc, total);
   if (take_lock)
      LeaveCriticalSection(&p->lock);

   int ret = 0;
   if (kmt < 0) {
      ret = ntstatus_to_errno(kmt);
   } else if (esc->header.status != 0) {
      ret = ntstatus_to_errno((NTSTATUS)esc->header.status);
   } else if (out_size) {
      DWORD copy = esc->out_length < out_size ? esc->out_length : out_size;
      memcpy(out, esc->data, copy);
   }
   if ((void *)esc != (void *)stack_buf)
      free(esc);
   return ret;
}

static int
pvg_control(struct pvg_platform *p, DWORD code, const void *in, DWORD in_size,
            void *out, DWORD out_size)
{
   return pvg_control_ex(p, code, in, in_size, out, out_size, false);
}

struct pvg_platform *
pvg_platform_open(void)
{
   HMODULE gdi = LoadLibraryW(L"gdi32.dll");
   if (!gdi)
      return NULL;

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
      return NULL;
   }

   KMT_ADAPTERINFO adapters[MOST_ADAPTERS];
   KMT_ENUMADAPTERS2 en = {
      .NumAdapters = MOST_ADAPTERS,
      .pAdapters = adapters,
   };
   if (enum_fn(&en) < 0) {
      FreeLibrary(gdi);
      return NULL;
   }

   D3DKMT_HANDLE chosen = 0;
   LUID luid = {0, 0};
   for (ULONG i = 0; i < en.NumAdapters; i++) {
      if (!chosen && is_ruxnwddm_adapter(escape_fn, adapters[i].hAdapter)) {
         chosen = adapters[i].hAdapter;
         luid = adapters[i].AdapterLuid;
         continue;
      }
      KMT_CLOSEADAPTER cl = {.hAdapter = adapters[i].hAdapter};
      close_fn(&cl);
   }
   if (!chosen) {
      FreeLibrary(gdi);
      return NULL;
   }

   KMT_CREATEDEVICE create;
   memset(&create, 0, sizeof(create));
   create.hAdapter = chosen;
   if (create_fn(&create) < 0 || !create.hDevice) {
      KMT_CLOSEADAPTER cl = {.hAdapter = chosen};
      close_fn(&cl);
      FreeLibrary(gdi);
      return NULL;
   }

   struct pvg_platform *p = calloc(1, sizeof(*p));
   if (!p) {
      KMT_DESTROYDEVICE dd = {.hDevice = create.hDevice};
      destroy_fn(&dd);
      KMT_CLOSEADAPTER cl = {.hAdapter = chosen};
      close_fn(&cl);
      FreeLibrary(gdi);
      return NULL;
   }
   p->gdi = gdi;
   p->close_adapter = close_fn;
   p->destroy_device = destroy_fn;
   p->escape = escape_fn;
   p->adapter = chosen;
   p->device = create.hDevice;
   p->luid = luid;
   InitializeCriticalSection(&p->lock);
   return p;
}

void
pvg_platform_close(struct pvg_platform *p)
{
   if (!p)
      return;
   if (p->device) {
      KMT_DESTROYDEVICE dd = {.hDevice = p->device};
      p->destroy_device(&dd);
   }
   if (p->adapter) {
      KMT_CLOSEADAPTER cl = {.hAdapter = p->adapter};
      p->close_adapter(&cl);
   }
   DeleteCriticalSection(&p->lock);
   if (p->gdi)
      FreeLibrary(p->gdi);
   free(p);
}

uint64_t
pvg_platform_get_param(struct pvg_platform *p, uint32_t param)
{
   struct ruxnpvg_get_param arg = {.param = param};
   if (pvg_control(p, RUXNPVG_IOCTL_GET_PARAM, &arg, sizeof(arg), &arg,
                   sizeof(arg)))
      return 0;
   return arg.value;
}

uint64_t
pvg_platform_max_bo_bytes(struct pvg_platform *p)
{
   uint64_t most = pvg_platform_get_param(p, RUXNPVG_PARAM_MAX_BO_BYTES);
   return most ? most : RUXNPVG_BO_MAX_BYTES;
}

bool
pvg_platform_get_luid(struct pvg_platform *p, uint8_t luid[8])
{
   if (!p)
      return false;
   memcpy(luid, &p->luid, sizeof(p->luid));
   return true;
}

int
pvg_platform_get_drm_fd(struct pvg_platform *p)
{
   (void)p;
   return -1;
}

int
pvg_platform_bo_create(struct pvg_platform *p, uint64_t size,
                       struct pvg_bo_info *out)
{
   struct ruxnpvg_bo_create arg = {.size = size};
   int ret = pvg_control(p, RUXNPVG_IOCTL_BO_CREATE, &arg, sizeof(arg), &arg,
                         sizeof(arg));
   if (ret)
      return ret;
   *out = (struct pvg_bo_info){
      .handle = arg.handle,
      .size = arg.size,
      .address = arg.address,
      .cpu = (void *)(uintptr_t)arg.user_address,
   };
   return 0;
}

int
pvg_platform_surface_create(struct pvg_platform *p, uint32_t width,
                            uint32_t height, bool cpu_map,
                            struct pvg_bo_info *out)
{
   struct ruxnpvg_bo_create arg = {
      .flags = RUXNPVG_BO_SURFACE | (cpu_map ? 0u : RUXNPVG_BO_NO_CPU),
      .width = width,
      .height = height,
   };
   int ret = pvg_control(p, RUXNPVG_IOCTL_BO_CREATE, &arg, sizeof(arg), &arg,
                         sizeof(arg));
   if (ret)
      return ret;
   *out = (struct pvg_bo_info){
      .handle = arg.handle,
      .width = width,
      .height = height,
      .pitch = arg.pitch,
      .size = arg.size,
      .cpu = (void *)(uintptr_t)arg.user_address,
   };
   return 0;
}

void
pvg_platform_bo_destroy(struct pvg_platform *p, uint32_t handle, void *cpu,
                        uint64_t size, bool surface)
{
   (void)cpu;
   (void)size;
   if (!handle)
      return;
   if (surface) {
      struct ruxnpvg_surface_handle arg = {.handle = handle};
      pvg_control(p, RUXNPVG_IOCTL_SURFACE_DESTROY, &arg, sizeof(arg), NULL, 0);
   } else {
      struct ruxnpvg_bo_destroy arg = {.handle = handle};
      pvg_control(p, RUXNPVG_IOCTL_BO_DESTROY, &arg, sizeof(arg), NULL, 0);
   }
}

int
pvg_platform_object_create(struct pvg_platform *p, uint32_t id, uint32_t kind,
                           uint32_t handle, uint32_t flags, uint64_t offset,
                           uint64_t size, const void *data, uint32_t data_size)
{
   size_t total = sizeof(struct ruxnpvg_object_create) + data_size;
   uint8_t stack_buf[2048];
   uint8_t *buf = total <= sizeof(stack_buf) ? stack_buf : malloc(total);
   if (!buf)
      return -ENOMEM;

   struct ruxnpvg_object_create hdr = {
      .id = id,
      .kind = kind,
      .handle = handle,
      .flags = flags,
      .offset = offset,
      .size = size,
      .data_size = data_size,
   };
   memcpy(buf, &hdr, sizeof(hdr));
   if (data_size)
      memcpy(buf + sizeof(hdr), data, data_size);

   int ret = pvg_control(p, RUXNPVG_IOCTL_OBJECT_CREATE, buf, (DWORD)total, NULL,
                         0);
   if (buf != stack_buf)
      free(buf);
   return ret;
}

int
pvg_platform_object_destroy(struct pvg_platform *p, uint32_t id)
{
   struct ruxnpvg_object_destroy arg = {.id = id};
   return pvg_control(p, RUXNPVG_IOCTL_OBJECT_DESTROY, &arg, sizeof(arg), NULL,
                      0);
}

int
pvg_platform_object_placement(struct pvg_platform *p, uint32_t id,
                              uint64_t words[2])
{
   struct ruxnpvg_object_placement arg = {.id = id};
   int ret = pvg_control(p, RUXNPVG_IOCTL_OBJECT_PLACEMENT, &arg, sizeof(arg),
                         &arg, sizeof(arg));
   if (ret == 0) {
      words[0] = arg.words[0];
      words[1] = arg.words[1];
   }
   return ret;
}

int
pvg_platform_submit(struct pvg_platform *p,
                    const struct pvg_resource *resources,
                    uint32_t resource_count, const struct pvg_cmd_buf *buffers,
                    uint32_t buffer_count, bool queued, int fence_in,
                    uint64_t *stamp_out, int *fence_out)
{
   (void)fence_in;
   if (fence_out)
      *fence_out = -1;
   if (resource_count > 7168 || buffer_count > 128 || buffer_count == 0)
      return -EINVAL;

   size_t hdr_bytes = queued ? sizeof(struct ruxnpvg_queue)
                             : sizeof(struct ruxnpvg_submit);
   size_t res_bytes = resource_count * sizeof(struct ruxnpvg_resource);
   size_t buf_bytes = buffer_count * sizeof(struct ruxnpvg_command_buffer);
   size_t total = hdr_bytes + res_bytes + buf_bytes;
   uint8_t stack_payload[sizeof(struct ruxnpvg_queue) +
                         256 * sizeof(struct ruxnpvg_resource) +
                         128 * sizeof(struct ruxnpvg_command_buffer)];
   uint8_t *payload = total <= sizeof(stack_payload) ? stack_payload : malloc(total);
   if (!payload)
      return -ENOMEM;
   if (queued) {
      struct ruxnpvg_queue hdr = {
         .resource_count = resource_count,
         .buffer_count = buffer_count,
      };
      memcpy(payload, &hdr, sizeof(hdr));
   } else {
      struct ruxnpvg_submit hdr = {
         .resource_count = resource_count,
         .buffer_count = buffer_count,
      };
      memcpy(payload, &hdr, sizeof(hdr));
   }
   struct ruxnpvg_resource *res_out =
      (struct ruxnpvg_resource *)(payload + hdr_bytes);
   for (uint32_t i = 0; i < resource_count; i++) {
      res_out[i].id = resources[i].id;
      res_out[i].flags = resources[i].flags;
   }
   struct ruxnpvg_command_buffer *buf_out =
      (struct ruxnpvg_command_buffer *)(payload + hdr_bytes + res_bytes);
   for (uint32_t i = 0; i < buffer_count; i++) {
      buf_out[i].handle = buffers[i].handle;
      buf_out[i].pad = 0;
      buf_out[i].offset = buffers[i].offset;
      buf_out[i].size = buffers[i].size;
   }
   int ret;
   if (queued) {
      struct ruxnpvg_queue_out qout = {.stamp = 0};
      uint64_t start = pvg_wait_start();
      ret = pvg_control(p, RUXNPVG_IOCTL_QUEUE, payload, (DWORD)total,
                        &qout, sizeof(qout));
      pvg_wait_end(PVG_WAIT_queue_ioctl, start);
      if (ret == 0 && stamp_out)
         *stamp_out = qout.stamp;
   } else {
      ret = pvg_control(p, RUXNPVG_IOCTL_SUBMIT, payload, (DWORD)total, NULL, 0);
   }
   if (payload != stack_payload)
      free(payload);
   return ret;
}

int
pvg_platform_wait(struct pvg_platform *p, uint64_t stamp, int64_t timeout_ns)
{
   int64_t now = (int64_t)os_time_get_nano();
   uint64_t rel_ns = timeout_ns > now ? (uint64_t)(timeout_ns - now) : 0;
   struct ruxnpvg_wait wait_arg = {
      .stamp = stamp,
      .timeout_ns = rel_ns,
   };
   return pvg_control_ex(p, RUXNPVG_IOCTL_WAIT, &wait_arg, sizeof(wait_arg),
                         NULL, 0, false);
}

int
pvg_platform_sync(struct pvg_platform *p, const uint32_t *ids, uint32_t count)
{
   if (count == 0 || count > 7168)
      return -EINVAL;
   uint8_t stack_payload[sizeof(struct ruxnpvg_sync) + 256 * sizeof(ULONG)];
   size_t total = sizeof(struct ruxnpvg_sync) + count * sizeof(ULONG);
   uint8_t *payload = total <= sizeof(stack_payload) ? stack_payload : malloc(total);
   if (!payload)
      return -ENOMEM;
   struct ruxnpvg_sync hdr = {.count = count};
   memcpy(payload, &hdr, sizeof(hdr));
   ULONG *id_out = (ULONG *)(payload + sizeof(hdr));
   for (uint32_t i = 0; i < count; i++)
      id_out[i] = ids[i];
   uint64_t start = pvg_wait_start();
   int ret = pvg_control(p, RUXNPVG_IOCTL_SYNC, payload, (DWORD)total, NULL, 0);
   pvg_wait_end(PVG_WAIT_sync_ioctl, start);
   if (payload != stack_payload)
      free(payload);
   return ret;
}

int
pvg_platform_surface_import_token(struct pvg_platform *p, uint64_t token,
                                  struct pvg_bo_info *out)
{
   struct ruxnpvg_surface_import arg = {.token = token};
   int ret = pvg_control(p, RUXNPVG_IOCTL_SURFACE_IMPORT, &arg, sizeof(arg),
                         &arg, sizeof(arg));
   if (ret)
      return ret;
   *out = (struct pvg_bo_info){
      .handle = arg.handle,
      .width = arg.width,
      .height = arg.height,
      .pitch = arg.pitch,
      .size = arg.size,
      .cpu = NULL,
   };
   return 0;
}

int
pvg_platform_query_my_surfaces(struct pvg_platform *p,
                               struct pvg_my_surface_entry *entries,
                               uint32_t max_entries, uint32_t *total_out)
{
   struct ruxnwddm_escape_my_surfaces q;
   memset(&q, 0, sizeof(q));
   fill_header(&q.header, RUXNWDDM_ESCAPE_MY_SURFACES);

   NTSTATUS kmt = send_escape_raw(p->escape, p->adapter, 0, &q, sizeof(q));

   if (kmt < 0)
      return ntstatus_to_errno(kmt);
   if (q.header.status != 0)
      return ntstatus_to_errno((NTSTATUS)q.header.status);

   uint32_t n = q.count < max_entries ? q.count : max_entries;
   for (uint32_t i = 0; i < n; i++) {
      entries[i] = (struct pvg_my_surface_entry){
         .surface_token = q.entries[i].surface_token,
         .width = q.entries[i].width,
         .height = q.entries[i].height,
         .format = q.entries[i].format,
         .flags = q.entries[i].flags,
      };
   }
   if (total_out)
      *total_out = q.total;
   return (int)n;
}

int
pvg_platform_prime_import(struct pvg_platform *p, int fd, bool *surface,
                          struct pvg_bo_info *out)
{
   (void)p;
   (void)fd;
   (void)surface;
   (void)out;
   return -ENOSYS;
}

int
pvg_platform_prime_export(struct pvg_platform *p, uint32_t handle)
{
   (void)p;
   (void)handle;
   return -ENOSYS;
}
