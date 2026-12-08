/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * libkosm_host: a region of kind KOSM_REGION_PAGES (PROTOCOL.md section 6).
 * Its bytes are pieces of guest RAM that do not lie in a row. Metal wraps
 * one range of this process's addresses as a buffer, so the pieces are
 * shown here a second time, one after the other in a range of their own
 * (mach_vm_remap, shared, no copy): the same pages the guest writes.
 */
#include "kosm_host_priv.h"
#include "kosm_host_dump.h"

#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

uint8_t *
kh_pieces_map(struct kosm_host *h, uint32_t ctx, uint32_t region,
              uint64_t table_gpa, uint32_t count, uint64_t size, char *why,
              size_t why_len)
{
   if (count == 0 || count > KOSM_REGION_PIECES_MOST ||
       (table_gpa & (KOSM_HOST_PAGE - 1))) {
      snprintf(why, why_len, "a table of %u pieces at %#llx", count,
               (unsigned long long)table_gpa);
      return NULL;
   }
   const uint64_t table_bytes = (uint64_t)count * sizeof(struct kosm_region_piece);
   const uint64_t table_mapped =
      (table_bytes + KOSM_HOST_PAGE - 1) & ~(uint64_t)(KOSM_HOST_PAGE - 1);
   const void *guest_table = h->cfg.map(h->cfg.user, ctx, region,
                                        KOSM_REGION_GUEST, table_gpa,
                                        table_mapped);
   if (!guest_table) {
      snprintf(why, why_len, "the table at %#llx is not guest memory",
               (unsigned long long)table_gpa);
      return NULL;
   }
   /* the guest's bytes are copied before anything checks them */
   struct kosm_region_piece *table = malloc(table_bytes);
   if (!table) {
      snprintf(why, why_len, "out of memory");
      return NULL;
   }
   memcpy(table, guest_table, table_bytes);
   if (kh_dump_on())
      kh_dump(KOSM_DUMP_G, ctx, region, table_gpa, table, (uint32_t)table_bytes);
   uint64_t pages = 0;
   for (uint32_t i = 0; i < count; i++) {
      if (table[i].pad || table[i].pages == 0 ||
          (kosm_u64_get(table[i].gpa) & (KOSM_HOST_PAGE - 1))) {
         snprintf(why, why_len, "piece %u of %u is not a run of pages", i,
                  count);
         free(table);
         return NULL;
      }
      pages += table[i].pages;
   }
   if (pages * KOSM_HOST_PAGE != size) {
      snprintf(why, why_len, "%u pieces hold %llu pages, the region %llu",
               count, (unsigned long long)pages,
               (unsigned long long)(size / KOSM_HOST_PAGE));
      free(table);
      return NULL;
   }

   const mach_port_t task = mach_task_self();
   mach_vm_address_t base = 0;
   if (mach_vm_allocate(task, &base, size, VM_FLAGS_ANYWHERE) != KERN_SUCCESS) {
      snprintf(why, why_len, "no room for a range of %llu bytes",
               (unsigned long long)size);
      free(table);
      return NULL;
   }
   uint64_t at = 0;
   for (uint32_t i = 0; i < count; i++) {
      const uint64_t bytes = (uint64_t)table[i].pages * KOSM_HOST_PAGE;
      void *piece = h->cfg.map(h->cfg.user, ctx, region, KOSM_REGION_GUEST,
                               kosm_u64_get(table[i].gpa), bytes);
      mach_vm_address_t to = base + at;
      vm_prot_t cur = 0, max = 0;
      kern_return_t kr =
         piece ? mach_vm_remap(task, &to, bytes, 0,
                               VM_FLAGS_FIXED | VM_FLAGS_OVERWRITE, task,
                               (mach_vm_address_t)(uintptr_t)piece, FALSE,
                               &cur, &max, VM_INHERIT_NONE)
               : KERN_INVALID_ADDRESS;
      if (kr != KERN_SUCCESS || to != base + at ||
          (cur & (VM_PROT_READ | VM_PROT_WRITE)) !=
             (VM_PROT_READ | VM_PROT_WRITE)) {
         snprintf(why, why_len, "piece %u of %u at %#llx (%llu bytes): %s", i,
                  count, (unsigned long long)kosm_u64_get(table[i].gpa),
                  (unsigned long long)bytes,
                  piece ? "could not be shown again" : "not guest memory");
         mach_vm_deallocate(task, base, size);
         free(table);
         return NULL;
      }
      at += bytes;
   }
   free(table);
   return (uint8_t *)(uintptr_t)base;
}

void
kh_pieces_unmap(uint8_t *ptr, uint64_t size)
{
   if (ptr)
      mach_vm_deallocate(mach_task_self(), (mach_vm_address_t)(uintptr_t)ptr,
                         size);
}
