/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 *
 * Pure C11 Dekker doorbell, liveness, layout, and ring arithmetic helpers for
 * the Linux Split-ICD transport (parity with Windows vk_split_win.h).
 */

#ifndef KS_RING_HELPERS_H
#define KS_RING_HELPERS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "kosm_protocol.h"

#define KS_ROOM_SPIN_ITERS 200u

/* Dekker doorbell decision paired with kosm_host_ring.c and kosm_host_vk.c.
 * Caller must store-release hdr->ring_head and execute an __ATOMIC_SEQ_CST
 * fence before calling this helper. Suppress doorbell writes only when the
 * device page is live (dp != NULL && magic == KOSM_MAGIC) and the active host
 * reader (kosm-ring, or kvk-decode once Split-ICD is active) is awake. */
static inline bool
ks_should_ring_doorbell(const struct kosm_device_page *dp,
                        const struct kosm_ctx_header *hdr,
                        bool vk_split_active)
{
   if (!dp || __atomic_load_n(&dp->magic, __ATOMIC_ACQUIRE) != KOSM_MAGIC)
      return true;
   if (__atomic_load_n(&dp->helper_sleeping, __ATOMIC_ACQUIRE) == 0u)
      return false;
   if (vk_split_active && hdr &&
       __atomic_load_n(&hdr->vk_sleeping, __ATOMIC_ACQUIRE) == 0u)
      return false;
   return true;
}

static inline bool
ks_helper_alive(const struct kosm_device_page *dp,
                const struct kosm_ctx_header *hdr,
                bool lost)
{
   if (lost || !dp || !hdr)
      return false;
   if (__atomic_load_n(&dp->magic, __ATOMIC_ACQUIRE) != KOSM_MAGIC)
      return false;
   return __atomic_load_n(&hdr->state, __ATOMIC_ACQUIRE) == KOSM_STATE_OK &&
          __atomic_load_n(&dp->helper_state, __ATOMIC_ACQUIRE) == KOSM_HELPER_READY;
}

static inline bool
ks_layout_valid(const struct kosm_ctx_header *h, uint64_t sz)
{
   if (!h || sz < sizeof(*h))
      return false;
   if (h->magic != KOSM_MAGIC || (h->version >> 16) != KOSM_VERSION_MAJOR)
      return false;
   if (h->queues == 0u || h->queues > KOSM_MAX_QUEUES)
      return false;
   if (h->ring_size < 4096u || (h->ring_size & (h->ring_size - 1u)) != 0u)
      return false;
   if (h->compl_count == 0u || (h->compl_count & (h->compl_count - 1u)) != 0u)
      return false;
   if (h->values_count < 2u || h->events_count <= KOSM_GATE_SLOTS + 1u ||
       h->regions_count < 2u)
      return false;
   if (h->ring_offset < sizeof(*h) || (h->ring_offset & 7u) != 0u ||
       h->compl_offset < sizeof(*h) || (h->compl_offset & 7u) != 0u ||
       h->values_offset < sizeof(*h) || (h->values_offset & 7u) != 0u ||
       h->events_offset < sizeof(*h) || (h->events_offset & 7u) != 0u ||
       h->regions_offset < sizeof(*h) || (h->regions_offset & 7u) != 0u)
      return false;

   const uint64_t offs[5] = {
      h->ring_offset,
      h->compl_offset,
      h->values_offset,
      h->events_offset,
      h->regions_offset,
   };
   const uint64_t lens[5] = {
      (uint64_t)h->ring_size,
      (uint64_t)h->compl_count * sizeof(struct kosm_completion),
      (uint64_t)h->values_count * sizeof(struct kosm_value_slot),
      (uint64_t)h->events_count * sizeof(uint64_t),
      (uint64_t)h->regions_count * sizeof(struct kosm_region_slot),
   };
   for (unsigned i = 0; i < 5u; i++) {
      if (offs[i] > sz || lens[i] > sz - offs[i])
         return false;
   }
   for (unsigned i = 0; i < 5u; i++) {
      uint64_t end_i = offs[i] + lens[i];
      for (unsigned j = i + 1u; j < 5u; j++) {
         uint64_t end_j = offs[j] + lens[j];
         if (offs[i] < end_j && offs[j] < end_i)
            return false;
      }
   }
   return true;
}

static inline uint32_t
ks_ring_need(uint64_t head, uint32_t ring_size, uint32_t bytes, uint32_t *pad_out)
{
   uint32_t idx = (uint32_t)(head & (ring_size - 1u));
   uint32_t pad = bytes > ring_size - idx ? (ring_size - idx) : 0u;
   if (pad_out)
      *pad_out = pad;
   return pad + bytes;
}

static inline bool
ks_ring_has_room(uint64_t head, uint64_t tail, uint32_t ring_size, uint64_t need)
{
   if (tail > head)
      return false;
   uint64_t used = head - tail;
   return need <= (uint64_t)ring_size && used <= (uint64_t)ring_size &&
          (uint64_t)ring_size - used >= need;
}

static inline uint64_t
ks_ring_wait_target(uint64_t head, uint32_t ring_size, uint64_t need)
{
   uint64_t keep = need <= (uint64_t)ring_size ? ((uint64_t)ring_size - need) : 0ull;
   return head > keep ? (head - keep) : 0ull;
}

static inline bool
ks_ring_should_auto_flush(uint64_t ring_head, uint64_t published_head,
                          uint32_t ring_size)
{
   uint32_t threshold = ring_size >> 2;
   if (threshold < 4096u)
      threshold = 4096u;
   return ring_head - published_head >= (uint64_t)threshold;
}

#endif /* KS_RING_HELPERS_H */
