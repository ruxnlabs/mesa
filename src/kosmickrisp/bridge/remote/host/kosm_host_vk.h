/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Host-side Split-ICD Vulkan executor interface inside libkosm_host.dylib.
 * Drives native macOS libvulkan_kosmickrisp.dylib loaded dynamically via dlopen.
 */
#ifndef KOSM_HOST_VK_H
#define KOSM_HOST_VK_H 1

#include <stdbool.h>
#include <stdint.h>

struct kosm_host;
struct kh_ctx;
struct kh_vk_host;
struct kh_vk_ctx;

/* Probe and load sibling libvulkan_kosmickrisp.dylib, inject h->device,
 * create the shared host VkInstance, and cache physical device properties.
 * Returns true if KOSM_FEATURE_VK_SPLIT should be advertised. */
bool kh_vk_host_init(struct kosm_host *h);

/* Destroy the shared host VkInstance and unload the native Vulkan ICD. */
void kh_vk_host_fini(struct kosm_host *h);

/* Handle KOSM_OP_VK_INIT on a fresh context (ring thread, pos == 0).
 * Writes struct kvk_init_reply, switches c->is_vk_split = true, and starts
 * the dedicated kvk-decode and kvk-complete threads. */
uint32_t kh_vk_ctx_init(struct kosm_host *h, struct kh_ctx *c,
                        const uint32_t *rec, uint32_t words, uint64_t pos);

/* Wake a Split-ICD context's kvk-decode thread (called by kosm-ring on new
 * ring_head / finished region maps, or on refusal/close). */
void kh_vk_ctx_wake(struct kh_ctx *c);

/* Bounded wait (up to timeout_ms) for a Split-ICD producer context's queue
 * to submit commit_no (advancing c->q[queue_idx].handed >= commit_no). */
void kh_vk_wait_handed(struct kh_ctx *c, uint32_t queue_idx,
                       uint64_t commit_no, uint32_t timeout_ms);

/* Stop kvk-decode / kvk-complete, wait idle on all live host VkDevices,
 * destroy all remaining Vulkan objects in reverse dependency order, and
 * free c->vk. Safe no-op for non-Split-ICD contexts. */
void kh_vk_ctx_destroy(struct kh_ctx *c);

#endif /* KOSM_HOST_VK_H */
