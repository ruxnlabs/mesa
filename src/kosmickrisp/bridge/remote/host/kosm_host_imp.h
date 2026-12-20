/*
 * Copyright 2026 the Guesthouse authors
 * SPDX-License-Identifier: MIT
 *
 * Cached Objective-C IMP tables for hot Metal 4 encoder, argument table, and
 * command buffer methods. Concrete classes are resolved once at object/pass
 * creation into lock-free append-only per-class tables in kosm_host_extra.m,
 * avoiding per-draw objc_msgSend, object_getClass, and C-bridge trampolines.
 */
#ifndef KOSM_HOST_IMP_H
#define KOSM_HOST_IMP_H 1

#include <stddef.h>
#include <stdint.h>

#include "../../mtl_types.h"

#define KH_IMP_MAX_CLASSES 8u

struct kh_mtl_resource_id {
   uint64_t _impl;
};

struct kh_ns_range {
   uint64_t location;
   uint64_t length;
};

struct kh_arg_table_imps {
   void *cls;
   void *sel_set_address;
   void (*set_address)(void *, void *, uint64_t, uint64_t);
   void *sel_set_texture;
   void (*set_texture)(void *, void *, struct kh_mtl_resource_id, uint64_t);
   void *sel_set_resource;
   void (*set_resource)(void *, void *, struct kh_mtl_resource_id, uint64_t);
};

struct kh_common_enc_imps {
   void *sel_end_encoding;
   void (*end_encoding)(void *, void *);
   void *sel_barrier_after_queue_stages;
   void (*barrier_after_queue_stages)(void *, void *, uint64_t, uint64_t, uint64_t);
   void *sel_barrier_after_stages;
   void (*barrier_after_stages)(void *, void *, uint64_t, uint64_t, uint64_t);
   void *sel_barrier_after_encoder_stages;
   void (*barrier_after_encoder_stages)(void *, void *, uint64_t, uint64_t, uint64_t);
   void *sel_update_fence;
   void (*update_fence)(void *, void *, void *, uint64_t);
   void *sel_wait_for_fence;
   void (*wait_for_fence)(void *, void *, void *, uint64_t);
};

struct kh_render_enc_imps {
   void *cls;
   struct kh_common_enc_imps common;
   void *sel_draw_indexed;
   void (*draw_indexed)(void *, void *, uint64_t, uint64_t, uint64_t, uint64_t,
                        uint64_t, uint64_t, int64_t, uint64_t);
   void *sel_draw_primitives;
   void (*draw_primitives)(void *, void *, uint64_t, uint64_t, uint64_t,
                           uint64_t, uint64_t);
   void *sel_set_arg_table;
   void (*set_arg_table)(void *, void *, void *, uint64_t);
   void *sel_set_pipeline;
   void (*set_pipeline)(void *, void *, void *);
   void *sel_set_depth_stencil;
   void (*set_depth_stencil)(void *, void *, void *);
   void *sel_set_viewports;
   void (*set_viewports)(void *, void *, const struct mtl_viewport *, uint64_t);
   void *sel_set_scissors;
   void (*set_scissors)(void *, void *, const struct mtl_scissor_rect *, uint64_t);
   void *sel_set_cull_mode;
   void (*set_cull_mode)(void *, void *, uint64_t);
   void *sel_set_front_winding;
   void (*set_front_winding)(void *, void *, uint64_t);
   void *sel_set_depth_clip;
   void (*set_depth_clip)(void *, void *, uint64_t);
   void *sel_set_stencil_ref;
   void (*set_stencil_ref)(void *, void *, uint32_t, uint32_t);
   void *sel_set_depth_bias;
   void (*set_depth_bias)(void *, void *, float, float, float);
   void *sel_draw_indexed_indirect;
   void (*draw_indexed_indirect)(void *, void *, uint64_t, uint64_t, uint64_t,
                                 uint64_t, uint64_t);
   void *sel_draw_indirect;
   void (*draw_indirect)(void *, void *, uint64_t, uint64_t);
   void *sel_set_blend_color;
   void (*set_blend_color)(void *, void *, float, float, float, float);
   void *sel_set_visibility_mode;
   void (*set_visibility_mode)(void *, void *, uint64_t, uint64_t);
   void *sel_set_depth_bounds;
   void (*set_depth_bounds)(void *, void *, float, float);
   void *sel_set_fill_mode;
   void (*set_fill_mode)(void *, void *, uint64_t);
};

struct kh_compute_enc_imps {
   void *cls;
   struct kh_common_enc_imps common;
   void *sel_set_pipeline;
   void (*set_pipeline)(void *, void *, void *);
   void *sel_set_arg_table;
   void (*set_arg_table)(void *, void *, void *);
   void *sel_dispatch_threads;
   void (*dispatch_threads)(void *, void *, struct mtl_size, struct mtl_size);
   void *sel_dispatch_groups;
   void (*dispatch_groups)(void *, void *, struct mtl_size, struct mtl_size);
   void *sel_dispatch_groups_indirect;
   void (*dispatch_groups_indirect)(void *, void *, uint64_t, struct mtl_size);
   void *sel_copy_buffer;
   void (*copy_buffer)(void *, void *, void *, uint64_t, void *, uint64_t, uint64_t);
   void *sel_fill_buffer;
   void (*fill_buffer)(void *, void *, void *, struct kh_ns_range, uint8_t);
};

struct kh_cmdbuf_imps {
   void *cls;
   void *sel_begin;
   void (*begin)(void *, void *, void *);
   void *sel_end;
   void (*end)(void *, void *);
};

/* kosm_host_extra.m */
const struct kh_arg_table_imps *kh_imp_arg_table(void *table);
const struct kh_render_enc_imps *kh_imp_render_enc(void *enc);
const struct kh_compute_enc_imps *kh_imp_compute_enc(void *enc);
const struct kh_cmdbuf_imps *kh_imp_cmdbuf(void *cb);
void kh_imp_class_counts(uint32_t *arg, uint32_t *render, uint32_t *compute,
                         uint32_t *cb);

#endif /* KOSM_HOST_IMP_H */
