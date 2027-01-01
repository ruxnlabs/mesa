/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * A module that has every part of the form: every instruction the builder
 * makes, every kind of constant, a global, attributes of each kind, a phi,
 * a value used before it is made, and metadata. It is checked and written;
 * with a file name the bitcode goes there, for LLVM's tools to read
 * (tools/pvg-bitcode/test-form.sh in the project this was written in).
 *
 * Usage: air_ir_test [OUT.bc]
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "air_ir.h"

#define CHECK(x)                                                               \
   do {                                                                        \
      if (!(x)) {                                                              \
         fprintf(stderr, "air_ir_test: %s:%d: %s\n", __FILE__, __LINE__, #x);  \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static bool
instr_in_function(const struct air_function *f, const struct air_value *target)
{
   air_foreach_block(block, f) {
      air_foreach_instr(v, block) {
         if (v == target)
            return true;
      }
   }
   return false;
}

static void
test_optimizer_regressions(void)
{
   struct air_module *m = air_module_create("opt_regressions");
   air_module_set_triple(m, "air64_v29-apple-macosx27.2.0");
   struct air_type *i1 = air_type_int(m, 1);
   struct air_type *i8 = air_type_int(m, 8);
   struct air_type *i32 = air_type_int(m, 32);
   struct air_type *i64 = air_type_int(m, 64);
   struct air_type *f32 = air_type_float(m);
   struct air_type *p1 = air_type_pointer(m, 1);
   struct air_type *v4f32 = air_type_vector(m, f32, 4);
   struct air_type *ret_t = air_type_struct(
      m, (struct air_type *[]){p1, p1, p1, p1, f32, i64, i64}, 7, false);
   struct air_type *fn_t = air_type_function(
      m, ret_t, (struct air_type *[]){p1, i64, v4f32, v4f32}, 4, false);
   struct air_global *g1 = air_add_global(m, "g1", i32, 1);
   struct air_global *g2 = air_add_global(m, "g2", i32, 1);
   struct air_function *fn = air_add_function(m, "regress", fn_t);
   struct air_block *entry = air_append_block(fn);
   struct air_builder b = {.module = m};
   air_position_at_end(&b, entry);

   struct air_value *base = air_function_param(fn, 0);
   struct air_value *off = air_function_param(fn, 1);
   struct air_value *va = air_function_param(fn, 2);
   struct air_value *vb = air_function_param(fn, 3);

   /* P0 #1: chained byte GEPs widening i32 sum to i64, skipping i64 overflow. */
   struct air_value *g_step1 = air_build_gep(
      &b, i8, base, (struct air_value *[]){air_const_int(i32, 2000000000u)}, 1);
   struct air_value *g_step2 = air_build_gep(
      &b, i8, g_step1, (struct air_value *[]){air_const_int(i32, 2000000000u)},
      1);
   struct air_value *go_step1 = air_build_gep(
      &b, i8, base,
      (struct air_value *[]){air_const_int(i64, (uint64_t)INT64_MAX)}, 1);
   struct air_value *go_step2 = air_build_gep(
      &b, i8, go_step1, (struct air_value *[]){air_const_int(i64, 1)}, 1);

   /* P1 #4: inttoptr(ptrtoint(p to i32)) must not fold to p. */
   struct air_value *p2i32 = air_build_cast(&b, AIR_OP_PTRTOINT, base, i32);
   struct air_value *i2p_trunc = air_build_cast(&b, AIR_OP_INTTOPTR, p2i32, p1);

   /* P1 #5: inttoptr(add(ptrtoint(p), off)) must not rewrite to gep. */
   struct air_value *p2i64 = air_build_cast(&b, AIR_OP_PTRTOINT, base, i64);
   struct air_value *addr_add = air_build_binop(&b, AIR_OP_ADD, p2i64, off);
   struct air_value *i2p_add = air_build_cast(&b, AIR_OP_INTTOPTR, addr_add, p1);

   /* P2 #7: extractelement(shufflevector) with i1 index must emit i32 lane. */
   struct air_value *mask = air_const_vector(
      (struct air_value *[]){air_const_int(i32, 0), air_const_int(i32, 2)}, 2);
   struct air_value *shuf = air_build_shuffle_vector(&b, va, vb, mask);
   struct air_value *ext =
      air_build_extract_element(&b, shuf, air_const_int(i1, 1));

   /* P2 #8: CONST_CAST of distinct globals must not compare equal;
    * distinct CONST_CAST nodes of the same global must compare equal. */
   struct air_value *cg1 = air_const_cast(AIR_OP_PTRTOINT, &g1->value, i64);
   struct air_value *cg1_dup = air_const_cast(AIR_OP_PTRTOINT, &g1->value, i64);
   struct air_value *cg2 = air_const_cast(AIR_OP_PTRTOINT, &g2->value, i64);
   struct air_value *diff_globals = air_build_binop(&b, AIR_OP_SUB, cg1, cg2);
   struct air_value *same_globals =
      air_build_binop(&b, AIR_OP_SUB, cg1, cg1_dup);

   struct air_value *rv = air_const_undef(ret_t);
   rv = air_build_insert_value(&b, rv, g_step2, 0);
   rv = air_build_insert_value(&b, rv, go_step2, 1);
   rv = air_build_insert_value(&b, rv, i2p_trunc, 2);
   rv = air_build_insert_value(&b, rv, i2p_add, 3);
   rv = air_build_insert_value(&b, rv, ext, 4);
   rv = air_build_insert_value(&b, rv, diff_globals, 5);
   rv = air_build_insert_value(&b, rv, same_globals, 6);
   air_build_ret(&b, rv);

   char *error = NULL;
   CHECK(air_module_check(m, &error));
   air_module_optimize(m);
   CHECK(air_module_check(m, &error));

   struct air_value *ret = air_block_terminator(entry);
   CHECK(ret && ret->instr.op == AIR_OP_RET);
   struct air_value *res[7] = {0};
   struct air_value *cur = ret->instr.operands[0];
   while (cur->kind == AIR_VALUE_INSTR && cur->instr.op == AIR_OP_INSERTVALUE) {
      res[cur->instr.indices[0]] = cur->instr.operands[1];
      cur = cur->instr.operands[0];
   }

   /* P0 #1 assertions. */
   CHECK(res[0]->kind == AIR_VALUE_INSTR && res[0]->instr.op == AIR_OP_GEP);
   CHECK(res[0]->instr.operands[0] == base);
   CHECK(res[0]->instr.operands[1]->kind == AIR_VALUE_CONST_INT);
   CHECK(res[0]->instr.operands[1]->type == i64);
   CHECK(res[0]->instr.operands[1]->integer == 4000000000ull);
   CHECK(res[1]->kind == AIR_VALUE_INSTR && res[1]->instr.op == AIR_OP_GEP);
   CHECK(res[1]->instr.operands[0]->kind == AIR_VALUE_INSTR &&
         res[1]->instr.operands[0]->instr.op == AIR_OP_GEP);
   CHECK(res[1]->instr.operands[0]->instr.operands[0] == base);

   /* P1 #4 assertion. */
   CHECK(res[2] == i2p_trunc);
   CHECK(res[2]->kind == AIR_VALUE_INSTR && res[2]->instr.op == AIR_OP_INTTOPTR);

   /* P1 #5 assertion. */
   CHECK(res[3] == i2p_add);
   CHECK(res[3]->kind == AIR_VALUE_INSTR && res[3]->instr.op == AIR_OP_INTTOPTR);

   /* P2 #7 assertion. */
   CHECK(res[4]->kind == AIR_VALUE_INSTR &&
         res[4]->instr.op == AIR_OP_EXTRACTELEMENT);
   CHECK(res[4]->instr.operands[0] == va);
   CHECK(res[4]->instr.operands[1]->kind == AIR_VALUE_CONST_INT);
   CHECK(res[4]->instr.operands[1]->type == i32);
   CHECK(res[4]->instr.operands[1]->integer == 2);

   /* P2 #8 assertions. */
   CHECK(res[5]->kind == AIR_VALUE_INSTR && res[5]->instr.op == AIR_OP_SUB);
   CHECK(res[6]->kind == AIR_VALUE_CONST_INT && res[6]->integer == 0);

   air_module_destroy(m);
}

static void
test_optimizer_uses(void)
{
   struct air_module *m = air_module_create("uses");
   struct air_type *i1 = air_type_int(m, 1);
   struct air_type *i32 = air_type_int(m, 32);
   struct air_type *fn_t =
      air_type_function(m, i32, (struct air_type *[]){i32, i1}, 2, false);
   struct air_function *fn = air_add_function(m, "uses", fn_t);
   struct air_value *arg = air_function_param(fn, 0);
   struct air_block *entry = air_append_block(fn);
   struct air_block *loop = air_append_block(fn);
   struct air_block *latch = air_append_block(fn);
   struct air_block *done = air_append_block(fn);
   struct air_builder b = {.module = m};

   air_position_at_end(&b, entry);
   struct air_value *initial =
      air_build_binop(&b, AIR_OP_ADD, arg, air_const_int(i32, 1));
   air_build_br(&b, loop);
   air_position_at_end(&b, loop);
   struct air_value *phi = air_build_phi(&b, i32);
   air_build_cond_br(&b, air_function_param(fn, 1), latch, done);

   air_position_at_end(&b, latch);
   /* CSE stays in this block even though entry has the same expression. */
   struct air_value *first =
      air_build_binop(&b, AIR_OP_ADD, arg, air_const_int(i32, 1));
   struct air_value *sum = phi;
   for (unsigned i = 0; i < 512; i++) {
      struct air_value *dup =
         air_build_binop(&b, AIR_OP_ADD, arg, air_const_int(i32, 1));
      struct air_value *add = air_build_binop(&b, AIR_OP_ADD, sum, dup);
      sum = air_build_binop(&b, AIR_OP_ADD, add, air_const_int(i32, 0));
   }
   /* A slot rewritten by folding must no longer follow its old value.
    * Replacing the result updates the already visited loop header. */
   struct air_value *sub = air_build_binop(&b, AIR_OP_SUB, sum, first);
   struct air_value *neg =
      air_build_binop(&b, AIR_OP_SUB, air_const_int(i32, 0), first);
   struct air_value *next = air_build_binop(&b, AIR_OP_ADD, sum, neg);
   air_build_br(&b, loop);
   air_phi_add_incoming(phi, initial, entry);
   air_phi_add_incoming(phi, next, latch);

   air_position_at_end(&b, done);
   air_build_ret(&b, phi);
   char *error = NULL;
   CHECK(air_module_check(m, &error));
   air_module_optimize(m);
   CHECK(air_module_check(m, &error));
   CHECK(phi->instr.operands[0] == initial);
   CHECK(phi->instr.operands[1] == sub);
   CHECK(!instr_in_function(fn, next) && !instr_in_function(fn, neg));
   CHECK(sub->instr.operands[1] == first);
   sum = sub->instr.operands[0];
   for (unsigned i = 0; i < 512; i++) {
      CHECK(sum->instr.op == AIR_OP_ADD && sum->instr.operands[1] == first);
      sum = sum->instr.operands[0];
   }
   CHECK(sum == phi);
   air_module_destroy(m);
}

static void
test_chained_identity_bitcast_phi(void)
{
   /* P2 #9: Pass 1 in air_module_type_pointers() must peel chained identity
    * bitcasts referenced by a loop-header phi before deleting them. */
   struct air_module *m = air_module_create("chained_bitcast");
   air_module_set_triple(m, "air64_v29-apple-macosx27.2.0");
   struct air_type *i1 = air_type_int(m, 1);
   struct air_type *i64 = air_type_int(m, 64);
   struct air_type *f32 = air_type_float(m);
   struct air_type *p1 = air_type_pointer(m, 1);
   struct air_type *p1_f32 = air_type_typed_pointer(m, f32, 1);
   struct air_type *fn_t =
      air_type_function(m, f32, (struct air_type *[]){i64, i1}, 2, false);
   struct air_function *fn = air_add_function(m, "chained", fn_t);
   struct air_value *addr = air_function_param(fn, 0);
   struct air_value *cond = air_function_param(fn, 1);

   struct air_block *entry = air_append_block(fn);
   struct air_block *loop = air_append_block(fn);
   struct air_block *latch = air_append_block(fn);
   struct air_block *done = air_append_block(fn);
   struct air_builder b = {.module = m};

   air_position_at_end(&b, entry);
   struct air_value *p = air_build_cast(&b, AIR_OP_INTTOPTR, addr, p1);
   air_build_br(&b, loop);

   air_position_at_end(&b, loop);
   struct air_value *phi = air_build_phi(&b, p1_f32);
   struct air_value *val = air_build_load(&b, f32, phi, 4);
   air_build_cond_br(&b, cond, latch, done);

   /* Place chained identity bitcasts after loop so Pass 1 visits phi first. */
   air_position_at_end(&b, latch);
   struct air_value *bc1 = air_build_cast(&b, AIR_OP_BITCAST, p, p1_f32);
   struct air_value *bc2 = air_build_cast(&b, AIR_OP_BITCAST, bc1, p1_f32);
   air_build_br(&b, loop);
   air_phi_add_incoming(phi, p, entry);
   air_phi_add_incoming(phi, bc2, latch);

   air_position_at_end(&b, done);
   air_build_ret(&b, val);

   char *error = NULL;
   if (!air_module_type_pointers(m, &error)) {
      fprintf(stderr, "air_ir_test: %s\n", error);
      exit(1);
   }
   CHECK(phi->instr.operands[0] == p);
   CHECK(phi->instr.operands[1] == p);
   CHECK(instr_in_function(fn, p));
   CHECK(!instr_in_function(fn, bc1));
   CHECK(!instr_in_function(fn, bc2));
   air_foreach_block(block, fn) {
      air_foreach_instr(v, block) {
         for (unsigned i = 0; i < v->instr.num_operands; i++) {
            struct air_value *op = v->instr.operands[i];
            if (op->kind == AIR_VALUE_INSTR)
               CHECK(instr_in_function(fn, op));
         }
      }
   }

   void *data = NULL;
   size_t size = 0;
   if (!air_write_bitcode(m, &data, &size, &error)) {
      fprintf(stderr, "air_ir_test: %s\n", error);
      exit(1);
   }
   free(data);
   air_module_destroy(m);
}

int
main(int argc, char **argv)
{
   test_optimizer_regressions();
   test_optimizer_uses();
   test_chained_identity_bitcast_phi();

   struct air_module *m = air_module_create("test");
   air_module_set_triple(m, "air64_v29-apple-macosx27.2.0");
   air_module_set_data_layout(m, "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-"
                                 "i32:32:32-i64:64:64-f32:32:32-f64:64:64-"
                                 "n8:16:32");

   struct air_type *v = air_type_void(m);
   struct air_type *i1 = air_type_int(m, 1);
   struct air_type *i8 = air_type_int(m, 8);
   struct air_type *i16 = air_type_int(m, 16);
   struct air_type *i32 = air_type_int(m, 32);
   struct air_type *i64 = air_type_int(m, 64);
   struct air_type *f16 = air_type_half(m);
   struct air_type *f32 = air_type_float(m);
   struct air_type *f64 = air_type_double(m);
   struct air_type *p0 = air_type_pointer(m, 0);
   struct air_type *p1 = air_type_pointer(m, 1);
   struct air_type *p2 = air_type_pointer(m, 2);
   struct air_type *v4f32 = air_type_vector(m, f32, 4);
   struct air_type *v2i32 = air_type_vector(m, i32, 2);
   struct air_type *v4i32 = air_type_vector(m, i32, 4);
   struct air_type *a4i32 = air_type_array(m, i32, 4);
   struct air_type *a2p2 = air_type_array(m, p2, 2);
   struct air_type *s = air_type_struct(m, (struct air_type *[]){v4f32, i8}, 2,
                                        false);
   struct air_type *packed =
      air_type_struct(m, (struct air_type *[]){v4f32, f32}, 2, true);

   /* Types are made once. */
   CHECK(air_type_int(m, 32) == i32);
   CHECK(air_type_vector(m, f32, 4) == v4f32);
   CHECK(air_type_struct(m, (struct air_type *[]){v4f32, i8}, 2, false) == s);
   CHECK(air_type_bit_size(f16) == 16 && air_type_components(v4f32) == 4);

   /* Constants. */
   CHECK(air_const_int_value(air_const_int(i8, 0xff), true) == ~0ull);
   CHECK(air_const_float_value(air_const_float(f16, 1.5)) == 1.5);
   CHECK(air_const_float(f32, 0.5)->float_bits == 0x3f000000);
   CHECK(air_value_is_null(air_const_null(v4f32)));
   CHECK(!air_value_is_null(air_const_float(f32, -0.0)));

   /* A global with a constant array in it. */
   struct air_value *elements[4];
   for (unsigned i = 0; i < 4; i++)
      elements[i] = air_const_int(i32, i * 3);
   struct air_global *g = air_add_global(m, "table", a4i32, 2);
   g->initializer = air_const_aggregate(a4i32, elements, 4);
   g->constant = true;
   g->linkage = AIR_LINKAGE_INTERNAL;
   g->unnamed_addr = true;
   g->align = 4;

   /* Declared functions, with attributes. */
   struct air_type *math_type =
      air_type_function(m, f32, (struct air_type *[]){f32}, 1, false);
   struct air_function *sqrt_fn = air_add_function(m, "air.fast_sqrt.f32",
                                                   math_type);
   air_function_add_attr(sqrt_fn, &(struct air_attr){
                                     .at = AIR_ATTR_AT_FUNCTION,
                                     .kind = AIR_ATTR_NOUNWIND});
   air_function_add_attr(sqrt_fn, &(struct air_attr){
                                     .at = AIR_ATTR_AT_FUNCTION,
                                     .kind = AIR_ATTR_WILLRETURN});
   air_function_add_attr(sqrt_fn, &(struct air_attr){
                                     .at = AIR_ATTR_AT_FUNCTION,
                                     .kind = AIR_ATTR_MEMORY,
                                     .number = 0});
   air_function_add_attr(sqrt_fn, &(struct air_attr){
                                     .at = AIR_ATTR_AT_FUNCTION,
                                     .kind = AIR_ATTR_STRING,
                                     .key = "no-builtins"});
   air_function_add_attr(sqrt_fn, &(struct air_attr){
                                     .at = AIR_ATTR_AT_FUNCTION,
                                     .kind = AIR_ATTR_STRING,
                                     .key = "frame-pointer",
                                     .value = "all"});
   struct air_type *sample_type = air_type_function(
      m, s, (struct air_type *[]){p1, p2, f32}, 3, false);
   struct air_function *sample =
      air_add_function(m, "air.sample", sample_type);
   air_function_add_attr(sample, &(struct air_attr){
                                    .at = AIR_ATTR_AT_PARAM(0),
                                    .kind = AIR_ATTR_NOCAPTURE});
   air_function_add_attr(sample, &(struct air_attr){
                                    .at = AIR_ATTR_AT_PARAM(0),
                                    .kind = AIR_ATTR_READONLY});
   struct air_function *discard =
      air_add_function(m, "air.discard_fragment",
                       air_type_function(m, v, NULL, 0, false));
   CHECK(air_get_function(m, "air.sample") == sample);
   CHECK(air_function_is_declaration(sample));

   /* The function. */
   struct air_type *main_type = air_type_function(
      m, packed, (struct air_type *[]){v4f32, i32, p1, p0, p2, f64, i64}, 7,
      false);
   struct air_function *fn = air_add_function(m, "main0", main_type);
   air_function_add_attr(fn, &(struct air_attr){.at = AIR_ATTR_AT_PARAM(3),
                                                .kind = AIR_ATTR_BYVAL,
                                                .type = a2p2});
   struct air_value *in = air_function_param(fn, 0);
   struct air_value *n = air_function_param(fn, 1);
   struct air_value *buffer = air_function_param(fn, 2);
   struct air_value *samplers = air_function_param(fn, 3);
   struct air_value *texture_sampler = air_function_param(fn, 4);
   struct air_value *d = air_function_param(fn, 5);
   struct air_value *address = air_function_param(fn, 6);

   struct air_block *entry = air_append_block(fn);
   struct air_block *loop = air_append_block(fn);
   struct air_block *body = air_append_block(fn);
   struct air_block *done = air_append_block(fn);
   struct air_block *dead = air_append_block(fn);
   struct air_builder b = {.module = m};

   air_position_at_end(&b, entry);
   struct air_value *zero = air_const_int(i32, 0);
   struct air_value *one = air_const_int(i32, 1);
   struct air_value *x = air_build_extract_element(&b, in, zero);
   struct air_value *root =
      air_build_call(&b, math_type, sqrt_fn, &x, 1);
   air_set_fast_math(root, AIR_FAST_ALL);
   struct air_value *sum = air_build_binop(&b, AIR_OP_FADD, root, x);
   air_set_fast_math(sum, AIR_FAST_NNAN | AIR_FAST_NINF);
   struct air_value *ops[] = {
      air_build_binop(&b, AIR_OP_FSUB, sum, x),
      air_build_binop(&b, AIR_OP_FMUL, sum, x),
      air_build_binop(&b, AIR_OP_FDIV, sum, x),
      air_build_binop(&b, AIR_OP_FREM, sum, x),
      air_build_fneg(&b, sum),
   };
   struct air_value *ints[] = {
      air_build_binop(&b, AIR_OP_ADD, n, one),
      air_build_binop(&b, AIR_OP_SUB, n, one),
      air_build_binop(&b, AIR_OP_MUL, n, n),
      air_build_binop(&b, AIR_OP_UDIV, n, one),
      air_build_binop(&b, AIR_OP_SDIV, n, one),
      air_build_binop(&b, AIR_OP_UREM, n, one),
      air_build_binop(&b, AIR_OP_SREM, n, one),
      air_build_binop(&b, AIR_OP_SHL, n, one),
      air_build_binop(&b, AIR_OP_LSHR, n, one),
      air_build_binop(&b, AIR_OP_ASHR, n, one),
      air_build_binop(&b, AIR_OP_AND, n, one),
      air_build_binop(&b, AIR_OP_OR, n, one),
      air_build_binop(&b, AIR_OP_XOR, n, one),
      air_build_neg(&b, n),
      air_build_not(&b, n),
   };
   struct air_value *casts[] = {
      air_build_cast(&b, AIR_OP_TRUNC, n, i16),
      air_build_cast(&b, AIR_OP_ZEXT, n, i64),
      air_build_cast(&b, AIR_OP_SEXT, n, i64),
      air_build_cast(&b, AIR_OP_FPTOUI, x, i32),
      air_build_cast(&b, AIR_OP_FPTOSI, x, i32),
      air_build_cast(&b, AIR_OP_UITOFP, n, f32),
      air_build_cast(&b, AIR_OP_SITOFP, n, f32),
      air_build_cast(&b, AIR_OP_FPTRUNC, d, f16),
      air_build_cast(&b, AIR_OP_FPEXT, x, f64),
      air_build_cast(&b, AIR_OP_PTRTOINT, buffer, i64),
      air_build_cast(&b, AIR_OP_INTTOPTR, address, p1),
      air_build_cast(&b, AIR_OP_BITCAST, in, v4i32),
      air_build_cast(&b, AIR_OP_ADDRSPACECAST, buffer, p0),
   };
   (void)ops;
   (void)ints;
   struct air_value *lt = air_build_icmp(&b, AIR_ICMP_SLT, n, one);
   struct air_value *ge = air_build_fcmp(&b, AIR_FCMP_OGE, x, sum);
   air_set_fast_math(ge, AIR_FAST_ALL);
   struct air_value *both =
      air_build_binop(&b, AIR_OP_AND, lt, ge);
   struct air_value *chosen = air_build_select(&b, both, x, sum);
   struct air_value *vec = air_build_insert_element(&b, in, chosen, one);
   struct air_value *mask = air_const_vector(
      (struct air_value *[]){air_const_int(i32, 3), air_const_poison(i32),
                             air_const_int(i32, 1), zero},
      4);
   struct air_value *shuffled =
      air_build_shuffle_vector(&b, vec, air_const_poison(v4f32), mask);
   struct air_value *where =
      air_build_gep(&b, i8, buffer, (struct air_value *[]){n}, 1);
   struct air_value *loaded = air_build_load(&b, v4f32, where, 4);
   air_build_store(&b, shuffled, where, 16);
   struct air_value *element = air_build_gep(
      &b, a2p2, samplers, (struct air_value *[]){zero, one}, 2);
   element->instr.inbounds = true;
   struct air_value *sampler = air_build_load(&b, p2, element, 8);
   struct air_value *read = air_build_call(
      &b, sample_type, sample,
      (struct air_value *[]){casts[10], sampler, x}, 3);
   struct air_value *colour = air_build_extract_value(&b, read, 0);
   struct air_value *table = air_build_gep(
      &b, a4i32, &g->value, (struct air_value *[]){zero, n}, 2);
   struct air_value *from_table = air_build_load(&b, i32, table, 4);
   (void)texture_sampler;
   /* Memory of the function's own, written and read again. */
   struct air_value *own = air_build_alloca(&b, i32, 4);
   air_build_store(&b, from_table, own, 4);
   from_table = air_build_load(&b, i32, own, 4);
   /* A use before its value is made: the branch's condition is in the loop
    * block, made below. */
   air_build_br(&b, loop);

   air_position_at_end(&b, loop);
   struct air_value *i = air_build_phi(&b, i32);
   struct air_value *acc = air_build_phi(&b, v4f32);
   struct air_value *more = air_build_icmp(&b, AIR_ICMP_ULT, i, from_table);
   air_build_cond_br(&b, more, body, done);

   air_position_at_end(&b, body);
   struct air_value *next = air_build_binop(&b, AIR_OP_ADD, i, one);
   struct air_value *added = air_build_binop(&b, AIR_OP_FADD, acc, colour);
   air_build_call(&b, discard->type, discard, NULL, 0);
   air_build_br(&b, loop);

   air_phi_add_incoming(i, zero, entry);
   air_phi_add_incoming(i, next, body);
   air_phi_add_incoming(acc, loaded, entry);
   air_phi_add_incoming(acc, added, body);

   air_position_at_end(&b, done);
   struct air_value *result = air_build_insert_value(
      &b, air_const_undef(packed), acc, 0);
   /* Before the instruction just made: the builder's other place. */
   struct air_value *ret_value =
      air_build_insert_value(&b, result, air_const_float(f32, 0.25), 1);
   air_position_before(&b, ret_value);
   struct air_value *spare = air_build_extract_element(&b, acc, one);
   (void)spare;
   air_position_at_end(&b, done);
   air_build_ret(&b, ret_value);
   CHECK(air_block_terminator(done) != NULL);

   air_position_at_end(&b, dead);
   air_build_unreachable(&b);

   /* Every kind of constant, used where an instruction takes it. */
   air_position_before(&b, air_block_terminator(entry));
   struct air_value *halves = air_const_vector(
      (struct air_value *[]){air_const_float(f16, 0.5), air_const_float(f16, 0.5)},
      2);
   struct air_value *equal = air_const_vector(
      (struct air_value *[]){air_const_float(f32, 0.5), air_const_float(f32, 0.5),
                             air_const_float(f32, 0.5), air_const_float(f32, 0.5)},
      4);
   air_build_binop(&b, AIR_OP_FADD, equal, in);
   air_build_extract_element(&b, halves, zero);
   air_build_binop(&b, AIR_OP_ADD, air_const_null(v2i32),
                   air_const_vector((struct air_value *[]){one, one}, 2));
   air_build_binop(&b, AIR_OP_ADD, air_const_undef(v2i32),
                   air_const_cast(AIR_OP_BITCAST,
                                  air_const_int(i64, 0x100000002ull), v2i32));
   air_build_icmp(&b, AIR_ICMP_EQ, air_const_int(i1, 1), lt);
   /* A vector of i1 is no DATA record: LLVM reads none of that element. */
   struct air_value *yes = air_const_int(i1, 1);
   air_build_binop(&b, AIR_OP_AND,
                   air_const_vector((struct air_value *[]){yes, yes, yes, yes}, 4),
                   air_const_vector((struct air_value *[]){yes, air_const_int(i1, 0),
                                                           yes, yes}, 4));

   /* Metadata: strings, constants, the function, nodes, a null. */
   struct air_md *node = air_md_node(
      m,
      (struct air_md *[]){air_md_string(m, "air.buffer", 10),
                          air_md_value(m, air_const_int(i32, 7)), NULL},
      3);
   struct air_md *function_md = air_md_node(
      m, (struct air_md *[]){air_md_value(m, &fn->value), node, node}, 3);
   air_named_md_add(m, "air.fragment", function_md);
   air_named_md_add(m, "air.version",
                    air_md_node(m,
                                (struct air_md *[]){air_md_value(
                                   m, air_const_int(i32, 2))},
                                1));
   air_named_md_add(m, "air.fragment", air_md_node(m, NULL, 0));

   char *error;
   CHECK(air_module_check(m, &error));

   void *data;
   size_t size;
   if (!air_write_bitcode(m, &data, &size, &error)) {
      fprintf(stderr, "air_ir_test: %s\n", error);
      return 1;
   }
   CHECK(size % 16 == 0 && !memcmp((char *)data + 20, "BC\xc0\xde", 4));

   /* A broken module is refused. */
   struct air_block *open = air_append_block(fn);
   air_position_at_end(&b, open);
   air_build_binop(&b, AIR_OP_ADD, n, one);
   CHECK(!air_module_check(m, &error));
   free(error);

   if (argc > 1) {
      FILE *f = fopen(argv[1], "wb");
      CHECK(f && fwrite(data, 1, size, f) == size);
      fclose(f);
   }
   free(data);
   air_module_destroy(m);
   printf("air_ir_test: written, %zu bytes\n", size);
   return 0;
}
