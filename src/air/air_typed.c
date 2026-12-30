/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * A module of opaque pointers made into one of typed pointers, as LLVM had
 * them before opaque pointers, and the check that a module is one or the
 * other.
 *
 * Metal's compiler reads a module with even one opaque pointer type as a
 * module of opaque pointers, and then it does not find a texture or a
 * sampler that is read from memory: it reads zeros. With typed pointers, a
 * texture is a pointer to the public compiler's named struct,
 * %struct._texture_2d_t addrspace(1)*, and it is found. The translator
 * gives textures and samplers those types; everything else that is a
 * pointer becomes a pointer to i8 here, and a bitcast goes wherever a use
 * wants another pointee: a load or a store of its value type, a GEP of its
 * source type, a call of its parameter's type, a select or a phi of one
 * type.
 */

#include "air_ir.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "util/ralloc.h"

static bool
is_opaque_pointer(const struct air_type *type)
{
   return type->kind == AIR_TYPE_POINTER && !type->element;
}

/* Whether a type is or holds an opaque pointer. */
static bool
holds_opaque(const struct air_type *type)
{
   switch (type->kind) {
   case AIR_TYPE_POINTER:
      return !type->element || holds_opaque(type->element);
   case AIR_TYPE_VECTOR:
   case AIR_TYPE_ARRAY:
      return holds_opaque(type->element);
   case AIR_TYPE_STRUCT:
      for (unsigned i = 0; i < type->n; i++) {
         if (holds_opaque(type->members[i]))
            return true;
      }
      return false;
   case AIR_TYPE_FUNCTION:
      if (holds_opaque(type->element))
         return true;
      for (unsigned i = 0; i < type->n; i++) {
         if (holds_opaque(type->members[i]))
            return true;
      }
      return false;
   default:
      return false;
   }
}

/* The type with each opaque pointer in it made a pointer to i8. */
static struct air_type *
retype(struct air_module *m, struct air_type *type)
{
   if (!holds_opaque(type))
      return type;
   switch (type->kind) {
   case AIR_TYPE_POINTER:
      return air_type_typed_pointer(
         m, type->element ? retype(m, type->element) : air_type_int(m, 8),
         type->n);
   case AIR_TYPE_VECTOR:
      return air_type_vector(m, retype(m, type->element), type->n);
   case AIR_TYPE_ARRAY:
      return air_type_array(m, retype(m, type->element), type->n);
   case AIR_TYPE_STRUCT: {
      struct air_type **members = ralloc_array(m, struct air_type *, type->n);
      for (unsigned i = 0; i < type->n; i++)
         members[i] = retype(m, type->members[i]);
      return air_type_struct(m, members, type->n, type->packed);
   }
   case AIR_TYPE_FUNCTION: {
      struct air_type **params =
         ralloc_array(m, struct air_type *, MAX2(type->n, 1));
      for (unsigned i = 0; i < type->n; i++)
         params[i] = retype(m, type->members[i]);
      return air_type_function(m, retype(m, type->element), params, type->n,
                               type->vararg);
   }
   default:
      return type;
   }
}

struct typing {
   struct air_module *m;
   char *error;
};

static bool
fail(struct typing *t, const char *format, ...)
{
   if (t->error)
      return false;
   va_list args;
   va_start(args, format);
   if (vasprintf(&t->error, format, args) < 0)
      t->error = NULL;
   va_end(args);
   return false;
}

/* What a GEP points at: its source type, stepped into by each index after
 * the first. */
static struct air_type *
gep_result_element(struct typing *t, const struct air_value *gep)
{
   struct air_type *type = gep->instr.source_type;
   for (unsigned i = 2; i < gep->instr.num_operands; i++) {
      switch (type->kind) {
      case AIR_TYPE_ARRAY:
      case AIR_TYPE_VECTOR:
         type = type->element;
         break;
      case AIR_TYPE_STRUCT: {
         const struct air_value *index = gep->instr.operands[i];
         if (index->kind != AIR_VALUE_CONST_INT || index->integer >= type->n) {
            fail(t, "a GEP into a struct by no constant member");
            return type;
         }
         type = type->members[index->integer];
         break;
      }
      default:
         fail(t, "a GEP into a type that has no elements");
         return type;
      }
   }
   return type;
}

/* Operand `index` of `user` as a value of type `want`: the same value, a
 * constant made again, or a bitcast of a pointer, put before the user or,
 * for a phi, at the end of the block the value comes from. */
static void
give_type(struct typing *t, struct air_value *user, unsigned index,
          struct air_type *want)
{
   struct air_value *value = user->instr.operands[index];
   if (value->type == want)
      return;

   /* Avoid chaining pointer bitcasts in the same address space. */
   while (value->kind == AIR_VALUE_INSTR && value->instr.op == AIR_OP_BITCAST &&
          value->type->kind == AIR_TYPE_POINTER &&
          want->kind == AIR_TYPE_POINTER && value->type->n == want->n &&
          value->instr.operands[0]->type->kind == AIR_TYPE_POINTER &&
          value->instr.operands[0]->type->n == want->n) {
      value = value->instr.operands[0];
   }
   if (value->type == want) {
      air_set_operand(user, index, value);
      return;
   }

   switch (value->kind) {
   case AIR_VALUE_CONST_NULL:
      air_set_operand(user, index, air_const_null(want));
      return;
   case AIR_VALUE_CONST_UNDEF:
      air_set_operand(user, index, air_const_undef(want));
      return;
   case AIR_VALUE_CONST_POISON:
      air_set_operand(user, index, air_const_poison(want));
      return;
   default:
      break;
   }
   if (value->type->kind != AIR_TYPE_POINTER ||
       want->kind != AIR_TYPE_POINTER || value->type->n != want->n) {
      fail(t, "a value of one type where another is wanted, which no bitcast "
              "of a pointer makes");
      return;
   }

   struct air_builder b = {.module = t->m};
   if (user->instr.op == AIR_OP_PHI) {
      struct air_value *end = air_block_terminator(user->instr.blocks[index]);
      if (!end) {
         fail(t, "a phi's block that has no end");
         return;
      }
      air_position_before(&b, end);
   } else {
      air_position_before(&b, user);
   }
   air_set_operand(user, index, air_build_cast(&b, AIR_OP_BITCAST, value, want));
}

static void
retype_attrs(struct air_module *m, struct air_attrs *attrs)
{
   for (unsigned i = 0; i < attrs->count; i++) {
      if (attrs->attrs[i].type)
         attrs->attrs[i].type = retype(m, attrs->attrs[i].type);
   }
}

/* The result's type, from the instruction itself. */
static void
type_result(struct typing *t, struct air_value *v)
{
   struct air_instr *in = &v->instr;
   struct air_module *m = t->m;

   if (in->source_type && in->op != AIR_OP_CALL)
      in->source_type = retype(m, in->source_type);
   retype_attrs(m, &in->attrs);

   switch (in->op) {
   case AIR_OP_GEP:
      v->type = air_type_typed_pointer(m, gep_result_element(t, v),
                                       in->operands[0]->type->n);
      break;
   case AIR_OP_ALLOCA:
      v->type = air_type_typed_pointer(m, in->source_type, 0);
      break;
   case AIR_OP_CALL: {
      struct air_function *callee = in->operands[0]->function;
      in->source_type = callee->type;
      v->type = air_function_return_type(callee);
      break;
   }
   default:
      v->type = retype(m, v->type);
      break;
   }
}

/* What each operand has to be, now that every result has its type. */
static void
type_operands(struct typing *t, struct air_function *function,
              struct air_value *v)
{
   struct air_instr *in = &v->instr;
   struct air_value **ops = in->operands;
   struct air_module *m = t->m;

   switch (in->op) {
   case AIR_OP_LOAD:
      give_type(t, v, 0, air_type_typed_pointer(m, v->type, ops[0]->type->n));
      break;
   case AIR_OP_STORE:
      give_type(t, v, 1,
                air_type_typed_pointer(m, ops[0]->type, ops[1]->type->n));
      break;
   case AIR_OP_GEP:
      give_type(t, v, 0,
                air_type_typed_pointer(m, in->source_type, ops[0]->type->n));
      break;
   case AIR_OP_CALL: {
      struct air_type *type = in->source_type;
      for (unsigned i = 0; i < type->n; i++)
         give_type(t, v, i + 1, type->members[i]);
      break;
   }
   case AIR_OP_SELECT:
      give_type(t, v, 1, v->type);
      give_type(t, v, 2, v->type);
      break;
   case AIR_OP_PHI:
      for (unsigned i = 0; i < in->num_operands; i++)
         give_type(t, v, i, v->type);
      break;
   case AIR_OP_ICMP:
      if (ops[0]->type->kind == AIR_TYPE_POINTER) {
         struct air_type *bytes =
            air_type_typed_pointer(m, air_type_int(m, 8), ops[0]->type->n);
         give_type(t, v, 0, bytes);
         give_type(t, v, 1, bytes);
      }
      break;
   case AIR_OP_RET:
      if (in->num_operands)
         give_type(t, v, 0, air_function_return_type(function));
      break;
   default:
      /* A value made again with another type in an operand nobody asks a
       * type of: a constant of a type that holds an opaque pointer. */
      for (unsigned i = 0; i < in->num_operands; i++) {
         struct air_value *op = ops[i];
         if (air_value_is_constant(op) && holds_opaque(op->type))
            give_type(t, v, i, retype(m, op->type));
      }
      break;
   }
}

static unsigned
typed_pointee_stride(const struct air_type *type)
{
   switch (type->kind) {
   case AIR_TYPE_HALF:
      return 2;
   case AIR_TYPE_FLOAT:
      return 4;
   case AIR_TYPE_DOUBLE:
      return 8;
   case AIR_TYPE_INT:
      return (type->n == 8 || type->n == 16 || type->n == 32 || type->n == 64)
                ? type->n / 8
                : 0;
   case AIR_TYPE_VECTOR:
      if (type->n != 2 && type->n != 4)
         return 0;
      return type->n * typed_pointee_stride(type->element);
   default:
      return 0;
   }
}

static void
rewrite_uses(struct air_function *f, struct air_value *old,
             struct air_value *repl)
{
   air_foreach_block(ub, f) {
      air_foreach_instr(uv, ub) {
         for (unsigned k = 0; k < uv->instr.num_operands; k++) {
            if (uv->instr.operands[k] == old)
               uv->instr.operands[k] = repl;
         }
      }
   }
}

/* Rewrite aligned `gep i8, base, C` whose only uses are bitcasts to the same
 * scalar/vec2/vec4 pointer type `T*` to `gep T, (bitcast base to T*), C/stride`
 * when `base` already has a `T*` cast in the block or >= 2 such GEPs share it. */
static void
retype_gep_bytes(struct air_module *m, struct air_function *f)
{
   unsigned count = 0;
   air_foreach_block(block, f) {
      air_foreach_instr(v, block)
         v->index = count++;
   }
   struct air_type **only_type =
      rzalloc_array(m, struct air_type *, MAX2(count, 1));
   bool *eligible = rzalloc_array(m, bool, MAX2(count, 1));

   air_foreach_block(block, f) {
      air_foreach_instr(v, block) {
         struct air_instr *in = &v->instr;
         if (in->op == AIR_OP_GEP && in->num_operands == 2 &&
             in->source_type && in->source_type->kind == AIR_TYPE_INT &&
             in->source_type->n == 8 && v->type->kind == AIR_TYPE_POINTER &&
             in->operands[1]->kind == AIR_VALUE_CONST_INT &&
             in->operands[0]->type->kind == AIR_TYPE_POINTER &&
             in->operands[0]->type->n == v->type->n) {
            eligible[v->index] = true;
         }
      }
   }
   air_foreach_block(block, f) {
      air_foreach_instr(v, block) {
         struct air_instr *in = &v->instr;
         for (unsigned i = 0; i < in->num_operands; i++) {
            struct air_value *op = in->operands[i];
            if (op->kind != AIR_VALUE_INSTR || !eligible[op->index])
               continue;
            if (in->op == AIR_OP_BITCAST && i == 0 &&
                v->type->kind == AIR_TYPE_POINTER &&
                v->type->n == op->type->n &&
                typed_pointee_stride(v->type->element)) {
               unsigned stride = typed_pointee_stride(v->type->element);
               int64_t soff =
                  (int64_t)air_const_int_value(op->instr.operands[1], true);
               if (soff % (int64_t)stride == 0 &&
                   (!only_type[op->index] || only_type[op->index] == v->type)) {
                  only_type[op->index] = v->type;
                  continue;
               }
            }
            eligible[op->index] = false;
         }
      }
   }

   struct gep_group {
      struct air_value *base;
      struct air_type *want;
      struct air_value *cast;
      unsigned hits;
   };
   air_foreach_block(block, f) {
      unsigned cap = 16, num = 0;
      struct gep_group *groups = ralloc_array(m, struct gep_group, cap);
      air_foreach_instr(v, block) {
         if (v->instr.op == AIR_OP_BITCAST &&
             v->type->kind == AIR_TYPE_POINTER &&
             typed_pointee_stride(v->type->element)) {
            struct air_value *base = v->instr.operands[0];
            bool found = false;
            for (unsigned j = 0; j < num; j++) {
               if (groups[j].base == base && groups[j].want == v->type) {
                  found = true;
                  break;
               }
            }
            if (!found) {
               if (num == cap) {
                  cap *= 2;
                  groups = reralloc(m, groups, struct gep_group, cap);
               }
               groups[num++] = (struct gep_group){
                  .base = base, .want = v->type, .cast = v};
            }
         }
      }
      air_foreach_instr(v, block) {
         if (!eligible[v->index] || !only_type[v->index])
            continue;
         struct air_value *base = v->instr.operands[0];
         struct air_type *want = only_type[v->index];
         bool found = false;
         for (unsigned j = 0; j < num; j++) {
            if (groups[j].base == base && groups[j].want == want) {
               groups[j].hits++;
               found = true;
               break;
            }
         }
         if (!found) {
            if (num == cap) {
               cap *= 2;
               groups = reralloc(m, groups, struct gep_group, cap);
            }
            groups[num++] = (struct gep_group){
               .base = base, .want = want, .hits = 1};
         }
      }
      air_foreach_instr(v, block) {
         if (!eligible[v->index] || !only_type[v->index])
            continue;
         struct air_value *base = v->instr.operands[0];
         struct air_type *want = only_type[v->index];
         struct gep_group *g = NULL;
         for (unsigned j = 0; j < num; j++) {
            if (groups[j].base == base && groups[j].want == want) {
               g = &groups[j];
               break;
            }
         }
         if (!g)
            continue;
         if (!g->cast) {
            if (g->hits < 2)
               continue;
            struct air_builder b = {.module = m};
            air_position_before(&b, v);
            g->cast = air_build_cast(&b, AIR_OP_BITCAST, base, want);
         } else {
            bool seen_cast = false;
            air_foreach_instr(scan, block) {
               if (scan == g->cast) {
                  seen_cast = true;
                  break;
               }
               if (scan == v)
                  break;
            }
            if (!seen_cast)
               continue;
         }
         unsigned stride = typed_pointee_stride(want->element);
         int64_t soff =
            (int64_t)air_const_int_value(v->instr.operands[1], true);
         v->instr.source_type = want->element;
         v->instr.operands[0] = g->cast;
         v->instr.operands[1] =
            air_const_int(v->instr.operands[1]->type,
                          (uint64_t)(soff / (int64_t)stride));
         v->type = want;
      }
      ralloc_free(groups);
   }

   air_foreach_block(block, f) {
      air_foreach_instr_safe(v, block) {
         if (v->instr.op == AIR_OP_BITCAST &&
             v->type == v->instr.operands[0]->type) {
            rewrite_uses(f, v, v->instr.operands[0]);
            list_del(&v->instr.link);
         }
      }
   }

   ralloc_free(only_type);
   ralloc_free(eligible);
}

bool
air_module_type_pointers(struct air_module *m, char **error)
{
   struct typing t = {.m = m};

   list_for_each_entry(struct air_global, g, &m->globals, link) {
      g->value_type = retype(m, g->value_type);
      g->value.type = air_type_typed_pointer(m, g->value_type, g->address_space);
      struct air_value *init = g->initializer;
      if (init && init->type != g->value_type) {
         if (init->kind == AIR_VALUE_CONST_UNDEF)
            g->initializer = air_const_undef(g->value_type);
         else if (init->kind == AIR_VALUE_CONST_NULL)
            g->initializer = air_const_null(g->value_type);
         else
            fail(&t, "%s: an initializer that holds an opaque pointer", g->name);
      }
   }

   list_for_each_entry(struct air_function, f, &m->functions, link) {
      if (air_function_is_declaration(f) && !strncmp(f->name, "air.", 4)) {
         for (unsigned i = 0; i < f->type->n; i++) {
            if (is_opaque_pointer(f->type->members[i]))
               fail(&t, "%s takes an opaque pointer, and the dialect's "
                        "functions want their own types",
                    f->name);
         }
      }
      f->type = retype(m, f->type);
      f->value.type = air_type_typed_pointer(m, f->type, 0);
      for (unsigned i = 0; i < f->num_args; i++)
         f->args[i]->type = f->type->members[i];
      retype_attrs(m, &f->attrs);
   }

   list_for_each_entry(struct air_function, f, &m->functions, link) {
      air_foreach_block(block, f) {
         air_foreach_instr(v, block)
            type_result(&t, v);
      }
   }
   list_for_each_entry(struct air_function, f, &m->functions, link) {
      air_foreach_block(block, f) {
         air_foreach_instr_safe(v, block)
            type_operands(&t, f, v);
      }
   }

   /* Retype inttoptr directly when every use is a bitcast to the same pointer
    * type, and deduplicate identical pointer bitcasts within each block. */
   if (!t.error) {
      list_for_each_entry(struct air_function, f, &m->functions, link) {
         if (air_function_is_declaration(f))
            continue;
         /* Pass 1: track single bitcast target for each inttoptr. */
         unsigned count = 0;
         air_foreach_block(block, f) {
            air_foreach_instr(v, block) {
               v->index = count++;
            }
         }
         struct air_type **only_type =
            rzalloc_array(m, struct air_type *, MAX2(count, 1));
         bool *eligible = rzalloc_array(m, bool, MAX2(count, 1));
         air_foreach_block(block, f) {
            air_foreach_instr(v, block) {
               if (v->instr.op == AIR_OP_INTTOPTR &&
                   v->type->kind == AIR_TYPE_POINTER)
                  eligible[v->index] = true;
            }
         }
         air_foreach_block(block, f) {
            air_foreach_instr(v, block) {
               struct air_instr *in = &v->instr;
               for (unsigned i = 0; i < in->num_operands; i++) {
                  struct air_value *op = in->operands[i];
                  if (op->kind != AIR_VALUE_INSTR || !eligible[op->index])
                     continue;
                  if (in->op == AIR_OP_BITCAST && i == 0 &&
                      v->type->kind == AIR_TYPE_POINTER &&
                      v->type->n == op->type->n) {
                     if (!only_type[op->index])
                        only_type[op->index] = v->type;
                     else if (only_type[op->index] != v->type)
                        eligible[op->index] = false;
                  } else {
                     eligible[op->index] = false;
                  }
               }
            }
         }
         air_foreach_block(block, f) {
            air_foreach_instr(v, block) {
               if (eligible[v->index] && only_type[v->index])
                  v->type = only_type[v->index];
            }
         }
         air_foreach_block(block, f) {
            air_foreach_instr_safe(v, block) {
               struct air_instr *in = &v->instr;
               for (unsigned i = 0; i < in->num_operands; i++) {
                  struct air_value *op = in->operands[i];
                  while (op->kind == AIR_VALUE_INSTR &&
                         op->instr.op == AIR_OP_BITCAST &&
                         op->type == op->instr.operands[0]->type) {
                     op = op->instr.operands[0];
                  }
                  in->operands[i] = op;
               }
            }
         }
         air_foreach_block(block, f) {
            air_foreach_instr_safe(v, block) {
               if (v->instr.op == AIR_OP_BITCAST &&
                   v->type == v->instr.operands[0]->type)
                  list_del(&v->instr.link);
            }
         }
         ralloc_free(only_type);
         ralloc_free(eligible);

         /* Pass 2: deduplicate identical pointer bitcasts in each block. */
         air_foreach_block(block, f) {
            unsigned cap = 16, num = 0;
            struct air_value **bcs =
               ralloc_array(m, struct air_value *, cap);
            air_foreach_instr_safe(v, block) {
               struct air_instr *in = &v->instr;
               if (in->op == AIR_OP_BITCAST &&
                   v->type->kind == AIR_TYPE_POINTER) {
                  struct air_value *dup = NULL;
                  for (unsigned j = 0; j < num; j++) {
                     if (bcs[j]->instr.operands[0] == in->operands[0] &&
                         bcs[j]->type == v->type) {
                        dup = bcs[j];
                        break;
                     }
                  }
                  if (dup) {
                     rewrite_uses(f, v, dup);
                     list_del(&v->instr.link);
                  } else {
                     if (num == cap) {
                        cap *= 2;
                        bcs = reralloc(m, bcs, struct air_value *, cap);
                     }
                     bcs[num++] = v;
                  }
               }
            }
            ralloc_free(bcs);
         }

         /* Pass 3: fold aligned byte GEPs onto a shared typed base pointer. */
         retype_gep_bytes(m, f);
      }
   }

   /* The opaque pointers and the types that held them go from the type
    * table; air_module_check_typed says whether anything still uses one. */
   if (!t.error) {
      list_for_each_entry_safe(struct air_type, type, &m->types, link) {
         if (holds_opaque(type))
            list_del(&type->link);
      }
   }

   *error = t.error;
   if (t.error)
      return false;
   return air_module_check_typed(m, error);
}

/*
 * The check.
 */

struct typed_check {
   char *error;
};

static bool
complain(struct typed_check *c, const char *format, ...)
{
   if (c->error)
      return false;
   va_list args;
   va_start(args, format);
   if (vasprintf(&c->error, format, args) < 0)
      c->error = NULL;
   va_end(args);
   return false;
}

static bool
check_type(struct typed_check *c, const struct air_type *type, const char *what)
{
   if (type && holds_opaque(type))
      return complain(c, "%s has an opaque pointer in its type", what);
   return true;
}

static bool
check_value(struct typed_check *c, const struct air_value *v, const char *what)
{
   if (!check_type(c, v->type, what))
      return false;
   if (v->kind == AIR_VALUE_CONST_VECTOR ||
       v->kind == AIR_VALUE_CONST_AGGREGATE) {
      for (unsigned i = 0; i < v->aggregate.count; i++) {
         if (!check_value(c, v->aggregate.elements[i], what))
            return false;
      }
   }
   if (v->kind == AIR_VALUE_CONST_CAST)
      return check_value(c, v->cast.operand, what);
   return true;
}

static bool
check_md(struct typed_check *c, const struct air_md *md)
{
   if (!md)
      return true;
   if (md->kind == AIR_MD_VALUE)
      return check_value(c, md->value, "a value in metadata");
   if (md->kind == AIR_MD_NODE) {
      for (unsigned i = 0; i < md->node.count; i++) {
         if (!check_md(c, md->node.operands[i]))
            return false;
      }
   }
   return true;
}

static bool
points_at(const struct air_type *pointer, const struct air_type *pointee)
{
   return pointer->kind == AIR_TYPE_POINTER && pointer->element == pointee;
}

static bool
check_instr(struct typed_check *c, const struct air_function *f,
            const struct air_value *v)
{
   const struct air_instr *in = &v->instr;
   struct air_value *const *ops = in->operands;

   if (!check_value(c, v, f->name) || !check_type(c, in->source_type, f->name))
      return false;
   for (unsigned i = 0; i < in->num_operands; i++) {
      if (!check_value(c, ops[i], f->name))
         return false;
   }
   for (unsigned i = 0; i < in->attrs.count; i++) {
      if (!check_type(c, in->attrs.attrs[i].type, f->name))
         return false;
   }

   switch (in->op) {
   case AIR_OP_LOAD:
      if (!points_at(ops[0]->type, v->type))
         return complain(c, "%s: a load through a pointer to another type",
                         f->name);
      break;
   case AIR_OP_STORE:
      if (!points_at(ops[1]->type, ops[0]->type))
         return complain(c, "%s: a store through a pointer to another type",
                         f->name);
      break;
   case AIR_OP_GEP:
      if (!points_at(ops[0]->type, in->source_type))
         return complain(c, "%s: a GEP of a pointer to another type", f->name);
      break;
   case AIR_OP_ALLOCA:
      if (!points_at(v->type, in->source_type))
         return complain(c, "%s: an alloca of another type", f->name);
      break;
   case AIR_OP_CALL:
      if (!points_at(ops[0]->type, in->source_type))
         return complain(c, "%s: a call through a pointer to another function "
                            "type",
                         f->name);
      break;
   case AIR_OP_SELECT:
      if (ops[1]->type != v->type || ops[2]->type != v->type)
         return complain(c, "%s: a select of two types", f->name);
      break;
   case AIR_OP_PHI:
      for (unsigned i = 0; i < in->num_operands; i++) {
         if (ops[i]->type != v->type)
            return complain(c, "%s: a phi of two types", f->name);
      }
      break;
   default:
      break;
   }
   return true;
}

bool
air_module_check_typed(const struct air_module *m, char **error)
{
   struct typed_check c = {0};

   list_for_each_entry(struct air_type, type, &m->types, link) {
      if (holds_opaque(type)) {
         complain(&c, "an opaque pointer in the type table of a module of "
                      "typed pointers");
         break;
      }
   }
   list_for_each_entry(struct air_global, g, &m->globals, link) {
      if (!check_value(&c, &g->value, g->name) ||
          !check_type(&c, g->value_type, g->name) ||
          (g->initializer && !check_value(&c, g->initializer, g->name)))
         break;
      if (!points_at(g->value.type, g->value_type)) {
         complain(&c, "%s: a global whose pointer is to another type", g->name);
         break;
      }
   }
   list_for_each_entry(struct air_function, f, &m->functions, link) {
      if (c.error)
         break;
      if (!check_type(&c, f->type, f->name) ||
          !points_at(f->value.type, f->type))
         complain(&c, "%s: a function whose pointer is to another type",
                  f->name);
      for (unsigned i = 0; i < f->attrs.count && !c.error; i++) {
         const struct air_attr *attr = &f->attrs.attrs[i];
         check_type(&c, attr->type, f->name);
         /* byval(T) is on a parameter that is a T*. */
         if (attr->kind == AIR_ATTR_BYVAL && attr->at != AIR_ATTR_AT_FUNCTION &&
             attr->at != AIR_ATTR_AT_RESULT && attr->at - 1 < f->type->n &&
             !points_at(f->type->members[attr->at - 1], attr->type))
            complain(&c, "%s: byval of another type than its parameter's",
                     f->name);
      }
      for (unsigned i = 0; i < f->num_args && !c.error; i++) {
         if (f->args[i]->type != f->type->members[i])
            complain(&c, "%s: argument %u of another type than the function's",
                     f->name, i);
      }
      air_foreach_block(block, f) {
         air_foreach_instr(v, block) {
            if (!check_instr(&c, f, v))
               break;
         }
         if (c.error)
            break;
      }
   }
   list_for_each_entry(struct air_named_md, named, &m->named_md, link) {
      for (unsigned i = 0; i < named->count && !c.error; i++)
         check_md(&c, named->nodes[i]);
   }

   *error = c.error;
   return !c.error;
}

bool
air_module_has_typed_pointers(const struct air_module *m)
{
   list_for_each_entry(struct air_type, type, &m->types, link) {
      if (type->kind == AIR_TYPE_POINTER && type->element)
         return true;
   }
   return false;
}
