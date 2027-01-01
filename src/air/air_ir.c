/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * The form of air_ir.h: making types, constants, functions and
 * instructions, and the check of a module before it is written.
 */

#include "air_ir.h"

#include <assert.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "util/half_float.h"
#include "util/ralloc.h"
#include "util/set.h"
#include "util/u_dynarray.h"

struct air_module *
air_module_create(const char *name)
{
   struct air_module *m = rzalloc(NULL, struct air_module);
   m->name = ralloc_strdup(m, name ? name : "");
   m->triple = "";
   m->data_layout = "";
   list_inithead(&m->types);
   list_inithead(&m->globals);
   list_inithead(&m->functions);
   list_inithead(&m->named_md);
   return m;
}

void
air_module_destroy(struct air_module *m)
{
   ralloc_free(m);
}

void
air_module_set_triple(struct air_module *m, const char *triple)
{
   m->triple = ralloc_strdup(m, triple);
}

void
air_module_set_data_layout(struct air_module *m, const char *layout)
{
   m->data_layout = ralloc_strdup(m, layout);
}

/* Every value knows its type, and every type its module through the list it
 * is in; values are allocated on the module found from their type. */
static struct air_module *
module_of_type(struct air_type *type)
{
   return ralloc_parent(type);
}

/*
 * Types, made once each.
 */

static struct air_type *
find_type(struct air_module *m, enum air_type_kind kind, uint32_t n,
          struct air_type *element, struct air_type *const *members,
          bool packed, bool vararg)
{
   list_for_each_entry(struct air_type, type, &m->types, link) {
      if (type->kind != kind || type->n != n || type->element != element ||
          type->packed != packed || type->vararg != vararg)
         continue;
      if ((kind == AIR_TYPE_STRUCT || kind == AIR_TYPE_FUNCTION) && n &&
          members &&
          memcmp(type->members, members, n * sizeof(members[0])))
         continue;
      return type;
   }

   struct air_type *type = rzalloc(m, struct air_type);
   type->kind = kind;
   type->n = n;
   type->element = element;
   type->packed = packed;
   type->vararg = vararg;
   if ((kind == AIR_TYPE_STRUCT || kind == AIR_TYPE_FUNCTION) && n && members) {
      type->members = ralloc_array(m, struct air_type *, n);
      memcpy(type->members, members, n * sizeof(members[0]));
   }
   list_addtail(&type->link, &m->types);
   return type;
}

struct air_type *
air_type_void(struct air_module *m)
{
   return find_type(m, AIR_TYPE_VOID, 0, NULL, NULL, false, false);
}

struct air_type *
air_type_half(struct air_module *m)
{
   return find_type(m, AIR_TYPE_HALF, 0, NULL, NULL, false, false);
}

struct air_type *
air_type_float(struct air_module *m)
{
   return find_type(m, AIR_TYPE_FLOAT, 0, NULL, NULL, false, false);
}

struct air_type *
air_type_double(struct air_module *m)
{
   return find_type(m, AIR_TYPE_DOUBLE, 0, NULL, NULL, false, false);
}

struct air_type *
air_type_int(struct air_module *m, unsigned bits)
{
   assert(bits >= 1 && bits <= 64);
   return find_type(m, AIR_TYPE_INT, bits, NULL, NULL, false, false);
}

struct air_type *
air_type_pointer(struct air_module *m, unsigned address_space)
{
   return find_type(m, AIR_TYPE_POINTER, address_space, NULL, NULL, false,
                    false);
}

struct air_type *
air_type_vector(struct air_module *m, struct air_type *element, unsigned count)
{
   assert(count >= 1);
   return find_type(m, AIR_TYPE_VECTOR, count, element, NULL, false, false);
}

struct air_type *
air_type_array(struct air_module *m, struct air_type *element, unsigned count)
{
   return find_type(m, AIR_TYPE_ARRAY, count, element, NULL, false, false);
}

struct air_type *
air_type_typed_pointer(struct air_module *m, struct air_type *pointee,
                       unsigned address_space)
{
   return find_type(m, AIR_TYPE_POINTER, address_space, pointee, NULL, false,
                    false);
}

struct air_type *
air_type_opaque_struct(struct air_module *m, const char *name)
{
   list_for_each_entry(struct air_type, type, &m->types, link) {
      if (type->kind == AIR_TYPE_OPAQUE_STRUCT && !strcmp(type->name, name))
         return type;
   }
   struct air_type *type = rzalloc(m, struct air_type);
   type->kind = AIR_TYPE_OPAQUE_STRUCT;
   type->name = ralloc_strdup(m, name);
   list_addtail(&type->link, &m->types);
   return type;
}

struct air_type *
air_type_struct(struct air_module *m, struct air_type *const *members,
                unsigned count, bool packed)
{
   return find_type(m, AIR_TYPE_STRUCT, count, NULL, members, packed, false);
}

struct air_type *
air_type_function(struct air_module *m, struct air_type *returns,
                  struct air_type *const *params, unsigned count, bool vararg)
{
   return find_type(m, AIR_TYPE_FUNCTION, count, returns, params, false,
                    vararg);
}

unsigned
air_type_bit_size(const struct air_type *type)
{
   if (type->kind == AIR_TYPE_VECTOR)
      type = type->element;
   switch (type->kind) {
   case AIR_TYPE_HALF:
      return 16;
   case AIR_TYPE_FLOAT:
      return 32;
   case AIR_TYPE_DOUBLE:
      return 64;
   case AIR_TYPE_INT:
      return type->n;
   case AIR_TYPE_POINTER:
      return 64;
   default:
      return 0;
   }
}

/*
 * Constants.
 */

static struct air_value *
new_value(struct air_type *type, enum air_value_kind kind)
{
   struct air_value *value = rzalloc(module_of_type(type), struct air_value);
   value->kind = kind;
   value->type = type;
   return value;
}

static uint64_t
width_mask(unsigned bits)
{
   return bits >= 64 ? ~0ull : (1ull << bits) - 1;
}

struct air_value *
air_const_int(struct air_type *type, uint64_t value)
{
   assert(type->kind == AIR_TYPE_INT);
   struct air_value *c = new_value(type, AIR_VALUE_CONST_INT);
   c->integer = value & width_mask(type->n);
   return c;
}

/* A double to a half, rounded to the nearest, ties to even. */
static uint16_t
double_to_half(double value)
{
   /* A float holds every half exactly and rounds a double once; what is
    * left is to round the float to a half, which _mesa_float_to_half does,
    * except where the double lies between two floats near a half's tie. The
    * translator writes only values a float holds. */
   return _mesa_float_to_half((float)value);
}

struct air_value *
air_const_float(struct air_type *type, double value)
{
   uint64_t bits;
   switch (type->kind) {
   case AIR_TYPE_HALF:
      bits = double_to_half(value);
      break;
   case AIR_TYPE_FLOAT: {
      float f = value;
      uint32_t u;
      memcpy(&u, &f, 4);
      bits = u;
      break;
   }
   default:
      assert(type->kind == AIR_TYPE_DOUBLE);
      memcpy(&bits, &value, 8);
      break;
   }
   return air_const_float_bits(type, bits);
}

struct air_value *
air_const_float_bits(struct air_type *type, uint64_t bits)
{
   assert(air_type_is_float(type));
   struct air_value *c = new_value(type, AIR_VALUE_CONST_FLOAT);
   c->float_bits = bits & width_mask(air_type_bit_size(type));
   return c;
}

struct air_value *
air_const_null(struct air_type *type)
{
   if (type->kind == AIR_TYPE_INT)
      return air_const_int(type, 0);
   if (air_type_is_float(type))
      return air_const_float_bits(type, 0);
   return new_value(type, AIR_VALUE_CONST_NULL);
}

struct air_value *
air_const_undef(struct air_type *type)
{
   return new_value(type, AIR_VALUE_CONST_UNDEF);
}

struct air_value *
air_const_poison(struct air_type *type)
{
   return new_value(type, AIR_VALUE_CONST_POISON);
}

static struct air_value *
const_elements(struct air_type *type, enum air_value_kind kind,
               struct air_value *const *elements, unsigned count)
{
   struct air_value *c = new_value(type, kind);
   c->aggregate.elements =
      ralloc_array(module_of_type(type), struct air_value *, count);
   memcpy(c->aggregate.elements, elements, count * sizeof(elements[0]));
   c->aggregate.count = count;
   return c;
}

struct air_value *
air_const_vector(struct air_value *const *elements, unsigned count)
{
   struct air_type *element = elements[0]->type;
   struct air_type *type =
      air_type_vector(module_of_type(element), element, count);
   return const_elements(type, AIR_VALUE_CONST_VECTOR, elements, count);
}

struct air_value *
air_const_aggregate(struct air_type *type, struct air_value *const *elements,
                    unsigned count)
{
   assert(type->kind == AIR_TYPE_STRUCT || type->kind == AIR_TYPE_ARRAY);
   return const_elements(type, AIR_VALUE_CONST_AGGREGATE, elements, count);
}

struct air_value *
air_const_cast(enum air_op op, struct air_value *value, struct air_type *type)
{
   assert(op >= AIR_OP_TRUNC && op <= AIR_OP_ADDRSPACECAST);
   struct air_value *c = new_value(type, AIR_VALUE_CONST_CAST);
   c->cast.op = op;
   c->cast.operand = value;
   return c;
}

uint64_t
air_const_int_value(const struct air_value *value, bool sign)
{
   assert(value->kind == AIR_VALUE_CONST_INT);
   unsigned bits = value->type->n;
   uint64_t v = value->integer;
   if (sign && bits < 64 && (v >> (bits - 1)) & 1)
      v |= ~width_mask(bits);
   return v;
}

double
air_const_float_value(const struct air_value *value)
{
   assert(value->kind == AIR_VALUE_CONST_FLOAT);
   switch (value->type->kind) {
   case AIR_TYPE_HALF:
      return _mesa_half_to_float(value->float_bits);
   case AIR_TYPE_FLOAT: {
      uint32_t u = value->float_bits;
      float f;
      memcpy(&f, &u, 4);
      return f;
   }
   default: {
      double d;
      memcpy(&d, &value->float_bits, 8);
      return d;
   }
   }
}

bool
air_value_is_null(const struct air_value *value)
{
   switch (value->kind) {
   case AIR_VALUE_CONST_INT:
      return value->integer == 0;
   case AIR_VALUE_CONST_FLOAT:
      /* -0.0 is not all zeroes. */
      return value->float_bits == 0;
   case AIR_VALUE_CONST_NULL:
      return true;
   case AIR_VALUE_CONST_VECTOR:
   case AIR_VALUE_CONST_AGGREGATE:
      for (unsigned i = 0; i < value->aggregate.count; i++) {
         if (!air_value_is_null(value->aggregate.elements[i]))
            return false;
      }
      return true;
   default:
      return false;
   }
}

/*
 * Metadata.
 */

struct air_md *
air_md_string(struct air_module *m, const char *bytes, size_t size)
{
   struct air_md *md = rzalloc(m, struct air_md);
   char *copy = ralloc_size(m, size + 1);
   memcpy(copy, bytes, size);
   copy[size] = 0;
   md->kind = AIR_MD_STRING;
   md->string.bytes = copy;
   md->string.size = size;
   return md;
}

struct air_md *
air_md_value(struct air_module *m, struct air_value *value)
{
   struct air_md *md = rzalloc(m, struct air_md);
   md->kind = AIR_MD_VALUE;
   md->value = value;
   return md;
}

struct air_md *
air_md_node(struct air_module *m, struct air_md *const *operands,
            unsigned count)
{
   struct air_md *md = rzalloc(m, struct air_md);
   md->kind = AIR_MD_NODE;
   md->node.operands = ralloc_array(m, struct air_md *, MAX2(count, 1));
   if (count)
      memcpy(md->node.operands, operands, count * sizeof(operands[0]));
   md->node.count = count;
   return md;
}

void
air_named_md_add(struct air_module *m, const char *name, struct air_md *node)
{
   struct air_named_md *list = NULL;
   list_for_each_entry(struct air_named_md, entry, &m->named_md, link) {
      if (!strcmp(entry->name, name)) {
         list = entry;
         break;
      }
   }
   if (!list) {
      list = rzalloc(m, struct air_named_md);
      list->name = ralloc_strdup(m, name);
      list_addtail(&list->link, &m->named_md);
   }
   if (list->count == list->capacity) {
      list->capacity = MAX2(8, list->capacity * 2);
      list->nodes = reralloc(m, list->nodes, struct air_md *, list->capacity);
   }
   list->nodes[list->count++] = node;
}

/*
 * Globals and functions.
 */

struct air_global *
air_add_global(struct air_module *m, const char *name,
               struct air_type *value_type, unsigned address_space)
{
   struct air_global *global = rzalloc(m, struct air_global);
   global->value.kind = AIR_VALUE_GLOBAL;
   global->value.type = air_type_pointer(m, address_space);
   global->value.global = global;
   global->name = ralloc_strdup(m, name);
   global->value_type = value_type;
   global->address_space = address_space;
   list_addtail(&global->link, &m->globals);
   return global;
}

struct air_function *
air_add_function(struct air_module *m, const char *name, struct air_type *type)
{
   assert(type->kind == AIR_TYPE_FUNCTION);
   struct air_function *function = rzalloc(m, struct air_function);
   function->value.kind = AIR_VALUE_FUNCTION;
   function->value.type = air_type_pointer(m, 0);
   function->value.function = function;
   function->name = ralloc_strdup(m, name);
   function->type = type;
   function->num_args = type->n;
   function->args = ralloc_array(m, struct air_value *, MAX2(type->n, 1));
   for (unsigned i = 0; i < type->n; i++) {
      struct air_value *arg = rzalloc(m, struct air_value);
      arg->kind = AIR_VALUE_ARGUMENT;
      arg->type = type->members[i];
      arg->argument.function = function;
      arg->argument.index = i;
      function->args[i] = arg;
   }
   list_inithead(&function->blocks);
   list_addtail(&function->link, &m->functions);
   return function;
}

struct air_function *
air_get_function(struct air_module *m, const char *name)
{
   list_for_each_entry(struct air_function, function, &m->functions, link) {
      if (!strcmp(function->name, name))
         return function;
   }
   return NULL;
}

static void
attrs_add(void *mem, struct air_attrs *attrs, const struct air_attr *attr)
{
   attrs->attrs =
      reralloc(mem, attrs->attrs, struct air_attr, attrs->count + 1);
   struct air_attr *copy = &attrs->attrs[attrs->count++];
   *copy = *attr;
   if (attr->key)
      copy->key = ralloc_strdup(mem, attr->key);
   if (attr->value)
      copy->value = ralloc_strdup(mem, attr->value);
}

void
air_function_add_attr(struct air_function *function, const struct air_attr *attr)
{
   attrs_add(ralloc_parent(function), &function->attrs, attr);
}

struct air_block *
air_append_block(struct air_function *function)
{
   struct air_block *block = rzalloc(ralloc_parent(function), struct air_block);
   block->function = function;
   list_inithead(&block->instrs);
   list_addtail(&block->link, &function->blocks);
   return block;
}

static bool
is_terminator(enum air_op op)
{
   return op >= AIR_OP_BR;
}

struct air_value *
air_block_terminator(struct air_block *block)
{
   if (list_is_empty(&block->instrs))
      return NULL;
   struct air_value *last = air_instr_from_link(block->instrs.prev);
   return is_terminator(last->instr.op) ? last : NULL;
}

/*
 * The builder.
 */

static struct air_value *
build(struct air_builder *b, enum air_op op, struct air_type *type,
      struct air_value *const *operands, unsigned count)
{
   void *mem = b->module;
   struct air_value *value = rzalloc(mem, struct air_value);
   value->kind = AIR_VALUE_INSTR;
   value->type = type;
   value->instr.op = op;
   value->instr.operands = ralloc_array(mem, struct air_value *, MAX2(count, 1));
   if (count)
      memcpy(value->instr.operands, operands, count * sizeof(operands[0]));
   value->instr.num_operands = count;
   value->instr.block = b->block;
   if (b->before)
      list_addtail(&value->instr.link, &b->before->instr.link);
   else
      list_addtail(&value->instr.link, &b->block->instrs);
   return value;
}

struct air_value *
air_build_binop(struct air_builder *b, enum air_op op, struct air_value *x,
                struct air_value *y)
{
   assert(op <= AIR_OP_FREM);
   return build(b, op, x->type, (struct air_value *[]){x, y}, 2);
}

struct air_value *
air_build_neg(struct air_builder *b, struct air_value *x)
{
   return air_build_binop(b, AIR_OP_SUB, air_const_null(x->type), x);
}

static struct air_value *
all_ones(struct air_type *type)
{
   if (type->kind != AIR_TYPE_VECTOR)
      return air_const_int(type, ~0ull);
   struct air_value *elements[16] = {NULL};
   assert(type->n <= ARRAY_SIZE(elements));
   for (unsigned i = 0; i < type->n; i++)
      elements[i] = air_const_int(type->element, ~0ull);
   return air_const_vector(elements, type->n);
}

struct air_value *
air_build_not(struct air_builder *b, struct air_value *x)
{
   return air_build_binop(b, AIR_OP_XOR, x, all_ones(x->type));
}

struct air_value *
air_build_fneg(struct air_builder *b, struct air_value *x)
{
   return build(b, AIR_OP_FNEG, x->type, &x, 1);
}

struct air_value *
air_build_cast(struct air_builder *b, enum air_op op, struct air_value *x,
               struct air_type *type)
{
   assert(op >= AIR_OP_TRUNC && op <= AIR_OP_ADDRSPACECAST);
   return build(b, op, type, &x, 1);
}

static struct air_type *
bool_type_like(struct air_builder *b, struct air_type *type)
{
   struct air_type *i1 = air_type_int(b->module, 1);
   return type->kind == AIR_TYPE_VECTOR ? air_type_vector(b->module, i1, type->n)
                                        : i1;
}

struct air_value *
air_build_icmp(struct air_builder *b, enum air_predicate predicate,
               struct air_value *x, struct air_value *y)
{
   assert(predicate >= AIR_ICMP_EQ);
   struct air_value *value = build(b, AIR_OP_ICMP, bool_type_like(b, x->type),
                                   (struct air_value *[]){x, y}, 2);
   value->instr.predicate = predicate;
   return value;
}

struct air_value *
air_build_fcmp(struct air_builder *b, enum air_predicate predicate,
               struct air_value *x, struct air_value *y)
{
   assert(predicate <= AIR_FCMP_TRUE);
   struct air_value *value = build(b, AIR_OP_FCMP, bool_type_like(b, x->type),
                                   (struct air_value *[]){x, y}, 2);
   value->instr.predicate = predicate;
   return value;
}

struct air_value *
air_build_select(struct air_builder *b, struct air_value *condition,
                 struct air_value *x, struct air_value *y)
{
   return build(b, AIR_OP_SELECT, x->type,
                (struct air_value *[]){condition, x, y}, 3);
}

struct air_value *
air_build_extract_element(struct air_builder *b, struct air_value *vector,
                          struct air_value *index)
{
   return build(b, AIR_OP_EXTRACTELEMENT, vector->type->element,
                (struct air_value *[]){vector, index}, 2);
}

struct air_value *
air_build_insert_element(struct air_builder *b, struct air_value *vector,
                         struct air_value *element, struct air_value *index)
{
   return build(b, AIR_OP_INSERTELEMENT, vector->type,
                (struct air_value *[]){vector, element, index}, 3);
}

struct air_value *
air_build_shuffle_vector(struct air_builder *b, struct air_value *x,
                         struct air_value *y, struct air_value *mask)
{
   struct air_type *type =
      air_type_vector(b->module, x->type->element, mask->type->n);
   return build(b, AIR_OP_SHUFFLEVECTOR, type,
                (struct air_value *[]){x, y, mask}, 3);
}

static struct air_type *
member_type(struct air_type *aggregate, unsigned index)
{
   return aggregate->kind == AIR_TYPE_STRUCT ? aggregate->members[index]
                                             : aggregate->element;
}

static void
set_index(struct air_builder *b, struct air_value *value, unsigned index)
{
   value->instr.indices = ralloc_array(b->module, unsigned, 1);
   value->instr.indices[0] = index;
   value->instr.num_indices = 1;
}

struct air_value *
air_build_extract_value(struct air_builder *b, struct air_value *aggregate,
                        unsigned index)
{
   struct air_value *value =
      build(b, AIR_OP_EXTRACTVALUE, member_type(aggregate->type, index),
            &aggregate, 1);
   set_index(b, value, index);
   return value;
}

struct air_value *
air_build_insert_value(struct air_builder *b, struct air_value *aggregate,
                       struct air_value *member, unsigned index)
{
   struct air_value *value = build(b, AIR_OP_INSERTVALUE, aggregate->type,
                                   (struct air_value *[]){aggregate, member}, 2);
   set_index(b, value, index);
   return value;
}

struct air_value *
air_build_load(struct air_builder *b, struct air_type *type,
               struct air_value *pointer, unsigned align)
{
   struct air_value *value = build(b, AIR_OP_LOAD, type, &pointer, 1);
   value->instr.align = align;
   return value;
}

struct air_value *
air_build_store(struct air_builder *b, struct air_value *value,
                struct air_value *pointer, unsigned align)
{
   struct air_value *store = build(b, AIR_OP_STORE, air_type_void(b->module),
                                   (struct air_value *[]){value, pointer}, 2);
   store->instr.align = align;
   return store;
}

struct air_value *
air_build_alloca(struct air_builder *b, struct air_type *type, unsigned align)
{
   struct air_value *count = air_const_int(air_type_int(b->module, 32), 1);
   struct air_value *value =
      build(b, AIR_OP_ALLOCA, air_type_pointer(b->module, 0), &count, 1);
   value->instr.source_type = type;
   value->instr.align = align;
   return value;
}

struct air_value *
air_build_gep(struct air_builder *b, struct air_type *source_type,
              struct air_value *pointer, struct air_value *const *indices,
              unsigned count)
{
   struct air_value *operands[8];
   assert(count + 1 <= ARRAY_SIZE(operands));
   operands[0] = pointer;
   memcpy(&operands[1], indices, count * sizeof(indices[0]));
   struct air_value *value =
      build(b, AIR_OP_GEP, pointer->type, operands, count + 1);
   value->instr.source_type = source_type;
   return value;
}

struct air_value *
air_build_call(struct air_builder *b, struct air_type *function_type,
               struct air_function *callee, struct air_value *const *args,
               unsigned count)
{
   struct air_value *operands[32];
   assert(count + 1 <= ARRAY_SIZE(operands));
   operands[0] = &callee->value;
   if (count)
      memcpy(&operands[1], args, count * sizeof(args[0]));
   struct air_value *value =
      build(b, AIR_OP_CALL, function_type->element, operands, count + 1);
   value->instr.source_type = function_type;
   return value;
}

struct air_value *
air_build_phi(struct air_builder *b, struct air_type *type)
{
   return build(b, AIR_OP_PHI, type, NULL, 0);
}

void
air_phi_add_incoming(struct air_value *phi, struct air_value *value,
                     struct air_block *from)
{
   void *mem = ralloc_parent(phi);
   struct air_instr *instr = &phi->instr;
   instr->operands = reralloc(mem, instr->operands, struct air_value *,
                              instr->num_operands + 1);
   instr->blocks =
      reralloc(mem, instr->blocks, struct air_block *, instr->num_blocks + 1);
   instr->operands[instr->num_operands++] = value;
   instr->blocks[instr->num_blocks++] = from;
}

static void
set_targets(struct air_builder *b, struct air_value *value,
            struct air_block *const *blocks, unsigned count)
{
   value->instr.blocks = ralloc_array(b->module, struct air_block *, count);
   memcpy(value->instr.blocks, blocks, count * sizeof(blocks[0]));
   value->instr.num_blocks = count;
}

struct air_value *
air_build_br(struct air_builder *b, struct air_block *to)
{
   struct air_value *value =
      build(b, AIR_OP_BR, air_type_void(b->module), NULL, 0);
   set_targets(b, value, &to, 1);
   return value;
}

struct air_value *
air_build_cond_br(struct air_builder *b, struct air_value *condition,
                  struct air_block *if_true, struct air_block *if_false)
{
   struct air_value *value =
      build(b, AIR_OP_CONDBR, air_type_void(b->module), &condition, 1);
   set_targets(b, value, (struct air_block *[]){if_true, if_false}, 2);
   return value;
}

struct air_value *
air_build_ret(struct air_builder *b, struct air_value *value)
{
   return build(b, AIR_OP_RET, air_type_void(b->module), &value, value ? 1 : 0);
}

struct air_value *
air_build_unreachable(struct air_builder *b)
{
   return build(b, AIR_OP_UNREACHABLE, air_type_void(b->module), NULL, 0);
}

/*
 * The check.
 */

struct check {
   char *error;
};

static bool PRINTFLIKE(2, 3)
complain(struct check *c, const char *format, ...)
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
same_shape(const struct air_type *a, const struct air_type *b)
{
   return a == b;
}

static bool
check_instr(struct check *c, const struct air_function *function,
            const struct air_value *value)
{
   const struct air_instr *instr = &value->instr;
   struct air_value *const *ops = instr->operands;

   for (unsigned i = 0; i < instr->num_operands; i++) {
      if (!ops[i])
         return complain(c, "%s: operand %u of an instruction is missing",
                         function->name, i);
      if (ops[i]->kind == AIR_VALUE_ARGUMENT &&
          ops[i]->argument.function != function)
         return complain(c, "%s: an argument of another function",
                         function->name);
      if (ops[i]->kind == AIR_VALUE_INSTR &&
          ops[i]->instr.block->function != function)
         return complain(c, "%s: a value of another function", function->name);
   }

   switch (instr->op) {
   case AIR_OP_ADD ... AIR_OP_FREM:
      if (!same_shape(ops[0]->type, ops[1]->type) ||
          !same_shape(ops[0]->type, value->type))
         return complain(c, "%s: a binary operation of two types",
                         function->name);
      if ((instr->op >= AIR_OP_FADD) != air_type_is_float(air_type_scalar(value->type)))
         return complain(c, "%s: a binary operation on the wrong kind",
                         function->name);
      break;
   case AIR_OP_ICMP:
   case AIR_OP_FCMP:
      if (!same_shape(ops[0]->type, ops[1]->type))
         return complain(c, "%s: a comparison of two types", function->name);
      break;
   case AIR_OP_SELECT:
      if (!same_shape(ops[1]->type, ops[2]->type))
         return complain(c, "%s: a select of two types", function->name);
      break;
   case AIR_OP_INSERTELEMENT:
      if (ops[0]->type->kind != AIR_TYPE_VECTOR ||
          ops[0]->type->element != ops[1]->type)
         return complain(c, "%s: insertelement of another type",
                         function->name);
      break;
   case AIR_OP_EXTRACTELEMENT:
      if (ops[0]->type->kind != AIR_TYPE_VECTOR)
         return complain(c, "%s: extractelement of no vector", function->name);
      break;
   case AIR_OP_SHUFFLEVECTOR:
      if (!same_shape(ops[0]->type, ops[1]->type) ||
          !air_value_is_constant(ops[2]))
         return complain(c, "%s: a shufflevector that LLVM would refuse",
                         function->name);
      break;
   case AIR_OP_STORE:
   case AIR_OP_LOAD: {
      const struct air_value *pointer = ops[instr->op == AIR_OP_STORE ? 1 : 0];
      if (pointer->type->kind != AIR_TYPE_POINTER)
         return complain(c, "%s: a load or store through no pointer",
                         function->name);
      break;
   }
   case AIR_OP_ALLOCA:
      if (!instr->source_type || !air_value_is_constant(ops[0]) ||
          value->type->kind != AIR_TYPE_POINTER)
         return complain(c, "%s: an alloca with no type or count",
                         function->name);
      if (instr->block != list_first_entry(&function->blocks, struct air_block,
                                           link))
         return complain(c, "%s: an alloca outside the entry block",
                         function->name);
      break;
   case AIR_OP_GEP:
      if (!instr->source_type || ops[0]->type->kind != AIR_TYPE_POINTER)
         return complain(c, "%s: a GEP with no type or pointer", function->name);
      break;
   case AIR_OP_CALL: {
      const struct air_type *type = instr->source_type;
      if (!type || type->kind != AIR_TYPE_FUNCTION ||
          ops[0]->kind != AIR_VALUE_FUNCTION)
         return complain(c, "%s: a call of no function", function->name);
      if (instr->num_operands - 1 != type->n)
         return complain(c, "%s: a call of %s with %u arguments for %u",
                         function->name, ops[0]->function->name,
                         instr->num_operands - 1, type->n);
      for (unsigned i = 0; i < type->n; i++) {
         if (ops[i + 1]->type != type->members[i])
            return complain(c, "%s: argument %u of a call of %s has another "
                               "type",
                            function->name, i, ops[0]->function->name);
      }
      break;
   }
   case AIR_OP_PHI:
      if (instr->num_blocks != instr->num_operands)
         return complain(c, "%s: a phi with %u values from %u blocks",
                         function->name, instr->num_operands,
                         instr->num_blocks);
      for (unsigned i = 0; i < instr->num_operands; i++) {
         if (ops[i]->type != value->type)
            return complain(c, "%s: a phi's value of another type",
                            function->name);
      }
      break;
   case AIR_OP_RET: {
      const struct air_type *returns = function->type->element;
      if (instr->num_operands ? ops[0]->type != returns
                              : returns->kind != AIR_TYPE_VOID)
         return complain(c, "%s: a ret of another type", function->name);
      break;
   }
   case AIR_OP_CONDBR:
      if (ops[0]->type->kind != AIR_TYPE_INT || ops[0]->type->n != 1)
         return complain(c, "%s: a branch on no i1", function->name);
      break;
   default:
      break;
   }
   return true;
}

bool
air_module_check(const struct air_module *m, char **error)
{
   struct check c = {0};

   list_for_each_entry(struct air_function, function, &m->functions, link) {
      bool first = true;
      air_foreach_block(block, function) {
         if (list_is_empty(&block->instrs)) {
            complain(&c, "%s: an empty block", function->name);
            break;
         }
         bool phis = true;
         air_foreach_instr(value, block) {
            bool last = value->instr.link.next == &block->instrs;
            if (is_terminator(value->instr.op) != last) {
               complain(&c, "%s: a block that %s", function->name,
                        last ? "ends in no terminator"
                             : "has a terminator inside it");
               break;
            }
            if (value->instr.op == AIR_OP_PHI && (!phis || first)) {
               complain(&c, "%s: a phi after other instructions or in the "
                            "first block",
                        function->name);
               break;
            }
            phis &= value->instr.op == AIR_OP_PHI;
            if (!check_instr(&c, function, value))
               break;
         }
         first = false;
         if (c.error)
            break;
      }
      if (c.error)
         break;
   }

   *error = c.error;
   return !c.error;
}

/*
 * Local IR optimizations (opaque-pointer form).
 */

/* Constants are equal by what they hold: their kind, their type and their
 * bits, or the elements they are made of. */
uint32_t
air_const_hash(const void *key)
{
   const struct air_value *v = key;
   uint32_t h = v->kind * 0x9e3779b1u ^ (uint32_t)(uintptr_t)v->type;
   switch (v->kind) {
   case AIR_VALUE_CONST_INT:
   case AIR_VALUE_CONST_FLOAT:
      h ^= (uint32_t)v->integer * 0x85ebca6bu ^ (uint32_t)(v->integer >> 32);
      break;
   case AIR_VALUE_CONST_VECTOR:
   case AIR_VALUE_CONST_AGGREGATE:
      for (unsigned i = 0; i < v->aggregate.count; i++)
         h = h * 31 + air_const_hash(v->aggregate.elements[i]);
      break;
   case AIR_VALUE_CONST_CAST:
      h = h * 31 + v->cast.op;
      h = h * 31 + (air_value_is_constant(v->cast.operand)
                       ? air_const_hash(v->cast.operand)
                       : (uint32_t)(uintptr_t)v->cast.operand);
      break;
   default:
      break;
   }
   return h;
}

static bool
opt_is_pure_instr(const struct air_value *v)
{
   switch (v->instr.op) {
   case AIR_OP_ADD ... AIR_OP_FREM:
   case AIR_OP_FNEG:
   case AIR_OP_TRUNC ... AIR_OP_ADDRSPACECAST:
   case AIR_OP_ICMP:
   case AIR_OP_FCMP:
   case AIR_OP_SELECT:
   case AIR_OP_EXTRACTELEMENT:
   case AIR_OP_INSERTELEMENT:
   case AIR_OP_SHUFFLEVECTOR:
   case AIR_OP_EXTRACTVALUE:
   case AIR_OP_INSERTVALUE:
   case AIR_OP_GEP:
      return true;
   default:
      return false;
   }
}

static bool
opt_value_equal(const struct air_value *a, const struct air_value *b);

static bool
opt_const_equal(const struct air_value *a, const struct air_value *b)
{
   if (a == b)
      return true;
   if (a->kind != b->kind || a->type != b->type)
      return false;
   switch (a->kind) {
   case AIR_VALUE_CONST_INT:
   case AIR_VALUE_CONST_FLOAT:
      return a->integer == b->integer;
   case AIR_VALUE_CONST_VECTOR:
   case AIR_VALUE_CONST_AGGREGATE:
      if (a->aggregate.count != b->aggregate.count)
         return false;
      for (unsigned i = 0; i < a->aggregate.count; i++) {
         if (!opt_const_equal(a->aggregate.elements[i],
                              b->aggregate.elements[i]))
            return false;
      }
      return true;
   case AIR_VALUE_CONST_CAST:
      return a->cast.op == b->cast.op &&
             opt_value_equal(a->cast.operand, b->cast.operand);
   case AIR_VALUE_CONST_NULL:
   case AIR_VALUE_CONST_UNDEF:
   case AIR_VALUE_CONST_POISON:
      return true;
   default:
      return false;
   }
}

static bool
opt_value_equal(const struct air_value *a, const struct air_value *b)
{
   if (a == b)
      return true;
   if (air_value_is_constant(a) && air_value_is_constant(b))
      return opt_const_equal(a, b);
   return false;
}

static bool
opt_scalar_bits(const struct air_value *v, uint64_t *bits)
{
   switch (v->kind) {
   case AIR_VALUE_CONST_INT:
      *bits = v->integer;
      return true;
   case AIR_VALUE_CONST_FLOAT:
      *bits = v->float_bits;
      return true;
   case AIR_VALUE_CONST_NULL:
      *bits = 0;
      return true;
   default:
      return false;
   }
}

static struct air_value *
opt_const_from_bits(struct air_type *type, uint64_t bits)
{
   unsigned bw = air_type_bit_size(type);
   bits &= width_mask(bw);
   return air_type_is_float(type) ? air_const_float_bits(type, bits)
                                  : air_const_int(type, bits);
}

static struct air_value *
opt_const_element(struct air_value *vec, unsigned idx)
{
   struct air_type *el = air_type_scalar(vec->type);
   switch (vec->kind) {
   case AIR_VALUE_CONST_VECTOR:
      return idx < vec->aggregate.count ? vec->aggregate.elements[idx] : NULL;
   case AIR_VALUE_CONST_NULL:
      return air_const_null(el);
   case AIR_VALUE_CONST_UNDEF:
      return air_const_undef(el);
   case AIR_VALUE_CONST_POISON:
      return air_const_poison(el);
   default:
      if (vec->type->kind != AIR_TYPE_VECTOR && air_value_is_constant(vec) &&
          idx == 0)
         return vec;
      return NULL;
   }
}

static bool
opt_is_splat_int(const struct air_value *v, uint64_t target)
{
   if (v->type->kind != AIR_TYPE_VECTOR && v->type->kind != AIR_TYPE_INT)
      return false;
   const struct air_type *el =
      v->type->kind == AIR_TYPE_VECTOR ? v->type->element : v->type;
   if (el->kind != AIR_TYPE_INT)
      return false;
   uint64_t masked = target & width_mask(el->n);
   if (v->kind == AIR_VALUE_CONST_INT)
      return v->integer == masked;
   if (v->kind == AIR_VALUE_CONST_NULL)
      return masked == 0;
   if (v->kind == AIR_VALUE_CONST_VECTOR) {
      for (unsigned i = 0; i < v->aggregate.count; i++) {
         const struct air_value *e = v->aggregate.elements[i];
         if (e->kind == AIR_VALUE_CONST_NULL) {
            if (masked != 0)
               return false;
         } else if (e->kind == AIR_VALUE_CONST_INT) {
            if (e->integer != masked)
               return false;
         } else {
            return false;
         }
      }
      return true;
   }
   return false;
}

static bool
opt_is_zero_int(const struct air_value *v)
{
   return opt_is_splat_int(v, 0);
}

static bool
opt_is_one_int(const struct air_value *v)
{
   return opt_is_splat_int(v, 1);
}

static bool
opt_is_all_ones(const struct air_value *v)
{
   return opt_is_splat_int(v, ~0ull);
}

static struct air_value *
opt_all_ones_const(struct air_type *type)
{
   if (type->kind != AIR_TYPE_VECTOR)
      return air_const_int(type, ~0ull);
   if (type->n > 16)
      return NULL;
   struct air_value *els[16];
   for (unsigned i = 0; i < type->n; i++)
      els[i] = air_const_int(type->element, ~0ull);
   return air_const_vector(els, type->n);
}

static bool
opt_eval_icmp(enum air_predicate pred, unsigned width, uint64_t a, uint64_t b)
{
   uint64_t mask = width_mask(width);
   a &= mask;
   b &= mask;
   int64_t sa = (int64_t)a;
   int64_t sb = (int64_t)b;
   if (width < 64) {
      uint64_t sign = 1ull << (width - 1);
      if (a & sign)
         sa |= (int64_t)~mask;
      if (b & sign)
         sb |= (int64_t)~mask;
   }
   switch (pred) {
   case AIR_ICMP_EQ:  return a == b;
   case AIR_ICMP_NE:  return a != b;
   case AIR_ICMP_UGT: return a > b;
   case AIR_ICMP_UGE: return a >= b;
   case AIR_ICMP_ULT: return a < b;
   case AIR_ICMP_ULE: return a <= b;
   case AIR_ICMP_SGT: return sa > sb;
   case AIR_ICMP_SGE: return sa >= sb;
   case AIR_ICMP_SLT: return sa < sb;
   case AIR_ICMP_SLE: return sa <= sb;
   default:           return false;
   }
}

static bool
opt_eval_fcmp(enum air_predicate pred, double a, double b)
{
   bool uno = isnan(a) || isnan(b);
   switch (pred) {
   case AIR_FCMP_FALSE: return false;
   case AIR_FCMP_OEQ:   return !uno && a == b;
   case AIR_FCMP_OGT:   return !uno && a > b;
   case AIR_FCMP_OGE:   return !uno && a >= b;
   case AIR_FCMP_OLT:   return !uno && a < b;
   case AIR_FCMP_OLE:   return !uno && a <= b;
   case AIR_FCMP_ONE:   return !uno && a != b;
   case AIR_FCMP_ORD:   return !uno;
   case AIR_FCMP_UNO:   return uno;
   case AIR_FCMP_UEQ:   return uno || a == b;
   case AIR_FCMP_UGT:   return uno || a > b;
   case AIR_FCMP_UGE:   return uno || a >= b;
   case AIR_FCMP_ULT:   return uno || a < b;
   case AIR_FCMP_ULE:   return uno || a <= b;
   case AIR_FCMP_UNE:   return uno || a != b;
   case AIR_FCMP_TRUE:  return true;
   default:             return false;
   }
}

static struct air_value *
opt_fold_bitcast_const(struct air_value *v, struct air_type *type)
{
   switch (v->kind) {
   case AIR_VALUE_CONST_NULL:
      return air_const_null(type);
   case AIR_VALUE_CONST_UNDEF:
      return air_const_undef(type);
   case AIR_VALUE_CONST_POISON:
      return air_const_poison(type);
   default:
      break;
   }
   if (v->type->kind == AIR_TYPE_POINTER || type->kind == AIR_TYPE_POINTER)
      return NULL;
   unsigned count = air_type_components(type);
   if (air_type_components(v->type) != count || count > 16)
      return NULL;
   if (type->kind == AIR_TYPE_VECTOR) {
      if (v->kind != AIR_VALUE_CONST_VECTOR)
         return NULL;
      struct air_value *els[16];
      for (unsigned i = 0; i < count; i++) {
         els[i] = opt_fold_bitcast_const(v->aggregate.elements[i],
                                         type->element);
         if (!els[i])
            return NULL;
      }
      return air_const_vector(els, count);
   }
   uint64_t bits;
   if (!opt_scalar_bits(v, &bits))
      return NULL;
   if (air_type_bit_size(v->type) != air_type_bit_size(type))
      return NULL;
   return opt_const_from_bits(type, bits);
}

static struct air_value *
opt_fold_int_binop(enum air_op op, struct air_value *x, struct air_value *y)
{
   struct air_type *type = x->type;
   struct air_type *el = air_type_scalar(type);
   unsigned count = air_type_components(type);
   if (el->kind != AIR_TYPE_INT || count > 16)
      return NULL;
   unsigned w = el->n;
   uint64_t mask = width_mask(w);
   uint64_t sign_bit = 1ull << (w - 1);
   struct air_value *els[16];
   for (unsigned i = 0; i < count; i++) {
      struct air_value *ex = opt_const_element(x, i);
      struct air_value *ey = opt_const_element(y, i);
      uint64_t a, b, r;
      if (!ex || !ey || !opt_scalar_bits(ex, &a) || !opt_scalar_bits(ey, &b))
         return NULL;
      a &= mask;
      b &= mask;
      switch (op) {
      case AIR_OP_ADD:
         r = a + b;
         break;
      case AIR_OP_SUB:
         r = a - b;
         break;
      case AIR_OP_MUL:
         r = a * b;
         break;
      case AIR_OP_UDIV:
         if (!b)
            return NULL;
         r = a / b;
         break;
      case AIR_OP_UREM:
         if (!b)
            return NULL;
         r = a % b;
         break;
      case AIR_OP_SDIV:
      case AIR_OP_SREM: {
         if (!b)
            return NULL;
         if (a == sign_bit && b == mask)
            return NULL;
         int64_t sa = (int64_t)((w < 64 && (a & sign_bit)) ? (a | ~mask) : a);
         int64_t sb = (int64_t)((w < 64 && (b & sign_bit)) ? (b | ~mask) : b);
         r = op == AIR_OP_SDIV ? (uint64_t)(sa / sb) : (uint64_t)(sa % sb);
         break;
      }
      case AIR_OP_SHL:
         if (b >= w)
            return NULL;
         r = a << b;
         break;
      case AIR_OP_LSHR:
         if (b >= w)
            return NULL;
         r = a >> b;
         break;
      case AIR_OP_ASHR: {
         if (b >= w)
            return NULL;
         int64_t sa = (int64_t)((w < 64 && (a & sign_bit)) ? (a | ~mask) : a);
         r = (uint64_t)(sa >> b);
         break;
      }
      case AIR_OP_AND:
         r = a & b;
         break;
      case AIR_OP_OR:
         r = a | b;
         break;
      case AIR_OP_XOR:
         r = a ^ b;
         break;
      default:
         return NULL;
      }
      els[i] = opt_const_from_bits(el, r);
   }
   return count == 1 ? els[0] : air_const_vector(els, count);
}

static struct air_value *
opt_fold_instr(struct air_module *m, struct air_value *v, bool *rewrote)
{
   struct air_instr *in = &v->instr;
   struct air_value **ops = in->operands;

   switch (in->op) {
   case AIR_OP_ADD ... AIR_OP_XOR: {
      struct air_value *x = ops[0], *y = ops[1];
      if (air_value_is_constant(x) && air_value_is_constant(y)) {
         struct air_value *f = opt_fold_int_binop(in->op, x, y);
         if (f)
            return f;
      }
      switch (in->op) {
      case AIR_OP_ADD:
         if (opt_is_zero_int(y))
            return x;
         if (opt_is_zero_int(x))
            return y;
         /* add x, (sub 0, y) -> sub x, y */
         if (y->kind == AIR_VALUE_INSTR && y->instr.op == AIR_OP_SUB &&
             opt_is_zero_int(y->instr.operands[0])) {
            in->op = AIR_OP_SUB;
            in->operands[1] = y->instr.operands[1];
            *rewrote = true;
         } else if (x->kind == AIR_VALUE_INSTR && x->instr.op == AIR_OP_SUB &&
                    opt_is_zero_int(x->instr.operands[0])) {
            in->op = AIR_OP_SUB;
            in->operands[0] = y;
            in->operands[1] = x->instr.operands[1];
            *rewrote = true;
         }
         break;
      case AIR_OP_SUB:
         if (opt_is_zero_int(y))
            return x;
         if (opt_value_equal(x, y))
            return air_const_null(v->type);
         if (opt_is_zero_int(x) && y->kind == AIR_VALUE_INSTR &&
             y->instr.op == AIR_OP_SUB && opt_is_zero_int(y->instr.operands[0]))
            return y->instr.operands[1];
         break;
      case AIR_OP_MUL:
         if (opt_is_zero_int(y) || opt_is_zero_int(x))
            return air_const_null(v->type);
         if (opt_is_one_int(y))
            return x;
         if (opt_is_one_int(x))
            return y;
         break;
      case AIR_OP_UDIV:
      case AIR_OP_SDIV:
         if (opt_is_one_int(y))
            return x;
         break;
      case AIR_OP_UREM:
      case AIR_OP_SREM:
         if (opt_is_one_int(y))
            return air_const_null(v->type);
         break;
      case AIR_OP_SHL:
      case AIR_OP_LSHR:
      case AIR_OP_ASHR:
         if (opt_is_zero_int(y))
            return x;
         if (opt_is_zero_int(x))
            return air_const_null(v->type);
         break;
      case AIR_OP_AND:
         if (opt_is_zero_int(y) || opt_is_zero_int(x))
            return air_const_null(v->type);
         if (opt_is_all_ones(y))
            return x;
         if (opt_is_all_ones(x))
            return y;
         if (opt_value_equal(x, y))
            return x;
         break;
      case AIR_OP_OR:
         if (opt_is_zero_int(y))
            return x;
         if (opt_is_zero_int(x))
            return y;
         if (opt_is_all_ones(y))
            return opt_all_ones_const(v->type);
         if (opt_is_all_ones(x))
            return opt_all_ones_const(v->type);
         if (opt_value_equal(x, y))
            return x;
         break;
      case AIR_OP_XOR:
         if (opt_is_zero_int(y))
            return x;
         if (opt_is_zero_int(x))
            return y;
         if (opt_value_equal(x, y))
            return air_const_null(v->type);
         if (opt_is_all_ones(y) && x->kind == AIR_VALUE_INSTR &&
             x->instr.op == AIR_OP_XOR && opt_is_all_ones(x->instr.operands[1]))
            return x->instr.operands[0];
         break;
      default:
         break;
      }
      break;
   }
   case AIR_OP_FNEG: {
      struct air_value *x = ops[0];
      if (x->kind == AIR_VALUE_INSTR && x->instr.op == AIR_OP_FNEG)
         return x->instr.operands[0];
      if (air_value_is_constant(x)) {
         struct air_type *el = air_type_scalar(v->type);
         unsigned count = air_type_components(v->type);
         if (air_type_is_float(el) && count <= 16) {
            uint64_t sign = 1ull << (air_type_bit_size(el) - 1);
            struct air_value *els[16];
            bool ok = true;
            for (unsigned i = 0; i < count; i++) {
               struct air_value *ex = opt_const_element(x, i);
               uint64_t bits;
               if (!ex || !opt_scalar_bits(ex, &bits)) {
                  ok = false;
                  break;
               }
               els[i] = air_const_float_bits(el, bits ^ sign);
            }
            if (ok)
               return count == 1 ? els[0] : air_const_vector(els, count);
         }
      }
      break;
   }
   case AIR_OP_TRUNC:
   case AIR_OP_ZEXT:
   case AIR_OP_SEXT: {
      struct air_value *x = ops[0];
      if (x->type == v->type)
         return x;
      if (air_value_is_constant(x)) {
         struct air_type *el = air_type_scalar(v->type);
         unsigned count = air_type_components(v->type);
         unsigned from = air_type_bit_size(x->type);
         if (el->kind == AIR_TYPE_INT && count <= 16 && from >= 1 &&
             from <= 64) {
            uint64_t fmask = width_mask(from);
            uint64_t sign = 1ull << (from - 1);
            struct air_value *els[16];
            bool ok = true;
            for (unsigned i = 0; i < count; i++) {
               struct air_value *ex = opt_const_element(x, i);
               uint64_t bits;
               if (!ex || !opt_scalar_bits(ex, &bits)) {
                  ok = false;
                  break;
               }
               bits &= fmask;
               if (in->op == AIR_OP_SEXT && from < 64 && (bits & sign))
                  bits |= ~fmask;
               els[i] = opt_const_from_bits(el, bits);
            }
            if (ok)
               return count == 1 ? els[0] : air_const_vector(els, count);
         }
      }
      if (x->kind == AIR_VALUE_INSTR) {
         if (x->instr.op == in->op) {
            in->operands[0] = x->instr.operands[0];
            *rewrote = true;
         } else if (in->op == AIR_OP_TRUNC &&
                    (x->instr.op == AIR_OP_ZEXT ||
                     x->instr.op == AIR_OP_SEXT) &&
                    x->instr.operands[0]->type == v->type) {
            return x->instr.operands[0];
         }
      }
      break;
   }
   case AIR_OP_BITCAST: {
      struct air_value *x = ops[0];
      if (x->type == v->type)
         return x;
      if (air_value_is_constant(x)) {
         struct air_value *f = opt_fold_bitcast_const(x, v->type);
         if (f)
            return f;
      }
      if (x->kind == AIR_VALUE_INSTR && x->instr.op == AIR_OP_BITCAST) {
         struct air_value *base = x->instr.operands[0];
         if (base->type == v->type)
            return base;
         in->operands[0] = base;
         *rewrote = true;
      }
      break;
   }
   case AIR_OP_ADDRSPACECAST:
      if (ops[0]->type == v->type)
         return ops[0];
      break;
   case AIR_OP_PTRTOINT:
      if (ops[0]->kind == AIR_VALUE_INSTR &&
          ops[0]->instr.op == AIR_OP_INTTOPTR &&
          ops[0]->instr.operands[0]->type == v->type)
         return ops[0]->instr.operands[0];
      break;
   case AIR_OP_INTTOPTR: {
      struct air_value *x = ops[0];
      if (x->kind == AIR_VALUE_INSTR && x->instr.op == AIR_OP_PTRTOINT &&
          x->type->kind == AIR_TYPE_INT && x->type->n == 64) {
         struct air_value *p = x->instr.operands[0];
         if (p->type == v->type)
            return p;
      }
      break;
   }
   case AIR_OP_GEP: {
      bool all_zero = in->num_operands >= 2;
      for (unsigned i = 1; i < in->num_operands; i++) {
         if (!opt_is_zero_int(ops[i])) {
            all_zero = false;
            break;
         }
      }
      if (all_zero && ops[0]->type == v->type)
         return ops[0];
      if (in->num_operands == 2 && in->source_type->kind == AIR_TYPE_INT &&
          in->source_type->n == 8 && ops[0]->kind == AIR_VALUE_INSTR &&
          ops[0]->instr.op == AIR_OP_GEP &&
          ops[0]->instr.num_operands == 2 &&
          ops[0]->instr.source_type == in->source_type &&
          ops[0]->instr.operands[1]->kind == AIR_VALUE_CONST_INT &&
          ops[1]->kind == AIR_VALUE_CONST_INT &&
          ops[0]->instr.operands[1]->type == ops[1]->type) {
         int64_t s1 =
            (int64_t)air_const_int_value(ops[0]->instr.operands[1], true);
         int64_t s2 = (int64_t)air_const_int_value(ops[1], true);
         int64_t sum;
         if (!__builtin_add_overflow(s1, s2, &sum)) {
            struct air_type *idx_type = ops[1]->type;
            unsigned w = idx_type->n;
            if (w < 64) {
               int64_t limit = (int64_t)(1ull << (w - 1));
               if (sum < -limit || sum > limit - 1)
                  idx_type = air_type_int(m, 64);
            }
            struct air_value *c = air_const_int(idx_type, (uint64_t)sum);
            in->operands[0] = ops[0]->instr.operands[0];
            in->operands[1] = c;
            in->inbounds = in->inbounds && ops[0]->instr.inbounds;
            *rewrote = true;
         }
      }
      break;
   }
   case AIR_OP_ICMP: {
      struct air_value *x = ops[0], *y = ops[1];
      if (air_value_is_constant(x) && air_value_is_constant(y) &&
          x->type->kind != AIR_TYPE_POINTER) {
         struct air_type *el = air_type_scalar(x->type);
         unsigned count = air_type_components(x->type);
         if (el->kind == AIR_TYPE_INT && count <= 16) {
            struct air_type *i1 = air_type_int(m, 1);
            struct air_value *els[16];
            bool ok = true;
            for (unsigned i = 0; i < count; i++) {
               struct air_value *ex = opt_const_element(x, i);
               struct air_value *ey = opt_const_element(y, i);
               uint64_t a, b;
               if (!ex || !ey || !opt_scalar_bits(ex, &a) ||
                   !opt_scalar_bits(ey, &b)) {
                  ok = false;
                  break;
               }
               els[i] =
                  air_const_int(i1, opt_eval_icmp(in->predicate, el->n, a, b));
            }
            if (ok)
               return count == 1 ? els[0] : air_const_vector(els, count);
         }
      }
      if (opt_value_equal(x, y) && x->type->kind == AIR_TYPE_INT) {
         bool eq_true = in->predicate == AIR_ICMP_EQ ||
                        in->predicate == AIR_ICMP_UGE ||
                        in->predicate == AIR_ICMP_ULE ||
                        in->predicate == AIR_ICMP_SGE ||
                        in->predicate == AIR_ICMP_SLE;
         return air_const_int(v->type, eq_true ? 1 : 0);
      }
      break;
   }
   case AIR_OP_FCMP: {
      struct air_value *x = ops[0], *y = ops[1];
      if (air_value_is_constant(x) && air_value_is_constant(y)) {
         unsigned count = air_type_components(x->type);
         if (count <= 16) {
            struct air_type *i1 = air_type_int(m, 1);
            struct air_value *els[16];
            bool ok = true;
            for (unsigned i = 0; i < count; i++) {
               struct air_value *ex = opt_const_element(x, i);
               struct air_value *ey = opt_const_element(y, i);
               double a, b;
               if (ex && ex->kind == AIR_VALUE_CONST_FLOAT)
                  a = air_const_float_value(ex);
               else if (ex && ex->kind == AIR_VALUE_CONST_NULL)
                  a = 0.0;
               else {
                  ok = false;
                  break;
               }
               if (ey && ey->kind == AIR_VALUE_CONST_FLOAT)
                  b = air_const_float_value(ey);
               else if (ey && ey->kind == AIR_VALUE_CONST_NULL)
                  b = 0.0;
               else {
                  ok = false;
                  break;
               }
               els[i] = air_const_int(i1, opt_eval_fcmp(in->predicate, a, b));
            }
            if (ok)
               return count == 1 ? els[0] : air_const_vector(els, count);
         }
      }
      break;
   }
   case AIR_OP_SELECT: {
      struct air_value *c = ops[0], *t = ops[1], *f = ops[2];
      if (c->type->kind == AIR_TYPE_INT && c->type->n == 1) {
         if (c->kind == AIR_VALUE_CONST_INT)
            return c->integer ? t : f;
         if (c->kind == AIR_VALUE_CONST_NULL)
            return f;
      } else if (opt_is_all_ones(c)) {
         return t;
      } else if (opt_is_zero_int(c)) {
         return f;
      }
      if (opt_value_equal(t, f))
         return t;
      if (opt_is_one_int(t) && opt_is_zero_int(f) && v->type == c->type)
         return c;
      break;
   }
   case AIR_OP_EXTRACTELEMENT: {
      struct air_value *vec = ops[0], *idx = ops[1];
      if (idx->kind != AIR_VALUE_CONST_INT && idx->kind != AIR_VALUE_CONST_NULL)
         break;
      uint64_t k = idx->kind == AIR_VALUE_CONST_NULL ? 0 : idx->integer;
      if (k >= vec->type->n)
         break;
      if (air_value_is_constant(vec)) {
         struct air_value *e = opt_const_element(vec, k);
         if (e)
            return e;
      }
      if (vec->kind == AIR_VALUE_INSTR &&
          vec->instr.op == AIR_OP_INSERTELEMENT &&
          (vec->instr.operands[2]->kind == AIR_VALUE_CONST_INT ||
           vec->instr.operands[2]->kind == AIR_VALUE_CONST_NULL)) {
         uint64_t ik = vec->instr.operands[2]->kind == AIR_VALUE_CONST_NULL
                          ? 0
                          : vec->instr.operands[2]->integer;
         if (ik == k)
            return vec->instr.operands[1];
         in->operands[0] = vec->instr.operands[0];
         *rewrote = true;
      } else if (vec->kind == AIR_VALUE_INSTR &&
                 vec->instr.op == AIR_OP_SHUFFLEVECTOR) {
         struct air_value *mask = vec->instr.operands[2];
         struct air_value *me = opt_const_element(mask, k);
         if (!me)
            break;
         if (me->kind == AIR_VALUE_CONST_UNDEF)
            return air_const_undef(v->type);
         if (me->kind == AIR_VALUE_CONST_POISON)
            return air_const_poison(v->type);
         uint64_t mk;
         if (!opt_scalar_bits(me, &mk))
            break;
         unsigned an = vec->instr.operands[0]->type->n;
         unsigned bn = vec->instr.operands[1]->type->n;
         if (mk < an) {
            in->operands[0] = vec->instr.operands[0];
            in->operands[1] = air_const_int(air_type_int(m, 32), mk);
            *rewrote = true;
         } else if (mk < an + bn) {
            in->operands[0] = vec->instr.operands[1];
            in->operands[1] = air_const_int(air_type_int(m, 32), mk - an);
            *rewrote = true;
         }
      }
      break;
   }
   case AIR_OP_INSERTELEMENT: {
      struct air_value *vec = ops[0], *el = ops[1], *idx = ops[2];
      if (idx->kind != AIR_VALUE_CONST_INT && idx->kind != AIR_VALUE_CONST_NULL)
         break;
      uint64_t k = idx->kind == AIR_VALUE_CONST_NULL ? 0 : idx->integer;
      if (k >= vec->type->n)
         break;
      if (air_value_is_constant(vec) && air_value_is_constant(el) &&
          vec->type->n <= 16) {
         struct air_value *els[16];
         bool ok = true;
         for (unsigned i = 0; i < vec->type->n; i++) {
            els[i] = i == k ? el : opt_const_element(vec, i);
            if (!els[i]) {
               ok = false;
               break;
            }
         }
         if (ok)
            return air_const_vector(els, vec->type->n);
      }
      if (vec->kind == AIR_VALUE_INSTR &&
          vec->instr.op == AIR_OP_INSERTELEMENT &&
          (vec->instr.operands[2]->kind == AIR_VALUE_CONST_INT ||
           vec->instr.operands[2]->kind == AIR_VALUE_CONST_NULL)) {
         uint64_t ik = vec->instr.operands[2]->kind == AIR_VALUE_CONST_NULL
                          ? 0
                          : vec->instr.operands[2]->integer;
         if (ik == k) {
            in->operands[0] = vec->instr.operands[0];
            *rewrote = true;
         }
      }
      break;
   }
   case AIR_OP_SHUFFLEVECTOR: {
      struct air_value *a = ops[0], *b = ops[1], *mask = ops[2];
      unsigned out_n = v->type->n;
      unsigned in_n = a->type->n;
      if (out_n <= 16) {
         bool identity = out_n == in_n;
         bool all_const = true;
         struct air_value *els[16];
         for (unsigned i = 0; i < out_n; i++) {
            struct air_value *me = opt_const_element(mask, i);
            if (!me) {
               identity = false;
               all_const = false;
               break;
            }
            if (me->kind == AIR_VALUE_CONST_UNDEF) {
               els[i] = air_const_undef(v->type->element);
               continue;
            }
            if (me->kind == AIR_VALUE_CONST_POISON) {
               els[i] = air_const_poison(v->type->element);
               continue;
            }
            uint64_t mk;
            if (!opt_scalar_bits(me, &mk)) {
               identity = false;
               all_const = false;
               break;
            }
            if (mk != i)
               identity = false;
            struct air_value *src = mk < in_n ? a : b;
            unsigned sk = mk < in_n ? mk : mk - in_n;
            if (sk >= src->type->n || !air_value_is_constant(src)) {
               all_const = false;
            } else {
               els[i] = opt_const_element(src, sk);
               if (!els[i])
                  all_const = false;
            }
         }
         if (identity)
            return a;
         if (all_const)
            return air_const_vector(els, out_n);
      }
      break;
   }
   case AIR_OP_EXTRACTVALUE: {
      if (in->num_indices != 1)
         break;
      unsigned k = in->indices[0];
      struct air_value *agg = ops[0];
      if (agg->kind == AIR_VALUE_CONST_AGGREGATE && k < agg->aggregate.count)
         return agg->aggregate.elements[k];
      if (agg->kind == AIR_VALUE_CONST_NULL)
         return air_const_null(v->type);
      if (agg->kind == AIR_VALUE_CONST_UNDEF)
         return air_const_undef(v->type);
      if (agg->kind == AIR_VALUE_CONST_POISON)
         return air_const_poison(v->type);
      if (agg->kind == AIR_VALUE_INSTR &&
          agg->instr.op == AIR_OP_INSERTVALUE && agg->instr.num_indices == 1) {
         if (agg->instr.indices[0] == k)
            return agg->instr.operands[1];
         in->operands[0] = agg->instr.operands[0];
         *rewrote = true;
      }
      break;
   }
   case AIR_OP_PHI: {
      struct air_value *same = NULL;
      bool uniform = true;
      for (unsigned i = 0; i < in->num_operands; i++) {
         struct air_value *op = ops[i];
         if (op == v)
            continue;
         if (!same)
            same = op;
         else if (!opt_value_equal(same, op)) {
            uniform = false;
            break;
         }
      }
      if (uniform && same &&
          (air_value_is_constant(same) || same->kind == AIR_VALUE_ARGUMENT ||
           same->kind == AIR_VALUE_GLOBAL))
         return same;
      break;
   }
   default:
      break;
   }
   return NULL;
}

/* Instructions in a block are visited in order. Only phis can have a
 * forward reference in the block and those never enter the set. */
static uint32_t
opt_instr_cse_hash(const void *key)
{
   const struct air_value *v = key;
   const struct air_instr *in = &v->instr;
   uint32_t h = (uint32_t)(uintptr_t)v->type ^ (in->op * 0x9e3779b1u);
   h = h * 31 + in->predicate;
   h = h * 31 + in->fast_math;
   for (unsigned i = 0; i < in->num_operands; i++) {
      const struct air_value *op = in->operands[i];
      h = h * 31 + (air_value_is_constant(op) ? air_const_hash(op)
                                              : (uint32_t)(uintptr_t)op);
   }
   for (unsigned i = 0; i < in->num_indices; i++)
      h = h * 31 + in->indices[i];
   return h;
}

static bool
opt_instr_cse_equal(const void *ka, const void *kb)
{
   const struct air_value *a = ka, *b = kb;
   const struct air_instr *ia = &a->instr, *ib = &b->instr;
   if (ia->op != ib->op || a->type != b->type ||
       ia->source_type != ib->source_type || ia->predicate != ib->predicate ||
       ia->fast_math != ib->fast_math || ia->inbounds != ib->inbounds ||
       ia->num_operands != ib->num_operands ||
       ia->num_indices != ib->num_indices)
      return false;
   for (unsigned i = 0; i < ia->num_operands; i++) {
      if (!opt_value_equal(ia->operands[i], ib->operands[i]))
         return false;
   }
   for (unsigned i = 0; i < ia->num_indices; i++) {
      if (ia->indices[i] != ib->indices[i])
         return false;
   }
   return true;
}

/* Use the writer's scratch index as the head of a list of operand slots.
 * The slots stay put even when the array grows or an instruction is
 * unlinked. DCE takes the index back at the end of each pass. */
struct opt_use {
   struct air_value **slot;
   unsigned next;
};

static void
opt_add_uses(struct util_dynarray *uses, struct air_value *v)
{
   for (unsigned i = 0; i < v->instr.num_operands; i++) {
      struct air_value **slot = &v->instr.operands[i];
      if ((*slot)->kind == AIR_VALUE_INSTR) {
         struct opt_use use = {slot, (*slot)->index};
         (*slot)->index = util_dynarray_num_elements(uses, struct opt_use);
         util_dynarray_append(uses, use);
      }
   }
}

static void
opt_rauw(struct air_function *f, struct util_dynarray *uses,
         struct air_value *old, struct air_value *repl)
{
   /* Build the lists on the first replacement, including back edges. */
   if (!uses->size) {
      struct opt_use sentinel = {0};
      util_dynarray_append(uses, sentinel);
      air_foreach_block(block, f)
         air_foreach_instr(v, block)
            v->index = 0;
      air_foreach_block(block, f)
         air_foreach_instr(v, block)
            opt_add_uses(uses, v);
   }

   for (unsigned i = old->index; i;) {
      struct opt_use *use = util_dynarray_element(uses, struct opt_use, i);
      unsigned here = i;
      i = use->next;
      /* Folding can already have rewritten this slot in place. */
      if (*use->slot != old)
         continue;
      *use->slot = repl;
      if (repl->kind == AIR_VALUE_INSTR) {
         use->next = repl->index;
         repl->index = here;
      }
   }
}

static bool
opt_is_dce_root(const struct air_value *v)
{
   switch (v->instr.op) {
   case AIR_OP_LOAD:
   case AIR_OP_STORE:
   case AIR_OP_CALL:
   case AIR_OP_BR:
   case AIR_OP_CONDBR:
   case AIR_OP_RET:
   case AIR_OP_UNREACHABLE:
      return true;
   default:
      return false;
   }
}

static bool
opt_dce_function(struct air_function *f, void *mem)
{
   struct util_dynarray work;
   util_dynarray_init(&work, mem);

   air_foreach_block(block, f) {
      air_foreach_instr(v, block) {
         v->index = 0;
         if (opt_is_dce_root(v)) {
            v->index = 1;
            util_dynarray_append_typed(&work, struct air_value *, v);
         }
      }
   }
   while (work.size) {
      struct air_value *v = util_dynarray_pop(&work, struct air_value *);
      for (unsigned i = 0; i < v->instr.num_operands; i++) {
         struct air_value *op = v->instr.operands[i];
         if (op->kind == AIR_VALUE_INSTR && !op->index) {
            op->index = 1;
            util_dynarray_append_typed(&work, struct air_value *, op);
         }
      }
   }

   bool changed = false;
   air_foreach_block(block, f) {
      air_foreach_instr_safe(v, block) {
         if (!v->index) {
            list_del(&v->instr.link);
            changed = true;
         }
      }
   }
   util_dynarray_fini(&work);
   return changed;
}

void
air_module_optimize(struct air_module *m)
{
   void *mem = ralloc_context(NULL);
   struct util_dynarray uses;
   util_dynarray_init(&uses, mem);

   list_for_each_entry(struct air_function, f, &m->functions, link) {
      if (air_function_is_declaration(f))
         continue;
      for (unsigned iter = 0; iter < 8; iter++) {
         bool changed = false;
         util_dynarray_clear(&uses);
         air_foreach_block(block, f) {
            struct set seen;
            _mesa_set_init(&seen, mem, opt_instr_cse_hash, opt_instr_cse_equal);
            air_foreach_instr_safe(v, block) {
               bool rewrote = false;
               struct air_value *repl = opt_fold_instr(m, v, &rewrote);
               if (rewrote) {
                  changed = true;
                  if (uses.size)
                     opt_add_uses(&uses, v);
               }
               if (!repl && opt_is_pure_instr(v)) {
                  bool found;
                  struct set_entry *e = _mesa_set_search_or_add(&seen, v, &found);
                  if (e && found)
                     repl = (struct air_value *)e->key;
               }
               if (repl) {
                  opt_rauw(f, &uses, v, repl);
                  list_del(&v->instr.link);
                  changed = true;
               }
            }
            _mesa_set_fini(&seen, NULL);
         }
         changed |= opt_dce_function(f, mem);
         if (!changed)
            break;
      }
   }

   ralloc_free(mem);
}
