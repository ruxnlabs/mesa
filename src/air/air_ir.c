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
