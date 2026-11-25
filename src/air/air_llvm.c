/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * The module of air_ir.h handed to LLVM, which writes it as bitcode: the
 * writer of a build with -Dair-writer=llvm. It is there so that our own
 * writer can be held against LLVM's, module by module, and it is the only
 * file of the compiler that uses LLVM.
 *
 * LLVM's builder folds what has constant operands, as it did when the
 * translator called it itself, so this path writes what the translator
 * wrote before it had a form of its own.
 */

#include "air_private.h"
#include "air_ir.h"

#include <llvm-c/Analysis.h>
#include <llvm-c/BitWriter.h>
#include <llvm-c/Core.h>

#include "util/half_float.h"
#include "util/hash_table.h"
#include "util/ralloc.h"
#include "util/set.h"

struct air_llvm {
   LLVMContextRef lc;
   LLVMModuleRef mod;
   LLVMBuilderRef b;
   /* struct air_type * to LLVMTypeRef, struct air_value * and
    * struct air_block * to LLVMValueRef and LLVMBasicBlockRef,
    * struct air_md * to LLVMMetadataRef. */
   struct hash_table *types;
   struct hash_table *values;
   struct hash_table *blocks;
   struct hash_table *mds;
   char *error;
};

static void
fail(struct air_llvm *l, const char *format, ...)
{
   if (l->error)
      return;
   va_list args;
   va_start(args, format);
   if (vasprintf(&l->error, format, args) < 0)
      l->error = NULL;
   va_end(args);
}

static void *
find(struct hash_table *table, const void *key)
{
   struct hash_entry *entry = _mesa_hash_table_search(table, key);
   return entry ? entry->data : NULL;
}

static LLVMTypeRef
type(struct air_llvm *l, struct air_type *t)
{
   LLVMTypeRef found = find(l->types, t);
   if (found)
      return found;

   LLVMTypeRef members[64];
   switch (t->kind) {
   case AIR_TYPE_VOID:
      found = LLVMVoidTypeInContext(l->lc);
      break;
   case AIR_TYPE_HALF:
      found = LLVMHalfTypeInContext(l->lc);
      break;
   case AIR_TYPE_FLOAT:
      found = LLVMFloatTypeInContext(l->lc);
      break;
   case AIR_TYPE_DOUBLE:
      found = LLVMDoubleTypeInContext(l->lc);
      break;
   case AIR_TYPE_INT:
      found = LLVMIntTypeInContext(l->lc, t->n);
      break;
   case AIR_TYPE_POINTER:
      found = LLVMPointerTypeInContext(l->lc, t->n);
      break;
   case AIR_TYPE_VECTOR:
      found = LLVMVectorType(type(l, t->element), t->n);
      break;
   case AIR_TYPE_ARRAY:
      found = LLVMArrayType2(type(l, t->element), t->n);
      break;
   case AIR_TYPE_STRUCT:
   case AIR_TYPE_FUNCTION:
      if (t->n > ARRAY_SIZE(members)) {
         fail(l, "a type of %u members", t->n);
         return LLVMVoidTypeInContext(l->lc);
      }
      for (unsigned i = 0; i < t->n; i++)
         members[i] = type(l, t->members[i]);
      found = t->kind == AIR_TYPE_STRUCT
                 ? LLVMStructTypeInContext(l->lc, members, t->n, t->packed)
                 : LLVMFunctionType(type(l, t->element), members, t->n,
                                    t->vararg);
      break;
   default:
      fail(l, "a type of kind %u for a value", t->kind);
      return LLVMVoidTypeInContext(l->lc);
   }
   _mesa_hash_table_insert(l->types, t, found);
   return found;
}

static LLVMValueRef value(struct air_llvm *l, struct air_value *v);

static LLVMValueRef
constant(struct air_llvm *l, struct air_value *v)
{
   LLVMTypeRef t = type(l, v->type);
   LLVMValueRef elements[64];

   switch (v->kind) {
   case AIR_VALUE_CONST_INT:
      return LLVMConstInt(t, v->integer, false);
   case AIR_VALUE_CONST_FLOAT:
      switch (v->type->kind) {
      case AIR_TYPE_HALF:
         return LLVMConstReal(t, _mesa_half_to_float(v->float_bits));
      case AIR_TYPE_FLOAT: {
         uint32_t bits = v->float_bits;
         float f;
         memcpy(&f, &bits, 4);
         return LLVMConstReal(t, f);
      }
      default: {
         double d;
         memcpy(&d, &v->float_bits, 8);
         return LLVMConstReal(t, d);
      }
      }
   case AIR_VALUE_CONST_NULL:
      return LLVMConstNull(t);
   case AIR_VALUE_CONST_UNDEF:
      return LLVMGetUndef(t);
   case AIR_VALUE_CONST_POISON:
      return LLVMGetPoison(t);
   case AIR_VALUE_CONST_VECTOR:
   case AIR_VALUE_CONST_AGGREGATE:
      if (v->aggregate.count > ARRAY_SIZE(elements)) {
         fail(l, "a constant of %u elements", v->aggregate.count);
         return LLVMGetUndef(t);
      }
      for (unsigned i = 0; i < v->aggregate.count; i++)
         elements[i] = value(l, v->aggregate.elements[i]);
      if (v->kind == AIR_VALUE_CONST_VECTOR)
         return LLVMConstVector(elements, v->aggregate.count);
      if (v->type->kind == AIR_TYPE_ARRAY)
         return LLVMConstArray2(type(l, v->type->element), elements,
                                v->aggregate.count);
      return LLVMConstNamedStruct(t, elements, v->aggregate.count);
   case AIR_VALUE_CONST_CAST: {
      LLVMValueRef operand = value(l, v->cast.operand);
      switch (v->cast.op) {
      case AIR_OP_BITCAST:
         return LLVMConstBitCast(operand, t);
      case AIR_OP_INTTOPTR:
         return LLVMConstIntToPtr(operand, t);
      case AIR_OP_PTRTOINT:
         return LLVMConstPtrToInt(operand, t);
      case AIR_OP_ADDRSPACECAST:
         return LLVMConstAddrSpaceCast(operand, t);
      default:
         fail(l, "a constant cast %u", v->cast.op);
         return LLVMGetUndef(t);
      }
   }
   default:
      fail(l, "a value of kind %u where a constant was looked for", v->kind);
      return LLVMGetUndef(t);
   }
}

static LLVMValueRef
value(struct air_llvm *l, struct air_value *v)
{
   LLVMValueRef found = find(l->values, v);
   if (found)
      return found;
   if (air_value_is_constant(v)) {
      found = constant(l, v);
      _mesa_hash_table_insert(l->values, v, found);
      return found;
   }
   /* Functions, globals and arguments are made before any instruction, and
    * an instruction before what uses it, but for a phi's sources. */
   fail(l, "a value used before it is made");
   return LLVMGetUndef(type(l, v->type));
}

static LLVMMetadataRef
md(struct air_llvm *l, struct air_md *m)
{
   if (!m)
      return NULL;
   LLVMMetadataRef found = find(l->mds, m);
   if (found)
      return found;

   switch (m->kind) {
   case AIR_MD_STRING:
      found = LLVMMDStringInContext2(l->lc, m->string.bytes, m->string.size);
      break;
   case AIR_MD_VALUE:
      found = LLVMValueAsMetadata(value(l, m->value));
      break;
   default: {
      LLVMMetadataRef *operands =
         calloc(MAX2(m->node.count, 1), sizeof(operands[0]));
      for (unsigned i = 0; i < m->node.count; i++)
         operands[i] = md(l, m->node.operands[i]);
      found = LLVMMDNodeInContext2(l->lc, operands, m->node.count);
      free(operands);
      break;
   }
   }
   _mesa_hash_table_insert(l->mds, m, found);
   return found;
}

static LLVMAttributeRef
attribute(struct air_llvm *l, const struct air_attr *a)
{
   static const char *names[] = {
      [AIR_ATTR_BYVAL] = "byval",         [AIR_ATTR_NOUNWIND] = "nounwind",
      [AIR_ATTR_WILLRETURN] = "willreturn", [AIR_ATTR_NOCAPTURE] = "nocapture",
      [AIR_ATTR_READONLY] = "readonly",   [AIR_ATTR_READNONE] = "readnone",
      [AIR_ATTR_WRITEONLY] = "writeonly", [AIR_ATTR_CONVERGENT] = "convergent",
      [AIR_ATTR_NOUNDEF] = "noundef",     [AIR_ATTR_ALWAYSINLINE] = "alwaysinline",
      [AIR_ATTR_MEMORY] = "memory",
   };
   if (a->kind == AIR_ATTR_STRING)
      return LLVMCreateStringAttribute(l->lc, a->key, strlen(a->key), a->value,
                                       a->value ? strlen(a->value) : 0);
   unsigned kind = LLVMGetEnumAttributeKindForName(names[a->kind],
                                                   strlen(names[a->kind]));
   if (a->kind == AIR_ATTR_BYVAL)
      return LLVMCreateTypeAttribute(l->lc, kind, type(l, a->type));
   return LLVMCreateEnumAttribute(l->lc, kind, a->number);
}

static unsigned
attribute_index(unsigned at)
{
   return at == AIR_ATTR_AT_FUNCTION ? LLVMAttributeFunctionIndex : at;
}

static LLVMOpcode
opcode(enum air_op op)
{
   switch (op) {
   case AIR_OP_ADD: return LLVMAdd;
   case AIR_OP_SUB: return LLVMSub;
   case AIR_OP_MUL: return LLVMMul;
   case AIR_OP_UDIV: return LLVMUDiv;
   case AIR_OP_SDIV: return LLVMSDiv;
   case AIR_OP_UREM: return LLVMURem;
   case AIR_OP_SREM: return LLVMSRem;
   case AIR_OP_SHL: return LLVMShl;
   case AIR_OP_LSHR: return LLVMLShr;
   case AIR_OP_ASHR: return LLVMAShr;
   case AIR_OP_AND: return LLVMAnd;
   case AIR_OP_OR: return LLVMOr;
   case AIR_OP_XOR: return LLVMXor;
   case AIR_OP_FADD: return LLVMFAdd;
   case AIR_OP_FSUB: return LLVMFSub;
   case AIR_OP_FMUL: return LLVMFMul;
   case AIR_OP_FDIV: return LLVMFDiv;
   case AIR_OP_FREM: return LLVMFRem;
   case AIR_OP_TRUNC: return LLVMTrunc;
   case AIR_OP_ZEXT: return LLVMZExt;
   case AIR_OP_SEXT: return LLVMSExt;
   case AIR_OP_FPTOUI: return LLVMFPToUI;
   case AIR_OP_FPTOSI: return LLVMFPToSI;
   case AIR_OP_UITOFP: return LLVMUIToFP;
   case AIR_OP_SITOFP: return LLVMSIToFP;
   case AIR_OP_FPTRUNC: return LLVMFPTrunc;
   case AIR_OP_FPEXT: return LLVMFPExt;
   case AIR_OP_PTRTOINT: return LLVMPtrToInt;
   case AIR_OP_INTTOPTR: return LLVMIntToPtr;
   case AIR_OP_BITCAST: return LLVMBitCast;
   case AIR_OP_ADDRSPACECAST: return LLVMAddrSpaceCast;
   default: return 0;
   }
}

/* Vectors of equal floats.
 *
 * LLVM 23 keeps a float vector whose elements are all equal as one float
 * constant of vector type and writes it to bitcode in a form of its own,
 * where older LLVMs wrote every element. Metal's reader takes that form
 * without complaint and reads another value: a fragment function that
 * returns four times 0.5 draws black. So no such constant may reach the
 * bitcode. Each is written as a bitcast from a vector of twice as many
 * integers of half the width, which LLVM's builder does not fold and which
 * every reader knows. Equal integers are still written element by element,
 * unless LLVM is told otherwise; the check below says if that changes. Our
 * own writer writes every float vector element by element and needs none of
 * this. */

/* All zeroes is written as the null record that every reader knows. */
static bool
is_one_element_vector(LLVMValueRef v)
{
   return LLVMGetTypeKind(LLVMTypeOf(v)) == LLVMVectorTypeKind &&
          (LLVMIsAConstantFP(v) || LLVMIsAConstantInt(v)) && !LLVMIsNull(v);
}

/* At the builder's place: the same vector as an instruction. */
static LLVMValueRef
spell_out(struct air_llvm *l, LLVMValueRef v)
{
   LLVMTypeRef t = LLVMTypeOf(v);
   LLVMTypeRef element = LLVMGetElementType(t);
   unsigned components = LLVMGetVectorSize(t);
   unsigned bit_size = LLVMGetTypeKind(element) == LLVMHalfTypeKind ? 16 : 32;
   LLVMBool loses;

   /* The element's bits, through a scalar of its type. */
   LLVMValueRef scalar =
      LLVMConstReal(element, LLVMConstRealGetDouble(v, &loses));
   uint64_t bits = LLVMConstIntGetZExtValue(
      LLVMConstBitCast(scalar, LLVMIntTypeInContext(l->lc, bit_size)));

   LLVMTypeRef half = LLVMIntTypeInContext(l->lc, bit_size / 2);
   LLVMValueRef halves[32];
   for (unsigned i = 0; i < components && 2 * i + 1 < ARRAY_SIZE(halves); i++) {
      halves[2 * i] =
         LLVMConstInt(half, bits & BITFIELD64_MASK(bit_size / 2), false);
      halves[2 * i + 1] = LLVMConstInt(half, bits >> (bit_size / 2), false);
   }
   return LLVMBuildBitCast(l->b, LLVMConstVector(halves, 2 * components), t,
                           "");
}

static void
spell_out_equal_floats(struct air_llvm *l, LLVMValueRef fn)
{
   for (LLVMBasicBlockRef block = LLVMGetFirstBasicBlock(fn); block;
        block = LLVMGetNextBasicBlock(block)) {
      LLVMValueRef next;
      for (LLVMValueRef instr = LLVMGetFirstInstruction(block); instr;
           instr = next) {
         next = LLVMGetNextInstruction(instr);
         bool phi = LLVMIsAPHINode(instr) != NULL;
         unsigned count =
            phi ? LLVMCountIncoming(instr) : (unsigned)LLVMGetNumOperands(instr);

         for (unsigned i = 0; i < count; i++) {
            LLVMValueRef operand = phi ? LLVMGetIncomingValue(instr, i)
                                       : LLVMGetOperand(instr, i);
            if (!operand || !LLVMIsAConstantFP(operand) ||
                !is_one_element_vector(operand))
               continue;
            /* A phi's value is made where it comes from. */
            if (phi)
               LLVMPositionBuilderBefore(
                  l->b,
                  LLVMGetBasicBlockTerminator(LLVMGetIncomingBlock(instr, i)));
            else
               LLVMPositionBuilderBefore(l->b, instr);
            LLVMSetOperand(instr, i, spell_out(l, operand));
         }
      }
   }
}

/* Whether a constant holds a vector kept as one element, however deep. */
static bool
holds_one_element_vector(LLVMValueRef v, unsigned depth)
{
   if (!LLVMIsAConstant(v) || LLVMIsAGlobalValue(v) || depth > 4)
      return false;
   if (is_one_element_vector(v))
      return true;
   if (LLVMIsAConstantStruct(v) || LLVMIsAConstantArray(v) ||
       LLVMIsAConstantVector(v) || LLVMIsAConstantExpr(v)) {
      for (int i = 0; i < LLVMGetNumOperands(v); i++) {
         if (holds_one_element_vector(LLVMGetOperand(v, i), depth + 1))
            return true;
      }
   }
   return false;
}

static void
check_equal_elements(struct air_llvm *l, LLVMValueRef fn)
{
   for (LLVMBasicBlockRef block = LLVMGetFirstBasicBlock(fn); block;
        block = LLVMGetNextBasicBlock(block)) {
      for (LLVMValueRef instr = LLVMGetFirstInstruction(block); instr;
           instr = LLVMGetNextInstruction(instr)) {
         for (int i = 0; i < LLVMGetNumOperands(instr); i++) {
            if (holds_one_element_vector(LLVMGetOperand(instr, i), 0)) {
               char *printed = LLVMPrintValueToString(instr);
               fail(l, "LLVM kept a vector of equal elements as one element, "
                       "which Metal reads wrongly:%s", printed);
               LLVMDisposeMessage(printed);
               return;
            }
         }
      }
   }
}

static LLVMValueRef
instruction(struct air_llvm *l, struct air_value *v)
{
   struct air_instr *in = &v->instr;
   LLVMValueRef ops[32];
   LLVMValueRef made = NULL;

   if (in->op != AIR_OP_PHI) {
      if (in->num_operands > ARRAY_SIZE(ops)) {
         fail(l, "an instruction of %u operands", in->num_operands);
         return NULL;
      }
      for (unsigned i = 0; i < in->num_operands; i++)
         ops[i] = value(l, in->operands[i]);
   }

   switch (in->op) {
   case AIR_OP_ADD ... AIR_OP_FREM:
      made = LLVMBuildBinOp(l->b, opcode(in->op), ops[0], ops[1], "");
      break;
   case AIR_OP_FNEG:
      made = LLVMBuildFNeg(l->b, ops[0], "");
      break;
   case AIR_OP_TRUNC ... AIR_OP_ADDRSPACECAST:
      made = LLVMBuildCast(l->b, opcode(in->op), ops[0], type(l, v->type), "");
      break;
   case AIR_OP_ICMP:
      made = LLVMBuildICmp(l->b, (LLVMIntPredicate)in->predicate, ops[0],
                           ops[1], "");
      break;
   case AIR_OP_FCMP:
      made = LLVMBuildFCmp(l->b, (LLVMRealPredicate)in->predicate, ops[0],
                           ops[1], "");
      break;
   case AIR_OP_SELECT:
      made = LLVMBuildSelect(l->b, ops[0], ops[1], ops[2], "");
      break;
   case AIR_OP_EXTRACTELEMENT:
      made = LLVMBuildExtractElement(l->b, ops[0], ops[1], "");
      break;
   case AIR_OP_INSERTELEMENT:
      made = LLVMBuildInsertElement(l->b, ops[0], ops[1], ops[2], "");
      break;
   case AIR_OP_SHUFFLEVECTOR:
      made = LLVMBuildShuffleVector(l->b, ops[0], ops[1], ops[2], "");
      break;
   case AIR_OP_EXTRACTVALUE:
      made = LLVMBuildExtractValue(l->b, ops[0], in->indices[0], "");
      break;
   case AIR_OP_INSERTVALUE:
      /* Before the builder folds it into a constant struct, where the pass
       * for equal floats would not find it. */
      if (LLVMIsAConstantFP(ops[1]) && is_one_element_vector(ops[1]))
         ops[1] = spell_out(l, ops[1]);
      made = LLVMBuildInsertValue(l->b, ops[0], ops[1], in->indices[0], "");
      break;
   case AIR_OP_LOAD:
      made = LLVMBuildLoad2(l->b, type(l, v->type), ops[0], "");
      if (in->align)
         LLVMSetAlignment(made, in->align);
      break;
   case AIR_OP_STORE:
      made = LLVMBuildStore(l->b, ops[0], ops[1]);
      if (in->align)
         LLVMSetAlignment(made, in->align);
      break;
   case AIR_OP_GEP:
      made = in->inbounds
                ? LLVMBuildInBoundsGEP2(l->b, type(l, in->source_type), ops[0],
                                        ops + 1, in->num_operands - 1, "")
                : LLVMBuildGEP2(l->b, type(l, in->source_type), ops[0],
                                ops + 1, in->num_operands - 1, "");
      break;
   case AIR_OP_CALL:
      made = LLVMBuildCall2(l->b, type(l, in->source_type), ops[0], ops + 1,
                            in->num_operands - 1, "");
      for (unsigned i = 0; i < in->attrs.count; i++)
         LLVMAddCallSiteAttribute(made, attribute_index(in->attrs.attrs[i].at),
                                  attribute(l, &in->attrs.attrs[i]));
      break;
   case AIR_OP_PHI:
      made = LLVMBuildPhi(l->b, type(l, v->type), "");
      break;
   case AIR_OP_BR:
      made = LLVMBuildBr(l->b, find(l->blocks, in->blocks[0]));
      break;
   case AIR_OP_CONDBR:
      made = LLVMBuildCondBr(l->b, ops[0], find(l->blocks, in->blocks[0]),
                             find(l->blocks, in->blocks[1]));
      break;
   case AIR_OP_RET:
      made = in->num_operands ? LLVMBuildRet(l->b, ops[0])
                              : LLVMBuildRetVoid(l->b);
      break;
   case AIR_OP_UNREACHABLE:
      made = LLVMBuildUnreachable(l->b);
      break;
   default:
      fail(l, "the instruction %u", in->op);
      return NULL;
   }

   if (in->fast_math && LLVMIsAInstruction(made) &&
       LLVMCanValueUseFastMathFlags(made))
      LLVMSetFastMathFlags(made, in->fast_math);
   return made;
}

/* The blocks in an order where each comes after those that dominate it: the
 * reverse of the order a walk along the branches leaves them in. A block
 * the translator added later, as for a discard, may lie at the function's
 * end and hold what a block before it in the list uses. */
static void
walk(struct air_block *block, struct set *seen, struct air_block **order,
     unsigned *count)
{
   if (_mesa_set_search(seen, block))
      return;
   _mesa_set_add(seen, block);
   struct air_value *end = air_block_terminator(block);
   if (end) {
      for (int i = (int)end->instr.num_blocks - 1; i >= 0; i--)
         walk(end->instr.blocks[i], seen, order, count);
   }
   order[(*count)++] = block;
}

static void
function_body(struct air_llvm *l, struct air_function *f, LLVMValueRef fn)
{
   unsigned num_blocks = 0;
   air_foreach_block(block, f) {
      _mesa_hash_table_insert(l->blocks, block,
                              LLVMAppendBasicBlockInContext(l->lc, fn, ""));
      num_blocks++;
   }

   struct air_block **order = calloc(num_blocks, sizeof(order[0]));
   struct set *seen = _mesa_pointer_set_create(NULL);
   unsigned count = 0;
   walk(list_first_entry(&f->blocks, struct air_block, link), seen, order,
        &count);
   /* Blocks no branch reaches go last. */
   air_foreach_block(block, f) {
      if (!_mesa_set_search(seen, block)) {
         walk(block, seen, order, &count);
      }
   }
   _mesa_set_destroy(seen, NULL);

   for (int i = count - 1; i >= 0 && !l->error; i--) {
      struct air_block *block = order[i];
      LLVMPositionBuilderAtEnd(l->b, find(l->blocks, block));
      air_foreach_instr(v, block) {
         LLVMValueRef made = instruction(l, v);
         if (!made)
            break;
         _mesa_hash_table_insert(l->values, v, made);
      }
   }
   free(order);

   /* The phis' sources, now that every value is made. */
   air_foreach_block(block, f) {
      air_foreach_instr(v, block) {
         if (v->instr.op != AIR_OP_PHI || l->error)
            continue;
         LLVMValueRef phi = find(l->values, v);
         for (unsigned i = 0; i < v->instr.num_operands; i++) {
            LLVMValueRef from = value(l, v->instr.operands[i]);
            LLVMBasicBlockRef where = find(l->blocks, v->instr.blocks[i]);
            LLVMAddIncoming(phi, &from, &where, 1);
         }
      }
   }
}

bool
air_llvm_write(struct air_module *m, void **bitcode, size_t *size,
               char **text, char **error)
{
   struct air_llvm l = {0};
   void *mem = ralloc_context(NULL);

   l.types = _mesa_pointer_hash_table_create(mem);
   l.values = _mesa_pointer_hash_table_create(mem);
   l.blocks = _mesa_pointer_hash_table_create(mem);
   l.mds = _mesa_pointer_hash_table_create(mem);
   l.lc = LLVMContextCreate();
   l.mod = LLVMModuleCreateWithNameInContext(m->name, l.lc);
   l.b = LLVMCreateBuilderInContext(l.lc);
   if (m->triple)
      LLVMSetTarget(l.mod, m->triple);
   if (m->data_layout)
      LLVMSetDataLayout(l.mod, m->data_layout);

   list_for_each_entry(struct air_global, g, &m->globals, link) {
      LLVMValueRef global = LLVMAddGlobalInAddressSpace(
         l.mod, type(&l, g->value_type), g->name, g->address_space);
      _mesa_hash_table_insert(l.values, &g->value, global);
   }
   list_for_each_entry(struct air_function, f, &m->functions, link) {
      LLVMValueRef fn = LLVMAddFunction(l.mod, f->name, type(&l, f->type));
      _mesa_hash_table_insert(l.values, &f->value, fn);
      for (unsigned i = 0; i < f->num_args; i++)
         _mesa_hash_table_insert(l.values, f->args[i], LLVMGetParam(fn, i));
      for (unsigned i = 0; i < f->attrs.count; i++)
         LLVMAddAttributeAtIndex(fn, attribute_index(f->attrs.attrs[i].at),
                                 attribute(&l, &f->attrs.attrs[i]));
      if (f->linkage == AIR_LINKAGE_INTERNAL)
         LLVMSetLinkage(fn, LLVMInternalLinkage);
      else if (f->linkage == AIR_LINKAGE_PRIVATE)
         LLVMSetLinkage(fn, LLVMPrivateLinkage);
   }
   list_for_each_entry(struct air_global, g, &m->globals, link) {
      LLVMValueRef global = find(l.values, &g->value);
      if (g->initializer)
         LLVMSetInitializer(global, value(&l, g->initializer));
      LLVMSetGlobalConstant(global, g->constant);
      if (g->linkage == AIR_LINKAGE_INTERNAL)
         LLVMSetLinkage(global, LLVMInternalLinkage);
      else if (g->linkage == AIR_LINKAGE_PRIVATE)
         LLVMSetLinkage(global, LLVMPrivateLinkage);
      if (g->unnamed_addr)
         LLVMSetUnnamedAddress(global, LLVMGlobalUnnamedAddr);
      if (g->align)
         LLVMSetAlignment(global, g->align);
   }
   list_for_each_entry(struct air_function, f, &m->functions, link) {
      if (!air_function_is_declaration(f) && !l.error) {
         LLVMValueRef fn = find(l.values, &f->value);
         function_body(&l, f, fn);
         if (!l.error) {
            spell_out_equal_floats(&l, fn);
            check_equal_elements(&l, fn);
         }
      }
   }
   list_for_each_entry(struct air_named_md, list, &m->named_md, link) {
      for (unsigned i = 0; i < list->count; i++)
         LLVMAddNamedMetadataOperand(
            l.mod, list->name, LLVMMetadataAsValue(l.lc, md(&l, list->nodes[i])));
   }

   if (text) {
      char *printed = LLVMPrintModuleToString(l.mod);
      *text = strdup(printed);
      LLVMDisposeMessage(printed);
   }

   char *complaint = NULL;
   if (!l.error && LLVMVerifyModule(l.mod, LLVMReturnStatusAction, &complaint))
      fail(&l, "LLVM does not take the module: %s", complaint);
   if (complaint)
      LLVMDisposeMessage(complaint);

   if (!l.error) {
      LLVMMemoryBufferRef buffer = LLVMWriteBitcodeToMemoryBuffer(l.mod);
      *size = LLVMGetBufferSize(buffer);
      *bitcode = malloc(*size);
      memcpy(*bitcode, LLVMGetBufferStart(buffer), *size);
      LLVMDisposeMemoryBuffer(buffer);
   }

   LLVMDisposeBuilder(l.b);
   LLVMDisposeModule(l.mod);
   LLVMContextDispose(l.lc);
   ralloc_free(mem);

   *error = l.error;
   return !l.error;
}
