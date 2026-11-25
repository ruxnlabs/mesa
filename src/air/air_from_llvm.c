/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * A test of the writer of bitcode, for development on a Mac: the module
 * that LLVM's path builds, made again in our form and written by our
 * writer, so that the two can be held against each other.
 *
 * It takes airc's arguments, so that the measure over the shader set runs
 * it in airc's place. The library it writes holds our bitcode.
 *
 * Usage: air_from_llvm [airc's options] [--llvm-bitcode FILE] FILE.spv
 *   --bitcode FILE       our bitcode
 *   --llvm-bitcode FILE  LLVM's, for the same module
 *   --emit-llvm FILE     the module as LLVM's text, as LLVM's path made it
 *   --fold-equal-floats  the bitcasts that stand for float vectors of equal
 *                        elements go back to float vectors in ours; also
 *                        when AIR_FOLD_EQUAL_FLOATS is set to 1
 *
 * This is the only file of the writer's that links LLVM.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <llvm-c/BitReader.h>
#include <llvm-c/Core.h>

#include "air_ir.h"
#include "air_spirv.h"
#include "nir_to_air.h"

#include "util/hash_table.h"
#include "util/ralloc.h"

/*
 * LLVM's module in our form.
 */

struct from {
   struct air_module *m;
   struct air_builder b;
   struct hash_table *types;  /* LLVMTypeRef -> struct air_type * */
   struct hash_table *values; /* LLVMValueRef -> struct air_value * */
   struct hash_table *blocks; /* LLVMBasicBlockRef -> struct air_block * */
   struct hash_table *mds;    /* LLVMValueRef of metadata -> struct air_md * */
   /* Operands that were made later than the instruction that uses them. */
   struct fixup {
      struct air_value *instr;
      unsigned index;
      LLVMValueRef value;
   } *fixups;
   unsigned num_fixups, max_fixups;
   char *error;
};

static void PRINTFLIKE(2, 3)
fail(struct from *f, const char *format, ...)
{
   if (f->error)
      return;
   va_list args;
   va_start(args, format);
   if (vasprintf(&f->error, format, args) < 0)
      f->error = NULL;
   va_end(args);
}

static struct air_type *
type_of(struct from *f, LLVMTypeRef t)
{
   struct hash_entry *entry = _mesa_hash_table_search(f->types, t);
   if (entry)
      return entry->data;

   struct air_type *type = NULL;
   struct air_type *members[64];
   switch (LLVMGetTypeKind(t)) {
   case LLVMVoidTypeKind:
      type = air_type_void(f->m);
      break;
   case LLVMHalfTypeKind:
      type = air_type_half(f->m);
      break;
   case LLVMFloatTypeKind:
      type = air_type_float(f->m);
      break;
   case LLVMDoubleTypeKind:
      type = air_type_double(f->m);
      break;
   case LLVMIntegerTypeKind:
      type = air_type_int(f->m, LLVMGetIntTypeWidth(t));
      break;
   case LLVMPointerTypeKind:
      type = air_type_pointer(f->m, LLVMGetPointerAddressSpace(t));
      break;
   case LLVMVectorTypeKind:
      type = air_type_vector(f->m, type_of(f, LLVMGetElementType(t)),
                             LLVMGetVectorSize(t));
      break;
   case LLVMArrayTypeKind:
      type = air_type_array(f->m, type_of(f, LLVMGetElementType(t)),
                            LLVMGetArrayLength2(t));
      break;
   case LLVMStructTypeKind: {
      unsigned count = LLVMCountStructElementTypes(t);
      if (count > ARRAY_SIZE(members) || LLVMGetStructName(t)) {
         fail(f, "a struct of %u members or with a name", count);
         return air_type_void(f->m);
      }
      for (unsigned i = 0; i < count; i++)
         members[i] = type_of(f, LLVMStructGetTypeAtIndex(t, i));
      type = air_type_struct(f->m, members, count, LLVMIsPackedStruct(t));
      break;
   }
   case LLVMFunctionTypeKind: {
      unsigned count = LLVMCountParamTypes(t);
      LLVMTypeRef params[256];
      if (count > ARRAY_SIZE(params)) {
         fail(f, "a function of %u parameters", count);
         return air_type_void(f->m);
      }
      LLVMGetParamTypes(t, params);
      struct air_type **converted = ralloc_array(NULL, struct air_type *,
                                                 MAX2(count, 1));
      for (unsigned i = 0; i < count; i++)
         converted[i] = type_of(f, params[i]);
      type = air_type_function(f->m, type_of(f, LLVMGetReturnType(t)),
                               converted, count, LLVMIsFunctionVarArg(t));
      ralloc_free(converted);
      break;
   }
   default:
      fail(f, "a type of kind %u", LLVMGetTypeKind(t));
      return air_type_void(f->m);
   }
   _mesa_hash_table_insert(f->types, t, type);
   return type;
}

static enum air_op
cast_op(LLVMOpcode opcode)
{
   switch (opcode) {
   case LLVMTrunc:
      return AIR_OP_TRUNC;
   case LLVMZExt:
      return AIR_OP_ZEXT;
   case LLVMSExt:
      return AIR_OP_SEXT;
   case LLVMFPToUI:
      return AIR_OP_FPTOUI;
   case LLVMFPToSI:
      return AIR_OP_FPTOSI;
   case LLVMUIToFP:
      return AIR_OP_UITOFP;
   case LLVMSIToFP:
      return AIR_OP_SITOFP;
   case LLVMFPTrunc:
      return AIR_OP_FPTRUNC;
   case LLVMFPExt:
      return AIR_OP_FPEXT;
   case LLVMPtrToInt:
      return AIR_OP_PTRTOINT;
   case LLVMIntToPtr:
      return AIR_OP_INTTOPTR;
   case LLVMBitCast:
      return AIR_OP_BITCAST;
   case LLVMAddrSpaceCast:
      return AIR_OP_ADDRSPACECAST;
   default:
      return AIR_OP_UNREACHABLE;
   }
}

static struct air_value *constant_of(struct from *f, LLVMValueRef v);

/* With --fold-equal-floats: nir_to_air.c writes a float vector of equal
 * elements as a bitcast from integers, because LLVM 23 writes the constant
 * in a form Metal misreads. Ours writes every vector element by element, so
 * here the bitcast goes back to the float vector it stands for, which then
 * reaches Metal as our DATA record. */
static bool fold_equal_floats;

static struct air_value *
folded_bitcast(struct from *f, LLVMValueRef from, struct air_type *type)
{
   if (!fold_equal_floats || type->kind != AIR_TYPE_VECTOR || !air_type_is_float(type->element) ||
       !(LLVMIsAConstantDataVector(from) || LLVMIsAConstantVector(from)))
      return NULL;

   /* The integers' bits, from the first element's lowest on. */
   LLVMTypeRef from_type = LLVMTypeOf(from);
   unsigned count = LLVMGetVectorSize(from_type);
   unsigned width = LLVMGetIntTypeWidth(LLVMGetElementType(from_type));
   unsigned element_bits = air_type_bit_size(type->element);
   uint8_t bits[64] = {0};
   if (count * width > sizeof(bits) * 8 || type->n * element_bits != count * width)
      return NULL;
   for (unsigned i = 0; i < count; i++) {
      LLVMValueRef e = LLVMGetAggregateElement(from, i);
      if (!LLVMIsAConstantInt(e))
         return NULL;
      uint64_t value = LLVMConstIntGetZExtValue(e);
      for (unsigned j = 0; j < width; j++) {
         if ((value >> j) & 1) {
            unsigned at = i * width + j;
            bits[at / 8] |= 1u << (at % 8);
         }
      }
   }
   struct air_value *elements[16];
   for (unsigned i = 0; i < type->n; i++) {
      uint64_t value = 0;
      for (unsigned j = 0; j < element_bits; j++) {
         unsigned at = i * element_bits + j;
         if (bits[at / 8] & (1u << (at % 8)))
            value |= 1ull << j;
      }
      elements[i] = air_const_float_bits(type->element, value);
   }
   return air_const_vector(elements, type->n);
}


static struct air_value *
elements_of(struct from *f, LLVMValueRef v, struct air_type *type,
            unsigned count, bool vector)
{
   struct air_value **elements =
      ralloc_array(f->m, struct air_value *, MAX2(count, 1));
   for (unsigned i = 0; i < count; i++)
      elements[i] = constant_of(f, LLVMGetAggregateElement(v, i));
   return vector ? air_const_vector(elements, count)
                 : air_const_aggregate(type, elements, count);
}

static struct air_value *
constant_of(struct from *f, LLVMValueRef v)
{
   struct air_type *type = type_of(f, LLVMTypeOf(v));
   bool vector = type->kind == AIR_TYPE_VECTOR;

   if (LLVMIsAFunction(v) || LLVMIsAGlobalVariable(v)) {
      struct hash_entry *entry = _mesa_hash_table_search(f->values, v);
      if (!entry) {
         fail(f, "a global that is not in the module");
         return air_const_undef(type);
      }
      return entry->data;
   }
   if (LLVMIsPoison(v))
      return air_const_poison(type);
   if (LLVMIsUndef(v))
      return air_const_undef(type);
   if (LLVMIsAConstantAggregateZero(v) || LLVMIsAConstantPointerNull(v))
      return air_const_null(type);

   /* A vector of equal elements that LLVM keeps as one: element by
    * element in ours. */
   if (vector && (LLVMIsAConstantInt(v) || LLVMIsAConstantFP(v)))
      return elements_of(f, v, type, type->n, true);
   if (LLVMIsAConstantInt(v))
      return air_const_int(type, LLVMConstIntGetZExtValue(v));
   if (LLVMIsAConstantFP(v)) {
      LLVMBool loses;
      return air_const_float(type, LLVMConstRealGetDouble(v, &loses));
   }
   if (LLVMIsAConstantDataVector(v) || LLVMIsAConstantVector(v))
      return elements_of(f, v, type, type->n, true);
   if (LLVMIsAConstantDataArray(v) || LLVMIsAConstantArray(v) ||
       LLVMIsAConstantStruct(v))
      return elements_of(f, v, type,
                         type->kind == AIR_TYPE_STRUCT ? type->n
                                                       : type->n,
                         false);
   if (LLVMIsAConstantExpr(v)) {
      enum air_op op = cast_op(LLVMGetConstOpcode(v));
      struct air_value *folded =
         op == AIR_OP_BITCAST ? folded_bitcast(f, LLVMGetOperand(v, 0), type)
                              : NULL;
      if (folded)
         return folded;
      if (op != AIR_OP_UNREACHABLE)
         return air_const_cast(op, constant_of(f, LLVMGetOperand(v, 0)), type);
      fail(f, "a constant expression of opcode %u", LLVMGetConstOpcode(v));
      return air_const_undef(type);
   }
   fail(f, "a constant of value kind %u", LLVMGetValueKind(v));
   return air_const_undef(type);
}

/* An operand: what it is in ours, or for an instruction made later, a
 * stand-in of its type that is replaced at the end. */
static struct air_value *
operand_of(struct from *f, LLVMValueRef v)
{
   struct hash_entry *entry = _mesa_hash_table_search(f->values, v);
   if (entry)
      return entry->data;
   if (LLVMIsAInstruction(v))
      return air_const_undef(type_of(f, LLVMTypeOf(v)));
   if (LLVMIsAArgument(v)) {
      fail(f, "an argument of another function");
      return air_const_undef(type_of(f, LLVMTypeOf(v)));
   }
   return constant_of(f, v);
}

static void
note_fixups(struct from *f, struct air_value *instr, LLVMValueRef from,
            unsigned first, unsigned count)
{
   for (unsigned i = 0; i < count; i++) {
      LLVMValueRef op = LLVMGetOperand(from, first + i);
      if (!LLVMIsAInstruction(op) || _mesa_hash_table_search(f->values, op))
         continue;
      if (f->num_fixups == f->max_fixups) {
         f->max_fixups = MAX2(64, f->max_fixups * 2);
         f->fixups = reralloc(f->m, f->fixups, struct fixup, f->max_fixups);
      }
      f->fixups[f->num_fixups++] = (struct fixup){instr, i, op};
   }
}

static uint32_t
fast_math_of(LLVMValueRef v)
{
   if (!LLVMCanValueUseFastMathFlags(v))
      return 0;
   LLVMFastMathFlags flags = LLVMGetFastMathFlags(v);
   uint32_t out = 0;
   if (flags & LLVMFastMathAllowReassoc)
      out |= AIR_FAST_REASSOC;
   if (flags & LLVMFastMathNoNaNs)
      out |= AIR_FAST_NNAN;
   if (flags & LLVMFastMathNoInfs)
      out |= AIR_FAST_NINF;
   if (flags & LLVMFastMathNoSignedZeros)
      out |= AIR_FAST_NSZ;
   if (flags & LLVMFastMathAllowReciprocal)
      out |= AIR_FAST_ARCP;
   if (flags & LLVMFastMathAllowContract)
      out |= AIR_FAST_CONTRACT;
   if (flags & LLVMFastMathApproxFunc)
      out |= AIR_FAST_AFN;
   return out;
}

static struct air_block *
block_of(struct from *f, LLVMBasicBlockRef bb)
{
   return _mesa_hash_table_search(f->blocks, bb)->data;
}

static struct air_value *
instr_of(struct from *f, LLVMValueRef in)
{
   struct air_builder *b = &f->b;
   LLVMOpcode opcode = LLVMGetInstructionOpcode(in);
   struct air_type *type = type_of(f, LLVMTypeOf(in));
   struct air_value *ops[32];
   unsigned n = LLVMGetNumOperands(in);
   struct air_value *v = NULL;

   struct air_value *folded =
      opcode == LLVMBitCast ? folded_bitcast(f, LLVMGetOperand(in, 0), type)
                            : NULL;
   if (folded)
      return folded;

   if (opcode != LLVMPHI && opcode != LLVMCondBr && opcode != LLVMUncondBr) {
      if (n > ARRAY_SIZE(ops)) {
         fail(f, "an instruction of %u operands", n);
         return NULL;
      }
      for (unsigned i = 0; i < n; i++)
         ops[i] = operand_of(f, LLVMGetOperand(in, i));
   }

   if (LLVMHasMetadata(in)) {
      size_t count;
      LLVMValueMetadataEntry *entries =
         LLVMInstructionGetAllMetadataOtherThanDebugLoc(in, &count);
      LLVMDisposeValueMetadataEntries(entries);
      if (count)
         fail(f, "an instruction with metadata");
   }

   switch (opcode) {
   case LLVMAdd:
   case LLVMSub:
   case LLVMMul:
   case LLVMUDiv:
   case LLVMSDiv:
   case LLVMURem:
   case LLVMSRem:
   case LLVMShl:
   case LLVMLShr:
   case LLVMAShr:
   case LLVMAnd:
   case LLVMOr:
   case LLVMXor:
   case LLVMFAdd:
   case LLVMFSub:
   case LLVMFMul:
   case LLVMFDiv:
   case LLVMFRem: {
      static const struct {
         LLVMOpcode opcode;
         enum air_op op;
      } binops[] = {
         {LLVMAdd, AIR_OP_ADD},   {LLVMSub, AIR_OP_SUB},   {LLVMMul, AIR_OP_MUL},
         {LLVMUDiv, AIR_OP_UDIV}, {LLVMSDiv, AIR_OP_SDIV}, {LLVMURem, AIR_OP_UREM},
         {LLVMSRem, AIR_OP_SREM}, {LLVMShl, AIR_OP_SHL},   {LLVMLShr, AIR_OP_LSHR},
         {LLVMAShr, AIR_OP_ASHR}, {LLVMAnd, AIR_OP_AND},   {LLVMOr, AIR_OP_OR},
         {LLVMXor, AIR_OP_XOR},   {LLVMFAdd, AIR_OP_FADD}, {LLVMFSub, AIR_OP_FSUB},
         {LLVMFMul, AIR_OP_FMUL}, {LLVMFDiv, AIR_OP_FDIV}, {LLVMFRem, AIR_OP_FREM},
      };
      enum air_op op = AIR_OP_ADD;
      for (unsigned i = 0; i < ARRAY_SIZE(binops); i++) {
         if (binops[i].opcode == opcode)
            op = binops[i].op;
      }
      if (op <= AIR_OP_XOR &&
          ((op <= AIR_OP_MUL || op == AIR_OP_SHL) &&
           (LLVMGetNSW(in) || LLVMGetNUW(in))))
         fail(f, "an integer operation with nsw or nuw");
      v = air_build_binop(b, op, ops[0], ops[1]);
      break;
   }
   case LLVMFNeg:
      v = air_build_fneg(b, ops[0]);
      break;
   case LLVMTrunc:
   case LLVMZExt:
   case LLVMSExt:
   case LLVMFPToUI:
   case LLVMFPToSI:
   case LLVMUIToFP:
   case LLVMSIToFP:
   case LLVMFPTrunc:
   case LLVMFPExt:
   case LLVMPtrToInt:
   case LLVMIntToPtr:
   case LLVMBitCast:
   case LLVMAddrSpaceCast:
      v = air_build_cast(b, cast_op(opcode), ops[0], type);
      break;
   case LLVMICmp:
      v = air_build_icmp(b, (enum air_predicate)LLVMGetICmpPredicate(in),
                         ops[0], ops[1]);
      break;
   case LLVMFCmp:
      v = air_build_fcmp(b, (enum air_predicate)LLVMGetFCmpPredicate(in),
                         ops[0], ops[1]);
      break;
   case LLVMSelect:
      v = air_build_select(b, ops[0], ops[1], ops[2]);
      break;
   case LLVMExtractElement:
      v = air_build_extract_element(b, ops[0], ops[1]);
      break;
   case LLVMInsertElement:
      v = air_build_insert_element(b, ops[0], ops[1], ops[2]);
      break;
   case LLVMShuffleVector: {
      unsigned count = LLVMGetNumMaskElements(in);
      struct air_type *i32 = air_type_int(f->m, 32);
      struct air_value *mask[32];
      for (unsigned i = 0; i < count; i++) {
         int element = LLVMGetMaskValue(in, i);
         mask[i] = element == LLVMGetUndefMaskElem()
                      ? air_const_poison(i32)
                      : air_const_int(i32, element);
      }
      v = air_build_shuffle_vector(b, ops[0], ops[1],
                                   air_const_vector(mask, count));
      n = 2;
      break;
   }
   case LLVMExtractValue:
   case LLVMInsertValue: {
      if (LLVMGetNumIndices(in) != 1) {
         fail(f, "an extractvalue or insertvalue of %u indices",
              LLVMGetNumIndices(in));
         return NULL;
      }
      unsigned index = LLVMGetIndices(in)[0];
      v = opcode == LLVMExtractValue
             ? air_build_extract_value(b, ops[0], index)
             : air_build_insert_value(b, ops[0], ops[1], index);
      break;
   }
   case LLVMLoad:
      v = air_build_load(b, type, ops[0], LLVMGetAlignment(in));
      if (LLVMGetVolatile(in))
         fail(f, "a volatile load");
      break;
   case LLVMStore:
      v = air_build_store(b, ops[0], ops[1], LLVMGetAlignment(in));
      if (LLVMGetVolatile(in))
         fail(f, "a volatile store");
      break;
   case LLVMGetElementPtr:
      v = air_build_gep(b, type_of(f, LLVMGetGEPSourceElementType(in)), ops[0],
                        &ops[1], n - 1);
      v->instr.inbounds = LLVMIsInBounds(in);
      if (LLVMGEPGetNoWrapFlags(in) & ~LLVMGEPFlagInBounds)
         fail(f, "a GEP with nusw or nuw");
      break;
   case LLVMCall: {
      LLVMValueRef callee = LLVMGetCalledValue(in);
      if (!LLVMIsAFunction(callee)) {
         fail(f, "a call of no function");
         return NULL;
      }
      struct air_function *function =
         ((struct air_value *)_mesa_hash_table_search(f->values, callee)->data)
            ->function;
      unsigned args = LLVMGetNumArgOperands(in);
      v = air_build_call(b, type_of(f, LLVMGetCalledFunctionType(in)), function,
                         ops, args);
      if (LLVMIsTailCall(in))
         fail(f, "a tail call");
      for (int index = -1; index <= (int)args; index++) {
         if (LLVMGetCallSiteAttributeCount(in, (LLVMAttributeIndex)index))
            fail(f, "a call with attributes");
      }
      /* The callee is the last operand in LLVM's order, the first in ours. */
      note_fixups(f, v, in, 0, args);
      for (unsigned i = 0; i < f->num_fixups; i++) {
         if (f->fixups[i].instr == v)
            f->fixups[i].index++;
      }
      n = 0;
      break;
   }
   case LLVMPHI:
      v = air_build_phi(b, type);
      break;
   case LLVMUncondBr:
      v = air_build_br(b, block_of(f, LLVMGetSuccessor(in, 0)));
      break;
   case LLVMCondBr:
      v = air_build_cond_br(b, operand_of(f, LLVMGetCondition(in)),
                            block_of(f, LLVMGetSuccessor(in, 0)),
                            block_of(f, LLVMGetSuccessor(in, 1)));
      if (LLVMIsAInstruction(LLVMGetCondition(in)) &&
          !_mesa_hash_table_search(f->values, LLVMGetCondition(in))) {
         if (f->num_fixups == f->max_fixups) {
            f->max_fixups = MAX2(64, f->max_fixups * 2);
            f->fixups = reralloc(f->m, f->fixups, struct fixup, f->max_fixups);
         }
         f->fixups[f->num_fixups++] =
            (struct fixup){v, 0, LLVMGetCondition(in)};
      }
      n = 0;
      break;
   case LLVMRet:
      v = air_build_ret(b, n ? ops[0] : NULL);
      break;
   case LLVMUnreachable:
      v = air_build_unreachable(b);
      break;
   default:
      fail(f, "the opcode %u", opcode);
      return NULL;
   }

   v->instr.fast_math = fast_math_of(in);
   note_fixups(f, v, in, 0, n);
   return v;
}

static struct air_md *
md_of(struct from *f, LLVMValueRef v)
{
   if (!v)
      return NULL;
   struct hash_entry *entry = _mesa_hash_table_search(f->mds, v);
   if (entry)
      return entry->data;

   struct air_md *md;
   if (LLVMIsAMDString(v)) {
      unsigned length;
      const char *text = LLVMGetMDString(v, &length);
      md = air_md_string(f->m, text, length);
   } else if (LLVMIsAMDNode(v)) {
      unsigned count = LLVMGetMDNodeNumOperands(v);
      LLVMValueRef *operands = calloc(MAX2(count, 1), sizeof(operands[0]));
      struct air_md **converted =
         ralloc_array(f->m, struct air_md *, MAX2(count, 1));
      LLVMGetMDNodeOperands(v, operands);
      for (unsigned i = 0; i < count; i++)
         converted[i] = md_of(f, operands[i]);
      md = air_md_node(f->m, converted, count);
      free(operands);
   } else {
      /* A value as metadata: LLVM's C interface hands over the value. */
      md = air_md_value(f->m, operand_of(f, v));
   }
   _mesa_hash_table_insert(f->mds, v, md);
   return md;
}

static struct air_module *
module_from_llvm(LLVMModuleRef mod, char **error)
{
   struct from f = {0};
   size_t length;
   const char *name = LLVMGetSourceFileName(mod, &length);
   f.m = air_module_create(name);
   f.b.module = f.m;
   f.types = _mesa_hash_table_create(f.m, _mesa_hash_pointer,
                                     _mesa_key_pointer_equal);
   f.values = _mesa_hash_table_create(f.m, _mesa_hash_pointer,
                                      _mesa_key_pointer_equal);
   f.blocks = _mesa_hash_table_create(f.m, _mesa_hash_pointer,
                                      _mesa_key_pointer_equal);
   f.mds = _mesa_hash_table_create(f.m, _mesa_hash_pointer,
                                   _mesa_key_pointer_equal);
   air_module_set_triple(f.m, LLVMGetTarget(mod));
   air_module_set_data_layout(f.m, LLVMGetDataLayoutStr(mod));

   if (LLVMGetFirstGlobal(mod))
      fail(&f, "a global variable");

   /* The functions and their attributes. */
   for (LLVMValueRef fn = LLVMGetFirstFunction(mod); fn;
        fn = LLVMGetNextFunction(fn)) {
      struct air_function *function =
         air_add_function(f.m, LLVMGetValueName2(fn, &length),
                          type_of(&f, LLVMGlobalGetValueType(fn)));
      _mesa_hash_table_insert(f.values, fn, &function->value);
      if (LLVMGetLinkage(fn) != LLVMExternalLinkage)
         fail(&f, "a function of linkage %u", LLVMGetLinkage(fn));

      for (int index = -1; index <= (int)function->num_args; index++) {
         LLVMAttributeIndex at = (LLVMAttributeIndex)index;
         unsigned count = LLVMGetAttributeCountAtIndex(fn, at);
         if (!count)
            continue;
         LLVMAttributeRef attrs[32];
         if (count > ARRAY_SIZE(attrs)) {
            fail(&f, "%u attributes", count);
            break;
         }
         LLVMGetAttributesAtIndex(fn, at, attrs);
         for (unsigned i = 0; i < count; i++) {
            struct air_attr attr = {.at = at};
            if (LLVMIsTypeAttribute(attrs[i]) &&
                LLVMGetEnumAttributeKind(attrs[i]) ==
                   LLVMGetEnumAttributeKindForName("byval", 5)) {
               attr.kind = AIR_ATTR_BYVAL;
               attr.type = type_of(&f, LLVMGetTypeAttributeValue(attrs[i]));
            } else {
               fail(&f, "an attribute that is not byval");
               continue;
            }
            air_function_add_attr(function, &attr);
         }
      }
   }

   for (LLVMValueRef fn = LLVMGetFirstFunction(mod); fn && !f.error;
        fn = LLVMGetNextFunction(fn)) {
      struct air_function *function =
         ((struct air_value *)_mesa_hash_table_search(f.values, fn)->data)
            ->function;
      for (unsigned i = 0; i < function->num_args; i++)
         _mesa_hash_table_insert(f.values, LLVMGetParam(fn, i),
                                 function->args[i]);
      for (LLVMBasicBlockRef bb = LLVMGetFirstBasicBlock(fn); bb;
           bb = LLVMGetNextBasicBlock(bb))
         _mesa_hash_table_insert(f.blocks, bb, air_append_block(function));

      f.num_fixups = 0;
      for (LLVMBasicBlockRef bb = LLVMGetFirstBasicBlock(fn); bb && !f.error;
           bb = LLVMGetNextBasicBlock(bb)) {
         air_position_at_end(&f.b, block_of(&f, bb));
         for (LLVMValueRef in = LLVMGetFirstInstruction(bb); in && !f.error;
              in = LLVMGetNextInstruction(in)) {
            struct air_value *v = instr_of(&f, in);
            if (v)
               _mesa_hash_table_insert(f.values, in, v);
         }
      }
      for (unsigned i = 0; i < f.num_fixups; i++) {
         struct hash_entry *entry =
            _mesa_hash_table_search(f.values, f.fixups[i].value);
         air_set_operand(f.fixups[i].instr, f.fixups[i].index, entry->data);
      }
      /* The phis, now that every value is there. */
      for (LLVMBasicBlockRef bb = LLVMGetFirstBasicBlock(fn); bb;
           bb = LLVMGetNextBasicBlock(bb)) {
         for (LLVMValueRef in = LLVMGetFirstInstruction(bb); in;
              in = LLVMGetNextInstruction(in)) {
            if (!LLVMIsAPHINode(in))
               continue;
            struct air_value *phi =
               _mesa_hash_table_search(f.values, in)->data;
            for (unsigned i = 0; i < LLVMCountIncoming(in); i++)
               air_phi_add_incoming(phi, operand_of(&f, LLVMGetIncomingValue(in, i)),
                                    block_of(&f, LLVMGetIncomingBlock(in, i)));
         }
      }
   }

   /* The named metadata, in the module's order. */
   for (LLVMNamedMDNodeRef named = LLVMGetFirstNamedMetadata(mod);
        named && !f.error; named = LLVMGetNextNamedMetadata(named)) {
      const char *md_name = LLVMGetNamedMetadataName(named, &length);
      char *copy = strndup(md_name, length);
      unsigned count = LLVMGetNamedMetadataNumOperands(mod, copy);
      LLVMValueRef *nodes = calloc(MAX2(count, 1), sizeof(nodes[0]));
      LLVMGetNamedMetadataOperands(mod, copy, nodes);
      for (unsigned i = 0; i < count; i++)
         air_named_md_add(f.m, copy, md_of(&f, nodes[i]));
      free(nodes);
      free(copy);
   }

   *error = f.error;
   if (f.error) {
      air_module_destroy(f.m);
      return NULL;
   }
   return f.m;
}

/*
 * The command line, airc's.
 */

static int
write_file(const char *path, const void *data, size_t size)
{
   FILE *file = !strcmp(path, "-") ? stdout : fopen(path, "wb");
   if (!file) {
      fprintf(stderr, "air_from_llvm: can't write %s\n", path);
      return 1;
   }
   fwrite(data, 1, size, file);
   if (file != stdout)
      fclose(file);
   return 0;
}

int
main(int argc, char **argv)
{
   const char *file = NULL, *out = NULL, *reflect = NULL, *text_file = NULL;
   const char *bitcode_file = NULL, *llvm_file = NULL, *stage_name = NULL;
   const char *entry = "main";
   struct air_options options = {0};
   struct air_slot slots[AIR_MAX_BINDINGS];

   options.slots = slots;
   for (int i = 1; i < argc; i++) {
      const char *a = argv[i];
      bool more = i + 1 < argc;
      if (!strcmp(a, "-o") && more) {
         out = argv[++i];
      } else if (!strcmp(a, "--reflect") && more) {
         reflect = argv[++i];
      } else if (!strcmp(a, "--emit-llvm") && more) {
         text_file = argv[++i];
      } else if (!strcmp(a, "--bitcode") && more) {
         bitcode_file = argv[++i];
      } else if (!strcmp(a, "--llvm-bitcode") && more) {
         llvm_file = argv[++i];
      } else if (!strcmp(a, "--stage") && more) {
         stage_name = argv[++i];
      } else if (!strcmp(a, "--entry") && more) {
         entry = argv[++i];
      } else if (!strcmp(a, "--name") && more) {
         options.function = argv[++i];
      } else if (!strcmp(a, "--first-buffer") && more) {
         options.first_buffer_slot = atoi(argv[++i]);
      } else if (!strcmp(a, "--slot") && i + 4 < argc &&
                 options.num_slots < AIR_MAX_BINDINGS) {
         struct air_slot *slot = &slots[options.num_slots++];
         const char *kind = argv[++i];
         slot->kind = !strcmp(kind, "texture")   ? AIR_BINDING_TEXTURE
                      : !strcmp(kind, "sampler") ? AIR_BINDING_SAMPLER
                                                 : AIR_BINDING_BUFFER;
         slot->set = atoi(argv[++i]);
         slot->binding = atoi(argv[++i]);
         slot->slot = atoi(argv[++i]);
      } else if (!strcmp(a, "--flip-y")) {
         options.flip_y = true;
      } else if (!strcmp(a, "--fold-equal-floats")) {
         fold_equal_floats = true;
      } else if (a[0] == '-' && a[1]) {
         fprintf(stderr, "air_from_llvm: unknown option %s\n", a);
         return 1;
      } else {
         file = a;
      }
   }
   const char *fold = getenv("AIR_FOLD_EQUAL_FLOATS");
   if (fold && !strcmp(fold, "1"))
      fold_equal_floats = true;
   if (!file) {
      fprintf(stderr, "Usage: air_from_llvm [airc's options] "
                      "[--llvm-bitcode FILE] FILE.spv\n");
      return 1;
   }

   size_t word_count;
   uint32_t *words = air_read_spirv(file, &word_count);
   if (!words)
      return 2;
   mesa_shader_stage stage = air_stage_from_name(stage_name ? stage_name : file);
   if (stage == MESA_SHADER_NONE) {
      fprintf(stderr, "air_from_llvm: no stage in the name %s\n", file);
      return 2;
   }
   const struct spirv_to_nir_options spirv_options = {
      .environment = NIR_SPIRV_VULKAN,
      .ubo_addr_format = AIR_UBO_ADDR_FORMAT,
      .ssbo_addr_format = AIR_SSBO_ADDR_FORMAT,
      .phys_ssbo_addr_format = nir_address_format_64bit_global,
      .shared_addr_format = nir_address_format_32bit_offset,
   };
   glsl_type_singleton_init_or_ref();
   nir_shader *nir = air_spirv_to_nir(words, word_count, stage, entry,
                                      &spirv_options, &air_nir_options);
   if (!nir) {
      fprintf(stderr, "air_from_llvm: %s: no NIR from the SPIR-V\n", file);
      return 3;
   }

   struct air_shader_info info;
   char *error = NULL, *text = NULL;
   void *bitcode = NULL;
   size_t bitcode_size = 0;
   int status = 0;

   bool ok = air_lower_nir(nir, &options, &info, &error);
   if (ok)
      ok = nir_to_air(nir, &options, &info, &bitcode, &bitcode_size,
                      text_file ? &text : NULL, &error);
   if (text_file && text)
      status |= write_file(text_file, text, strlen(text));
   if (!ok) {
      fprintf(stderr, "air_from_llvm: %s: not there yet: %s\n", file,
              error ? error : "?");
      return 4;
   }
   if (llvm_file)
      status |= write_file(llvm_file, bitcode, bitcode_size);

   /* LLVM reads back what it wrote, and the module goes over to ours. */
   LLVMContextRef context = LLVMContextCreate();
   LLVMMemoryBufferRef buffer = LLVMCreateMemoryBufferWithMemoryRangeCopy(
      bitcode, bitcode_size, "bitcode");
   LLVMModuleRef mod;
   if (LLVMParseBitcodeInContext2(context, buffer, &mod)) {
      fprintf(stderr, "air_from_llvm: %s: LLVM does not read its own "
                      "bitcode\n", file);
      return 5;
   }
   LLVMDisposeMemoryBuffer(buffer);

   struct air_module *ours = module_from_llvm(mod, &error);
   if (!ours) {
      fprintf(stderr, "air_from_llvm: %s: not in our form: %s\n", file, error);
      return 6;
   }
   void *own;
   size_t own_size;
   if (!air_write_bitcode(ours, &own, &own_size, &error)) {
      fprintf(stderr, "air_from_llvm: %s: not written: %s\n", file, error);
      return 7;
   }
   if (bitcode_file)
      status |= write_file(bitcode_file, own, own_size);
   if (out) {
      size_t size;
      void *library = air_metallib(&options, &info, own, own_size, &size);
      status |= write_file(out, library, size);
      free(library);
   }
   if (reflect) {
      char *json = air_shader_info_json(&info);
      status |= write_file(reflect, json, strlen(json));
      free(json);
   }

   free(own);
   air_module_destroy(ours);
   LLVMDisposeModule(mod);
   LLVMContextDispose(context);
   free(bitcode);
   free(text);
   ralloc_free(nir);
   glsl_type_singleton_decref();
   return status;
}
