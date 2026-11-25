/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */

/*
 * NIR to the LLVM form a Metal library holds, "AIR".
 *
 * The form was read off what Apple's public compiler prints for shaders of
 * ours (xcrun metal -S -emit-llvm): a module with one function whose
 * arguments and result are plain vectors and pointers, calls to functions
 * named air.something that the module only declares, and metadata beside the
 * function that says what each argument and each part of the result is.
 * Nothing here comes from a tool or a library of Apple's.
 *
 * Values. An SSA value of NIR has no type beyond its width. Here each one
 * is kept in the LLVM type it was made with, an integer, a float or a
 * vector of either, and is cast where an instruction wants the other.
 * A bool is an i1.
 */

#include "air_private.h"

#include <llvm-c/Analysis.h>
#include <llvm-c/BitWriter.h>
#include <llvm-c/Core.h>

#include "util/u_string.h"

/* The data layout the public compiler writes for every module. */
#define AIR_DATA_LAYOUT                                                        \
   "e-p:64:64:64-i1:8:8-i8:8:8-i16:16:16-i32:32:32-i64:64:64-f32:32:32-"       \
   "f64:64:64-v16:16:16-v24:32:32-v32:32:32-v48:64:64-v64:64:64-"              \
   "v96:128:128-v128:128:128-v192:256:256-v256:256:256-v512:512:512-"          \
   "v1024:1024:1024-n8:16:32"

/* Address spaces of the dialect's pointers. */
#define AIR_AS_DEVICE   1 /* textures, and buffers a shader may write */
#define AIR_AS_CONSTANT 2 /* samplers and constant buffers */

/* What the public compiler's module flags say a function may have. */
#define AIR_MAX_BUFFERS            31
#define AIR_MAX_TEXTURES           128
#define AIR_MAX_READ_WRITE_TEXTURES 8
#define AIR_MAX_SAMPLERS           16

#define MAX_ARGS    (AIR_IO_SLOTS + AIR_MAX_BINDINGS + 16)
#define MAX_RESULTS 48

struct air_result {
   /* VARYING_SLOT_* or FRAG_RESULT_*. */
   unsigned location;
   LLVMTypeRef type;
   LLVMValueRef value;
   LLVMMetadataRef md;
};

struct air_ctx {
   nir_shader *nir;
   const struct air_options *options;
   const struct air_shader_info *info;

   LLVMContextRef lc;
   LLVMModuleRef mod;
   LLVMBuilderRef b;
   LLVMValueRef fn;

   LLVMTypeRef i1, i8, i16, i32, i64, f16, f32;

   LLVMValueRef *defs;

   /* The function's arguments, in order. */
   LLVMTypeRef arg_types[MAX_ARGS];
   LLVMMetadataRef arg_md[MAX_ARGS];
   unsigned num_args;

   /* Which argument a stage input, a system value or a binding is. */
   int input_arg[AIR_IO_SLOTS];
   struct air_io_slot inputs[AIR_IO_SLOTS];
   int sysval_arg[SYSTEM_VALUE_MAX];
   int binding_arg[AIR_MAX_BINDINGS];

   struct air_io_slot outputs[AIR_IO_SLOTS];
   struct air_result results[MAX_RESULTS];
   unsigned num_results;

   char *error;
};

static void
fail(struct air_ctx *ctx, const char *format, ...)
{
   if (ctx->error)
      return;
   va_list args;
   va_start(args, format);
   if (vasprintf(&ctx->error, format, args) < 0)
      ctx->error = NULL;
   va_end(args);
}

/*
 * Metadata.
 */

static LLVMMetadataRef
md_string(struct air_ctx *ctx, const char *text)
{
   return LLVMMDStringInContext2(ctx->lc, text, strlen(text));
}

static LLVMMetadataRef
md_i32(struct air_ctx *ctx, uint32_t value)
{
   return LLVMValueAsMetadata(LLVMConstInt(ctx->i32, value, false));
}

static LLVMMetadataRef
md_node(struct air_ctx *ctx, LLVMMetadataRef *operands, unsigned count)
{
   return LLVMMDNodeInContext2(ctx->lc, operands, count);
}

static void
md_named(struct air_ctx *ctx, const char *name, LLVMMetadataRef node)
{
   LLVMAddNamedMetadataOperand(ctx->mod, name,
                               LLVMMetadataAsValue(ctx->lc, node));
}

/* A list of metadata operands that grows. */
struct md_list {
   LLVMMetadataRef operands[40];
   unsigned count;
};

static void
md_add(struct md_list *list, LLVMMetadataRef operand)
{
   assert(list->count < ARRAY_SIZE(list->operands));
   list->operands[list->count++] = operand;
}

static void
md_add_string(struct air_ctx *ctx, struct md_list *list, const char *text)
{
   md_add(list, md_string(ctx, text));
}

static void
md_add_i32(struct air_ctx *ctx, struct md_list *list, uint32_t value)
{
   md_add(list, md_i32(ctx, value));
}

static void
md_add_type_and_name(struct air_ctx *ctx, struct md_list *list,
                     const char *type, const char *name)
{
   md_add_string(ctx, list, "air.arg_type_name");
   md_add_string(ctx, list, type);
   if (name && name[0]) {
      md_add_string(ctx, list, "air.arg_name");
      md_add_string(ctx, list, name);
   }
}

/*
 * Types and casts.
 */

static LLVMTypeRef
int_type(struct air_ctx *ctx, unsigned bit_size)
{
   switch (bit_size) {
   case 1:
      return ctx->i1;
   case 8:
      return ctx->i8;
   case 16:
      return ctx->i16;
   case 64:
      return ctx->i64;
   default:
      return ctx->i32;
   }
}

static LLVMTypeRef
float_type(struct air_ctx *ctx, unsigned bit_size)
{
   return bit_size == 16 ? ctx->f16 : ctx->f32;
}

static LLVMTypeRef
vec_type(LLVMTypeRef element, unsigned components)
{
   return components > 1 ? LLVMVectorType(element, components) : element;
}

static LLVMTypeRef
type_for(struct air_ctx *ctx, nir_alu_type base_type, unsigned bit_size,
         unsigned components)
{
   LLVMTypeRef element = base_type == nir_type_float
                            ? float_type(ctx, bit_size)
                            : int_type(ctx, base_type == nir_type_bool
                                               ? 1
                                               : bit_size);
   return vec_type(element, components);
}

static unsigned
components_of(LLVMValueRef value)
{
   LLVMTypeRef type = LLVMTypeOf(value);
   return LLVMGetTypeKind(type) == LLVMVectorTypeKind
             ? LLVMGetVectorSize(type)
             : 1;
}

static LLVMTypeRef
element_type_of(LLVMValueRef value)
{
   LLVMTypeRef type = LLVMTypeOf(value);
   return LLVMGetTypeKind(type) == LLVMVectorTypeKind
             ? LLVMGetElementType(type)
             : type;
}

static bool
is_float(LLVMValueRef value)
{
   LLVMTypeKind kind = LLVMGetTypeKind(element_type_of(value));
   return kind == LLVMFloatTypeKind || kind == LLVMHalfTypeKind;
}

static unsigned
bit_size_of(LLVMValueRef value)
{
   LLVMTypeRef element = element_type_of(value);
   switch (LLVMGetTypeKind(element)) {
   case LLVMHalfTypeKind:
      return 16;
   case LLVMFloatTypeKind:
      return 32;
   default:
      return LLVMGetIntTypeWidth(element);
   }
}

static LLVMValueRef
to_float(struct air_ctx *ctx, LLVMValueRef value)
{
   if (is_float(value))
      return value;
   unsigned bit_size = bit_size_of(value);
   if (bit_size != 16 && bit_size != 32) {
      fail(ctx, "a float of %u bits", bit_size);
      return LLVMGetUndef(vec_type(ctx->f32, components_of(value)));
   }
   return LLVMBuildBitCast(
      ctx->b, value,
      vec_type(float_type(ctx, bit_size), components_of(value)), "");
}

static LLVMValueRef
to_int(struct air_ctx *ctx, LLVMValueRef value)
{
   if (!is_float(value))
      return value;
   return LLVMBuildBitCast(
      ctx->b, value,
      vec_type(int_type(ctx, bit_size_of(value)), components_of(value)), "");
}

/* The value in the kind of type another one has. */
static LLVMValueRef
to_kind_of(struct air_ctx *ctx, LLVMValueRef value, LLVMValueRef like)
{
   return is_float(like) ? to_float(ctx, value) : to_int(ctx, value);
}

/* "f32", "v3f32", "i32", "v4i32": how the dialect's function names end. */
static void
type_suffix(char *out, size_t size, LLVMTypeRef type)
{
   unsigned components = 1;
   if (LLVMGetTypeKind(type) == LLVMVectorTypeKind) {
      components = LLVMGetVectorSize(type);
      type = LLVMGetElementType(type);
   }
   char element[8];
   switch (LLVMGetTypeKind(type)) {
   case LLVMHalfTypeKind:
      snprintf(element, sizeof(element), "f16");
      break;
   case LLVMFloatTypeKind:
      snprintf(element, sizeof(element), "f32");
      break;
   default:
      snprintf(element, sizeof(element), "i%u", LLVMGetIntTypeWidth(type));
      break;
   }
   if (components > 1)
      snprintf(out, size, "v%u%s", components, element);
   else
      snprintf(out, size, "%s", element);
}

static LLVMValueRef
const_i32(struct air_ctx *ctx, uint32_t value)
{
   return LLVMConstInt(ctx->i32, value, false);
}

static LLVMValueRef
const_f32(struct air_ctx *ctx, double value)
{
   return LLVMConstReal(ctx->f32, value);
}

static LLVMValueRef
const_bool(struct air_ctx *ctx, bool value)
{
   return LLVMConstInt(ctx->i1, value, false);
}

/* A scalar in every component of a vector. */
static LLVMValueRef
splat(struct air_ctx *ctx, LLVMValueRef scalar, unsigned components)
{
   if (components == 1)
      return scalar;
   LLVMTypeRef type = LLVMVectorType(LLVMTypeOf(scalar), components);
   if (LLVMIsConstant(scalar)) {
      LLVMValueRef elements[NIR_MAX_VEC_COMPONENTS];
      for (unsigned i = 0; i < components; i++)
         elements[i] = scalar;
      return LLVMConstVector(elements, components);
   }
   LLVMValueRef first = LLVMBuildInsertElement(ctx->b, LLVMGetPoison(type),
                                               scalar, const_i32(ctx, 0), "");
   return LLVMBuildShuffleVector(ctx->b, first, LLVMGetPoison(type),
                                 LLVMConstNull(LLVMVectorType(ctx->i32,
                                                              components)),
                                 "");
}

/* Some components of a vector, in any order. */
static LLVMValueRef
swizzle(struct air_ctx *ctx, LLVMValueRef value, const uint8_t *components,
        unsigned count)
{
   unsigned have = components_of(value);

   if (have == 1)
      return splat(ctx, value, count);
   if (count == 1)
      return LLVMBuildExtractElement(ctx->b, value,
                                     const_i32(ctx, components[0]), "");

   bool identity = count == have;
   LLVMValueRef mask[NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < count; i++) {
      identity &= components[i] == i;
      mask[i] = const_i32(ctx, components[i]);
   }
   if (identity)
      return value;
   return LLVMBuildShuffleVector(ctx->b, value,
                                 LLVMGetPoison(LLVMTypeOf(value)),
                                 LLVMConstVector(mask, count), "");
}

/*
 * Calls of the dialect's functions.
 */

static LLVMValueRef
air_call(struct air_ctx *ctx, const char *name, LLVMTypeRef returns,
         LLVMValueRef *args, unsigned count)
{
   LLVMTypeRef types[16];
   assert(count <= ARRAY_SIZE(types));
   for (unsigned i = 0; i < count; i++)
      types[i] = LLVMTypeOf(args[i]);
   LLVMTypeRef type = LLVMFunctionType(returns, types, count, false);

   LLVMValueRef function = LLVMGetNamedFunction(ctx->mod, name);
   if (!function)
      function = LLVMAddFunction(ctx->mod, name, type);
   return LLVMBuildCall2(ctx->b, type, function, args, count, "");
}

/* A function whose name ends in its operands' type and that returns that
 * type: air.fast_sqrt.f32, air.mix.v3f32. */
static LLVMValueRef
air_math(struct air_ctx *ctx, const char *name, bool has_fast, bool exact,
         LLVMValueRef *args, unsigned count)
{
   char suffix[16], full[96];
   type_suffix(suffix, sizeof(suffix), LLVMTypeOf(args[0]));
   snprintf(full, sizeof(full), "air.%s%s.%s",
            has_fast && !exact ? "fast_" : "", name, suffix);
   LLVMValueRef call =
      air_call(ctx, full, LLVMTypeOf(args[0]), args, count);
   if (!exact)
      LLVMSetFastMathFlags(call, LLVMFastMathAll);
   return call;
}

/* air.convert.<to kind>.<to type>.<from kind>.<from type>, the kinds being
 * f, s and u. */
static LLVMValueRef
air_convert(struct air_ctx *ctx, LLVMValueRef value, char from_kind,
            char to_kind, LLVMTypeRef to_element)
{
   char from[16], to[16], name[96];
   LLVMTypeRef to_type = vec_type(to_element, components_of(value));
   type_suffix(from, sizeof(from), LLVMTypeOf(value));
   type_suffix(to, sizeof(to), to_type);
   snprintf(name, sizeof(name), "air.convert.%c.%s.%c.%s", to_kind, to,
            from_kind, from);
   return air_call(ctx, name, to_type, &value, 1);
}

/*
 * Sources.
 */

static LLVMValueRef
get_src(struct air_ctx *ctx, nir_src src)
{
   LLVMValueRef value = ctx->defs[src.ssa->index];
   if (!value) {
      fail(ctx, "a value used before it is made");
      value = LLVMGetUndef(vec_type(int_type(ctx, src.ssa->bit_size),
                                    src.ssa->num_components));
   }
   return value;
}

static LLVMValueRef
alu_src(struct air_ctx *ctx, nir_alu_instr *alu, unsigned index)
{
   return swizzle(ctx, get_src(ctx, alu->src[index].src),
                  alu->src[index].swizzle,
                  nir_ssa_alu_instr_src_components(alu, index));
}

/* Whether something reads a value as a float: what decides the type a load
 * is made with, so that fewer casts are written. */
static bool
def_is_float(nir_def *def)
{
   nir_foreach_use(use, def) {
      nir_instr *instr = nir_src_use_instr(use);
      switch (instr->type) {
      case nir_instr_type_alu: {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_mov || nir_op_is_vec(alu->op)) {
            if (def_is_float(&alu->def))
               return true;
            break;
         }
         for (unsigned i = 0; i < nir_op_infos[alu->op].num_inputs; i++) {
            if (&alu->src[i].src == use &&
                nir_alu_type_get_base_type(
                   nir_op_infos[alu->op].input_types[i]) == nir_type_float)
               return true;
         }
         break;
      }
      case nir_instr_type_tex:
         return true;
      case nir_instr_type_intrinsic: {
         nir_intrinsic_instr *intr = nir_instr_as_intrinsic(instr);
         if (intr->intrinsic == nir_intrinsic_store_output &&
             nir_alu_type_get_base_type(nir_intrinsic_src_type(intr)) ==
                nir_type_float)
            return true;
         break;
      }
      default:
         break;
      }
   }
   return false;
}

/*
 * Arithmetic.
 */

/* Whether NIR asks anything of an operation's floating point: then it gets
 * the plain function and no fast-math flags. */
static bool
is_exact(const nir_alu_instr *alu)
{
   return alu->fp_math_ctrl != nir_fp_fast_math;
}

static void
set_fast(nir_alu_instr *alu, LLVMValueRef value)
{
   if (!is_exact(alu) && LLVMIsAInstruction(value) &&
       LLVMCanValueUseFastMathFlags(value))
      LLVMSetFastMathFlags(value, LLVMFastMathAll);
}

static const struct {
   nir_op op;
   const char *name;
   /* Whether the name has a twin that starts with "fast_". */
   bool has_fast;
} math_functions[] = {
   {nir_op_fsqrt, "sqrt", true},
   {nir_op_frsq, "rsqrt", true},
   {nir_op_fabs, "fabs", true},
   {nir_op_fsin, "sin", true},
   {nir_op_fcos, "cos", true},
   {nir_op_fexp2, "exp2", true},
   {nir_op_flog2, "log2", true},
   {nir_op_fpow, "pow", true},
   {nir_op_ffloor, "floor", true},
   {nir_op_fceil, "ceil", true},
   {nir_op_ftrunc, "trunc", true},
   {nir_op_fround_even, "rint", true},
   {nir_op_ffract, "fract", true},
   {nir_op_fsat, "saturate", true},
   {nir_op_fmin, "fmin", true},
   {nir_op_fmax, "fmax", true},
   {nir_op_fsign, "sign", false},
   {nir_op_flrp, "mix", false},
   {nir_op_ffma, "fma", false},
};

static LLVMValueRef
emit_compare(struct air_ctx *ctx, nir_alu_instr *alu, LLVMValueRef *src)
{
   switch (alu->op) {
   case nir_op_flt:
      return LLVMBuildFCmp(ctx->b, LLVMRealOLT, to_float(ctx, src[0]),
                           to_float(ctx, src[1]), "");
   case nir_op_fge:
      return LLVMBuildFCmp(ctx->b, LLVMRealOGE, to_float(ctx, src[0]),
                           to_float(ctx, src[1]), "");
   case nir_op_feq:
      return LLVMBuildFCmp(ctx->b, LLVMRealOEQ, to_float(ctx, src[0]),
                           to_float(ctx, src[1]), "");
   case nir_op_fneu:
      return LLVMBuildFCmp(ctx->b, LLVMRealUNE, to_float(ctx, src[0]),
                           to_float(ctx, src[1]), "");
   default:
      break;
   }

   LLVMIntPredicate predicate;
   switch (alu->op) {
   case nir_op_ilt:
      predicate = LLVMIntSLT;
      break;
   case nir_op_ige:
      predicate = LLVMIntSGE;
      break;
   case nir_op_ult:
      predicate = LLVMIntULT;
      break;
   case nir_op_uge:
      predicate = LLVMIntUGE;
      break;
   case nir_op_ieq:
      predicate = LLVMIntEQ;
      break;
   default:
      predicate = LLVMIntNE;
      break;
   }
   return LLVMBuildICmp(ctx->b, predicate, to_int(ctx, src[0]),
                        to_int(ctx, src[1]), "");
}

static void
emit_alu(struct air_ctx *ctx, nir_alu_instr *alu)
{
   LLVMValueRef src[NIR_MAX_VEC_COMPONENTS];
   unsigned num_inputs = nir_op_infos[alu->op].num_inputs;
   unsigned components = alu->def.num_components;
   unsigned bit_size = alu->def.bit_size;
   LLVMValueRef result = NULL;

   assert(num_inputs <= ARRAY_SIZE(src));
   for (unsigned i = 0; i < num_inputs; i++)
      src[i] = alu_src(ctx, alu, i);

   for (unsigned i = 0; i < ARRAY_SIZE(math_functions); i++) {
      if (math_functions[i].op != alu->op)
         continue;
      for (unsigned j = 0; j < num_inputs; j++)
         src[j] = to_float(ctx, src[j]);
      ctx->defs[alu->def.index] =
         air_math(ctx, math_functions[i].name, math_functions[i].has_fast,
                  is_exact(alu), src, num_inputs);
      return;
   }

   switch (alu->op) {
   case nir_op_mov:
      result = src[0];
      break;
   case nir_op_vec2:
   case nir_op_vec3:
   case nir_op_vec4: {
      bool any_float = false, all_constant = true;
      for (unsigned i = 0; i < num_inputs; i++) {
         any_float |= is_float(src[i]);
         all_constant &= LLVMIsConstant(src[i]) != 0;
      }
      for (unsigned i = 0; i < num_inputs; i++)
         src[i] = any_float ? to_float(ctx, src[i]) : to_int(ctx, src[i]);
      if (all_constant) {
         result = LLVMConstVector(src, num_inputs);
         break;
      }
      result = LLVMGetPoison(LLVMVectorType(LLVMTypeOf(src[0]), num_inputs));
      for (unsigned i = 0; i < num_inputs; i++)
         result = LLVMBuildInsertElement(ctx->b, result, src[i],
                                         const_i32(ctx, i), "");
      break;
   }

   case nir_op_fneg:
      result = LLVMBuildFNeg(ctx->b, to_float(ctx, src[0]), "");
      break;
   case nir_op_fadd:
      result = LLVMBuildFAdd(ctx->b, to_float(ctx, src[0]),
                             to_float(ctx, src[1]), "");
      break;
   case nir_op_fsub:
      result = LLVMBuildFSub(ctx->b, to_float(ctx, src[0]),
                             to_float(ctx, src[1]), "");
      break;
   case nir_op_fmul:
      result = LLVMBuildFMul(ctx->b, to_float(ctx, src[0]),
                             to_float(ctx, src[1]), "");
      break;
   case nir_op_fdiv:
      result = LLVMBuildFDiv(ctx->b, to_float(ctx, src[0]),
                             to_float(ctx, src[1]), "");
      break;
   case nir_op_frcp:
      result = LLVMBuildFDiv(
         ctx->b,
         splat(ctx, LLVMConstReal(float_type(ctx, bit_size), 1.0), components),
         to_float(ctx, src[0]), "");
      break;

   case nir_op_fdot2:
   case nir_op_fdot3:
   case nir_op_fdot4: {
      char suffix[16], name[64];
      src[0] = to_float(ctx, src[0]);
      src[1] = to_float(ctx, src[1]);
      type_suffix(suffix, sizeof(suffix), LLVMTypeOf(src[0]));
      snprintf(name, sizeof(name), "air.dot.%s", suffix);
      result = air_call(ctx, name, float_type(ctx, bit_size), src, 2);
      break;
   }

   case nir_op_ineg:
      result = LLVMBuildNeg(ctx->b, to_int(ctx, src[0]), "");
      break;
   case nir_op_inot:
      result = LLVMBuildNot(ctx->b, to_int(ctx, src[0]), "");
      break;
   case nir_op_iadd:
      result = LLVMBuildAdd(ctx->b, to_int(ctx, src[0]), to_int(ctx, src[1]),
                            "");
      break;
   case nir_op_isub:
      result = LLVMBuildSub(ctx->b, to_int(ctx, src[0]), to_int(ctx, src[1]),
                            "");
      break;
   case nir_op_imul:
      result = LLVMBuildMul(ctx->b, to_int(ctx, src[0]), to_int(ctx, src[1]),
                            "");
      break;
   case nir_op_iand:
      result = LLVMBuildAnd(ctx->b, to_int(ctx, src[0]), to_int(ctx, src[1]),
                            "");
      break;
   case nir_op_ior:
      result = LLVMBuildOr(ctx->b, to_int(ctx, src[0]), to_int(ctx, src[1]),
                           "");
      break;
   case nir_op_ixor:
      result = LLVMBuildXor(ctx->b, to_int(ctx, src[0]), to_int(ctx, src[1]),
                            "");
      break;

   case nir_op_flt:
   case nir_op_fge:
   case nir_op_feq:
   case nir_op_fneu:
   case nir_op_ilt:
   case nir_op_ige:
   case nir_op_ult:
   case nir_op_uge:
   case nir_op_ieq:
   case nir_op_ine:
      result = emit_compare(ctx, alu, src);
      break;

   case nir_op_bcsel:
      src[2] = to_kind_of(ctx, src[2], src[1]);
      result = LLVMBuildSelect(ctx->b, src[0], src[1], src[2], "");
      break;

   case nir_op_b2f16:
   case nir_op_b2f32: {
      LLVMTypeRef element = float_type(ctx, bit_size);
      result = LLVMBuildSelect(
         ctx->b, src[0], splat(ctx, LLVMConstReal(element, 1.0), components),
         splat(ctx, LLVMConstReal(element, 0.0), components), "");
      break;
   }
   case nir_op_b2i8:
   case nir_op_b2i16:
   case nir_op_b2i32:
      result = LLVMBuildZExt(ctx->b, src[0],
                             vec_type(int_type(ctx, bit_size), components),
                             "");
      break;

   case nir_op_f2i32:
      result = air_convert(ctx, to_float(ctx, src[0]), 'f', 's', ctx->i32);
      break;
   case nir_op_f2u32:
      result = air_convert(ctx, to_float(ctx, src[0]), 'f', 'u', ctx->i32);
      break;
   case nir_op_i2f32:
      result = air_convert(ctx, to_int(ctx, src[0]), 's', 'f', ctx->f32);
      break;
   case nir_op_u2f32:
      result = air_convert(ctx, to_int(ctx, src[0]), 'u', 'f', ctx->f32);
      break;

   default:
      fail(ctx, "the operation %s", nir_op_infos[alu->op].name);
      result = LLVMGetUndef(vec_type(int_type(ctx, bit_size), components));
      break;
   }

   set_fast(alu, result);
   ctx->defs[alu->def.index] = result;
}

static void
emit_load_const(struct air_ctx *ctx, nir_load_const_instr *load)
{
   LLVMTypeRef element = int_type(ctx, load->def.bit_size);
   LLVMValueRef values[NIR_MAX_VEC_COMPONENTS];

   for (unsigned i = 0; i < load->def.num_components; i++) {
      uint64_t value = load->def.bit_size == 1
                          ? load->value[i].b
                          : nir_const_value_as_uint(load->value[i],
                                                    load->def.bit_size);
      values[i] = LLVMConstInt(element, value, false);
   }
   ctx->defs[load->def.index] =
      load->def.num_components == 1
         ? values[0]
         : LLVMConstVector(values, load->def.num_components);
}

/*
 * Inputs, outputs and buffers.
 */

static LLVMValueRef
arg(struct air_ctx *ctx, int index)
{
   assert(index >= 0);
   return LLVMGetParam(ctx->fn, index);
}

static void
emit_load_input(struct air_ctx *ctx, nir_intrinsic_instr *intr)
{
   if (!nir_src_is_const(intr->src[0])) {
      fail(ctx, "an input indexed by a variable");
      return;
   }
   unsigned location =
      nir_intrinsic_io_semantics(intr).location + nir_src_as_uint(intr->src[0]);
   unsigned first = nir_intrinsic_component(intr);

   if (location >= AIR_IO_SLOTS || ctx->input_arg[location] < 0) {
      fail(ctx, "input %u, which no variable declares", location);
      return;
   }
   uint8_t components[4];
   for (unsigned i = 0; i < intr->def.num_components; i++)
      components[i] = first + i;
   ctx->defs[intr->def.index] =
      swizzle(ctx, arg(ctx, ctx->input_arg[location]), components,
              intr->def.num_components);
}

static void
emit_store_output(struct air_ctx *ctx, nir_intrinsic_instr *intr)
{
   if (!nir_src_is_const(intr->src[1])) {
      fail(ctx, "an output indexed by a variable");
      return;
   }
   unsigned location =
      nir_intrinsic_io_semantics(intr).location + nir_src_as_uint(intr->src[1]);
   unsigned first = nir_intrinsic_component(intr);
   unsigned mask = nir_intrinsic_write_mask(intr);
   LLVMValueRef value = get_src(ctx, intr->src[0]);

   struct air_result *result = NULL;
   for (unsigned i = 0; i < ctx->num_results; i++) {
      if (ctx->results[i].location == location)
         result = &ctx->results[i];
   }
   if (!result) {
      fail(ctx, "output %u, which no variable declares", location);
      return;
   }

   bool wants_float =
      LLVMGetTypeKind(LLVMGetTypeKind(result->type) == LLVMVectorTypeKind
                         ? LLVMGetElementType(result->type)
                         : result->type) == LLVMFloatTypeKind;
   value = wants_float ? to_float(ctx, value) : to_int(ctx, value);

   unsigned have = LLVMGetTypeKind(result->type) == LLVMVectorTypeKind
                      ? LLVMGetVectorSize(result->type)
                      : 1;
   if (have == 1) {
      if (mask & 1)
         result->value = swizzle(ctx, value, (uint8_t[]){0}, 1);
      return;
   }
   if (first == 0 && components_of(value) == have &&
       mask == BITFIELD_MASK(have)) {
      result->value = value;
      return;
   }
   for (unsigned i = 0; i < intr->src[0].ssa->num_components; i++) {
      if (!(mask & BITFIELD_BIT(i)) || first + i >= have)
         continue;
      uint8_t component = i;
      result->value = LLVMBuildInsertElement(
         ctx->b, result->value, swizzle(ctx, value, &component, 1),
         const_i32(ctx, first + i), "");
   }
}

static void
emit_load_ubo(struct air_ctx *ctx, nir_intrinsic_instr *intr)
{
   if (!nir_src_is_const(intr->src[0])) {
      fail(ctx, "a buffer chosen by a variable");
      return;
   }
   unsigned entry = nir_src_as_uint(intr->src[0]);
   assert(entry < ctx->info->num_bindings);

   LLVMValueRef offset = to_int(ctx, get_src(ctx, intr->src[1]));
   LLVMValueRef pointer = LLVMBuildGEP2(
      ctx->b, ctx->i8, arg(ctx, ctx->binding_arg[entry]), &offset, 1, "");

   unsigned bit_size = intr->def.bit_size;
   LLVMTypeRef element = def_is_float(&intr->def) && bit_size != 1
                            ? float_type(ctx, bit_size)
                            : int_type(ctx, bit_size);
   LLVMValueRef value;
   if (intr->def.num_components == 3) {
      /* Three components are read one by one: a vector of three is as long
       * as one of four in this data layout, and the fourth may lie behind
       * the buffer's end. */
      LLVMValueRef parts[3];
      for (unsigned i = 0; i < 3; i++) {
         LLVMValueRef at = const_i32(ctx, i * bit_size / 8);
         LLVMValueRef part =
            LLVMBuildGEP2(ctx->b, ctx->i8, pointer, &at, 1, "");
         parts[i] = LLVMBuildLoad2(ctx->b, element, part, "");
         LLVMSetAlignment(parts[i], bit_size / 8);
      }
      value = LLVMGetPoison(LLVMVectorType(element, 3));
      for (unsigned i = 0; i < 3; i++)
         value = LLVMBuildInsertElement(ctx->b, value, parts[i],
                                        const_i32(ctx, i), "");
   } else {
      value = LLVMBuildLoad2(
         ctx->b, vec_type(element, intr->def.num_components), pointer, "");
      /* What the offset is known to be a multiple of, and no more than a
       * component's size: a block's members lie as its layout says and not
       * as LLVM's vectors would like. */
      LLVMSetAlignment(value, MIN2(nir_intrinsic_align(intr), bit_size / 8));
   }
   ctx->defs[intr->def.index] = value;
}

static void
emit_intrinsic(struct air_ctx *ctx, nir_intrinsic_instr *intr)
{
   switch (intr->intrinsic) {
   case nir_intrinsic_load_input:
      emit_load_input(ctx, intr);
      break;
   case nir_intrinsic_store_output:
      emit_store_output(ctx, intr);
      break;
   case nir_intrinsic_load_ubo:
      emit_load_ubo(ctx, intr);
      break;
   case nir_intrinsic_load_vertex_id:
      ctx->defs[intr->def.index] =
         arg(ctx, ctx->sysval_arg[SYSTEM_VALUE_VERTEX_ID]);
      break;
   case nir_intrinsic_load_frag_coord:
      ctx->defs[intr->def.index] =
         arg(ctx, ctx->sysval_arg[SYSTEM_VALUE_FRAG_COORD]);
      break;
   case nir_intrinsic_load_front_face:
      ctx->defs[intr->def.index] =
         arg(ctx, ctx->sysval_arg[SYSTEM_VALUE_FRONT_FACE]);
      break;
   default:
      fail(ctx, "the intrinsic %s", nir_intrinsic_infos[intr->intrinsic].name);
      break;
   }
}

/*
 * Textures.
 */

static void
emit_tex(struct air_ctx *ctx, nir_tex_instr *tex)
{
   LLVMValueRef coord = NULL, bias = NULL, lod = NULL;

   for (unsigned i = 0; i < tex->num_srcs; i++) {
      LLVMValueRef value = get_src(ctx, tex->src[i].src);
      switch (tex->src[i].src_type) {
      case nir_tex_src_coord:
         coord = to_float(ctx, value);
         break;
      case nir_tex_src_bias:
         bias = to_float(ctx, value);
         break;
      case nir_tex_src_lod:
         lod = to_float(ctx, value);
         break;
      default:
         fail(ctx, "a texture read with a source of kind %u",
              tex->src[i].src_type);
         return;
      }
   }

   bool sampled = tex->op == nir_texop_tex || tex->op == nir_texop_txb ||
                  tex->op == nir_texop_txl;
   if (!sampled || tex->sampler_dim != GLSL_SAMPLER_DIM_2D || tex->is_array ||
       tex->is_shadow ||
       nir_alu_type_get_base_type(tex->dest_type) != nir_type_float ||
       tex->def.bit_size != 32) {
      fail(ctx, "a texture read that is not a plain 2D sample");
      return;
   }
   if (!coord) {
      fail(ctx, "a texture read with no coordinate");
      return;
   }

   /* air.sample_texture_2d.v4f32: the texture, the sampler, where, a flag
    * that was true wherever an offset can be given, the offset, whether a
    * level is given, then the level if one is given and the bias if not,
    * the least level allowed, and the texture's access, 0 for one that is
    * sampled. Read off the public compiler's output for sample() with
    * nothing, with bias() and with level(). */
   LLVMTypeRef i32x2 = LLVMVectorType(ctx->i32, 2);
   LLVMValueRef args[] = {
      arg(ctx, ctx->binding_arg[tex->texture_index]),
      arg(ctx, ctx->binding_arg[tex->sampler_index]),
      coord,
      const_bool(ctx, true),
      LLVMConstNull(i32x2),
      const_bool(ctx, lod != NULL),
      lod ? lod : bias ? bias : const_f32(ctx, 0.0),
      const_f32(ctx, 0.0),
      const_i32(ctx, 0),
   };
   LLVMTypeRef f32x4 = LLVMVectorType(ctx->f32, 4);
   LLVMTypeRef members[] = {f32x4, ctx->i8};
   LLVMTypeRef returns = LLVMStructTypeInContext(ctx->lc, members, 2, false);
   LLVMValueRef call = air_call(ctx, "air.sample_texture_2d.v4f32", returns,
                                args, ARRAY_SIZE(args));
   LLVMValueRef value = LLVMBuildExtractValue(ctx->b, call, 0, "");

   if (tex->def.num_components < 4) {
      uint8_t first[] = {0, 1, 2, 3};
      value = swizzle(ctx, value, first, tex->def.num_components);
   }
   ctx->defs[tex->def.index] = value;
}

/*
 * The function: its arguments, its result, its metadata.
 */

static int
add_arg(struct air_ctx *ctx, LLVMTypeRef type, struct md_list *md)
{
   assert(ctx->num_args < MAX_ARGS);
   int index = ctx->num_args++;
   ctx->arg_types[index] = type;
   /* Each argument's node starts with its number. */
   md->operands[0] = md_i32(ctx, index);
   ctx->arg_md[index] = md_node(ctx, md->operands, md->count);
   return index;
}

static void
add_stage_inputs(struct air_ctx *ctx)
{
   bool fragment = ctx->nir->info.stage == MESA_SHADER_FRAGMENT;

   air_gather_io(ctx->nir, nir_var_shader_in, ctx->inputs);
   for (unsigned location = 0; location < AIR_IO_SLOTS; location++) {
      const struct air_io_slot *slot = &ctx->inputs[location];
      struct md_list md = {.count = 1};
      char type_name[16], user[32];

      ctx->input_arg[location] = -1;
      if (!slot->used)
         continue;
      air_type_name(type_name, sizeof(type_name), slot->base_type,
                    slot->bit_size, slot->components);

      if (!fragment) {
         if (location < VERT_ATTRIB_GENERIC0) {
            fail(ctx, "vertex input %u", location);
            continue;
         }
         md_add_string(ctx, &md, "air.vertex_input");
         md_add_string(ctx, &md, "air.location_index");
         md_add_i32(ctx, &md, location - VERT_ATTRIB_GENERIC0);
         md_add_i32(ctx, &md, 1);
      } else {
         if (location < VARYING_SLOT_VAR0) {
            fail(ctx, "fragment input %u", location);
            continue;
         }
         /* The name ties a fragment input to the vertex output of the
          * same name. This is the name SPIRV-Cross gives a location, so a
          * function of ours goes with one from its source. */
         snprintf(user, sizeof(user), "user(locn%u)",
                  location - VARYING_SLOT_VAR0);
         md_add_string(ctx, &md, "air.fragment_input");
         md_add_string(ctx, &md, user);
         bool is_int = slot->base_type != nir_type_float;
         if (slot->interpolation == INTERP_MODE_FLAT || is_int) {
            md_add_string(ctx, &md, "air.flat");
         } else {
            md_add_string(ctx, &md, slot->sample     ? "air.sample"
                                    : slot->centroid ? "air.centroid"
                                                     : "air.center");
            md_add_string(ctx, &md,
                          slot->interpolation == INTERP_MODE_NOPERSPECTIVE
                             ? "air.no_perspective"
                             : "air.perspective");
         }
      }
      md_add_type_and_name(ctx, &md, type_name, slot->name);
      ctx->input_arg[location] = add_arg(
         ctx,
         type_for(ctx, slot->base_type, slot->bit_size, slot->components),
         &md);
   }
}

static void
add_system_values(struct air_ctx *ctx)
{
   static const struct {
      gl_system_value value;
      const char *word;
      const char *type_name;
      const char *name;
   } known[] = {
      {SYSTEM_VALUE_VERTEX_ID, "air.vertex_id", "uint", "gl_VertexIndex"},
      {SYSTEM_VALUE_FRAG_COORD, "air.position", "float4", "gl_FragCoord"},
      {SYSTEM_VALUE_FRONT_FACE, "air.front_facing", "bool", "gl_FrontFacing"},
   };

   for (unsigned i = 0; i < SYSTEM_VALUE_MAX; i++)
      ctx->sysval_arg[i] = -1;

   unsigned value;
   BITSET_FOREACH_SET(value, ctx->nir->info.system_values_read,
                      SYSTEM_VALUE_MAX) {
      unsigned i;
      for (i = 0; i < ARRAY_SIZE(known); i++) {
         if (known[i].value == value)
            break;
      }
      if (i == ARRAY_SIZE(known)) {
         fail(ctx, "the system value %s",
              gl_system_value_name((gl_system_value)value));
         continue;
      }

      struct md_list md = {.count = 1};
      LLVMTypeRef type = ctx->i32;
      md_add_string(ctx, &md, known[i].word);
      if (value == SYSTEM_VALUE_FRAG_COORD) {
         md_add_string(ctx, &md, "air.center");
         md_add_string(ctx, &md, "air.no_perspective");
         type = LLVMVectorType(ctx->f32, 4);
      } else if (value == SYSTEM_VALUE_FRONT_FACE) {
         type = ctx->i1;
      }
      md_add_type_and_name(ctx, &md, known[i].type_name, known[i].name);
      ctx->sysval_arg[value] = add_arg(ctx, type, &md);
   }
}

/* What a block holds, a member at a time: its offset, its size, how many
 * elements if it is an array, its type's name, its name. Left out for a
 * block whose members this can't name. */
static LLVMMetadataRef
struct_type_info(struct air_ctx *ctx, const struct glsl_type *type)
{
   struct md_list md = {0};

   if (!glsl_type_is_struct_or_ifc(type) || glsl_get_length(type) > 7)
      return NULL;
   for (unsigned i = 0; i < glsl_get_length(type); i++) {
      const struct glsl_type *member = glsl_get_struct_field(type, i);
      const struct glsl_type *element = glsl_without_array(member);
      char name[24];

      if (glsl_type_is_matrix(element)) {
         if (glsl_get_base_type(element) != GLSL_TYPE_FLOAT)
            return NULL;
         snprintf(name, sizeof(name), "float%ux%u",
                  glsl_get_matrix_columns(element),
                  glsl_get_vector_elements(element));
      } else if (glsl_type_is_vector_or_scalar(element)) {
         nir_alu_type base = nir_get_nir_type_for_glsl_type(element);
         air_type_name(name, sizeof(name), nir_alu_type_get_base_type(base),
                       glsl_get_bit_size(element),
                       glsl_get_vector_elements(element));
      } else {
         return NULL;
      }
      md_add_i32(ctx, &md, glsl_get_struct_field_offset(type, i));
      md_add_i32(ctx, &md, glsl_get_explicit_size(member, false));
      md_add_i32(ctx, &md, glsl_type_is_array(member)
                              ? glsl_get_length(member)
                              : 0);
      md_add_string(ctx, &md, name);
      md_add_string(ctx, &md, glsl_get_struct_elem_name(type, i));
   }
   return md_node(ctx, md.operands, md.count);
}

static const struct glsl_type *
block_type(nir_shader *nir, const struct air_binding *binding)
{
   nir_foreach_variable_with_modes(var, nir,
                                   nir_var_mem_ubo | nir_var_mem_ssbo) {
      if (var->data.descriptor_set == binding->set &&
          var->data.binding == binding->binding)
         return glsl_without_array(var->type);
   }
   return NULL;
}

static void
add_bindings(struct air_ctx *ctx)
{
   for (unsigned i = 0; i < ctx->info->num_bindings; i++) {
      const struct air_binding *binding = &ctx->info->bindings[i];
      struct md_list md = {.count = 1};
      LLVMTypeRef type;

      switch (binding->kind) {
      case AIR_BINDING_BUFFER: {
         unsigned address_space =
            binding->written ? AIR_AS_DEVICE : AIR_AS_CONSTANT;
         const struct glsl_type *block = block_type(ctx->nir, binding);
         LLVMMetadataRef members =
            block ? struct_type_info(ctx, block) : NULL;

         md_add_string(ctx, &md, "air.buffer");
         md_add_string(ctx, &md, "air.buffer_size");
         md_add_i32(ctx, &md, binding->size);
         md_add_string(ctx, &md, "air.location_index");
         md_add_i32(ctx, &md, binding->slot);
         md_add_i32(ctx, &md, 1);
         md_add_string(ctx, &md,
                       binding->written ? "air.read_write" : "air.read");
         md_add_string(ctx, &md, "air.address_space");
         md_add_i32(ctx, &md, address_space);
         if (members) {
            md_add_string(ctx, &md, "air.struct_type_info");
            md_add(&md, members);
         }
         md_add_string(ctx, &md, "air.arg_type_size");
         md_add_i32(ctx, &md, binding->size);
         md_add_string(ctx, &md, "air.arg_type_align_size");
         md_add_i32(ctx, &md, 16);
         md_add_type_and_name(ctx, &md, binding->type_name, binding->name);
         type = LLVMPointerTypeInContext(ctx->lc, address_space);
         break;
      }
      case AIR_BINDING_TEXTURE:
         md_add_string(ctx, &md, "air.texture");
         md_add_string(ctx, &md, "air.location_index");
         md_add_i32(ctx, &md, binding->slot);
         md_add_i32(ctx, &md, 1);
         md_add_string(ctx, &md, "air.sample");
         md_add_type_and_name(ctx, &md, binding->type_name, binding->name);
         type = LLVMPointerTypeInContext(ctx->lc, AIR_AS_DEVICE);
         break;
      default:
         md_add_string(ctx, &md, "air.sampler");
         md_add_string(ctx, &md, "air.location_index");
         md_add_i32(ctx, &md, binding->slot);
         md_add_i32(ctx, &md, 1);
         md_add_type_and_name(ctx, &md, binding->type_name, binding->name);
         type = LLVMPointerTypeInContext(ctx->lc, AIR_AS_CONSTANT);
         break;
      }
      ctx->binding_arg[i] = add_arg(ctx, type, &md);
   }
}

static void
add_result(struct air_ctx *ctx, unsigned location, struct md_list *md,
           const char *name)
{
   const struct air_io_slot *slot = &ctx->outputs[location];
   char type_name[16];

   if (ctx->num_results == MAX_RESULTS) {
      fail(ctx, "too many outputs");
      return;
   }
   air_type_name(type_name, sizeof(type_name), slot->base_type,
                 slot->bit_size, slot->components);
   md_add_type_and_name(ctx, md, type_name, name ? name : slot->name);

   struct air_result *result = &ctx->results[ctx->num_results++];
   result->location = location;
   result->type =
      type_for(ctx, slot->base_type, slot->bit_size, slot->components);
   result->value = LLVMConstNull(result->type);
   result->md = md_node(ctx, md->operands, md->count);
}

static void
add_results(struct air_ctx *ctx)
{
   air_gather_io(ctx->nir, nir_var_shader_out, ctx->outputs);

   if (ctx->nir->info.stage == MESA_SHADER_VERTEX) {
      /* A vertex function has a position, written or not. */
      struct air_io_slot *position = &ctx->outputs[VARYING_SLOT_POS];
      position->used = true;
      position->components = 4;
      position->base_type = nir_type_float;
      position->bit_size = 32;
      if (!position->name)
         position->name = "gl_Position";
   }

   for (unsigned location = 0; location < AIR_IO_SLOTS; location++) {
      const struct air_io_slot *slot = &ctx->outputs[location];
      struct md_list md = {0};
      char user[32];

      if (!slot->used)
         continue;

      if (ctx->nir->info.stage == MESA_SHADER_VERTEX) {
         if (location == VARYING_SLOT_POS) {
            md_add_string(ctx, &md, "air.position");
         } else if (location == VARYING_SLOT_PSIZ) {
            md_add_string(ctx, &md, "air.point_size");
         } else if (location >= VARYING_SLOT_VAR0) {
            snprintf(user, sizeof(user), "user(locn%u)",
                     location - VARYING_SLOT_VAR0);
            md_add_string(ctx, &md, "air.vertex_output");
            md_add_string(ctx, &md, user);
         } else {
            fail(ctx, "the vertex output %s",
                 gl_varying_slot_name_for_stage(location, MESA_SHADER_VERTEX));
            continue;
         }
      } else {
         if (location >= FRAG_RESULT_DATA0 && location <= FRAG_RESULT_DATA7) {
            /* The attachment's index, and a second number that was 0. */
            md_add_string(ctx, &md, "air.render_target");
            md_add_i32(ctx, &md, location - FRAG_RESULT_DATA0);
            md_add_i32(ctx, &md, 0);
         } else if (location == FRAG_RESULT_DEPTH) {
            md_add_string(ctx, &md, "air.depth");
            md_add_string(ctx, &md, "air.depth_qualifier");
            md_add_string(ctx, &md, "air.any");
         } else {
            fail(ctx, "the fragment output %s",
                 gl_frag_result_name(location));
            continue;
         }
      }
      add_result(ctx, location, &md, NULL);
   }
}

static void
emit_block(struct air_ctx *ctx, nir_block *block)
{
   nir_foreach_instr(instr, block) {
      switch (instr->type) {
      case nir_instr_type_alu:
         emit_alu(ctx, nir_instr_as_alu(instr));
         break;
      case nir_instr_type_load_const:
         emit_load_const(ctx, nir_instr_as_load_const(instr));
         break;
      case nir_instr_type_intrinsic:
         emit_intrinsic(ctx, nir_instr_as_intrinsic(instr));
         break;
      case nir_instr_type_tex:
         emit_tex(ctx, nir_instr_as_tex(instr));
         break;
      case nir_instr_type_undef: {
         nir_undef_instr *undef = nir_instr_as_undef(instr);
         ctx->defs[undef->def.index] =
            LLVMGetUndef(vec_type(int_type(ctx, undef->def.bit_size),
                                  undef->def.num_components));
         break;
      }
      case nir_instr_type_deref:
         /* What is left of a variable that nothing reads any more. */
         break;
      default:
         fail(ctx, "an instruction of type %u", instr->type);
         break;
      }
      if (ctx->error)
         return;
   }
}

static void
emit_module_metadata(struct air_ctx *ctx)
{
   const struct air_options *options = ctx->options;
   uint8_t air_major = options->air_version[0] ? options->air_version[0] : 2;
   uint8_t air_minor = options->air_version[0] ? options->air_version[1] : 9;
   uint8_t language_major =
      options->language_version[0] ? options->language_version[0] : 4;
   uint8_t language_minor =
      options->language_version[0] ? options->language_version[1] : 1;

   /* Module flags of behaviour 7, the greatest of the modules linked:
    * LLVM's C interface has no name for it, so they are written as the
    * named list they are. */
   static const struct {
      const char *name;
      unsigned value;
   } flags[] = {
      {"air.max_device_buffers", AIR_MAX_BUFFERS},
      {"air.max_constant_buffers", AIR_MAX_BUFFERS},
      {"air.max_threadgroup_buffers", AIR_MAX_BUFFERS},
      {"air.max_textures", AIR_MAX_TEXTURES},
      {"air.max_read_write_textures", AIR_MAX_READ_WRITE_TEXTURES},
      {"air.max_samplers", AIR_MAX_SAMPLERS},
   };
   for (unsigned i = 0; i < ARRAY_SIZE(flags); i++) {
      LLVMMetadataRef flag[] = {md_i32(ctx, 7), md_string(ctx, flags[i].name),
                                md_i32(ctx, flags[i].value)};
      md_named(ctx, "llvm.module.flags", md_node(ctx, flag, 3));
   }

   /* The function, what it returns, what it takes. */
   LLVMMetadataRef results[MAX_RESULTS];
   for (unsigned i = 0; i < ctx->num_results; i++)
      results[i] = ctx->results[i].md;
   LLVMMetadataRef function[] = {
      LLVMValueAsMetadata(ctx->fn),
      md_node(ctx, results, ctx->num_results),
      md_node(ctx, ctx->arg_md, ctx->num_args),
   };
   md_named(ctx,
            ctx->nir->info.stage == MESA_SHADER_VERTEX ? "air.vertex"
                                                       : "air.fragment",
            md_node(ctx, function, 3));

   /* As the public compiler has them when nothing is asked of it. */
   static const char *compile_options[] = {
      "air.compile.denorms_disable",
      "air.compile.fast_math_enable",
      "air.compile.framebuffer_fetch_enable",
   };
   for (unsigned i = 0; i < ARRAY_SIZE(compile_options); i++) {
      LLVMMetadataRef option = md_string(ctx, compile_options[i]);
      md_named(ctx, "air.compile_options", md_node(ctx, &option, 1));
   }

   LLVMMetadataRef version[] = {md_i32(ctx, air_major), md_i32(ctx, air_minor),
                                md_i32(ctx, 0)};
   md_named(ctx, "air.version", md_node(ctx, version, 3));

   LLVMMetadataRef language[] = {md_string(ctx, "Metal"),
                                 md_i32(ctx, language_major),
                                 md_i32(ctx, language_minor), md_i32(ctx, 0)};
   md_named(ctx, "air.language_version", md_node(ctx, language, 4));
}

bool
nir_to_air(nir_shader *nir, const struct air_options *options,
           const struct air_shader_info *info, void **bitcode, size_t *size,
           char **text, char **error)
{
   struct air_ctx ctx = {.nir = nir, .options = options, .info = info};
   nir_function_impl *impl = nir_shader_get_entrypoint(nir);

   *bitcode = NULL;
   *size = 0;
   *error = NULL;
   if (text)
      *text = NULL;

   ctx.lc = LLVMContextCreate();
   ctx.mod = LLVMModuleCreateWithNameInContext(info->function, ctx.lc);
   ctx.b = LLVMCreateBuilderInContext(ctx.lc);
   ctx.i1 = LLVMInt1TypeInContext(ctx.lc);
   ctx.i8 = LLVMInt8TypeInContext(ctx.lc);
   ctx.i16 = LLVMInt16TypeInContext(ctx.lc);
   ctx.i32 = LLVMInt32TypeInContext(ctx.lc);
   ctx.i64 = LLVMInt64TypeInContext(ctx.lc);
   ctx.f16 = LLVMHalfTypeInContext(ctx.lc);
   ctx.f32 = LLVMFloatTypeInContext(ctx.lc);

   uint8_t air_major = options->air_version[0] ? options->air_version[0] : 2;
   uint8_t air_minor = options->air_version[0] ? options->air_version[1] : 9;
   uint8_t os_major = options->os_version[0] ? options->os_version[0] : 27;
   uint8_t os_minor = options->os_version[0] ? options->os_version[1] : 2;
   char triple[64];
   snprintf(triple, sizeof(triple), "air64_v%u%u-apple-macosx%u.%u.0",
            air_major, air_minor, os_major, os_minor);
   LLVMSetTarget(ctx.mod, triple);
   LLVMSetDataLayout(ctx.mod, AIR_DATA_LAYOUT);

   if (impl->structured && !exec_list_is_singular(&impl->body))
      fail(&ctx, "control flow");
   if (nir->info.stage == MESA_SHADER_FRAGMENT && nir->info.fs.uses_discard)
      fail(&ctx, "discard");

   add_stage_inputs(&ctx);
   add_system_values(&ctx);
   add_bindings(&ctx);
   add_results(&ctx);

   /* The result is a packed struct of its parts, also when it has one. */
   LLVMTypeRef members[MAX_RESULTS];
   for (unsigned i = 0; i < ctx.num_results; i++)
      members[i] = ctx.results[i].type;
   LLVMTypeRef returns =
      ctx.num_results
         ? LLVMStructTypeInContext(ctx.lc, members, ctx.num_results, true)
         : LLVMVoidTypeInContext(ctx.lc);
   LLVMTypeRef type =
      LLVMFunctionType(returns, ctx.arg_types, ctx.num_args, false);
   ctx.fn = LLVMAddFunction(ctx.mod, info->function, type);
   LLVMPositionBuilderAtEnd(
      ctx.b, LLVMAppendBasicBlockInContext(ctx.lc, ctx.fn, ""));

   nir_index_ssa_defs(impl);
   ctx.defs = calloc(impl->ssa_alloc, sizeof(ctx.defs[0]));

   if (!ctx.error) {
      nir_foreach_block(block, impl) {
         emit_block(&ctx, block);
         if (ctx.error)
            break;
      }
   }

   if (ctx.num_results) {
      LLVMValueRef whole = LLVMGetUndef(returns);
      for (unsigned i = 0; i < ctx.num_results; i++)
         whole = LLVMBuildInsertValue(ctx.b, whole, ctx.results[i].value, i,
                                      "");
      LLVMBuildRet(ctx.b, whole);
   } else {
      LLVMBuildRetVoid(ctx.b);
   }

   emit_module_metadata(&ctx);

   if (text) {
      char *printed = LLVMPrintModuleToString(ctx.mod);
      *text = strdup(printed);
      LLVMDisposeMessage(printed);
   }

   char *complaint = NULL;
   if (!ctx.error &&
       LLVMVerifyModule(ctx.mod, LLVMReturnStatusAction, &complaint))
      fail(&ctx, "LLVM does not take the module: %s", complaint);
   if (complaint)
      LLVMDisposeMessage(complaint);

   if (!ctx.error) {
      LLVMMemoryBufferRef buffer = LLVMWriteBitcodeToMemoryBuffer(ctx.mod);
      *size = LLVMGetBufferSize(buffer);
      *bitcode = malloc(*size);
      memcpy(*bitcode, LLVMGetBufferStart(buffer), *size);
      LLVMDisposeMemoryBuffer(buffer);
   }

   free(ctx.defs);
   LLVMDisposeBuilder(ctx.b);
   LLVMDisposeModule(ctx.mod);
   LLVMContextDispose(ctx.lc);

   *error = ctx.error;
   return !ctx.error;
}
