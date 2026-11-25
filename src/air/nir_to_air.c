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

#include <math.h>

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

#define MAX_ARGS    (AIR_IO_SLOTS + AIR_MAX_BINDINGS + 32)
#define MAX_RESULTS 48

/* What a function is told beside its inputs, each an argument with a word
 * of its own in the metadata. */
enum air_sysval {
   AIR_SYSVAL_VERTEX_ID,
   AIR_SYSVAL_INSTANCE_ID,
   AIR_SYSVAL_BASE_VERTEX,
   AIR_SYSVAL_BASE_INSTANCE,
   AIR_SYSVAL_POSITION,
   AIR_SYSVAL_FRONT_FACING,
   AIR_SYSVAL_POINT_COORD,
   AIR_SYSVAL_SAMPLE_ID,
   AIR_SYSVAL_SAMPLE_MASK_IN,
   AIR_SYSVAL_PRIMITIVE_ID,
   AIR_SYSVAL_LAYER,
   AIR_SYSVAL_THREAD_POSITION_IN_GRID,
   AIR_SYSVAL_THREAD_POSITION_IN_THREADGROUP,
   AIR_SYSVAL_THREADGROUP_POSITION_IN_GRID,
   AIR_SYSVAL_THREADGROUPS_PER_GRID,
   AIR_SYSVAL_THREAD_INDEX_IN_THREADGROUP,
   AIR_NUM_SYSVALS,
};

static const struct {
   const char *word;
   const char *type_name;
   const char *name;
   uint8_t components;
} air_sysvals[AIR_NUM_SYSVALS] = {
   [AIR_SYSVAL_VERTEX_ID] = {"air.vertex_id", "uint", "gl_VertexIndex", 1},
   [AIR_SYSVAL_INSTANCE_ID] = {"air.instance_id", "uint", "gl_InstanceIndex",
                               1},
   [AIR_SYSVAL_BASE_VERTEX] = {"air.base_vertex", "uint", "gl_BaseVertex", 1},
   [AIR_SYSVAL_BASE_INSTANCE] = {"air.base_instance", "uint",
                                 "gl_BaseInstance", 1},
   [AIR_SYSVAL_POSITION] = {"air.position", "float4", "gl_FragCoord", 4},
   [AIR_SYSVAL_FRONT_FACING] = {"air.front_facing", "bool", "gl_FrontFacing",
                                1},
   [AIR_SYSVAL_POINT_COORD] = {"air.point_coord", "float2", "gl_PointCoord",
                               2},
   [AIR_SYSVAL_SAMPLE_ID] = {"air.sample_id", "uint", "gl_SampleID", 1},
   [AIR_SYSVAL_SAMPLE_MASK_IN] = {"air.sample_mask_in", "uint",
                                  "gl_SampleMaskIn", 1},
   [AIR_SYSVAL_PRIMITIVE_ID] = {"air.primitive_id", "uint", "gl_PrimitiveID",
                                1},
   [AIR_SYSVAL_LAYER] = {"air.render_target_array_index", "uint", "gl_Layer",
                         1},
   [AIR_SYSVAL_THREAD_POSITION_IN_GRID] = {"air.thread_position_in_grid",
                                           "uint3", "gl_GlobalInvocationID",
                                           3},
   [AIR_SYSVAL_THREAD_POSITION_IN_THREADGROUP] =
      {"air.thread_position_in_threadgroup", "uint3", "gl_LocalInvocationID",
       3},
   [AIR_SYSVAL_THREADGROUP_POSITION_IN_GRID] =
      {"air.threadgroup_position_in_grid", "uint3", "gl_WorkGroupID", 3},
   [AIR_SYSVAL_THREADGROUPS_PER_GRID] = {"air.threadgroups_per_grid", "uint3",
                                         "gl_NumWorkGroups", 3},
   [AIR_SYSVAL_THREAD_INDEX_IN_THREADGROUP] =
      {"air.thread_index_in_threadgroup", "uint", "gl_LocalInvocationIndex",
       1},
};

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
   int sysval_arg[AIR_NUM_SYSVALS];
   int binding_arg[AIR_MAX_BINDINGS];

   /* A basic block for each of NIR's, by its index: where it starts and,
    * as an instruction may split it, where it ends. */
   LLVMBasicBlockRef *block_start;
   LLVMBasicBlockRef *block_end;
   nir_block *return_block;

   /* The phis, whose sources are filled in when every block is written. */
   struct {
      nir_phi_instr *phi;
      LLVMValueRef value;
   } *phis;
   unsigned num_phis;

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
 * or a phi is made with, so that fewer casts are written. */
static bool
def_is_float_depth(nir_def *def, unsigned depth)
{
   if (depth > 4)
      return false;

   nir_foreach_use(use, def) {
      nir_instr *instr = nir_src_use_instr(use);
      switch (instr->type) {
      case nir_instr_type_alu: {
         nir_alu_instr *alu = nir_instr_as_alu(instr);
         if (alu->op == nir_op_mov || nir_op_is_vec(alu->op) ||
             alu->op == nir_op_bcsel) {
            if (def_is_float_depth(&alu->def, depth + 1))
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
      case nir_instr_type_phi:
         if (def_is_float_depth(&nir_instr_as_phi(instr)->def, depth + 1))
            return true;
         break;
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

static bool
def_is_float(nir_def *def)
{
   return def_is_float_depth(def, 0);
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

/* Float functions whose name ends in the type of their operands, which is
 * also what they return. */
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
   {nir_op_frem, "fmod", true},
   {nir_op_fsign, "sign", false},
   {nir_op_flrp, "mix", false},
   {nir_op_ffma, "fma", false},
};

/* Integer functions: air.NAME.s.TYPE and air.NAME.u.TYPE, or with no sign
 * where sign is 0. */
static const struct {
   nir_op op;
   const char *name;
   char sign;
} int_functions[] = {
   {nir_op_imin, "min", 's'},      {nir_op_imax, "max", 's'},
   {nir_op_umin, "min", 'u'},      {nir_op_umax, "max", 'u'},
   {nir_op_iabs, "abs", 's'},      {nir_op_bit_count, "popcount", 0},
   {nir_op_bitfield_reverse, "reverse_bits", 0},
};

static LLVMValueRef
emit_compare(struct air_ctx *ctx, nir_op op, LLVMValueRef a, LLVMValueRef b)
{
   LLVMRealPredicate real = 0;
   LLVMIntPredicate integer = 0;

   switch (op) {
   case nir_op_flt:
      real = LLVMRealOLT;
      break;
   case nir_op_fge:
      real = LLVMRealOGE;
      break;
   case nir_op_feq:
      real = LLVMRealOEQ;
      break;
   case nir_op_fneu:
      real = LLVMRealUNE;
      break;
   case nir_op_ilt:
      integer = LLVMIntSLT;
      break;
   case nir_op_ige:
      integer = LLVMIntSGE;
      break;
   case nir_op_ult:
      integer = LLVMIntULT;
      break;
   case nir_op_uge:
      integer = LLVMIntUGE;
      break;
   case nir_op_ieq:
      integer = LLVMIntEQ;
      break;
   default:
      integer = LLVMIntNE;
      break;
   }
   if (real)
      return LLVMBuildFCmp(ctx->b, real, to_float(ctx, a), to_float(ctx, b),
                           "");
   return LLVMBuildICmp(ctx->b, integer, to_int(ctx, a), to_int(ctx, b), "");
}

/* An integer of another width. */
static LLVMValueRef
resize_int(struct air_ctx *ctx, LLVMValueRef value, unsigned bit_size,
           bool is_signed)
{
   value = to_int(ctx, value);
   unsigned have = bit_size_of(value);
   LLVMTypeRef type = vec_type(int_type(ctx, bit_size), components_of(value));

   if (have == bit_size)
      return value;
   if (have > bit_size)
      return LLVMBuildTrunc(ctx->b, value, type, "");
   return is_signed ? LLVMBuildSExt(ctx->b, value, type, "")
                    : LLVMBuildZExt(ctx->b, value, type, "");
}

/* A shift: NIR counts with 32 bits whatever is shifted and takes the count
 * modulo the width, and so does Metal's source. */
static LLVMValueRef
emit_shift(struct air_ctx *ctx, nir_op op, LLVMValueRef value,
           LLVMValueRef count)
{
   value = to_int(ctx, value);
   unsigned bit_size = bit_size_of(value);
   count = resize_int(ctx, count, bit_size, false);
   LLVMValueRef mask =
      splat(ctx, LLVMConstInt(int_type(ctx, bit_size), bit_size - 1, false),
            components_of(value));
   count = LLVMBuildAnd(ctx->b, count, mask, "");

   switch (op) {
   case nir_op_ishl:
      return LLVMBuildShl(ctx->b, value, count, "");
   case nir_op_ishr:
      return LLVMBuildAShr(ctx->b, value, count, "");
   default:
      return LLVMBuildLShr(ctx->b, value, count, "");
   }
}

/* any() or all() of a vector of bools. */
static LLVMValueRef
reduce_bools(struct air_ctx *ctx, LLVMValueRef bools, bool all)
{
   char suffix[16], name[32];
   if (components_of(bools) == 1)
      return bools;
   type_suffix(suffix, sizeof(suffix), LLVMTypeOf(bools));
   snprintf(name, sizeof(name), "air.%s.%s", all ? "all" : "any", suffix);
   return air_call(ctx, name, ctx->i1, &bools, 1);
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

   for (unsigned i = 0; i < ARRAY_SIZE(int_functions); i++) {
      char suffix[16], name[64];
      if (int_functions[i].op != alu->op)
         continue;
      for (unsigned j = 0; j < num_inputs; j++)
         src[j] = to_int(ctx, src[j]);
      type_suffix(suffix, sizeof(suffix), LLVMTypeOf(src[0]));
      if (int_functions[i].sign)
         snprintf(name, sizeof(name), "air.%s.%c.%s", int_functions[i].name,
                  int_functions[i].sign, suffix);
      else
         snprintf(name, sizeof(name), "air.%s.%s", int_functions[i].name,
                  suffix);
      result = air_call(ctx, name, LLVMTypeOf(src[0]), src, num_inputs);
      /* NIR counts bits into 32 bits whatever it counts in. */
      if (alu->op == nir_op_bit_count)
         result = resize_int(ctx, result, bit_size, false);
      ctx->defs[alu->def.index] = result;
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

   case nir_op_fisfinite: {
      /* Neither a NaN nor an infinity: its size is ordered and not equal
       * to infinity. */
      LLVMValueRef size = air_math(ctx, "fabs", false, true,
                                   (LLVMValueRef[]){to_float(ctx, src[0])}, 1);
      result = LLVMBuildFCmp(
         ctx->b, LLVMRealONE, size,
         splat(ctx, LLVMConstReal(element_type_of(size), INFINITY),
               components_of(size)),
         "");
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
   case nir_op_idiv:
      result = LLVMBuildSDiv(ctx->b, to_int(ctx, src[0]), to_int(ctx, src[1]),
                             "");
      break;
   case nir_op_udiv:
      result = LLVMBuildUDiv(ctx->b, to_int(ctx, src[0]), to_int(ctx, src[1]),
                             "");
      break;
   case nir_op_irem:
      result = LLVMBuildSRem(ctx->b, to_int(ctx, src[0]), to_int(ctx, src[1]),
                             "");
      break;
   case nir_op_umod:
      result = LLVMBuildURem(ctx->b, to_int(ctx, src[0]), to_int(ctx, src[1]),
                             "");
      break;
   case nir_op_imod: {
      /* The remainder with the divisor's sign: the plain remainder, and
       * the divisor added where the two signs differ and it is not 0. */
      LLVMValueRef a = to_int(ctx, src[0]), b = to_int(ctx, src[1]);
      LLVMValueRef zero = LLVMConstNull(LLVMTypeOf(a));
      LLVMValueRef rem = LLVMBuildSRem(ctx->b, a, b, "");
      LLVMValueRef differ = LLVMBuildICmp(
         ctx->b, LLVMIntSLT, LLVMBuildXor(ctx->b, rem, b, ""), zero, "");
      LLVMValueRef not_zero = LLVMBuildICmp(ctx->b, LLVMIntNE, rem, zero, "");
      result = LLVMBuildSelect(ctx->b,
                               LLVMBuildAnd(ctx->b, differ, not_zero, ""),
                               LLVMBuildAdd(ctx->b, rem, b, ""), rem, "");
      break;
   }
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
   case nir_op_ishl:
   case nir_op_ishr:
   case nir_op_ushr:
      result = emit_shift(ctx, alu->op, src[0], src[1]);
      break;
   case nir_op_uclz: {
      /* The count of leading zeroes, and whether 0 is undefined. */
      char suffix[16], name[32];
      LLVMValueRef args[] = {to_int(ctx, src[0]), const_bool(ctx, false)};
      type_suffix(suffix, sizeof(suffix), LLVMTypeOf(args[0]));
      snprintf(name, sizeof(name), "air.clz.%s", suffix);
      result = air_call(ctx, name, LLVMTypeOf(args[0]), args, 2);
      break;
   }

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
      result = emit_compare(ctx, alu->op, src[0], src[1]);
      break;

   case nir_op_ball_fequal2:
   case nir_op_ball_fequal3:
   case nir_op_ball_fequal4:
      result = reduce_bools(
         ctx, emit_compare(ctx, nir_op_feq, src[0], src[1]), true);
      break;
   case nir_op_ball_iequal2:
   case nir_op_ball_iequal3:
   case nir_op_ball_iequal4:
      result = reduce_bools(
         ctx, emit_compare(ctx, nir_op_ieq, src[0], src[1]), true);
      break;
   case nir_op_bany_fnequal2:
   case nir_op_bany_fnequal3:
   case nir_op_bany_fnequal4:
      result = reduce_bools(
         ctx, emit_compare(ctx, nir_op_fneu, src[0], src[1]), false);
      break;
   case nir_op_bany_inequal2:
   case nir_op_bany_inequal3:
   case nir_op_bany_inequal4:
      result = reduce_bools(
         ctx, emit_compare(ctx, nir_op_ine, src[0], src[1]), false);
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
   case nir_op_b2i64:
      result = LLVMBuildZExt(ctx->b, src[0],
                             vec_type(int_type(ctx, bit_size), components),
                             "");
      break;

   case nir_op_f2i8:
   case nir_op_f2i16:
   case nir_op_f2i32:
   case nir_op_f2i64:
      result = air_convert(ctx, to_float(ctx, src[0]), 'f', 's',
                           int_type(ctx, bit_size));
      break;
   case nir_op_f2u8:
   case nir_op_f2u16:
   case nir_op_f2u32:
   case nir_op_f2u64:
      result = air_convert(ctx, to_float(ctx, src[0]), 'f', 'u',
                           int_type(ctx, bit_size));
      break;
   case nir_op_i2f16:
   case nir_op_i2f32:
      result = air_convert(ctx, to_int(ctx, src[0]), 's', 'f',
                           float_type(ctx, bit_size));
      break;
   case nir_op_u2f16:
   case nir_op_u2f32:
      result = air_convert(ctx, to_int(ctx, src[0]), 'u', 'f',
                           float_type(ctx, bit_size));
      break;
   case nir_op_f2f16:
   case nir_op_f2f16_rtne:
   case nir_op_f2f32:
      src[0] = to_float(ctx, src[0]);
      result = bit_size_of(src[0]) == bit_size
                  ? src[0]
                  : air_convert(ctx, src[0], 'f', 'f',
                                float_type(ctx, bit_size));
      break;
   case nir_op_i2i8:
   case nir_op_i2i16:
   case nir_op_i2i32:
   case nir_op_i2i64:
      result = resize_int(ctx, src[0], bit_size, true);
      break;
   case nir_op_u2u8:
   case nir_op_u2u16:
   case nir_op_u2u32:
   case nir_op_u2u64:
      result = resize_int(ctx, src[0], bit_size, false);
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
   if (index < 0) {
      fail(ctx, "an argument that was not declared");
      return LLVMGetUndef(ctx->i32);
   }
   return LLVMGetParam(ctx->fn, index);
}

static LLVMValueRef
sysval(struct air_ctx *ctx, enum air_sysval value)
{
   return arg(ctx, ctx->sysval_arg[value]);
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
   /* The outputs are kept as values and returned at the end, so a store
    * has to be where the function ends. nir_lower_io_vars_to_temporaries
    * sees to that. */
   if (intr->instr.block != ctx->return_block) {
      fail(ctx, "an output stored inside control flow");
      return;
   }
   unsigned location =
      nir_intrinsic_io_semantics(intr).location + nir_src_as_uint(intr->src[1]);
   if (ctx->nir->info.stage == MESA_SHADER_FRAGMENT &&
       nir_intrinsic_io_semantics(intr).dual_source_blend_index)
      location += AIR_DUAL_SOURCE;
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

   LLVMTypeRef element = LLVMGetTypeKind(result->type) == LLVMVectorTypeKind
                            ? LLVMGetElementType(result->type)
                            : result->type;
   bool wants_float = LLVMGetTypeKind(element) == LLVMFloatTypeKind ||
                      LLVMGetTypeKind(element) == LLVMHalfTypeKind;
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

/* A place in a buffer: the argument of a binding's entry and a byte offset. */
static LLVMValueRef
buffer_pointer(struct air_ctx *ctx, unsigned entry, LLVMValueRef offset)
{
   offset = to_int(ctx, offset);
   return LLVMBuildGEP2(ctx->b, ctx->i8, arg(ctx, ctx->binding_arg[entry]),
                        &offset, 1, "");
}

static LLVMValueRef
pointer_at(struct air_ctx *ctx, LLVMValueRef pointer, unsigned bytes)
{
   LLVMValueRef at = const_i32(ctx, bytes);
   return bytes ? LLVMBuildGEP2(ctx->b, ctx->i8, pointer, &at, 1, "")
                : pointer;
}

/* Reads a value of NIR's from memory. Three components are read one by
 * one: a vector of three is as long as one of four in this data layout, and
 * the fourth may lie behind the buffer's end. A bool in memory is 32 bits. */
static LLVMValueRef
load_value(struct air_ctx *ctx, nir_def *def, LLVMValueRef pointer,
           unsigned align)
{
   unsigned bit_size = def->bit_size == 1 ? 32 : def->bit_size;
   unsigned bytes = bit_size / 8;
   LLVMTypeRef element = def_is_float(def) && (bit_size == 32 || bit_size == 16)
                            ? float_type(ctx, bit_size)
                            : int_type(ctx, bit_size);
   LLVMValueRef value;

   align = MIN2(align ? align : bytes, bytes);
   if (def->num_components == 3) {
      value = LLVMGetPoison(LLVMVectorType(element, 3));
      for (unsigned i = 0; i < 3; i++) {
         LLVMValueRef part = LLVMBuildLoad2(
            ctx->b, element, pointer_at(ctx, pointer, i * bytes), "");
         LLVMSetAlignment(part, align);
         value = LLVMBuildInsertElement(ctx->b, value, part,
                                        const_i32(ctx, i), "");
      }
   } else {
      value = LLVMBuildLoad2(ctx->b, vec_type(element, def->num_components),
                             pointer, "");
      /* What the offset is known to be a multiple of, and no more than a
       * component's size: a block's members lie as its layout says and not
       * as LLVM's vectors would like. */
      LLVMSetAlignment(value, align);
   }
   if (def->bit_size == 1)
      value = LLVMBuildICmp(ctx->b, LLVMIntNE, value,
                            LLVMConstNull(LLVMTypeOf(value)), "");
   return value;
}

static int
push_constants_entry(struct air_ctx *ctx)
{
   for (unsigned i = 0; i < ctx->info->num_bindings; i++) {
      if (ctx->info->bindings[i].push_constants)
         return i;
   }
   return -1;
}

static void
emit_load_buffer(struct air_ctx *ctx, nir_intrinsic_instr *intr)
{
   LLVMValueRef offset;
   int entry;

   if (intr->intrinsic == nir_intrinsic_load_push_constant) {
      entry = push_constants_entry(ctx);
      offset = LLVMBuildAdd(ctx->b, to_int(ctx, get_src(ctx, intr->src[0])),
                            const_i32(ctx, nir_intrinsic_base(intr)), "");
   } else {
      if (!nir_src_is_const(intr->src[0])) {
         fail(ctx, "a buffer chosen by a variable");
         return;
      }
      entry = nir_src_as_uint(intr->src[0]);
      offset = get_src(ctx, intr->src[1]);
   }
   if (entry < 0 || entry >= (int)ctx->info->num_bindings) {
      fail(ctx, "a buffer that is no binding");
      return;
   }
   ctx->defs[intr->def.index] =
      load_value(ctx, &intr->def, buffer_pointer(ctx, entry, offset),
                 nir_intrinsic_align(intr));
}

/* A 64-bit number as a pointer: what Metal's source writes as a cast to a
 * pointer, and the public compiler as a plain inttoptr. Memory that is only
 * read is in the constant address space, the rest in the device's. */
static LLVMValueRef
address_pointer(struct air_ctx *ctx, nir_src address, bool constant)
{
   LLVMValueRef number = to_int(ctx, get_src(ctx, address));
   if (bit_size_of(number) != 64 || components_of(number) != 1) {
      fail(ctx, "an address that is not one number of 64 bits");
      return LLVMGetUndef(LLVMPointerTypeInContext(ctx->lc, AIR_AS_DEVICE));
   }
   return LLVMBuildIntToPtr(
      ctx->b, number,
      LLVMPointerTypeInContext(ctx->lc,
                               constant ? AIR_AS_CONSTANT : AIR_AS_DEVICE),
      "");
}

static void
emit_store_ssbo(struct air_ctx *ctx, nir_intrinsic_instr *intr)
{
   LLVMValueRef pointer;

   if (intr->intrinsic == nir_intrinsic_store_global) {
      pointer = address_pointer(ctx, intr->src[1], false);
   } else {
      if (!nir_src_is_const(intr->src[1])) {
         fail(ctx, "a buffer chosen by a variable");
         return;
      }
      pointer = buffer_pointer(ctx, nir_src_as_uint(intr->src[1]),
                               get_src(ctx, intr->src[2]));
   }
   LLVMValueRef value = get_src(ctx, intr->src[0]);
   unsigned components = intr->src[0].ssa->num_components;
   unsigned mask = nir_intrinsic_write_mask(intr);
   unsigned bit_size = intr->src[0].ssa->bit_size;

   if (bit_size == 1) {
      value = LLVMBuildZExt(ctx->b, value, vec_type(ctx->i32, components), "");
      bit_size = 32;
   }
   unsigned bytes = bit_size / 8;
   unsigned align = MIN2(nir_intrinsic_align(intr), bytes);

   if (mask == BITFIELD_MASK(components) && components != 3) {
      LLVMSetAlignment(LLVMBuildStore(ctx->b, value, pointer), align);
      return;
   }
   for (unsigned i = 0; i < components; i++) {
      if (!(mask & BITFIELD_BIT(i)))
         continue;
      uint8_t component = i;
      LLVMValueRef store =
         LLVMBuildStore(ctx->b, swizzle(ctx, value, &component, 1),
                        pointer_at(ctx, pointer, i * bytes));
      LLVMSetAlignment(store, align);
   }
}

/* A call that makes no value, in a block of its own that is entered where
 * the condition holds. What follows goes on in a new block. */
static void
emit_discard(struct air_ctx *ctx, LLVMValueRef condition)
{
   LLVMTypeRef type =
      LLVMFunctionType(LLVMVoidTypeInContext(ctx->lc), NULL, 0, false);
   LLVMValueRef function =
      LLVMGetNamedFunction(ctx->mod, "air.discard_fragment");
   if (!function)
      function = LLVMAddFunction(ctx->mod, "air.discard_fragment", type);

   if (!condition) {
      LLVMBuildCall2(ctx->b, type, function, NULL, 0, "");
      return;
   }
   LLVMBasicBlockRef then =
      LLVMAppendBasicBlockInContext(ctx->lc, ctx->fn, "");
   LLVMBasicBlockRef after =
      LLVMAppendBasicBlockInContext(ctx->lc, ctx->fn, "");
   LLVMBuildCondBr(ctx->b, condition, then, after);
   LLVMPositionBuilderAtEnd(ctx->b, then);
   LLVMBuildCall2(ctx->b, type, function, NULL, 0, "");
   LLVMBuildBr(ctx->b, after);
   LLVMPositionBuilderAtEnd(ctx->b, after);
}

static void
emit_derivative(struct air_ctx *ctx, nir_intrinsic_instr *intr,
                const char *name)
{
   LLVMValueRef value = to_float(ctx, get_src(ctx, intr->src[0]));
   ctx->defs[intr->def.index] = air_math(ctx, name, false, true, &value, 1);
}

static void emit_image(struct air_ctx *ctx, nir_intrinsic_instr *intr);

static void
emit_intrinsic(struct air_ctx *ctx, nir_intrinsic_instr *intr)
{
   LLVMValueRef *def =
      nir_intrinsic_infos[intr->intrinsic].has_dest ? &ctx->defs[intr->def.index]
                                                    : NULL;

   switch (intr->intrinsic) {
   case nir_intrinsic_load_input:
      emit_load_input(ctx, intr);
      break;
   case nir_intrinsic_store_output:
      emit_store_output(ctx, intr);
      break;
   case nir_intrinsic_load_ubo:
   case nir_intrinsic_load_ssbo:
   case nir_intrinsic_load_push_constant:
      emit_load_buffer(ctx, intr);
      break;
   case nir_intrinsic_store_ssbo:
   case nir_intrinsic_store_global:
      emit_store_ssbo(ctx, intr);
      break;
   case nir_intrinsic_load_global:
   case nir_intrinsic_load_global_constant:
      *def = load_value(
         ctx, &intr->def,
         address_pointer(ctx, intr->src[0],
                         intr->intrinsic == nir_intrinsic_load_global_constant),
         nir_intrinsic_align(intr));
      break;
   case nir_intrinsic_image_load:
   case nir_intrinsic_image_store:
   case nir_intrinsic_image_size:
      emit_image(ctx, intr);
      break;

   case nir_intrinsic_load_vertex_id:
      *def = sysval(ctx, AIR_SYSVAL_VERTEX_ID);
      break;
   case nir_intrinsic_load_first_vertex:
   case nir_intrinsic_load_base_vertex:
      *def = sysval(ctx, AIR_SYSVAL_BASE_VERTEX);
      break;
   case nir_intrinsic_load_vertex_id_zero_base:
      *def = LLVMBuildSub(ctx->b, sysval(ctx, AIR_SYSVAL_VERTEX_ID),
                          sysval(ctx, AIR_SYSVAL_BASE_VERTEX), "");
      break;
   case nir_intrinsic_load_instance_id:
      /* Metal's number has the base instance in it, as Vulkan's
       * gl_InstanceIndex has. NIR's is without. */
      *def = LLVMBuildSub(ctx->b, sysval(ctx, AIR_SYSVAL_INSTANCE_ID),
                          sysval(ctx, AIR_SYSVAL_BASE_INSTANCE), "");
      break;
   case nir_intrinsic_load_base_instance:
      *def = sysval(ctx, AIR_SYSVAL_BASE_INSTANCE);
      break;
   case nir_intrinsic_load_frag_coord:
      *def = sysval(ctx, AIR_SYSVAL_POSITION);
      break;
   case nir_intrinsic_load_front_face:
      *def = sysval(ctx, AIR_SYSVAL_FRONT_FACING);
      break;
   case nir_intrinsic_load_point_coord:
      *def = sysval(ctx, AIR_SYSVAL_POINT_COORD);
      break;
   case nir_intrinsic_load_sample_id:
      *def = sysval(ctx, AIR_SYSVAL_SAMPLE_ID);
      break;
   case nir_intrinsic_load_sample_mask_in:
      *def = sysval(ctx, AIR_SYSVAL_SAMPLE_MASK_IN);
      break;
   case nir_intrinsic_load_primitive_id:
      *def = sysval(ctx, AIR_SYSVAL_PRIMITIVE_ID);
      break;
   case nir_intrinsic_load_layer_id:
      *def = sysval(ctx, AIR_SYSVAL_LAYER);
      break;
   case nir_intrinsic_load_global_invocation_id:
      *def = sysval(ctx, AIR_SYSVAL_THREAD_POSITION_IN_GRID);
      break;
   case nir_intrinsic_load_local_invocation_id:
      *def = sysval(ctx, AIR_SYSVAL_THREAD_POSITION_IN_THREADGROUP);
      break;
   case nir_intrinsic_load_workgroup_id:
      *def = sysval(ctx, AIR_SYSVAL_THREADGROUP_POSITION_IN_GRID);
      break;
   case nir_intrinsic_load_num_workgroups:
      *def = sysval(ctx, AIR_SYSVAL_THREADGROUPS_PER_GRID);
      break;
   case nir_intrinsic_load_local_invocation_index:
      *def = sysval(ctx, AIR_SYSVAL_THREAD_INDEX_IN_THREADGROUP);
      break;

   case nir_intrinsic_demote:
   case nir_intrinsic_terminate:
      emit_discard(ctx, NULL);
      break;
   case nir_intrinsic_demote_if:
   case nir_intrinsic_terminate_if:
      emit_discard(ctx, get_src(ctx, intr->src[0]));
      break;

   case nir_intrinsic_ddx:
   case nir_intrinsic_ddx_coarse:
   case nir_intrinsic_ddx_fine:
      emit_derivative(ctx, intr, "dfdx");
      break;
   case nir_intrinsic_ddy:
   case nir_intrinsic_ddy_coarse:
   case nir_intrinsic_ddy_fine:
      emit_derivative(ctx, intr, "dfdy");
      break;

   default:
      fail(ctx, "the intrinsic %s", nir_intrinsic_infos[intr->intrinsic].name);
      break;
   }
}

/*
 * Textures.
 *
 * The functions' names and what they take were read off the public
 * compiler's output for every kind of texture and every way of reading one
 * (tools/pvg-shader/probes/tex.metal in the project this was written in):
 *
 *   air.sample_texture_DIM.T(texture, sampler, where, [layer],
 *                            [true, offset], level given, level or bias,
 *                            least level, access)
 *   air.sample_texture_DIM_grad.T(texture, sampler, where, [layer], ddx,
 *                                 ddy, least level, [true, offset], access)
 *   air.read_texture_DIM.T(texture, air.get_read_sampler(), where,
 *                          [face], [layer], [offset], level or sample,
 *                          access)
 *   air.gather_texture_DIM.T(texture, sampler, where, [layer],
 *                            [true, offset], component, access)
 *   air.get_width_texture_DIM(texture, [level])  and its kin
 *
 * A cube has no offset. A depth texture's functions say depth for texture,
 * take a 1 before the place, return one float, and compare where the name
 * says so, with the value to compare against behind the place and the
 * layer. T is v4f32, s.v4i32 or u.v4i32. Access is 0 for a texture that is
 * sampled and 1 for one that is only read, which a multisampled one is.
 */

struct tex_kind {
   /* "2d", "cube_array" and so on. */
   const char *dim;
   /* How many components say where, without the layer. */
   unsigned coords;
   bool array;
   bool cube;
   bool multisample;
   bool depth;
};

static bool
get_tex_kind(struct air_ctx *ctx, nir_tex_instr *tex, struct tex_kind *kind)
{
   memset(kind, 0, sizeof(*kind));
   if (tex->texture_index >= ctx->info->num_bindings) {
      fail(ctx, "a texture that is no binding");
      return false;
   }
   const struct air_binding *binding = &ctx->info->bindings[tex->texture_index];

   kind->array = tex->is_array;
   kind->depth = !strncmp(binding->type_name, "depth", 5) ||
                 strstr(binding->type_name, "<depth") != NULL;
   switch (tex->sampler_dim) {
   case GLSL_SAMPLER_DIM_1D:
      kind->dim = kind->array ? "1d_array" : "1d";
      kind->coords = 1;
      break;
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_RECT:
   case GLSL_SAMPLER_DIM_EXTERNAL:
      kind->dim = kind->array ? "2d_array" : "2d";
      kind->coords = 2;
      break;
   case GLSL_SAMPLER_DIM_3D:
      kind->dim = "3d";
      kind->coords = 3;
      break;
   case GLSL_SAMPLER_DIM_CUBE:
      kind->dim = kind->array ? "cube_array" : "cube";
      kind->coords = 3;
      kind->cube = true;
      break;
   case GLSL_SAMPLER_DIM_MS:
      kind->dim = kind->array ? "2d_ms_array" : "2d_ms";
      kind->coords = 2;
      kind->multisample = true;
      break;
   default:
      fail(ctx, "a texture of dimension %u", tex->sampler_dim);
      return false;
   }
   return true;
}

/* The texture or the sampler itself: the argument, or for an array of them
 * the element that the instruction names. */
static LLVMValueRef
tex_object(struct air_ctx *ctx, unsigned entry, LLVMValueRef element)
{
   const struct air_binding *binding = &ctx->info->bindings[entry];
   LLVMValueRef argument = arg(ctx, ctx->binding_arg[entry]);

   if (binding->count == 1)
      return argument;

   LLVMTypeRef pointer = LLVMPointerTypeInContext(
      ctx->lc,
      binding->kind == AIR_BINDING_TEXTURE ? AIR_AS_DEVICE : AIR_AS_CONSTANT);
   LLVMValueRef indices[] = {
      const_i32(ctx, 0),
      element ? to_int(ctx, element) : const_i32(ctx, 0),
   };
   LLVMValueRef place =
      LLVMBuildGEP2(ctx->b, LLVMArrayType2(pointer, binding->count), argument,
                    indices, 2, "");
   LLVMValueRef object = LLVMBuildLoad2(ctx->b, pointer, place, "");
   LLVMSetAlignment(object, 8);
   return object;
}

struct call_args {
   LLVMValueRef values[16];
   unsigned count;
};

static void
push(struct call_args *args, LLVMValueRef value)
{
   assert(args->count < ARRAY_SIZE(args->values));
   args->values[args->count++] = value;
}

static void
emit_tex(struct air_ctx *ctx, nir_tex_instr *tex)
{
   LLVMValueRef coord = NULL, bias = NULL, lod = NULL, comparator = NULL;
   LLVMValueRef offset = NULL, ddx = NULL, ddy = NULL, sample = NULL;
   LLVMValueRef min_lod = NULL, texture_element = NULL, sampler_element = NULL;
   struct tex_kind kind;

   for (unsigned i = 0; i < tex->num_srcs; i++) {
      LLVMValueRef value = get_src(ctx, tex->src[i].src);
      switch (tex->src[i].src_type) {
      case nir_tex_src_coord:
         coord = value;
         break;
      case nir_tex_src_bias:
         bias = to_float(ctx, value);
         break;
      case nir_tex_src_lod:
         lod = value;
         break;
      case nir_tex_src_comparator:
         comparator = to_float(ctx, value);
         break;
      case nir_tex_src_offset:
         offset = to_int(ctx, value);
         break;
      case nir_tex_src_ddx:
         ddx = to_float(ctx, value);
         break;
      case nir_tex_src_ddy:
         ddy = to_float(ctx, value);
         break;
      case nir_tex_src_ms_index:
         sample = to_int(ctx, value);
         break;
      case nir_tex_src_min_lod:
         min_lod = to_float(ctx, value);
         break;
      case nir_tex_src_texture_offset:
         texture_element = value;
         break;
      case nir_tex_src_sampler_offset:
         sampler_element = value;
         break;
      default:
         fail(ctx, "a texture read with a source of kind %u",
              tex->src[i].src_type);
         return;
      }
   }
   if (!get_tex_kind(ctx, tex, &kind))
      return;

   LLVMValueRef texture =
      tex_object(ctx, tex->texture_index, texture_element);
   const char *prefix = kind.depth ? "depth" : "texture";
   nir_alu_type base = nir_alu_type_get_base_type(tex->dest_type);
   const char *returns_name = kind.depth               ? "f32"
                              : base == nir_type_int   ? "s.v4i32"
                              : base == nir_type_uint  ? "u.v4i32"
                                                       : "v4f32";
   LLVMTypeRef returns_value =
      kind.depth
         ? ctx->f32
         : LLVMVectorType(base == nir_type_float ? ctx->f32 : ctx->i32, 4);
   LLVMValueRef access = const_i32(ctx, kind.multisample ? 1 : 0);
   LLVMValueRef no_offset =
      kind.coords == 1 ? const_i32(ctx, 0)
                       : LLVMConstNull(LLVMVectorType(ctx->i32, kind.coords));
   static const uint8_t first[] = {0, 1, 2, 3};
   struct call_args args = {0};
   char name[96];

   /* How large, how many levels, how many samples: numbers of 32 bits. */
   if (tex->op == nir_texop_txs || tex->op == nir_texop_query_levels ||
       tex->op == nir_texop_texture_samples) {
      static const char *sizes[] = {"width", "height", "depth"};
      LLVMValueRef parts[4];
      unsigned count = 0;
      LLVMValueRef level = lod ? to_int(ctx, lod) : const_i32(ctx, 0);

      if (tex->op == nir_texop_txs) {
         unsigned dims = kind.cube ? 2 : kind.coords;
         for (unsigned i = 0; i < dims; i++) {
            LLVMValueRef with_level[] = {texture, level};
            snprintf(name, sizeof(name), "air.get_%s_%s_%s", sizes[i], prefix,
                     kind.dim);
            parts[count++] = air_call(ctx, name, ctx->i32, with_level,
                                      kind.multisample ? 1 : 2);
         }
         if (kind.array) {
            snprintf(name, sizeof(name), "air.get_array_size_%s_%s", prefix,
                     kind.dim);
            parts[count++] = air_call(ctx, name, ctx->i32, &texture, 1);
         }
      } else {
         snprintf(name, sizeof(name), "air.get_num_%s_%s_%s",
                  tex->op == nir_texop_query_levels ? "mip_levels" : "samples",
                  prefix, kind.dim);
         parts[count++] = air_call(ctx, name, ctx->i32, &texture, 1);
      }
      LLVMValueRef value = parts[0];
      if (tex->def.num_components > 1) {
         value = LLVMGetPoison(LLVMVectorType(ctx->i32, tex->def.num_components));
         for (unsigned i = 0; i < tex->def.num_components; i++)
            value = LLVMBuildInsertElement(
               ctx->b, value, i < count ? parts[i] : const_i32(ctx, 1),
               const_i32(ctx, i), "");
      }
      ctx->defs[tex->def.index] = value;
      return;
   }

   if (!coord) {
      fail(ctx, "a texture read with no coordinate");
      return;
   }

   bool fetch = tex->op == nir_texop_txf || tex->op == nir_texop_txf_ms;
   LLVMValueRef where, layer = NULL;
   if (fetch) {
      coord = to_int(ctx, coord);
      where = swizzle(ctx, coord, first, kind.cube ? 2 : kind.coords);
      if (kind.array) {
         uint8_t last = tex->coord_components - 1;
         layer = swizzle(ctx, coord, &last, 1);
      }
   } else {
      coord = to_float(ctx, coord);
      where = swizzle(ctx, coord, first, kind.coords);
      if (kind.array) {
         /* The layer is the nearest whole number. */
         uint8_t last = tex->coord_components - 1;
         LLVMValueRef rounded = air_math(
            ctx, "rint", true, false,
            (LLVMValueRef[]){swizzle(ctx, coord, &last, 1)}, 1);
         layer = air_convert(ctx, rounded, 'f', 'u', ctx->i32);
      }
   }

   LLVMValueRef sampler = NULL;
   if (fetch) {
      LLVMTypeRef pointer = LLVMPointerTypeInContext(ctx->lc, AIR_AS_CONSTANT);
      sampler = air_call(ctx, "air.get_read_sampler", pointer, NULL, 0);
   } else {
      sampler = tex_object(ctx, tex->sampler_index, sampler_element);
   }

   push(&args, texture);
   push(&args, sampler);
   if (kind.depth)
      push(&args, const_i32(ctx, 1));
   push(&args, where);

   LLVMTypeRef result_members[] = {returns_value, ctx->i8};

   switch (tex->op) {
   case nir_texop_tex:
   case nir_texop_txb:
   case nir_texop_txl:
   case nir_texop_txd: {
      bool grad = tex->op == nir_texop_txd;
      if (layer)
         push(&args, layer);
      if (comparator)
         push(&args, comparator);
      if (grad) {
         push(&args, ddx);
         push(&args, ddy);
         push(&args, min_lod ? min_lod : const_f32(ctx, 0.0));
      }
      if (!kind.cube) {
         push(&args, const_bool(ctx, true));
         push(&args, offset ? offset : no_offset);
      }
      if (!grad) {
         push(&args, const_bool(ctx, lod != NULL));
         push(&args, lod    ? to_float(ctx, lod)
                     : bias ? bias
                            : const_f32(ctx, 0.0));
         push(&args, min_lod ? min_lod : const_f32(ctx, 0.0));
      }
      push(&args, access);
      snprintf(name, sizeof(name), "air.sample_%s%s_%s%s.%s",
               comparator ? "compare_" : "", prefix, kind.dim,
               grad ? "_grad" : "", returns_name);
      break;
   }
   case nir_texop_txf:
   case nir_texop_txf_ms:
      if (kind.cube) {
         /* A cube is read by a place on a face. */
         uint8_t face = 2;
         push(&args, swizzle(ctx, coord, &face, 1));
      }
      if (layer)
         push(&args, layer);
      if (!kind.cube && !kind.multisample && kind.coords > 1)
         push(&args, offset ? offset : no_offset);
      push(&args, kind.multisample
                     ? (sample ? sample : const_i32(ctx, 0))
                     : (lod ? to_int(ctx, lod) : const_i32(ctx, 0)));
      push(&args, access);
      snprintf(name, sizeof(name), "air.read_%s_%s.%s", prefix, kind.dim,
               returns_name);
      break;
   case nir_texop_tg4:
      if (layer)
         push(&args, layer);
      if (comparator)
         push(&args, comparator);
      if (!kind.cube) {
         push(&args, const_bool(ctx, true));
         push(&args, offset ? offset : no_offset);
      }
      /* Which component is gathered; a depth texture has one. */
      if (!kind.depth)
         push(&args, const_i32(ctx, tex->component));
      push(&args, access);
      result_members[0] = LLVMVectorType(
         base == nir_type_float || kind.depth ? ctx->f32 : ctx->i32, 4);
      snprintf(name, sizeof(name), "air.gather_%s%s_%s.%s",
               comparator ? "compare_" : "", prefix, kind.dim,
               kind.depth && !comparator ? "v4f32" : returns_name);
      break;
   case nir_texop_lod: {
      /* The level that would be read, and the level before it is held to
       * the texture's levels. */
      LLVMValueRef both[2];
      push(&args, access);
      for (unsigned i = 0; i < 2; i++) {
         snprintf(name, sizeof(name), "air.calculate_%s_lod_%s_%s",
                  i ? "unclamped" : "clamped", prefix, kind.dim);
         both[i] = air_call(ctx, name, ctx->f32, args.values, args.count);
      }
      LLVMValueRef value = LLVMGetPoison(LLVMVectorType(ctx->f32, 2));
      for (unsigned i = 0; i < 2; i++)
         value = LLVMBuildInsertElement(ctx->b, value, both[i],
                                        const_i32(ctx, i), "");
      ctx->defs[tex->def.index] = value;
      return;
   }
   default:
      fail(ctx, "the texture operation %u", tex->op);
      return;
   }

   LLVMTypeRef returns =
      LLVMStructTypeInContext(ctx->lc, result_members, 2, false);
   LLVMValueRef call =
      air_call(ctx, name, returns, args.values, args.count);
   /* What is read, and a byte beside it that says nothing here. */
   LLVMValueRef value = LLVMBuildExtractValue(ctx->b, call, 0, "");

   unsigned have = components_of(value);
   if (have == 1 && tex->def.num_components > 1) {
      /* A depth texture read as a colour: the depth, then 0, 0 and 1. */
      LLVMValueRef wide = LLVMConstVector(
         (LLVMValueRef[]){const_f32(ctx, 0.0), const_f32(ctx, 0.0),
                          const_f32(ctx, 0.0), const_f32(ctx, 1.0)},
         4);
      wide = LLVMBuildInsertElement(ctx->b, wide, value, const_i32(ctx, 0), "");
      value = swizzle(ctx, wide, first, tex->def.num_components);
   } else if (tex->def.num_components < have) {
      value = swizzle(ctx, value, first, tex->def.num_components);
   }
   ctx->defs[tex->def.index] = value;
}

/*
 * Storage images: textures read and written in place.
 *
 *   air.read_texture_DIM.T(texture, air.get_read_sampler(), where, [face],
 *                          [layer], [offset], level, access)
 *   air.write_texture_DIM.T(texture, where, [face], [layer], value, level,
 *                           access)
 *
 * with access 1 for a texture that is read, 2 written, 3 both.
 */

static void
emit_image(struct air_ctx *ctx, nir_intrinsic_instr *intr)
{
   if (!nir_src_is_const(intr->src[0])) {
      fail(ctx, "a storage image chosen by a variable");
      return;
   }
   unsigned entry = nir_src_as_uint(intr->src[0]);
   const struct air_binding *binding = &ctx->info->bindings[entry];
   LLVMValueRef texture = arg(ctx, ctx->binding_arg[entry]);
   bool array = nir_intrinsic_image_array(intr);
   bool cube = false;
   unsigned coords;
   const char *dim;

   switch (nir_intrinsic_image_dim(intr)) {
   case GLSL_SAMPLER_DIM_1D:
      dim = array ? "1d_array" : "1d";
      coords = 1;
      break;
   case GLSL_SAMPLER_DIM_2D:
   case GLSL_SAMPLER_DIM_RECT:
      dim = array ? "2d_array" : "2d";
      coords = 2;
      break;
   case GLSL_SAMPLER_DIM_3D:
      dim = "3d";
      coords = 3;
      break;
   case GLSL_SAMPLER_DIM_CUBE:
      dim = array ? "cube_array" : "cube";
      coords = 2;
      cube = true;
      break;
   default:
      fail(ctx, "a storage image of dimension %u",
           nir_intrinsic_image_dim(intr));
      return;
   }
   LLVMValueRef access = const_i32(
      ctx, strstr(binding->type_name, ", read>")    ? 1
           : strstr(binding->type_name, ", write>") ? 2
                                                    : 3);
   static const uint8_t first[] = {0, 1, 2, 3};
   struct call_args args = {0};
   char name[96];

   if (intr->intrinsic == nir_intrinsic_image_size) {
      static const char *sizes[] = {"width", "height", "depth"};
      LLVMValueRef parts[4];
      unsigned count = 0;
      LLVMValueRef with_level[] = {texture,
                                   to_int(ctx, get_src(ctx, intr->src[1]))};
      for (unsigned i = 0; i < coords; i++) {
         snprintf(name, sizeof(name), "air.get_%s_texture_%s", sizes[i], dim);
         parts[count++] = air_call(ctx, name, ctx->i32, with_level, 2);
      }
      if (array) {
         snprintf(name, sizeof(name), "air.get_array_size_texture_%s", dim);
         parts[count++] = air_call(ctx, name, ctx->i32, &texture, 1);
      }
      LLVMValueRef value = parts[0];
      if (intr->def.num_components > 1) {
         value =
            LLVMGetPoison(LLVMVectorType(ctx->i32, intr->def.num_components));
         for (unsigned i = 0; i < intr->def.num_components; i++)
            value = LLVMBuildInsertElement(
               ctx->b, value, i < count ? parts[i] : const_i32(ctx, 1),
               const_i32(ctx, i), "");
      }
      ctx->defs[intr->def.index] = value;
      return;
   }

   LLVMValueRef coord = to_int(ctx, get_src(ctx, intr->src[1]));
   bool store = intr->intrinsic == nir_intrinsic_image_store;
   nir_alu_type base = nir_alu_type_get_base_type(
      store ? nir_intrinsic_src_type(intr) : nir_intrinsic_dest_type(intr));
   const char *returns_name = base == nir_type_int    ? "s.v4i32"
                              : base == nir_type_uint ? "u.v4i32"
                                                      : "v4f32";
   LLVMTypeRef value_type =
      LLVMVectorType(base == nir_type_float ? ctx->f32 : ctx->i32, 4);

   push(&args, texture);
   if (!store) {
      LLVMTypeRef pointer = LLVMPointerTypeInContext(ctx->lc, AIR_AS_CONSTANT);
      push(&args, air_call(ctx, "air.get_read_sampler", pointer, NULL, 0));
   }
   push(&args, swizzle(ctx, coord, first, coords));
   if (cube) {
      /* NIR's third coordinate is the face, or six times the layer and
       * the face. */
      uint8_t third = 2;
      LLVMValueRef face = swizzle(ctx, coord, &third, 1);
      if (array) {
         push(&args, LLVMBuildURem(ctx->b, face, const_i32(ctx, 6), ""));
         push(&args, LLVMBuildUDiv(ctx->b, face, const_i32(ctx, 6), ""));
      } else {
         push(&args, face);
      }
   } else if (array) {
      uint8_t last = coords;
      push(&args, swizzle(ctx, coord, &last, 1));
   }

   if (store) {
      LLVMValueRef value = get_src(ctx, intr->src[3]);
      value = base == nir_type_float ? to_float(ctx, value)
                                     : to_int(ctx, value);
      if (components_of(value) != 4) {
         fail(ctx, "a storage image written with fewer than four components");
         return;
      }
      push(&args, value);
      push(&args, to_int(ctx, get_src(ctx, intr->src[4])));
      push(&args, access);
      snprintf(name, sizeof(name), "air.write_texture_%s.%s", dim,
               returns_name);
      air_call(ctx, name, LLVMVoidTypeInContext(ctx->lc), args.values,
               args.count);
      return;
   }

   if (!cube && coords > 1)
      push(&args, LLVMConstNull(LLVMVectorType(ctx->i32, coords)));
   push(&args, to_int(ctx, get_src(ctx, intr->src[3])));
   push(&args, access);
   snprintf(name, sizeof(name), "air.read_texture_%s.%s", dim, returns_name);
   LLVMTypeRef members[] = {value_type, ctx->i8};
   LLVMValueRef call =
      air_call(ctx, name, LLVMStructTypeInContext(ctx->lc, members, 2, false),
               args.values, args.count);
   LLVMValueRef value = LLVMBuildExtractValue(ctx->b, call, 0, "");
   if (intr->def.num_components < 4)
      value = swizzle(ctx, value, first, intr->def.num_components);
   ctx->defs[intr->def.index] = value;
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

   for (unsigned location = 0; location < AIR_IO_SLOTS; location++)
      ctx->input_arg[location] = -1;
   if (ctx->nir->info.stage == MESA_SHADER_COMPUTE)
      return;

   air_gather_io(ctx->nir, nir_var_shader_in, ctx->inputs);
   for (unsigned location = 0; location < AIR_IO_SLOTS; location++) {
      const struct air_io_slot *slot = &ctx->inputs[location];
      struct md_list md = {.count = 1};
      char type_name[16], user[32];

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
      } else if (location == VARYING_SLOT_PRIMITIVE_ID) {
         md_add_string(ctx, &md, "air.primitive_id");
      } else if (location == VARYING_SLOT_LAYER) {
         md_add_string(ctx, &md, "air.render_target_array_index");
      } else {
         if (location < VARYING_SLOT_VAR0) {
            fail(ctx, "the fragment input %s",
                 gl_varying_slot_name_for_stage(location,
                                                MESA_SHADER_FRAGMENT));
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

/* Which of the function's extra arguments an intrinsic reads. */
static void
sysvals_of(nir_intrinsic_op op, bool need[AIR_NUM_SYSVALS])
{
   switch (op) {
   case nir_intrinsic_load_vertex_id:
      need[AIR_SYSVAL_VERTEX_ID] = true;
      break;
   case nir_intrinsic_load_vertex_id_zero_base:
      need[AIR_SYSVAL_VERTEX_ID] = true;
      need[AIR_SYSVAL_BASE_VERTEX] = true;
      break;
   case nir_intrinsic_load_first_vertex:
   case nir_intrinsic_load_base_vertex:
      need[AIR_SYSVAL_BASE_VERTEX] = true;
      break;
   case nir_intrinsic_load_instance_id:
      need[AIR_SYSVAL_INSTANCE_ID] = true;
      need[AIR_SYSVAL_BASE_INSTANCE] = true;
      break;
   case nir_intrinsic_load_base_instance:
      need[AIR_SYSVAL_BASE_INSTANCE] = true;
      break;
   case nir_intrinsic_load_frag_coord:
      need[AIR_SYSVAL_POSITION] = true;
      break;
   case nir_intrinsic_load_front_face:
      need[AIR_SYSVAL_FRONT_FACING] = true;
      break;
   case nir_intrinsic_load_point_coord:
      need[AIR_SYSVAL_POINT_COORD] = true;
      break;
   case nir_intrinsic_load_sample_id:
      need[AIR_SYSVAL_SAMPLE_ID] = true;
      break;
   case nir_intrinsic_load_sample_mask_in:
      need[AIR_SYSVAL_SAMPLE_MASK_IN] = true;
      break;
   case nir_intrinsic_load_primitive_id:
      need[AIR_SYSVAL_PRIMITIVE_ID] = true;
      break;
   case nir_intrinsic_load_layer_id:
      need[AIR_SYSVAL_LAYER] = true;
      break;
   case nir_intrinsic_load_global_invocation_id:
      need[AIR_SYSVAL_THREAD_POSITION_IN_GRID] = true;
      break;
   case nir_intrinsic_load_local_invocation_id:
      need[AIR_SYSVAL_THREAD_POSITION_IN_THREADGROUP] = true;
      break;
   case nir_intrinsic_load_workgroup_id:
      need[AIR_SYSVAL_THREADGROUP_POSITION_IN_GRID] = true;
      break;
   case nir_intrinsic_load_num_workgroups:
      need[AIR_SYSVAL_THREADGROUPS_PER_GRID] = true;
      break;
   case nir_intrinsic_load_local_invocation_index:
      need[AIR_SYSVAL_THREAD_INDEX_IN_THREADGROUP] = true;
      break;
   default:
      break;
   }
}

static void
add_system_values(struct air_ctx *ctx)
{
   bool need[AIR_NUM_SYSVALS] = {0};

   nir_foreach_block(block, nir_shader_get_entrypoint(ctx->nir)) {
      nir_foreach_instr(instr, block) {
         if (instr->type == nir_instr_type_intrinsic)
            sysvals_of(nir_instr_as_intrinsic(instr)->intrinsic, need);
      }
   }

   for (unsigned i = 0; i < AIR_NUM_SYSVALS; i++) {
      struct md_list md = {.count = 1};
      LLVMTypeRef type;

      ctx->sysval_arg[i] = -1;
      if (!need[i])
         continue;
      md_add_string(ctx, &md, air_sysvals[i].word);
      if (i == AIR_SYSVAL_POSITION) {
         md_add_string(ctx, &md, "air.center");
         md_add_string(ctx, &md, "air.no_perspective");
         type = LLVMVectorType(ctx->f32, 4);
      } else if (i == AIR_SYSVAL_POINT_COORD) {
         type = LLVMVectorType(ctx->f32, 2);
      } else if (i == AIR_SYSVAL_FRONT_FACING) {
         type = ctx->i1;
      } else {
         type = vec_type(ctx->i32, air_sysvals[i].components);
      }
      md_add_type_and_name(ctx, &md, air_sysvals[i].type_name,
                           air_sysvals[i].name);
      ctx->sysval_arg[i] = add_arg(ctx, type, &md);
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
   nir_variable_mode modes = binding->push_constants
                                ? nir_var_mem_push_const
                                : nir_var_mem_ubo | nir_var_mem_ssbo;
   nir_foreach_variable_with_modes(var, nir, modes) {
      if (binding->push_constants ||
          (var->data.descriptor_set == binding->set &&
           var->data.binding == binding->binding))
         return glsl_without_array(var->type);
   }
   return NULL;
}

/* The parameter attribute byval with its type: an array of textures or of
 * samplers is handed over as a pointer to a copy of the array. */
static void
set_byval(struct air_ctx *ctx, unsigned index, LLVMTypeRef type)
{
   unsigned kind = LLVMGetEnumAttributeKindForName("byval", 5);
   LLVMAddAttributeAtIndex(ctx->fn, index + 1,
                           LLVMCreateTypeAttribute(ctx->lc, kind, type));
}

static LLVMTypeRef
binding_array_type(struct air_ctx *ctx, const struct air_binding *binding)
{
   LLVMTypeRef pointer = LLVMPointerTypeInContext(
      ctx->lc,
      binding->kind == AIR_BINDING_TEXTURE ? AIR_AS_DEVICE : AIR_AS_CONSTANT);
   return LLVMArrayType2(pointer, binding->count);
}

static void
add_bindings(struct air_ctx *ctx)
{
   for (unsigned i = 0; i < ctx->info->num_bindings; i++) {
      const struct air_binding *binding = &ctx->info->bindings[i];
      struct md_list md = {.count = 1};
      char array_name[80];
      const char *type_name = binding->type_name;
      LLVMTypeRef type;

      if (binding->count > 1) {
         snprintf(array_name, sizeof(array_name), "array<%s, %u>",
                  binding->type_name, binding->count);
         type_name = array_name;
      }

      switch (binding->kind) {
      case AIR_BINDING_BUFFER: {
         unsigned address_space =
            binding->written ? AIR_AS_DEVICE : AIR_AS_CONSTANT;
         const struct glsl_type *block = block_type(ctx->nir, binding);
         LLVMMetadataRef members =
            block ? struct_type_info(ctx, block) : NULL;

         md_add_string(ctx, &md, "air.buffer");
         if (!binding->written) {
            md_add_string(ctx, &md, "air.buffer_size");
            md_add_i32(ctx, &md, binding->size);
         }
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
         md_add_type_and_name(ctx, &md, type_name, binding->name);
         type = LLVMPointerTypeInContext(ctx->lc, address_space);
         break;
      }
      case AIR_BINDING_TEXTURE:
         /* The slot, and how many slots from there. */
         md_add_string(ctx, &md, "air.texture");
         md_add_string(ctx, &md, "air.location_index");
         md_add_i32(ctx, &md, binding->slot);
         md_add_i32(ctx, &md, binding->count);
         md_add_string(ctx, &md,
                       strstr(binding->type_name, ", read>")    ? "air.read"
                       : strstr(binding->type_name, ", write>") ? "air.write"
                       : strstr(binding->type_name, ", read_write>")
                          ? "air.read_write"
                          : "air.sample");
         md_add_type_and_name(ctx, &md, type_name, binding->name);
         type = LLVMPointerTypeInContext(ctx->lc, AIR_AS_DEVICE);
         break;
      default:
         md_add_string(ctx, &md, "air.sampler");
         md_add_string(ctx, &md, "air.location_index");
         md_add_i32(ctx, &md, binding->slot);
         md_add_i32(ctx, &md, binding->count);
         md_add_type_and_name(ctx, &md, type_name, binding->name);
         type = LLVMPointerTypeInContext(ctx->lc, AIR_AS_CONSTANT);
         break;
      }
      /* An array is a pointer, in no address space of the dialect's, to
       * the array of the textures' or samplers' pointers. */
      if (binding->count > 1)
         type = LLVMPointerTypeInContext(ctx->lc, 0);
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
   if (ctx->nir->info.stage == MESA_SHADER_COMPUTE)
      return;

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
      struct air_io_slot *slot = &ctx->outputs[location];
      struct md_list md = {0};
      char user[32];

      if (!slot->used)
         continue;

      if (ctx->nir->info.stage == MESA_SHADER_VERTEX) {
         if (location == VARYING_SLOT_POS) {
            md_add_string(ctx, &md, "air.position");
         } else if (location == VARYING_SLOT_PSIZ) {
            md_add_string(ctx, &md, "air.point_size");
         } else if (location == VARYING_SLOT_LAYER) {
            slot->base_type = nir_type_uint;
            md_add_string(ctx, &md, "air.render_target_array_index");
         } else if (location == VARYING_SLOT_VIEWPORT) {
            slot->base_type = nir_type_uint;
            md_add_string(ctx, &md, "air.viewport_array_index");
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
            /* The attachment's index, and which source of a blend. */
            md_add_string(ctx, &md, "air.render_target");
            md_add_i32(ctx, &md, location - FRAG_RESULT_DATA0);
            md_add_i32(ctx, &md, 0);
         } else if (location >= FRAG_RESULT_DATA0 + AIR_DUAL_SOURCE &&
                    location <= FRAG_RESULT_DATA7 + AIR_DUAL_SOURCE) {
            md_add_string(ctx, &md, "air.render_target");
            md_add_i32(ctx, &md,
                       location - FRAG_RESULT_DATA0 - AIR_DUAL_SOURCE);
            md_add_i32(ctx, &md, 1);
         } else if (location == FRAG_RESULT_DEPTH) {
            enum gl_frag_depth_layout layout = ctx->nir->info.fs.depth_layout;
            md_add_string(ctx, &md, "air.depth");
            md_add_string(ctx, &md, "air.depth_qualifier");
            md_add_string(ctx, &md,
                          layout == FRAG_DEPTH_LAYOUT_GREATER ? "air.greater"
                          : layout == FRAG_DEPTH_LAYOUT_LESS  ? "air.less"
                                                              : "air.any");
         } else if (location == FRAG_RESULT_SAMPLE_MASK) {
            slot->base_type = nir_type_uint;
            md_add_string(ctx, &md, "air.sample_mask");
         } else {
            fail(ctx, "the fragment output %s",
                 gl_frag_result_name(location));
            continue;
         }
      }
      add_result(ctx, location, &md, NULL);
   }
}

/*
 * Blocks. NIR's control flow is structured, and each of its blocks knows
 * what follows it, so every block becomes one of LLVM's and ends in the
 * branch that NIR's successors say.
 */

static void
emit_phi(struct air_ctx *ctx, nir_phi_instr *phi)
{
   LLVMTypeRef element = def_is_float(&phi->def) && phi->def.bit_size >= 16 &&
                         phi->def.bit_size <= 32
                            ? float_type(ctx, phi->def.bit_size)
                            : int_type(ctx, phi->def.bit_size);
   LLVMValueRef value = LLVMBuildPhi(
      ctx->b, vec_type(element, phi->def.num_components), "");

   ctx->defs[phi->def.index] = value;
   ctx->phis[ctx->num_phis].phi = phi;
   ctx->phis[ctx->num_phis].value = value;
   ctx->num_phis++;
}

static void
fill_phis(struct air_ctx *ctx)
{
   for (unsigned i = 0; i < ctx->num_phis; i++) {
      LLVMValueRef phi = ctx->phis[i].value;

      nir_foreach_phi_src(src, ctx->phis[i].phi) {
         LLVMBasicBlockRef from = ctx->block_end[src->pred->index];
         LLVMValueRef value = ctx->defs[src->src.ssa->index];
         if (!value || !from) {
            fail(ctx, "a phi whose source was not written");
            return;
         }
         /* A cast, if the source was made as the other kind of type, goes
          * to the end of the block it comes from. */
         LLVMPositionBuilderBefore(ctx->b, LLVMGetBasicBlockTerminator(from));
         value = to_kind_of(ctx, value, phi);
         LLVMAddIncoming(phi, &value, &from, 1);
      }
   }
}

static void emit_return(struct air_ctx *ctx);
static bool is_one_element_vector(LLVMValueRef value);
static LLVMValueRef spell_out(struct air_ctx *ctx, LLVMValueRef value);

static void
emit_block(struct air_ctx *ctx, nir_block *block)
{
   nir_function_impl *impl = nir_cf_node_get_function(&block->cf_node);
   nir_jump_instr *jump = NULL;

   LLVMPositionBuilderAtEnd(ctx->b, ctx->block_start[block->index]);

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
      case nir_instr_type_phi:
         emit_phi(ctx, nir_instr_as_phi(instr));
         break;
      case nir_instr_type_jump:
         jump = nir_instr_as_jump(instr);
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

   nir_if *following = nir_block_get_following_if(block);
   if (jump && jump->type != nir_jump_break &&
       jump->type != nir_jump_continue) {
      fail(ctx, "a jump that is neither break nor continue");
   } else if (block == ctx->return_block) {
      emit_return(ctx);
   } else if (!jump && following) {
      LLVMBuildCondBr(ctx->b, get_src(ctx, following->condition),
                      ctx->block_start[block->successors[0]->index],
                      ctx->block_start[block->successors[1]->index]);
   } else if (block->successors[0] && block->successors[0] != impl->end_block) {
      LLVMBuildBr(ctx->b, ctx->block_start[block->successors[0]->index]);
   } else {
      fail(ctx, "a block that ends the function early");
   }
   ctx->block_end[block->index] = LLVMGetInsertBlock(ctx->b);
}

static void
emit_return(struct air_ctx *ctx)
{
   if (!ctx->num_results) {
      LLVMBuildRetVoid(ctx->b);
      return;
   }
   LLVMTypeRef returns = LLVMGetReturnType(LLVMGlobalGetValueType(ctx->fn));
   LLVMValueRef whole = LLVMGetUndef(returns);
   for (unsigned i = 0; i < ctx->num_results; i++) {
      LLVMValueRef part = ctx->results[i].value;
      if (ctx->options->flip_y &&
          ctx->nir->info.stage == MESA_SHADER_VERTEX &&
          ctx->results[i].location == VARYING_SLOT_POS) {
         LLVMValueRef one = const_i32(ctx, 1);
         LLVMValueRef y = LLVMBuildExtractElement(ctx->b, part, one, "");
         part = LLVMBuildInsertElement(ctx->b, part,
                                       LLVMBuildFNeg(ctx->b, y, ""), one, "");
      }
      /* Before the builder folds it into a constant struct. */
      if (LLVMIsAConstantFP(part) && is_one_element_vector(part))
         part = spell_out(ctx, part);
      whole = LLVMBuildInsertValue(ctx->b, whole, part, i, "");
   }
   LLVMBuildRet(ctx->b, whole);
}

/*
 * Vectors of equal floats.
 *
 * LLVM 23 keeps a float vector whose elements are all equal as one float
 * constant of vector type and writes it to bitcode in a form of its own,
 * where older LLVMs wrote every element. Metal's reader takes that form
 * without complaint and reads another value: a fragment function that
 * returns four times 0.5 draws black. So no such constant may reach the
 * bitcode. Each is written as an instruction, a bitcast from a vector of
 * twice as many integers of half the width, which LLVM's builder does not
 * fold and which every reader knows. Equal integers are still written
 * element by element, unless LLVM is told otherwise; the check below says
 * if that changes.
 */

/* All zeroes is written as the null record that every reader knows. */
static bool
is_one_element_vector(LLVMValueRef value)
{
   return LLVMGetTypeKind(LLVMTypeOf(value)) == LLVMVectorTypeKind &&
          (LLVMIsAConstantFP(value) || LLVMIsAConstantInt(value)) &&
          !LLVMIsNull(value);
}

/* At the builder's place: the same vector as an instruction. */
static LLVMValueRef
spell_out(struct air_ctx *ctx, LLVMValueRef value)
{
   LLVMTypeRef type = LLVMTypeOf(value);
   LLVMTypeRef element = LLVMGetElementType(type);
   unsigned components = LLVMGetVectorSize(type);
   unsigned bit_size = LLVMGetTypeKind(element) == LLVMHalfTypeKind ? 16 : 32;
   LLVMBool loses;

   /* The element's bits, through a scalar of its type. */
   LLVMValueRef scalar =
      LLVMConstReal(element, LLVMConstRealGetDouble(value, &loses));
   uint64_t bits = LLVMConstIntGetZExtValue(
      LLVMConstBitCast(scalar, int_type(ctx, bit_size)));

   LLVMTypeRef half = int_type(ctx, bit_size / 2);
   LLVMValueRef halves[2 * NIR_MAX_VEC_COMPONENTS];
   for (unsigned i = 0; i < components; i++) {
      halves[2 * i] =
         LLVMConstInt(half, bits & BITFIELD64_MASK(bit_size / 2), false);
      halves[2 * i + 1] = LLVMConstInt(half, bits >> (bit_size / 2), false);
   }
   return LLVMBuildBitCast(ctx->b, LLVMConstVector(halves, 2 * components),
                           type, "");
}

static void
spell_out_equal_floats(struct air_ctx *ctx)
{
   for (LLVMBasicBlockRef block = LLVMGetFirstBasicBlock(ctx->fn); block;
        block = LLVMGetNextBasicBlock(block)) {
      LLVMValueRef next;
      for (LLVMValueRef instr = LLVMGetFirstInstruction(block); instr;
           instr = next) {
         next = LLVMGetNextInstruction(instr);
         bool phi = LLVMIsAPHINode(instr) != NULL;
         unsigned count = phi ? LLVMCountIncoming(instr)
                              : (unsigned)LLVMGetNumOperands(instr);

         for (unsigned i = 0; i < count; i++) {
            LLVMValueRef operand = phi ? LLVMGetIncomingValue(instr, i)
                                       : LLVMGetOperand(instr, i);
            if (!operand || !LLVMIsAConstantFP(operand) ||
                !is_one_element_vector(operand))
               continue;
            /* A phi's value is made where it comes from. */
            if (phi)
               LLVMPositionBuilderBefore(
                  ctx->b, LLVMGetBasicBlockTerminator(
                             LLVMGetIncomingBlock(instr, i)));
            else
               LLVMPositionBuilderBefore(ctx->b, instr);
            LLVMSetOperand(instr, i, spell_out(ctx, operand));
         }
      }
   }
}

/* Whether a constant holds a vector kept as one element, however deep. */
static bool
holds_one_element_vector(LLVMValueRef value, unsigned depth)
{
   if (!LLVMIsAConstant(value) || LLVMIsAGlobalValue(value) || depth > 4)
      return false;
   if (is_one_element_vector(value))
      return true;
   if (LLVMIsAConstantStruct(value) || LLVMIsAConstantArray(value) ||
       LLVMIsAConstantVector(value) || LLVMIsAConstantExpr(value)) {
      for (int i = 0; i < LLVMGetNumOperands(value); i++) {
         if (holds_one_element_vector(LLVMGetOperand(value, i), depth + 1))
            return true;
      }
   }
   return false;
}

static void
check_equal_elements(struct air_ctx *ctx)
{
   for (LLVMBasicBlockRef block = LLVMGetFirstBasicBlock(ctx->fn); block;
        block = LLVMGetNextBasicBlock(block)) {
      for (LLVMValueRef instr = LLVMGetFirstInstruction(block); instr;
           instr = LLVMGetNextInstruction(instr)) {
         for (int i = 0; i < LLVMGetNumOperands(instr); i++) {
            if (holds_one_element_vector(LLVMGetOperand(instr, i), 0)) {
               char *printed = LLVMPrintValueToString(instr);
               fail(ctx, "LLVM kept a vector of equal elements as one "
                         "element, which Metal reads wrongly:%s", printed);
               LLVMDisposeMessage(printed);
               return;
            }
         }
      }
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
            ctx->nir->info.stage == MESA_SHADER_VERTEX     ? "air.vertex"
            : ctx->nir->info.stage == MESA_SHADER_FRAGMENT ? "air.fragment"
                                                           : "air.kernel",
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

   nir_metadata_require(impl, nir_metadata_block_index);
   nir_index_ssa_defs(impl);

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
   for (unsigned i = 0; i < info->num_bindings; i++) {
      if (info->bindings[i].count > 1)
         set_byval(&ctx, ctx.binding_arg[i],
                   binding_array_type(&ctx, &info->bindings[i]));
   }

   ctx.defs = calloc(impl->ssa_alloc, sizeof(ctx.defs[0]));
   ctx.block_start = calloc(impl->num_blocks + 1, sizeof(ctx.block_start[0]));
   ctx.block_end = calloc(impl->num_blocks + 1, sizeof(ctx.block_end[0]));
   unsigned phi_count = 0;
   nir_foreach_block(block, impl) {
      ctx.block_start[block->index] =
         LLVMAppendBasicBlockInContext(ctx.lc, ctx.fn, "");
      nir_foreach_phi(phi, block)
         phi_count++;
      /* Where the function ends: the block that leads to NIR's end block.
       * With the returns lowered there is one. */
      if (block->successors[0] == impl->end_block)
         ctx.return_block = block;
   }
   ctx.phis = calloc(phi_count + 1, sizeof(ctx.phis[0]));

   if (!ctx.error) {
      nir_foreach_block(block, impl) {
         emit_block(&ctx, block);
         if (ctx.error)
            break;
      }
   }
   if (!ctx.error)
      fill_phis(&ctx);
   if (!ctx.error) {
      spell_out_equal_floats(&ctx);
      check_equal_elements(&ctx);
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

   free(ctx.phis);
   free(ctx.block_start);
   free(ctx.block_end);
   free(ctx.defs);
   LLVMDisposeBuilder(ctx.b);
   LLVMDisposeModule(ctx.mod);
   LLVMContextDispose(ctx.lc);

   *error = ctx.error;
   return !ctx.error;
}
