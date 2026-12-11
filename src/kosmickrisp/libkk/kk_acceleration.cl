/*
 * Copyright 2026 Guesthouse contributors
 * SPDX-License-Identifier: MIT
 */
#include "compiler/libcl/libcl_vk.h"

/* Convert at execution time. Vulkan permits the previous dispatch to produce
 * both the instances and their BLAS addresses. The first word at every AS
 * device address is its Metal resource ID, published by its build. */
KERNEL(32)
libkk_as_instances(global uint *out, global const uchar *input, uint pointers,
                   uint count, global ulong *header, ulong resource)
{
   uint i = cl_global_id.x;
   if (i == 0)
      *header = resource;
   if (i >= count)
      return;
   global const uint *src = pointers ? (global const uint *)((global const ulong *)input)[i]
                                     : (global const uint *)(input + 64 * i);
   out += 18 * i;
   for (uint c = 0; c < 4; c++)
      for (uint r = 0; r < 3; r++)
         out[3 * c + r] = src[4 * r + c];
   out[12] = (src[13] >> 24) & 15;
   out[13] = src[12] >> 24;
   out[14] = src[13] & 0x00ffffff;
   out[15] = src[12] & 0x00ffffff;
   ulong child = ((global const ulong *)src)[7];
   ((global ulong *)out)[8] = child ? *(global const ulong *)child : 0;
}

KERNEL(32)
libkk_as_geometry(global float *out, global const uchar *input,
                  global const uchar *indices, uint index_bytes, ulong stride,
                  uint first_vertex, global const float *matrix, uint boxes,
                  uint count, global ulong *header, ulong resource)
{
   uint i = cl_global_id.x;
   if (i == 0)
      *header = resource;
   if (i >= count)
      return;
   if (boxes) {
      global const float *src = (global const float *)(input + i * stride);
      for (uint j = 0; j < 6; j++)
         out[6 * i + j] = src[j];
      return;
   }
   for (uint v = 0; v < 3; v++) {
      uint n = 3 * i + v;
      uint idx = index_bytes == 2 ? ((global const ushort *)indices)[n]
                 : index_bytes == 4 ? ((global const uint *)indices)[n] : n;
      global const float *src = (global const float *)(input + (idx + (ulong)first_vertex) * stride);
      for (uint j = 0; j < 3; j++) {
         out[3 * n + j] = matrix ? matrix[4*j] * src[0] + matrix[4*j+1] * src[1] +
                                   matrix[4*j+2] * src[2] + matrix[4*j+3] : src[j];
      }
   }
}
