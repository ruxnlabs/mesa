// SPDX-License-Identifier: MIT
#version 460
#extension GL_EXT_mesh_shader : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
layout(location = 0) in f16vec4 v_h4;
layout(location = 1) flat in i16vec2 v_i2;
layout(location = 2) perprimitiveEXT flat in uint16_t p_u1;
layout(location = 0) out vec4 out_colour;
void main() {
   if (v_i2 == i16vec2(int16_t(-13s), int16_t(42s)) && p_u1 == uint16_t(1234us))
      out_colour = vec4(v_h4);
   else
      out_colour = vec4(1.0, 0.0, 1.0, 1.0);
}
