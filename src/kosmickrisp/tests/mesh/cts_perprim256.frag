// SPDX-License-Identifier: MIT
#version 460
#extension GL_EXT_mesh_shader : require
layout(location = 0) in vec4 v_col;
layout(location = 1) perprimitiveEXT flat in uvec4 p_tag;
layout(location = 0) out vec4 out_colour;
void main() {
   if (p_tag == uvec4(17u, 29u, 43u, 59u))
      out_colour = v_col;
   else
      out_colour = vec4(1.0, 0.0, 1.0, 1.0);
}
