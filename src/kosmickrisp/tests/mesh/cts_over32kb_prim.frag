// SPDX-License-Identifier: MIT
#version 460
#extension GL_EXT_mesh_shader : require
layout(location = 0) perprimitiveEXT flat in vec4 p0;
layout(location = 1) perprimitiveEXT flat in vec4 p1;
layout(location = 2) perprimitiveEXT flat in vec4 p2;
layout(location = 3) perprimitiveEXT flat in vec4 p3;
layout(location = 4) perprimitiveEXT flat in vec4 p4;
layout(location = 5) perprimitiveEXT flat in vec4 p5;
layout(location = 6) perprimitiveEXT flat in vec4 p6;
layout(location = 7) perprimitiveEXT flat in vec4 p7;
layout(location = 0) out vec4 out_colour;
void main() {
   vec4 sum = p0 + p1 + p2 + p3 + p4 + p5 + p6 + p7;
   vec4 expected = vec4(415.0, 442.0, 480.0, 514.0);
   if (all(lessThan(abs(sum - expected), vec4(0.01))))
      out_colour = vec4(0.0, 1.0, 1.0, 1.0);
   else
      out_colour = vec4(1.0, 0.0, 1.0, 1.0);
}
