// SPDX-License-Identifier: MIT
#version 460
#extension GL_EXT_mesh_shader : require
in float gl_ClipDistance[2];
in float gl_CullDistance[2];
layout(location = 0) perprimitiveEXT in vec4 meshColour;
layout(location = 0) out vec4 colour;
void main() {
   bool ok = (gl_ClipDistance[0] >= -1e-3) &&
             (abs(gl_ClipDistance[1] - 1.0) < 1e-3) &&
             (abs(gl_CullDistance[1] - 1.0) < 1e-3);
   colour = ok ? meshColour : vec4(0.0, 0.0, 1.0, 1.0);
}
