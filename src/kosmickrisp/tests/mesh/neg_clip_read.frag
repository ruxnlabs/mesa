// SPDX-License-Identifier: MIT
#version 460
#extension GL_EXT_mesh_shader : require
in float gl_ClipDistance[1];
layout(location = 0) perprimitiveEXT in vec4 meshColour;
layout(location = 0) out vec4 colour;
void main() {
   colour = (gl_ClipDistance[0] >= 0.0) ? meshColour : vec4(0.0, 0.0, 1.0, 1.0);
}
