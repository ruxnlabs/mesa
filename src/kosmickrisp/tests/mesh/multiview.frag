// SPDX-License-Identifier: MIT
#version 460
#extension GL_EXT_mesh_shader : require
#extension GL_EXT_multiview : require
layout(location = 0) perprimitiveEXT in vec4 meshColour;
layout(location = 1) perprimitiveEXT in float meshView;
layout(location = 0) out vec4 colour;
void main() {
   colour = (abs(meshView - float(gl_ViewIndex)) < 0.25) ? meshColour : vec4(0.0, 0.0, 1.0, 1.0);
}
