// SPDX-License-Identifier: MIT
#version 460
layout(location = 0) flat out vec4 color;

layout(push_constant) uniform Push {
    vec4 ends;
    vec4 tint;
};

void main()
{
    gl_Position = vec4(gl_VertexIndex == 0 ? ends.xy : ends.zw, 0.0, 1.0);
    color = tint;
}
