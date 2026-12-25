// SPDX-License-Identifier: MIT
#version 460
layout(location = 0) in vec4 v0;
layout(location = 1) in vec4 v1;
layout(location = 2) in vec4 v2;
layout(location = 3) in vec4 v3;
layout(location = 4) in vec4 v4;
layout(location = 5) in vec4 v5;
layout(location = 6) in vec4 v6;
layout(location = 7) in vec4 v7;
layout(location = 0) out vec4 out_colour;
void main() {
   vec4 sum = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7;
   vec4 expected = vec4(120.0, 128.0, 136.0, 144.0);
   if (all(lessThan(abs(sum - expected), vec4(0.01))))
      out_colour = vec4(0.0, 0.0, 1.0, 1.0);
   else
      out_colour = vec4(1.0, 0.0, 1.0, 1.0);
}
