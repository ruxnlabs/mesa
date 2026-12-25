#version 460

layout(location = 0) flat in uvec4 in_hit;
layout(location = 0) out vec4 out_color;

void main() {
   out_color = vec4(
      float(in_hit.x),
      float(in_hit.y & 0xffu) / 255.0,
      float(in_hit.z & 0xffu) / 255.0,
      1.0
   );
}
