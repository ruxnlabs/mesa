#version 460

/* Draws a triangle strictly in the upper half of Vulkan NDC (y in [-1, 0])
 * so positive viewport (y=0, h=64) colors top rows (0..31) and maintenance1
 * negative viewport (y=64, h=-64) flips it to bottom rows (32..63). */
layout(location = 0) out vec2 out_ndc;

void main() {
   const vec2 verts[3] = vec2[3](
      vec2(-1.0, -1.0),
      vec2( 1.0, -1.0),
      vec2(-1.0,  0.0)
   );
   vec2 p = verts[gl_VertexIndex];
   out_ndc = p;
   gl_Position = vec4(p, 0.0, 1.0);
}
