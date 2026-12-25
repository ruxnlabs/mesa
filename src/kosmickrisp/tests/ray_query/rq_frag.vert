#version 460

layout(location = 0) out vec2 out_ndc;

void main() {
   const vec2 verts[3] = vec2[3](
      vec2(-1.0, -1.0),
      vec2( 3.0, -1.0),
      vec2(-1.0,  3.0)
   );
   vec2 p = verts[gl_VertexIndex];
   out_ndc = p;
   gl_Position = vec4(p, 0.0, 1.0);
}
