#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_ray_tracing_position_fetch : require

layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;
layout(set = 0, binding = 1) writeonly buffer VertOut {
   uvec4 info[6];
   vec4 pos0[6];
} vout;

layout(location = 0) flat out uvec4 out_hit;

void main() {
   /* Two non-overlapping triangles covering left half (x<0) and right half (x>0).
    * Left triangle queries at x=-2.0 (instance 0, custom=0x11, sbt=3).
    * Right triangle queries at x=+2.0 (instance 1, custom=0x22, sbt=5). */
   const vec2 verts[6] = vec2[6](
      vec2(-1.0, -1.0), vec2(0.0, -1.0), vec2(-1.0, 1.0),
      vec2( 0.0, -1.0), vec2(1.0, -1.0), vec2( 1.0, 1.0)
   );
   uint vid = uint(gl_VertexIndex);
   vec2 p = verts[vid];
   gl_Position = vec4(p, 0.0, 1.0);

   float rx = (vid < 3u) ? -2.0 : 2.0;
   rayQueryEXT rq;
   rayQueryInitializeEXT(rq, tlas, gl_RayFlagsOpaqueEXT, 0xffu,
                         vec3(rx, 0.0, 5.0), 0.01,
                         vec3(0.0, 0.0, -1.0), 20.0);
   while (rayQueryProceedEXT(rq)) {}

   uvec4 h = uvec4(0u);
   vec3 p0 = vec3(0.0);
   if (rayQueryGetIntersectionTypeEXT(rq, true) ==
       gl_RayQueryCommittedIntersectionTriangleEXT) {
      h.x = 1u;
      h.y = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
      h.z = rayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetEXT(rq, true);
      h.w = rayQueryGetIntersectionPrimitiveIndexEXT(rq, true);
      vec3 vpos[3];
      rayQueryGetIntersectionTriangleVertexPositionsEXT(rq, true, vpos);
      p0 = vpos[0];
   }
   vout.info[vid] = h;
   vout.pos0[vid] = vec4(p0, 1.0);
   out_hit = h;
}
