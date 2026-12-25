#version 460
#extension GL_EXT_ray_query : require
#extension GL_EXT_ray_tracing_position_fetch : require

layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;
layout(location = 0) in vec2 in_ndc;
layout(location = 0) out vec4 out_color;

void main() {
   /* Map NDC [-1, 1] x [-1, 1] to world ray origin [-4, 4] x [-4, 4].
    * Left instance sits around x=-2, right instance sits around x=+2. */
   vec3 orig = vec3(in_ndc.x * 4.0, in_ndc.y * 4.0, 5.0);
   rayQueryEXT rq;
   rayQueryInitializeEXT(rq, tlas, gl_RayFlagsOpaqueEXT, 0xffu,
                         orig, 0.01, vec3(0.0, 0.0, -1.0), 20.0);
   while (rayQueryProceedEXT(rq)) {}

   if (rayQueryGetIntersectionTypeEXT(rq, true) ==
       gl_RayQueryCommittedIntersectionTriangleEXT) {
      uint cid = rayQueryGetIntersectionInstanceCustomIndexEXT(rq, true);
      uint sbt = rayQueryGetIntersectionInstanceShaderBindingTableRecordOffsetEXT(rq, true);
      vec3 vpos[3];
      rayQueryGetIntersectionTriangleVertexPositionsEXT(rq, true, vpos);
      /* Encode custom index in R, sbt offset in G, and check vpos[0].x < 0 in B. */
      float b_val = (vpos[0].x < -0.5) ? (200.0 / 255.0) : (50.0 / 255.0);
      out_color = vec4(float(cid & 0xffu) / 255.0,
                       float(sbt & 0xffu) / 255.0,
                       b_val,
                       1.0);
   } else {
      out_color = vec4(0.0, 0.0, 0.0, 1.0);
   }
}
