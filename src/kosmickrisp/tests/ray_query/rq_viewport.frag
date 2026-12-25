#version 460
#extension GL_EXT_ray_query : require

layout(set = 0, binding = 0) uniform accelerationStructureEXT tlas;
layout(location = 0) in vec2 in_ndc;
layout(location = 0) out vec4 out_color;

void main() {
   rayQueryEXT rq;
   rayQueryInitializeEXT(rq, tlas, gl_RayFlagsOpaqueEXT, 0xffu,
                         vec3(0.0, 0.0, 5.0), 0.01,
                         vec3(0.0, 0.0, -1.0), 20.0);
   while (rayQueryProceedEXT(rq)) {}
   if (rayQueryGetIntersectionTypeEXT(rq, true) ==
       gl_RayQueryCommittedIntersectionTriangleEXT) {
      out_color = vec4(1.0, 0.0, 0.0, 1.0);
   } else {
      out_color = vec4(0.0, 0.0, 1.0, 1.0);
   }
}
