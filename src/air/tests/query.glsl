// SPDX-License-Identifier: MIT
#version 460
#extension GL_EXT_ray_query : require
#if defined(TEST_task) || defined(TEST_mesh)
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 1) in;
// The render encoder has no setMeshAccelerationStructure or object twin.
// Pass the resource ID in memory as in a lowered driver descriptor.
layout(binding = 0) uniform Scene { uvec2 resourceID; };
#define scene accelerationStructureEXT(resourceID)
#else
layout(binding = 0) uniform accelerationStructureEXT scene;
#endif
#ifdef TEST_mesh
layout(triangles, max_vertices = 3, max_primitives = 1) out;
#endif
#ifdef TEST_frag
layout(location = 0) out vec4 colour;
#endif

void main()
{
   rayQueryEXT q;
   rayQueryInitializeEXT(q, scene, 0, 0xff, vec3(3.5, 5, 1), 0.25, vec3(0, 0, 2), 20);
   while (rayQueryProceedEXT(q))
      rayQueryConfirmIntersectionEXT(q);
   uint hit = rayQueryGetIntersectionTypeEXT(q, true);
#ifdef TEST_vert
   vec2 p = vec2(gl_VertexIndex == 1 ? 1 : -1, gl_VertexIndex == 2 ? 1 : -1);
   gl_Position = vec4(p * hit, 0, 1);
#elif defined(TEST_frag)
   colour = vec4(hit, 0, 0, 1);
#elif defined(TEST_task)
   EmitMeshTasksEXT(hit, 1, 1);
#elif defined(TEST_mesh)
   SetMeshOutputsEXT(3, hit);
   gl_MeshVerticesEXT[0].gl_Position = vec4(-1, -1, 0, 1);
   gl_MeshVerticesEXT[1].gl_Position = vec4(1, -1, 0, 1);
   gl_MeshVerticesEXT[2].gl_Position = vec4(0, 1, 0, 1);
   gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);
#else
#error Missing stage
#endif
}
