#version 460
#extension GL_EXT_ray_tracing : require

struct RecPayload {
   uint depth;
   uint mode;
   uint primBefore;
   uint primAfter;
   uint recBefore;
   uint recAfter;
   uint childHit;
   uint childPrim;
   vec4 origBefore;
   vec4 origAfter;
};

layout(set = 0, binding = 0) uniform accelerationStructureEXT topLevelAS;

layout(shaderRecordEXT) buffer ShaderRecord {
   uint tag;
   uint pad;
} sbtRec;

layout(location = 0) rayPayloadInEXT RecPayload payload;
layout(location = 1) rayPayloadEXT RecPayload childPayload;

void main()
{
   uint myPrimBefore = uint(gl_PrimitiveID);
   vec3 myOrigBefore = gl_WorldRayOriginEXT;
   uint myRecBefore = sbtRec.tag;
   float myHitT = gl_HitTEXT;

   payload.primBefore = myPrimBefore;
   payload.recBefore = myRecBefore;
   payload.origBefore = vec4(myOrigBefore, myHitT);

   if (payload.depth == 0u) {
      childPayload.depth = 1u;
      childPayload.mode = payload.mode;
      childPayload.primBefore = 0xFFFFFFFFu;
      childPayload.primAfter = 0xFFFFFFFFu;
      childPayload.recBefore = 0u;
      childPayload.recAfter = 0u;
      childPayload.childHit = 0u;
      childPayload.childPrim = 0xFFFFFFFFu;
      childPayload.origBefore = vec4(0.0);
      childPayload.origAfter = vec4(0.0);

      vec3 hitPos = myOrigBefore + gl_WorldRayDirectionEXT * myHitT;
      vec3 nextOrig = hitPos + vec3(0.0, 0.0, 0.25);
      vec3 nextDir = (payload.mode == 0u) ? vec3(0.0, 0.0, 1.0)
                                          : vec3(0.0, 1.0, 0.0);
      traceRayEXT(topLevelAS, gl_RayFlagsOpaqueEXT, 0xFFu, 0u, 0u, 0u,
                  nextOrig, 0.001, nextDir, 100.0, 1);

      payload.childHit = childPayload.childHit;
      payload.childPrim = childPayload.primBefore;

      /* Read parent built-ins & shaderRecordEXT AFTER nested traceRayEXT! */
      payload.primAfter = uint(gl_PrimitiveID);
      payload.recAfter = sbtRec.tag;
      payload.origAfter = vec4(gl_WorldRayOriginEXT, gl_HitTEXT);
   } else {
      payload.childHit = 1u;
      payload.primAfter = myPrimBefore;
      payload.recAfter = myRecBefore;
      payload.origAfter = vec4(myOrigBefore, myHitT);
   }
}
