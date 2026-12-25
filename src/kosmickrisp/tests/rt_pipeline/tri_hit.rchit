#version 460
#extension GL_EXT_ray_tracing : require

struct TriRayOut {
   uint hit;
   uint instanceId;
   uint customIndex;
   uint geomIndex;
   uint primId;
   uint hitKind;
   float hitT;
   float pad0;
   vec2 bary;
   vec2 pad1;
   vec4 otwCol3;
   vec4 wtoCol3;
   vec4 objOrigin;
   vec4 objDir;
};

layout(location = 0) rayPayloadInEXT TriRayOut payload;
hitAttributeEXT vec2 attribs;

void main()
{
   payload.hit = 1u;
   payload.instanceId = uint(gl_InstanceID);
   payload.customIndex = uint(gl_InstanceCustomIndexEXT);
   payload.geomIndex = uint(gl_GeometryIndexEXT);
   payload.primId = uint(gl_PrimitiveID);
   payload.hitKind = gl_HitKindEXT;
   payload.hitT = gl_HitTEXT;
   payload.bary = attribs;
   payload.otwCol3 = vec4(gl_ObjectToWorldEXT[3], gl_ObjectToWorldEXT[0].x);
   payload.wtoCol3 = vec4(gl_WorldToObjectEXT[3], gl_WorldToObjectEXT[0].x);
   payload.objOrigin = vec4(gl_ObjectRayOriginEXT, gl_RayTminEXT);
   payload.objDir = vec4(gl_ObjectRayDirectionEXT, 0.0);
}
