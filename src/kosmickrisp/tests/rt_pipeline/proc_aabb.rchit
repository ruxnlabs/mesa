#version 460
#extension GL_EXT_ray_tracing : require

struct ProcPayload {
   uint hit;
   uint primId;
   uint hitKind;
   uint mode;
   float hitT;
   float pad0;
   float pad1;
   float pad2;
   vec4 attr;
};

layout(location = 0) rayPayloadInEXT ProcPayload payload;
hitAttributeEXT vec4 hitAttr;

void main()
{
   payload.hit = 1u;
   payload.primId = uint(gl_PrimitiveID);
   payload.hitKind = gl_HitKindEXT;
   payload.hitT = gl_HitTEXT;
   payload.attr = hitAttr;
}
