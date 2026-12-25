#version 460
#extension GL_EXT_ray_tracing : require

struct AnyHitPayload {
   uint hit;
   uint primId;
   uint mode;
   uint ahitCount;
   float hitT;
   float pad0;
   float pad1;
   float pad2;
};

layout(location = 0) rayPayloadInEXT AnyHitPayload payload;

void main()
{
   payload.hit = 1u;
   payload.primId = uint(gl_PrimitiveID);
   payload.hitT = gl_HitTEXT;
}
