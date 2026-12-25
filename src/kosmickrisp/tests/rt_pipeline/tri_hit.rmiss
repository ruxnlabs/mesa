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

void main()
{
   payload.hit = 0xDEAD0002u;
   payload.hitT = gl_RayTmaxEXT;
}
