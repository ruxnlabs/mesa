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

layout(location = 0) rayPayloadInEXT RecPayload payload;

void main()
{
   payload.childHit = 0xDEAD0007u;
   payload.primBefore = 0x7777u;
}
