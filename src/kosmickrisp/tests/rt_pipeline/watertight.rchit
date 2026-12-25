#version 460
#extension GL_EXT_ray_tracing : require

layout(location = 0) rayPayloadInEXT uint dummy;
hitAttributeEXT vec2 attribs;

void main()
{
   dummy = 1u;
}
