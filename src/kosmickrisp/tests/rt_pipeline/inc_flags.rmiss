#version 460
#extension GL_EXT_ray_tracing : require

layout(location = 0) rayPayloadInEXT uint dummy;

void main()
{
   dummy = 0u;
}
