#version 460
#extension GL_EXT_ray_tracing : require

layout(set = 0, binding = 1, std430) buffer OutBuf {
   uint baseRayFlags;
   uint stageMode;
   uint pad0;
   uint pad1;
   uint results[];
} outBuf;

layout(location = 0) rayPayloadInEXT uint dummy;
hitAttributeEXT vec2 attribs;

void main()
{
   if (outBuf.stageMode == 1u) {
      uint n = gl_LaunchIDEXT.x + gl_LaunchSizeEXT.x * gl_LaunchIDEXT.y;
      outBuf.results[n] = gl_IncomingRayFlagsEXT;
   }
}
