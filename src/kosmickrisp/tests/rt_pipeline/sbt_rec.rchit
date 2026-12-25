#version 460
#extension GL_EXT_ray_tracing : require

layout(shaderRecordEXT) buffer ShaderRecord {
   uint tag;
   uint scale;
} sbtRec;

layout(location = 0) rayPayloadInEXT uvec4 payload;

void main()
{
   payload = uvec4(sbtRec.tag, sbtRec.scale, uint(gl_GeometryIndexEXT) + 1u, 0u);
}
