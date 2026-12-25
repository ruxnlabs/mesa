# Headless VK_KHR_ray_tracing_pipeline regression test

From this directory on Linux run

```sh
./run.sh
./run.sh --check-default-off
./run.sh raygen-miss triangle-hit recursion
```

`VK_KHR_ray_tracing_pipeline` and `VK_KHR_pipeline_library` are strictly
opt-in behind `KK_KOSM_RT_PIPELINE=1` (default `0`) on Apple10+ RT v2 hosts.
`run.sh` defaults `KK_KOSM_RT_PIPELINE=1` for the functional cases and runs
`--check-default-off` with `KK_KOSM_RT_PIPELINE=0` to verify neither extension
is advertised when disabled.

Requires a C11 compiler, Vulkan 1.3+ headers and loader, and either
`glslangValidator` or `glslc` with `GL_EXT_ray_tracing` support (plus
`spirv-val` when available). Set `VK_DRIVER_FILES` to an absolute ICD manifest
to target a specific driver.

| Case | Expected result |
| --- | --- |
| `--check-default-off` | With `KK_KOSM_RT_PIPELINE=0`, neither `VK_KHR_ray_tracing_pipeline` nor `VK_KHR_pipeline_library` is advertised. |
| `raygen-miss` | Empty TLAS traversal enters the Miss shader and writes exact payload values to both an SSBO and an `rgba8` storage image. |
| `triangle-hit` | Multi-geometry BLAS + multi-instance scaled/translated TLAS verifying barycentrics, `gl_InstanceID`, `gl_InstanceCustomIndexEXT`, `gl_GeometryIndexEXT`, `gl_PrimitiveID`, `gl_ObjectToWorldEXT`, `gl_WorldToObjectEXT`, `gl_HitTEXT`, and `gl_HitKindEXT`. |
| `sbt-records` | Inline `shaderRecordEXT` per group, non-minimal SBT strides/offsets, multiple raygen/miss/hit groups, `sbtRecordOffset` and `sbtRecordStride` selection, plus `VK_PIPELINE_CREATE_LIBRARY_BIT_KHR` library linking and handle matching. |
| `anyhit` | Non-opaque stacked triangles exercising `ignoreIntersectionEXT` cutout, `gl_RayFlagsOpaqueEXT` AnyHit bypass, all-ignored fallthrough to Miss, and `terminateRayEXT` early stop. |
| `procedural-aabb` | AABB BLAS with analytic sphere Intersection shader calling `reportIntersectionEXT(t, customHitKind)`, 16-byte `hitAttributeEXT`, AnyHit front-face ignore fallback to back-face hit, ClosestHit, and AABB-corner Miss. |
| `callable` | Sequential and nested `executeCallableEXT` with `callableDataEXT`, inline callable SBT records, `vkGetRayTracingShaderGroupStackSizeKHR`, and dynamic `vkCmdSetRayTracingPipelineStackSizeKHR`. |
| `recursion` | ClosestHit firing secondary hit and miss `traceRayEXT` rays (`maxRayRecursionDepth >= 2`) and verifying parent `gl_PrimitiveID`, `gl_WorldRayOriginEXT`, `gl_HitTEXT`, and `shaderRecordEXT` remain intact after the nested call. |
| `indirect` | Direct and `vkCmdTraceRaysIndirectKHR` zero-dimension no-ops preserve buffer sentinels, followed by a 3D `4x3x2` indirect ray dispatch verifying all 24 invocations without overrun. |
