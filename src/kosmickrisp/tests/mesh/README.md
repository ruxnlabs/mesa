# Headless mesh and task shader regression test

From this directory on Linux run

```sh
./run.sh
./run.sh count-skip task compute-barrier
```

Use a C11 compiler, Vulkan 1.3 headers and loader, and either
`glslangValidator` or `glslc` with `GL_EXT_mesh_shader` support (plus
`spirv-val` when available). The runner compiles in a fresh temporary
directory and only builds shaders required by the selected cases. No
display, installed game or Mesa build is needed. Set `VK_DRIVER_FILES`
to an absolute ICD manifest to restrict the device. Otherwise each case
uses the first device supporting its features.

Each case needs `VK_EXT_mesh_shader`, dynamic rendering,
`synchronization2`, a `BGRA8_UNORM` colour attachment with transfer
support and coherent host-visible readback memory. Cases that need
optional features or higher device limits (`taskShader`,
`multiDrawIndirect`, `drawIndirectCount`, `shaderClipDistance`,
`shaderCullDistance`, `multiview` + `multiviewMeshShader`,
`VK_EXT_conditional_rendering`, `meshShaderQueries`,
`shaderDrawParameters`, `provokingVertexLast`, `16 KiB` task payload, `32 KiB`/`28 KiB` shared
memory, `128` output components) print `SKIP` and exit 77 when no device
meets their requirements.

| Case | Expected result |
| --- | --- |
| direct | A single mesh group draws one red triangle. |
| indirect | The GPU writes two padded commands at a nonzero offset. Only the second draws. |
| count | A count of two allows the second command to draw. |
| count-skip | A count of one leaves the entire target clear. |
| task | One task emits two mesh groups. Their payload selects green on the left and red on the right. |
| compute-barrier | Compute writes indirect args and SSBO data, barriers to indirect/task/mesh, mesh writes ack, barriers to compute verify. |
| task-side-effects | Task SSBO and `taskPayloadSharedEXT` atomics execute once per task workgroup across compute-prepass dispatch. |
| payload16k | Full 16,384-byte `taskPayloadSharedEXT` verified across 4 task workgroups (8 mesh groups). |
| shared32k | Exact 32 KiB task shared memory and 28 KiB mesh shared memory cross-thread integrity check. |
| large-grid | Multi-batch 16 KiB payload (4101 task groups, partial final batch) plus streamed tiled output spill (>4096 tiles, partial active tile, tile-0 task side effects). |
| spill-mixed | 128 output scalars (`flat` + `smooth` with `w=1,4,2` + `noperspective`) forcing interpolated output spill with exact per-fragment verification. |
| clip-cull | Left triangle clipped by `gl_ClipDistance[0]` with mixed-sign `gl_CullDistance`; right triangle culled by all-negative `gl_CullDistance[0]`; fragment shader reads distances. |
| multiview | 2-view `gl_ViewIndex` verified across task, mesh and fragment stages onto 2 array layers (green on layer 0, red on layer 1). |
| conditional | `VK_EXT_conditional_rendering` (normal and inverted predicates) suppresses both pixels and task side effects when false. |
| resubmit | `VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT` command buffer submitted 3 times (including back-to-back) verifies pixels and cumulative SSBO atomics. |
| pipeline-switch | Single render pass switches mesh-only -> vertex+VBO -> task+mesh -> mesh-only across 4 coloured quadrants. |
| queries | `VK_QUERY_TYPE_MESH_PRIMITIVES_GENERATED_EXT` (plus `TASK`/`MESH` pipeline statistics when enabled) checked inside and outside render passes via both copy and host get. |
| edge-draws | Zero-count direct/indirect/indirect-count, `stride=0` single draws, runtime `count=0`, and padded `stride=64` multi-draw `gl_DrawID` propagation across direct and prepass paths. |
| link-errors | Negative compile/link error cases (task without mesh, vertex+mesh, missing entrypoint, >16 KiB payload, >32 KiB shared, undeclared fragment clip read) fail cleanly followed by a valid draw. |
| cts-layouts | `max_vertices=256, max_primitives=256` CTS patterns: dynamic indexing with `perprimitiveEXT` and unused `taskPayloadSharedEXT`, component-wise `gl_Position`, >32 KiB vertex and primitive output spills, and 16-bit vertex/primitive IO. |
| global-invocation-id | `gl_GlobalInvocationID` places and colours 32 x 16 cells over 64 mesh workgroups, without a task shader and with one whose grid is fixed, split in pairs or replayed from records; the task shader's own ID is checked too. |
| provoking-last | Triangles and lines take flat inputs from the first or last vertex, by static pipelines that alternate in one pass and by one dynamic pipeline. Covers indices written by separate invocations, back-face culling, clip and cull distances, and both output spills. |
| lines | Lines from edge to edge cover every pixel of their row and no other: a 1 x 1 viewport at pixel 0,0, 8 x 5, full width, both directions, after a vertex shader's line, and on the edge between two rows. |

The CPU computes the expected colour of all 256 × 256 pixel centres
from integer geometry coordinates. All four bytes must match. A failure
prints the first mismatch and the total count. Each case runs in a new
process with a 5-second fence timeout (15 seconds for `large-grid`).

Unsupported cases print `SKIP`. The runner exits 77 when all selected
cases skip, 0 when at least one ran and every executed case passed, and
nonzero on errors.
