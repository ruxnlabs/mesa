# air: NIR to the form a Metal library holds

A compiler from NIR to the LLVM bitcode that Apple's Metal takes for a shader function, and the library file around it. It is for a guest's driver whose host is a Mac: the guest hands the host a Metal library for each function, and nothing of Apple's runs in the guest. It writes the bitcode itself and needs neither LLVM nor any tool or library of Apple's.

Built with `-Dtools=air`. `airc` is the command line:

    airc -o OUT.metallib --reflect OUT.json [--bitcode OUT.bc] FILE.spv

`llvm-dis` of `OUT.bc` prints the module as text, on a machine that has LLVM.

`--triangle-merge` runs KosmicKrisp's `msl_disable_triangle_merge` on a fragment shader's lowered NIR, as the driver does for one that takes derivatives; `air_oracle --triangle-merge` runs it on the oracle's side. The two are for a test of the pass, `tools/pvg-shader/test-edge.sh` in the project that holds this compiler.

## Who writes the bitcode

The translator builds the module in a small form of our own, `air_ir.h`, and `air_bitcode.c` writes that as LLVM's bitstream. No LLVM is linked, and `meson setup` wants none.

The writer writes every vector of floats element by element, as older LLVMs did, which Metal reads right. A current LLVM writes a vector of equal floats in a newer form that Metal reads as another value without a word. Until 2026-11-25 a build option, `-Dair-writer=llvm`, had LLVM write the same module, to hold the two writers against each other; for every shader of the set they gave the same text. It is in git's history.

**Typed pointers.** The module is written with typed pointers, as LLVM had them before opaque pointers and as Apple's public compiler writes them: `air_typed.c` makes the translator's module of opaque pointers one of typed pointers before it is written, each pointer to i8 unless it is a texture or a sampler, with a bitcast wherever a use wants another pointee. Textures are pointers to named structs, `%struct._texture_2d_t addrspace(1)*` and their kin, samplers `%struct._sampler_t addrspace(2)*`. Metal's compiler takes a module with any opaque pointer type as one of opaque pointers, and in that it does not find a texture or a sampler read from memory, as a Vulkan driver's are by handle: it reads zeros, without a word. The writer refuses a module of typed pointers that still has an opaque one or whose pointers do not agree.

The form's builder folds nothing. The translator folds constants where LLVM's builder did and it is plain: casts that keep the bits, a vector's elements, integer arithmetic. What else LLVM would have folded stays an instruction with constant operands, which Metal's compiler folds on the host.

NIR folds constants with the C compiler's arithmetic, and a C compiler that fuses a multiplication and an addition gives other bits in a few places (clang does by default, GCC building Mesa as ISO C does not). For a guest's libraries to be byte for byte those of a Mac's build, both are built with `CFLAGS=-ffp-contract=off`.

## The form

It was read off what Apple's public compiler prints for shaders of ours, `xcrun metal -S -emit-llvm`, and off the library files it builds. Nothing here comes from Apple's code.

- A function is one LLVM function. Its arguments are the stage's inputs, what the system tells it (the vertex's number, a fragment's place), and its buffers, textures and samplers as pointers: address space 1 for a texture and for a buffer the shader may write, 2 for a sampler and a constant buffer. Its result is a packed struct of its outputs.
- What the language's functions do is in functions the module only declares, named `air.` something with the type at the end: `air.fast_sqrt.f32`, `air.dot.v3f32`, `air.sample_texture_2d.v4f32`, `air.convert.f.f32.s.i32`.
- Metadata beside the function says what each argument and each part of the result is: `!air.vertex`, `!air.fragment` or `!air.kernel` names the function with two lists, and an entry reads `air.vertex_input` with a location, `air.buffer` with a slot and a size, `air.texture`, `air.sampler`, `air.position`, `air.render_target` and so on.
- The library file is a header, a list with an entry for the function (its name, its kind, the SHA-256 of the bitcode), a list of a vertex function's attributes, and the bitcode behind LLVM's wrapper header.

## Bindings

A constant buffer, a texture and a sampler is each an argument with a slot of its kind, which is what Metal's `setVertexBuffer:offset:atIndex:` and its kin bind. `struct air_shader_info`, and `airc --reflect`, say for each binding Vulkan's set and binding, its kind and its slot, so a caller needs no reflection from Metal. A combined image and sampler gives a texture and a sampler. Vulkan's push constants are a buffer of their own. The caller may say where a binding goes; what it doesn't name gets the lowest free slot of its kind. A vertex function's buffer slots are shared with the vertex buffers.

The position is written as the shader computes it. Vulkan's clip space has y down and Metal's has y up: turning it over is the caller's, by its matrix, or by `air_options.flip_y` (`airc --flip-y`), which negates the position's y, with the winding turned by the caller.

## Files

| File | What |
|---|---|
| `air_spirv.c` | SPIR-V to NIR as Mesa's Vulkan runtime leaves it for a driver |
| `air_nir.c` | the lowering to what the translator takes, the bindings and their slots, the JSON |
| `nir_to_air.c` | the translator, from NIR to the form |
| `air_ir.h`, `air_ir.c` | the form of a module, and its builder and check |
| `air_bitcode.c` | the writer of bitcode |
| `air_typed.c` | the module made one of typed pointers, and its check |
| `air_metallib.c` | the library file, and a SHA-256 |
| `airc.c` | the command line |
| `air_oracle.c` | for development on a Mac: Metal source for a SPIR-V shader through KosmicKrisp's `nir_to_msl`, to hold Apple's compiler's output for it against ours |
| `air_ir_test.c` | the writer's test: a module with every part of the form |
| `air_handle_test.c` | a kernel that reads a texture by its handle in memory, opaque and typed, for `texhandle.m` |

## What is there

Vertex, fragment and compute functions. Branches and loops, integers and floats of 16 and 32 bits, the texture functions of every dimension with levels, offsets, gradients, comparisons and gathers, arrays of textures and samplers, storage images, constant and storage buffers, push constants, memory reached by a 64-bit address, discard, derivatives, a fragment's barycentric coordinates at the centre, the centroid or the sample, with or without perspective, the vertex's, instance's and thread's numbers, several colour outputs and the second source of a blend, a colour attachment read back (`load_output`, Metal's `[[color(n)]]`), which KosmicKrisp's blending in the shader makes, clip distances, memory a thread group shares with its barriers, atomics of 32 bits on storage buffers, on that memory, at an address and on 2D, 2D array and 3D storage images, among them the comparing exchange, storage images reached by their handles in memory as KosmicKrisp reaches them (`bindless_image_*` on `load_texture_handle_kk`, with their fences), texel buffers, uniform and storage, as Metal's `texture_buffer` by their handles, with their atomics, tests for NaN and infinity written as tests of the bits, as Metal's compiler would otherwise fold them away under fast math, subgroups as Metal's SIMD-groups of 32 threads (their numbers, reads of another thread's value, ballots, votes, reductions and scans, with what Metal has no call for made of shuffles by NIR), the high half of a product, saturating and halving additions, an integer's sign, a shader's constant data read at a place it computes (`load_constant`: the data is one array of 32-bit words in the module, internal and in the constant address space, read through its address as bytes, as the public compiler writes KosmicKrisp's `constant uint constant_data[]`), and memory of the function's own: a local array that OpenCL C reaches through casts of its address, and with `airc --scratch BYTES` (`air_options.scratch_threshold`) a large one indexed by a variable, each an `alloca`.

Without a driver, as `airc` runs: a subpass input is read as a texture at the fragment's place, as SPIRV-Cross makes it for a Mac, and the view's index is 0 (KosmicKrisp lowers both itself).

A storage buffer's length is read from a buffer of lengths, a 32-bit word for each buffer slot, at buffer slot 25 (`buffer_sizes` in the JSON): SPIRV-Cross's `spvBufferSizeConstants`, where SPIRV-Cross puts it. KosmicKrisp lowers lengths itself.

Not there: arrays of buffers, arrays of textures with no length, cull distances, multiview, sample shading by `interpolateAt` and barycentric coordinates at a sample by its number or at an offset, which Metal has no argument for, tessellation and geometry stages.

## Inline ray queries

Set `KK_KOSM_RAY_QUERY=1` for `airc` or set `air_options.ray_query`. Compute,
vertex, fragment, task (Metal object) and mesh use the same
`instancing.triangle_data` intrinsics. The driver has to check
`KOSM_FEATURE2_RT_RENDER` before offering the four graphics stages. Each
element of a query array owns an allocated traversal object. Dynamic
indices load its pointer from a thread-local array. NIR keeps the original
Vulkan flags and, when needed, the TLAS resource ID per element.

The position getters read three packed float3s from Metal primitive data at
byte offsets 0, 12 and 24. RT v2 supplies these 36 bytes before the geometry
transform. Only a position getter reads the data. The ordinary query type
works with a BLAS built without it.

### Instance SBT offsets

Metal's query has no getter for the instance intersection function table
offset. Shaders that read this value need a directory, sorted by unsigned
64-bit Metal TLAS resource ID. Its layout in GPU memory is

```c
struct query_sbt_entry {
   uint64_t resource_id;
   uint64_t offsets_address;
};
struct query_sbt {
   uint32_t count;
   uint32_t reserved;
   struct query_sbt_entry entries[];
};
```

The directory is 8-byte aligned. Each address points to a 4-byte aligned
array of uint32_t words, one per Metal instance ID, including any inactive
slots. Word i contains the low 24 bits of `kosm_as_instance.function_offset`
for instance i. The shader looks up the scene passed to the last reset,
then uses the candidate or committed instance ID. It returns zero on a
directory miss. Custom instance indices need not be unique.

* Standalone `airc --reflect` marks the extra buffer with `"query_sbt": true`.
  Bind the directory itself at the reflected slot. The reported size is
  just the header. Allocate 8 + 16 × count bytes.
* For KosmicKrisp, add a uint64_t directory GPU address to the root table
  at a nonzero, 8-byte aligned offset and define `KK_QUERY_SBT_OFFSET` as
  `offsetof(struct kk_root_descriptor_table, query_sbt)` in the guest
  header. This selects `air_options.query_sbt_offset` in buffer 0. Until the
  guest supplies this field, the driver rejects shaders needing the directory.
  Existing acceleration structure descriptors stay one 64-bit resource ID.
* The guest must populate the words during instance conversion, update
  them on refit, and preserve them for copies and compaction under the
  destination resource ID. Keep the directory and arrays resident and
  synchronized with the TLAS for the lifetime of each draw or dispatch.
  No host protocol or acceleration structure header field changes.

Run `meson test -C BUILD --suite air`. The NIR test needs no external
shader compiler. With glslangValidator 14 or newer the suite also compiles
SPIR-V for all five stages. On a compatible Mac it creates the Metal
pipelines, dispatches against triangles and boxes, and checks pixels from
vertex and mesh draws.
