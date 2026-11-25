# air: NIR to the form a Metal library holds

A compiler from NIR to the LLVM bitcode that Apple's Metal takes for a shader function, and the library file around it. It is for a guest's driver whose host is a Mac: the guest hands the host a Metal library for each function, and nothing of Apple's runs in the guest. It writes the bitcode itself and needs neither LLVM nor any tool or library of Apple's.

Built with `-Dtools=air`. `airc` is the command line:

    airc -o OUT.metallib --reflect OUT.json [--emit-llvm OUT.ll] FILE.spv

## Who writes the bitcode

The translator builds the module in a small form of our own, `air_ir.h`, and `air_bitcode.c` writes that as LLVM's bitstream. `-Dair-writer` chooses:

- `own`, the default: our writer. No LLVM is linked, and `meson setup` wants none (`-Dllvm=disabled`).
- `llvm`: `air_llvm.c` makes the same module in LLVM's form through LLVM's C interface and has LLVM write it. It is there to hold the two writers against each other, module by module, and it needs `-Dllvm=enabled`. `--emit-llvm` prints LLVM's text only with this writer.

Our writer writes every vector of floats element by element, as older LLVMs did, which Metal reads right. A current LLVM writes a vector of equal floats in a newer form that Metal reads as another value without a word; the LLVM path works around that, and it is the only place that has to.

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
| `air_llvm.c` | with `-Dair-writer=llvm`: the module handed to LLVM to write |
| `air_metallib.c` | the library file, and a SHA-256 |
| `airc.c` | the command line |
| `air_oracle.c` | for development on a Mac: Metal source for a SPIR-V shader through KosmicKrisp's `nir_to_msl`, to hold Apple's compiler's output for it against ours |
| `air_from_llvm.c`, `air_ir_test.c` | tests of the writer: LLVM's module made again in the form and written by ours; a module with every part of the form |

## What is there

Vertex, fragment and compute functions. Branches and loops, integers and floats of 16 and 32 bits, the texture functions of every dimension with levels, offsets, gradients, comparisons and gathers, arrays of textures and samplers, storage images, constant and storage buffers, push constants, memory reached by a 64-bit address, discard, derivatives, the vertex's, instance's and thread's numbers, several colour outputs and the second source of a blend, clip distances, memory a thread group shares with its barriers, and atomics of 32 bits on storage buffers, on that memory and on plain 2D storage images.

Not there: arrays of buffers, arrays of textures with no length, a storage buffer's length, a comparing exchange (it takes memory of the function's own, which the form has not), cull distances, input attachments, multiview, sample shading by `interpolateAt`, tessellation and geometry stages.

## One thing to know about LLVM

With `-Dair-writer=llvm` the bitcode is whatever the LLVM at hand writes, and Metal's reader is an older LLVM's. LLVM 23 writes a float vector whose elements are all equal in a form of its own; Metal takes it without complaint and reads another value. `air_llvm.c` writes such a vector as a bitcast from a vector of integers, and refuses to write a module that still holds one. A newer LLVM may bring the next such form, and it will be as silent: test by drawing. Our own writer is the way that doesn't depend on it.
