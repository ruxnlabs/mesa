# SPDX-License-Identifier: MIT

"""Compile representative max_vertices=256/max_primitives=256 mesh shaders
through airc, verify compact metallib output (no 256-leaf if-else tree
explosion), and validate Metal pipeline compilation on macOS."""

from pathlib import Path
import subprocess
import sys
import tempfile

FRAG_SIMPLE = """#version 460
layout(location = 0) out vec4 fragColor;
void main() { fragColor = vec4(0.0, 0.0, 1.0, 1.0); }
"""

FRAG_PERPRIM = """#version 460
#extension GL_EXT_mesh_shader : require
layout(location = 0) in vec4 v_col;
layout(location = 1) perprimitiveEXT flat in uvec4 p_col;
layout(location = 0) out vec4 fragColor;
void main() { fragColor = v_col + vec4(p_col) * 0.01; }
"""

FRAG_16BIT = """#version 460
#extension GL_EXT_mesh_shader : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
layout(location = 0) in f16vec4 v_h4;
layout(location = 1) in f16vec3 v_h3;
layout(location = 2) flat in i16vec2 v_i2;
layout(location = 3) perprimitiveEXT flat in uint16_t p_u1;
layout(location = 0) out vec4 fragColor;
void main() {
    fragColor = vec4(v_h4) + vec4(v_h3, float(v_i2.x + int16_t(p_u1)));
}
"""

CASES = [
    ("smoke_256", None, """#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(max_vertices = 256, max_primitives = 256) out;
layout(triangles) out;
void main() {
    SetMeshOutputsEXT(3, 1);
    uint i = gl_LocalInvocationIndex;
    gl_MeshVerticesEXT[i].gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
    gl_MeshVerticesEXT[i + 1u].gl_Position = vec4(1.0, 0.0, 0.0, 1.0);
    gl_MeshVerticesEXT[i + 2u].gl_Position = vec4(0.0, 1.0, 0.0, 1.0);
    gl_PrimitiveTriangleIndicesEXT[i] = uvec3(0, 1, 2);
}
""", FRAG_SIMPLE, 6144),
    ("perprim_256", None, """#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;
layout(max_vertices = 256, max_primitives = 256) out;
layout(triangles) out;
layout(location = 0) out vec4 v_col[];
layout(location = 1) perprimitiveEXT out uvec4 p_col[];
void main() {
    SetMeshOutputsEXT(32, 32);
    uint i = gl_LocalInvocationIndex;
    gl_MeshVerticesEXT[i].gl_Position = vec4(float(i) * 0.01, 0.0, 0.0, 1.0);
    v_col[i] = vec4(1.0, 0.5, 0.25, 1.0);
    p_col[i] = uvec4(i, i + 1u, i + 2u, i + 3u);
    gl_PrimitiveTriangleIndicesEXT[i] = uvec3(0, 1, 2);
}
""", FRAG_PERPRIM, 6144),
    ("task_mesh_256", """#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 1) in;
struct Payload { uint base; vec4 tint; };
taskPayloadSharedEXT Payload p;
void main() {
    p.base = gl_WorkGroupID.x;
    p.tint = vec4(0.1, 0.2, 0.3, 1.0);
    EmitMeshTasksEXT(1, 1, 1);
}
""", """#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 3) in;
layout(max_vertices = 256, max_primitives = 256) out;
layout(triangles) out;
struct Payload { uint base; vec4 tint; };
taskPayloadSharedEXT Payload p;
layout(location = 0) out vec4 v_col[];
layout(location = 1) perprimitiveEXT out uvec4 p_col[];
void main() {
    SetMeshOutputsEXT(3, 1);
    uint i = gl_LocalInvocationIndex;
    gl_MeshVerticesEXT[i].gl_Position = vec4(float(i), 0.0, 0.0, 1.0);
    v_col[i] = p.tint;
    if (i == 0u) {
        p_col[0] = uvec4(p.base);
        gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);
    }
}
""", FRAG_PERPRIM, 6144),
    ("mesh_16bit_io", None, """#version 460
#extension GL_EXT_mesh_shader : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
layout(local_size_x = 3) in;
layout(max_vertices = 256, max_primitives = 256) out;
layout(triangles) out;
layout(location = 0) out f16vec4 v_h4[];
layout(location = 1) out f16vec3 v_h3[];
layout(location = 2) out i16vec2 v_i2[];
layout(location = 3) perprimitiveEXT out uint16_t p_u1[];
void main() {
    SetMeshOutputsEXT(3, 1);
    uint i = gl_LocalInvocationIndex;
    gl_MeshVerticesEXT[i].gl_Position = vec4(float(i), 0.0, 0.0, 1.0);
    v_h4[i] = f16vec4(1.0hf, 0.5hf, 0.25hf, 1.0hf);
    v_h3[i] = f16vec3(0.2hf, 0.4hf, 0.6hf);
    v_i2[i] = i16vec2(int16_t(i), int16_t(i + 1u));
    if (i == 0u) {
        p_u1[0] = uint16_t(7us);
        gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);
    }
}
""", FRAG_16BIT, 6144),
    ("dyn_clip_256", None, """#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 3) in;
layout(max_vertices = 256, max_primitives = 256) out;
layout(triangles) out;
out gl_MeshPerVertexEXT {
    vec4 gl_Position;
    float gl_ClipDistance[4];
} gl_MeshVerticesEXT[];
void main() {
    SetMeshOutputsEXT(3, 1);
    uint i = gl_LocalInvocationIndex;
    gl_MeshVerticesEXT[i].gl_Position = vec4(float(i), 0.0, 0.0, 1.0);
    for (uint k = 0u; k < 4u; ++k)
        gl_MeshVerticesEXT[i].gl_ClipDistance[k] = float(i + k);
    if (i == 0u)
        gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);
}
""", FRAG_SIMPLE, 6144),
]


def compile_stage(glslang, airc, tmp, name, stage, source):
    src = Path(tmp) / f"{name}.{stage}"
    spv = Path(tmp) / f"{name}.{stage}.spv"
    lib = Path(tmp) / f"{name}.{stage}.metallib"
    src.write_text(source)
    subprocess.run([glslang, '-V', '--target-env', 'vulkan1.2', '-S', stage,
                    src, '-o', spv], check=True)
    subprocess.run([airc, '-o', lib, spv], check=True)
    data = lib.read_bytes()
    assert data.startswith(b'MTLB'), f"{name}.{stage}: invalid metallib"
    return lib, len(data)


def main(glslang, airc, metal=None):
    with tempfile.TemporaryDirectory() as tmp:
        for name, task_src, mesh_src, frag_src, max_bytes in CASES:
            task_lib = '-'
            if task_src is not None:
                lib, _ = compile_stage(glslang, airc, tmp, name, 'task', task_src)
                task_lib = str(lib)
            mesh_lib, mesh_size = compile_stage(glslang, airc, tmp, name, 'mesh', mesh_src)
            assert mesh_size <= max_bytes, (
                f"{name}: mesh metallib too large ({mesh_size}B > {max_bytes}B); "
                "dynamic output array likely exploded into an if-else tree"
            )
            frag_lib, _ = compile_stage(glslang, airc, tmp, name, 'frag', frag_src)
            if metal:
                rc = subprocess.run([metal, task_lib, str(mesh_lib), str(frag_lib)]).returncode
                if rc != 0:
                    print(f"FAIL: {name} (rc={rc})", file=sys.stderr)
                    return rc
        if metal:
            # Verify per-primitive and per-vertex flat outputs at the same
            # location compile to distinct user() names and never collide in
            # Metal 4 archive lookup (regression test for LAB-194).
            m_prim, _ = compile_stage(glslang, airc, tmp, "arch_prim", "mesh", """#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 1) in;
layout(max_vertices = 3, max_primitives = 1) out;
layout(triangles) out;
layout(location = 0) perprimitiveEXT out vec4 p_col[];
void main() {
    SetMeshOutputsEXT(3, 1);
    gl_MeshVerticesEXT[0].gl_Position = vec4(-1.0, -1.0, 0.0, 1.0);
    gl_MeshVerticesEXT[1].gl_Position = vec4( 1.0, -1.0, 0.0, 1.0);
    gl_MeshVerticesEXT[2].gl_Position = vec4( 0.0,  1.0, 0.0, 1.0);
    p_col[0] = vec4(0.25, 0.5, 0.75, 1.0);
    gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);
}
""")
            f_prim, _ = compile_stage(glslang, airc, tmp, "arch_prim", "frag", """#version 460
#extension GL_EXT_mesh_shader : require
layout(location = 0) perprimitiveEXT flat in vec4 in_col;
layout(location = 0) out vec4 fragColor;
void main() { fragColor = in_col; }
""")
            m_vert, _ = compile_stage(glslang, airc, tmp, "arch_vert", "mesh", """#version 460
#extension GL_EXT_mesh_shader : require
layout(local_size_x = 1) in;
layout(max_vertices = 3, max_primitives = 1) out;
layout(triangles) out;
layout(location = 0) flat out vec4 v_col[];
void main() {
    SetMeshOutputsEXT(3, 1);
    gl_MeshVerticesEXT[0].gl_Position = vec4(-1.0, -1.0, 0.0, 1.0);
    gl_MeshVerticesEXT[1].gl_Position = vec4( 1.0, -1.0, 0.0, 1.0);
    gl_MeshVerticesEXT[2].gl_Position = vec4( 0.0,  1.0, 0.0, 1.0);
    vec4 c = vec4(0.25, 0.5, 0.75, 1.0);
    v_col[0] = c;
    v_col[1] = c;
    v_col[2] = c;
    gl_PrimitiveTriangleIndicesEXT[0] = uvec3(0, 1, 2);
}
""")
            f_vert, _ = compile_stage(glslang, airc, tmp, "arch_vert", "frag", """#version 460
layout(location = 0) flat in vec4 in_col;
layout(location = 0) out vec4 fragColor;
void main() { fragColor = in_col; }
""")
            assert Path(f_prim).read_bytes() != Path(f_vert).read_bytes(), (
                "per-primitive and per-vertex flat fragment metallibs must not collide"
            )
            rc = subprocess.run(
                [metal, "--archive-pair", str(m_prim), str(f_prim),
                 str(m_vert), str(f_vert)]
            ).returncode
            if rc != 0:
                print(f"FAIL: archive_pair (rc={rc})", file=sys.stderr)
                return rc
    return 0


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
