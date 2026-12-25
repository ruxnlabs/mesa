#!/bin/sh
# Usage: ./run.sh [case ...]
# SPDX-License-Identifier: MIT
set -eu

ALL_CASES="direct indirect count count-skip task compute-barrier task-side-effects payload16k shared32k large-grid spill-mixed clip-cull multiview conditional resubmit pipeline-switch queries edge-draws link-errors cts-layouts global-invocation-id provoking-last lines"

if [ "$#" -eq 0 ]; then
    # shellcheck disable=SC2086
    set -- $ALL_CASES
fi

shaders_for_case() {
    case "$1" in
        direct|indirect|count|count-skip)
            echo "triangle.mesh triangle.frag" ;;
        task)
            echo "emit.task payload.mesh triangle.frag" ;;
        compute-barrier)
            echo "compute_gen.comp barrier.task barrier.mesh triangle.frag compute_verify.comp" ;;
        task-side-effects|conditional|resubmit)
            echo "side_effects.task side_effects.mesh triangle.frag" ;;
        payload16k)
            echo "payload16k.task payload16k.mesh triangle.frag" ;;
        shared32k)
            echo "shared32k.task shared32k.mesh triangle.frag" ;;
        large-grid)
            echo "large_batch16k.task large_batch16k.mesh triangle.frag large_grid_spill.task large_grid_spill.mesh large_grid_spill.frag" ;;
        spill-mixed)
            echo "spill_mixed.mesh spill_mixed.frag" ;;
        clip-cull)
            echo "clip_cull.mesh clip_cull.frag" ;;
        multiview)
            echo "multiview.task multiview.mesh multiview.frag" ;;
        pipeline-switch)
            echo "quad.vert quad.frag quad_mesh.mesh quad_task.task quad_task.mesh" ;;
        queries)
            echo "queries.task queries.mesh triangle.frag" ;;
        edge-draws)
            echo "draw_id_direct.mesh draw_id.task draw_id.mesh triangle.frag" ;;
        link-errors)
            echo "emit.task quad.vert triangle.mesh triangle.frag payload.mesh neg_payload20k.task neg_payload20k.mesh neg_shared40k.task neg_clip_read.frag" ;;
        cts-layouts)
            echo "cts_perprim256.mesh cts_perprim256.frag cts_pos_comp.mesh triangle.frag cts_over32kb_vert.mesh cts_over32kb_vert.frag cts_over32kb_prim.mesh cts_over32kb_prim.frag cts_io16.mesh cts_io16.frag" ;;
        global-invocation-id)
            echo "global_id.mesh global_id.task global_id_pair.task global_id_record.task global_id_task.mesh flat.frag" ;;
        provoking-last)
            echo "provoking_tri.mesh provoking_tri_split.mesh provoking_clip.mesh provoking_spill.mesh provoking_spill.frag provoking_spill_flat.mesh provoking_spill_flat.frag provoking_line.mesh provoking_line_split.mesh flat.frag" ;;
        lines)
            echo "line.mesh line.vert flat.frag" ;;
        *)
            echo "unknown case: $1" >&2
            exit 2 ;;
    esac
}

shaders=""
for mode do
    case_shaders=$(shaders_for_case "$mode")
    for s in $case_shaders; do
        case " $shaders " in
            *" $s "*) ;;
            *) shaders="$shaders $s" ;;
        esac
    done
done

compiler=""
if command -v glslangValidator >/dev/null 2>&1; then
    compiler="glslangValidator"
elif command -v glslc >/dev/null 2>&1; then
    compiler="glslc"
else
    echo "missing shader compiler: install glslangValidator or glslc" >&2
    exit 1
fi

have_spirv_val=0
if command -v spirv-val >/dev/null 2>&1; then
    have_spirv_val=1
fi

compile_shader() {
    shader=$1
    if [ "$compiler" = "glslangValidator" ]; then
        glslangValidator --quiet -V --target-env vulkan1.2 "$src/$shader" -o "$shader.spv"
    else
        stage=${shader##*.}
        glslc --target-env=vulkan1.2 --target-spv=spv1.4 -fshader-stage="$stage" \
            "$src/$shader" -o "$shader.spv"
    fi
    if [ "$have_spirv_val" -eq 1 ]; then
        spirv-val --target-env vulkan1.2 "$shader.spv"
    fi
}

src=$(cd "$(dirname "$0")" && pwd)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/kosm-mesh.XXXXXXXX")
tmp=$(cd "$tmp" && pwd)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"

"${CC:-cc}" -std=c11 -O2 -Wall -Wextra "$src/mesh.c" -lvulkan -o mesh

for shader in $shaders; do
    compile_shader "$shader"
done

passed=0
skipped=0
failed=0
for mode do
    set +e
    ./mesh "$mode"
    rc=$?
    set -e
    if [ "$rc" -eq 0 ]; then
        echo "PASS: $mode"
        passed=$((passed + 1))
    elif [ "$rc" -eq 77 ]; then
        skipped=$((skipped + 1))
    else
        echo "FAIL: $mode (rc=$rc)" >&2
        failed=$((failed + 1))
    fi
done

echo "Summary: $passed passed, $skipped skipped, $failed failed"
if [ "$failed" -ne 0 ]; then
    exit 1
fi
if [ "$passed" -eq 0 ]; then
    exit 77
fi
