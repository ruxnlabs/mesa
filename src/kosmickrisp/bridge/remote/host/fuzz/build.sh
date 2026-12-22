#!/bin/sh
# usage: build.sh OUT_DIR GEN_DIR    (kosm_host_fuzz with the address sanitizer)
#
# Builds the helper's sources (as libkosm_host.dylib has them, the file list
# and flags of Guesthouse's mac/build-kosm-host.sh) and the harness into one
# program, OUT_DIR/kosm_host_fuzz, with -fsanitize=address. GEN_DIR holds
# Mesa's generated headers (src/util/format/u_format_gen.h,
# src/vulkan/util/vk_*.h), as a build of the dylib makes them.
set -e
[ $# -eq 2 ] || { sed -n 2p "$0"; exit 2; }
O=$1 G=$2
HO=$(cd "$(dirname "$0")/.." && pwd)
BR=$(cd "$HO/../.." && pwd)
S=$(cd "$BR/../.." && pwd)
T=$(cd "$S/.." && pwd)
mkdir -p "$O/obj"
FLAGS="-arch arm64 -std=c11 -O1 -g -fsanitize=address -fno-omit-frame-pointer -DNDEBUG -fvisibility=hidden
  -Wall -Wno-unguarded-availability-new -DHAVE_PTHREAD -DUSE_GCC_ATOMIC_BUILTINS -DHAVE_STRUCT_TIMESPEC
  -DVK_ENABLE_BETA_EXTENSIONS -I$HO -I$BR -I$S/kosmickrisp/vulkan -I$T/include -I$S -I$S/vulkan/runtime
  -I$S/vulkan/util -I$G/src -I$G/src/vulkan/util -I$G/src/util -I$G/src/util/format"
cc() { # SRC [extra flags]: an object when its source is newer
	src=$1; shift; o=$O/obj/$(basename "${src%.*}").o
	[ "$o" -nt "$src" ] && [ "$o" -nt "$0" ] && ! [ -n "$(find "$HO" "$HO/fuzz" "$BR" -maxdepth 1 -name '*.h' -newer "$o")" ] && return 0
	xcrun clang $FLAGS "$@" -c "$src" -o "$o" &
}
for f in kosm_host_decode.c kosm_host_extra.m kosm_host_own.c kosm_host_pieces.c kosm_host_ring.c \
	kosm_host_surface.m kosm_host_vdec.m; do cc "$HO/$f"; done
cc "$HO/kosm_host_pipeline.m" -fobjc-arc
for f in mtl_argument_table.m mtl_bridge.m mtl_buffer.m mtl_command_buffer.m mtl_command_queue.m \
	mtl_compiler.m mtl_device.m mtl_encoder.m mtl_heap.m mtl_render_state.m mtl_residency_set.m \
	mtl_sampler.m mtl_sync.m mtl_texture.m ns_process_info.m vk_to_mtl_map.c; do cc "$BR/$f"; done
cc "$HO/fuzz/kosm_host_fuzz.c"
wait
xcrun clang -arch arm64 -fsanitize=address -framework Foundation -framework Metal -framework QuartzCore \
	-framework IOSurface "$O"/obj/*.o -o "$O/kosm_host_fuzz"
echo "$O/kosm_host_fuzz"
