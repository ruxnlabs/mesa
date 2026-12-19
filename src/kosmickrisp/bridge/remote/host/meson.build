# Copyright 2026 the Guesthouse authors
# SPDX-License-Identifier: MIT
#
# libkosm_host: the Mac helper's half of Kosmodrom (PROTOCOL.md section 12), a dylib
# the Rust helper loads with dlopen (GUESTHOUSE_KOSM_HOST). macOS only.
#
# Not yet reached from bridge/meson.build: a meson.build outside Mesa's tree
# builds these files with the variables below set to absolute paths.
#
# Inputs (set by the including meson.build or defaulted here):
#   kosm_host_bridge_m  this tree's upstream bridge/*.m (no ARC) and
#                       vk_to_mtl_map.c
#   kosm_host_inc       include_directories for bridge/, vulkan/, include/,
#                       src/ and their generated headers
#   kosm_host_deps      dependencies (Vulkan and util headers)

kosm_host_files = files(
  'kosm_host_decode.c',
  'kosm_host_extra.m',
  'kosm_host_own.c',
  'kosm_host_pieces.c',
  'kosm_host_ring.c',
  'kosm_host_surface.m',
  'kosm_host_vdec.m',
)

# The pipeline module is written for ARC; the bridge's .m files are not.
libkosm_host_pipeline = static_library(
  'kosm_host_pipeline',
  files('kosm_host_pipeline.m'),
  include_directories : kosm_host_inc,
  dependencies : kosm_host_deps,
  objc_args : ['-fobjc-arc', '-Wno-unguarded-availability-new'],
  gnu_symbol_visibility : 'hidden',
)

libkosm_host = shared_library(
  'kosm_host',
  [kosm_host_files, kosm_host_bridge_m],
  include_directories : kosm_host_inc,
  dependencies : [kosm_host_deps,
                  dependency('appleframeworks',
                             modules : ['Foundation', 'Metal', 'QuartzCore',
                                        'IOSurface'])],
  link_with : libkosm_host_pipeline,
  c_args : ['-DNDEBUG'],
  objc_args : ['-Wno-unguarded-availability-new', '-DNDEBUG'],
  gnu_symbol_visibility : 'hidden',
  install : false,
)

# The fuzz harness (fuzz/kosm_host_fuzz.c): the helper's sources and the
# harness in one program. fuzz/build.sh builds it with the address sanitizer,
# which is how it is run (its head says how).
kosm_host_fuzz = executable(
  'kosm_host_fuzz',
  [kosm_host_files, kosm_host_bridge_m, files('fuzz/kosm_host_fuzz.c')],
  include_directories : kosm_host_inc,
  dependencies : [kosm_host_deps,
                  dependency('appleframeworks',
                             modules : ['Foundation', 'Metal', 'QuartzCore',
                                        'IOSurface'])],
  link_with : libkosm_host_pipeline,
  c_args : ['-DNDEBUG'],
  objc_args : ['-Wno-unguarded-availability-new', '-DNDEBUG'],
  build_by_default : false,
  install : false,
)
