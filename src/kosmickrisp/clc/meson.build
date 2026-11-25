# Copyright 2026 LunarG, Inc.
# Copyright 2026 Google LLC
# SPDX-License-Identifier: MIT

# With src/air in the build, kk_clc can also write each kernel as a Metal
# library (--air), for the bridge pvg, whose guest has no Metal compiler.
kk_clc_air = with_tools.contains('air') or kk_bridge_pvg

if get_option('precomp-compiler') == 'system'
  prog_kk_clc = find_program('kk_clc', native : true)
else
  prog_kk_clc = executable(
    'kk_clc',
    ['kk_clc.c'],
    link_with : [libmsl_compiler],
    include_directories : [inc_include, inc_src],
    c_args : [pre_args, no_override_init_args,
              '-DKK_CLC_AIR=@0@'.format(kk_clc_air ? 1 : 0)],
    link_args : [ld_args_build_id],
    dependencies : [idep_vtn, idep_nir, idep_mesautil] +
                   (kk_clc_air ? [idep_air] : []),
    # If we can run host binaries directly, just build kk_clc for the host.
    native : not meson.can_run_host_binaries(),
    install : get_option('install-precomp-compiler'),
  )
endif
