# Copyright 2025 LunarG, Inc.
# Copyright 2025 Google LLC
# SPDX-License-Identifier: MIT

# macOS's linker wants to be told that undefined names are found at run time.
# GNU ld reads the same words as a symbol to keep undefined, so they stay
# Apple's.
kk_link_args_undefined = []
if host_machine.system() == 'darwin'
  kk_link_args_undefined = ['-Wl,-undefined,dynamic_lookup']
endif

# The bridge for Apple's paravirtualized graphics device: shaders and the
# kernels of libkk go through src/air.
# Kosmodrom (bridge/remote) is a guest too: its shaders are AIR as well.
kk_bridge_pvg = get_option('kosmickrisp-bridge') in ['pvg', 'kosm']

subdir('bridge')
subdir('compiler')
subdir('util')
subdir('clc')
subdir('libkk')
subdir('vulkan')
if with_kosm_split
  subdir('split')
endif

executable(
    'kosmicomp',
    files('kosmicomp.c'),
    dependencies : [idep_nir, idep_vtn, idep_vulkan_runtime_headers, idep_vulkan_util_headers],
    link_with: [libkk],
    link_args: kk_link_args_undefined,
)
