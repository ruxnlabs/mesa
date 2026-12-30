# Copyright 2026 Guesthouse contributors
# SPDX-License-Identifier: MIT

ks_entrypoints = custom_target(
  'ks_entrypoints',
  input : [vk_entrypoints_gen, vk_api_xml],
  output : ['ks_entrypoints.h', 'ks_entrypoints.c'],
  command : [
    prog_python, '@INPUT0@', '--xml', '@INPUT1@', '--proto', '--weak',
    '--out-h', '@OUTPUT0@', '--out-c', '@OUTPUT1@', '--prefix', 'ks',
    vulkan_gen_beta_arg,
  ],
  depend_files : vk_entrypoints_gen_depend_files,
)

ks_files = files(
  'ks_private.h',
  'ks_ring_helpers.h',
  'ks_transport.c',
  'ks_instance.c',
  'ks_wsi.c',
  'ks_device.c',
  'ks_memory.c',
  'ks_resource.c',
  'ks_descriptor.c',
  'ks_pipeline.c',
  'ks_cmd.c',
  'ks_sync.c',
)

ks_incs = [
  inc_include,
  inc_src,
  include_directories('../bridge/remote'),
  include_directories('../bridge/pvg/wire'),
]

ks_deps = [
  idep_vulkan_lite_runtime,
  idep_vulkan_wsi,
  idep_vulkan_util,
  idep_mesautil,
  dep_libdrm,
  dep_thread,
  dep_dl,
  dep_m,
]

if with_platform_wayland
  ks_deps += dep_wayland_client
endif

if with_platform_x11
  ks_deps += dep_xcb_dri3
endif

ks_c_args = [
  no_override_init_args,
  soong_compat_c_args,
]

ks_link_args = [
  ld_args_bsymbolic,
  ld_args_gc_sections,
  ld_args_build_id,
  vulkan_icd_link_args,
]

libvulkan_kosm_split = shared_library(
  'vulkan_kosm_split',
  [ks_files, ks_entrypoints, sha1_h],
  include_directories : ks_incs,
  dependencies : ks_deps,
  c_args : ks_c_args,
  link_args : ks_link_args,
  link_depends : vulkan_icd_link_depends,
  gnu_symbol_visibility : 'hidden',
  install : true,
)

ks_icd_file_name = libname_prefix + 'vulkan_kosm_split.' + libname_suffix

kosm_split_icd = custom_target(
  'kosm_split_icd',
  input : [vk_icd_gen, vk_api_xml],
  output : 'kosm_split_icd.' + vulkan_manifest_suffix,
  command : [
    prog_python, '@INPUT0@',
    '--api-version', '1.3', '--xml', '@INPUT1@',
    '--sizeof-pointer', sizeof_pointer,
    '--icd-lib-path', vulkan_icd_lib_path,
    '--icd-filename', ks_icd_file_name,
    '--out', '@OUTPUT@',
  ],
  build_by_default : true,
  install_dir : with_vulkan_icd_dir,
  install_tag : 'runtime',
  install : true,
)
