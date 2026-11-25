# Copyright 2026 Guesthouse contributors
# SPDX-License-Identifier: MIT

# A compiler from NIR to the form a Metal library holds: LLVM bitcode in
# Apple's dialect, "AIR", in a container of our own writing. No tool and no
# library of Apple's is used. See README.md.

# The form of a module of our own, air_ir.h, and what writes it as bitcode.
# Neither needs LLVM.
libair_ir = static_library(
  'air_ir',
  files('air_ir.c', 'air_bitcode.c'),
  include_directories : [inc_include, inc_src],
  dependencies : [idep_mesautil],
  gnu_symbol_visibility : 'hidden',
)

idep_air_ir = declare_dependency(
  link_with : libair_ir,
  include_directories : include_directories('.'),
  dependencies : [idep_mesautil],
)

# A module with every part of the form, checked and written.
air_ir_test = executable(
  'air_ir_test',
  files('air_ir_test.c'),
  include_directories : [inc_include, inc_src],
  dependencies : [idep_air_ir],
)
test('air_ir', air_ir_test, suite : ['air'])

# Who writes the bitcode: our own writer (in libair_ir), or LLVM through
# air_llvm.c, so that the two can be held against each other.
air_writer = get_option('air-writer')
air_files = files(
  'air_metallib.c',
  'air_nir.c',
  'air_spirv.c',
  'nir_to_air.c',
)
air_deps = [idep_nir, idep_vtn, idep_mesautil, idep_air_ir]
if air_writer == 'llvm'
  if not dep_llvm.found()
    error('-Dair-writer=llvm needs LLVM: -Dllvm=enabled')
  endif
  air_files += files('air_llvm.c')
  air_deps += dep_llvm
endif

libair = static_library(
  'air',
  air_files,
  include_directories : [inc_include, inc_src],
  c_args : [no_override_init_args,
            '-DAIR_WRITER_LLVM=@0@'.format(air_writer == 'llvm' ? 1 : 0)],
  dependencies : air_deps,
  gnu_symbol_visibility : 'hidden',
)

idep_air = declare_dependency(
  link_with : libair,
  include_directories : include_directories('.'),
  dependencies : air_deps,
)

executable(
  'airc',
  files('airc.c'),
  include_directories : [inc_include, inc_src],
  dependencies : [idep_air],
  install : true,
)

# The oracle is for development on a Mac: it prints Metal source for a SPIR-V
# shader through KosmicKrisp's nir_to_msl, whose files are built here as they
# are, so that the Vulkan driver is not needed.
if host_machine.system() == 'darwin'
  air_msl_dir = '../kosmickrisp/compiler'

  air_msl_nir_algebraic_c = custom_target(
    input : air_msl_dir / 'msl_nir_algebraic.py',
    output : 'msl_nir_algebraic.c',
    command : [
      prog_python, '@INPUT@', '-p', dir_compiler_nir,
    ],
    capture : true,
    depend_files : nir_algebraic_depends,
  )

  executable(
    'air_oracle',
    files(
      'air_oracle.c',
      'air_spirv.c',
      air_msl_dir / 'nir_to_msl.c',
      air_msl_dir / 'msl_type_inference.c',
      air_msl_dir / 'msl_iomap.c',
      air_msl_dir / 'msl_nir_gather_common.c',
      air_msl_dir / 'msl_nir_lower_common.c',
      air_msl_dir / 'msl_nir_lower_subgroups.c',
    ) + [air_msl_nir_algebraic_c],
    include_directories : [inc_include, inc_src, include_directories('../kosmickrisp', '../kosmickrisp/compiler')],
    c_args : [no_override_init_args],
    dependencies : [idep_nir, idep_vtn, idep_mesautil],
    gnu_symbol_visibility : 'hidden',
  )
endif

# The writer of bitcode held against LLVM's, for development on a Mac: the
# module LLVM's path builds, made again in our form and written by ours. The
# only one of the writer's files that links LLVM.
if host_machine.system() == 'darwin' and dep_llvm.found()
  executable(
    'air_from_llvm',
    files('air_from_llvm.c'),
    include_directories : [inc_include, inc_src],
    dependencies : [idep_air, idep_air_ir, dep_llvm],
  )
endif
