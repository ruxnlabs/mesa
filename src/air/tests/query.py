# SPDX-License-Identifier: MIT

"""Compile every ray query stage, then exercise the libraries on Metal."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main(glslang, airc, query_test, metal=None):
    sources = Path(__file__).parent
    libraries = []
    with tempfile.TemporaryDirectory() as tmp:
        for stage, name in [('comp', 'kernel'), ('vert', 'vertex'),
                            ('frag', 'fragment'), ('task', 'object'),
                            ('mesh', 'mesh')]:
            source = sources / ('query.comp' if stage == 'comp' else 'query.glsl')
            spv = Path(tmp) / (stage + '.spv')
            library = spv.with_suffix('.metallib')
            reflection = spv.with_suffix('.json')
            subprocess.run([glslang, '-V', '--target-env', 'vulkan1.2', '-S', stage,
                            '-DTEST_' + stage, source, '-o', spv], check=True)
            subprocess.run([airc, '-o', library, '--reflect', reflection, spv],
                           env=dict(os.environ, KK_KOSM_RAY_QUERY='1'), check=True)
            info = json.loads(reflection.read_text())
            assert info['stage'] == name
            kind = 'buffer' if stage in ('task', 'mesh') else 'acceleration_structure'
            assert info['bindings'][0]['kind'] == kind
            assert info['bindings'][0]['slot'] == 0
            if stage == 'comp':
                assert info['bindings'][2]['query_sbt']
                assert info['bindings'][2]['slot'] == 2
            else:
                assert len(info['bindings']) == 1
            assert library.read_bytes().startswith(b'MTLB')
            libraries.append(library)

        if metal:
            root = Path(tmp) / 'root.metallib'
            subprocess.run([query_test, root], check=True)
            return subprocess.run([metal, *libraries, root]).returncode
    return 0


if __name__ == '__main__':
    sys.exit(main(*sys.argv[1:]))
