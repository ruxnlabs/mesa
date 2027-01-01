# SPDX-License-Identifier: MIT

"""Check the same stage in several processes with an isolated Mesa disk cache."""

import os
import pathlib
import subprocess
import sys
import tempfile


def run(env, mode):
    subprocess.run([sys.argv[1], mode], env=env, check=True)


def damage(directory):
    """Overwrite the end of each stored library. Mesa's header before it stays."""
    files = [f for f in pathlib.Path(directory).rglob("*")
             if f.is_file() and f.name not in ("index", "marker")]
    assert files
    for f in files:
        f.write_bytes(f.read_bytes()[:-16] + b"\xa5" * 16)


with tempfile.TemporaryDirectory() as directory:
    env = dict(os.environ, MESA_SHADER_CACHE_DIR=directory, MESA_SHADER_CACHE_DISABLE="0",
               MESA_DISK_CACHE_MULTI_FILE="1")
    run(env, "cold")
    run(env, "warm")
    # A damaged file is a miss once. The library built then replaces it.
    damage(directory)
    run(env, "cold")
    run(env, "warm")
