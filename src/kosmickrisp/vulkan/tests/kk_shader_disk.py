# SPDX-License-Identifier: MIT

"""Check stage reuse across processes, with the same and changed options."""

import os
import pathlib
import subprocess
import sys
import tempfile


def run(env, mode, stats=True):
    child = subprocess.run(
        [sys.argv[1], mode], env=dict(env, KK_SHADER_STATS=str(int(stats))),
        stderr=subprocess.PIPE, text=True,
    )
    sys.stderr.write(child.stderr)
    child.check_returncode()
    reports = [s for s in child.stderr.splitlines() if s.startswith("kk-shader-v1 ")]
    assert len(reports) == int(stats)
    if stats:
        counts = dict(s.split("=") for s in reports[0].split()[1:])
        # Each run also builds an uncached reference and requests one copy.
        assert int(counts["compiled"]) == (1 if mode == "warm" else 2)
        assert int(counts["disk_hits"]) == int(mode == "warm")
        assert int(counts["memory_hits"]) == 1
        for field in ("compiled", "memory_hits", "disk_hits"):
            assert counts["fs_" + field] == counts[field]
        assert int(counts["failed"]) == 0
        assert int(counts["nir_to_air_ns"]) > 0


def damage(directory):
    """Overwrite the end of each stored library. Mesa's header before it stays."""
    files = [f for f in pathlib.Path(directory).rglob("*")
             if f.is_file() and f.name not in ("index", "marker")]
    assert files
    for f in files:
        f.write_bytes(f.read_bytes()[:-16] + b"\xa5" * 16)


with tempfile.TemporaryDirectory() as directory:
    env = dict(os.environ, MESA_SHADER_CACHE_DIR=directory, MESA_SHADER_CACHE_DISABLE="0",
               MESA_DISK_CACHE_MULTI_FILE="1",
               KK_AIR_CONSTANTS="1", KK_KOSM_ATOMIC64_LOCKS="0")
    run(env, "cold")
    run(env, "warm")
    run(env, "warm", stats=False)
    # A damaged file is a miss once. The library built then replaces it.
    damage(directory)
    run(env, "cold")
    run(env, "warm")
    run(dict(env, KK_AIR_CONSTANTS="0"), "cold")
    run(dict(env, KK_KOSM_ATOMIC64_LOCKS="1"), "cold")
