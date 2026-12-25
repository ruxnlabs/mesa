# SPDX-License-Identifier: MIT

import os
import subprocess
import sys
import tempfile


def main():
    if len(sys.argv) != 3:
        sys.exit(2)
    gen, runner = sys.argv[1], sys.argv[2]
    with tempfile.TemporaryDirectory(prefix="air-rt-") as tmp:
        uber = os.path.join(tmp, "uber.metallib")
        null_sbt = os.path.join(tmp, "null_sbt.metallib")
        prep = os.path.join(tmp, "prep.metallib")
        subprocess.run([gen, uber, null_sbt, prep], check=True)
        res = subprocess.run([runner, uber, null_sbt, prep])
        sys.exit(res.returncode)


if __name__ == "__main__":
    main()
