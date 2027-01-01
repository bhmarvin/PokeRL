"""Gets pikapro ready for PokeRL v2.

Clones pikapro at the commit we test against into ``v2/.pikapro`` and applies
``v2/pikapro.patch``, which adds what we need from the engine: making a battle
from a written-down state, and PokeRL's inputs in the Python package.

    python v2/setup_pikapro.py            # clone and patch
    python v2/setup_pikapro.py --save     # write the patch from your edits

Needs git. Building needs Rust (and maturin for the Python package).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

URL = "https://github.com/spedr/pikapro-engine.git"
COMMIT = "bd86e0728a719207e564e6a3e05baf08c35d5f27"
HERE = Path(__file__).resolve().parent
CLONE = HERE / ".pikapro"
PATCH = HERE / "pikapro.patch"


def git(*args: str, cwd: Path = CLONE) -> bytes:
    return subprocess.run(["git", *args], cwd=cwd, check=True, stdout=subprocess.PIPE).stdout


def save() -> None:
    git("add", "--all", "--intent-to-add")
    PATCH.write_bytes(git("diff", "--no-color", "--no-ext-diff", COMMIT))
    print(f"Wrote {PATCH}")


def setup(source: str) -> None:
    if CLONE.exists():
        sys.exit(f"{CLONE} is already there. Rename it first if you want a fresh one.")
    # Line endings stay as they are in the repository, so that the patch
    # applies on Windows too.
    git("clone", "--config", "core.autocrlf=false", source, str(CLONE), cwd=HERE)
    git("checkout", "--quiet", COMMIT)
    git("apply", "--whitespace=nowarn", str(PATCH))
    print(f"pikapro {COMMIT[:7]} is ready in {CLONE}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--save", action="store_true", help="write the patch from the clone's changes")
    parser.add_argument("--source", default=URL, help="where to clone from")
    args = parser.parse_args()
    save() if args.save else setup(args.source)
