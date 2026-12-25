"""Fetch the official GoleStandard fonts (not bundled in this repo).

Fonts: https://github.com/esetu-solutions/gole-number-system-fonts
Licence: Gole Number System Community Licence v1.0
(https://www.esetu.in/gole-number-system/licence) - keep font files
unmodified, load only one build (Ligature or PUA) at a time, and keep the
attribution: Gole Number System\u2122 by eSetu Solutions Pvt. Ltd. \u2013 https://www.esetu.in
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", type=Path,
                        default=REPO_ROOT / "gole-number-system-fonts",
                        help="clone destination (default: "
                             "<repo>/gole-number-system-fonts)")
    args = parser.parse_args(argv)
    if args.dest.exists():
        print(f"{args.dest} already exists; nothing to do.")
        return 0
    if shutil.which("git") is None:
        print("git not found on PATH; install git, or run "
              "`npm install @gole-number-system/gole-core` instead.",
              file=sys.stderr)
        return 2
    cmd = ["git", "clone",
           "https://github.com/esetu-solutions/gole-number-system-fonts",
           str(args.dest)]
    print("Running:", " ".join(cmd))
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    sys.exit(main())
