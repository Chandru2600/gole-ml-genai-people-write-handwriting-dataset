"""Download the Kaggle Gole Numerals dataset (not redistributed in this repo).

Dataset: https://www.kaggle.com/datasets/revelly/gole-numerals-dataset
Licence on Kaggle: "Other (specified in description)"; the description was
empty when checked on 2026-12-25, so use is limited to this assessment and
the data must not be redistributed. Requires a Kaggle account/API token
(configured for the Kaggle CLI) OR manual download of the zip from the
dataset page.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dest", type=Path,
                        default=Path(os.environ.get(
                            "GOLE_DATA_DIR", REPO_ROOT / "data")),
                        help="download directory (default: <repo>/data, "
                             "or $GOLE_DATA_DIR)")
    args = parser.parse_args(argv)
    dest = args.dest
    dest.mkdir(parents=True, exist_ok=True)
    print("Option A (Kaggle CLI):  kaggle datasets download -d "
          "revelly/gole-numerals-dataset -p", dest)
    print("Option B: download the zip manually from")
    print("  https://www.kaggle.com/datasets/revelly/gole-numerals-dataset")
    print("and unzip it into", dest / "kaggle")
    if shutil.which("kaggle") is None:
        print("Kaggle CLI not found on PATH; nothing downloaded. "
              "Install/configure it with your own Kaggle API token, "
              "or use Option B above.", file=sys.stderr)
        return 2
    try:
        subprocess.run(["kaggle", "datasets", "download", "-d",
                        "revelly/gole-numerals-dataset", "-p", str(dest),
                        "--unzip"], check=True)
    except Exception as e:
        print("Kaggle CLI download failed:", e, file=sys.stderr)
        print("Use Option B above.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
