"""Process raw ScintPi files to lvl0 and lvl3.

Quote the pattern, so that the shell does not expand it:

    python example_process.py "/mfs/io/groups/uars/scintpi/sc007/scintpi3_20240812*_65*_18*.bin.zip"
"""

import argparse
import glob
import logging

from scintkit.pipeline import process

parser = argparse.ArgumentParser(description="Process raw ScintPi files to lvl0 and lvl3.")
parser.add_argument("pattern", help="raw files, .bin or .bin.zip, as a quoted glob pattern")
parser.add_argument("--output", default="output", help="folder for the lvl0 and lvl3 files (default: output)")
args = parser.parse_args()

logging.basicConfig(level=logging.INFO)
raw_files = sorted(glob.glob(args.pattern))
if not raw_files:
    raise FileNotFoundError(f"no files match {args.pattern}")
process(raw_files, args.output, mode="lvl3")
