"""Compatibility wrapper for the P3 orchestration stage."""

import sys

from cctv_annotation.pipeline.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["run", "--stage", "P3", *sys.argv[1:]]))
