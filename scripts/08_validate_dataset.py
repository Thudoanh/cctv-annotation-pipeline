"""Compatibility wrapper for the P8 orchestration stage."""

import sys

from cctv_annotation.pipeline.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["finalize", "--stage", "P8", *sys.argv[1:]]))
