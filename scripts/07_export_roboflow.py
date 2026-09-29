"""Compatibility wrapper for the P7 orchestration stage."""

import sys

from cctv_annotation.pipeline.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["finalize", "--stage", "P7", *sys.argv[1:]]))
