"""Compatibility wrapper for the P2 orchestration stage."""

import sys

from cctv_annotation.pipeline.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["run", "--stage", "P2", *sys.argv[1:]]))
