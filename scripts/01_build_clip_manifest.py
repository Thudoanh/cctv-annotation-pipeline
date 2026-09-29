"""Compatibility wrapper for ``python -m cctv_annotation.pipeline run --stage P1``."""

import sys

from cctv_annotation.pipeline.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["run", "--stage", "P1", *sys.argv[1:]]))
