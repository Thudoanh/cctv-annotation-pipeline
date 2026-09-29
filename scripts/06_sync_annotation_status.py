"""Compatibility wrapper for explicit human-review confirmation."""

import sys

from cctv_annotation.pipeline.cli import main


if __name__ == "__main__":
    raise SystemExit(main(["mark-review-complete", *sys.argv[1:]]))
