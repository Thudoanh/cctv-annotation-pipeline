"""Command-line interface for ``python -m cctv_annotation.pipeline``."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from cctv_annotation.config import load_runtime_config
from cctv_annotation.pipeline.context import PipelineContext
from cctv_annotation.pipeline.runner import PipelineRunner


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    project_root = Path.cwd()
    context = PipelineContext.build(project_root, load_runtime_config(args.config), limit=getattr(args, "limit", None))
    runner = PipelineRunner(context)
    try:
        if args.command == "status":
            for phase, status in runner.status_lines():
                print(f"{phase} {status.value}")
            return 0
        if args.command == "mark-review-complete":
            runner.mark_review_complete(confirmed=args.confirmed)
            print("P6 DONE")
            return 0
        if args.command == "finalize":
            plan = runner.finalize(stage=args.stage, force=args.force, dry_run=args.dry_run)
        elif args.command in {"run", "resume"}:
            plan = runner.run(
                start=getattr(args, "from_phase", None), end=getattr(args, "to_phase", None),
                stage=getattr(args, "stage", None), force=args.force, dry_run=args.dry_run,
            )
        else:
            parser.error("unknown command")
        for item in plan:
            print(
                f"{item.phase_id} {item.action} — {item.reason} "
                f"[input: {item.inputs}; output: {item.outputs}]"
            )
        if args.command == "run" and not args.dry_run and plan and plan[-1].phase_id == "P5":
            print("WAITING_FOR_HUMAN_REVIEW")
        return 0
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        parser.exit(2, f"error: {error}\n")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m cctv_annotation.pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("run", "resume"):
        sub = subparsers.add_parser(command)
        sub.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
        sub.add_argument("--limit", type=int, default=None)
        sub.add_argument("--force", action="store_true")
        sub.add_argument("--dry-run", action="store_true")
        if command == "run":
            group = sub.add_mutually_exclusive_group()
            group.add_argument("--stage", choices=("P1", "P2", "P3", "P4", "P5"))
            sub.add_argument("--from", dest="from_phase", choices=("P1", "P2", "P3", "P4", "P5"))
            sub.add_argument("--to", dest="to_phase", choices=("P1", "P2", "P3", "P4", "P5"))
    final = subparsers.add_parser("finalize")
    final.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    final.add_argument("--limit", type=int, default=None)
    final.add_argument("--force", action="store_true")
    final.add_argument("--dry-run", action="store_true")
    final.add_argument("--stage", choices=("P7", "P8", "P9"))
    status = subparsers.add_parser("status")
    status.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    status.add_argument("--limit", type=int, default=None)
    review = subparsers.add_parser("mark-review-complete")
    review.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    review.add_argument("--limit", type=int, default=None)
    review.add_argument("--confirmed", action="store_true")
    return parser
