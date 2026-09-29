"""P8: validate a YOLO-format reviewed export before publishing it."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import yaml

from cctv_annotation.pipeline.context import PipelineContext
from cctv_annotation.stages.base import PipelineStage, StageResult
from cctv_annotation.utils.files import atomic_write_json, stable_signature


class DatasetValidationStage(PipelineStage):
    name = "Dataset validation"
    phase_id = "P8"

    def validate_inputs(self, context: PipelineContext) -> None:
        if not (context.paths.exports_dir / "roboflow_export.json").is_file():
            raise RuntimeError("P8 requires a P7 Roboflow export")

    def run(self, context: PipelineContext) -> StageResult:
        metadata = json.loads((context.paths.exports_dir / "roboflow_export.json").read_text(encoding="utf-8"))
        root = Path(metadata["location"])
        report = _validate_yolo_export(root)
        atomic_write_json(context.paths.exports_dir / "validation_report.json", report)
        if report["status"] != "PASS":
            raise RuntimeError("P8 validation failed; P9 is blocked. See validation_report.json")
        return StageResult(report["images_checked"], 0, stable_signature(report))

    def validate_outputs(self, context: PipelineContext) -> None:
        report = context.paths.exports_dir / "validation_report.json"
        if not report.is_file():
            raise RuntimeError("P8 did not write validation_report.json")

    def is_complete(self, context: PipelineContext) -> bool:
        report = context.paths.exports_dir / "validation_report.json"
        if not report.is_file():
            return False
        return json.loads(report.read_text(encoding="utf-8")).get("status") == "PASS"


def _validate_yolo_export(root: Path) -> dict[str, object]:
    errors: list[str] = []
    warnings: list[str] = []
    data_yaml = root / "data.yaml"
    if not data_yaml.is_file():
        return {"status": "FAIL", "errors": ["missing data.yaml"], "warnings": [], "images_checked": 0}
    data = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = data.get("names", {})
    class_count = len(names)
    images: list[Path] = []
    for split in ("train", "valid", "test"):
        directory = root / split / "images"
        if directory.is_dir():
            images.extend(sorted(path for path in directory.iterdir() if path.is_file()))
    seen_stems: set[str] = set()
    annotation_ids: set[tuple[str, int, float, float, float, float]] = set()
    for image in images:
        if image.stem in seen_stems:
            errors.append(f"duplicate image id: {image.stem}")
        seen_stems.add(image.stem)
        try:
            import cv2
            decoded = cv2.imread(str(image))
            if decoded is None:
                errors.append(f"corrupt image: {image}")
        except ImportError:
            warnings.append("OpenCV unavailable; corrupt-image validation skipped")
        label = root / image.parent.parent.name / "labels" / f"{image.stem}.txt"
        if not label.is_file():
            warnings.append(f"missing label file (may be a negative image): {image.stem}")
            continue
        for line_number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), start=1):
            parts = line.split()
            if len(parts) != 5:
                errors.append(f"invalid label columns: {label}:{line_number}")
                continue
            try:
                class_id = int(parts[0]); x, y, width, height = map(float, parts[1:])
            except ValueError:
                errors.append(f"invalid label values: {label}:{line_number}")
                continue
            if class_id < 0 or class_id >= class_count:
                errors.append(f"invalid class id: {label}:{line_number}")
            if not 0 <= x <= 1 or not 0 <= y <= 1 or not 0 < width <= 1 or not 0 < height <= 1:
                errors.append(f"invalid normalized bbox: {label}:{line_number}")
            if x - width / 2 < 0 or y - height / 2 < 0 or x + width / 2 > 1 or y + height / 2 > 1:
                errors.append(f"bbox outside image bounds: {label}:{line_number}")
            annotation_id = (image.stem, class_id, x, y, width, height)
            if annotation_id in annotation_ids:
                errors.append(f"duplicate annotation id: {annotation_id}")
            annotation_ids.add(annotation_id)
    return {
        "status": "PASS" if not errors else "FAIL", "errors": errors, "warnings": warnings,
        "images_checked": len(images), "annotations_checked": len(annotation_ids),
        "split_image_counts": dict(Counter(image.parent.parent.name for image in images)),
    }
