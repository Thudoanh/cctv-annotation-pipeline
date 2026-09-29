# Annotation workflow

1. A selected frame begins as `PENDING`.
2. YOLO suggestions are attached as editable pre-annotations and the pre-annotation state becomes `PREANNOTATED`.
3. An annotator corrects misses, edge-boundary objects, partially visible or occluded objects, small objects, wrong classes, and inaccurate boxes. The annotation state becomes `HUMAN_CORRECTED`.
4. A reviewer checks the corrected image (`REVIEWED`) and accepts it (`APPROVED`) or returns it for correction according to the later operational policy.
5. Any processing failure becomes `FAILED`; it is not silently treated as complete.

No automatic prediction is ground truth. Remote platform state must be synchronized into the manifest instead of inferred locally.
