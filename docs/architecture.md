# Architecture

## Boundaries

This repository turns existing CCTV clips into a reviewed annotation dataset. `data-acquisition` remains the source of truth for collection and trimming. `area-violation-detection` remains the source of truth for detector development, training, evaluation, and inference. This repository may consume a configured detector checkpoint for suggestions, but does not own model training.

## Data flow

Each future phase persists typed, JSON-serializable manifest records:

1. P1 lists the configured Hugging Face revision, lazy-downloads one video at a time only to probe it, then writes one `ClipManifestRecord` row to `manifests/clips.csv`.
2. P2 derives `SampledFrameRecord` entries from those clips.
3. P3 materializes selected image files and updates frame state.
4. P4 creates prediction artefacts and `AnnotationRecord` entries.
5. P5 uploads each image once and stores the Roboflow image mapping.
6. P6 observes human correction and review state; it must not fabricate it.
7. P7–P9 export, validate, and publish only approved data.

The pipeline runner owns ordering only; each phase is a `PipelineStage` with `validate_inputs()`, `run()`, `validate_outputs()`, and artifact-aware `is_complete()`. The production adapters use the documented `huggingface_hub` file-level APIs and Roboflow Python SDK. Runtime dependencies are optional so tests make no network calls.

## Orchestration and review gate

`python -m cctv_annotation.pipeline run` runs P1–P5 and then persists P6 as `WAITING_FOR_HUMAN`. `finalize` refuses P7–P9 until an operator runs `mark-review-complete --confirmed` after actual human annotation and review. That command records only a timestamped state transition; it never edits annotations.

Limited runs are fully isolated under `outputs/runs/limit-N/`, including manifests, state, frames, predictions, exports, and transient cache. They cannot write production manifests or reuse the production Roboflow mapping.

## P7–P9 safety

P7 requires `roboflow.approved_version` and downloads that exact reviewed Roboflow version. P8 validates the downloaded YOLO export before P9 can proceed. P9 requires an explicit `huggingface.dataset_version`, publishes under `versions/<dataset_version>/`, and checks for its metadata marker first, avoiding overwrite of the raw CCTV source or a pre-existing dataset version.

## State model

`PENDING`, `PREANNOTATED`, `HUMAN_CORRECTED`, `REVIEWED`, `APPROVED`, and `FAILED` are canonical status values. A prediction only moves pre-annotation state to `PREANNOTATED`; it is never a ground-truth annotation. Human edits and independent review are required before `APPROVED`.

## Idempotency and resume rules

- Use stable IDs: `clip_id` identifies a source clip and `frame_id` identifies a deterministic clip/timestamp/frame-index selection.
- Treat `(clip_id)` and `(frame_id)` as manifest uniqueness keys. Read existing manifests before appending; update the matching record atomically rather than adding a duplicate row.
- Sampling must be deterministic for the same clip plus sampling configuration. Never create another frame record for an already persisted `frame_id`.
- Persist the `frame_id → roboflow_image_id` mapping immediately after a successful upload. A retry must look it up before uploading, and use the remote image identity/idempotency capability where available.
- Never overwrite a remote human annotation or an `HUMAN_CORRECTED`, `REVIEWED`, or `APPROVED` record with a model result. Retries may only resume a safe incomplete operation.
- `APPROVED` records are terminal for normal runs. `FAILED` records retain failure context in a future error field and may be retried only by explicit operator policy.
- Capture input revisions, config versions, model name/version, and export version in manifests/state so a run can be reproduced and audited.

## Configuration and secrets

Paths, classes, model identity/path, Hugging Face repository IDs, and Roboflow workspace/project are configuration values. P0 permits credentials only through environment variable names `HF_TOKEN` and `ROBOFLOW_API_KEY`; config files contain only those names, never their values.
