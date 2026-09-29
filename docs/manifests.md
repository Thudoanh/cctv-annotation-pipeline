# Manifests

Manifests are durable JSONL records produced by future phases and stored locally under `manifests/` by default. The directory is ignored because it may contain data-specific paths and progress state; only its `.gitkeep` is versioned.

## Record types

- `ClipManifestRecord`: stable clip identity, Hugging Face location, decoded media metadata, and lifecycle state.
- `SampledFrameRecord`: stable frame identity, source clip, sampling decision, timestamp/index, local materialization path, and state.
- `AnnotationRecord`: model provenance, prediction count, Roboflow mapping, pre-annotation state, annotation state, review state, and optional future hard-case flags.

Every writer must validate records with `cctv_annotation.manifest.schemas`, enforce the documented IDs as uniqueness keys, and preserve human-authored state.
