# Annotation guideline

The baseline label taxonomy is defined only in `configs/classes.yaml`: `car`, `motorcycle`, `bus`, and `truck`.

- Label visible objects of a configured class, including objects at a frame edge.
- Draw the box tightly around the visible extent of partially visible or occluded objects; do not invent the hidden extent.
- Correct missed objects, wrong classes, and loose or shifted predicted boxes.
- Retain small objects when they can be identified reliably; use the future hard-case workflow when unsure.
- Treat YOLO labels as suggestions. They require human review before approval.

Detailed class definitions, ambiguity handling, and quality thresholds are deferred until the annotation team and target model requirements are confirmed.
