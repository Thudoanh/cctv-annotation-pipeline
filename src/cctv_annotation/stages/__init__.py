"""Stage implementations registered by the pipeline registry."""

from .p1_manifest import ClipManifestStage
from .p2_sampling import UniformSamplingStage
from .p3_extraction import FrameExtractionStage
from .p4_preannotation import YoloPreannotationStage
from .p5_roboflow_upload import RoboflowUploadStage
from .p7_export import RoboflowExportStage
from .p8_validation import DatasetValidationStage
from .p9_huggingface_push import HuggingFacePushStage

__all__ = [
    "ClipManifestStage", "UniformSamplingStage", "FrameExtractionStage", "YoloPreannotationStage",
    "RoboflowUploadStage", "RoboflowExportStage", "DatasetValidationStage", "HuggingFacePushStage",
]
