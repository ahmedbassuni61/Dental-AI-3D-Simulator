"""Modular neural networks and pipelines for tooth detection, segmentation, and fault classification."""

from .fault_encoder import (
    DinoV2Backbone,
    DinoV2FaultClassifier,
    ToothFaultClassifier,
    assign_detected_faults_to_teeth,
    attach_faults_to_instances,
)
from .caries_detector import CariesDinoV3Detector
from .sam2_finetune import (
    LoRALinear,
    SAM2_PIXEL_MEAN,
    SAM2_PIXEL_STD,
    compute_sam2_loss,
    configure_sam2_trainable_params,
    export_merged_state_dict,
    forward_sam2_train_batch,
    inject_hiera_lora,
    load_ultralytics_sam,
    merge_hiera_lora,
    save_ultralytics_sam2_checkpoint,
)
from .sam_segmenter import SamToothSegmenter
from .tooth_pipeline import (
    ToothFdiPipeline,
    ToothInstancePrediction,
    ToothPipelinePrediction,
)
from .view_classifier import (
    CANONICAL_VIEWS,
    DentalViewClassifier,
)
from .yolo_detector import (
    ToothDetection,
    ToothDetectionResult,
    YoloToothDetector,
)

__all__ = [
    "CariesDinoV3Detector",
    "DinoV2Backbone",
    "DinoV2FaultClassifier",
    "ToothFaultClassifier",
    "assign_detected_faults_to_teeth",
    "attach_faults_to_instances",
    "SamToothSegmenter",
    "LoRALinear",
    "SAM2_PIXEL_MEAN",
    "SAM2_PIXEL_STD",
    "compute_sam2_loss",
    "configure_sam2_trainable_params",
    "export_merged_state_dict",
    "forward_sam2_train_batch",
    "inject_hiera_lora",
    "load_ultralytics_sam",
    "merge_hiera_lora",
    "save_ultralytics_sam2_checkpoint",
    "ToothFdiPipeline",
    "ToothInstancePrediction",
    "ToothPipelinePrediction",
    "CANONICAL_VIEWS",
    "DentalViewClassifier",
    "ToothDetection",
    "ToothDetectionResult",
    "YoloToothDetector",
]
