"""Backward-compatibility shim for DinoDental Mixture-of-Experts (MoE) Architecture Subpackage.

Re-exports all components from `dinodental.models.yolo.moe` to guarantee 100%
compatibility with existing checkpoints and external imports.
"""

from ..yolo.moe.experts import EfficientExpertGroup, InvertedResidualExpert
from ..yolo.moe.loss import MoELoss
from ..yolo.moe.molora import (
    MoLoRAConfig,
    MoLoRALinear,
    MoLoRAConv2d,
    expand_molora_conv_layer,
    expand_molora_model,
    inject_molora_to_yolo,
    is_molora_layer,
)
from ..yolo.moe.modules import A2C2fMoE, ES_MOE, register_moe_modules
from ..yolo.moe.routers import BaseRouter, DentalSpatialRouter, UltraEfficientRouter

__all__ = [
    "BaseRouter",
    "UltraEfficientRouter",
    "DentalSpatialRouter",
    "InvertedResidualExpert",
    "EfficientExpertGroup",
    "ES_MOE",
    "A2C2fMoE",
    "register_moe_modules",
    "MoELoss",
    "MoLoRAConfig",
    "MoLoRALinear",
    "MoLoRAConv2d",
    "inject_molora_to_yolo",
    "is_molora_layer",
    "expand_molora_conv_layer",
    "expand_molora_model",
]
