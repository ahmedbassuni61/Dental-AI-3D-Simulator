"""DinoDental Mixture-of-Experts (MoE) Architecture Subpackage for YOLO26.

Surgically integrated from YOLO-Master for YOLO26m backbone enhancement.
"""

from .experts import EfficientExpertGroup, InvertedResidualExpert
from .loss import MoELoss
from .molora import (
    MoLoRAConfig,
    MoLoRALinear,
    MoLoRAConv2d,
    expand_molora_conv_layer,
    expand_molora_model,
    inject_molora_to_yolo,
    is_molora_layer,
)
from .modules import A2C2fMoE, ES_MOE, register_moe_modules
from .routers import BaseRouter, DentalSpatialRouter, UltraEfficientRouter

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
