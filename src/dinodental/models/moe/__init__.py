"""DinoDental Mixture-of-Experts (MoE) Architecture Subpackage.

Surgically integrated from YOLO-Master for YOLO26m backbone enhancement.
"""

from .experts import EfficientExpertGroup, InvertedResidualExpert
from .loss import MoELoss
from .molora import MoLoRAConfig, MoLoRALinear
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
]
