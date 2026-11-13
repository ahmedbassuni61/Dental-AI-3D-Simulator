# Copyright (c) OpenMMLab. All rights reserved.
from .dinov2 import DINOv2Backbone, DINOv2Backbonelora
from .dinov3 import DINOv3Backbone
from .dinofpn import DINOv3STAs
from .dinov3_lora import DINOv3Backbonelora

__all__ = [
    'DINOv2Backbone',
    'DINOv2Backbonelora',
    'DINOv3Backbone',
    'DINOv3STAs',
    'DINOv3Backbonelora',
]
