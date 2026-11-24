# Copyright (c) OpenMMLab. All rights reserved.
from .dinov3 import DINOv3Backbone
from .dinofpn import DINOv3STAs
from .dinov3_lora import DINOv3Backbonelora

__all__ = [
    'DINOv3Backbone',
    'DINOv3STAs',
    'DINOv3Backbonelora',
]
