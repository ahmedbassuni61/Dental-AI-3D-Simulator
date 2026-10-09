# Copyright (c) OpenMMLab. All rights reserved.
__all__ = []

try:
    from .bioclip import BiomedCLIPBackbone
    __all__.append('BiomedCLIPBackbone')
except ImportError:
    BiomedCLIPBackbone = None

try:
    from .dinov3_convnext import DinoV3ConvNeXt
    __all__.append('DinoV3ConvNeXt')
except ImportError:
    DinoV3ConvNeXt = None

try:
    from .dinov2 import DINOv2Backbone
    __all__.append('DINOv2Backbone')
except ImportError:
    DINOv2Backbone = None

try:
    from .dino_enhance import DINOv3STAs1
    __all__.append('DINOv3STAs1')
except ImportError:
    DINOv3STAs1 = None

try:
    from .dinov3 import DINOv3Backbone
    __all__.append('DINOv3Backbone')
except ImportError:
    DINOv3Backbone = None

try:
    from .dinofpn import DINOv3STAs
    __all__.append('DINOv3STAs')
except ImportError:
    DINOv3STAs = None

try:
    from .MoCoViTFPNBackbone import MoCoV3ViTFPNBackbone
    __all__.append('MoCoV3ViTFPNBackbone')
except ImportError:
    MoCoV3ViTFPNBackbone = None

try:
    from .dinov3_lora import DINOv3Backbonelora
    __all__.append('DINOv3Backbonelora')
except ImportError:
    DINOv3Backbonelora = None

try:
    from .dinov3_uetrack import DINOv3UETrackBackbone
    __all__.append('DINOv3UETrackBackbone')
except ImportError:
    DINOv3UETrackBackbone = None
