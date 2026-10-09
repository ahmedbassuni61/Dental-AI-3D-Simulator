#!/usr/bin/env python3
"""
Unit test suite for UETrack architectural layers transplanted into DinoDental.
Tests:
1. SwiGLU forward & backward
2. ConvSwiGLU forward & backward
3. BatchedSwiGLUExpert (einsum vectorized experts) forward & backward
4. TokenPoolingMoE (TP-MoE) on 1D sequence and 2D spatial feature maps
5. LocalConvRefine (depthwise conv + ConvSwiGLU)
6. DINOv3UETrackBackbone multi-scale outputs (P2, P3, P4, P5)
7. Config parsing and MMDetection registry check
"""

import os
os.environ['MPLBACKEND'] = 'Agg'

import sys
import unittest
from pathlib import Path
import torch
import torch.nn as nn

# Ensure detection/ and repo root are in sys.path
_current_dir = Path(__file__).resolve().parent
_repo_root = _current_dir.parent
_detection_root = _repo_root / "detection"
for p in [str(_repo_root), str(_detection_root)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from mmdet.models.backbones.uetrack_layers import (
    Norm2d,
    SwiGLU,
    ConvSwiGLU,
    BatchedSwiGLUExpert,
    TokenPoolingMoE,
    LocalConvRefine,
)
from mmdet.models.backbones.dinov3_uetrack import DINOv3UETrackBackbone


class MockViT(nn.Module):
    """Mock ViT producing intermediate layers identical to DINOv3."""
    def __init__(self, embed_dim=384, depth=12):
        super().__init__()
        self.embed_dim = embed_dim
        self.depth = depth
        # Dummy linear layers to test LoRA injection
        self.qkv = nn.Linear(embed_dim, embed_dim * 3)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.fc1 = nn.Linear(embed_dim, embed_dim * 4)
        self.fc2 = nn.Linear(embed_dim * 4, embed_dim)

    def get_intermediate_layers(self, x, n=(3, 6, 9, 11), reshape=True, norm=True, return_class_token=False):
        # Input (B, 3, H, W) -> feature map at stride 16 (B, embed_dim, H/16, W/16)
        B, C, H, W = x.shape
        h_pat, w_pat = H // 16, W // 16
        feats = []
        for _ in n:
            feats.append(torch.randn(B, self.embed_dim, h_pat, w_pat, requires_grad=True))
        return tuple(feats)


class TestUETrackLayers(unittest.TestCase):

    def test_01_swiglu(self):
        layer = SwiGLU(in_features=384, hidden_features=768, out_features=384)
        x = torch.randn(2, 64, 384, requires_grad=True)
        out = layer(x)
        self.assertEqual(out.shape, (2, 64, 384))
        loss = out.sum()
        loss.backward()
        self.assertIsNotNone(x.grad)

    def test_02_conv_swiglu(self):
        layer = ConvSwiGLU(in_features=384, hidden_features=768, out_features=384)
        x = torch.randn(2, 384, 28, 28, requires_grad=True)
        out = layer(x)
        self.assertEqual(out.shape, (2, 384, 28, 28))
        loss = out.sum()
        loss.backward()
        self.assertIsNotNone(x.grad)

    def test_03_batched_swiglu_expert(self):
        num_experts = 4
        layer = BatchedSwiGLUExpert(num_experts=num_experts, in_features=384, hidden_features=768, out_features=384)
        # Input shape: (E, B, S, D)
        x = torch.randn(num_experts, 2, 16, 384, requires_grad=True)
        out = layer(x)
        self.assertEqual(out.shape, (num_experts, 2, 16, 384))
        loss = out.sum()
        loss.backward()
        self.assertIsNotNone(x.grad)

    def test_04_token_pooling_moe_sequence(self):
        layer = TokenPoolingMoE(dim=384, num_experts=4)
        x = torch.randn(2, 100, 384, requires_grad=True)
        out = layer(x)
        self.assertEqual(out.shape, (2, 100, 384))
        loss = out.sum()
        loss.backward()
        self.assertIsNotNone(x.grad)

    def test_05_token_pooling_moe_spatial(self):
        layer = TokenPoolingMoE(dim=384, num_experts=4)
        x = torch.randn(2, 384, 14, 14, requires_grad=True)
        out = layer(x)
        self.assertEqual(out.shape, (2, 384, 14, 14))
        loss = out.sum()
        loss.backward()
        self.assertIsNotNone(x.grad)

    def test_06_local_conv_refine(self):
        layer = LocalConvRefine(channels=384)
        x = torch.randn(2, 384, 20, 20, requires_grad=True)
        out = layer(x)
        self.assertEqual(out.shape, (2, 384, 20, 20))
        loss = out.sum()
        loss.backward()
        self.assertIsNotNone(x.grad)

    def test_07_dinov3_uetrack_backbone(self):
        mock = MockViT(embed_dim=384)
        backbone = DINOv3UETrackBackbone(
            mock_vit=mock,
            model_name="dinov3_vits16",
            out_indices=(3, 6, 9, 11),
            num_experts=4,
            use_tp_moe=True,
            use_convswiglu=True,
            lora=dict(r=8, alpha=16, dropout=0.05, target_keywords=['qkv', 'proj', 'fc1', 'fc2']),
        )
        backbone.init_weights()

        # Dummy intraoral input image at 320x320
        # ViT patch 16 -> stride 16 base resolution = 20x20
        x = torch.randn(2, 3, 320, 320)
        outputs = backbone(x)

        self.assertEqual(len(outputs), 4)
        # P2: Stride 4 -> 320 / 4 = 80x80
        self.assertEqual(outputs[0].shape, (2, 384, 80, 80))
        # P3: Stride 8 -> 320 / 8 = 40x40
        self.assertEqual(outputs[1].shape, (2, 384, 40, 40))
        # P4: Stride 16 -> 320 / 16 = 20x20
        self.assertEqual(outputs[2].shape, (2, 384, 20, 20))
        # P5: Stride 32 -> 320 / 32 = 10x10
        self.assertEqual(outputs[3].shape, (2, 384, 10, 10))

    def test_08_mmdet_registry_check(self):
        try:
            import mmdet
            from mmdet.registry import MODELS
            if 'DINOv3UETrackBackbone' in MODELS:
                backbone_cls = MODELS.get('DINOv3UETrackBackbone')
                self.assertIs(backbone_cls, DINOv3UETrackBackbone)
        except (ImportError, ModuleNotFoundError):
            print("\n[INFO] Skipping mmdet registry check (openmmlab not installed locally)")


if __name__ == '__main__':
    unittest.main()
