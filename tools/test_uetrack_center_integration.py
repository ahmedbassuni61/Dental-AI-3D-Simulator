#!/usr/bin/env python3
"""
Unit tests for UETrackCenterHead integration.
Tests forward pass, loss calculation, backward gradients, and peak extraction.
"""

import os
import sys
import unittest
from pathlib import Path

# Add project root and detection module to sys.path
repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "detection"))

import torch
from mmdet.models.dense_heads.uetrack_center_head import UETrackCenterHead, gaussian_radius, gaussian2D


class TestUETrackCenterHead(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cpu")
        self.num_classes = 4
        self.in_channels = 256
        self.feat_channels = 256
        self.feat_stride = 4
        self.head = UETrackCenterHead(
            num_classes=self.num_classes,
            in_channels=self.in_channels,
            feat_channels=self.feat_channels,
            feat_stride=self.feat_stride,
            loss_center_weight=1.0,
            loss_offset_weight=1.0,
            loss_size_weight=2.0,
            score_thr=0.01,
            test_topk=50,
        ).to(self.device)

    def test_gaussian_utils(self):
        r = gaussian_radius((40.0, 40.0), min_overlap=0.3)
        self.assertGreater(r, 0)

        g = gaussian2D(radius=r, sigma=1.0)
        self.assertEqual(g.shape, (2 * r + 1, 2 * r + 1))
        self.assertAlmostEqual(float(g[r, r].item()), 1.0, places=4)

    def test_forward_pass(self):
        B, C, H, W = 2, 256, 50, 50
        x = torch.randn(B, C, H, W, device=self.device)
        heatmaps, offsets, sizes = self.head([x])

        self.assertEqual(len(heatmaps), 1)
        self.assertEqual(heatmaps[0].shape, (B, self.num_classes, H, W))
        self.assertEqual(offsets[0].shape, (B, 2, H, W))
        self.assertEqual(sizes[0].shape, (B, 2, H, W))

        # Heatmap must be probabilities in [0, 1]
        self.assertTrue((heatmaps[0] >= 0.0).all())
        self.assertTrue((heatmaps[0] <= 1.0).all())

        # Sizes must be non-negative
        self.assertTrue((sizes[0] >= 0.0).all())

    def test_loss_computation_and_backward(self):
        B, C, H, W = 2, 256, 50, 50
        x = torch.randn(B, C, H, W, device=self.device, requires_grad=True)
        heatmaps, offsets, sizes = self.head([x])

        # Create dummy ground truth instances
        gt_instances = [
            {
                "bboxes": torch.tensor([[20.0, 20.0, 60.0, 60.0], [80.0, 40.0, 120.0, 100.0]], device=self.device),
                "labels": torch.tensor([0, 2], dtype=torch.long, device=self.device),
            },
            {
                "bboxes": torch.tensor([[40.0, 50.0, 90.0, 120.0]], device=self.device),
                "labels": torch.tensor([3], dtype=torch.long, device=self.device),
            },
        ]

        losses = self.head.loss_by_feat(heatmaps, offsets, sizes, gt_instances)

        self.assertIn("loss_center_heatmap", losses)
        self.assertIn("loss_offset", losses)
        self.assertIn("loss_size", losses)

        total_loss = losses["loss_center_heatmap"] + losses["loss_offset"] + losses["loss_size"]
        self.assertFalse(torch.isnan(total_loss))
        self.assertGreater(float(total_loss.item()), 0.0)

        # Verify gradient flow
        total_loss.backward()
        for name, param in self.head.named_parameters():
            if param.requires_grad:
                self.assertIsNotNone(param.grad, f"Gradient missing for {name}")

    def test_predict_and_peak_extraction(self):
        B, C, H, W = 2, 256, 40, 40
        x = torch.randn(B, C, H, W, device=self.device)
        heatmaps, offsets, sizes = self.head([x])

        batch_img_metas = [
            {"scale_factor": [1.0, 1.0]},
            {"scale_factor": [1.0, 1.0]},
        ]

        results = self.head.predict_by_feat(heatmaps, offsets, sizes, batch_img_metas, rescale=True)
        self.assertEqual(len(results), B)

        for res in results:
            if isinstance(res, dict):
                bboxes = res["bboxes"]
                scores = res["scores"]
                labels = res["labels"]
            else:
                bboxes = res.bboxes
                scores = res.scores
                labels = res.labels

            self.assertEqual(bboxes.dim(), 2)
            if bboxes.shape[0] > 0:
                self.assertEqual(bboxes.shape[1], 4)
                self.assertEqual(scores.shape[0], bboxes.shape[0])
                self.assertEqual(labels.shape[0], bboxes.shape[0])

    def test_multi_level_fpn_fusion_and_backward(self):
        """Verify that multi-level FPN inputs (P2, P3, P4, P5) all receive gradients."""
        B, C = 2, 256
        p2 = torch.randn(B, C, 50, 50, device=self.device, requires_grad=True)
        p3 = torch.randn(B, C, 25, 25, device=self.device, requires_grad=True)
        p4 = torch.randn(B, C, 13, 13, device=self.device, requires_grad=True)
        p5 = torch.randn(B, C, 7, 7, device=self.device, requires_grad=True)

        feats = [p2, p3, p4, p5]
        heatmaps, offsets, sizes = self.head(feats)

        gt_instances = [
            {
                "bboxes": torch.tensor([[10.0, 10.0, 50.0, 50.0]], device=self.device),
                "labels": torch.tensor([1], dtype=torch.long, device=self.device),
            },
            {
                "bboxes": torch.tensor([[30.0, 30.0, 70.0, 80.0]], device=self.device),
                "labels": torch.tensor([2], dtype=torch.long, device=self.device),
            },
        ]

        losses = self.head.loss_by_feat(heatmaps, offsets, sizes, gt_instances)
        total_loss = losses["loss_center_heatmap"] + losses["loss_offset"] + losses["loss_size"]
        self.assertFalse(torch.isnan(total_loss))

        # Check total loss is finite and in expected untrained range (< 100.0)
        self.assertTrue(torch.isfinite(total_loss))
        self.assertLess(float(total_loss.item()), 100.0)

        total_loss.backward()

        # Every FPN input level MUST receive non-zero gradients (prevents DDP reduction errors)
        self.assertIsNotNone(p2.grad, "P2 gradient is None")
        self.assertIsNotNone(p3.grad, "P3 gradient is None")
        self.assertIsNotNone(p4.grad, "P4 gradient is None")
        self.assertIsNotNone(p5.grad, "P5 gradient is None")
        self.assertGreater(float(p2.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(p3.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(p4.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(p5.grad.abs().sum().item()), 0.0)


if __name__ == "__main__":
    unittest.main()

