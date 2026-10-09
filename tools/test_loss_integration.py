#!/usr/bin/env python3
"""
Unit tests for DentalCompoundMaskLoss in DinoDental.
Tests:
1. Forward pass on standard mask logits and targets.
2. Backward pass and finite gradient verification.
3. Severe foreground/background imbalance test (e.g. 4x4 lesion in 28x28 RoI).
4. Edge cases: zero intersection, full intersection, empty ground truth.
5. Numerical stability check (no NaNs or Infs).
"""

import os
os.environ['MPLBACKEND'] = 'Agg'

import sys
import unittest
from pathlib import Path
import torch

_current_dir = Path(__file__).resolve().parent
_repo_root = _current_dir.parent
_detection_root = _repo_root / "detection"
for p in [str(_repo_root), str(_detection_root)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from mmdet.models.losses.dental_compound_losses import DentalCompoundMaskLoss


class TestDentalCompoundLoss(unittest.TestCase):

    def setUp(self):
        self.loss_module = DentalCompoundMaskLoss(
            bce_weight=1.0, dice_weight=1.0, loss_weight=1.0
        )

    def test_01_standard_forward_backward(self):
        # 4 RoI instances, mask grid 28x28
        preds = torch.randn(4, 28, 28, requires_grad=True)
        targets = (torch.rand(4, 28, 28) > 0.5).float()

        loss = self.loss_module(preds, targets)
        self.assertTrue(torch.is_tensor(loss))
        self.assertEqual(loss.dim(), 0)  # Scalar
        self.assertGreater(loss.item(), 0.0)
        self.assertFalse(torch.isnan(loss))
        self.assertFalse(torch.isinf(loss))

        loss.backward()
        self.assertIsNotNone(preds.grad)
        self.assertFalse(torch.isnan(preds.grad).any())

    def test_02_severe_pixel_imbalance(self):
        """
        Simulate early fissure caries:
        In a 28x28 RoI (784 pixels), only a 4x4 patch (16 pixels, ~2%) is foreground.
        Verify that compound loss produces strong gradient flow.
        """
        preds = torch.zeros(2, 28, 28, requires_grad=True)
        targets = torch.zeros(2, 28, 28)
        # 4x4 foreground lesion
        targets[:, 12:16, 12:16] = 1.0

        loss = self.loss_module(preds, targets)
        self.assertGreater(loss.item(), 0.0)
        loss.backward()

        # The gradients on the foreground lesion pixels must be significant
        fg_grad = preds.grad[:, 12:16, 12:16].abs().mean()
        bg_grad = preds.grad[:, :10, :10].abs().mean()

        # Foreground gradient should be substantially stronger than background gradient
        self.assertGreater(fg_grad.item(), bg_grad.item())

    def test_03_perfect_prediction(self):
        """When predictions strongly match targets, loss should be very small."""
        targets = torch.zeros(2, 28, 28)
        targets[:, 10:20, 10:20] = 1.0

        # High confidence matching targets
        preds = torch.full((2, 28, 28), -10.0)
        preds[:, 10:20, 10:20] = 10.0

        loss = self.loss_module(preds, targets)
        self.assertLess(loss.item(), 0.05)

    def test_04_empty_input(self):
        """Handle 0-element proposals gracefully."""
        preds = torch.empty(0, 28, 28, requires_grad=True)
        targets = torch.empty(0, 28, 28)
        loss = self.loss_module(preds, targets)
        self.assertEqual(loss.item(), 0.0)

    def test_05_weight_and_reduction(self):
        loss_sum = DentalCompoundMaskLoss(reduction="sum")
        preds = torch.randn(2, 14, 14)
        targets = (torch.rand(2, 14, 14) > 0.5).float()

        loss = loss_sum(preds, targets)
        self.assertGreater(loss.item(), 0.0)

    def test_06_framework_kwargs(self):
        """Verify MMDetection framework arguments like use_mask and kwargs are accepted."""
        loss_fn = DentalCompoundMaskLoss(
            bce_weight=1.0, dice_weight=1.0, loss_weight=1.0, use_mask=True, extra_param="ignored"
        )
        self.assertTrue(loss_fn.use_mask)
        preds = torch.randn(2, 28, 28)
        targets = (torch.rand(2, 28, 28) > 0.5).float()
        loss = loss_fn(preds, targets, labels=torch.tensor([0, 1]))
        self.assertGreater(loss.item(), 0.0)

    def test_07_multiclass_mask_head_slicing(self):
        """Verify FCNMaskHead format: pred (N, 4, 28, 28), target (N, 28, 28), label (N,)."""
        preds = torch.randn(25, 4, 28, 28, requires_grad=True)
        targets = (torch.rand(25, 28, 28) > 0.5).float()
        labels = torch.randint(0, 4, (25,))

        loss = self.loss_module(preds, targets, labels)
        self.assertTrue(torch.is_tensor(loss))
        self.assertEqual(loss.dim(), 0)
        self.assertGreater(loss.item(), 0.0)

        # Backward pass
        loss.backward()
        self.assertIsNotNone(preds.grad)
        self.assertEqual(preds.grad.shape, (25, 4, 28, 28))
        self.assertTrue(torch.isfinite(preds.grad).all())


if __name__ == "__main__":
    unittest.main()
