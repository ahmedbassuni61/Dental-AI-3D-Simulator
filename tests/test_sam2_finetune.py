import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

from dinodental.models.sam2_finetune import (  # noqa: E402
    SAM2_PIXEL_MEAN,
    SAM2_PIXEL_STD,
    LoRALinear,
    compute_sam2_loss,
    configure_sam2_trainable_params,
    export_merged_state_dict,
    forward_sam2_train_batch,
    inject_hiera_lora,
    load_ultralytics_sam,
    merge_hiera_lora,
    save_ultralytics_sam2_checkpoint,
)
from build_sam2_cache import (  # noqa: E402
    compute_top_left_letterbox_size,
    discover_yolo_splits,
    scale_instances_to_resized,
)
from sweep_postproc_thresholds import (  # noqa: E402
    BEST_POSTPROC_CONFIG,
    _apply_box_postproc_indices,
    _build_configs,
)
from train_sam2_iop import (  # noqa: E402
    Sam2IopDataset,
    collate_sam2_batch,
    jitter_box_xyxy,
    prepare_top_left_canvas,
    rasterize_scaled_polygons,
    update_early_stopping,
)


class MultiScaleAttention(nn.Module):
    """Minimal mock matching Ultralytics Hiera MultiScaleAttention class name and attributes."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv(x)
        q, _, _ = qkv.chunk(3, dim=-1)
        return self.proj(q)


class _DummyTrunk(nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.attn = MultiScaleAttention(dim)
        self.other = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.other(self.attn(x))


class _DummyNeck(nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.proj = nn.Conv2d(3, dim, kernel_size=1)


class _DummyPromptEncoder(nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.embed = nn.Linear(4, dim)

    def get_dense_pe(self) -> torch.Tensor:
        return torch.zeros(1, 8, 4, 4)

    def forward(self, points=None, boxes=None, masks=None):
        box_pts, _ = points
        n = box_pts.shape[0]
        sparse = self.embed(box_pts.reshape(n, 4)).unsqueeze(1)
        dense = torch.zeros(n, 8, 4, 4, device=box_pts.device, dtype=box_pts.dtype)
        return sparse, dense


class _DummyMaskDecoder(nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.mask_conv = nn.Conv2d(dim, 4, kernel_size=1)
        self.iou_head = nn.Linear(dim, 4)

    def predict_masks(
        self,
        image_embeddings,
        image_pe,
        sparse_prompt_embeddings,
        dense_prompt_embeddings,
        repeat_image=False,
        high_res_features=None,
    ):
        n = sparse_prompt_embeddings.shape[0]
        feat = image_embeddings.expand(n, -1, -1, -1) + dense_prompt_embeddings
        attn_bias = sparse_prompt_embeddings.mean(dim=1).unsqueeze(-1).unsqueeze(-1)
        feat = feat + attn_bias
        masks_4 = self.mask_conv(feat)
        masks_up = F.interpolate(masks_4, size=(16, 16), mode="bilinear", align_corners=False)
        iou_pred = torch.sigmoid(self.iou_head(sparse_prompt_embeddings.mean(dim=1)))
        return masks_up, iou_pred, None, None


class _DummySAM2Model(nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.backbone_stride = 16
        self.num_feature_levels = 1
        self.directly_add_no_mem_embed = True
        self.use_high_res_features_in_sam = False
        self.no_mem_embed = nn.Parameter(torch.zeros(1, 1, dim))
        self.memory_encoder = nn.Linear(dim, dim)
        self.image_encoder = nn.Module()
        self.image_encoder.trunk = _DummyTrunk(dim)
        self.image_encoder.neck = _DummyNeck(dim)
        self.sam_prompt_encoder = _DummyPromptEncoder(dim)
        self.sam_mask_decoder = _DummyMaskDecoder(dim)

    def forward_image(self, x: torch.Tensor):
        b = x.shape[0]
        feat = self.image_encoder.neck.proj(x)
        # Exercise trunk MultiScaleAttention cleanly
        tokens = self.image_encoder.trunk(feat.flatten(2).transpose(1, 2))
        feat = feat + tokens.transpose(1, 2).view_as(feat) * 0.1
        feat = F.adaptive_avg_pool2d(feat, (x.shape[-2] // 16, x.shape[-1] // 16))
        return {"vision_features": feat}

    def _prepare_backbone_features(self, backbone_out):
        f = backbone_out["vision_features"]
        hw = f.flatten(2).permute(2, 0, 1)  # (HW, B, C)
        return None, [hw], None, None


class TestSam2Finetune(unittest.TestCase):
    def test_lora_zero_init_identity_and_exact_merge(self) -> None:
        torch.manual_seed(0)
        base = nn.Linear(12, 6, bias=True)
        x = torch.randn(4, 12)
        orig_out = base(x).detach()

        lora = LoRALinear(base, r=4, alpha=8.0, dropout=0.0)
        self.assertTrue(torch.allclose(lora(x), orig_out, atol=1e-6))

        # Mutate lora_B away from zero and verify merged layer equals LoRALinear forward
        with torch.no_grad():
            lora.lora_B.normal_(0.0, 0.25)
        adapted_out = lora(x).detach()
        merged = lora.merge()
        self.assertIsInstance(merged, nn.Linear)
        self.assertTrue(torch.allclose(merged(x), adapted_out, atol=1e-5))

    def test_configure_freeze_lora_and_backward_step(self) -> None:
        model = _DummySAM2Model(dim=8)
        cfg = configure_sam2_trainable_params(model, encoder_mode="lora", base_lr=1e-3, encoder_lr_scale=0.5, lora_r=4)
        self.assertEqual(len(cfg["lora_layers"]), 2)
        self.assertFalse(model.memory_encoder.weight.requires_grad)
        self.assertFalse(model.image_encoder.trunk.other.weight.requires_grad)
        self.assertFalse(model.image_encoder.trunk.attn.qkv.base_layer.weight.requires_grad)
        self.assertTrue(model.image_encoder.trunk.attn.qkv.lora_A.requires_grad)
        self.assertTrue(model.image_encoder.neck.proj.weight.requires_grad)
        self.assertTrue(model.sam_mask_decoder.mask_conv.weight.requires_grad)
        self.assertAlmostEqual(cfg["encoder_lr"], 5e-4, places=7)

        images = torch.randn(2, 3, 64, 64)
        boxes = [torch.tensor([[4.0, 4.0, 32.0, 32.0], [20.0, 20.0, 50.0, 50.0]]), torch.tensor([[8.0, 8.0, 40.0, 40.0]])]
        targets = [torch.ones(2, 32, 32), torch.ones(1, 32, 32)]

        outs = forward_sam2_train_batch(model, images, boxes, mask_out_size=32)
        losses = []
        for out, tgt in zip(outs, targets):
            self.assertIsNotNone(out)
            loss_i, stats = compute_sam2_loss(out[0], out[1], tgt)
            self.assertTrue(torch.isfinite(loss_i))
            self.assertIn("focal", stats)
            losses.append(loss_i)

        total_loss = torch.stack(losses).mean()
        total_loss.backward()

        self.assertIsNotNone(model.image_encoder.trunk.attn.qkv.lora_B.grad)
        self.assertIsNone(model.image_encoder.trunk.attn.qkv.base_layer.weight.grad)
        self.assertIsNone(model.memory_encoder.weight.grad)

    def test_checkpoint_export_strips_lora_and_loads_weights_only(self) -> None:
        model = _DummySAM2Model(dim=8)
        inject_hiera_lora(model, r=4, alpha=8.0, dropout=0.0)
        with torch.no_grad():
            model.image_encoder.trunk.attn.proj.lora_B.fill_(0.2)

        merged_sd = export_merged_state_dict(model)
        self.assertFalse(any("lora_" in k or "base_layer" in k for k in merged_sd))
        self.assertIn("image_encoder.trunk.attn.proj.weight", merged_sd)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "iop_best_sam2.1_t.pt"
            save_ultralytics_sam2_checkpoint(model, ckpt, meta={"arch": "sam2.1_t", "epoch": 1})
            self.assertTrue(ckpt.exists())
            meta_file = ckpt.with_name("iop_best_sam2.1_t_meta.json")
            self.assertTrue(meta_file.exists())
            loaded = torch.load(ckpt, map_location="cpu", weights_only=True)
            self.assertIn("model", loaded)

            fresh = _DummySAM2Model(dim=8)
            fresh.load_state_dict(loaded["model"], strict=True)

        merge_hiera_lora(model)
        self.assertIsInstance(model.image_encoder.trunk.attn.qkv, nn.Linear)

    def test_letterbox_padding_jitter_and_split_leak_guard(self) -> None:
        nw, nh = compute_top_left_letterbox_size(4000, 3000, target_size=1024)
        self.assertEqual((nw, nh), (1024, 768))

        rgb = np.full((nh, nw, 3), 200, dtype=np.uint8)
        tensor = prepare_top_left_canvas(rgb, imgsz=1024, pad_value=114)
        self.assertEqual(tuple(tensor.shape), (3, 1024, 1024))
        expected_pad_c0 = (114.0 - SAM2_PIXEL_MEAN[0]) / SAM2_PIXEL_STD[0]
        self.assertAlmostEqual(float(tensor[0, 900, 100]), expected_pad_c0, places=4)

        class _Inst:
            def __init__(self) -> None:
                self.fdi = 11
                self.contours = [[(400, 300), (800, 300), (800, 900), (400, 900)]]

        scaled = scale_instances_to_resized([_Inst()], 4000, 3000, nw, nh)
        self.assertEqual(len(scaled), 1)
        masks = rasterize_scaled_polygons(scaled, imgsz=1024, mask_out_size=512)
        self.assertEqual(tuple(masks.shape), (1, 512, 512))
        self.assertGreater(int(masks.sum()), 0)

        import random
        rng = random.Random(123)
        jbox = jitter_box_xyxy([100.0, 100.0, 200.0, 200.0], max_w=nw, max_h=nh, jitter_frac=0.10, rng=rng)
        self.assertTrue(90.0 <= jbox[0] <= 110.0)
        self.assertTrue(jbox[2] > jbox[0] and jbox[3] > jbox[1])

        with tempfile.TemporaryDirectory() as tmp:
            yolo = Path(tmp) / "yolo_views"
            for sp, pids in [("train", ["Patient_1", "Patient_2"]), ("val", ["Patient_3"]), ("test", ["Patient_2"])]:
                d = yolo / "lower" / "images" / sp
                d.mkdir(parents=True, exist_ok=True)
                for p in pids:
                    (d / f"{p}_lower_occlusal.png").write_bytes(b"")
            with self.assertRaises(ValueError):
                discover_yolo_splits(yolo)

    def test_sam2_iop_dataset_and_collate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp)
            (cache / "train" / "images").mkdir(parents=True)
            (cache / "train" / "labels").mkdir(parents=True)

            import cv2
            img = np.full((64, 96, 3), 150, dtype=np.uint8)
            cv2.imwrite(str(cache / "train" / "images" / "Patient_1_front.jpg"), img)
            lbl = {
                "sample_id": "Patient_1_front",
                "patient_id": "Patient_1",
                "view": "front",
                "resized_h": 64,
                "resized_w": 96,
                "target_size": 128,
                "instances": [
                    {
                        "fdi": 11,
                        "bbox_xyxy": [10.0, 10.0, 40.0, 50.0],
                        "polygons": [[[10.0, 10.0], [40.0, 10.0], [40.0, 50.0], [10.0, 50.0]]],
                    }
                ],
            }
            (cache / "train" / "labels" / "Patient_1_front.json").write_text(json.dumps(lbl), encoding="utf-8")
            idx_rows = [
                {
                    "sample_id": "Patient_1_front",
                    "patient_id": "Patient_1",
                    "view": "front",
                    "image_rel": "train/images/Patient_1_front.jpg",
                    "label_rel": "train/labels/Patient_1_front.json",
                    "resized_w": 96,
                    "resized_h": 64,
                    "num_instances": 1,
                }
            ]
            (cache / "train_index.json").write_text(json.dumps(idx_rows), encoding="utf-8")

            ds = Sam2IopDataset(cache, split="train", imgsz=128, mask_out_size=64, augment=True, seed=7)
            item = ds[0]
            self.assertEqual(tuple(item["image"].shape), (3, 128, 128))
            self.assertEqual(tuple(item["boxes"].shape), (1, 4))
            self.assertEqual(tuple(item["masks"].shape), (1, 64, 64))
            batch = collate_sam2_batch([item, item])
            self.assertEqual(tuple(batch["images"].shape), (2, 3, 128, 128))
            self.assertEqual(len(batch["boxes"]), 2)

    def test_load_ultralytics_sam_missing_raises_immediately(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_ultralytics_sam("does_not_exist_custom_sam2.pt")

    def test_early_stopping_patience_five(self) -> None:
        best = 0.9600
        no_imp = 0
        # Improvement resets counter
        imp, best, no_imp, stop = update_early_stopping(0.9750, best, no_imp, patience=5)
        self.assertTrue(imp)
        self.assertEqual(no_imp, 0)
        self.assertFalse(stop)

        # Epochs without improvement count up and stop on the 5th miss
        for step in range(1, 5):
            imp, best, no_imp, stop = update_early_stopping(0.9740, best, no_imp, patience=5)
            self.assertFalse(imp)
            self.assertEqual(no_imp, step)
            self.assertFalse(stop)
        imp, best, no_imp, stop = update_early_stopping(0.9750, best, no_imp, patience=5)
        self.assertFalse(imp)
        self.assertEqual(no_imp, 5)
        self.assertTrue(stop)

        # Patience <= 0 disables early stopping
        _, _, count_inf, stop_inf = update_early_stopping(0.9000, best, 10, patience=0)
        self.assertEqual(count_inf, 11)
        self.assertFalse(stop_inf)

    def test_single_best_postproc_and_box_prefilter(self) -> None:
        cfgs = _build_configs(all_configs=False)
        self.assertEqual(cfgs, [BEST_POSTPROC_CONFIG])
        self.assertEqual(cfgs[0]["name"], "post_0.15_0.15_iou_off")
        self.assertGreater(len(_build_configs(all_configs=True)), 10)

        # View='lower': drops <0.15, drops upper-arch FDI 11, swaps crossed 41/31, deduplicates 46
        fdis = [41, 31, 46, 46, 11, 48]
        scores = np.array([0.85, 0.80, 0.90, 0.40, 0.95, 0.14], dtype=np.float32)
        boxes = np.array([
            [200.0, 100.0, 240.0, 150.0],  # 41 on image right (crossed)
            [100.0, 100.0, 140.0, 150.0],  # 31 on image left (crossed)
            [300.0, 100.0, 340.0, 150.0],  # 46 highest score
            [310.0, 100.0, 350.0, 150.0],  # 46 duplicate lower score
            [150.0, 100.0, 190.0, 150.0],  # 11 invalid for lower view
            [400.0, 100.0, 440.0, 150.0],  # 48 below 0.15
        ], dtype=np.float32)
        keep_idx, out_fdis = _apply_box_postproc_indices(fdis, scores, boxes, "lower", 0.15, 0.15)
        self.assertEqual(keep_idx, [0, 1, 2])
        self.assertEqual(out_fdis, [31, 41, 46])


if __name__ == "__main__":
    unittest.main()
