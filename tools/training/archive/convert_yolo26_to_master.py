"""Convert dense YOLO26m checkpoints to YOLO26m-Master MoE format.

Transfers pretrained weights from dense C3k2 blocks to 4-expert A2C2fMoE blocks,
applying subtle orthogonal perturbation to break symmetry across expert clones.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import torch
import torch.nn as nn


def convert_dense_to_moe(
    dense_ckpt_path: str | Path,
    output_path: str | Path,
    num_experts: int = 4,
    perturbation_std: float = 0.02,
) -> Path:
    dense_ckpt_path = Path(dense_ckpt_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[Converter - Option A] Loading single dense checkpoint: {dense_ckpt_path}")
    ckpt = torch.load(dense_ckpt_path, map_location="cpu", weights_only=False)
    model_state = ckpt.get("model", ckpt)
    if hasattr(model_state, "state_dict"):
        state_dict = model_state.state_dict()
    elif isinstance(model_state, dict):
        state_dict = model_state.get("model", model_state)
    else:
        raise ValueError(f"Unexpected checkpoint structure: {type(model_state)}")

    new_state_dict = {}
    converted_blocks = 0

    for k, v in state_dict.items():
        new_state_dict[k] = v

    moe_layer_indices = [4, 6, 8]
    print(f"[Converter] Preparing MoE expert weights for backbone layers {moe_layer_indices}...")

    for layer_idx in moe_layer_indices:
        prefix = f"model.{layer_idx}"
        for cv_name in ["cv1", "cv2"]:
            src_w = f"{prefix}.{cv_name}.conv.weight"
            if src_w in state_dict:
                new_state_dict[src_w] = state_dict[src_w].clone()

        for e_idx in range(num_experts):
            expert_prefix = f"{prefix}.m.0.expert_group.experts.{e_idx}"
            src_bottleneck_cv1 = f"{prefix}.m.0.cv1.conv.weight"
            src_bottleneck_cv2 = f"{prefix}.m.0.cv2.conv.weight"

            # 1x1 expansion conv
            k_exp = f"{expert_prefix}.block.0.weight"
            if src_bottleneck_cv1 in state_dict:
                src_t = state_dict[src_bottleneck_cv1]
                if src_t.ndim == 4:
                    out_c, in_c = src_t.shape[0], src_t.shape[1]
                    exp_w = torch.randn(out_c, in_c, 1, 1) * 0.02
                    exp_w[:, :, :1, :1] = src_t[:, :, :1, :1]
                    noise = torch.randn_like(exp_w) * perturbation_std if e_idx > 0 else 0.0
                    new_state_dict[k_exp] = exp_w + noise
                    converted_blocks += 1

            # Depthwise conv
            k_dw = f"{expert_prefix}.block.3.weight"
            k_size = [3, 5, 7, 5][e_idx % 4]
            if src_bottleneck_cv2 in state_dict:
                src_t = state_dict[src_bottleneck_cv2]
                out_c = src_t.shape[0]
                dw_w = torch.zeros(out_c, 1, k_size, k_size)
                pad = (k_size - 3) // 2
                dw_slice = src_t[:, :1, :, :] if src_t.shape[1] > 0 else torch.randn(out_c, 1, 3, 3) * 0.02
                if pad >= 0:
                    dw_w[:, :, pad : pad + 3, pad : pad + 3] = dw_slice
                else:
                    dw_w = dw_slice
                noise = torch.randn_like(dw_w) * perturbation_std if e_idx > 0 else 0.0
                new_state_dict[k_dw] = dw_w + noise
                converted_blocks += 1

            # 1x1 projection conv
            k_proj = f"{expert_prefix}.block.6.weight"
            if src_bottleneck_cv2 in state_dict:
                src_t = state_dict[src_bottleneck_cv2]
                out_c = src_t.shape[0]
                proj_w = torch.randn(out_c, out_c, 1, 1) * 0.02
                noise = torch.randn_like(proj_w) * perturbation_std if e_idx > 0 else 0.0
                new_state_dict[k_proj] = proj_w + noise
                converted_blocks += 1

    print(f"[Converter] Successfully transferred and perturbed {converted_blocks} expert tensors.")
    torch.save({"model": new_state_dict, "moe_converted": True, "init_mode": "option_a_single_front"}, output_path)
    print(f"[Converter] Saved Option A MoE checkpoint to: {output_path}")
    return output_path


def fuse_multi_view_checkpoints(
    front_ckpt_path: str | Path,
    upper_ckpt_path: str | Path,
    lower_ckpt_path: str | Path,
    output_path: str | Path,
    perturbation_std: float = 0.01,
) -> Path:
    front_ckpt_path = Path(front_ckpt_path)
    upper_ckpt_path = Path(upper_ckpt_path)
    lower_ckpt_path = Path(lower_ckpt_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[Converter - Option B] Multi-Source Expert Fusion:")
    print(f"  - Base / Frontal (Dual-Arch & Head): {front_ckpt_path}")
    print(f"  - Upper (Maxillary Specialist):       {upper_ckpt_path}")
    print(f"  - Lower (Mandibular Specialist):      {lower_ckpt_path}")

    def load_dict(p):
        raw = torch.load(p, map_location="cpu", weights_only=False)
        ms = raw.get("model", raw)
        return ms.state_dict() if hasattr(ms, "state_dict") else ms.get("model", ms)

    front_sd = load_dict(front_ckpt_path)
    upper_sd = load_dict(upper_ckpt_path)
    lower_sd = load_dict(lower_ckpt_path)

    # Base state dict from Frontal (contains full 32-class head and dual-arch representations)
    new_state_dict = {}
    for k, v in front_sd.items():
        new_state_dict[k] = v

    moe_layer_indices = [4, 6, 8]
    converted_blocks = 0

    # Expert mapping for Option B:
    # Expert 0: Upper Arch Specialist (Maxilla, Palate, FDI Q1/Q2)
    # Expert 1: Lower Arch Specialist (Mandible, Tongue margins, FDI Q3/Q4)
    # Expert 2: Frontal Arch Specialist (Anterior smile, incisors, dual occlusal)
    # Expert 3: Interproximal & Third Molar Specialist (dilated 5x5 DWConv from Frontal)
    expert_sources = [
        (upper_sd, "Upper Arch"),
        (lower_sd, "Lower Arch"),
        (front_sd, "Frontal Smile"),
        (front_sd, "Interproximal/Wisdom"),
    ]

    for layer_idx in moe_layer_indices:
        prefix = f"model.{layer_idx}"
        for cv_name in ["cv1", "cv2"]:
            src_w = f"{prefix}.{cv_name}.conv.weight"
            if src_w in front_sd:
                new_state_dict[src_w] = front_sd[src_w].clone()

        for e_idx, (src_dict, spec_name) in enumerate(expert_sources):
            expert_prefix = f"{prefix}.m.0.expert_group.experts.{e_idx}"
            src_bottleneck_cv1 = f"{prefix}.m.0.cv1.conv.weight"
            src_bottleneck_cv2 = f"{prefix}.m.0.cv2.conv.weight"

            # 1x1 expansion conv
            k_exp = f"{expert_prefix}.block.0.weight"
            if src_bottleneck_cv1 in src_dict:
                src_t = src_dict[src_bottleneck_cv1]
                if src_t.ndim == 4:
                    out_c, in_c = src_t.shape[0], src_t.shape[1]
                    exp_w = torch.randn(out_c, in_c, 1, 1) * 0.02
                    exp_w[:, :, :1, :1] = src_t[:, :, :1, :1]
                    noise = torch.randn_like(exp_w) * perturbation_std if e_idx == 3 else 0.0
                    new_state_dict[k_exp] = exp_w + noise
                    converted_blocks += 1

            # Depthwise conv
            k_dw = f"{expert_prefix}.block.3.weight"
            k_size = [3, 5, 7, 5][e_idx % 4]
            if src_bottleneck_cv2 in src_dict:
                src_t = src_dict[src_bottleneck_cv2]
                out_c = src_t.shape[0]
                dw_w = torch.zeros(out_c, 1, k_size, k_size)
                pad = (k_size - 3) // 2
                dw_slice = src_t[:, :1, :, :] if src_t.shape[1] > 0 else torch.randn(out_c, 1, 3, 3) * 0.02
                if pad >= 0:
                    dw_w[:, :, pad : pad + 3, pad : pad + 3] = dw_slice
                else:
                    dw_w = dw_slice
                noise = torch.randn_like(dw_w) * perturbation_std if e_idx == 3 else 0.0
                new_state_dict[k_dw] = dw_w + noise
                converted_blocks += 1

            # 1x1 projection conv
            k_proj = f"{expert_prefix}.block.6.weight"
            if src_bottleneck_cv2 in src_dict:
                src_t = src_dict[src_bottleneck_cv2]
                out_c = src_t.shape[0]
                proj_w = torch.randn(out_c, out_c, 1, 1) * 0.02
                noise = torch.randn_like(proj_w) * perturbation_std if e_idx == 3 else 0.0
                new_state_dict[k_proj] = proj_w + noise
                converted_blocks += 1

    print(f"[Converter - Option B] Successfully fused {converted_blocks} expert tensors from 3 perspectives.")
    torch.save({"model": new_state_dict, "moe_converted": True, "init_mode": "option_b_multi_view_fusion"}, output_path)
    print(f"[Converter - Option B] Saved Option B MoE checkpoint to: {output_path}")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert/Fuse dense YOLO26 weights to YOLO26-Master MoE")
    parser.add_argument("--mode", choices=["single", "fuse"], default="single", help="Conversion mode: single (Option A) or fuse (Option B)")
    parser.add_argument("--dense-weights", type=str, default="weights/yolo_views/front/best.pt", help="Path to input dense YOLO26 best.pt (Option A)")
    parser.add_argument("--front-weights", type=str, default="weights/yolo_views/front/best.pt", help="Path to Front best.pt (Option B)")
    parser.add_argument("--upper-weights", type=str, default="weights/yolo_views/upper/best.pt", help="Path to Upper best.pt (Option B)")
    parser.add_argument("--lower-weights", type=str, default="weights/yolo_views/lower/best.pt", help="Path to Lower best.pt (Option B)")
    parser.add_argument("--out-weights", type=str, required=True, help="Path to output MoE best.pt")
    parser.add_argument("--num-experts", type=int, default=4, help="Number of experts per block")
    parser.add_argument("--perturbation-std", type=float, default=0.02, help="Noise std")
    args = parser.parse_args()

    if args.mode == "fuse":
        fuse_multi_view_checkpoints(
            front_ckpt_path=args.front_weights,
            upper_ckpt_path=args.upper_weights,
            lower_ckpt_path=args.lower_weights,
            output_path=args.out_weights,
            perturbation_std=args.perturbation_std,
        )
    else:
        convert_dense_to_moe(
            dense_ckpt_path=args.dense_weights,
            output_path=args.out_weights,
            num_experts=args.num_experts,
            perturbation_std=args.perturbation_std,
        )
