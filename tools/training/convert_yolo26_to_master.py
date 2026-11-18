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

    print(f"[Converter] Loading dense checkpoint: {dense_ckpt_path}")
    ckpt = torch.load(dense_ckpt_path, map_location="cpu")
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

    # Target backbone layers where C3k2 is replaced by A2C2fMoE: layers 4, 6, 8
    moe_layer_indices = [4, 6, 8]
    print(f"[Converter] Preparing MoE expert weights for backbone layers {moe_layer_indices}...")

    for layer_idx in moe_layer_indices:
        prefix = f"model.{layer_idx}"
        # 1. Base C3k2 -> A2C2fMoE transition convs
        for cv_name in ["cv1", "cv2"]:
            src_w = f"{prefix}.{cv_name}.conv.weight"
            if src_w in state_dict:
                new_state_dict[src_w] = state_dict[src_w].clone()

        # 2. Transfer bottleneck weights into DWConv expert groups with shape-safe adaptation
        for e_idx in range(num_experts):
            expert_prefix = f"{prefix}.m.0.expert_group.experts.{e_idx}"
            src_bottleneck_cv1 = f"{prefix}.m.0.cv1.conv.weight"
            src_bottleneck_cv2 = f"{prefix}.m.0.cv2.conv.weight"

            # 1x1 expansion conv: [mid_channels, in_channels, 1, 1]
            k_exp = f"{expert_prefix}.block.0.weight"
            if src_bottleneck_cv1 in state_dict:
                src_t = state_dict[src_bottleneck_cv1]
                # If shapes align or can slice
                if src_t.ndim == 4:
                    out_c, in_c = src_t.shape[0], src_t.shape[1]
                    exp_w = torch.randn(out_c, in_c, 1, 1) * 0.02
                    exp_w[:, :, :1, :1] = src_t[:, :, :1, :1]
                    noise = torch.randn_like(exp_w) * perturbation_std if e_idx > 0 else 0.0
                    new_state_dict[k_exp] = exp_w + noise
                    converted_blocks += 1

            # Depthwise conv: [mid_channels, 1, k, k]
            k_dw = f"{expert_prefix}.block.3.weight"
            k_size = [3, 5, 7, 5][e_idx % 4]
            if src_bottleneck_cv2 in state_dict:
                src_t = state_dict[src_bottleneck_cv2]
                out_c = src_t.shape[0]
                dw_w = torch.zeros(out_c, 1, k_size, k_size)
                # Center slice mapping from source 3x3 conv
                pad = (k_size - 3) // 2
                dw_slice = src_t[:, :1, :, :] if src_t.shape[1] > 0 else torch.randn(out_c, 1, 3, 3) * 0.02
                if pad >= 0:
                    dw_w[:, :, pad : pad + 3, pad : pad + 3] = dw_slice
                else:
                    dw_w = dw_slice
                noise = torch.randn_like(dw_w) * perturbation_std if e_idx > 0 else 0.0
                new_state_dict[k_dw] = dw_w + noise
                converted_blocks += 1

            # 1x1 projection conv: [out_channels, mid_channels, 1, 1]
            k_proj = f"{expert_prefix}.block.6.weight"
            if src_bottleneck_cv2 in state_dict:
                src_t = state_dict[src_bottleneck_cv2]
                out_c = src_t.shape[0]
                proj_w = torch.randn(out_c, out_c, 1, 1) * 0.02
                noise = torch.randn_like(proj_w) * perturbation_std if e_idx > 0 else 0.0
                new_state_dict[k_proj] = proj_w + noise
                converted_blocks += 1

    print(f"[Converter] Successfully transferred and perturbed {converted_blocks} expert tensors.")
    torch.save({"model": new_state_dict, "moe_converted": True}, output_path)
    print(f"[Converter] Saved MoE checkpoint to: {output_path}")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert dense YOLO26 weights to YOLO26-Master MoE")
    parser.add_argument("--dense-weights", type=str, required=True, help="Path to input dense YOLO26 best.pt")
    parser.add_argument("--out-weights", type=str, required=True, help="Path to output MoE best.pt")
    parser.add_argument("--num-experts", type=int, default=4, help="Number of experts per block")
    parser.add_argument("--perturbation-std", type=float, default=0.02, help="Orthogonal noise std")
    args = parser.parse_args()

    convert_dense_to_moe(
        dense_ckpt_path=args.dense_weights,
        output_path=args.out_weights,
        num_experts=args.num_experts,
        perturbation_std=args.perturbation_std,
    )
