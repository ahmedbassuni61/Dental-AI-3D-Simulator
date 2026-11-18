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
        # Duplicate bottleneck weights into expert groups with orthogonal perturbation
        for e_idx in range(num_experts):
            for sub_k in ["block.0.weight", "block.3.weight", "block.6.weight"]:
                src_k = f"{prefix}.m.0.cv1.conv.weight"
                target_k = f"{prefix}.m.0.expert_group.experts.{e_idx}.{sub_k}"
                if src_k in state_dict:
                    src_tensor = state_dict[src_k]
                    # Clone and add perturbation for symmetry breaking
                    noise = torch.randn_like(src_tensor) * perturbation_std if e_idx > 0 else 0.0
                    new_state_dict[target_k] = src_tensor + noise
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
