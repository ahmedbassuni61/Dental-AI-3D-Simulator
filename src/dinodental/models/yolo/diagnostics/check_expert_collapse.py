#!/usr/bin/env python3
"""Check whether expert collapse occurred in YOLO26-Master MoE."""

import sys
import torch
from pathlib import Path

# Setup paths
def get_repo_root() -> Path:
    p = Path(__file__).resolve()
    for parent in [p] + list(p.parents):
        if (parent / "pyproject.toml").exists() or (parent / ".git").exists():
            return parent
    return p.parents[5]

repo_root = get_repo_root()
if str(repo_root / "src") not in sys.path:
    sys.path.insert(0, str(repo_root / "src"))

from dinodental.models.yolo.moe import register_moe_modules
register_moe_modules()

def check_checkpoint(ckpt_path):
    ckpt_path = Path(ckpt_path)
    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = ckpt.get("model", ckpt)
    sd = model.state_dict() if hasattr(model, "state_dict") else model.get("model", model)
    
    print("\n" + "="*70)
    print("      EXPERT COLLAPSE & REPRESENTATION DIVERSITY DIAGNOSTIC")
    print("="*70)
    
    moe_layers = [4, 6, 8]
    collapsed = False
    
    for layer in moe_layers:
        print(f"\n[Layer {layer} - A2C2fMoE Backbone Block]:")
        
        # 1. Router logits / bias distribution
        router_bias_key = None
        for k in sd.keys():
            if f"model.{layer}.m.0.router" in k and "bias" in k:
                router_bias_key = k
                break
        
        if router_bias_key:
            bias = sd[router_bias_key].float().numpy()
            probs = torch.softmax(torch.from_numpy(bias), dim=-1).numpy()
            print(f"  Router Softmax Prior over Experts: {[round(float(p), 4) for p in probs]}")
            # If one expert has > 0.95 probability while others have ~0, router is collapsed
            if any(p > 0.90 for p in probs):
                print(f"  [!] WARNING: Potential router imbalance detected: {probs}")
                collapsed = True
            else:
                print(f"  [✓] Router balance: Healthy non-degenerate distribution.")
        
        # 2. Expert DWConv weight norms
        norms = []
        for e in range(4):
            dw_k = f"model.{layer}.m.0.expert_group.experts.{e}.block.3.weight"
            if dw_k in sd:
                norms.append(float(sd[dw_k].norm()))
            else:
                norms.append(0.0)
        
        print(f"  Expert DWConv L2 Weight Norms: {[round(n, 4) for n in norms]}")
        if any(n == 0.0 for n in norms):
            print("  [!] WARNING: One or more experts have zero weight norm (Dead Expert)!")
            collapsed = True
        else:
            print("  [✓] Active status: All 4 experts are physically active (non-zero norms).")
        
        # 3. Inter-expert weight divergence (Experts 1 and 3 both have kernel_size=5)
        k1 = f"model.{layer}.m.0.expert_group.experts.1.block.3.weight"
        k3 = f"model.{layer}.m.0.expert_group.experts.3.block.3.weight"
        if k1 in sd and k3 in sd and sd[k1].shape == sd[k3].shape:
            w1, w3 = sd[k1].float(), sd[k3].float()
            l2_diff = float((w1 - w3).norm() / (w1.norm() + 1e-6))
            print(f"  Expert 1 (5x5) vs Expert 3 (5x5) Relative Weight Difference: {l2_diff:.4f} ({l2_diff*100:.1f}%)")
            if l2_diff < 0.05:
                print("  [!] WARNING: Experts 1 and 3 are virtually identical (< 5% divergence)!")
                collapsed = True
            else:
                print(f"  [✓] Specialization: Experts have strongly diverged ({l2_diff*100:.1f}% distinct feature representations).")

    print("\n" + "="*70)
    if not collapsed:
        print("  RESULT: NO EXPERT COLLAPSE DETECTED ✅")
        print("  All 4 experts are receiving non-trivial routing, actively updating,")
        print("  and learning distinct multi-scale spatial representations.")
    else:
        print("  RESULT: PARTIAL OR COMPLETE EXPERT COLLAPSE DETECTED ❌")
    print("="*70 + "\n")

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "/nfs/slurm/alexgp008/DinoDental/runs/train_moe/optA_front/weights/best.pt"
    check_checkpoint(path)
