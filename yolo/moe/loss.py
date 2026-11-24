"""Load Balancing and Z-Loss Objectives for YOLO26-Master MoE.

Extracted and refined from YOLO-Master for DinoDental.
Provides:
- MoELoss: Load balancing loss (prevents expert collapse) and Z-loss (prevents FP16 overflow).
- Integration helpers for DinoDental's WisdomWeightedFocalBCE loss.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MoELoss(nn.Module):
    """Auxiliary MoE loss computing Load Balancing and Router Z-loss.

    Total MoE Loss = lambda_lb * L_LB + lambda_z * L_z
    """

    def __init__(self, lambda_lb: float = 1.5, lambda_z: float = 0.001):
        super().__init__()
        self.lambda_lb = float(lambda_lb)
        self.lambda_z = float(lambda_z)

    def forward(self, model: nn.Module) -> tuple[torch.Tensor, dict[str, float]]:
        """Collect and aggregate auxiliary MoE loss terms across all ES_MOE blocks in the model."""
        device = next(model.parameters()).device
        total_lb_loss = torch.tensor(0.0, device=device)
        total_z_loss = torch.tensor(0.0, device=device)
        moe_block_count = 0

        for module in model.modules():
            # Check for ES_MOE or any module holding last_routing_info
            if hasattr(module, "last_routing_info") and module.last_routing_info:
                info = module.last_routing_info
                usage = info.get("usage")
                importance = info.get("importance")
                z_loss = info.get("z_loss")

                if usage is not None and importance is not None:
                    E = usage.shape[0]
                    # GShard load balancing auxiliary loss: E * sum(usage_i * importance_i)
                    lb = E * torch.sum(usage * importance)
                    total_lb_loss = total_lb_loss + lb

                if z_loss is not None:
                    total_z_loss = total_z_loss + z_loss

                moe_block_count += 1

        if moe_block_count > 0:
            avg_lb = total_lb_loss / moe_block_count
            avg_z = total_z_loss / moe_block_count
            loss = self.lambda_lb * avg_lb + self.lambda_z * avg_z
            metrics = {
                "loss_moe_lb": float(avg_lb.detach().item()),
                "loss_moe_z": float(avg_z.detach().item()),
                "loss_moe_total": float(loss.detach().item()),
            }
            return loss, metrics

        return torch.tensor(0.0, device=device), {"loss_moe_total": 0.0}
