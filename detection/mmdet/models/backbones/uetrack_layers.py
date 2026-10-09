"""
Architectural layers transplanted from UETrack (Kang et al., 2026).
Adapted for DinoDental on AlphaDent intraoral dental photography.

Includes:
1. SwiGLU: Gated Linear Unit with SiLU activation
2. ConvSwiGLU: 2D Convolutional Gated Linear Unit for multi-scale feature maps
3. BatchedSwiGLUExpert: Vectorized parallel experts using torch.einsum
4. TokenPoolingMoE: Token-Pooling Mixture of Experts with subspace local aggregation,
   compact slot embedding, continuous soft similarity routing, and batched expert execution
5. LocalConvRefine: Depthwise-separable convolution + ConvSwiGLU for dental boundary restoration
"""

import math
from typing import Optional, Union, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class Norm2d(nn.Module):
    """LayerNorm on a (B, C, H, W) tensor."""
    def __init__(self, num_channels: int, eps: float = 1e-6):
        super().__init__()
        self.ln = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # (B, C, H, W) -> (B, H, W, C) -> LN -> (B, C, H, W)
        x = self.ln(x.permute(0, 2, 3, 1).contiguous())
        return x.permute(0, 3, 1, 2).contiguous()


class SwiGLU(nn.Module):
    """
    SwiGLU: Swish-Gated Linear Unit (Shazeer, 2020).
    out = W3(SiLU(W1(x)) * W2(x))
    """
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer=nn.SiLU,
        drop: float = 0.0,
        norm_layer=nn.LayerNorm,
        subln: bool = False,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or int(in_features * 4 * 2 / 3)

        self.w1 = nn.Linear(in_features, hidden_features)
        self.w2 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.ffn_ln = norm_layer(hidden_features) if subln else nn.Identity()
        self.w3 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop) if drop > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.w1(x)
        x2 = self.w2(x)
        hidden = self.act(x1) * x2
        hidden = self.ffn_ln(hidden)
        out = self.w3(hidden)
        return self.drop(out)


class ConvSwiGLU(nn.Module):
    """
    ConvSwiGLU: 2D Convolutional SwiGLU for feature map upsampling & refinement.
    Replaces standard Conv+GELU to preserve high-frequency dental textures.
    """
    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer=nn.SiLU,
        drop: float = 0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or int(in_features * 2)

        self.w1 = nn.Conv2d(in_features, hidden_features, kernel_size=1, bias=False)
        self.w2 = nn.Conv2d(in_features, hidden_features, kernel_size=1, bias=False)
        self.act = act_layer()
        self.w3 = nn.Conv2d(hidden_features, out_features, kernel_size=1, bias=False)
        self.drop = nn.Dropout2d(drop) if drop > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.w1(x)
        x2 = self.w2(x)
        hidden = self.act(x1) * x2
        out = self.w3(hidden)
        return self.drop(out)


class BatchedSwiGLUExpert(nn.Module):
    """
    Vectorized Batched SwiGLU Experts from UETrack.
    All E experts are stacked in single parameter tensors and evaluated
    in parallel via torch.einsum with zero python loop overhead.
    """
    def __init__(
        self,
        num_experts: int,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        act_layer=nn.SiLU,
        drop: float = 0.0,
        subln: bool = False,
        norm_layer=nn.LayerNorm,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.num_experts = num_experts

        # Parameter tensors of shape: (E, hidden, in)
        self.w1_weight = nn.Parameter(torch.stack([
            nn.init.xavier_uniform_(torch.empty(hidden_features, in_features))
            for _ in range(num_experts)
        ]))
        self.w1_bias = nn.Parameter(torch.zeros(num_experts, hidden_features))

        self.w2_weight = nn.Parameter(torch.stack([
            nn.init.xavier_uniform_(torch.empty(hidden_features, in_features))
            for _ in range(num_experts)
        ]))
        self.w2_bias = nn.Parameter(torch.zeros(num_experts, hidden_features))

        self.act = act_layer()
        self.ffn_ln = norm_layer(hidden_features) if subln else nn.Identity()

        # Parameter tensors of shape: (E, out, hidden)
        self.w3_weight = nn.Parameter(torch.stack([
            nn.init.xavier_uniform_(torch.empty(out_features, hidden_features))
            for _ in range(num_experts)
        ]))
        self.w3_bias = nn.Parameter(torch.zeros(num_experts, out_features))

        self.drop = nn.Dropout(drop) if drop > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (E, B, S, in_features)
        e, b, s, _ = x.shape
        x1 = torch.einsum('ebsi, ehi -> ebsh', x, self.w1_weight) + self.w1_bias.view(e, 1, 1, -1)
        x2 = torch.einsum('ebsi, ehi -> ebsh', x, self.w2_weight) + self.w2_bias.view(e, 1, 1, -1)
        hidden = self.act(x1) * x2
        hidden = self.ffn_ln(hidden)
        out = torch.einsum('ebsh, eoh -> ebso', hidden, self.w3_weight) + self.w3_bias.view(e, 1, 1, -1)
        return self.drop(out)


class TokenPoolingMoE(nn.Module):
    """
    Token-Pooling-based Mixture-of-Experts (TP-MoE) from UETrack (Section 3.2).

    Key Characteristics:
    - Replaces discrete gating with soft similarity routing:
      S = Softmax(T_in @ T_e.T)
    - Subspace local aggregation: pools tokens within local spatial clusters,
      strengthening local tooth fissure / lesion context.
    - Zero token drop, fully differentiable gradient flow, zero gating latency.
    - Designed to specialize on dental visual domains:
      * Expert 1: Pit & Fissure Caries (high frequency textures)
      * Expert 2: Enamel & Specular Glare (wet reflection suppression)
      * Expert 3: Restorations & Margins (fillings, crowns, wear facets)
      * Expert 4: Gingival Tissue & Background (shadows, soft tissue)
    """
    def __init__(
        self,
        dim: int,
        num_experts: int = 4,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        init_values: float = 1e-4,
        subln: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.num_experts = num_experts
        hidden_dim = int(dim * mlp_ratio)

        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.experts = BatchedSwiGLUExpert(
            num_experts=num_experts,
            in_features=dim,
            hidden_features=hidden_dim,
            out_features=dim,
            drop=drop,
            subln=subln,
        )

        # Expert embedding projection: maps locally aggregated tokens to expert slot tokens
        self.to_slot_embeds = nn.Linear(dim, dim * num_experts, bias=False)

        # LayerScale parameter for training stability
        self.gamma = nn.Parameter(init_values * torch.ones(dim)) if init_values > 0 else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Supports either:
          - (B, L, D): 1D token sequence
          - (B, D, H, W): 2D spatial feature map
        """
        is_spatial = (x.dim() == 4)
        if is_spatial:
            b, c, h, w = x.shape
            # Flatten to (B, L, D)
            x_seq = x.flatten(2).transpose(1, 2).contiguous()
        else:
            x_seq = x

        residual = x_seq
        B, T, D = x_seq.shape
        E = self.num_experts

        x_norm = self.norm(x_seq)

        # Pad sequence length so it is divisible by E
        pad_len = (-T) % E
        if pad_len > 0:
            x_pad = F.pad(x_norm, (0, 0, 0, pad_len))
            valid_mask = torch.arange(T + pad_len, device=x.device).unsqueeze(0) < T
        else:
            x_pad = x_norm
            valid_mask = None

        TP = x_pad.size(1)
        S = TP // E

        # 1. Local Subspace Aggregation
        x_reshaped = x_pad.view(B, S, E, D)
        if valid_mask is not None:
            mask_seg = valid_mask.view(1, TP, 1).view(1, S, E, 1)
            x_reshaped = x_reshaped * mask_seg
            counts = mask_seg.sum(dim=2).clamp(min=1)
            x_mean = x_reshaped.sum(dim=2) / counts  # (B, S, D)
        else:
            x_mean = x_reshaped.mean(dim=2)  # (B, S, D)

        # 2. Expert Embedding (B, S, E*D) -> (B, E, S, D)
        expert_tokens = self.to_slot_embeds(x_mean)  # (B, S, E * D)
        expert_tokens = expert_tokens.view(B, S, E, D).permute(0, 2, 1, 3).contiguous()  # (B, E, S, D)
        ES = E * S

        # 3. Continuous Soft Similarity Routing
        expert_tokens_flat = expert_tokens.reshape(B, ES, D)  # (B, ES, D)
        logits = x_pad.matmul(expert_tokens_flat.transpose(1, 2))  # (B, TP, ES)
        logits = logits.view(B, TP, E, S)

        if valid_mask is not None:
            mask4 = valid_mask.view(1, TP, 1, 1)
            logits = logits.masked_fill(~mask4, -1e9)

        # Dispatch weights: how much each input token contributes to each expert slot
        dispatch = F.softmax(logits, dim=1)  # (B, TP, E, S)
        # Combine weights: how expert slots combine back to input tokens
        combine = F.softmax(logits.view(B, TP, ES), dim=-1)  # (B, TP, ES)

        # 4. Dispatch to Experts
        disp_flat = dispatch.view(B, TP, ES).transpose(1, 2)  # (B, ES, TP)
        experts_in_flat = disp_flat.matmul(x_pad)  # (B, ES, D)
        experts_in = experts_in_flat.view(B, E, S, D).permute(1, 0, 2, 3).contiguous()  # (E, B, S, D)

        # 5. Batched SwiGLU Expert Computation
        experts_out = self.experts(experts_in)  # (E, B, S, D)

        # 6. Re-aggregate back to token space
        out_flat = experts_out.permute(1, 0, 2, 3).contiguous().reshape(B, ES, D)
        x_out = combine.matmul(out_flat)  # (B, TP, D)
        x_out = x_out[:, :T, :]  # Unpad to original length

        # 7. Residual connection with LayerScale
        if self.gamma is not None:
            out = residual + self.gamma * x_out
        else:
            out = residual + x_out

        if is_spatial:
            # Reshape back to (B, C, H, W)
            out = out.transpose(1, 2).contiguous().view(b, c, h, w)

        return out


class LocalConvRefine(nn.Module):
    """
    Depthwise-Separable Convolution with ConvSwiGLU.
    Restores local tooth edge gradients and pit/fissure micro-features
    during multi-scale upsampling in the ViTDet neck.
    """
    def __init__(self, channels: int):
        super().__init__()
        # 3x3 Depthwise Conv: captures high-frequency spatial gradients
        self.dwconv = nn.Conv2d(
            channels, channels, kernel_size=3, padding=1, groups=channels, bias=False
        )
        self.norm1 = Norm2d(channels)
        # Pointwise ConvSwiGLU: rich non-linear channel gating
        self.swiglu = ConvSwiGLU(
            channels, hidden_features=int(channels * 2), out_features=channels
        )
        self.norm2 = Norm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = self.norm1(x)
        x = self.swiglu(x)
        x = self.norm2(x)
        return x + residual
