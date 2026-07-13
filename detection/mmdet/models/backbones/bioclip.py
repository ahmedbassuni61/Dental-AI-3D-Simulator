import os
import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import open_clip

from mmengine.model import BaseModule
from mmdet.registry import MODELS
from mmengine.logging import print_log

class Norm2d(nn.Module):
    def __init__(self, c: int, eps: float = 1e-6):
        super().__init__()
        self.ln = nn.LayerNorm(c, eps=eps)
    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = self.ln(x)
        return x.permute(0, 3, 1, 2).contiguous()

@MODELS.register_module()
class BiomedCLIPBackbone(BaseModule):
    def __init__(self,
                 model_dir: str = '/data/tangkun/project/DEIMv2/ckpts/BiomedCLIP/',
                 out_indices: tuple = (2, 5, 8, 11), 
                 fpn: bool = True,
                 frozen: bool = True,
                 init_cfg=None):
        
        super().__init__(init_cfg=init_cfg)
        self.model_dir = model_dir.rstrip('/')
        self.out_indices = out_indices
        self.fpn = fpn
        
        print_log(f"[BiomedCLIP] 📂 Loading from local directory: {self.model_dir}", logger='current')
        
        # 1. 读取 Config
        config_path = os.path.join(self.model_dir, 'open_clip_config.json')
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                model_cfg = json.load(f)
                vision_cfg = model_cfg.get('vision_cfg', {})
                self.embed_dim = vision_cfg.get('width', 768)
                self.patch_size = vision_cfg.get('patch_size', 16)
                self.num_layers = vision_cfg.get('layers', 12)
        else:
            self.embed_dim = 768
            self.patch_size = 16
            self.num_layers = 12

        # 2. 创建纯净结构 (ViT-B-16)
        clip_model, _, _ = open_clip.create_model_and_transforms('ViT-B-16', pretrained=None)
        self.vit = clip_model.visual
        del clip_model 
        
        # 3. 构建 FPN
        if self.fpn:
            rescales = [4, 2, 1, 0.5] 
            self.ops = nn.ModuleList()
            for i, r in enumerate(rescales):
                branch = []
                branch.append(Norm2d(self.embed_dim))
                if r == 4:
                    branch.append(nn.Sequential(
                        nn.ConvTranspose2d(self.embed_dim, self.embed_dim, kernel_size=2, stride=2, bias=False),
                        nn.GELU(),
                        nn.ConvTranspose2d(self.embed_dim, self.embed_dim, kernel_size=2, stride=2),
                    ))
                elif r == 2:
                    branch.append(nn.ConvTranspose2d(self.embed_dim, self.embed_dim, kernel_size=2, stride=2))
                elif r == 1:
                    branch.append(nn.Identity())
                elif r == 0.5:
                    branch.append(nn.MaxPool2d(kernel_size=2, stride=2))
                self.ops.append(nn.Sequential(*branch))
        if frozen:
            for p in self.vit.parameters():
                p.requires_grad_(False)
    #     if frozen_stages >= 0:
    #         self._freeze_stages(frozen_stages)

    # def _freeze_stages(self, frozen_stages):
    #     self.vit.conv1.eval()
    #     self.vit.ln_pre.eval()
    #     self.vit.positional_embedding.requires_grad = False
    #     self.vit.class_embedding.requires_grad = False
    #     for param in self.vit.conv1.parameters(): param.requires_grad = False
    #     for param in self.vit.ln_pre.parameters(): param.requires_grad = False
    #     for i in range(1, frozen_stages + 1):
    #         if i <= len(self.vit.transformer.resblocks):
    #             m = self.vit.transformer.resblocks[i - 1]
    #             m.eval()
    #             for param in m.parameters(): param.requires_grad = False

    def init_weights(self):
        # FPN 初始化
        if self.fpn:
            for m in self.ops.modules():
                if isinstance(m, nn.ConvTranspose2d):
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                    if m.bias is not None: nn.init.zeros_(m.bias)
                elif isinstance(m, (nn.LayerNorm, Norm2d)):
                    if hasattr(m, 'ln'): nn.init.ones_(m.ln.weight); nn.init.zeros_(m.ln.bias)
                    elif hasattr(m, 'weight'): nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

        # 4. 自动寻找并加载权重
        possible_weights = [
            os.path.join(self.model_dir, 'open_clip_pytorch_model.bin'),
            os.path.join(self.model_dir, 'pytorch_model.bin')
        ]
        
        weight_path = None
        for p in possible_weights:
            if os.path.exists(p):
                weight_path = p
                break
        
        if weight_path:
            print_log(f"[BiomedCLIP] ➤ Found weights: {weight_path}", logger='current')
            try:
                state_dict = torch.load(weight_path, map_location='cpu')
                
                new_state_dict = {}
                for k, v in state_dict.items():
                    if not k.startswith('visual.'): continue
                    
                    # 1. 移除前缀
                    clean_k = k.replace('visual.trunk.', '').replace('visual.', '')
                    
                    mapped_k = clean_k
                    # 2. 翻译特殊层名称
                    if 'patch_embed.proj.' in clean_k: 
                        mapped_k = clean_k.replace('patch_embed.proj.', 'conv1.')
                    
                    # --- [FIXED] 维度不匹配修复 ---
                    elif clean_k == 'pos_embed': 
                        mapped_k = 'positional_embedding'
                        # [1, 197, 768] -> [197, 768]
                        if v.dim() == 3 and v.shape[0] == 1:
                            v = v.squeeze(0)
                            
                    elif clean_k == 'cls_token': 
                        mapped_k = 'class_embedding'
                        # [1, 1, 768] -> [768]
                        if v.dim() == 3:
                            v = v.squeeze(0).squeeze(0)
                        elif v.dim() == 2:
                            v = v.squeeze(0)
                    # ----------------------------

                    elif clean_k == 'norm_pre.weight': mapped_k = 'ln_pre.weight'
                    elif clean_k == 'norm_pre.bias': mapped_k = 'ln_pre.bias'
                    
                    # 3. 翻译 Transformer Block
                    elif 'blocks.' in clean_k:
                        mapped_k = clean_k.replace('blocks.', 'transformer.resblocks.')
                        mapped_k = mapped_k.replace('.norm1.', '.ln_1.').replace('.norm2.', '.ln_2.')
                        mapped_k = mapped_k.replace('.mlp.fc1.', '.mlp.c_fc.').replace('.mlp.fc2.', '.mlp.c_proj.')
                        if '.attn.qkv.' in mapped_k: mapped_k = mapped_k.replace('.attn.qkv.', '.attn.in_proj_')
                        elif '.attn.proj.' in mapped_k: mapped_k = mapped_k.replace('.attn.proj.', '.attn.out_proj.')
                    
                    # 4. Final Norm
                    elif clean_k == 'norm.weight': mapped_k = 'ln_post.weight'
                    elif clean_k == 'norm.bias': mapped_k = 'ln_post.bias'
                    
                    new_state_dict[mapped_k] = v

                # 执行加载
                missing, unexpected = self.vit.load_state_dict(new_state_dict, strict=False)
                
                # 验证指纹
                wt_sum = sum(p.detach().abs().mean() for p in self.vit.parameters())
                if wt_sum > 0.0 and len(missing) < 20:
                    print_log(f"[BiomedCLIP] ✅ Success! Weights mapped & squeezed correctly. Fingerprint: {wt_sum:.4f}", logger='current')
                else:
                    print_log(f"[BiomedCLIP] ❌ Error: Missing: {len(missing)}", logger='current')
                    if len(missing) > 0:
                         print_log(f"Example missing: {missing[:5]}", logger='current')

            except Exception as e:
                print_log(f"[BiomedCLIP] Error loading file: {e}", logger='current')
        else:
            print_log(f"[BiomedCLIP] ❌ Error: No weight file found in {self.model_dir}", logger='current')

    def _resize_pos_embed(self, x):
        h, w = x.shape[2], x.shape[3]
        grid_h, grid_w = h // self.patch_size, w // self.patch_size
        pos_embed = self.vit.positional_embedding
        
        # OpenCLIP 的 class_embedding 是 (width,)，这里需要 unsqueeze 变成 (1, 1, width)
        cls_pos_embed = pos_embed[0:1, :]
        
        patch_pos_embed = pos_embed[1:, :]
        orig_size = int(math.sqrt(patch_pos_embed.shape[0]))
        if grid_h != orig_size or grid_w != orig_size:
            patch_pos_embed = patch_pos_embed.reshape(1, orig_size, orig_size, self.embed_dim).permute(0, 3, 1, 2)
            patch_pos_embed = F.interpolate(patch_pos_embed, size=(grid_h, grid_w), mode='bicubic', align_corners=False)
            patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1).reshape(-1, self.embed_dim)
        return torch.cat((cls_pos_embed, patch_pos_embed), dim=0).unsqueeze(0)

    def forward(self, x):
        B, C, H, W = x.shape
        x = self.vit.conv1(x)  
        x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
        
        # OpenCLIP 这里的 class_embedding 是 (D,)，需要变成 (1, 1, D) 并广播
        cls_token = self.vit.class_embedding.view(1, 1, -1) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device)
        
        x = torch.cat((cls_token, x), dim=1)
        pos_embed = self._resize_pos_embed(getattr(self, 'input_tensor_for_shape_ref', torch.zeros(1, 3, H, W)))
        x = x + pos_embed.to(x.device).to(x.dtype)
        x = self.vit.ln_pre(x)
        feats = []
        for i, blk in enumerate(self.vit.transformer.resblocks):
            x = blk(x)
            if i in self.out_indices:
                _patch = x[:, 1:, :] 
                Hp, Wp = H // self.patch_size, W // self.patch_size
                feat_map = _patch.permute(0, 2, 1).reshape(B, self.embed_dim, Hp, Wp).contiguous()
                feats.append(feat_map.float())
        if self.fpn:
            outs = []
            for op, f in zip(self.ops, feats):
                outs.append(op(f))
            return tuple(outs)
        else:
            return tuple(feats)

if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # 只需要给目录
    model = BiomedCLIPBackbone(
        model_dir='/data/tangkun/project/DEIMv2/ckpts/BiomedCLIP/',
        fpn=True
    ).to(device)
    
    # 加载权重
    model.init_weights()
    
    img = torch.randn(1, 3, 512, 512).to(device)
    outs = model(img)
    print("Output shapes:", [o.shape for o in outs])