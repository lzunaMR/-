# backend/visual_3dcnn.py
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

import torch
import torch.nn as nn
import torchvision
import numpy as np
from backend.config import WEIGHTS_DIR, POS_INDEX, NUM_FRAMES


# -----------------------------
# Two-stream R3D18 backbone
# -----------------------------
def _build_r3d18_backbone(in_ch: int, feat_dim: int) -> nn.Module:
    """
    回傳一個 backbone，輸入 (B, C, T, H, W) -> 輸出 embedding (B, feat_dim)
    """
    # torchvision r3d_18 預設輸入 3 ch，我們 flow 要 2 ch
    weights = torchvision.models.video.R3D_18_Weights.KINETICS400_V1
    model = torchvision.models.video.r3d_18(weights=weights)

    # stem conv 改 in_channels
    old_conv = model.stem[0]
    new_conv = nn.Conv3d(
        in_ch,
        old_conv.out_channels,
        kernel_size=old_conv.kernel_size,
        stride=old_conv.stride,
        padding=old_conv.padding,
        bias=(old_conv.bias is not None),
    )
    # 盡量初始化得合理：如果從 3ch 轉 2ch，取前兩個 channel；若 2->3 反之
    with torch.no_grad():
        if old_conv.weight.shape[1] == 3 and in_ch == 2:
            new_conv.weight.copy_(old_conv.weight[:, :2, ...])
        elif old_conv.weight.shape[1] == 3 and in_ch == 1:
            new_conv.weight.copy_(old_conv.weight[:, :1, ...])
        elif old_conv.weight.shape[1] == 3 and in_ch == 3:
            new_conv.weight.copy_(old_conv.weight)
        else:
            # 其他情況就用 kaiming
            nn.init.kaiming_normal_(new_conv.weight, mode="fan_out", nonlinearity="relu")
            if new_conv.bias is not None:
                nn.init.zeros_(new_conv.bias)

    model.stem[0] = new_conv

    # 把分類 head 拆掉，改成 embedding head: Linear(512 -> feat_dim)
    # r3d_18 最後一層 fc 是 (512 -> 400)
    model.fc = nn.Identity()

    backbone = nn.Sequential(
        model,                          # (B,512)
        nn.Linear(512, feat_dim),       # (B,feat_dim)
    )
    return backbone


class TwoStreamClassifier(nn.Module):
    def __init__(self, feat_dim: int = 128, num_classes: int = 2):
        super().__init__()
        self.rgb_backbone = _build_r3d18_backbone(in_ch=3, feat_dim=feat_dim)
        self.flow_backbone = _build_r3d18_backbone(in_ch=2, feat_dim=feat_dim)
        self.classifier = nn.Linear(feat_dim, num_classes)

        # 顯示一下目前 backbone 結構資訊（你之前看到的那段 log）
        with torch.no_grad():
            w3 = self.rgb_backbone[0].stem[0].weight
            w2 = self.flow_backbone[0].stem[0].weight
            print("\n" + "=" * 76)
            print("[R3D18] ✅ Backbone ready")
            print("[R3D18] source = KINETICS400_V1 (cache=%s)" % str(Path.home() / ".cache" / "torch" / "hub" / "checkpoints"))
            print(f"[R3D18] stem[0].weight: mean={w3.mean().item():.6f}, std={w3.std().item():.6f} (in_ch=3)")
            print("=" * 76 + "\n")

            print("\n" + "=" * 76)
            print("[R3D18] ✅ Backbone ready")
            print("[R3D18] source = KINETICS400_V1 (cache=%s)" % str(Path.home() / ".cache" / "torch" / "hub" / "checkpoints"))
            print(f"[R3D18] stem[0].weight: mean={w2.mean().item():.6f}, std={w2.std().item():.6f} (in_ch=2)")
            print("=" * 76 + "\n")

    def forward(self, rgb: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        """
        rgb:  (B,3,T,H,W)
        flow: (B,2,T,H,W)
        return logits: (B,2)
        """
        z_rgb = self.rgb_backbone(rgb)
        z_flow = self.flow_backbone(flow)
        z = 0.5 * (z_rgb + z_flow)
        return self.classifier(z)


# -----------------------------
# Checkpoint utilities
# -----------------------------
def _extract_state_dict(ckpt_obj: Any) -> Dict[str, torch.Tensor]:
    """
    兼容多種保存方式：
      - torch.save(model.state_dict())
      - torch.save({"model": state_dict, ...})
      - torch.save({"state_dict": state_dict, ...})
    """
    if isinstance(ckpt_obj, dict):
        # 常見 key
        for k in ["state_dict", "model", "net", "weights"]:
            if k in ckpt_obj and isinstance(ckpt_obj[k], dict):
                return ckpt_obj[k]
        # 如果 dict 本身看起來就是 state_dict
        if all(isinstance(v, torch.Tensor) for v in ckpt_obj.values()):
            return ckpt_obj
    raise RuntimeError("無法從 checkpoint 解析出 state_dict，請檢查權重檔保存格式。")


def _infer_feat_dim_from_state_dict(sd: Dict[str, torch.Tensor]) -> int:
    """
    從 checkpoint 的權重推斷 embedding 維度 feat_dim
    你這次錯誤就是 112 vs 128，這裡會自動抓 112。
    """
    # 最可靠：classifier.weight shape = (2, feat_dim)
    if "classifier.weight" in sd:
        return int(sd["classifier.weight"].shape[1])

    # 次可靠：rgb_backbone.1.weight shape = (feat_dim, 512)
    for key in ["rgb_backbone.1.weight", "flow_backbone.1.weight"]:
        if key in sd:
            return int(sd[key].shape[0])

    # 再退一步：找任何 shape (X,512) 的 linear
    for k, v in sd.items():
        if v.ndim == 2 and v.shape[1] == 512:
            return int(v.shape[0])

    raise RuntimeError("無法從 checkpoint 推斷 feat_dim（找不到 classifier 或 512->feat_dim 的權重）。")


# -----------------------------
# Public wrapper used by val_sweep / system
# -----------------------------
class Visual3DCNN:
    """
    讀取你已訓練好的 Two-Stream 3DCNN（best.pt），並輸出 violence score（0~1）。
    POS_INDEX=1 表示暴力類。
    """
    def __init__(self, dataset: str, device: torch.device):
        self.device = device

        if dataset == "rlvs":
            w = WEIGHTS_DIR / "3DCNN_RLVS_best.pt"
        elif dataset == "rwf":
            w = WEIGHTS_DIR / "3DCNN_RWF_best.pt"
        else:
            w = WEIGHTS_DIR / "3DCNN_UCF_best.pt"

        if not w.exists():
            raise FileNotFoundError(f"找不到 3DCNN 權重檔：{w}")

        # 載入 ckpt（用 cpu 讀，再丟到 gpu）
        ckpt = torch.load(str(w), map_location="cpu")  # 你自己訓練的檔案，這樣就夠了
        sd = _extract_state_dict(ckpt)
        feat_dim = _infer_feat_dim_from_state_dict(sd)

        # ✅ 用 ckpt 推斷出的 feat_dim 建立模型，確保能 load_state_dict
        self.model = TwoStreamClassifier(feat_dim=feat_dim, num_classes=2)
        self.model.load_state_dict(sd, strict=True)
        self.model.to(device).eval()

    @torch.no_grad()
    def predict_score(self, frames, flows):
        """
        frames: list[np.ndarray]  -> len = T, shape = (H, W, 3)
        flows:  list[np.ndarray]  -> len = T-1 or T, shape = (H, W, 2)
        """

        # ========== RGB ==========
        # list -> np -> torch
        rgb = np.stack(frames, axis=0)           # (T, H, W, 3)
        rgb = torch.from_numpy(rgb).float() / 255.0
        rgb = rgb.permute(3, 0, 1, 2)             # (3, T, H, W)
        rgb = rgb.unsqueeze(0)                    # (1, 3, T, H, W)

        # ========== FLOW ==========
        flow = np.stack(flows, axis=0)            # (T, H, W, 2)
        flow = torch.from_numpy(flow).float()
        flow = flow.permute(3, 0, 1, 2)            # (2, T, H, W)
        flow = flow.unsqueeze(0)                  # (1, 2, T, H, W)

        # ========== Device ==========
        rgb = rgb.to(self.device)
        flow = flow.to(self.device)

        # ========== Forward ==========
        with torch.no_grad():
            logits = self.model(rgb, flow)        # (1, 2)
            prob = torch.softmax(logits, dim=1)[0, 1].item()

        return prob

