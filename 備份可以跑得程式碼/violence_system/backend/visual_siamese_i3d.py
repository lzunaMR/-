# backend/visual_siamese_i3d.py
import json
import torch
import numpy as np
from pathlib import Path
from typing import Dict

from backend.config import WEIGHTS_DIR, POS_INDEX, NUM_FRAMES
from your_models.SiameseI3D import I3D_Siamese

IMGNET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1,1,1,3)
IMGNET_STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1,1,1,3)
FLOW_CLIP = 20.0

def _prep_rgb(frames_bgr):
    rgb = np.stack([f[..., ::-1] for f in frames_bgr], axis=0).astype(np.float32) / 255.0
    rgb = (rgb - IMGNET_MEAN) / IMGNET_STD
    rgb = np.transpose(rgb, (3,0,1,2))
    return torch.from_numpy(rgb).unsqueeze(0)

def _prep_flow(flows_f32):
    flow = np.stack(flows_f32, axis=0).astype(np.float32)
    flow = np.clip(flow, -FLOW_CLIP, FLOW_CLIP) / FLOW_CLIP
    flow = np.transpose(flow, (3,0,1,2))
    if flow.shape[1] < NUM_FRAMES:
        pad = flow[:, -1:, :, :]
        flow = np.concatenate([flow, pad], axis=1)
    flow = flow[:, :NUM_FRAMES, :, :]
    return torch.from_numpy(flow).unsqueeze(0)

def sigmoid(x: float) -> float:
    return float(1.0 / (1.0 + np.exp(-x)))

class VisualSiameseI3D:
    """
    Prototype 相似度輸出 violence score（不重訓）
    - 需要 prototypes.json（可由 val_sweep 或先跑一次 prototype_build）
    """
    def __init__(self, dataset: str, device: torch.device, proto_path: Path):
        if dataset == "rlvs":
            w = WEIGHTS_DIR / "RLVS_best_i3d_siamese.pth"
        elif dataset == "rwf":
            w = WEIGHTS_DIR / "RWF_best_i3d_siamese.pth"
        else:
            w = WEIGHTS_DIR / "UCF_best_i3d_siamese.pth"

        ckpt = torch.load(str(w), map_location="cpu")
        self.device = device
        self.model = I3D_Siamese()
        self.model.load_state_dict(ckpt["model"], strict=True)
        self.model.to(device).eval()

        self.proto = json.loads(proto_path.read_text(encoding="utf-8"))
        self.E_pos = torch.tensor(self.proto["E_pos"], dtype=torch.float32, device=device).unsqueeze(0)
        self.E_neg = torch.tensor(self.proto["E_neg"], dtype=torch.float32, device=device).unsqueeze(0)
        self.k = float(self.proto.get("k", 10.0))  # 可調

    @torch.no_grad()
    def predict_score(self, frames_bgr, flows_f32) -> float:
        rgb = _prep_rgb(frames_bgr).to(self.device)
        flow = _prep_flow(flows_f32).to(self.device)
        z = self.model.forward_once(rgb, flow)  # (1,D) L2-normalized

        s_pos = torch.sum(z * self.E_pos, dim=1).item()
        s_neg = torch.sum(z * self.E_neg, dim=1).item()
        score = sigmoid(self.k * (s_pos - s_neg))
        return float(score)
