#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Siamese I3D (RGB+Flow) for Pairwise Metric Learning on LMDB (RLVS pipeline)

新增：
- Early Stopping（以 val_f1 監控，支援 patience / min_delta）
- metrics_summary.json 會寫入完整 config 與 early_stopping 訊息
- Test 前自動還原到最佳權重（best_state）再評估
- **Train/Val 四大曲線：Loss / Accuracy / F1 / AUPRC（含 train 整體走向）**
- 輸出 metrics.csv（逐 epoch，含 train 與 val 指標）
"""

import os, json, random, csv, sys
from dataclasses import dataclass
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    average_precision_score, precision_recall_curve, confusion_matrix
)
from tqdm.auto import tqdm

# Matplotlib（非互動 backend）
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --- AMP 相容層 ---
try:
    from torch.amp import GradScaler as AMPGradScaler, autocast as AMPAutocast
    _AMP_MODE = "torch.amp"
except Exception:
    from torch.cuda.amp import GradScaler as AMPGradScaler, autocast as AMPAutocast
    _AMP_MODE = "cuda.amp"

def make_grad_scaler():
    if _AMP_MODE == "torch.amp":
        return AMPGradScaler('cuda' if torch.cuda.is_available() else 'cpu')
    return AMPGradScaler(enabled=torch.cuda.is_available())

def amp_autocast():
    if _AMP_MODE == "torch.amp":
        return AMPAutocast(device_type='cuda' if torch.cuda.is_available() else 'cpu')
    return AMPAutocast(enabled=torch.cuda.is_available())
# --- AMP 結束 ---

# =========================
# CONFIG：請在這裡直接設定
# =========================
CONFIG = {
    # 你的 LMDB 根目錄：底下應該有 train.lmdb / val.lmdb / test.lmdb
    "RGB_LMDB_ROOT":  r"d:\RLVS_RGB_lmdb",
    "FLOW_LMDB_ROOT": r"d:\RLVS_flow_lmdb",

    # 輸出目錄
    "SAVE_DIR": "./runs_siamese_i3d",

    # 訓練參數
    "EPOCHS": 60,
    "BATCH_SIZE": 6,
    "LR": 8e-5,
    "WEIGHT_DECAY": 1.2e-3,
    "MARGIN": 1,
    "NUM_WORKERS": 6,
    "SEED": 42,

    # 投影頭
    "EMBED_DIM": 192,
    "DROPOUT_P": 0.65,
    "USE_LAYERNORM": True,  # 小 batch 時可改 True 較穩

    # I3D 預訓練權重（可為 None）
    "RGB_PRETRAINED": r"C:\Users\WMNL\Desktop\期刊\rgb_charades.pt",
    "FLOW_PRETRAINED": r"C:\Users\WMNL\Desktop\期刊\flow_charades.pt",

    # 門檻掃描設定（在驗證集進行）
    "SWEEP_MIN": 0.05,
    "SWEEP_MAX": 0.90,
    "SWEEP_STEPS": 700,

    # 成對配對的正負比例（Same:Different）
    "POS_NEG_RATIO": 0.4,  # 0.5 代表 1:1

    # 測試策略：左側固定暴力(正類)為 anchor
    "TEST_ANCHOR_POSITIVE": True,

    # ====== Early Stopping 參數 ======
    # 以 val_f1 為監控指標；若連續 patience 個 epoch 未提升超過 min_delta，則提早停止
    "EARLY_STOPPING_PATIENCE": 20,
    "EARLY_STOPPING_MIN_DELTA": 2e-4,
}

# 依賴
try:
    from pytorch_i3d import InceptionI3d
except Exception as e:
    raise RuntimeError("找不到 InceptionI3d。請確認有 pytorch_i3d.py") from e

try:
    import rlvs_end2end_pipeline as DATASET_MODULE
    from rlvs_end2end_pipeline import LmdbTwoStreamDataset, LmdbReader
except Exception as e:
    raise RuntimeError("找不到 rlvs_end2end_pipeline.py 或 Lmdb* 類別") from e

def ensure_dir(p): os.makedirs(p, exist_ok=True)
def ensure_dir(p): os.makedirs(p, exist_ok=True)

# ---- 取得資料增強設定（從對應的 pipeline 模組）----
def _get_augment_from_dataset_module(ds_module):
    """
    回傳一個可 JSON 序列化的資料增強設定 dict。
    優先呼叫 pipeline 裡的 get_augment_config()，若沒有就盡量從全域變數撈常見參數。
    """
    # 1) 優先用 pipeline 自己實作的 get_augment_config()
    if hasattr(ds_module, "get_augment_config"):
        try:
            aug = ds_module.get_augment_config()
            # 確保是 dict，避免奇怪型別
            return aug if isinstance(aug, dict) else {"_warn": "get_augment_config returned non-dict"}
        except Exception as e:
            return {"_error": f"get_augment_config failed: {e}"}

    # 2) fallback：像 rw2000 這種沒有 get_augment_config() 的，從全域撈常見 key
    g = getattr(ds_module, "__dict__", {})
    keys = [
        "NUM_FRAMES", "SIZE_W", "SIZE_H",
        "HFLIP_P", "BRIGHT_DELTA", "CONTRAST_DELTA",
        "TEMP_JITTER", "FLOW_CLIP", "FLOW_BACKEND",
        "IMGNET_MEAN", "IMGNET_STD",
        "RESIZE_TO", "CENTER_CROP",
        "FRAME_STRIDE", "FRAMES_PER_CLIP",
    ]
    out = {}
    for k in keys:
        if k in g:
            out[k] = g[k]
    if not out:
        out["_warn"] = "no-known-augment-keys-found"
    return out

# 安全載入權重（略過分類頭）
def safe_load_backbone(module: torch.nn.Module, ckpt_path: str, ignore_prefixes=("logits",)):
    if not (ckpt_path and os.path.exists(ckpt_path)):
        return
    try:
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)  # type: ignore
    except TypeError:
        state = torch.load(ckpt_path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    def _skip(k: str) -> bool:
        return any(k.startswith(pfx) for pfx in ignore_prefixes)
    filtered = {k: v for k, v in state.items() if isinstance(k, str) and not _skip(k)}
    module.load_state_dict(filtered, strict=False)

# ---- Dataset wrappers ----
class LazyTwoStream:
    def __init__(self, rgb_lmdb_path: str, flow_lmdb_path: str):
        self.rgb_path = rgb_lmdb_path
        self.flow_path = flow_lmdb_path
        self._inner = None
        tmp = LmdbReader(self.rgb_path)
        try:
            self._length = len(tmp)
        finally:
            tmp.close()
    def _ensure(self):
        if self._inner is None:
            self._inner = LmdbTwoStreamDataset(
                rgb_lmdb=self.rgb_path, flow_lmdb=self.flow_path, to_torch=True
            )
    def __len__(self): return self._length
    def __getitem__(self, idx):
        self._ensure()
        return self._inner[idx]
    def close(self):
        if self._inner is not None:
            self._inner.close(); self._inner = None

class SiamesePairsFromLmdb(Dataset):
    """
    - 訓練/驗證：隨機生成正/負 pair（依 POS_NEG_RATIO）
    - 測試（anchor_positive_only=True）：左側固定正類(暴力)為 anchor，右側任一樣本
    """
    def __init__(self, rgb_lmdb_path: str, flow_lmdb_path: str,
                 pos_neg_ratio: float = 0.5, seed: int = 42, anchor_positive_only: bool = False):
        super().__init__()
        self.base = LazyTwoStream(rgb_lmdb_path, flow_lmdb_path)
        self.n = len(self.base)
        self.pos_neg_ratio = float(pos_neg_ratio)
        self.rng_seed = int(seed)
        self.anchor_positive_only = bool(anchor_positive_only)

        labels = []
        rd = LmdbReader(rgb_lmdb_path)
        try:
            for i in range(self.n):
                _, y, _, _ = rd.get(i)
                labels.append(int(y))
        finally:
            rd.close()
        self._labels = labels
        self._pos_indices = [i for i, y in enumerate(labels) if y == 1]
        self._neg_indices = [i for i, y in enumerate(labels) if y == 0]
        if len(self._pos_indices) == 0 or len(self._neg_indices) == 0:
            raise RuntimeError("資料集中有某一類為空，無法建立正/負 pair。")

    def __len__(self): return self.n

    def __getitem__(self, idx):
        wid = 0
        info = torch.utils.data.get_worker_info()
        if info is not None: wid = info.id
        rng = random.Random(self.rng_seed + 9973 * wid + 13 * int(idx))

        if self.anchor_positive_only:
            i1 = self._pos_indices[rng.randrange(0, len(self._pos_indices))]  # anchor: 正類
            y1 = 1
            i2 = rng.randrange(0, self.n)  # 任意
            y2 = self._labels[i2]
            y_pair = 1 if y2 == y1 else 0
        else:
            i1 = rng.randrange(0, self.n)
            y1 = self._labels[i1]
            make_pos = (rng.random() < self.pos_neg_ratio)
            if make_pos:
                bucket = self._pos_indices if y1 == 1 else self._neg_indices
                if len(bucket) > 1:
                    while True:
                        i2 = bucket[rng.randrange(0, len(bucket))]
                        if i2 != i1: break
                else:
                    i2 = i1
                y_pair = 1
            else:
                bucket = self._neg_indices if y1 == 1 else self._pos_indices
                i2 = bucket[rng.randrange(0, len(bucket))]
                y_pair = 0

        rgb1, flow1, _ = self.base[i1]
        rgb2, flow2, _ = self.base[i2]
        return ((rgb1, flow1), (rgb2, flow2)), torch.tensor(y_pair, dtype=torch.long)

    def close(self): self.base.close()

# ---- Model ----
class I3D_Siamese(nn.Module):
    def __init__(self, rgb_pretrained_path=None, flow_pretrained_path=None,
                 embed_dim: int = 64, dropout_p: float = 0.3, use_layernorm: bool = False):
        super().__init__()
        self.i3d_rgb  = InceptionI3d(in_channels=3)
        self.i3d_flow = InceptionI3d(in_channels=2)

        if rgb_pretrained_path:  safe_load_backbone(self.i3d_rgb,  rgb_pretrained_path, ignore_prefixes=("logits",))
        if flow_pretrained_path: safe_load_backbone(self.i3d_flow, flow_pretrained_path, ignore_prefixes=("logits",))

        self.i3d_rgb.replace_logits(1024);  self.i3d_flow.replace_logits(1024)
        self.i3d_rgb.logits  = nn.Identity(); self.i3d_flow.logits = nn.Identity()

        norm1 = nn.LayerNorm(256) if use_layernorm else nn.BatchNorm1d(256)
        norm2 = nn.LayerNorm(128) if use_layernorm else nn.BatchNorm1d(128)
        self.fc = nn.Sequential(
            nn.Linear(2048, 256), nn.ReLU(inplace=True), norm1,
            nn.Dropout(dropout_p),
            nn.Linear(256, 128), nn.ReLU(inplace=True), norm2,
            nn.Linear(128, embed_dim),
        )

    @staticmethod
    def _pool_feature(x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 5:
            x = x.mean(dim=2); x = x.mean(dim=[2,3])
        else:
            x = x.view(x.size(0), x.size(1), -1).mean(dim=2)
        return x

    def forward_once(self, rgb: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        fr = self.i3d_rgb(rgb); ff = self.i3d_flow(flow)
        fr = self._pool_feature(fr); ff = self._pool_feature(ff)
        feats = torch.cat([fr, ff], dim=1)
        z = self.fc(feats)
        z = F.normalize(z, p=2, dim=1)
        return z

    def forward(self, pair_inputs):
        (rgb1, flow1), (rgb2, flow2) = pair_inputs
        z1 = self.forward_once(rgb1, flow1)
        z2 = self.forward_once(rgb2, flow2)
        return z1, z2

# ---- Loss ----
class ContrastiveLoss(nn.Module):
    def __init__(self, margin: float = 0.5): super().__init__(); self.margin = float(margin)
    def forward(self, z1, z2, y_same):
        d = torch.norm(z1 - z2, p=2, dim=1)
        pos = y_same.float() * (d ** 2)
        neg = (1 - y_same.float()) * torch.clamp(self.margin - d, min=0.0) ** 2
        return (pos + neg).mean()

# ---- Metrics utils ----
@dataclass
class EpochMetrics:
    loss: float; acc: float; f1: float; prec: float; rec: float; auprc: float; thr: float

def pairwise_distance(z1, z2): return torch.norm(z1 - z2, p=2, dim=1)
def cosine_similarity(z1, z2): return torch.sum(z1 * z2, dim=1)
def pct(x: float) -> str: return "N/A" if x != x else f"{x*100:.2f}%"

def confusion_counts(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[1,0])  # [[TP, FN],[FP, TN]]
    TP, FN = int(cm[0,0]), int(cm[0,1]); FP, TN = int(cm[1,0]), int(cm[1,1])
    pos, neg = int(np.sum(y_true==1)), int(np.sum(y_true==0))
    return {"TP":TP,"FP":FP,"FN":FN,"TN":TN,"pos":pos,"neg":neg}, cm

# ---- Plot helpers ----
def save_csv(log_list, save_path):
    if not log_list: return
    keys = [
        "epoch","train_loss","val_loss",
        "train_acc","train_f1","train_prec","train_rec","train_auprc",
        "val_acc","val_f1","val_prec","val_rec","val_auprc",
        "best_thr","lr"
    ]
    with open(save_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys); writer.writeheader()
        for row in log_list: writer.writerow({k: row.get(k, "") for k in keys})

def plot_curve(xs, ys_list, labels, title, ylabel, save_path):
    plt.figure(figsize=(8,5))
    for ys, lab in zip(ys_list, labels): plt.plot(xs, ys, label=lab)
    plt.title(title); plt.xlabel("Epoch"); plt.ylabel(ylabel)
    plt.grid(True, linestyle="--", alpha=0.4)
    if len(labels) > 1: plt.legend()
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()

def plot_all_metrics(log_list, save_dir):
    if not log_list: return
    epochs = [r["epoch"] for r in log_list]
    tr_loss = [r["train_loss"] for r in log_list]
    va_loss = [r["val_loss"] for r in log_list]
    tr_acc  = [r["train_acc"] for r in log_list]
    va_acc  = [r["val_acc"] for r in log_list]
    tr_f1   = [r["train_f1"] for r in log_list]
    va_f1   = [r["val_f1"] for r in log_list]
    tr_ap   = [r["train_auprc"] for r in log_list]
    va_ap   = [r["val_auprc"] for r in log_list]
    plot_curve(epochs, [tr_loss, va_loss], ["train","val"], "Loss Curve", "Loss",
               os.path.join(save_dir, "loss_curve.png"))
    plot_curve(epochs, [tr_acc, va_acc], ["train","val"], "Accuracy Curve", "Accuracy",
               os.path.join(save_dir, "acc_curve.png"))
    plot_curve(epochs, [tr_f1, va_f1], ["train","val"], "F1 Curve", "F1",
               os.path.join(save_dir, "f1_curve.png"))
    plot_curve(epochs, [tr_ap, va_ap], ["train","val"], "AUPRC Curve", "AUPRC",
               os.path.join(save_dir, "auprc_curve.png"))

def plot_confusion_matrix(cm, save_path, labels=("Positive","Negative"), title="Confusion Matrix"):
    plt.figure(figsize=(5.2,4.6))
    im = plt.imshow(cm, interpolation='nearest')
    plt.title(title); plt.colorbar(im, fraction=0.046, pad=0.04)
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, labels); plt.yticks(tick_marks, labels)
    vmax = np.max(cm) if hasattr(cm, "__array__") else max(max(row) for row in cm)
    half = vmax / 2.0 if vmax != 0 else 0.0
    for i in range(2):
        for j in range(2):
            val = int(cm[i, j])
            plt.text(j, i, str(val), ha="center", va="center",
                     color=("white" if val > half else "black"), fontsize=12)
    plt.ylabel('True label'); plt.xlabel('Predicted label')
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()

def plot_pr_curve(labels_np, scores_np, save_path, title="Precision-Recall Curve"):
    precision, recall, _ = precision_recall_curve(labels_np, scores_np)
    ap = average_precision_score(labels_np, scores_np)
    plt.figure(figsize=(6,5))
    plt.plot(recall, precision, linewidth=2)
    plt.title(f"{title} (AP={ap:.4f})")
    plt.xlabel("Recall"); plt.ylabel("Precision"); plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout(); plt.savefig(save_path, dpi=150); plt.close()

# ---- Evaluate / Train ----
@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion, device,
             thr: float = None, sweep: bool = False,
             sweep_min: float = 0.05, sweep_max: float = 1.5, sweep_steps: int = 30,
             desc: str = "Eval", return_details: bool = False):
    """
    return_details=True -> 回傳 labels / dists / cos_score_01 / preds / counts / cm
    """
    model.eval()
    all_labels, all_dists, all_cos, losses = [], [], [], []
    pbar = tqdm(loader, desc=desc, dynamic_ncols=True, leave=False)
    for batch in pbar:
        ((rgb1, flow1), (rgb2, flow2)), y = batch
        rgb1, flow1 = rgb1.to(device, non_blocking=True), flow1.to(device, non_blocking=True)
        rgb2, flow2 = rgb2.to(device, non_blocking=True), flow2.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        z1, z2 = model(((rgb1, flow1), (rgb2, flow2)))
        loss = criterion(z1, z2, y)
        losses.append(loss.item()); pbar.set_postfix(loss=f"{np.mean(losses):.4f}")

        d = pairwise_distance(z1, z2).cpu().numpy()
        c = cosine_similarity(z1, z2).cpu().numpy()
        all_dists.append(d); all_cos.append(c); all_labels.append(y.cpu().numpy())

    if len(losses) == 0:
        em = EpochMetrics(0.0,0.0,0.0,0.0,0.0,float("nan"), thr if thr is not None else 0.5)
        return (em, {}) if return_details else em

    all_dists = np.concatenate(all_dists, axis=0)
    all_cos   = np.concatenate(all_cos, axis=0)
    labels    = np.concatenate(all_labels, axis=0).astype(np.int32)
    avg_loss  = float(np.mean(losses))

    used_thr = thr
    if sweep:
        best_f1, best_thr = -1.0, None
        for t in np.linspace(sweep_min, sweep_max, num=sweep_steps):
            preds_tmp = (all_dists < t).astype(np.int32)
            f1_tmp = f1_score(labels, preds_tmp, zero_division=0)
            if f1_tmp > best_f1:
                best_f1, best_thr = f1_tmp, float(t)
        used_thr = best_thr if best_thr is not None else (thr if thr is not None else 0.5)

    preds = (all_dists < used_thr).astype(np.int32)
    acc  = accuracy_score(labels, preds)
    f1   = f1_score(labels, preds, zero_division=0)
    prec = precision_score(labels, preds, zero_division=0)
    rec  = recall_score(labels, preds, zero_division=0)

    cos_score_01 = (all_cos + 1.0) / 2.0
    try: auprc = average_precision_score(labels, cos_score_01)
    except Exception: auprc = float("nan")

    em = EpochMetrics(loss=avg_loss, acc=acc, f1=f1, prec=prec, rec=rec, auprc=auprc, thr=used_thr)

    if return_details:
        counts, cm = confusion_counts(labels, preds)
        details = {"labels": labels, "dists": all_dists, "cos_score_01": cos_score_01,
                   "preds": preds, "counts": counts, "cm": cm}
        return em, details
    return em

def train_one_epoch(model, loader, optimizer, scaler, criterion, device):
    model.train(); losses = []; pbar = tqdm(loader, desc="Train", dynamic_ncols=True, leave=False)
    for batch in pbar:
        ((rgb1, flow1), (rgb2, flow2)), y = batch
        rgb1, flow1 = rgb1.to(device, non_blocking=True), flow1.to(device, non_blocking=True)
        rgb2, flow2 = rgb2.to(device, non_blocking=True), flow2.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with amp_autocast():
            z1, z2 = model(((rgb1, flow1), (rgb2, flow2)))
            loss = criterion(z1, z2, y)
        scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update()
        losses.append(loss.item()); pbar.set_postfix(loss=f"{np.mean(losses):.4f}")
    return float(np.mean(losses)) if len(losses) else 0.0

# ---- Main ----
def main():
    cfg = CONFIG
    torch.manual_seed(cfg["SEED"]); np.random.seed(cfg["SEED"]); random.seed(cfg["SEED"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        try: gpu_name = torch.cuda.get_device_name(0)
        except Exception: gpu_name = "Unknown GPU"
        print(f"[Device] Using GPU: {gpu_name} | CUDA {torch.version.cuda} | PyTorch {torch.__version__}")
        print(f"[Device] GPU count: {torch.cuda.device_count()} | Current index: {torch.cuda.current_device()}")
    else:
        print(f"[Device] Using CPU | PyTorch {torch.__version__}")
    print(f"[AMP] backend: {_AMP_MODE}")

    ensure_dir(cfg["SAVE_DIR"])

    def p(root, split): return os.path.join(root, f"{split}.lmdb")
    train_ds = SiamesePairsFromLmdb(p(cfg["RGB_LMDB_ROOT"], "train"), p(cfg["FLOW_LMDB_ROOT"], "train"),
                                    pos_neg_ratio=cfg["POS_NEG_RATIO"], seed=cfg["SEED"], anchor_positive_only=False)
    val_ds   = SiamesePairsFromLmdb(p(cfg["RGB_LMDB_ROOT"], "val"),   p(cfg["FLOW_LMDB_ROOT"], "val"),
                                    pos_neg_ratio=cfg["POS_NEG_RATIO"], seed=cfg["SEED"]+1, anchor_positive_only=False)
    test_ds  = SiamesePairsFromLmdb(p(cfg["RGB_LMDB_ROOT"], "test"),  p(cfg["FLOW_LMDB_ROOT"], "test"),
                                    pos_neg_ratio=0.5, seed=cfg["SEED"]+2,
                                    anchor_positive_only=cfg["TEST_ANCHOR_POSITIVE"])

    # Windows 下避免 persistent_workers 的結束權限報錯
    persist = False

    train_loader = DataLoader(train_ds, batch_size=cfg["BATCH_SIZE"], shuffle=True,
                              num_workers=cfg["NUM_WORKERS"], pin_memory=True,
                              drop_last=True, persistent_workers=persist)
    val_loader   = DataLoader(val_ds, batch_size=cfg["BATCH_SIZE"], shuffle=False,
                              num_workers=cfg["NUM_WORKERS"], pin_memory=True,
                              drop_last=False, persistent_workers=persist)
    test_loader  = DataLoader(test_ds, batch_size=cfg["BATCH_SIZE"], shuffle=False,
                              num_workers=cfg["NUM_WORKERS"], pin_memory=True,
                              drop_last=False, persistent_workers=persist)

    model = I3D_Siamese(rgb_pretrained_path=cfg["RGB_PRETRAINED"],
                        flow_pretrained_path=cfg["FLOW_PRETRAINED"],
                        embed_dim=cfg["EMBED_DIM"],
                        dropout_p=cfg["DROPOUT_P"],
                        use_layernorm=cfg["USE_LAYERNORM"]).to(device)

    criterion = ContrastiveLoss(margin=cfg["MARGIN"])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["LR"], weight_decay=cfg["WEIGHT_DECAY"])
    scaler    = make_grad_scaler()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=3)

    best_val_f1, best_epoch = -1.0, -1
    best_thr = cfg["MARGIN"]
    best_state = None
    log = []

    # 追蹤「Train 最佳一次」（用 train 評估的 f1 最大）
    best_train_f1, best_train_epoch, best_train_record = -1.0, -1, None

    # ====== Early Stopping 狀態 ======
    patience = int(cfg["EARLY_STOPPING_PATIENCE"])
    min_delta = float(cfg["EARLY_STOPPING_MIN_DELTA"])
    no_improve = 0
    stopped_early = False
    stopped_epoch = None

    for epoch in range(1, cfg["EPOCHS"] + 1):
        print(f"\n=== Epoch {epoch}/{cfg['EPOCHS']} ===")
        tr_loss = train_one_epoch(model, train_loader, optimizer, scaler, criterion, device)

        # 先用當前 best_thr 評估「Train」百分比指標（不掃描門檻）
        train_metrics = evaluate(model, train_loader, criterion, device,
                                 thr=best_thr, sweep=False, desc="Train@Eval", return_details=False)

        # 再跑「Val」，掃描門檻挑 best_thr
        val_metrics = evaluate(model, val_loader, criterion, device,
                               thr=best_thr, sweep=True,
                               sweep_min=cfg["SWEEP_MIN"], sweep_max=cfg["SWEEP_MAX"], sweep_steps=cfg["SWEEP_STEPS"],
                               desc="Eval", return_details=False)
        scheduler.step(val_metrics.f1)

        record = {
            "epoch": epoch,
            "train_loss": tr_loss,
            "val_loss": val_metrics.loss,

            "train_acc": train_metrics.acc,
            "train_f1":  train_metrics.f1,
            "train_prec":train_metrics.prec,
            "train_rec": train_metrics.rec,
            "train_auprc": train_metrics.auprc,

            "val_acc": val_metrics.acc,
            "val_f1":  val_metrics.f1,
            "val_prec":val_metrics.prec,
            "val_rec": val_metrics.rec,
            "val_auprc": val_metrics.auprc,

            "best_thr": val_metrics.thr,
            "lr": optimizer.param_groups[0]["lr"]
        }
        log.append(record)

        print(json.dumps({
            "epoch": epoch,
            "train_loss": tr_loss,
            "val_loss": val_metrics.loss,
            "best_thr": val_metrics.thr,
            "lr": optimizer.param_groups[0]["lr"],

            "train_acc(%)":  pct(record["train_acc"]),
            "train_f1(%)":   pct(record["train_f1"]),
            "train_prec(%)": pct(record["train_prec"]),
            "train_rec(%)":  pct(record["train_rec"]),
            "train_auprc(%)":pct(record["train_auprc"]),

            "val_acc(%)":  pct(record["val_acc"]),
            "val_f1(%)":   pct(record["val_f1"]),
            "val_prec(%)": pct(record["val_prec"]),
            "val_rec(%)":  pct(record["val_rec"]),
            "val_auprc(%)":pct(record["val_auprc"]),
        }, ensure_ascii=False, indent=2))

        # 更新 best-train（以 train_f1 為準）
        if train_metrics.f1 > best_train_f1:
            best_train_f1 = train_metrics.f1
            best_train_epoch = epoch
            best_train_record = {
                "epoch": epoch,
                "train_acc": train_metrics.acc,
                "train_f1":  train_metrics.f1,
                "train_prec":train_metrics.prec,
                "train_rec":  train_metrics.rec,
                "train_auprc":train_metrics.auprc,
                "thr_used": best_thr,  # 當下評估用的門檻
            }

        # 是否有提升（以 val_f1）
        improved = (val_metrics.f1 > best_val_f1 + min_delta)

        # 更新 best-val（以 val_f1 為準）並保存權重
        if improved:
            best_val_f1 = val_metrics.f1
            best_epoch  = epoch
            best_thr    = val_metrics.thr
            best_state  = {
                "model": model.state_dict(),
                "epoch": epoch,
                "best_thr": best_thr,
                "val_metrics": record,
                "config": cfg,
            }
            torch.save(best_state, os.path.join(cfg["SAVE_DIR"], "best_i3d_siamese.pth"))
            no_improve = 0
        else:
            no_improve += 1

        # Early Stopping 檢查
        if patience > 0 and no_improve >= patience:
            stopped_early = True
            stopped_epoch = epoch
            print(f"[EarlyStopping] No improvement in val_f1 for {patience} epochs (min_delta={min_delta}). Stop at epoch {epoch}.")
            break

    # 基本曲線 & CSV（含 train/val）
    save_csv(log, os.path.join(cfg["SAVE_DIR"], "metrics.csv"))
    plot_all_metrics(log, cfg["SAVE_DIR"])

    # 若有最佳狀態，先還原之（以最佳模型繪圖與做 test）
    if best_state is not None:
        model.load_state_dict(best_state["model"])

    # === 以 best_thr 重跑 Val，產出唯一的 Val 混淆矩陣 / PR 圖，並列印 Best Val 與 Best Train ===
    if best_state is not None:
        vm = best_state["val_metrics"]
        best_val_percent = {
            "epoch": best_state["epoch"],
            "best_thr": vm["best_thr"],
            "val_loss": vm["val_loss"],
            "val_acc":  pct(vm["val_acc"]),
            "val_f1":   pct(vm["val_f1"]),
            "val_prec": pct(vm["val_prec"]),
            "val_rec":  pct(vm["val_rec"]),
            "val_auprc":pct(vm["val_auprc"]),
        }
        print("\n=== Best Validation (by F1) ===")
        print(json.dumps(best_val_percent, ensure_ascii=False, indent=2))

        # Best Train（百分比）
        if best_train_record is not None:
            best_train_percent = {
                "epoch": best_train_record["epoch"],
                "thr_used": best_train_record["thr_used"],
                "train_acc":  pct(best_train_record["train_acc"]),
                "train_f1":   pct(best_train_record["train_f1"]),
                "train_prec": pct(best_train_record["train_prec"]),
                "train_rec":  pct(best_train_record["train_rec"]),
                "train_auprc":pct(best_train_record["train_auprc"]),
            }
            print("\n=== Best Train (by F1 on Train@Eval) ===")
            print(json.dumps(best_train_percent, ensure_ascii=False, indent=2))
        else:
            best_train_percent = None

        # 重跑一次 Val（固定 best_thr），取得 counts & cm 與 PR 曲線
        val_metrics_final, val_details_final = evaluate(model, val_loader, criterion, device,
                                            thr=best_state["best_thr"], sweep=False,
                                            desc="Eval@BestThr", return_details=True)
        val_counts = val_details_final["counts"]
        print("[Val Counts] ", json.dumps(val_counts, ensure_ascii=False))

        cm_path = os.path.join(cfg["SAVE_DIR"], "confusion_matrix_val.png")
        pr_path = os.path.join(cfg["SAVE_DIR"], "pr_curve_val.png")
        plot_confusion_matrix(val_details_final["cm"], cm_path, title="Validation Confusion Matrix (Best Thr)")
        plot_pr_curve(val_details_final["labels"], val_details_final["cos_score_01"], pr_path, title="Validation PR Curve")

        # ---- 寫入 metrics_summary.json（含 config 與 early_stopping）----
        with open(os.path.join(cfg["SAVE_DIR"], "metrics_summary.json"), "w", encoding="utf-8") as f:
            json.dump({
                "config": cfg,
                "augment": _get_augment_from_dataset_module(DATASET_MODULE),
                "early_stopping": {
                    "enabled": True if patience > 0 else False,
                    "patience": patience,
                    "min_delta": min_delta,
                    "stopped_early": stopped_early,
                    "stopped_epoch": stopped_epoch,
                },
                "best_validation": best_val_percent,
                "best_validation_counts": val_counts,
                "best_train": best_train_percent,
                "val_confusion_matrix_png": "confusion_matrix_val.png",
                "val_pr_curve_png": "pr_curve_val.png"
            }, f, ensure_ascii=False, indent=2)

    # === Test（沿用 best_thr），並輸出 Test 混淆矩陣 / PR 圖（結尾一定列印） ===
    print(f"\n[Testing] 使用驗證集最佳門檻 best_thr={best_thr:.4f}（最佳 epoch: {best_epoch}）")
    test_metrics, test_details = evaluate(model, test_loader, criterion, device,
                                          thr=best_thr, sweep=False, desc="Test", return_details=True)

    test_counts = test_details["counts"]
    test_percent = {
        "test_loss": test_metrics.loss,
        "test_acc":  pct(test_metrics.acc),
        "test_f1":   pct(test_metrics.f1),
        "test_prec": pct(test_metrics.prec),
        "test_rec":  pct(test_metrics.rec),
        "test_auprc":pct(test_metrics.auprc),
        "used_thr":  test_metrics.thr,
        "TP": test_counts["TP"], "FP": test_counts["FP"],
        "FN": test_counts["FN"], "TN": test_counts["TN"],
        "pos": test_counts["pos"], "neg": test_counts["neg"]
    }
    print("\n=== Test (with best_thr) ===")
    print(json.dumps(test_percent, ensure_ascii=False, indent=2))

    cm_test_path = os.path.join(cfg["SAVE_DIR"], "confusion_matrix_test.png")
    pr_test_path = os.path.join(cfg["SAVE_DIR"], "pr_curve_test.png")
    plot_confusion_matrix(test_details["cm"], cm_test_path, title="Test Confusion Matrix")
    plot_pr_curve(test_details["labels"], test_details["cos_score_01"], pr_test_path, title="Test PR Curve")

    # 追加寫入 summary（保留既有欄位，確保 config 與 early_stopping 留存）
    try:
        summ_path = os.path.join(cfg["SAVE_DIR"], "metrics_summary.json")
        prev = {}
        if os.path.exists(summ_path):
            with open(summ_path, "r", encoding="utf-8") as f:
                prev = json.load(f)
        # 若前面未建立（例如極端情況 best_state 為 None），補上 config/early_stopping
        if "config" not in prev:
            prev["config"] = cfg
        if "early_stopping" not in prev:
            prev["early_stopping"] = {
                "enabled": True if patience > 0 else False,
                "patience": patience,
                "min_delta": min_delta,
                "stopped_early": False if stopped_early is None else stopped_early,
                "stopped_epoch": stopped_epoch,
            }
        prev["test"] = test_percent
        prev["test_confusion_matrix_png"] = "confusion_matrix_test.png"
        prev["test_pr_curve_png"] = "pr_curve_test.png"
        with open(summ_path, "w", encoding="utf-8") as f:
            json.dump(prev, f, ensure_ascii=False, indent=2)
    except Exception as e:
        print(f"[Warn] Failed to write metrics_summary.json: {e}")

    # 存 final（原始小數，用於後處理或重現）
    final = {
        "model": model.state_dict(),
        "best_thr": best_thr,
        "best_epoch": best_epoch,
        "best_train_epoch": best_train_epoch,
        "test_metrics": {
            "loss": test_metrics.loss,
            "acc": test_metrics.acc,
            "f1": test_metrics.f1,
            "prec": test_metrics.prec,
            "rec": test_metrics.rec,
            "auprc": test_metrics.auprc,
            "thr": test_metrics.thr
        },
        "log": log,
        "config": cfg,
        "early_stopping": {
            "enabled": True if patience > 0 else False,
            "patience": patience,
            "min_delta": min_delta,
            "stopped_early": stopped_early,
            "stopped_epoch": stopped_epoch,
        }
    }
    torch.save(final, os.path.join(cfg["SAVE_DIR"], "i3d_siamese_final.pth"))

    train_ds.close(); val_ds.close(); test_ds.close()

if __name__ == "__main__":
    main()
