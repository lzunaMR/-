"""train_stgcn_violence_ucf_fix.py

UCF Skeleton(ST-GCN) 訓練腳本（已修正版）

你要求的改動：
1) ✅ 把 config 直接寫在程式碼裡（不再讀 config.json）
2) ✅ 記錄 **train 最好一次** + **val 最好一次** 的指標與 epoch
3) ✅ Val 做 threshold sweep，Test 使用 **Val 選出來的 best_threshold**
4) ✅ 產出圖與其他資訊：acc/f1/loss/auprc 曲線、val/test 混淆矩陣、val/test PR curve
5) ✅ run 目錄自動建立：./runs/stgcn_ucf_YYYYmmdd-HHMMSS/

建議你先把這支檔案跟以下兩個檔案放在同一層：
- skeleton_lmdb_dataset.py
- stgcn_model.py

然後直接：
    (.venv312) PS> python .\train_stgcn_violence_ucf_fix.py
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from skeleton_lmdb_dataset import SkeletonLmdbDataset
from stgcn_model import STGCN


# =========================
# 內嵌 Config（你要的「不用外部 config.json」）
# =========================


CONFIG: Dict = {
    "DATASET_NAME": "UCF",
    "LMDB_ROOT": r"C:/UCF_SKELETON_LMDB",  # 你目前印出的路徑
    "RUNS_DIR": "runs",
    "SEED": 42,
    "DEVICE": "cuda" if torch.cuda.is_available() else "cpu",

    # ---- model ----
    "NUM_CLASSES": 2,
    "IN_CHANNELS": 3,
    "NUM_PERSON": 2,

    # ---- train ----
    "EPOCHS": 80,
    "BATCH_SIZE": 32,
    "NUM_WORKERS": 0,  # Windows 建議先 0；你確認穩定後再改 2/4
    "LR": 3e-4,
    "WEIGHT_DECAY": 1e-3,
    "GRAD_CLIP": 5.0,
    "USE_WEIGHTED_SAMPLER": True,  # 小資料集 + 類別不平衡時通常更穩

    # ---- loss balance ----
    # pos_weight = neg/pos 可能太大會導致「幾乎全判 Violence」；因此加上上限
    "POS_WEIGHT_CAP": 2.5,

    # ---- threshold sweep ----
    # 你之前出現 F1=0 很常是因為閾值不合理；這裡在 val 上掃 0.05~0.95
    "THR_MIN": 0.05,
    "THR_MAX": 0.95,
    "THR_STEP": 0.01,

    # ---- early stopping ----
    "EARLY_STOPPING": True,
    "PATIENCE": 15,

    # ---- scheduler ----
    "SCHEDULER": {
        "TYPE": "cosine",  # "cosine" | "none"
    },
}


# =========================
# Utils
# =========================


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b != 0 else 0.0


@dataclass
class Metrics:
    loss: float
    acc: float
    precision: float
    recall: float
    f1: float
    auprc: float
    best_thr: float


def precision_recall_curve_simple(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """不用 sklearn 的簡易 PR curve，回傳 precision, recall（由高分到低分掃描）"""
    order = np.argsort(-y_score)
    y_true = y_true[order]
    y_score = y_score[order]

    tp = 0
    fp = 0
    fn = int(np.sum(y_true == 1))
    precision_list = [1.0]
    recall_list = [0.0]

    for i in range(len(y_true)):
        if y_true[i] == 1:
            tp += 1
            fn -= 1
        else:
            fp += 1
        precision_list.append(safe_div(tp, tp + fp))
        recall_list.append(safe_div(tp, tp + fn))

    return np.array(precision_list, dtype=np.float32), np.array(recall_list, dtype=np.float32)


def auprc_from_pr(precision: np.ndarray, recall: np.ndarray) -> float:
    # recall 是 x 軸，使用梯形積分
    order = np.argsort(recall)
    recall = recall[order]
    precision = precision[order]
    return float(np.trapz(precision, recall))


def compute_confusion(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    # [[TN, FP], [FN, TP]]
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    return np.array([[tn, fp], [fn, tp]], dtype=np.int64)


def compute_metrics_from_scores(
    y_true: np.ndarray,
    y_score: np.ndarray,
    thresholds: np.ndarray,
) -> Tuple[Metrics, Dict[str, np.ndarray]]:
    """在多個 threshold 上找 best F1，並回傳 best 指標 + PR curve"""
    best = None
    best_thr = 0.5

    for thr in thresholds:
        y_pred = (y_score >= thr).astype(np.int64)
        tp = int(np.sum((y_true == 1) & (y_pred == 1)))
        fp = int(np.sum((y_true == 0) & (y_pred == 1)))
        fn = int(np.sum((y_true == 1) & (y_pred == 0)))
        tn = int(np.sum((y_true == 0) & (y_pred == 0)))
        precision = safe_div(tp, tp + fp)
        recall = safe_div(tp, tp + fn)
        f1 = safe_div(2 * precision * recall, precision + recall)
        acc = safe_div(tp + tn, tp + tn + fp + fn)
        if best is None or f1 > best["f1"]:
            best = {"acc": acc, "precision": precision, "recall": recall, "f1": f1}
            best_thr = float(thr)

    pr, rc = precision_recall_curve_simple(y_true, y_score)
    auprc = auprc_from_pr(pr, rc)

    # loss 在外面算；這裡先填 0
    m = Metrics(loss=0.0, acc=best["acc"], precision=best["precision"], recall=best["recall"], f1=best["f1"], auprc=auprc, best_thr=best_thr)
    aux = {
        "precision_curve": pr,
        "recall_curve": rc,
    }
    return m, aux


def plot_curve(xs: List[int], ys1: List[float], ys2: List[float], label1: str, label2: str, title: str, ylabel: str, out_path: Path) -> None:
    plt.figure()
    plt.plot(xs, ys1, label=label1)
    plt.plot(xs, ys2, label=label2)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_single_curve(xs: List[int], ys: List[float], label: str, title: str, ylabel: str, out_path: Path) -> None:
    plt.figure()
    plt.plot(xs, ys, label=label)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_confusion(cm: np.ndarray, title: str, out_path: Path) -> None:
    plt.figure()
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["NonViolence", "Violence"], rotation=45)
    plt.yticks(tick_marks, ["NonViolence", "Violence"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def plot_pr_curve(precision: np.ndarray, recall: np.ndarray, title: str, auprc: float, out_path: Path) -> None:
    plt.figure()
    plt.plot(recall, precision, label=f"PR Curve (AUPRC={auprc:.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# =========================
# Train / Eval
# =========================


def make_weighted_sampler(labels: List[int]) -> WeightedRandomSampler:
    labels_np = np.array(labels, dtype=np.int64)
    class_counts = np.bincount(labels_np, minlength=2).astype(np.float32)
    class_counts[class_counts == 0] = 1.0
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[labels_np]
    return WeightedRandomSampler(weights=torch.tensor(sample_weights, dtype=torch.double), num_samples=len(sample_weights), replacement=True)


def collect_labels_for_sampler(ds: SkeletonLmdbDataset) -> List[int]:
    # 走一次 dataset 取 label（UCF train 只有 336，不會太慢）
    labels = []
    for i in range(len(ds)):
        _, y = ds[i]
        labels.append(int(y))
    return labels


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float,
    thresholds: np.ndarray,
) -> Tuple[float, Metrics]:
    model.train()
    total_loss = 0.0
    all_scores: List[np.ndarray] = []
    all_true: List[np.ndarray] = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device).float()

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)  # (B,2)
        pos_logits = logits[:, 1]
        loss = criterion(pos_logits, y)
        loss.backward()

        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        total_loss += loss.item() * x.size(0)

        with torch.no_grad():
            scores = torch.sigmoid(pos_logits).detach().cpu().numpy()
            all_scores.append(scores)
            all_true.append(y.detach().cpu().numpy())

    y_score = np.concatenate(all_scores, axis=0)
    y_true = np.concatenate(all_true, axis=0).astype(np.int64)
    m, _ = compute_metrics_from_scores(y_true, y_score, thresholds)
    m.loss = total_loss / len(loader.dataset)
    return m.loss, m


@torch.no_grad()
def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    thresholds: np.ndarray,
) -> Tuple[Metrics, Dict[str, np.ndarray], np.ndarray]:
    model.eval()
    total_loss = 0.0
    all_scores: List[np.ndarray] = []
    all_true: List[np.ndarray] = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device).float()
        logits = model(x)
        pos_logits = logits[:, 1]
        loss = criterion(pos_logits, y)
        total_loss += loss.item() * x.size(0)

        scores = torch.sigmoid(pos_logits).detach().cpu().numpy()
        all_scores.append(scores)
        all_true.append(y.detach().cpu().numpy())

    y_score = np.concatenate(all_scores, axis=0)
    y_true = np.concatenate(all_true, axis=0).astype(np.int64)

    m, aux = compute_metrics_from_scores(y_true, y_score, thresholds)
    m.loss = total_loss / len(loader.dataset)

    y_pred = (y_score >= m.best_thr).astype(np.int64)
    cm = compute_confusion(y_true, y_pred)
    return m, aux, cm


# =========================
# Main
# =========================


def main() -> None:
    seed_everything(int(CONFIG["SEED"]))
    device = torch.device(CONFIG["DEVICE"])

    # run dir
    run_name = f"stgcn_ucf_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    run_dir = Path(CONFIG["RUNS_DIR"]) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # save config snapshot
    with open(run_dir / "config_snapshot.json", "w", encoding="utf-8") as f:
        json.dump(CONFIG, f, ensure_ascii=False, indent=2)

    lmdb_root = CONFIG["LMDB_ROOT"]
    train_set = SkeletonLmdbDataset(os.path.join(lmdb_root, "train.lmdb"))
    val_set   = SkeletonLmdbDataset(os.path.join(lmdb_root, "val.lmdb"))
    test_set  = SkeletonLmdbDataset(os.path.join(lmdb_root, "test.lmdb"))


    # dataloader
    if CONFIG["USE_WEIGHTED_SAMPLER"]:
        labels = collect_labels_for_sampler(train_set)
        sampler = make_weighted_sampler(labels)
        train_loader = DataLoader(
            train_set,
            batch_size=CONFIG["BATCH_SIZE"],
            sampler=sampler,
            num_workers=CONFIG["NUM_WORKERS"],
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )
    else:
        train_loader = DataLoader(
            train_set,
            batch_size=CONFIG["BATCH_SIZE"],
            shuffle=True,
            num_workers=CONFIG["NUM_WORKERS"],
            pin_memory=(device.type == "cuda"),
            drop_last=False,
        )

    val_loader = DataLoader(
        val_set,
        batch_size=CONFIG["BATCH_SIZE"],
        shuffle=False,
        num_workers=CONFIG["NUM_WORKERS"],
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_set,
        batch_size=CONFIG["BATCH_SIZE"],
        shuffle=False,
        num_workers=CONFIG["NUM_WORKERS"],
        pin_memory=(device.type == "cuda"),
    )

    # model
    model = STGCN(
        in_channels=CONFIG["IN_CHANNELS"],
        num_classes=CONFIG["NUM_CLASSES"],
        num_person=CONFIG["NUM_PERSON"],
    ).to(device)

    # pos_weight (cap)
    # 注意：此處用原始 train_set 統計（不是 sampler 後的分佈）
    train_labels = [int(train_set[i][1]) for i in range(len(train_set))]
    pos = sum(train_labels)
    neg = len(train_labels) - pos
    if pos == 0:
        pos = 1
    raw_pos_weight = neg / pos
    pos_weight = min(float(raw_pos_weight), float(CONFIG["POS_WEIGHT_CAP"]))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))

    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG["LR"], weight_decay=CONFIG["WEIGHT_DECAY"])

    scheduler = None
    if CONFIG["SCHEDULER"]["TYPE"] == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=int(CONFIG["EPOCHS"]))

    thresholds = np.arange(CONFIG["THR_MIN"], CONFIG["THR_MAX"] + 1e-9, CONFIG["THR_STEP"], dtype=np.float32)

    # history
    epochs = []
    tr_acc, va_acc = [], []
    tr_f1, va_f1 = [], []
    tr_loss, va_loss = [], []
    va_auprc = []
    tr_thr, va_thr = [], []

    # best trackers
    best_val = {"f1": -1.0, "epoch": -1, "metrics": None}
    best_train = {"f1": -1.0, "epoch": -1, "metrics": None}
    patience_counter = 0

    print(f"[Device] {device}")
    print(f"[Loss] BCEWithLogits + pos_weight (raw={raw_pos_weight:.3f}, capped={pos_weight:.3f})")
    print(f"[Run] {run_dir}")

    for ep in range(1, int(CONFIG["EPOCHS"]) + 1):
        t0 = time.time()

        train_loss_ep, train_m = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            grad_clip=float(CONFIG["GRAD_CLIP"]),
            thresholds=thresholds,
        )
        val_m, val_aux, val_cm = eval_epoch(model, val_loader, criterion, device, thresholds)

        if scheduler is not None:
            scheduler.step()

        epochs.append(ep)
        tr_acc.append(train_m.acc)
        va_acc.append(val_m.acc)
        tr_f1.append(train_m.f1)
        va_f1.append(val_m.f1)
        tr_loss.append(train_m.loss)
        va_loss.append(val_m.loss)
        va_auprc.append(val_m.auprc)
        tr_thr.append(train_m.best_thr)
        va_thr.append(val_m.best_thr)

        # best train
        if train_m.f1 > best_train["f1"]:
            best_train = {"f1": train_m.f1, "epoch": ep, "metrics": asdict(train_m)}

        # best val
        improved = val_m.f1 > best_val["f1"]
        if improved:
            best_val = {"f1": val_m.f1, "epoch": ep, "metrics": asdict(val_m)}
            # save best checkpoint (by val)
            torch.save(model.state_dict(), run_dir / "best_val.pt")
            # also save best val cm/pr
            plot_confusion(val_cm, "Confusion Matrix (Val) [best_val_epoch]", run_dir / "confusion_matrix_val_best.png")
            plot_pr_curve(val_aux["precision_curve"], val_aux["recall_curve"], "Precision-Recall Curve (Val) [best_val_epoch]", val_m.auprc, run_dir / "pr_curve_val_best.png")
            patience_counter = 0
        else:
            patience_counter += 1

        dt = time.time() - t0
        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"[Epoch {ep:03d}] "
            f"train loss={train_m.loss:.4f} acc={train_m.acc:.4f} f1={train_m.f1:.4f} thr={train_m.best_thr:.2f} | "
            f"val loss={val_m.loss:.4f} acc={val_m.acc:.4f} f1={val_m.f1:.4f} auprc={val_m.auprc:.4f} thr={val_m.best_thr:.2f} | "
            f"lr={lr_now:.2e} time={dt:.1f}s"
        )

        if CONFIG["EARLY_STOPPING"] and patience_counter >= int(CONFIG["PATIENCE"]):
            print(f"[EarlyStopping] stop at epoch={ep} (patience={CONFIG['PATIENCE']})")
            break

    # ============ Test (use best val checkpoint + best val threshold) ============
    if (run_dir / "best_val.pt").exists():
        model.load_state_dict(torch.load(run_dir / "best_val.pt", map_location=device))

    # 在 test 評估時：threshold 要用 best_val 的 threshold（避免偷看 test）
    best_val_thr = float(best_val["metrics"]["best_thr"]) if best_val["metrics"] is not None else 0.5
    test_m, test_aux, test_cm = eval_epoch(model, test_loader, criterion, device, thresholds)

    # 覆蓋 test_m 的 threshold 來對齊 best_val_thr（公平評估）
    # 重新計算 test 指標（用固定閾值）
    # --------------------------------------------------------------
    # 這段是你之前結果很怪的一個核心點：如果你讓 test 也 sweep，等於用 test 找到最好切點，
    # 在學術報告通常要避免。你可以留一份 test_sweep 供 debug，但報告用 val_thr。
    # --------------------------------------------------------------
    # 重新跑一次 test 分數收集（避免再 forward 一次，這裡直接利用 aux 不行，所以簡單再 eval 一次）
    # （test set 很小：82，不會慢）
    model.eval()
    all_scores, all_true = [], []
    for x, y in test_loader:
        x = x.to(device)
        y = y.to(device).float()
        logits = model(x)
        pos_logits = logits[:, 1]
        scores = torch.sigmoid(pos_logits).detach().cpu().numpy()
        all_scores.append(scores)
        all_true.append(y.detach().cpu().numpy())
    y_score = np.concatenate(all_scores, axis=0)
    y_true = np.concatenate(all_true, axis=0).astype(np.int64)
    y_pred = (y_score >= best_val_thr).astype(np.int64)
    cm_fixed = compute_confusion(y_true, y_pred)
    # compute fixed-thr metrics
    tp = int(cm_fixed[1, 1])
    fp = int(cm_fixed[0, 1])
    fn = int(cm_fixed[1, 0])
    tn = int(cm_fixed[0, 0])
    precision = safe_div(tp, tp + fp)
    recall = safe_div(tp, tp + fn)
    f1 = safe_div(2 * precision * recall, precision + recall)
    acc = safe_div(tp + tn, tp + tn + fp + fn)
    pr, rc = precision_recall_curve_simple(y_true, y_score)
    auprc = auprc_from_pr(pr, rc)
    test_fixed = Metrics(loss=test_m.loss, acc=acc, precision=precision, recall=recall, f1=f1, auprc=auprc, best_thr=best_val_thr)

    # plots
    plot_curve(epochs, tr_acc, va_acc, "Train Acc", "Val Acc", "Train / Val Accuracy", "Accuracy", run_dir / "acc_curve.png")
    plot_curve(epochs, tr_f1, va_f1, "Train F1", "Val F1", "Train / Val F1-score", "F1-score", run_dir / "f1_curve.png")
    plot_curve(epochs, tr_loss, va_loss, "Train Loss", "Val Loss", "Train / Val Loss", "Loss", run_dir / "loss_curve.png")
    plot_single_curve(epochs, va_auprc, "Val AUPRC", "Val AUPRC over Epochs", "AUPRC", run_dir / "auprc_curve.png")
    plot_confusion(cm_fixed, "Confusion Matrix (Test) [val_thr]", run_dir / "confusion_matrix_test.png")
    plot_confusion(val_cm, "Confusion Matrix (Val) [last_epoch]", run_dir / "confusion_matrix_val.png")
    plot_pr_curve(test_aux["precision_curve"], test_aux["recall_curve"], "Precision-Recall Curve (Test) [sweep-thr]", test_m.auprc, run_dir / "pr_curve_test_sweep.png")
    plot_pr_curve(pr, rc, "Precision-Recall Curve (Test) [val_thr]", test_fixed.auprc, run_dir / "pr_curve_test.png")
    plot_pr_curve(test_aux["precision_curve"], test_aux["recall_curve"], "Precision-Recall Curve (Val) [last_epoch]", test_m.auprc, run_dir / "pr_curve_val.png")

    # summary
    summary = {
        "dataset": CONFIG["DATASET_NAME"],
        "lmdb_root": str(lmdb_root),
        "run_dir": str(run_dir),
        "pos_weight": {"raw": raw_pos_weight, "capped": pos_weight},
        "epochs_ran": int(epochs[-1]) if epochs else 0,
        "best_train": best_train,
        "best_val": best_val,
        "test_sweep": asdict(test_m),
        "test_val_thr": asdict(test_fixed),
        "artifacts": {
            "acc_curve": "acc_curve.png",
            "f1_curve": "f1_curve.png",
            "loss_curve": "loss_curve.png",
            "auprc_curve": "auprc_curve.png",
            "confusion_matrix_val": "confusion_matrix_val.png",
            "confusion_matrix_val_best": "confusion_matrix_val_best.png" if (run_dir / "confusion_matrix_val_best.png").exists() else None,
            "confusion_matrix_test": "confusion_matrix_test.png",
            "pr_curve_val": "pr_curve_val.png",
            "pr_curve_val_best": "pr_curve_val_best.png" if (run_dir / "pr_curve_val_best.png").exists() else None,
            "pr_curve_test": "pr_curve_test.png",
            "pr_curve_test_sweep": "pr_curve_test_sweep.png",
            "best_checkpoint": "best_val.pt" if (run_dir / "best_val.pt").exists() else None,
        },
    }

    with open(run_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n=== DONE ===")
    print(f"best_train: epoch={best_train['epoch']} f1={best_train['f1']:.4f}")
    print(f"best_val  : epoch={best_val['epoch']} f1={best_val['f1']:.4f}")
    print(f"test(val_thr={best_val_thr:.2f}): acc={test_fixed.acc:.4f} f1={test_fixed.f1:.4f} auprc={test_fixed.auprc:.4f}")
    print(f"Saved to: {run_dir}")


if __name__ == "__main__":
    main()
