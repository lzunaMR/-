# train_stgcn_violence.py
# -*- coding: utf-8 -*-

from __future__ import annotations
import os
import json
import time
import random
from typing import List, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# ===== 新增：繪圖與評估相關 =====
import matplotlib
matplotlib.use("Agg")  # 避免沒有螢幕時出錯
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve, auc, confusion_matrix
import csv
# ======================================

from skeleton_lmdb_dataset import SkeletonLmdbDataset
from stgcn_model import STGCN


CONFIG = {
    # 選擇要訓練哪個資料集: "rwf2000" / "rlvs" / "ucf"
    "DATASET_NAME": "ucf",

    # 各資料集 Skeleton LMDB 路徑（改成你自己的）
    "DATASETS": {
        "rwf2000": {
            "LMDB_ROOT": r"C:\RWF_SKELETON_LMDB",
        },
        "rlvs": {
            "LMDB_ROOT": r"C:\RLVS_SKELETON_LMDB",
        },
        "ucf": {
            "LMDB_ROOT": r"C:\UCF_SKELETON_LMDB",
        },
    },

    "TRAIN": {
        "BATCH_SIZE": 16,
        "NUM_EPOCHS": 150,
        "LR": 0.00025,
        "WEIGHT_DECAY": 0.0001,
        "NUM_WORKERS": 4,
        "SEED": 2025,
        "DEVICE": "cuda:0",          # 沒有 GPU 就改 "cpu"
        "PRINT_FREQ": 20,
        "EARLY_STOP_PATIENCE": 25
    },

    "MODEL": {
        "IN_CHANNELS": 3,
        "NUM_CLASSES": 2,
        "NUM_PERSON": 2,
    },

    "RUN_ROOT": r".\runs\stgcn_violence",
}


# ---------------- 工具函式 ----------------

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_binary_metrics(y_true: List[int], y_pred: List[int]) -> Dict[str, float]:
    assert len(y_true) == len(y_pred)
    n = len(y_true)
    tp = fp = tn = fn = 0
    for gt, pr in zip(y_true, y_pred):
        if gt == 1 and pr == 1:
            tp += 1
        elif gt == 0 and pr == 1:
            fp += 1
        elif gt == 0 and pr == 0:
            tn += 1
        elif gt == 1 and pr == 0:
            fn += 1
    acc = (tp + tn) / n if n > 0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {
        "acc": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "n": n,
    }


# ====== 新增：畫圖相關函式 ======

def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def plot_train_val_curves(
    history: Dict[str, List[float]],
    run_dir: str,
):
    """畫 loss / acc / f1 的 Train vs Val 曲線，存成 png。"""
    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss
    plt.figure()
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    plt.plot(epochs, history["val_loss"], label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train / Val Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "loss_curve.png"))
    plt.close()

    # Accuracy
    plt.figure()
    plt.plot(epochs, history["train_acc"], label="Train Acc")
    plt.plot(epochs, history["val_acc"], label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Train / Val Accuracy")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "acc_curve.png"))
    plt.close()

    # F1
    plt.figure()
    plt.plot(epochs, history["train_f1"], label="Train F1")
    plt.plot(epochs, history["val_f1"], label="Val F1")
    plt.xlabel("Epoch")
    plt.ylabel("F1-score")
    plt.title("Train / Val F1-score")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "f1_curve.png"))
    plt.close()

    # Val AUPRC (隨 epoch 變化)
    if len(history["val_auprc"]) == len(epochs):
        plt.figure()
        plt.plot(epochs, history["val_auprc"], label="Val AUPRC")
        plt.xlabel("Epoch")
        plt.ylabel("AUPRC")
        plt.title("Val AUPRC over Epochs")
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(run_dir, "auprc_curve.png"))
        plt.close()


def plot_pr_curve(
    y_true: List[int],
    y_prob: List[float],
    title: str,
    save_path: str,
):
    """畫 Precision-Recall Curve，並在圖上標註 AUPRC。"""
    if len(y_true) == 0:
        return
    precision, recall, _ = precision_recall_curve(y_true, y_prob)
    auprc = auc(recall, precision)

    plt.figure()
    plt.plot(recall, precision, label=f"PR Curve (AUPRC={auprc:.4f})")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_confusion_matrix(
    y_true: List[int],
    y_pred: List[int],
    class_names: List[str],
    title: str,
    save_path: str,
):
    """畫混淆矩陣。"""
    if len(y_true) == 0:
        return
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    cm = cm.astype(np.int32)

    plt.figure()
    plt.imshow(cm, interpolation="nearest", aspect="equal")
    plt.title(title)
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45)
    plt.yticks(tick_marks, class_names)

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j, i, format(cm[i, j], "d"),
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black"
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def save_history_csv(history: Dict[str, List[float]], run_dir: str):
    """把每個 epoch 的指標存成 metrics.csv。"""
    csv_path = os.path.join(run_dir, "metrics.csv")
    epochs = len(history["train_loss"])
    fieldnames = [
        "epoch",
        "train_loss", "val_loss",
        "train_acc", "val_acc",
        "train_f1", "val_f1",
        "val_auprc",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for e in range(epochs):
            row = {
                "epoch": e + 1,
                "train_loss": history["train_loss"][e],
                "val_loss": history["val_loss"][e],
                "train_acc": history["train_acc"][e],
                "val_acc": history["val_acc"][e],
                "train_f1": history["train_f1"][e],
                "val_f1": history["val_f1"][e],
                "val_auprc": history["val_auprc"][e]
                if e < len(history["val_auprc"]) else 0.0,
            }
            writer.writerow(row)


# =========================================


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion,
    optimizer,
    device: torch.device,
    print_freq: int,
    epoch: int,
):
    model.train()
    running_loss = 0.0
    y_true, y_pred = [], []

    for it, (x, y) in enumerate(loader, start=1):
        # x: (N, C, T, V, M)
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad()
        out = model(x)               # (N, num_classes)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x.size(0)
        pred = out.argmax(dim=1)

        y_true.extend(y.cpu().tolist())
        y_pred.extend(pred.cpu().tolist())

        if it % print_freq == 0:
            m = compute_binary_metrics(
                y_true[-x.size(0):],
                y_pred[-x.size(0):],
            )
            print(f"[Train][Epoch {epoch}][Iter {it}/{len(loader)}] "
                  f"loss={loss.item():.4f}, acc={m['acc']:.4f}, f1={m['f1']:.4f}")

    epoch_loss = running_loss / len(loader.dataset)
    epoch_metrics = compute_binary_metrics(y_true, y_pred)
    return epoch_loss, epoch_metrics


@torch.no_grad()
def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion,
    device: torch.device,
    mode: str = "Val",
):
    """
    回傳：
      epoch_loss, epoch_metrics, y_true, y_pred, y_prob
      其中 epoch_metrics 會多一個 'auprc' 欄位，方便畫曲線。
    """
    model.eval()
    running_loss = 0.0
    y_true, y_pred = [], []
    y_prob = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)

        out = model(x)
        loss = criterion(out, y)
        running_loss += loss.item() * x.size(0)

        prob = torch.softmax(out, dim=1)[:, 1]  # positive 類別機率
        pred = out.argmax(dim=1)

        y_true.extend(y.cpu().tolist())
        y_pred.extend(pred.cpu().tolist())
        y_prob.extend(prob.cpu().tolist())

    epoch_loss = running_loss / len(loader.dataset)
    epoch_metrics = compute_binary_metrics(y_true, y_pred)

    # 這裡順便計算 AUPRC，存進 metrics 裡面
    if len(y_true) > 0:
        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        auprc = auc(recall, precision)
    else:
        auprc = 0.0
    epoch_metrics["auprc"] = auprc

    print(f"[{mode}] loss={epoch_loss:.4f}, acc={epoch_metrics['acc']:.4f}, "
          f"f1={epoch_metrics['f1']:.4f}, auprc={epoch_metrics['auprc']:.4f}")
    return epoch_loss, epoch_metrics, y_true, y_pred, y_prob


# ---------------- 主程式 ----------------

def main():
    train_cfg = CONFIG["TRAIN"]
    model_cfg = CONFIG["MODEL"]
    set_seed(train_cfg["SEED"])

    device = torch.device(
        train_cfg["DEVICE"] if torch.cuda.is_available() else "cpu"
    )
    print(f"[Device] 使用裝置：{device}")

    dataset_name = CONFIG["DATASET_NAME"]
    ds_cfg = CONFIG["DATASETS"][dataset_name]
    lmdb_root = ds_cfg["LMDB_ROOT"]

    train_lmdb = os.path.join(lmdb_root, "train.lmdb")
    val_lmdb = os.path.join(lmdb_root, "val.lmdb")
    test_lmdb = os.path.join(lmdb_root, "test.lmdb")

    print(f"[Dataset] {dataset_name}")
    print(f"  train: {train_lmdb}")
    print(f"  val:   {val_lmdb}")
    print(f"  test:  {test_lmdb}")

    train_ds = SkeletonLmdbDataset(train_lmdb)
    val_ds = SkeletonLmdbDataset(val_lmdb)
    test_ds = SkeletonLmdbDataset(test_lmdb)

    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg["BATCH_SIZE"],
        shuffle=True,
        num_workers=train_cfg["NUM_WORKERS"],
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=train_cfg["BATCH_SIZE"],
        shuffle=False,
        num_workers=train_cfg["NUM_WORKERS"],
        pin_memory=True,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=train_cfg["BATCH_SIZE"],
        shuffle=False,
        num_workers=train_cfg["NUM_WORKERS"],
        pin_memory=True,
        drop_last=False,
    )

    # 建立 ST-GCN 模型
    model = STGCN(
        in_channels=model_cfg["IN_CHANNELS"],
        num_classes=model_cfg["NUM_CLASSES"],
        num_person=model_cfg["NUM_PERSON"],
    )
    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=train_cfg["LR"],
        weight_decay=train_cfg["WEIGHT_DECAY"],
    )

    # 建立 run 目錄
    run_root = CONFIG["RUN_ROOT"]
    os.makedirs(run_root, exist_ok=True)
    time_tag = time.strftime("%Y%m%d-%H%M%S")
    run_dir = os.path.join(run_root, f"{time_tag}_{dataset_name}")
    os.makedirs(run_dir, exist_ok=True)
    print(f"[RunDir] {run_dir}")

    with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(CONFIG, f, indent=2, ensure_ascii=False)

    num_epochs = train_cfg["NUM_EPOCHS"]
    print_freq = train_cfg["PRINT_FREQ"]
    patience = train_cfg["EARLY_STOP_PATIENCE"]

    best_val_f1 = -1.0
    best_epoch = -1
    epochs_no_improve = 0
    best_model_path = os.path.join(run_dir, "best_model.pt")

    # ===== 新增：歷史紀錄，用來畫曲線 =====
    history = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "train_f1": [],
        "val_f1": [],
        "val_auprc": [],
    }
    # ======================================

    for epoch in range(1, num_epochs + 1):
        print("=" * 80)
        print(f"[Epoch {epoch}/{num_epochs}]")

        t0 = time.time()
        train_loss, train_metrics = train_one_epoch(
            model, train_loader, criterion, optimizer, device, print_freq, epoch
        )
        val_loss, val_metrics, _, _, _ = eval_epoch(
            model, val_loader, criterion, device, mode="Val"
        )
        t1 = time.time()

        print(f"[Train] loss={train_loss:.4f}, acc={train_metrics['acc']:.4f}, "
              f"f1={train_metrics['f1']:.4f}")
        print(f"[Val]   loss={val_loss:.4f}, acc={val_metrics['acc']:.4f}, "
              f"f1={val_metrics['f1']:.4f}")
        print(f"[Time]  {(t1 - t0):.1f}s")

        # 紀錄歷史，用來畫曲線
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_metrics["acc"])
        history["val_acc"].append(val_metrics["acc"])
        history["train_f1"].append(train_metrics["f1"])
        history["val_f1"].append(val_metrics["f1"])
        history["val_auprc"].append(val_metrics.get("auprc", 0.0))

        # early stopping 依照 val F1
        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"[Checkpoint] 更新 best model -> {best_model_path}")
        else:
            epochs_no_improve += 1
            print(f"[EarlyStop] val F1 未提升，連續 {epochs_no_improve}/{patience} epoch")

        if epochs_no_improve >= patience:
            print("[EarlyStop] 觸發提前停止")
            break

    # 訓練結束後：畫出各種曲線 & 存 metrics.csv
    plot_train_val_curves(history, run_dir)
    save_history_csv(history, run_dir)

    # 使用最佳模型在 val / test 上評估並畫 PR / Confusion Matrix
    print("=" * 80)
    print(f"[Test] 使用 best_epoch={best_epoch}, best_val_f1={best_val_f1:.4f}")
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    # Train (best model)
    train_loss, train_metrics, _, _, _ = eval_epoch(
        model, train_loader, criterion, device, mode="Train-Final"
    )
    # Val (best model)
    val_loss, val_metrics, val_y_true, val_y_pred, val_y_prob = eval_epoch(
        model, val_loader, criterion, device, mode="Val-Final"
    )
    # Test (best model)
    test_loss, test_metrics, test_y_true, test_y_pred, test_y_prob = eval_epoch(
        model, test_loader, criterion, device, mode="Test"
    )

    class_names = ["NonViolence", "Violence"]

    # PR curves
    plot_pr_curve(
        val_y_true,
        val_y_prob,
        title="Precision-Recall Curve (Val)",
        save_path=os.path.join(run_dir, "pr_curve_val.png"),
    )
    plot_pr_curve(
        test_y_true,
        test_y_prob,
        title="Precision-Recall Curve (Test)",
        save_path=os.path.join(run_dir, "pr_curve_test.png"),
    )

    # Confusion matrices
    plot_confusion_matrix(
        val_y_true,
        val_y_pred,
        class_names,
        title="Confusion Matrix (Val)",
        save_path=os.path.join(run_dir, "confusion_matrix_val.png"),
    )
    plot_confusion_matrix(
        test_y_true,
        test_y_pred,
        class_names,
        title="Confusion Matrix (Test)",
        save_path=os.path.join(run_dir, "confusion_matrix_test.png"),
    )

    # 紀錄結果（保留原本結構，再多存一些有用資訊）
    summary = {
        "dataset": dataset_name,
        "best_epoch": best_epoch,
        "best_val_f1": best_val_f1,
        "train_loss_final": train_loss,
        "train_metrics_final": train_metrics,
        "val_loss_final": val_loss,
        "val_metrics_final": val_metrics,
        "test_loss": test_loss,
        "test_metrics": test_metrics,
    }
    summary_path = os.path.join(run_dir, "metrics_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[Result] metrics_summary.json 已寫入：{summary_path}")
    print(f"[Result] metrics.csv 已寫入：{os.path.join(run_dir, 'metrics.csv')}")
    print(f"[Result] 各種曲線與混淆矩陣已存入：{run_dir}")


if __name__ == "__main__":
    main()
