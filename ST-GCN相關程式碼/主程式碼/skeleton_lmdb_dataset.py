# skeleton_lmdb_dataset.py
# -*- coding: utf-8 -*-

import os
import pickle
from dataclasses import dataclass
from typing import Dict, List, Tuple

import lmdb
import numpy as np
import torch
from torch.utils.data import Dataset


# ========== LMDB env cache (加速、避免重複 open) ==========
_LMDB_ENV_CACHE: Dict[str, lmdb.Environment] = {}


def _get_lmdb_env(lmdb_path: str) -> lmdb.Environment:
    """
    同時支援兩種 LMDB 形式：
      1) 資料夾形式：xxx/train.lmdb/ (subdir=True)
      2) 單一檔案形式：xxx/train.lmdb (subdir=False)

    你的 UCF / RLVS / RWF 很常是「LMDB 檔案」形式，所以必須 subdir=False。
    """
    if lmdb_path not in _LMDB_ENV_CACHE:
        if not (os.path.isfile(lmdb_path) or os.path.isdir(lmdb_path)):
            raise FileNotFoundError(f"LMDB 路徑不存在: {lmdb_path}")

        is_dir = os.path.isdir(lmdb_path)

        _LMDB_ENV_CACHE[lmdb_path] = lmdb.open(
            lmdb_path,
            subdir=is_dir,          # ✅ 關鍵修正：檔案 -> False，資料夾 -> True
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
            max_readers=126,
        )
    return _LMDB_ENV_CACHE[lmdb_path]


@dataclass
class LmdbKey:
    key: bytes
    idx: int


class SkeletonLmdbDataset(Dataset):
    """
    讀取 build_skeleton_lmdb_* 產出的 LMDB：
        sample = {"data": np.ndarray(C,T,V,M), "label": int}

    重要：二分類時 CrossEntropyLoss 需要 label ∈ {0,1}。
    常見問題：某些資料集 label 用 {1,2}，會導致 CUDA assert (t >= 0 && t < n_classes)。
    本 Dataset 會在 init 時掃描 labels 並自動修正：
      - labels == {0,1} -> 不動
      - labels == {1,2} -> 自動減 1 轉成 {0,1}
      - 其他 -> raise（避免默默訓練錯）
    """

    def __init__(self, lmdb_path: str, num_classes: int = 2, auto_fix_label_12_to_01: bool = True):
        self.lmdb_path = lmdb_path
        self.num_classes = int(num_classes)
        self.auto_fix = bool(auto_fix_label_12_to_01)

        env = _get_lmdb_env(self.lmdb_path)
        with env.begin(write=False) as txn:
            keys = list(txn.cursor().iternext(keys=True, values=False))

        if not keys:
            raise RuntimeError(f"LMDB 裡沒有任何樣本: {lmdb_path}")

        self._keys: List[LmdbKey] = [LmdbKey(k, i) for i, k in enumerate(keys)]

        # label 修正策略：0 表示不動；-1 表示全體 label 減 1
        self._label_offset = 0

        labels = self._scan_all_labels()
        uniq = sorted(set(labels))

        if uniq == [0, 1]:
            self._label_offset = 0
        elif uniq == [1, 2] and self.auto_fix and self.num_classes == 2:
            self._label_offset = -1
            print("[SkeletonLmdbDataset] 偵測到 labels={1,2}，已自動轉為 {0,1}（label-1）。")
        else:
            raise ValueError(
                f"[SkeletonLmdbDataset] label 值不符合 num_classes={self.num_classes} 的範圍。\n"
                f"  uniq_labels={uniq}\n"
                f"  建議：檢查 build LMDB 時 label 的設計，或提供正確的 label mapping。\n"
            )

        print(f"[SkeletonLmdbDataset] {lmdb_path} -> 共 {len(self._keys)} 筆 | uniq_labels={uniq} | label_offset={self._label_offset}")

    def _scan_all_labels(self) -> List[int]:
        env = _get_lmdb_env(self.lmdb_path)
        out: List[int] = []
        with env.begin(write=False) as txn:
            for k in self._keys:
                raw = txn.get(k.key)
                sample = pickle.loads(raw)
                out.append(int(sample["label"]))
        return out

    def __len__(self) -> int:
        return len(self._keys)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        index = self._keys[idx]
        env = _get_lmdb_env(self.lmdb_path)
        with env.begin(write=False) as txn:
            raw = txn.get(index.key)

        sample = pickle.loads(raw)

        skeleton: np.ndarray = sample["data"]   # (C, T, V, M)
        label_id: int = int(sample["label"]) + self._label_offset

        if label_id < 0 or label_id >= self.num_classes:
            raise ValueError(
                f"[SkeletonLmdbDataset] 取到非法 label={label_id}（原始={sample['label']} offset={self._label_offset}）"
            )

        x = torch.from_numpy(skeleton).float()
        y = torch.tensor(label_id, dtype=torch.long)
        return x, y
