# stgcn_model.py
# -*- coding: utf-8 -*-

from __future__ import annotations
import math
from typing import Tuple, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_openpose25_adjacency() -> np.ndarray:
    """
    建立 OpenPose BODY_25 的鄰接矩陣 A (V,V)，並做 symmetric normalization。

    關節編號可參考 OpenPose 官方文件：
      0: Nose
      1: Neck
      2: RShoulder
      3: RElbow
      4: RWrist
      5: LShoulder
      6: LElbow
      7: LWrist
      8: MidHip
      9: RHip
      10: RKnee
      11: RAnkle
      12: LHip
      13: LKnee
      14: LAnkle
      15: REye
      16: LEye
      17: REar
      18: LEar
      19: LBigToe
      20: LSmallToe
      21: LHeel
      22: RBigToe
      23: RSmallToe
      24: RHeel
    """
    V = 25
    A = np.zeros((V, V), dtype=np.float32)

    # 身體主幹與四肢骨架（無向圖）
    edges = [
        (0, 1),
        (1, 2), (2, 3), (3, 4),           # 右手
        (1, 5), (5, 6), (6, 7),           # 左手
        (1, 8),                           # 脖子到臀部
        (8, 9), (9, 10), (10, 11),        # 右腿
        (8, 12), (12, 13), (13, 14),      # 左腿
        (0, 15), (15, 17),                # 右眼、右耳
        (0, 16), (16, 18),                # 左眼、左耳
        (14, 19), (19, 20), (14, 21),     # 左腳
        (11, 22), (22, 23), (11, 24),     # 右腳
    ]

    for i, j in edges:
        A[i, j] = 1.0
        A[j, i] = 1.0

    # 自迴圈（自己連自己）
    for i in range(V):
        A[i, i] = 1.0

    # symmetric normalization:  D^{-1/2} A D^{-1/2}
    D = A.sum(axis=1)  # (V,)
    D_inv_sqrt = np.power(D, -0.5, where=D > 0)
    D_inv_sqrt[D == 0] = 0.0
    A_norm = D_inv_sqrt[:, None] * A * D_inv_sqrt[None, :]

    return A_norm


class GraphConv(nn.Module):
    """
    簡單版 GCN：
      x: (N, C_in, T, V)
      A: (V, V)
    y = Conv2D( x * A )
    """

    def __init__(self, in_channels: int, out_channels: int, A: np.ndarray):
        super().__init__()
        self.register_buffer("A", torch.tensor(A, dtype=torch.float32))
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, C, T, V)
        # 先做圖乘法：X' = X * A
        # 使用 einsum: (N,C,T,V) x (V,V) -> (N,C,T,V)
        x = torch.einsum("nctv,vw->nctw", x, self.A)
        # 再做 1x1 Conv
        x = self.conv(x)  # (N, C_out, T, V)
        return x


class STGCNBlock(nn.Module):
    """
    一個 ST-GCN 基本 Block：GCN + TCN + 殘差
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        A: np.ndarray,
        stride: int = 1,
        residual: bool = True,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.gcn = GraphConv(in_channels, out_channels, A)

        self.tcn = nn.Sequential(
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=(9, 1),   # 時間維度卷積核 9
                stride=(stride, 1),
                padding=(4, 0),
            ),
            nn.BatchNorm2d(out_channels),
            nn.Dropout(dropout, inplace=True),
        )

        if not residual:
            self.residual_layer = lambda x: 0
        elif (in_channels == out_channels) and (stride == 1):
            self.residual_layer = lambda x: x
        else:
            self.residual_layer = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=(stride, 1),
                ),
                nn.BatchNorm2d(out_channels),
            )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, C_in, T, V)
        res = self.residual_layer(x)
        x = self.gcn(x)
        x = self.tcn(x)
        x = x + res
        x = self.relu(x)
        return x


class STGCN(nn.Module):
    """
    簡化版 ST-GCN：
      輸入：
        x: (N, C=3, T, V=25, M)   # M 個人
      流程：
        1. 合併人數：N' = N * M,  x -> (N*M, C, T, V)
        2. 多層 STGCNBlock
        3. Global Average Pool over T, V
        4. 對 M 做 max-pool（不同人取最大反應）
        5. 全連接 -> num_classes
    """

    def __init__(
        self,
        in_channels: int = 3,
        num_classes: int = 2,
        num_person: int = 2,
        graph_adjacency: np.ndarray | None = None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.num_person = num_person

        if graph_adjacency is None:
            A = get_openpose25_adjacency()
        else:
            A = graph_adjacency

        # 初始 BN：沿用 ST-GCN 的作法，把 (C,T,V) 視為一個長度 C*V 的特徵
        self.data_bn = nn.BatchNorm1d(in_channels * 25)

        self.block1 = STGCNBlock(in_channels, 64, A, residual=True)
        self.block2 = STGCNBlock(64, 64, A, residual=True)
        self.block3 = STGCNBlock(64, 64, A, residual=True)
        self.block4 = STGCNBlock(64, 128, A, stride=2, residual=True)
        self.block5 = STGCNBlock(128, 128, A, residual=True)
        self.block6 = STGCNBlock(128, 256, A, stride=2, residual=True)
        self.block7 = STGCNBlock(256, 256, A, residual=True)

        self.fc = nn.Linear(256, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (N, C, T, V, M)
        回傳：
          out: (N, num_classes)
        """
        N, C, T, V, M = x.shape

        # (N, C, T, V, M) -> (N, M, C, T, V) -> (N*M, C, T, V)
        x = x.permute(0, 4, 1, 2, 3).contiguous()
        x = x.view(N * M, C, T, V)

        # data_bn 需要把 (C, T, V) 攤平成一個向量
        x = x.view(N * M, C * V, T)
        x = self.data_bn(x)
        x = x.view(N * M, C, T, V)

        # 多層 ST-GCN block
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.block7(x)

        # Global Average Pool over T, V
        x = x.mean(dim=-1).mean(dim=-1)  # (N*M, 256)

        # 還原回 N, M，對不同人做 max-pool
        x = x.view(N, M, -1)  # (N, M, 256)
        x, _ = x.max(dim=1)   # (N, 256)

        out = self.fc(x)      # (N, num_classes)
        return out
