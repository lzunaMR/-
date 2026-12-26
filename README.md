# 多模態暴力行為偵測專題（孿生 I3D × ST-GCN × YOLO）

> 大專生研究計畫的封存版本（2025～2026 年初）。
> 這個 repo 保留當時的程式碼、訓練好的權重和實驗結果，**不再更新**。
> 後續研究移到新的 repo：
> 👉 **[Few-shot Cross-dataset Violence Detection via Prototype Metric Learning](https://github.com/lzunaMR/Few-shot-Cross-dataset-Violence-Detection-via-Prototype-Metric-Learning)**

---

## 目錄
1. [專題在做什麼](#1-專題在做什麼)
2. [當初的想法](#2-當初的想法)
3. [系統架構](#3-系統架構)
4. [資料夾結構](#4-資料夾結構)
5. [實驗結果](#5-實驗結果)
6. [檢討：哪裡做得不好、為什麼](#6-檢討哪裡做得不好為什麼)
7. [如何使用這個 repo](#7-如何使用這個-repo)
8. [已知缺漏](#8-已知缺漏)
9. [後續研究](#9-後續研究)
10. [參考資料](#10-參考資料)

---

## 1. 專題在做什麼

**一句話**：輸入一段監視器影片，自動判斷裡面有沒有暴力行為（打架、毆打等）。如果有，依嚴重程度發出「預警」或「報警」，並用 LINE 推播通知。

使用的公開資料集：

| 資料集 | 內容 | 本專題怎麼用 |
|---|---|---|
| **RLVS**（Real Life Violence Situations） | 2,000 段 YouTube 影片，暴力 / 非暴力各半 | 主要訓練與測試 |
| **RWF-2000** | 2,000 段 5 秒監視器片段 | 訓練與測試 |
| **UCF-Crime** | 13 種犯罪類別 + 正常影片 | 13 類全部歸為「暴力」，Normal 歸為「非暴力」（見第 6 節檢討） |

---

## 2. 當初的想法

（原始 README 的說明，保留如下）

> 我在專題上試著用孿生 + I3D 的組合方式來做。一開始是想著因為暴力行為動作很多，同一種動作要大量的資料集，而孿生結構可以利用少量資料集來達成良好訓練效果，I3D 則是可以抓取較細的細節，所以我想著將兩者結合，但是結果不太好，開源在這裡，看看有沒有新的想法或是修改方式可以產生。

整理成設計動機：

| 元件 | 白話在做什麼 | 為什麼選它 |
|---|---|---|
| **I3D 兩流（RGB + 光流）** | 把影片當成 3D 資料（長 × 寬 × 時間）做卷積。RGB 流看「畫面長什麼樣」，光流看「東西怎麼動」 | 暴力的關鍵是動作，光流能捕捉揮拳、推擠這種快速細節 |
| **孿生網路（Siamese）** | 兩個共用權重的分支，比較「兩段影片像不像」，而不是直接分類 | 暴力的動作種類多、資料少，希望用「比相似度」的方式少量資料也能學 |
| **ST-GCN（骨架圖卷積）** | 先用 OpenPose 抓出人的 25 個關節點，把骨架當成圖（關節 = 點、骨頭 = 邊），再在時間上做卷積 | 只看人的姿勢，不受背景、衣服、光線干擾；計算量也比影片小很多 |
| **YOLO 人數 / 武器偵測** | YOLOv8 數每一幀有幾個人；YOLO-World 用文字（gun、knife…）找武器 | 人群聚集、出現武器都是暴力的輔助線索 |
| **多分支加權融合 + 雙門檻** | 把各分支分數加權平均，超過 0.75 預警、超過 0.8 報警 | 單一模型容易誤判，多個線索互相補強 |

---

## 3. 系統架構

```mermaid
flowchart LR
    V[上傳影片] --> F[均勻抽幀<br/>utils_video.extract_frames_uniform]
    F --> RGB[RGB 影格]
    F --> FLOW[TV-L1 光流<br/>utils_video.compute_tvl1_flow]
    F --> OP[OpenPose BODY_25<br/>骨架關節點]
    F --> Y1[YOLOv8s<br/>每幀人數]
    F --> Y2[YOLO-World<br/>武器文字提示]

    RGB --> VIS{視覺分支<br/>二選一}
    FLOW --> VIS
    VIS -->|3dcnn| M1[兩流 R3D-18<br/>visual_3dcnn.py]
    VIS -->|siamese_i3d| M2[孿生 I3D + 正負原型<br/>visual_siamese_i3d.py]

    OP --> M3[ST-GCN<br/>stgcn_model.py]
    Y1 --> C[人群風險<br/>人數平均 / 最大 / 斜率]
    Y2 --> W[武器風險<br/>最高信心值]

    M1 --> FU[加權融合]
    M2 --> FU
    M3 --> FU
    C --> FU
    W --> FU
    FU --> T{門檻判斷}
    T -->|≥ 0.80| A[🚨 報警]
    T -->|≥ 0.75| B[⚠️ 預警]
    T -->|其他| N[正常]
    A --> L[LINE 推播<br/>line_notify.py]
    B --> L
```

**融合權重**（從 `backend/outputs/*/result.json` 實際輸出觀察到的）：
- 有視覺 + 人群 + 武器分支時：視覺 0.80、人群 0.133、武器 0.067。
- 某個分支沒有結果（例如 ST-GCN 沒跑）時，該分支會被拿掉，剩下的權重重新正規化，例如只有視覺分支時權重就是 1.0。

### 3.1 孿生 I3D（`孿生I3D/SiameseI3D.py`）

```
影片A ─┬─ I3D-RGB  (Charades 預訓練) ─┐
       └─ I3D-Flow (Charades 預訓練) ─┴─ concat(2048) → FC 256 → FC 128 → FC 192 → L2 正規化 → zA
影片B ─┬─ （同一組權重）                                                                      → zB
       └─
Loss = Contrastive Loss：同類 → 距離² 越小越好；異類 → max(0, margin − 距離)²
```

- **訓練**：隨機抽樣本對（同類比例 0.4）、margin = 1、Adam lr 8e-5、batch 6 對、Early Stopping 監看 val F1。
- **驗證**：在 0.05～0.9 之間掃 700 個距離門檻，選 F1 最高的那個。
- **測試**：左邊固定放一段隨機的暴力影片當 anchor，右邊放待測影片，用距離判斷是否同類。
- **系統推論時**（`visual_siamese_i3d.py`）：改成跟事先算好的「暴力原型 E_pos」和「非暴力原型 E_neg」比較，分數 = sigmoid(k × (cos(z, E_pos) − cos(z, E_neg)))。

### 3.2 ST-GCN（`ST-GCN相關程式碼/主程式碼/stgcn_model.py`）

- **輸入**：`(N, C=3, T, V=25, M)`。C = (x, y, 信心值)，V = OpenPose BODY_25 的 25 個關節，M = 最多幾個人（實驗設 2～10）。
- **結構**：data BN → 7 個 ST-GCN block（GCN + 9×1 時間卷積 + 殘差，通道 64→64→64→128→128→256→256）→ 對時間和關節平均池化 → 對多個人取 max → FC 二分類。
- **鄰接矩陣**：BODY_25 骨架加上自迴圈，再做 D^-1/2 A D^-1/2 正規化。

### 3.3 兩流 R3D-18（`備份可以跑得程式碼/violence_system/backend/visual_3dcnn.py`）

- RGB 和光流各用一個 Kinetics-400 預訓練的 R3D-18（光流分支的第一層改成 2 通道），兩個 embedding 平均後接線性分類器。
- 這是系統裡的另一個視覺模型，用來跟孿生 I3D 比較。

---

## 4. 資料夾結構

```
.
├── README.md                     ← 本檔
├── requirements.txt              ← 推測的相依套件
├── research/
│   └── 孿生I3D研究評估.md         ← 2026-12 的文獻回顧與檢討（強烈建議先讀）
│
├── 孿生I3D/                       ← 核心實驗：孿生兩流 I3D
│   ├── SiameseI3D.py             訓練 / 驗證 / 測試主程式
│   ├── pytorch_i3d.py            InceptionI3d 模型（piergiaj/pytorch-i3d）
│   └── flow_charades.pt          I3D 光流分支的 Charades 預訓練權重
│
├── ST-GCN相關程式碼/               ← 骨架分支
│   ├── 主程式碼/
│   │   ├── stgcn_model.py        ST-GCN 模型
│   │   ├── skeleton_lmdb_dataset.py  讀骨架 LMDB 的 Dataset
│   │   └── 未用到/               訓練腳本（舊版與 UCF 修正版）
│   ├── 資料前處理程式碼/
│   │   └── reorganize_ucf_frames_to_video_folders.py  把 UCF 影格依影片分資料夾
│   ├── rlvs/  rwf/  ucf/         各次訓練的權重、曲線圖、混淆矩陣、metrics
│
├── 備份可以跑得程式碼/violence_system/  ← 整合系統（後端部分）
│   ├── backend/
│   │   ├── visual_3dcnn.py       兩流 R3D-18 推論
│   │   ├── visual_siamese_i3d.py 孿生 I3D 原型推論
│   │   ├── utils_video.py        抽幀 + TV-L1 光流
│   │   ├── thresholds.py         讀取預警 / 報警門檻
│   │   ├── line_notify.py        LINE 推播（token 從環境變數讀取）
│   │   ├── uploads/              測試用影片（RLVS 片段）
│   │   └── outputs/              推論結果 result.json、OpenPose 關節 JSON
│   ├── your_models/
│   │   ├── UCF_violence_end2end_pipeline.py  影片 → RGB/光流 .npy → LMDB 的一條龍前處理
│   │   └── pytorch_i3d.py
│   ├── yolov8s.pt                人數偵測
│   └── yolov8m-worldv2.pt        武器偵測（開放詞彙）
│
└── ｙｏｌｏ相關/
    ├── 主程式碼/yolov8s.pt
    └── yolo實驗圖片/             YOLO 人物偵測的範例輸出
```

各資料夾裡都有自己的 `README.md`，寫了更細的說明。

---

## 5. 實驗結果

### 5.1 ST-GCN（骨架分支）——測試集

| 資料集 | Run | Acc | Precision | Recall | F1 | AUPRC | 測試樣本數 |
|---|---|---|---|---|---|---|---|
| RLVS | 第一次（最好） | **89.67%** | 87.90% | 92.00% | **89.90%** | 96.90% | 300 |
| RLVS | 第二次 | 90.00% | 92.25% | 87.33% | 89.73% | 96.60% | 300 |
| RWF-2000 | 最好那一次 | **77.13%** | 78.01% | 75.34% | **76.66%** | 85.32% | 293 |
| UCF-Crime | 20260103（最好） | 51.38% | 49.82% | 98.57% | 66.19% | — | 290 |
| UCF-Crime | 20260104-005346 | 49.66% | 48.95% | 100% | 65.73% | 46.19% | 290 |
| UCF-Crime | 20260104-011622 | 52.41% | 50.38% | 93.57% | 65.50% | 51.24% | 290 |

> UCF 最好那次的數字是從 `confusion_matrix_test.png` 算出來的（TN=11、FP=139、FN=2、TP=138）；其他都來自各 run 的 `metrics_summary.json`。

**解讀**
- **RLVS**：約 90%，表現正常。
- **RWF-2000**：77%，明顯落後文獻上的骨架方法（Structured Keypoint Pooling 93.4%、SPIL 89.3%）。監視器畫面小、人多又互相遮擋，OpenPose 常常抓不到骨架。
- **UCF-Crime**：**模型失效**。它幾乎把所有影片都判成暴力（Recall 接近 100%，但 Accuracy 只有約 50%，跟猜的一樣）。原因見第 6 節。

### 5.2 孿生 I3D 與 R3D-18
- 孿生 I3D 的訓練結果檔（`metrics.csv`、`metrics_summary.json`）**沒有保留在這次的備份裡**，只留下原始 README 的結論「結果不太好」。
- `backend/outputs/` 有幾筆系統實測結果，可以看到兩個視覺模型對 RLVS 測試影片的判斷：

| job | 視覺模型 | 視覺分數 | 武器分數 | 最終分數 | 判定 |
|---|---|---|---|---|---|
| 256d6738 | siamese_i3d | 1.000 | 0.815 | 0.868 | 🚨 ALARM |
| 48b98eb2 | siamese_i3d | 0.000 | — | 0.000 | NORMAL |
| 44ae5902 | 3dcnn | 0.979 | 0.895 | 0.863 | 🚨 ALARM |
| b94fc34e | 3dcnn | 0.027 | 0.814 | 0.090 | NORMAL |

> 注意：從這兩筆來看，孿生 I3D 的分數幾乎只有 0 或 1，很可能是 sigmoid 的 k 值太大、分數過於極端，不利於調門檻。另外**非暴力影片的武器分數也有 0.81**，表示 YOLO-World 的武器偵測誤報很多。

---

## 6. 檢討：哪裡做得不好、為什麼

詳細的文獻比較在 [`research/孿生I3D研究評估.md`](research/孿生I3D研究評估.md)，這裡只列重點。

### 6.1 孿生 I3D 為什麼效果不好
1. **題目設定讓孿生網路沒有發揮空間**：孿生網路的強項是「測試時遇到沒看過的類別，而且只有少量樣本」。但這裡訓練和測試都只有暴力 / 非暴力兩類，也用了整個訓練集，所以「比較像不像」就等於繞一圈做分類，反而更難訓練。JOSENet（2024）的實驗也顯示，共享權重的孿生版本比一般兩流版本還差。
2. **訓練配對幾乎不換**（`SiameseI3D.py:219`）：亂數種子裡沒有 epoch，所以每個樣本每個 epoch 都只會跟固定那幾個樣本配對。
3. **測試只跟一個隨機 anchor 比**（`SiameseI3D.py:221-226`）：如果抽到不典型的暴力影片，就會連帶判錯。測出來的是「配對正確率」，沒辦法跟論文的「影片分類正確率」比較。
4. **預訓練權重不合適**：用 Charades（室內日常動作）而不是 Kinetics；I3D 本身在 RWF-2000 也只有約 83%（CUE-Net 論文的比較表）。
5. **batch 只有 6 對**：對比學習幾乎看不到困難的負樣本。

### 6.2 ST-GCN 在 UCF-Crime 失效的原因
- `UCF_violence_end2end_pipeline.py` 把 **13 種犯罪全部當成「暴力」**，其中包含 Shoplifting（順手牽羊）、Stealing、Burglary、Arson、RoadAccidents 等**根本沒有暴力肢體動作**的類別。光看骨架不可能分辨順手牽羊和正常購物，所以模型只能學會「全部猜暴力」。
- UCF-Crime 本來是弱監督異常偵測的資料集（只有影片層級標籤、片段很長），不適合直接當作片段分類用。

### 6.3 系統層面
- 武器偵測（YOLO-World）誤報高，非暴力影片也有 0.81 的武器分數。
- 光流（TV-L1）計算很慢，不利於即時系統。
- 路徑都寫死在程式碼裡，換電腦就要逐一修改。

---

## 7. 如何使用這個 repo

> 這是封存的研究紀錄，**目前沒有辦法一鍵執行**（見第 8 節）。下面是各元件可以單獨重現的部分。

### 7.1 環境
```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
```
當時用的是 Python 3.12，以及支援 CUDA 的 PyTorch。

### 7.2 ST-GCN 推論（拿已訓練的權重）
```python
import torch
from stgcn_model import STGCN   # ST-GCN相關程式碼/主程式碼/

model = STGCN(in_channels=3, num_classes=2, num_person=10)
ckpt = torch.load("ST-GCN相關程式碼/rlvs/第一次(最好那一次)/last.pt",
                  map_location="cpu", weights_only=False)
# ckpt 的 key：epoch / model_state / optimizer_state / config
model.load_state_dict(ckpt["model_state"])
model.eval()
x = torch.randn(1, 3, 64, 25, 10)           # (N, C, T, V, M)；類別 1 = Violence
print(torch.softmax(model(x), dim=1))
```
> 已在 2026-12 確認 RLVS、RWF、UCF 三組權重都能用 repo 裡的 `stgcn_model.py` 完整載入（missing / unexpected keys 都是 0）。

### 7.3 資料前處理
- **RGB / 光流**：`備份可以跑得程式碼/violence_system/your_models/UCF_violence_end2end_pipeline.py`。改檔案開頭的 `INPUT_DIR` 等路徑後執行，產出 train/val/test 的 LMDB。
- **骨架**：用 OpenPose（BODY_25）對每段影片輸出關節 JSON（範例見 `backend/outputs/*/openpose_json/`），再轉成 `(C, T, V, M)` 存進 LMDB。⚠️ 轉 LMDB 的腳本沒有保留。
- OpenPose 本體（約 1.2 GB 的原始碼與編譯產物）沒有放進 repo，請到官方下載：https://github.com/CMU-Perceptual-Computing-Lab/openpose

### 7.4 LINE 推播
設定環境變數後就會啟用，**不要把 token 寫進程式碼**：
```powershell
$env:LINE_CHANNEL_ACCESS_TOKEN = "你的 token"
$env:LINE_USER_ID = "你的 user id"
```

---

## 8. 已知缺漏

下面這些檔案在當初的備份裡就不存在，所以整合系統和部分實驗無法直接重現：

| 缺少的檔案 | 影響 |
|---|---|
| `rlvs_end2end_pipeline.py` | `SiameseI3D.py` 依賴它的 `LmdbTwoStreamDataset`。可以參考同結構的 `UCF_violence_end2end_pipeline.py` 補回 |
| `rgb_charades.pt` | I3D RGB 分支的預訓練權重，可從 piergiaj/pytorch-i3d 取得 |
| `backend/config.py`、`backend/pipeline.py`、API 主程式、前端 | 整合系統的設定、融合邏輯與介面 |
| `your_models/SiameseI3D.py`、`stgcn_model.py`、`two_stream_fc_classifier.py` | 系統端引用的模型檔（可以用本 repo 其他資料夾的同名檔案替代） |
| 骨架轉 LMDB 的腳本、ST-GCN 實際使用的訓練腳本 | config 裡有 `DROPOUT`、`GRAD_CLIP_NORM`，比 `未用到/` 裡的版本新 |
| 孿生 I3D 的實驗輸出 | 沒有數字可以比較 |
| `3DCNN_*_best.pt`、`*_best_i3d_siamese.pth`、`prototypes.json` | 系統端的權重 |

---

## 9. 後續研究

根據 2026-12 的文獻回顧（[`research/孿生I3D研究評估.md`](research/孿生I3D研究評估.md)）：
- 「暴力 / 非暴力二分類」的公開 benchmark 已經接近飽和：RLVS 約 99.5%、Hockey / Movies 約 100%、RWF-2000 約 94%。
- 但**模型換一個資料集就崩**：例如用 RLVS 訓練、拿到 RWF-2000 測試，準確率只剩約 60%。
- 孿生網路真正擅長的「**少量樣本適應新場景**」，正好可以解決這個問題。

因此新研究的主題定為：

> **以原型度量學習進行跨資料集小樣本暴力偵測**
> *Few-shot Cross-dataset Violence Detection via Prototype Metric Learning*
> 👉 https://github.com/lzunaMR/Few-shot-Cross-dataset-Violence-Detection-via-Prototype-Metric-Learning

---

## 10. 參考資料

- Carreira & Zisserman, *Quo Vadis, Action Recognition? A New Model and the Kinetics Dataset* (I3D), CVPR 2017.
- Yan et al., *Spatial Temporal Graph Convolutional Networks for Skeleton-Based Action Recognition* (ST-GCN), AAAI 2018.
- Cao et al., *OpenPose: Realtime Multi-Person 2D Pose Estimation using Part Affinity Fields*, TPAMI 2019.
- Hadsell, Chopra & LeCun, *Dimensionality Reduction by Learning an Invariant Mapping* (Contrastive Loss), CVPR 2006.
- Cheng et al., *RWF-2000: An Open Large Scale Video Database for Violence Detection*, ICPR 2020. https://arxiv.org/abs/1911.05913
- Soliman et al., *Violence Recognition from Videos using Deep Learning Techniques* (RLVS), ICICIS 2019.
- Sultani et al., *Real-world Anomaly Detection in Surveillance Videos* (UCF-Crime), CVPR 2018.
- Ullah et al., *One-Shot Learning for Surveillance Anomaly Recognition Using Siamese 3D CNN*, IJCNN 2020.
- Nardelli & Comminiello, *JOSENet*, 2024. https://arxiv.org/abs/2405.02961
- I3D PyTorch 實作：https://github.com/piergiaj/pytorch-i3d
- Ultralytics YOLOv8 / YOLO-World：https://github.com/ultralytics/ultralytics

## License
程式碼僅供學術研究使用。各資料集與預訓練權重請遵守其原始授權條款。
