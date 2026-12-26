# 孿生 I3D（Siamese Two-Stream I3D）

## 白話版
把兩段影片分別丟進同一個 I3D 模型（RGB + 光流兩流），各得到一個 192 維的向量，再看兩個向量的距離：
距離近 = 同一類（都是暴力或都不是），距離遠 = 不同類。

## 檔案
| 檔案 | 說明 |
|---|---|
| `SiameseI3D.py` | 訓練 / 驗證 / 測試主程式。所有設定都在檔案開頭的 `CONFIG` |
| `pytorch_i3d.py` | InceptionI3d 模型，來源：[piergiaj/pytorch-i3d](https://github.com/piergiaj/pytorch-i3d) |
| `flow_charades.pt` | 光流分支的 Charades 預訓練權重（RGB 版 `rgb_charades.pt` 未保留） |

## 模型
- 兩個 InceptionI3d（in_channels 3 / 2），拿掉分類頭後，對時間與空間做平均池化，各得到 1024 維
- concat 成 2048 維 → FC 256 → FC 128 → FC 192（ReLU + LayerNorm + Dropout 0.65）→ L2 正規化
- Loss：Contrastive Loss（margin = 1）

## 訓練 / 評估流程
1. `SiamesePairsFromLmdb` 隨機配對，同類比例 `POS_NEG_RATIO = 0.4`
2. 每個 epoch 在驗證集上掃 700 個距離門檻，選 F1 最高的
3. 以 val F1 做 Early Stopping（patience 20）
4. 測試：左邊固定一段隨機暴力影片當 anchor，用驗證集選出的門檻判斷
5. 輸出：`metrics.csv`、loss / acc / F1 / AUPRC 曲線、混淆矩陣、PR 曲線、`metrics_summary.json`

## 執行前需要
- `rlvs_end2end_pipeline.py`（提供 `LmdbTwoStreamDataset`、`LmdbReader`）——**未保留**，可以參考 `../備份可以跑得程式碼/violence_system/your_models/UCF_violence_end2end_pipeline.py` 補回
- RGB / Flow 的 LMDB（`train.lmdb`、`val.lmdb`、`test.lmdb`）
- 修改 `CONFIG` 裡的路徑

## 已知問題（詳見 ../research/孿生I3D研究評估.md）
- 第 219 行：配對的亂數種子沒有包含 epoch，所以每個 epoch 的配對幾乎都一樣
- 第 221～226 行：測試時只跟一個隨機 anchor 比，雜訊大，而且無法跟論文的影片分類正確率比較
- 預訓練用 Charades，不是 Kinetics；batch 只有 6 對
- 訓練用了完整資料集，所以「少量資料也能學」這個動機從沒被驗證
