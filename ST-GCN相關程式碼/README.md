# ST-GCN 骨架分支

## 白話版
先用 OpenPose 找出畫面中每個人的 25 個關節點（鼻子、肩膀、手肘……），把一個人的骨架當成一張「圖」：關節是點、骨頭是邊。
ST-GCN 同時在「空間」（關節之間）和「時間」（前後幀）上做卷積，判斷這段動作是不是暴力。
好處是只看姿勢，不會被背景、衣服、光線影響。

## 檔案
| 路徑 | 說明 |
|---|---|
| `主程式碼/stgcn_model.py` | ST-GCN 模型（OpenPose BODY_25 鄰接矩陣、7 個 block、多人 max-pool） |
| `主程式碼/skeleton_lmdb_dataset.py` | 讀骨架 LMDB：每筆是 `{"data": (C,T,V,M), "label": int}`，會自動把 {1,2} 標籤修正成 {0,1} |
| `主程式碼/未用到/train_stgcn_violence.py` | 早期的訓練腳本 |
| `主程式碼/未用到/train_stgcn_violence_ucf_fix.py` | UCF 修正版：加權取樣、val 掃門檻、train / val 最佳紀錄、完整圖表 |
| `資料前處理程式碼/reorganize_ucf_frames_to_video_folders.py` | 把 UCF-Crime 散落的影格依影片 ID 搬進各自的資料夾 |
| `rlvs/`、`rwf/`、`ucf/` | 每次訓練的輸出（權重、曲線、混淆矩陣、`config.json`、`metrics_summary.json`、`history.json`） |

> 資料夾名稱裡有「最好」的就是該資料集最好的一次 run。

## 權重格式
```python
ckpt = torch.load(path, map_location="cpu", weights_only=False)
ckpt.keys()  # epoch, model_state, optimizer_state, config (, best_val_f1)
model.load_state_dict(ckpt["model_state"])   # 類別 1 = Violence
```

## 測試集結果
| 資料集 | Acc | F1 | AUPRC |
|---|---|---|---|
| RLVS | 89.67% | 89.90% | 96.90% |
| RWF-2000 | 77.13% | 76.66% | 85.32% |
| UCF-Crime | ~51% | ~66% | ~0.5（幾乎全猜暴力，等於失效） |

UCF 失效的主要原因：前處理把 Shoplifting、Stealing、Burglary 等**非肢體暴力**的犯罪也標成「暴力」，光看骨架沒辦法區分。

## 注意
- `config.json` 裡的 `DROPOUT`、`GRAD_CLIP_NORM` 表示實際用的訓練腳本比 `未用到/` 裡的新，但那一版沒有保留。
- 把骨架 JSON 轉成 LMDB 的腳本沒有保留。
