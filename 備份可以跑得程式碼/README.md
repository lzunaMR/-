# 整合系統（violence_system）——後端部分

## 白話版
這是把各個模型串起來的「暴力偵測系統」：上傳影片 → 多個模型各自打分數 → 加權合成一個總分 → 超過門檻就發 LINE 通知。

## 流程
1. `utils_video.extract_frames_uniform`：從影片均勻抽幀並 resize
2. `utils_video.compute_tvl1_flow`：計算 TV-L1 光流（需要 `opencv-contrib-python`）
3. 視覺分支（擇一）
   - `visual_3dcnn.py`：兩流 R3D-18（Kinetics-400 預訓練），RGB 和光流的 embedding 平均後接分類器
   - `visual_siamese_i3d.py`：孿生 I3D 的 embedding 和正負原型比 cosine 相似度，分數 = sigmoid(k·(s_pos − s_neg))
4. 輔助分支：YOLOv8s 人數變化（人群風險）、YOLO-World 武器文字提示（gun / pistol / rifle / knife / weapon）、ST-GCN 骨架
5. 加權融合（觀察到的權重：視覺 0.8、人群 0.133、武器 0.067；缺少的分支會被拿掉並重新正規化）
6. `thresholds.py`：讀 `thresholds.json`，預設 warn = 0.75、alarm = 0.80
7. `line_notify.py`：WARNING / ALARM 時推播到 LINE

## 資料夾
| 路徑 | 說明 |
|---|---|
| `violence_system/backend/` | 推論模組 |
| `backend/uploads/` | 測試影片（RLVS 片段，檔名中的 `V_` = 暴力、`NV_` = 非暴力） |
| `backend/outputs/<job_id>/result.json` | 每次推論的完整結果（各分支分數、權重、門檻、YOLO 細節） |
| `backend/outputs/<job_id>/openpose_json/` | OpenPose 每幀的關節點輸出 |
| `violence_system/your_models/UCF_violence_end2end_pipeline.py` | 影片 → RGB / 光流 `.npy` → LMDB 的一條龍前處理（自動切 70 / 15 / 15） |
| `yolov8s.pt`、`yolov8m-worldv2.pt` | YOLO 權重 |

## LINE 推播設定
```powershell
$env:LINE_CHANNEL_ACCESS_TOKEN = "..."
$env:LINE_USER_ID = "..."
```

## 無法直接執行的原因
備份裡缺少 `backend/config.py`、`backend/pipeline.py`、API 主程式、前端、系統用的權重（`3DCNN_*_best.pt`、`*_best_i3d_siamese.pth`）和 `prototypes.json`。詳見根目錄 README 的「已知缺漏」。
