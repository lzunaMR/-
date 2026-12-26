# YOLO 相關

## 白話版
YOLO 是物件偵測模型，可以在每一幀框出「人」在哪裡。專題用它來：
- **數人數**：統計每幀的人數、平均、最大值和變化斜率，人群突然聚集代表風險上升
- **找武器**：用 YOLO-World（可以直接輸入文字描述要找的東西）搜尋 gun、knife 等

## 檔案
| 路徑 | 說明 |
|---|---|
| `主程式碼/yolov8s.pt` | YOLOv8s COCO 預訓練權重（Ultralytics 官方） |
| `yolo實驗圖片/` | 在監視器畫面上偵測 person 的範例輸出 |

呼叫 YOLO 的程式碼原本在整合系統的 `backend/pipeline.py` 裡，但該檔案沒有保留。

## 觀察
- 擁擠街景裡人物框重疊嚴重，人數統計會不穩定
- YOLO-World 武器偵測誤報多：非暴力影片的武器分數也有 0.81（見 `../備份可以跑得程式碼/violence_system/backend/outputs/`）
