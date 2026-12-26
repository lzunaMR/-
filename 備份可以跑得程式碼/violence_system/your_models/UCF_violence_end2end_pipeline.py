#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ucfcrime_end2end_pipeline.py

目的：
  一條龍處理「影片 or 影格資料夾」型態的暴力偵測資料集（如 UCF-Crime-CLS 常見的 frames 結構），
  自動切 train/val/test、抽取 RGB/Flow（TV-L1 備援 Farnebäck）、存 .npy、寫單層 LMDB，
  並提供與你現有訓練程式相容的 Two-Stream Dataset。

支援的資料結構（自動偵測 1~3 層）：
(A) root/train/(val)/test/ 類別/ 影片檔 或 影格資料夾
(B) root/ 類別/ 影片檔 或 影格資料夾（無 split 時按比例切）
(C) 「每部影片一個資料夾、內含多張影格」or「類別夾裡直接放影格（少見，不建議）」皆可處理

安裝相依：
  pip install opencv-contrib-python lmdb numpy tqdm torch
"""
import os, cv2, lmdb, pickle, random, argparse, math
import numpy as np
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
from os import cpu_count
import re
try:
    import torch
except Exception:
    torch = None

# ========= 你要改的路徑與參數（把 INPUT_DIR 指到 UCF-Crime 最外層） =========
INPUT_DIR    = r"C:\Users\User\Desktop\UCF Crime Dataset"       # 例如：含 train/test 或 類別資料夾的最外層
OUT_RGB_DIR  = r"C:\Users\User\Desktop\UCF_split_RGB"
OUT_FLOW_DIR = r"C:\Users\User\Desktop\UCF_split_flow"
LMDB_RGB_DIR = r"C:\Users\User\Desktop\UCF_RGB_lmdb"
LMDB_FLOW_DIR= r"C:\Users\User\Desktop\UCF_flow_lmdb"

# ======== 參數 ========
TRAIN_RATIO = 0.7
VAL_RATIO   = 0.15
SEED        = 42
NUM_FRAMES  = 64                 # 輸出序列長度 (T)
SIZE_W, SIZE_H = 224, 224
WORKERS     = cpu_count() or 4

# 快速模式：先抽樣再算光流；光流後端預設 Farnebäck（更快）
FAST_SAMPLING = True
FLOW_BACKEND  = "farneback"      # 'farneback' 或 'tvl1'

# 影格資料夾最少影格門檻（太少就跳過）
MIN_SEQ_FRAMES = 16

# 資料正規化／增強（預設關閉）
IMGNET_MEAN = (0.485, 0.456, 0.406)
IMGNET_STD  = (0.229, 0.224, 0.225)
FLOW_CLIP   = 12.0
HFLIP_P     = 0.5
BRIGHT_DELTA= 0.3
CONTRAST_DELTA = 0.3
TEMP_JITTER = 10

VIDEO_EXTS = ('.mp4', '.avi', '.mov', '.mkv', '.webm', '.mpeg', '.mpg', '.m4v')
IMAGE_EXTS = ('.jpg', '.jpeg', '.png', '.bmp')
def _group_frames_by_video(dirpath):
    """
    將同一資料夾內的影格依『檔名前綴』分組：
      prefix = 檔名去掉最後一個底線 '_' 之後的數字/索引與副檔名
      例如：Normal_Videos_003_x264_2670.jpg → prefix = Normal_Videos_003_x264
    回傳：[(group_name, [abs_img_paths...]), ...]
    只回傳「影格數 ≥ MIN_SEQ_FRAMES」的群組。
    """
    try:
        files = [f for f in os.listdir(dirpath) if f.lower().endswith(IMAGE_EXTS)]
    except Exception:
        return []

    buckets = {}
    for f in files:
        stem = os.path.splitext(f)[0]
        if '_' in stem:
            prefix = stem.rsplit('_', 1)[0]
        else:
            prefix = stem  # 沒底線就直接用整個檔名（極少見）
        buckets.setdefault(prefix, []).append(os.path.join(dirpath, f))

    # 各群組內依數字/字典序排序
    def _sort_key(p):
        s = os.path.splitext(os.path.basename(p))[0]
        digits = ''.join([c for c in s if c.isdigit()])
        return (int(digits) if digits.isdigit() else 1 << 30, s)

    results = []
    for prefix, lst in buckets.items():
        if len(lst) >= MIN_SEQ_FRAMES:
            lst.sort(key=_sort_key)
            results.append((prefix, lst))
    return results
# UCF-Crime：13 類都歸「Violence」，NormalVideos 歸「NonViolence」
POS_KEYS = {
    'violence','violent','fight','fighting',
    'abuse','assault','arson','burglary','explosion',
    'roadaccidents','robbery','shooting','stealing',
    'shoplifting','vandalism'
}
NEG_KEYS = {
    'nonviolence','non-violence','non_violence',
    'normal','normalvideos','normalvideo',
    'nv','0','benign','non'
}
# === Add: exportable augmentation summary for logging ===
def get_augment_config():
    """
    Return a lightweight, serializable dict describing data augmentation
    and clip sampling settings used by this pipeline. Missing names are ignored.
    """
    g = globals().get

    def maybe(name, default=None):
        return g(name, default)

    def pick(d):
        # remove None/empty recursively
        if isinstance(d, dict):
            return {k: pick(v) for k, v in d.items() if v not in (None, {}, [], ())}
        return d

    aug = {
        "SPATIAL": {
            "HFLIP_P":          maybe("HFLIP_P"),
            "VFLIP_P":          maybe("VFLIP_P"),
            "RANDOM_RESIZE_CROP": {
                "scale":        maybe("RESIZE_CROP_SCALE"),
                "ratio":        maybe("RESIZE_CROP_RATIO"),
            },
            "RANDOM_ROT_DEG":   maybe("ROT_DEG"),
            "COLORJITTER": {
                "brightness":   maybe("BRIGHT_DELTA"),
                "contrast":     maybe("CONTRAST_DELTA"),
                "saturation":   maybe("SAT_DELTA"),
                "hue":          maybe("HUE_DELTA"),
            },
            "GAUSSIAN_BLUR_P":  maybe("BLUR_P"),
            "RANDOM_ERASE_P":   maybe("RANDOM_ERASE_P"),
            "CUTOUT": {
                "p":            maybe("CUTOUT_P"),
                "hole":         maybe("CUTOUT_HOLE"),
            },
            "NORMALIZE": {
                "mean":         maybe("MEAN"),
                "std":          maybe("STD"),
            },
            "RESIZE_TO":         maybe("RESIZE_TO"),  # e.g. (H, W)
            "CENTER_CROP":       maybe("CENTER_CROP"),# e.g. (H, W)
        },
        "TEMPORAL": {
            "FRAME_LEN":        maybe("FRAMES_PER_CLIP"),
            "FRAME_STRIDE":     maybe("FRAME_STRIDE"),
            "TEMPORAL_JITTER":  maybe("TEMP_JITTER"),
            "REVERSE_P":        maybe("REVERSE_P"),
            "DROP_FRAMES_P":    maybe("DROP_FRAMES_P"),
            "MAX_DROP_FRAMES":  maybe("MAX_DROP_FRAMES"),
            "CLIP_SAMPLER":     maybe("CLIP_SAMPLER"),  # e.g. "random" / "uniform"
        },
        "FLOW_TVL1": {
            "TAU":              maybe("TVL1_TAU"),
            "LAMBDA":           maybe("TVL1_LAMBDA"),
            "THETA":            maybe("TVL1_THETA"),
            "EPS":              maybe("TVL1_EPS"),
            "OUTSIDE_BND":      maybe("TVL1_OUTSIDE_BND"),
            "SCALE_STEP":       maybe("TVL1_SCALE_STEP"),
            "WARPINGS":         maybe("TVL1_WARPINGS"),
            "GAMMA":            maybe("TVL1_GAMMA"),
        },
        "DATASET_PATHS": {
            "RGB_ROOT":         maybe("RGB_ROOT"),
            "FLOW_ROOT":        maybe("FLOW_ROOT"),
            "LMDB_RGB":         maybe("LMDB_RGB"),
            "LMDB_FLOW":        maybe("LMDB_FLOW"),
        }
    }
    return pick(aug)

# ======== 小工具 ========
def ensure_dir(p): os.makedirs(p, exist_ok=True)
def is_video_file(p): return os.path.isfile(p) and p.lower().endswith(VIDEO_EXTS)
def is_image_file(p): return os.path.isfile(p) and p.lower().endswith(IMAGE_EXTS)
def list_subdirs(path):
    try: return [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d))]
    except Exception: return []

def _guess_class_from_dirname(dirname: str):
    s = dirname.strip().lower()
    if s in POS_KEYS or s.startswith('violence') or s.startswith('fight'):
        return 'Violence'
    if s in NEG_KEYS or s.startswith('non') or s.startswith('normal'):
        return 'NonViolence'
    return None

def _iter_image_paths_sorted(dirpath):
    try:
        files = [f for f in os.listdir(dirpath) if f.lower().endswith(IMAGE_EXTS)]
    except Exception:
        return []
    if not files: return []
    # 優先用檔名中的數字排序，沒有數字再用字典序
    def _key(s):
        base = os.path.splitext(s)[0]
        digits = ''.join([c for c in base if c.isdigit()])
        return (int(digits) if digits.isdigit() else 1 << 30, s)
    files.sort(key=_key)
    return [os.path.join(dirpath, f) for f in files]

def _folder_has_images(dirpath):
    return any(name.lower().endswith(IMAGE_EXTS) for name in os.listdir(dirpath)) if os.path.isdir(dirpath) else False

def _collect_pairs_under_class_dir(class_dir, class_name=None):
    """
    遞迴蒐集「影片檔」或「影格序列」作為一筆樣本：
      A) 類別底下任何層級只要有影片檔 → 視為一筆
      B) 類別底下任何層級若資料夾『直接含影格』：
         - 若影格屬於多支影片（同層、不同前綴）→ 依前綴分成多筆（虛擬序列）
         - 若影格屬於同一支影片 → 以該資料夾本身作為一筆
    回傳：
      - 影片檔： (abs_video_path, label)
      - 單一影片影格資料夾： (abs_folder_path, label)
      - 同層多影片影格（虛擬）： (("IMGSEQ", [img_paths...], group_name), label)
    """
    pairs = []

    for d, _, files in os.walk(class_dir):
        # 影片檔
        for f in files:
            if f.lower().endswith(VIDEO_EXTS):
                pairs.append((os.path.join(d, f), class_name or os.path.basename(class_dir)))

        # 直接含影格
        img_files = [f for f in files if f.lower().endswith(IMAGE_EXTS)]
        if len(img_files) >= MIN_SEQ_FRAMES:
            abs_imgs = [os.path.join(d, f) for f in img_files]
            # 嘗試依「前綴」分組；若只得到 1 組，視為單一影片資料夾
            groups = _group_frames_by_video(d)
            if len(groups) <= 1:
                pairs.append((d, class_name or os.path.basename(class_dir)))
            else:
                for group_name, img_list in groups:
                    pairs.append((("IMGSEQ", img_list, os.path.basename(group_name)),
                                  class_name or os.path.basename(class_dir)))
    return pairs


def _collect_class_dirs_any_depth(root, max_depth=3):
    results = []
    queue = [(root, 0)]
    seen = set()
    while queue:
        cur, depth = queue.pop(0)
        if cur in seen: continue
        seen.add(cur)
        if depth > max_depth: continue
        try:
            entries = os.listdir(cur)
        except Exception:
            continue
        cname_guess = _guess_class_from_dirname(os.path.basename(cur))
        if cname_guess is not None:
            results.extend(_collect_pairs_under_class_dir(cur, cname_guess))
            continue
        for entry in entries:
            p = os.path.join(cur, entry)
            if os.path.isdir(p): queue.append((p, depth+1))
    return results

def has_any_split(root):
    subs = set([s.lower() for s in list_subdirs(root)])
    return any(s in subs for s in ('train','val','test'))

def detect_splits(root):
    rng = random.Random(SEED)
    result = {'train': [], 'val': [], 'test': []}
    if has_any_split(root):
        for split in ['train','val','test']:
            sd = os.path.join(root, split)
            if os.path.isdir(sd):
                result[split].extend(_collect_class_dirs_any_depth(sd, max_depth=3))
        if len(result['val']) == 0 and len(result['train']) > 0:
            rng.shuffle(result['train'])
            n = len(result['train']); n_val = max(1, int(n*VAL_RATIO))
            result['val'] = result['train'][:n_val]; result['train'] = result['train'][n_val:]
        return result
    # 沒有 split：從整包切
    items = _collect_class_dirs_any_depth(root, max_depth=3)
    rng.shuffle(items)
    n = len(items); nt = int(n*TRAIN_RATIO); nv = int(n*(TRAIN_RATIO+VAL_RATIO))
    result['train'] = items[:nt]; result['val'] = items[nt:nv]; result['test'] = items[nv:]
    return result

# ======== 光流後端 ========
def init_tvl1():
    try:
        return cv2.optflow.DualTVL1OpticalFlow_create()
    except Exception:
        try:
            return cv2.DualTVL1OpticalFlow_create()
        except Exception:
            return None

def calc_flow_pair(prev_gray, gray, backend='farneback', tvl1_obj=None):
    if backend == 'tvl1':
        if tvl1_obj is None: tvl1_obj = init_tvl1()
        if tvl1_obj is not None:
            return tvl1_obj.calc(prev_gray, gray, None)
    # farneback
    return cv2.calcOpticalFlowFarneback(prev_gray, gray,
                                        None, 0.5, 3, 15, 3, 5, 1.2, 0)

# ======== 讀取序列（影片 or 影格）並「抽樣後」計算光流 ========
def _read_len_video(video_path):
    cap = cv2.VideoCapture(video_path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    return max(n, 0)

def _read_frame_at(video_path, idx):
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None: return None
    return cv2.resize(frame, (SIZE_W, SIZE_H))

def _read_sequence_sampled(seq_path, t_plus_1):
    """
    回傳 (frames[T+1], grays[T+1])：已抽樣好的 T+1 幀
    支援三種輸入：
      1) 影格資料夾路徑
      2) 影片檔路徑
      3) 虛擬序列：("IMGSEQ", [abs_img_paths...], group_name)
    """
    # 3) 虛擬序列（同層多影片影格的其中一組）
    if isinstance(seq_path, tuple) and len(seq_path) >= 2 and seq_path[0] == "IMGSEQ":
        img_paths = seq_path[1]
        if len(img_paths) < max(t_plus_1, MIN_SEQ_FRAMES):
            return None, None
        idxs = np.linspace(0, len(img_paths)-1, t_plus_1, dtype=int)
        frames = []
        for i in idxs:
            img = cv2.imread(img_paths[i], cv2.IMREAD_COLOR)
            if img is None: return None, None
            frames.append(cv2.resize(img, (SIZE_W, SIZE_H)))
        grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
        return frames, grays

    # 1) 影格資料夾
    if os.path.isdir(seq_path):
        imgs = _iter_image_paths_sorted(seq_path)
        if len(imgs) < max(t_plus_1, MIN_SEQ_FRAMES): return None, None
        idxs = np.linspace(0, len(imgs)-1, t_plus_1, dtype=int)
        frames = []
        for i in idxs:
            img = cv2.imread(imgs[i], cv2.IMREAD_COLOR)
            if img is None: return None, None
            frames.append(cv2.resize(img, (SIZE_W, SIZE_H)))
        grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
        return frames, grays

    # 2) 影片檔
    if is_video_file(seq_path):
        n = _read_len_video(seq_path)
        if n < t_plus_1: return None, None
        idxs = np.linspace(0, n-1, t_plus_1, dtype=int)
        frames = []
        for i in idxs:
            f = _read_frame_at(seq_path, i)
            if f is None: return None, None
            frames.append(f)
        grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
        return frames, grays

    return None, None


def process_sequence_to_npy(task):
    """
    task: (seq_path, label, split)
    快速版：抽樣 T+1 幀 → 計算相鄰 T 組光流 → 存 .npy
    seq_path 可能是：
      - 影格資料夾路徑
      - 影片檔路徑
      - ("IMGSEQ", [img_paths...], group_name)
    """
    seq_path, label, split = task
    t_plus_1 = NUM_FRAMES + 1
    frames, grays = _read_sequence_sampled(seq_path, t_plus_1)
    if frames is None: 
        return None

    # 光流（相鄰抽樣幀）
    flows = []
    tvl1_obj = init_tvl1() if FLOW_BACKEND == 'tvl1' else None
    for i in range(1, len(grays)):
        flow = calc_flow_pair(grays[i-1], grays[i], backend=FLOW_BACKEND, tvl1_obj=tvl1_obj)
        flows.append(cv2.resize(flow, (SIZE_W, SIZE_H)))

    rgb_arr  = np.stack(frames[1:])                       # [T,H,W,3]
    flow_arr = np.stack(flows).astype(np.float32)         # [T,H,W,2]

    # 輸出檔名：資料夾名或影片名；虛擬序列就用 group_name
    if isinstance(seq_path, tuple) and seq_path[0] == "IMGSEQ":
        base = seq_path[2]  # group_name（例如 Normal_Videos_003_x264）
    else:
        base = os.path.basename(str(seq_path).rstrip("\\/"))

    rgb_out  = os.path.join(OUT_RGB_DIR,  split, label, base + ".npy")
    flow_out = os.path.join(OUT_FLOW_DIR, split, label, base + ".npy")
    ensure_dir(os.path.dirname(rgb_out)); ensure_dir(os.path.dirname(flow_out))
    np.save(rgb_out,  rgb_arr)
    np.save(flow_out, flow_arr)
    return (rgb_out, label), (flow_out, label)


# ======== LMDB 單層序列化 ========
def estimate_map_size(npy_paths):
    total = 0
    for p in npy_paths:
        if p and os.path.exists(p): total += os.path.getsize(p)
    return max(int(total * 1.5), 1 << 30)

def dumps_single_pickle(arr, label_name, label_id, mode):
    payload = {
        "data":  arr.tobytes(),
        "shape": arr.shape,
        "dtype": str(arr.dtype),
        "label_id": int(label_id),
        "label_name": str(label_name),
        "mode": str(mode),
    }
    return pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)

def normalize_label_name(lbl):
    s = str(lbl).strip().lower()
    if s.startswith("non") or s in NEG_KEYS: return "NonViolence", 0
    if s in POS_KEYS or s.startswith("violence") or s.startswith("fight"): return "Violence", 1
    # 萬一有其他名字，維持名稱並給穩定 id（若你只做二分類，建議避免）
    stable_id = 2 + (abs(hash(s)) % 10000)
    return lbl, stable_id

def write_lmdb_single(entries, lmdb_path, mode):
    ensure_dir(os.path.dirname(lmdb_path))
    init_size = estimate_map_size([p for p,_ in entries])
    env = lmdb.open(lmdb_path, map_size=init_size,
                    subdir=not lmdb_path.endswith(".lmdb") or os.path.isdir(lmdb_path))
    idx = 0
    with env.begin(write=True) as txn:
        for npy_path, lbl in tqdm(entries, desc=f"Writing {lmdb_path}"):
            if not os.path.exists(npy_path): continue
            arr = np.load(npy_path, allow_pickle=False)
            label_name, label_id = normalize_label_name(lbl)
            key = f"{idx:08d}".encode("ascii")
            val = dumps_single_pickle(arr, label_name, label_id, mode)
            txn.put(key, val, overwrite=True); idx += 1
    env.sync(); env.close()

# ======== Dataset（與你訓練程式相容） ========
def random_hflip(rgb, flow):
    # 你的 HFLIP_P 判斷維持原樣
    if HFLIP_P is None or HFLIP_P <= 0.0:
        return rgb, flow
    import random, numpy as np
    if random.random() < HFLIP_P:
        # ★★ 關鍵：翻轉後立刻轉成 contiguous，避免 negative stride ★★
        # 原本：rgb = rgb[:, :, ::-1, :]
        #      flow = flow[:, :, ::-1, :]
        rgb  = np.ascontiguousarray(rgb[:, :, ::-1, :])
        flow = np.ascontiguousarray(flow[:, :, ::-1, :])
        # 光流水平翻轉要把 u 分量取負號
        flow[..., 0] = -flow[..., 0]
    return rgb, flow


def jitter_brightness_contrast(rgb):
    if (BRIGHT_DELTA is None or BRIGHT_DELTA <= 0.0) and (CONTRAST_DELTA is None or CONTRAST_DELTA <= 0.0):
        return rgb
    import random as _r
    if CONTRAST_DELTA and CONTRAST_DELTA > 0:
        c = 1.0 + _r.uniform(-CONTRAST_DELTA, CONTRAST_DELTA)
        rgb = np.clip((rgb - 0.5) * c + 0.5, 0, 1)
    if BRIGHT_DELTA and BRIGHT_DELTA > 0:
        b = 1.0 + _r.uniform(-BRIGHT_DELTA, BRIGHT_DELTA)
        rgb = np.clip(rgb * b, 0, 1)
    return rgb

def temporal_jitter(rgb, flow):
    if TEMP_JITTER is None or TEMP_JITTER <= 0: return rgb, flow
    import random as _r
    shift = _r.randint(-TEMP_JITTER, TEMP_JITTER)
    if shift == 0: return rgb, flow
    return np.roll(rgb, shift=shift, axis=0), np.roll(flow, shift=shift, axis=0)

def normalize_rgb_bgr_in(rgb_bgr_uint8):
    rgb = rgb_bgr_uint8[..., ::-1].astype(np.float32) / 255.0
    rgb = jitter_brightness_contrast(rgb)
    mean = np.array(IMGNET_MEAN, dtype=np.float32).reshape(1,1,1,3)
    std  = np.array(IMGNET_STD,  dtype=np.float32).reshape(1,1,1,3)
    return (rgb - mean) / std

def normalize_flow_arr(flow_f32):
    flow = np.clip(flow_f32, -FLOW_CLIP, FLOW_CLIP) / FLOW_CLIP
    return flow.astype(np.float32)

class LmdbReader:
    def __init__(self, lmdb_path):
        self.env = lmdb.open(lmdb_path, readonly=True, lock=False, readahead=False,
                             meminit=False, subdir=os.path.isdir(lmdb_path))
        with self.env.begin() as txn:
            self.length = txn.stat()["entries"]
    def __len__(self): return self.length
    def get(self, idx):
        key = f"{idx:08d}".encode("ascii")
        with self.env.begin() as txn:
            v = txn.get(key)
        if v is None: raise IndexError(f"Key {key!r} not found")
        obj = pickle.loads(v)
        if all(k in obj for k in ("data","shape","dtype")):
            arr = np.frombuffer(obj["data"], dtype=np.dtype(obj["dtype"])).reshape(obj["shape"])
            return arr, obj.get("label_id", None), obj.get("label_name", None), obj.get("mode", None)
        else:
            arr = pickle.loads(obj["data"])
            label_name = obj.get("label", None)
            _, lid = normalize_label_name(label_name)
            return arr, lid, label_name, obj.get("mode", None)
    def close(self): self.env.close()

class LmdbTwoStreamDataset:
    def __init__(self, rgb_lmdb, flow_lmdb, to_torch=True):
        if torch is None and to_torch:
            raise RuntimeError("需要安裝 torch 才能回傳 Tensor")
        self.rgb  = LmdbReader(rgb_lmdb)
        self.flow = LmdbReader(flow_lmdb)
        if len(self.rgb) != len(self.flow):
            print(f"[警告] RGB({len(self.rgb)}) 與 FLOW({len(self.flow)}) 筆數不同，將取最小值對齊")
        self.length  = min(len(self.rgb), len(self.flow))
        self.to_torch = to_torch
    def __len__(self): return self.length
    def __getitem__(self, idx):
        rgb_bgr, y, _, _ = self.rgb.get(idx)   # [T,H,W,3] uint8 (BGR)
        flow_f32, _, _, _ = self.flow.get(idx) # [T,H,W,2] float32
        rgb_bgr, flow_f32 = temporal_jitter(rgb_bgr, flow_f32)
        rgb  = normalize_rgb_bgr_in(rgb_bgr)
        flow = normalize_flow_arr(flow_f32)
        rgb, flow = random_hflip(rgb, flow)
        rgb  = np.transpose(rgb,  (3,0,1,2))   # [3,T,H,W]
        flow = np.transpose(flow, (3,0,1,2))   # [2,T,H,W]
        if self.to_torch:
            rgb  = torch.from_numpy(rgb).float()
            flow = torch.from_numpy(flow).float()
            y    = torch.tensor(y, dtype=torch.long)
            return rgb, flow, y
        return rgb, flow, y
    def close(self):
        self.rgb.close(); self.flow.close()

# ======== Pipeline ========
def run_all():
    for root in [OUT_RGB_DIR, OUT_FLOW_DIR, LMDB_RGB_DIR, LMDB_FLOW_DIR]:
        ensure_dir(root)
        for sp in ["train","val","test"]:
            ensure_dir(os.path.join(root, sp))

    splits = detect_splits(INPUT_DIR)
    print("[Split] train={}  val={}  test={}".format(
        len(splits['train']), len(splits['val']), len(splits['test'])
    ))

    for split in ["train", "val", "test"]:
        tasks = [(p, lab, split) for p, lab in splits[split]]
        results = []
        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            for r in tqdm(ex.map(process_sequence_to_npy, tasks),
                          total=len(tasks), desc=f"Extract {split}"):
                if r is not None: results.append(r)
        rgb_entries  = [r[0] for r in results]
        flow_entries = [r[1] for r in results]
        write_lmdb_single(rgb_entries,  os.path.join(LMDB_RGB_DIR,  f"{split}.lmdb"), "rgb")
        write_lmdb_single(flow_entries, os.path.join(LMDB_FLOW_DIR, f"{split}.lmdb"), "flow")

def probe():
    splits = detect_splits(INPUT_DIR)
    print("[Split] train={}  val={}  test={}".format(
        len(splits['train']), len(splits['val']), len(splits['test'])
    ))

    def est_len(p):
        # 虛擬序列：("IMGSEQ", [abs_img_paths...], group_name)
        if isinstance(p, tuple) and len(p) >= 2 and p[0] == "IMGSEQ":
            return len(p[1])
        # 影格資料夾
        if isinstance(p, (str, bytes)) and os.path.isdir(p):
            return len(_iter_image_paths_sorted(p))
        # 影片檔
        if isinstance(p, (str, bytes)) and is_video_file(p):
            cap = cv2.VideoCapture(p)
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            cap.release()
            return n
        return 0

    for sp in ('train','val','test'):
        lens = [est_len(p) for p,_ in splits[sp]]
        if lens:
            print(f"{sp}: {len(lens)} items, frames avg={sum(lens)/len(lens):.1f}, "
                  f"min={min(lens)}, max={max(lens)}")
        else:
            print(f"{sp}: 0 item")


# ======== CLI ========
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=str, default="all", choices=["all","none","probe"])
    ap.add_argument("--flow", type=str, default="farneback", choices=["farneback","tvl1"],
                    help="選擇光流後端（farneback 比較快，tvl1 比較穩）")
    args = ap.parse_args()

    # 覆蓋全域（這裡才需要 global）
    global FLOW_BACKEND
    FLOW_BACKEND = args.flow

    if args.stage == "all":
        run_all()
        print("[Done] UCF-Crime FAST pipeline 完成。")
    elif args.stage == "probe":
        probe()
    else:
        print("未執行前處理；可直接匯入本檔的 Dataset 使用。")


if __name__ == "__main__":
    main()
