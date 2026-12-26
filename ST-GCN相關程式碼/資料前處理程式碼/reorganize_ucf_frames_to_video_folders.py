import re
import shutil
from pathlib import Path

# ======= 這裡請改成你的 UCF 根目錄路徑 =======
UCF_ROOT = Path(r"C:\Users\AIIT\Desktop\大專生研究計畫\UCF")
# ============================================

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}

# 是否刪掉整理後留下的空資料夾（例如 NormalVideos/Normal 會變空）
REMOVE_EMPTY_DIRS = True


def is_image_file(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in IMAGE_EXTS


def get_video_id_from_filename(path: Path) -> str:
    """
    依檔名推斷「同一支影片」的 id，讓同一影片的影格會被搬到同一個資料夾。

    支援常見型態：
    1) Abuse028_00001.jpg           -> Abuse028
    2) Arrest001_frame_000123.jpg   -> Arrest001
    3) Normal_Videos_003_x264_2590.jpg -> Normal_Videos_003_x264  (把最後的 frame index 去掉)
    4) Something001_xxx_00012.jpg   -> Something001_xxx  (通用：去掉最後 _digits)
    """
    stem = path.stem

    # Case A: Normal_Videos_003_x264_2590 -> Normal_Videos_003_x264
    # 只要是 "...._digits" 結尾，都先嘗試把最後的 frame index 去掉
    m_last_digits = re.match(r"^(.*)_(\d+)$", stem)
    if m_last_digits:
        prefix = m_last_digits.group(1)
        # prefix 可能是 Normal_Videos_003_x264
        return prefix

    # Case B: 抓前面「字母+數字」的部分，例如 Abuse028、Normal015、Arrest001
    m = re.match(r"([A-Za-z]+[0-9]+)", stem)
    if m:
        return m.group(1)

    # Case C: 最後保底：用第一段（底線前）當 id
    return stem.split("_")[0]


def remove_empty_dirs(root: Path):
    # 從深層往上刪空資料夾
    for d in sorted([p for p in root.rglob("*") if p.is_dir()], key=lambda x: len(str(x)), reverse=True):
        try:
            if not any(d.iterdir()):
                d.rmdir()
        except Exception:
            pass


def reorganize_class_dir(class_dir: Path):
    """
    class_dir 可能是：
    - UCF/Train/Abuse
    - UCF/Test/NormalVideos
    - UCF/Test/NormalVideos/Normal  (某些資料集會多一層)
    我們直接對 class_dir 做遞迴掃描，抓到所有圖片，依 video_id 分組後搬到 class_dir/video_id/
    """
    if not class_dir.exists() or not class_dir.is_dir():
        return

    # 遞迴找出所有圖片
    img_files = [p for p in class_dir.rglob("*") if is_image_file(p)]

    if not img_files:
        print(f"  [Warn] 類別資料夾內找不到任何圖片：{class_dir}")
        return

    # 分組
    groups = {}
    for img in img_files:
        vid = get_video_id_from_filename(img)
        groups.setdefault(vid, []).append(img)

    print(f"  [Info] 在 {class_dir} 內偵測到 {len(groups)} 個影片序列，共 {len(img_files)} 張影格")

    # 搬移：所有影格最後都會在 class_dir/<vid>/<frame>.jpg
    for vid, files in groups.items():
        dst_dir = class_dir / vid
        dst_dir.mkdir(parents=True, exist_ok=True)

        for img in files:
            dst_path = dst_dir / img.name
            if dst_path.exists():
                # 已存在就略過（避免重複搬移造成覆蓋）
                continue
            shutil.move(str(img), str(dst_path))

    # 清空資料夾（例如 NormalVideos/Normal 會變空）
    if REMOVE_EMPTY_DIRS:
        remove_empty_dirs(class_dir)

    print(f"  [Done] {class_dir} 已整理成「一影片一資料夾」結構。")


def find_split_dirs(ucf_root: Path):
    """
    支援 Train/Test/Val 各種大小寫
    """
    split_map = {}
    for p in ucf_root.iterdir():
        if not p.is_dir():
            continue
        name = p.name.lower()
        if name in {"train", "val", "test"}:
            split_map[name] = p
    return split_map


def main():
    if not UCF_ROOT.exists():
        print(f"[Error] UCF_ROOT 不存在：{UCF_ROOT}")
        return

    split_dirs = find_split_dirs(UCF_ROOT)

    if split_dirs:
        print("[Info] 偵測到 train/val/test 結構（大小寫皆可），將逐一整理各 split。")
        for split_name, split_dir in split_dirs.items():
            print(f"\n[Split] {split_dir} ({split_name})")

            # split_dir 底下的每個子資料夾都是 class（Abuse/Arrest/.../NormalVideos）
            for class_dir in split_dir.iterdir():
                if not class_dir.is_dir():
                    continue
                print(f"[Class] {class_dir.name}")
                reorganize_class_dir(class_dir)
    else:
        print("[Info] 沒有偵測到 train/val/test，將直接把 UCF_ROOT 當作 split，整理底下類別資料夾。")
        for class_dir in UCF_ROOT.iterdir():
            if not class_dir.is_dir():
                continue
            print(f"[Class] {class_dir.name}")
            reorganize_class_dir(class_dir)

    print("\n[All Done] UCF 影格已整理完畢。接著再重新跑 build_skeleton_lmdb_openpose_cli_*.py 建 LMDB。")


if __name__ == "__main__":
    main()
