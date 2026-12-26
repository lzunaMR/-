# backend/utils_video.py
import cv2
import numpy as np
from typing import List, Callable

def extract_frames_uniform(video_path: str, num_frames: int, size: int, progress_cb: Callable[[str], None]) -> List[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        total = 1

    idxs = np.linspace(0, total - 1, num_frames).astype(int)
    frames = []

    for i, idx in enumerate(idxs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ret, frame = cap.read()
        if not ret:
            continue
        frame = cv2.resize(frame, (size, size), interpolation=cv2.INTER_LINEAR)
        frames.append(frame)
        if (i + 1) % 8 == 0:
            progress_cb(f"正在抽取影格... ({i+1}/{num_frames})")

    cap.release()
    if len(frames) == 0:
        raise RuntimeError("No frames extracted.")
    return frames


def compute_tvl1_flow(frames_bgr: List[np.ndarray], progress_cb: Callable[[str], None]) -> List[np.ndarray]:
    if not hasattr(cv2, "optflow"):
        raise RuntimeError("cv2.optflow not available. If you need TV-L1, install opencv-contrib-python.")
    tvl1 = cv2.optflow.DualTVL1OpticalFlow_create()

    flows = []
    prev = cv2.cvtColor(frames_bgr[0], cv2.COLOR_BGR2GRAY)
    for i in range(1, len(frames_bgr)):
        nxt = cv2.cvtColor(frames_bgr[i], cv2.COLOR_BGR2GRAY)
        flow = tvl1.calc(prev, nxt, None)
        flows.append(flow)
        prev = nxt
        if i % 8 == 0:
            progress_cb(f"正在提取光流(TV-L1)... ({i}/{len(frames_bgr)-1})")

    if len(flows) == 0:
        raise RuntimeError("No optical flow computed.")
    return flows
