from pathlib import Path
import cv2
import numpy as np

VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}

def list_videos(root):
    root = Path(root)
    return [p for p in root.rglob('*') if p.suffix.lower() in VIDEO_EXTS]

def sample_frames(video_path, num_frames=16):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        return []
    idxs = np.linspace(0, max(total - 1, 0), num_frames).astype(int)
    frames = []
    for idx in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if ok and frame is not None:
            frames.append(frame)
    cap.release()
    return frames

def save_preview(frame, dst):
    Path(dst).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(dst), frame)
