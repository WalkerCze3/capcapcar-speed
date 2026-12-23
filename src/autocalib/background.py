"""Median background: removes moving vehicles so road markings are fully visible."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def median_background(frames) -> np.ndarray:
    """Per-pixel median of an iterable of equally sized RGB uint8 frames."""
    stack = np.stack(list(frames), axis=0)
    if stack.shape[0] == 0:
        raise ValueError("no frames")
    return np.median(stack, axis=0).astype(np.uint8)


def sample_video_frames(path: str | Path, num_frames: int = 50, start_s: float = 0.0,
                        duration_s: float | None = None) -> list[np.ndarray]:
    """Read `num_frames` RGB frames spread evenly over [start_s, start_s + duration_s]."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    first = int(start_s * fps)
    last = total - 1 if duration_s is None else min(total - 1, first + int(duration_s * fps))
    idx = np.unique(np.linspace(first, last, num_frames).astype(int))
    frames = []
    for i in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok:
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise ValueError(f"could not read frames from {path}")
    return frames
