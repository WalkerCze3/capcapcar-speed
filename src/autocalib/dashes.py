"""Dashed lane-marking detection in the image, after Liu et al.: graph-based segmentation of
the road surface, keep bright elongated segments, then find each segment's two ends
(FAST corners as in the paper, or the extreme pixels along the segment's axis).

Output is image-space only: each dash is two end points (centre of each short edge).
Lifting to the road plane and the metric checks happen in scale.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class DashConfig:
    method: str = "graph"          # "graph" (Felzenszwalb, needs scikit-image) or "tophat" (OpenCV only)
    # graph segmentation (skimage.segmentation.felzenszwalb)
    fz_scale: float = 100.0
    fz_sigma: float = 0.5
    fz_min_size: int = 20
    # a segment is "bright paint" if its mean grey level > road median + k * road MAD
    brightness_k: float = 3.0
    min_contrast: float = 25.0        # ... and by at least this many grey levels (clean, low-noise backgrounds)
    # top-hat fallback
    tophat_kernel_frac: float = 0.02  # kernel size as a fraction of image width
    # shape filters (pixels)
    min_area: int = 15
    max_area_frac: float = 0.01       # of the image area
    min_elongation: float = 2.0       # long side / short side of the min-area rectangle
    border_margin: int = 3            # drop segments touching the image border (likely cut off)
    road_erode_px: int = 0            # erode the road mask before searching
    endpoints: str = "axis"         # "axis" or "fast" (FAST corners, Liu et al.)
    fast_threshold: int = 10


@dataclass
class Dash:
    p1: tuple[float, float]  # end point in pixels (the one nearer the image bottom)
    p2: tuple[float, float]
    area_px: int
    source: str = "auto"     # "auto" or "user"
    extra: dict = field(default_factory=dict)

    @property
    def midpoint(self) -> tuple[float, float]:
        return ((self.p1[0] + self.p2[0]) / 2, (self.p1[1] + self.p2[1]) / 2)


def _to_gray(image: np.ndarray) -> np.ndarray:
    return image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def _candidate_labels_graph(gray: np.ndarray, road: np.ndarray, cfg: DashConfig) -> np.ndarray:
    try:
        from skimage.segmentation import felzenszwalb
    except ImportError as e:  # pragma: no cover - exercised only without skimage
        raise ImportError("method='graph' needs scikit-image; install it or use method='tophat'") from e

    ys, xs = np.nonzero(road)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    crop = gray[y0:y1, x0:x1]
    seg = felzenszwalb(crop, scale=cfg.fz_scale, sigma=cfg.fz_sigma, min_size=cfg.fz_min_size)
    road_crop = road[y0:y1, x0:x1]
    vals = crop[road_crop].astype(np.float64)
    med = np.median(vals)
    mad = np.median(np.abs(vals - med)) * 1.4826 + 1.0
    thresh = med + max(cfg.brightness_k * mad, cfg.min_contrast)

    labels = np.zeros_like(gray, dtype=np.int32)
    n_seg = int(seg.max()) + 1
    sums = np.bincount(seg.ravel(), weights=crop.ravel().astype(np.float64), minlength=n_seg)
    counts = np.bincount(seg.ravel(), minlength=n_seg)
    in_road = np.bincount(seg.ravel(), weights=road_crop.ravel().astype(np.float64), minlength=n_seg)
    means = sums / np.maximum(counts, 1)
    keep = (means > thresh) & (in_road >= 0.8 * counts)
    # keep only the bright pixels of the kept segments: a segment that swallowed a strip of
    # road next to a dash can still have a bright mean
    out = np.where(keep[seg] & (crop > thresh), seg + 1, 0)
    labels[y0:y1, x0:x1] = out
    # Felzenszwalb segments can be non-contiguous; split into connected components.
    bright = (labels > 0).astype(np.uint8)
    _, cc = cv2.connectedComponents(bright, connectivity=8)
    return cc


def _candidate_labels_tophat(gray: np.ndarray, road: np.ndarray, cfg: DashConfig) -> np.ndarray:
    k = max(3, int(cfg.tophat_kernel_frac * gray.shape[1]) | 1)
    th = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    vals = th[road]
    med = np.median(vals)
    mad = np.median(np.abs(vals - med)) * 1.4826 + 1.0
    bright = ((th > med + max(cfg.brightness_k * mad, cfg.min_contrast)) & road).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    _, cc = cv2.connectedComponents(bright, connectivity=8)
    return cc


def _bilinear(gray: np.ndarray, q: np.ndarray) -> np.ndarray:
    H, W = gray.shape
    x = np.clip(q[:, 0], 0, W - 1.001)
    y = np.clip(q[:, 1], 0, H - 1.001)
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - x0, y - y0
    g = gray.astype(np.float64)
    return ((1 - fx) * (1 - fy) * g[y0, x0] + fx * (1 - fy) * g[y0, x0 + 1]
            + (1 - fx) * fy * g[y0 + 1, x0] + fx * fy * g[y0 + 1, x0 + 1])


def _axis_ends(comp: np.ndarray, pts: np.ndarray, gray: np.ndarray,
               road_level: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Walk the segment's centre line (through the centroid, along the main axis) outwards
    and stop where the grey level falls below half-way between the paint and the road
    (sub-pixel, by linear interpolation). For a painted dash seen in perspective this lands
    on the middle of each short edge; the segment mask itself is usually a pixel or two too
    big because its threshold also takes in the blurred rim of the paint."""
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    axis = vt[0]
    proj = (pts - c) @ axis
    length = float(proj.max() - proj.min())
    paint = float(np.percentile(gray[comp], 75))
    half = (paint + road_level) / 2
    step = 0.25
    ends = []
    for sign in (-1, 1):
        t_max = (proj.max() if sign > 0 else -proj.min()) + 3.0
        ts = np.arange(0.0, t_max, step)
        vals = _bilinear(gray, c[None, :] + sign * ts[:, None] * axis[None, :])
        below = np.nonzero(vals < half)[0]
        if len(below) and below[0] > 0:
            i = below[0]
            v0, v1 = vals[i - 1], vals[i]
            t = ts[i - 1] + step * (v0 - half) / max(v0 - v1, 1e-9)
        else:  # no clean edge: last mask pixel on the centre line
            H, W = comp.shape
            q = c[None, :] + sign * ts[:, None] * axis[None, :]
            inside = comp[np.clip(np.round(q[:, 1]).astype(int), 0, H - 1),
                          np.clip(np.round(q[:, 0]).astype(int), 0, W - 1)]
            t = ts[int(np.nonzero(inside)[0].max())] + 0.5 if inside.any() else 0.0
        ends.append(c + sign * t * axis)
    return ends[0], ends[1], c, axis, length


def _endpoints(comp: np.ndarray, gray: np.ndarray, road_level: float, cfg: DashConfig) -> tuple[np.ndarray, np.ndarray]:
    """Two end points of one segment (centre of each short edge), nearer-the-bottom first.

    "axis": where the centre line along the main axis crosses the paint's half-level edge. "fast": as in
    Liu et al., the mean of the FAST corners at each end, falling back to "axis" where an
    end has fewer than two corners. On small, far dashes FAST corners land inside the tip
    and shorten the dash, so "axis" is the default."""
    ys, xs = np.nonzero(comp)
    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    a, b, c, axis, length = _axis_ends(comp, pts, gray, road_level)
    if cfg.endpoints == "fast":
        pad = 4
        x0, y0 = xs.min() - pad, ys.min() - pad
        patch = np.zeros((ys.max() - ys.min() + 1 + 2 * pad, xs.max() - xs.min() + 1 + 2 * pad), np.uint8)
        patch[ys - y0, xs - x0] = 255
        kps = cv2.FastFeatureDetector_create(threshold=cfg.fast_threshold, nonmaxSuppression=True).detect(patch)
        corners = np.array([[k.pt[0] + x0, k.pt[1] + y0] for k in kps], dtype=np.float64).reshape(-1, 2)
        cp = (corners - c) @ axis
        lo, hi = corners[cp < -0.25 * length], corners[cp > 0.25 * length]
        if len(lo) >= 2:
            a = lo.mean(axis=0)
        if len(hi) >= 2:
            b = hi.mean(axis=0)
    elif cfg.endpoints != "axis":
        raise ValueError(f"unknown endpoints method {cfg.endpoints!r}")
    return (a, b) if a[1] >= b[1] else (b, a)


def detect_dashes(image: np.ndarray, road_mask: np.ndarray, cfg: DashConfig | None = None) -> list[Dash]:
    """Find dashed lane markings inside road_mask. image: RGB (H, W, 3) or grey uint8."""
    cfg = cfg or DashConfig()
    gray = _to_gray(np.asarray(image))
    road = np.asarray(road_mask, dtype=bool)
    if cfg.road_erode_px > 0:
        k = 2 * cfg.road_erode_px + 1
        road = cv2.erode(road.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    if not road.any():
        return []

    if cfg.method == "graph":
        cc = _candidate_labels_graph(gray, road, cfg)
    elif cfg.method == "tophat":
        cc = _candidate_labels_tophat(gray, road, cfg)
    else:
        raise ValueError(f"unknown dash method {cfg.method!r}")

    road_level = float(np.median(gray[road]))
    H, W = gray.shape
    max_area = cfg.max_area_frac * H * W
    dashes: list[Dash] = []
    for lab in range(1, int(cc.max()) + 1):
        comp = cc == lab
        area = int(comp.sum())
        if area < cfg.min_area or area > max_area:
            continue
        ys, xs = np.nonzero(comp)
        m = cfg.border_margin
        if xs.min() < m or ys.min() < m or xs.max() >= W - m or ys.max() >= H - m:
            continue
        rect = cv2.minAreaRect(np.stack([xs, ys], axis=1).astype(np.float32))
        w, h = rect[1]
        if min(w, h) <= 0 or max(w, h) / min(w, h) < cfg.min_elongation:
            continue
        p1, p2 = _endpoints(comp, gray, road_level, cfg)
        dashes.append(Dash(p1=(float(p1[0]), float(p1[1])), p2=(float(p2[0]), float(p2[1])), area_px=area))
    return dashes
