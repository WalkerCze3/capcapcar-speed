"""Road-plane geometry: RANSAC plane fit, pixel -> plane lifting, road frame, homography.

Conventions (same as MoGe): OpenCV camera coordinates, x right, y down, z forward.
A plane is (n, d) with n . X + d = 0, |n| = 1, and d > 0, so n points from the road
towards the camera ("up" in the road's sense). Plane and point-map coordinates are in
"model units" (MoGe-2 is approximately metric, but we never trust its absolute scale;
the dash scale s turns model units into metres).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Plane:
    normal: np.ndarray  # (3,), unit
    d: float            # > 0: camera is on the side n points to
    inlier_ratio: float = 1.0
    n_points: int = 0      # points RANSAC saw (after subsampling)
    n_inliers: int = 0


def intrinsics_to_pixels(K_norm: np.ndarray, width: int, height: int) -> np.ndarray:
    """MoGe returns intrinsics normalised by image width/height; convert to pixels."""
    K = np.asarray(K_norm, dtype=np.float64).copy()
    K[0, :] *= width
    K[1, :] *= height
    K[2, :] = [0.0, 0.0, 1.0]
    return K


def _fit_plane_lsq(pts: np.ndarray) -> tuple[np.ndarray, float]:
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    n = vt[-1]
    return n, -float(n @ c)


def _orient(n: np.ndarray, d: float) -> tuple[np.ndarray, float]:
    # Camera centre is the origin; n . 0 + d = d must be positive (camera above road).
    if d < 0:
        n, d = -n, -d
    return n / np.linalg.norm(n), d / np.linalg.norm(n)


def fit_plane_ransac(points: np.ndarray, threshold: float | None = None, iterations: int = 500,
                     max_points: int = 20000, seed: int = 0) -> Plane:
    """Fit n . X + d = 0 to (N, 3) points. threshold defaults to 1% of the median depth."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 3:
        raise ValueError("need at least 3 finite points to fit a plane")
    rng = np.random.default_rng(seed)
    if len(pts) > max_points:
        pts = pts[rng.choice(len(pts), max_points, replace=False)]
    if threshold is None:
        threshold = 0.01 * float(np.median(np.abs(pts[:, 2])))

    best_inliers = None
    best_count = -1
    for _ in range(iterations):
        sample = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(sample[1] - sample[0], sample[2] - sample[0])
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue
        n = n / norm
        d = -float(n @ sample[0])
        inliers = np.abs(pts @ n + d) < threshold
        count = int(inliers.sum())
        if count > best_count:
            best_count, best_inliers = count, inliers
    if best_inliers is None or best_count < 3:
        raise ValueError("RANSAC found no plane")

    n, d = _fit_plane_lsq(pts[best_inliers])
    # One refinement pass with the least-squares plane.
    inliers = np.abs(pts @ n + d) < threshold
    if inliers.sum() >= 3:
        n, d = _fit_plane_lsq(pts[inliers])
    n, d = _orient(n, d)
    return Plane(normal=n, d=d, inlier_ratio=float(inliers.mean()), n_points=len(pts), n_inliers=int(inliers.sum()))


def lift_pixels(pixels: np.ndarray, K: np.ndarray, plane: Plane) -> np.ndarray:
    """Intersect camera rays through (N, 2) pixels with the plane. Returns (N, 3); NaN where
    the ray points away from the road (above the horizon)."""
    px = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    rays = np.linalg.solve(K, np.vstack([px.T, np.ones(len(px))])).T  # (N, 3)
    denom = rays @ plane.normal
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -plane.d / denom
    out = rays * t[:, None]
    out[~(t > 0)] = np.nan
    return out


def project_points(points: np.ndarray, K: np.ndarray) -> np.ndarray:
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3) @ K.T
    return p[:, :2] / p[:, 2:3]


@dataclass
class RoadFrame:
    """2D metric frame on the road plane: origin (model units, camera coords), along-road
    axis u, across-road axis v (both unit, in the plane), and metres per model unit."""
    origin: np.ndarray
    u: np.ndarray
    v: np.ndarray
    scale: float  # metres per model unit

    def to_road(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64).reshape(-1, 3) - self.origin
        return self.scale * np.stack([X @ self.u, X @ self.v], axis=1)


def make_road_frame(plane: Plane, origin: np.ndarray, direction: np.ndarray, scale: float) -> RoadFrame:
    n = plane.normal
    u = np.asarray(direction, dtype=np.float64)
    u = u - (u @ n) * n
    u /= np.linalg.norm(u)
    # Make "along" point away from the camera (positive z) so the sign is stable.
    if u[2] < 0:
        u = -u
    v = np.cross(n, u)
    return RoadFrame(origin=np.asarray(origin, dtype=np.float64), u=u, v=v / np.linalg.norm(v), scale=scale)


def image_to_road_homography(K: np.ndarray, plane: Plane, frame: RoadFrame) -> np.ndarray:
    """3x3 H with [x_m, y_m, 1] ~ H [u_px, v_px, 1] (road metres in `frame`).

    X(p) = -d K^-1 p / (n . K^-1 p), so each road coordinate is a ratio of linear functions
    of p, which is exactly a homography."""
    Kinv = np.linalg.inv(K)
    n, d, s = plane.normal, plane.d, frame.scale
    w = n @ Kinv
    row_u = s * (-d * (frame.u @ Kinv) - (frame.u @ frame.origin) * w)
    row_v = s * (-d * (frame.v @ Kinv) - (frame.v @ frame.origin) * w)
    H = np.vstack([row_u, row_v, w])
    return H / H[2, 2] if abs(H[2, 2]) > 1e-12 else H


def apply_homography(H: np.ndarray, pixels: np.ndarray) -> np.ndarray:
    px = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    p = np.hstack([px, np.ones((len(px), 1))]) @ np.asarray(H, dtype=np.float64).T
    return p[:, :2] / p[:, 2:3]


def homography_from_points(image_pts: np.ndarray, road_pts_m: np.ndarray) -> np.ndarray:
    """Plain DLT (>= 4 correspondences) for the manual fallback."""
    import cv2

    src = np.asarray(image_pts, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(road_pts_m, dtype=np.float64).reshape(-1, 2)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("need at least 4 matching image/road points")
    H, _ = cv2.findHomography(src, dst, 0)
    if H is None:
        raise ValueError("degenerate point configuration")
    return H / H[2, 2]
