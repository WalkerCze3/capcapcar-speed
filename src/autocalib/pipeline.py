"""AutoCalib Stage 1: background -> road mask -> point map -> road plane -> dashes -> scale.

The result is a plain dict that follows schemas/autocalib_result.v1.schema.json (see
docs/autocalib-result-format.md). Everything other services need for speed is in
`image_to_road`: a 3x3 homography from image pixels to road-plane metres.
"""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field

import cv2
import numpy as np

from .dashes import Dash, DashConfig, detect_dashes
from .geometry import (Plane, apply_homography, fit_plane_ransac, homography_from_points,
                       image_to_road_homography, lift_pixels, make_road_frame, project_points)
from .models import GeometryModel, RoadSegmenter
from .scale import ScaleConfig, ScaleResult, compute_scale, road_centre_pixel

SCHEMA_VERSION = "autocalib-result/1"


@dataclass
class Stage1Config:
    scale: ScaleConfig
    dashes: DashConfig = field(default_factory=DashConfig)
    plane_erode_px: int = 5           # ignore road-mask edges when fitting the plane
    ransac_threshold: float | None = None
    ransac_iterations: int = 500


@dataclass
class Overrides:
    """Swap one step's output for a given value (e.g. ground truth) to measure how much that
    step costs. Anything left None is computed as usual. K must come with plane (the plane
    is in the camera coordinates of that K); without K, the geometry model's K is used."""
    road_mask: np.ndarray | None = None   # (H, W) bool
    K: np.ndarray | None = None           # (3, 3) pixels
    plane: Plane | None = None
    dashes: list[Dash] | None = None
    scale: float | None = None            # metres per model unit

    def names(self) -> list[str]:
        return [k for k in ("road_mask", "K", "plane", "dashes", "scale") if getattr(self, k) is not None]


def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _l(a) -> list:
    return np.asarray(a, dtype=float).round(9).tolist()


def _empty_result(width: int, height: int, method: str) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "failed",
        "method": method,
        "created_at": _now(),
        "image": {"width": int(width), "height": int(height)},
        "source": {"video": None, "frames_used": None},
        "models": {"road_segmenter": None, "geometry": None},
        "camera": None,
        "road_plane": None,
        "road_frame": None,
        "scale": None,
        "band": None,
        "image_to_road": None,
        "dashes": [],
        "manual_points": None,
        "check": {"passed": False, "tolerance": None, "max_rel_error": None, "reasons": []},
        "overrides": [],
        "stage2": None,
    }


def _band_polygon(road_mask: np.ndarray, K: np.ndarray, plane: Plane, sr: ScaleResult,
                  max_points: int = 20000) -> list[list[float]] | None:
    """Image quadrilateral of the band: along +-half, across = road extent inside the band."""
    frame = make_road_frame(plane, sr.origin, sr.direction, 1.0)
    ys, xs = np.nonzero(road_mask)
    if len(xs) > max_points:
        sel = np.random.default_rng(0).choice(len(xs), max_points, replace=False)
        xs, ys = xs[sel], ys[sel]
    X = lift_pixels(np.stack([xs, ys], axis=1), K, plane)
    X = X[np.isfinite(X).all(axis=1)]
    if not len(X):
        return None
    rc = frame.to_road(X)
    inside = np.abs(rc[:, 0]) <= sr.band_half_units
    if inside.sum() < 10:
        return None
    lo, hi = np.percentile(rc[inside, 1], [2, 98])
    h = sr.band_half_units
    corners = [(-h, lo), (-h, hi), (h, hi), (h, lo)]
    P = np.array([frame.origin + a * frame.u + b * frame.v for a, b in corners])
    return _l(project_points(P, K))


def calibrate_from_dashes(width: int, height: int, K: np.ndarray, plane: Plane, road_mask: np.ndarray,
                          dashes: list[Dash], cfg: ScaleConfig, method: str = "auto_dashes",
                          centre_px: tuple[float, float] | None = None, scale_override: float | None = None) -> dict:
    """Scale + road frame + homography from already-detected (or user-edited) dashes.
    Re-run this after the user fixes dashes in the UI; K and plane come from the first run."""
    res = _empty_result(width, height, method)
    res["camera"] = {"K": _l(K)}
    res["road_plane"] = {"normal": _l(plane.normal), "d": float(plane.d), "inlier_ratio": float(plane.inlier_ratio),
                         "n_inliers": int(plane.n_inliers)}
    res["check"]["tolerance"] = cfg.tolerance

    if centre_px is None:
        centre_px = road_centre_pixel(road_mask)
    sr = compute_scale(dashes, K, plane, centre_px, cfg, scale_override)
    res["dashes"] = [{
        "id": m.index,
        "p1": _l(m.dash.p1),
        "p2": _l(m.dash.p2),
        "source": m.dash.source,
        "status": m.status,
        "in_band": bool(m.in_band),
        "length_units": float(m.length_units) if np.isfinite(m.length_units) else None,
        "length_m": None if m.length_m is None else float(m.length_m),
        "rel_error": None if m.rel_error is None else float(m.rel_error),
    } for m in sr.measures]
    res["check"]["reasons"] = list(sr.reasons)

    if sr.scale is None:
        return res

    frame = make_road_frame(plane, sr.origin, sr.direction, sr.scale)
    inside = sr.in_band
    res["road_frame"] = {"origin": _l(frame.origin), "along": _l(frame.u), "across": _l(frame.v)}
    res["scale"] = {
        "metres_per_unit": float(sr.scale),
        "dash_length_m": float(cfg.dash_length_m),
        "n_dashes_in_band": len(inside),
        "mean_dash_length_units": float(np.mean([m.length_units for m in inside])),
        "overridden": scale_override is not None,
    }
    res["band"] = {
        "requested_length_m": float(cfg.band_length_m),
        "length_m": float(2 * sr.band_half_units * sr.scale),
        "expansions": int(sr.expansions),
        "along_range_m": [float(-sr.band_half_units * sr.scale), float(sr.band_half_units * sr.scale)],
        "image_polygon": _band_polygon(road_mask, K, plane, sr),
    }
    res["image_to_road"] = _l(image_to_road_homography(K, plane, frame))
    res["check"]["passed"] = bool(sr.ok)
    res["check"]["max_rel_error"] = float(max(m.rel_error for m in inside))
    res["status"] = "ok" if sr.ok else "needs_review"
    return res


def run_stage1(background: np.ndarray, segmenter: RoadSegmenter | None, geometry: GeometryModel | None,
               cfg: Stage1Config, overrides: Overrides | None = None) -> tuple[dict, dict]:
    """Run Stage 1 on one background image (RGB uint8). Returns (result, debug) where debug
    holds arrays that do not go into the JSON (road mask, point map, Dash objects).
    segmenter / geometry may be None when overrides supply what they would produce."""
    ov = overrides or Overrides()
    H, W = background.shape[:2]
    debug: dict = {"background": background}
    res = _empty_result(W, H, "auto_dashes")
    res["overrides"] = ov.names()
    models = {"road_segmenter": None if ov.road_mask is not None else getattr(segmenter, "name", None),
              "geometry": None if (ov.plane is not None and ov.K is not None) else getattr(geometry, "name", None)}
    res["models"] = models

    road = np.asarray(ov.road_mask if ov.road_mask is not None else segmenter(background), dtype=bool)
    debug["road_mask"] = road
    if not road.any():
        res["check"]["reasons"] = ["road segmenter found no road"]
        return res, debug

    if ov.plane is not None and ov.K is not None:
        K, plane = np.asarray(ov.K, float), ov.plane
    else:
        geo = geometry(background)
        debug["geometry"] = geo
        K = np.asarray(ov.K, float) if ov.K is not None else geo.K
        if ov.plane is not None:
            plane = ov.plane
        else:
            fit_mask = road
            if cfg.plane_erode_px > 0:
                k = 2 * cfg.plane_erode_px + 1
                fit_mask = cv2.erode(road.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
                if fit_mask.sum() < 100:
                    fit_mask = road
            if geo.valid is not None:
                fit_mask = fit_mask & geo.valid
            try:
                plane = fit_plane_ransac(geo.points[fit_mask], threshold=cfg.ransac_threshold,
                                         iterations=cfg.ransac_iterations)
            except ValueError as e:
                res["camera"] = {"K": _l(K)}
                res["check"]["reasons"] = [f"road plane fit failed: {e}"]
                return res, debug
    debug["plane"] = plane

    dashes = ov.dashes if ov.dashes is not None else detect_dashes(background, road, cfg.dashes)
    debug["dashes"] = dashes
    method = "user_dashes" if ov.dashes is not None else "auto_dashes"
    out = calibrate_from_dashes(W, H, K, plane, road, dashes, cfg.scale, method, scale_override=ov.scale)
    out["models"] = models
    out["overrides"] = res["overrides"]
    return out, debug


def manual_dlt(width: int, height: int, image_points, road_points_m, base: dict | None = None) -> dict:
    """Fallback when the dash check fails: the user clicks 4+ image points whose road-plane
    positions (metres, x along / y across) they know. Keeps camera/plane from `base` if given."""
    H = homography_from_points(image_points, road_points_m)
    res = _empty_result(width, height, "manual_dlt")
    if base:
        for k in ("source", "models", "camera", "road_plane"):
            res[k] = base.get(k)
    res["image_to_road"] = _l(H)
    err = np.linalg.norm(apply_homography(H, image_points) - np.asarray(road_points_m, float), axis=1)
    res["manual_points"] = {"image": _l(image_points), "road_m": _l(road_points_m),
                            "reprojection_error_m": float(err.max())}
    res["check"] = {"passed": True, "tolerance": None, "max_rel_error": None,
                    "reasons": ["manual 4-point calibration (not checked against dashes)"]}
    res["overrides"] = []
    res["status"] = "ok"
    return res
