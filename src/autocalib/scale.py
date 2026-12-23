"""Metric scale from dashes in a central band of the road.

s = L / mean(l_i), where l_i are the lengths (model units, on the fitted road plane) of the
dashes whose midpoints fall inside a band of the road centred on the middle of the image.
The band starts at `band_length_m` along the road (measured with MoGe's approximate metric
units) and grows by `expand_factor` until it holds `min_dashes` dashes. The check passes only
if every dash in the band, after scaling, is within `tolerance` of L.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .dashes import Dash
from .geometry import Plane, lift_pixels


@dataclass
class ScaleConfig:
    dash_length_m: float                 # L: painted dash length for this road (country/road-class specific)
    band_length_m: float = 30.0          # initial band length along the road
    min_dashes: int = 4
    expand_factor: float = 1.5
    max_expansions: int = 6
    tolerance: float = 0.15              # max |s * l_i - L| / L for every dash in the band
    outlier_low: float = 0.4             # drop dashes shorter than this x median length (fragments)
    outlier_high: float = 2.0            # ... or longer (solid lines, merged dashes)


@dataclass
class DashMeasure:
    index: int
    dash: Dash
    X1: np.ndarray
    X2: np.ndarray
    length_units: float
    along_units: float = float("nan")
    in_band: bool = False
    status: str = "ok"                   # ok | outlier | not_on_road
    length_m: float | None = None
    rel_error: float | None = None


@dataclass
class ScaleResult:
    ok: bool
    scale: float | None                  # metres per model unit
    direction: np.ndarray | None         # along-road unit vector, camera coords
    origin: np.ndarray | None            # band centre on the plane, camera coords (model units)
    band_half_units: float | None
    expansions: int
    measures: list[DashMeasure]
    reasons: list[str] = field(default_factory=list)

    @property
    def in_band(self) -> list[DashMeasure]:
        return [m for m in self.measures if m.in_band]


def road_centre_pixel(road_mask: np.ndarray) -> tuple[float, float]:
    """Road pixel to centre the band on: the road's centroid in the rows around mid-height,
    or the centroid of the whole mask if the middle rows have no road."""
    H = road_mask.shape[0]
    lo, hi = int(0.45 * H), int(0.55 * H) + 1
    ys, xs = np.nonzero(road_mask[lo:hi])
    if len(xs):
        return float(xs.mean()), float(ys.mean() + lo)
    ys, xs = np.nonzero(road_mask)
    if not len(xs):
        raise ValueError("empty road mask")
    return float(xs.mean()), float(ys.mean())


def measure_dashes(dashes: list[Dash], K: np.ndarray, plane: Plane) -> list[DashMeasure]:
    out = []
    for i, d in enumerate(dashes):
        X = lift_pixels(np.array([d.p1, d.p2]), K, plane)
        length = float(np.linalg.norm(X[0] - X[1])) if np.isfinite(X).all() else float("nan")
        m = DashMeasure(index=i, dash=d, X1=X[0], X2=X[1], length_units=length)
        if not np.isfinite(length) or length <= 0:
            m.status = "not_on_road"
        out.append(m)
    return out


def _direction(measures: list[DashMeasure]) -> np.ndarray:
    vecs = []
    for m in measures:
        v = m.X2 - m.X1
        v = v / np.linalg.norm(v)
        vecs.append(v)
    ref = vecs[0]
    acc = sum((v if v @ ref >= 0 else -v) for v in vecs)
    return acc / np.linalg.norm(acc)


def compute_scale(dashes: list[Dash], K: np.ndarray, plane: Plane, centre_px: tuple[float, float],
                  cfg: ScaleConfig, scale_override: float | None = None) -> ScaleResult:
    """scale_override: use this s instead of L / mean(l_i) (for swapping in a ground-truth
    scale); the band and the dash check are still computed against it."""
    measures = measure_dashes(dashes, K, plane)
    good = [m for m in measures if m.status == "ok"]
    if len(good) < 2:
        return ScaleResult(False, None, None, None, None, 0, measures, ["fewer than 2 dashes on the road plane"])

    med = float(np.median([m.length_units for m in good]))
    for m in good:
        if not (cfg.outlier_low * med <= m.length_units <= cfg.outlier_high * med):
            m.status = "outlier"
    good = [m for m in good if m.status == "ok"]
    if len(good) < 2:
        return ScaleResult(False, None, None, None, None, 0, measures, ["fewer than 2 dashes after outlier removal"])

    direction = _direction(good)
    origin = lift_pixels(np.array([centre_px]), K, plane)[0]
    if not np.isfinite(origin).all():
        return ScaleResult(False, None, direction, None, None, 0, measures, ["band centre is not on the road plane"])
    for m in good:
        m.along_units = float(((m.X1 + m.X2) / 2 - origin) @ direction)

    max_along = max(abs(m.along_units) for m in good)
    half = cfg.band_length_m / 2  # MoGe-2 units are roughly metres
    expansions = 0
    while True:
        inside = [m for m in good if abs(m.along_units) <= half]
        if len(inside) >= cfg.min_dashes or half >= max_along or expansions >= cfg.max_expansions:
            break
        half *= cfg.expand_factor
        expansions += 1
    for m in good:
        m.in_band = abs(m.along_units) <= half

    reasons = []
    if len(inside) < 2:
        return ScaleResult(False, None, direction, origin, half, expansions, measures,
                           ["fewer than 2 dashes in the band"])
    scale = cfg.dash_length_m / float(np.mean([m.length_units for m in inside]))
    if scale_override is not None:
        scale = float(scale_override)
    for m in measures:
        if m.status == "ok":
            m.length_m = m.length_units * scale
            m.rel_error = abs(m.length_m - cfg.dash_length_m) / cfg.dash_length_m

    if len(inside) < cfg.min_dashes:
        reasons.append(f"only {len(inside)} dashes in the band (need {cfg.min_dashes})")
    bad = [m.index for m in inside if m.rel_error > cfg.tolerance]
    if bad:
        reasons.append(f"dashes {bad} differ from L by more than {cfg.tolerance:.0%}")
    return ScaleResult(not reasons, scale, direction, origin, half, expansions, measures, reasons)
