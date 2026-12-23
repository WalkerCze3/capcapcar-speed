"""Synthetic road scene for AutoCalib tests: a pinhole camera over a flat two-lane road with a
dashed centre line, rendered to an image, plus fake SAM 3 / MoGe-2 stand-ins built from the
true geometry. World: x along the road, y to the left, z up (metres)."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from autocalib.models import GeometryOutput

W, H = 1280, 720
DASH_LEN, DASH_GAP, DASH_WIDTH = 3.0, 6.0, 0.15
ROAD_HALF_WIDTH = 3.75


@dataclass
class Scene:
    K: np.ndarray
    R: np.ndarray        # world -> camera rotation
    t: np.ndarray        # world -> camera translation
    image: np.ndarray    # RGB uint8
    road_mask: np.ndarray
    dashes_world: list   # [(x0, x1)] along the centre line y = 0

    def to_cam(self, Pw):
        return (np.asarray(Pw, float).reshape(-1, 3) @ self.R.T) + self.t

    def project(self, Pw):
        Pc = self.to_cam(Pw) @ self.K.T
        return Pc[:, :2] / Pc[:, 2:3]

    def plane_cam(self):
        """Road plane z_world = 0 in camera coords, as (n, d) with n towards the camera."""
        n = self.R @ np.array([0, 0, 1.0])
        d = -float(n @ self.t)  # plane passes through world origin -> camera point t
        return (n, d) if d > 0 else (-n, -d)


def make_scene(cam_height=8.0, cam_y=-2.0, target_x=40.0, f=1000.0, x_max=220.0, seed=0) -> Scene:
    rng = np.random.default_rng(seed)
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])
    C = np.array([0.0, cam_y, cam_height])
    target = np.array([target_x, 0.0, 0.0])
    fwd = (target - C) / np.linalg.norm(target - C)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    t = -R @ C
    sc = Scene(K, R, t, None, None, [])

    # Render at SS x resolution and shrink with area averaging: proper anti-aliasing, and
    # no extra pixel from fillPoly's inclusive edges at the final resolution.
    SS = 4
    Kss = K.copy()
    Kss[:2] *= SS
    sc_ss = Scene(Kss, R, t, None, None, [])
    img = np.zeros((H * SS, W * SS, 3), np.uint8)
    img[:] = (70, 110, 60)  # grass
    road_q = np.array([[2, -ROAD_HALF_WIDTH, 0], [x_max, -ROAD_HALF_WIDTH, 0],
                       [x_max, ROAD_HALF_WIDTH, 0], [2, ROAD_HALF_WIDTH, 0]])
    road_px = np.round(sc.project(road_q)).astype(np.int32)
    mask = np.zeros((H, W), np.uint8)
    cv2.fillPoly(mask, [road_px], 1)
    cv2.fillPoly(img, [np.round(sc_ss.project(road_q)).astype(np.int32)], (95, 95, 98))

    # solid edge lines (long; they leave the image so the detector must drop them)
    for y in (-ROAD_HALF_WIDTH + 0.2, ROAD_HALF_WIDTH - 0.2):
        q = np.array([[2, y - 0.1, 0], [x_max, y - 0.1, 0], [x_max, y + 0.1, 0], [2, y + 0.1, 0]])
        cv2.fillPoly(img, [np.round(sc_ss.project(q)).astype(np.int32)], (235, 235, 235))
    dashes = []
    x = 4.0
    while x + DASH_LEN < x_max:
        q = np.array([[x, -DASH_WIDTH / 2, 0], [x + DASH_LEN, -DASH_WIDTH / 2, 0],
                      [x + DASH_LEN, DASH_WIDTH / 2, 0], [x, DASH_WIDTH / 2, 0]])
        cv2.fillPoly(img, [np.round(sc_ss.project(q)).astype(np.int32)], (240, 240, 240))
        dashes.append((x, x + DASH_LEN))
        x += DASH_LEN + DASH_GAP
    img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
    img = np.clip(img.astype(float) + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    sc.image, sc.road_mask, sc.dashes_world = img, mask.astype(bool), dashes
    return sc


class FakeSegmenter:
    name = "fake-road"

    def __init__(self, mask):
        self.mask = mask

    def __call__(self, image):
        return self.mask


class FakeGeometry:
    """MoGe stand-in: exact ray/plane points times `unit` (model units per metre, i.e. MoGe's
    scale error), with relative noise; non-road pixels get points far off the plane."""
    name = "fake-moge"

    def __init__(self, scene: Scene, unit=0.8, noise=0.003, seed=0):
        self.sc, self.unit, self.noise, self.rng = scene, unit, noise, np.random.default_rng(seed)

    def __call__(self, image):
        sc = self.sc
        n, d = sc.plane_cam()
        u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
        rays = np.stack([u, v, np.ones_like(u)], -1) @ np.linalg.inv(sc.K).T
        denom = rays @ n
        tt = np.where(denom < -1e-9, -d / np.where(denom == 0, 1, denom), np.nan)
        pts = rays * tt[..., None]
        sky = ~np.isfinite(pts).all(-1) | ~sc.road_mask
        pts[sky] = rays[sky] * (30 + 50 * self.rng.random(sky.sum()))[:, None]
        pts = pts * self.unit
        pts *= 1 + self.noise * self.rng.standard_normal(pts.shape[:2])[..., None]
        return GeometryOutput(points=pts, K=sc.K.copy(), valid=None)
