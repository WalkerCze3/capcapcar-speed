"""AutoCalib Stage 1 on a synthetic road (no GPU, no SAM 3 / MoGe-2): see autocalib_synth.py."""

import json
from pathlib import Path

import numpy as np
import pytest

from autocalib import (Dash, DashConfig, Overrides, Plane, ScaleConfig, Stage1Config, apply_homography, calibrate_from_dashes,
                       detect_dashes, fit_plane_ransac, image_to_road_homography, lift_pixels, manual_dlt,
                       run_stage1)
from autocalib.background import median_background
from autocalib.geometry import make_road_frame, project_points
from autocalib.overlay import draw_result

from .autocalib_synth import DASH_LEN, FakeGeometry, FakeSegmenter, make_scene

SCHEMA = json.loads((Path(__file__).resolve().parent.parent / "schemas" / "autocalib_result.v1.schema.json").read_text())
UNIT = 0.8  # fake MoGe units per metre -> true scale s = 1.25 m/unit


def validate(result):
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.validate(json.loads(json.dumps(result)), SCHEMA)  # must also survive a JSON round trip


@pytest.fixture(scope="module")
def scene():
    return make_scene()


def run(scene, **scale_kw):
    method = scale_kw.pop("method", "graph")
    cfg = Stage1Config(scale=ScaleConfig(dash_length_m=DASH_LEN, **scale_kw), dashes=DashConfig(method=method))
    return run_stage1(scene.image, FakeSegmenter(scene.road_mask), FakeGeometry(scene, unit=UNIT), cfg)


# --- geometry -----------------------------------------------------------------------------

def test_ransac_plane_ignores_outliers():
    rng = np.random.default_rng(1)
    n = np.array([0.0, -0.95, -0.3])
    n /= np.linalg.norm(n)
    d = 6.0
    xy = rng.uniform(-10, 10, (2000, 2))
    # points on n.X + d = 0: solve for y given x, z
    z = rng.uniform(5, 60, 2000)
    x = xy[:, 0]
    y = -(d + n[0] * x + n[2] * z) / n[1]
    pts = np.stack([x, y, z], 1)
    pts[:400] += rng.normal(0, 3, (400, 3))  # 20% junk (cars, kerbs)
    pl = fit_plane_ransac(pts)
    assert pl.d > 0
    np.testing.assert_allclose(pl.normal, n, atol=2e-3)
    assert abs(pl.d - d) < 0.05


def test_lift_project_roundtrip_and_horizon(scene):
    n, d = scene.plane_cam()
    plane = Plane(n, d)
    Pw = np.array([[20, 1, 0], [60, -2, 0], [100, 3, 0]], float)
    px = scene.project(Pw)
    X = lift_pixels(px, scene.K, plane)
    np.testing.assert_allclose(X, scene.to_cam(Pw), atol=1e-6)
    np.testing.assert_allclose(project_points(X, scene.K), px, atol=1e-6)
    assert np.isnan(lift_pixels([[640, 5]], scene.K, plane)).all()  # sky


def test_homography_matches_lifting(scene):
    n, d = scene.plane_cam()
    plane = Plane(n, d)
    origin = scene.to_cam([[40, 0, 0]])[0]
    along = scene.R @ np.array([1.0, 0, 0])
    frame = make_road_frame(plane, origin, along, scale=1.0)
    H = image_to_road_homography(scene.K, plane, frame)
    Pw = np.array([[25, -1.5, 0], [40, 0, 0], [70, 2, 0]], float)
    road = apply_homography(H, scene.project(Pw))
    # world x is "along" (away from camera), world y points left; across = n x along
    np.testing.assert_allclose(road[:, 0], Pw[:, 0] - 40, atol=1e-6)
    np.testing.assert_allclose(np.abs(road[:, 1]), np.abs(Pw[:, 1]), atol=1e-6)


# --- dashes -------------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["graph", "tophat"])
def test_detects_dash_ends(scene, method):
    dashes = detect_dashes(scene.image, scene.road_mask, DashConfig(method=method))
    truth = [scene.project([[x0, 0, 0], [x1, 0, 0]]) for x0, x1 in scene.dashes_world]
    # every dash between 20 m and 50 m is found, with both ends within 1.5 px
    for (x0, _), (a, b) in zip(scene.dashes_world, truth):
        if not 20 <= x0 <= 50:
            continue
        errs = [max(np.linalg.norm(np.array(dd.p1) - a), np.linalg.norm(np.array(dd.p2) - b)) for dd in dashes]
        assert min(errs) < 1.5, (x0, min(errs))


def test_median_background_removes_moving_blob(scene):
    frames = []
    for i in range(9):
        f = scene.image.copy()
        f[400:440, 100 + 60 * i:160 + 60 * i] = 10  # a "car" in a different place each frame
        frames.append(f)
    bg = median_background(frames)
    assert np.abs(bg.astype(int) - scene.image.astype(int)).max() == 0


# --- end to end ---------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["graph", "tophat"])
def test_stage1_recovers_metric_scale(scene, method):
    res, debug = run(scene, method=method)
    validate(res)
    assert res["status"] == "ok", res["check"]
    assert res["check"]["passed"]
    assert res["scale"]["n_dashes_in_band"] >= 4
    assert res["scale"]["metres_per_unit"] == pytest.approx(1 / UNIT, rel=0.05)

    # speed-relevant: distances along and across the road through image_to_road
    H = np.array(res["image_to_road"])
    for p, q in ([[25, 1.5, 0], [45, 1.5, 0]], [[30, -2, 0], [30, 2, 0]], [[35, -1.8, 0], [55, 1.8, 0]]):
        a, b = apply_homography(H, scene.project([p, q]))
        true = np.linalg.norm(np.subtract(p, q))
        assert np.linalg.norm(a - b) == pytest.approx(true, rel=0.05)

    # band: centred on the image middle of the road, ~30 m long, polygon inside the image
    poly = np.array(res["band"]["image_polygon"])
    assert poly.shape == (4, 2)
    assert (poly[:, 0] > 0).all() and (poly[:, 0] < res["image"]["width"]).all()
    assert res["band"]["length_m"] == pytest.approx(30 / UNIT, rel=0.1)  # 30 MoGe "metres" = 37.5 m here
    assert draw_result(scene.image, res, debug["road_mask"]).shape == scene.image.shape


def test_band_expands_until_enough_dashes(scene):
    res, _ = run(scene, band_length_m=4.0)
    validate(res)
    assert res["band"]["expansions"] > 0
    assert res["scale"]["n_dashes_in_band"] >= 4


def test_bad_dash_in_band_needs_review(scene):
    res, debug = run(scene)
    K, rp = np.array(res["camera"]["K"]), res["road_plane"]
    plane = Plane(np.array(rp["normal"]), rp["d"])
    dashes = debug["dashes"]
    inband = [d["id"] for d in res["dashes"] if d["in_band"]]
    # the user (or a bad detection) stretches one in-band dash by 40%
    i = inband[0]
    a, b = np.array(dashes[i].p1), np.array(dashes[i].p2)
    edited = list(dashes)
    edited[i] = Dash(tuple(a), tuple(a + 1.4 * (b - a)), 0, "user")
    out = calibrate_from_dashes(res["image"]["width"], res["image"]["height"], K, plane, scene.road_mask, edited,
                                ScaleConfig(dash_length_m=DASH_LEN), method="user_dashes")
    validate(out)
    assert out["status"] == "needs_review"
    assert not out["check"]["passed"]
    assert out["image_to_road"] is not None  # still usable for a preview
    assert any("differ from L" in r for r in out["check"]["reasons"])
    assert out["dashes"][i]["source"] == "user"


def test_no_road_fails_cleanly(scene):
    cfg = Stage1Config(scale=ScaleConfig(dash_length_m=DASH_LEN))
    res, _ = run_stage1(scene.image, FakeSegmenter(np.zeros_like(scene.road_mask)), FakeGeometry(scene), cfg)
    validate(res)
    assert res["status"] == "failed" and res["image_to_road"] is None


def test_no_dashes_fails_cleanly(scene):
    flat = np.full_like(scene.image, 95)
    cfg = Stage1Config(scale=ScaleConfig(dash_length_m=DASH_LEN))
    res, _ = run_stage1(flat, FakeSegmenter(scene.road_mask), FakeGeometry(scene), cfg)
    validate(res)
    assert res["status"] == "failed"
    assert res["road_plane"] is not None and res["check"]["reasons"]


def test_manual_dlt(scene):
    road_pts = np.array([[0, -3.5], [0, 3.5], [30, 3.5], [30, -3.5]], float)
    img_pts = scene.project(np.c_[road_pts + [20, 0], np.zeros(4)])
    res = manual_dlt(1280, 720, img_pts, road_pts)
    validate(res)
    assert res["status"] == "ok" and res["method"] == "manual_dlt"
    H = np.array(res["image_to_road"])
    np.testing.assert_allclose(apply_homography(H, scene.project([[35, 1, 0]])), [[15, 1]], atol=1e-6)
    assert res["manual_points"]["reprojection_error_m"] < 1e-4


def test_cli_recompute_with_user_dashes(scene, tmp_path):
    import subprocess
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from autocalib_cli import save_outputs

    res, debug = run(scene)
    res["dashes"][0]["source"] = "user"
    save_outputs(tmp_path, res, scene.image, debug["road_mask"])
    cli = Path(__file__).resolve().parent.parent / "scripts" / "autocalib_cli.py"
    subprocess.run([sys.executable, str(cli), "--recompute", str(tmp_path), "--dash-length", str(DASH_LEN)],
                   check=True, capture_output=True)
    out = json.loads((tmp_path / "result.json").read_text())
    validate(out)
    assert out["method"] == "user_dashes"
    assert out["models"] == res["models"]
    assert (tmp_path / "overlay.jpg").exists()


def _true_plane(scene, unit=UNIT):
    n, d = scene.plane_cam()
    return Plane(n, d * unit)


def test_overrides_skip_models_and_are_recorded(scene):
    ov = Overrides(road_mask=scene.road_mask, K=scene.K, plane=_true_plane(scene))
    cfg = Stage1Config(scale=ScaleConfig(dash_length_m=DASH_LEN))
    res, _ = run_stage1(scene.image, None, None, cfg, ov)  # no models at all
    validate(res)
    assert res["overrides"] == ["road_mask", "K", "plane"]
    assert res["models"] == {"road_segmenter": None, "geometry": None}
    assert res["scale"]["metres_per_unit"] == pytest.approx(1 / UNIT, rel=0.05)


def test_dash_and_scale_overrides(scene):
    truth = [Dash(tuple(a), tuple(b), 0, "user")
             for a, b in (scene.project([[x0, 0, 0], [x1, 0, 0]]) for x0, x1 in scene.dashes_world[1:8])]
    cfg = Stage1Config(scale=ScaleConfig(dash_length_m=DASH_LEN))
    res, _ = run_stage1(scene.image, FakeSegmenter(scene.road_mask), FakeGeometry(scene, unit=UNIT, noise=0), cfg,
                        Overrides(dashes=truth))
    validate(res)
    assert res["method"] == "user_dashes" and res["overrides"] == ["dashes"]
    assert res["scale"]["metres_per_unit"] == pytest.approx(1 / UNIT, rel=0.01)  # exact dashes -> exact scale

    res2, _ = run_stage1(scene.image, FakeSegmenter(scene.road_mask), FakeGeometry(scene, unit=UNIT), cfg,
                         Overrides(scale=1.0))
    validate(res2)
    assert res2["scale"]["metres_per_unit"] == 1.0 and res2["scale"]["overridden"]
    assert res2["status"] == "needs_review"  # 1.0 is 20% off, so the dash check catches it


def test_cli_full_run_with_overrides_on_cpu(scene, tmp_path):
    """The whole CLI path (video -> background -> ... -> files) without SAM 3 / MoGe-2."""
    import subprocess
    import sys

    import cv2

    video = tmp_path / "cam.avi"
    vw = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 25, (scene.image.shape[1], scene.image.shape[0]))
    for i in range(10):
        f = scene.image.copy()
        f[600:660, 200 + 50 * i:300 + 50 * i] = (20, 20, 160)  # a passing "car"
        vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
    vw.release()
    cv2.imwrite(str(tmp_path / "mask.png"), scene.road_mask.astype(np.uint8) * 255)
    pl = _true_plane(scene)
    (tmp_path / "plane.json").write_text(json.dumps({"K": scene.K.tolist(), "normal": pl.normal.tolist(), "d": pl.d}))
    cli = Path(__file__).resolve().parent.parent / "scripts" / "autocalib_cli.py"
    out = tmp_path / "out"
    subprocess.run([sys.executable, str(cli), "--video", str(video), "--out", str(out), "--dash-length", str(DASH_LEN),
                    "--num-frames", "10", "--road-mask", str(tmp_path / "mask.png"),
                    "--camera-plane", str(tmp_path / "plane.json")], check=True, capture_output=True)
    res = json.loads((out / "result.json").read_text())
    validate(res)
    assert res["status"] == "ok"
    assert res["source"]["frames_used"] == 10
    assert res["scale"]["metres_per_unit"] == pytest.approx(1 / UNIT, rel=0.06)  # MJPG-compressed frames
    for f in ("background.png", "road_mask.png", "overlay.jpg"):
        assert (out / f).exists()
