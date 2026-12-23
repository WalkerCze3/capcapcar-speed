#!/usr/bin/env python3
"""AutoCalib Stage 1 on one video (needs a GPU with SAM 3 and MoGe-2 installed; see CLAUDE.md).

    python scripts/autocalib_cli.py --video cam.mp4 --dash-length 3.0 --out runs/autocalib/cam

Writes <out>/result.json, background.png, road_mask.png, overlay.jpg and points.npz
(point map, for re-running the dash step without the GPU).

Swap in a given output for any step (step-by-step evaluation; models that are no longer
needed are not loaded):
    --road-mask mask.png  --camera-plane plane.json ({"K": 3x3, "normal": [3], "d": float})
    --dashes dashes.json ([[[x1, y1], [x2, y2]], ...] in pixels)  --scale <metres per unit>

Re-run only the dash/scale step (CPU, e.g. after editing dashes in result.json and setting
their "source" to "user"):

    python scripts/autocalib_cli.py --recompute runs/autocalib/cam --dash-length 3.0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from autocalib.background import median_background, sample_video_frames  # noqa: E402
from autocalib.dashes import Dash, DashConfig  # noqa: E402
from autocalib.geometry import Plane  # noqa: E402
from autocalib.overlay import draw_result  # noqa: E402
from autocalib.pipeline import Overrides, Stage1Config, calibrate_from_dashes, run_stage1  # noqa: E402
from autocalib.scale import ScaleConfig  # noqa: E402


def save_outputs(out: Path, result: dict, background: np.ndarray, road: np.ndarray) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "result.json").write_text(json.dumps(result, indent=2))
    cv2.imwrite(str(out / "background.png"), cv2.cvtColor(background, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(out / "road_mask.png"), road.astype(np.uint8) * 255)
    cv2.imwrite(str(out / "overlay.jpg"), cv2.cvtColor(draw_result(background, result, road), cv2.COLOR_RGB2BGR))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video")
    ap.add_argument("--recompute", help="existing output dir: redo dashes -> scale on CPU")
    ap.add_argument("--out")
    ap.add_argument("--dash-length", type=float, required=True,
                    help="painted dash length L in metres for this road (check the local standard)")
    ap.add_argument("--band-length", type=float, default=30.0)
    ap.add_argument("--min-dashes", type=int, default=4)
    ap.add_argument("--tolerance", type=float, default=0.15)
    ap.add_argument("--dash-method", choices=["graph", "tophat"], default="graph")
    ap.add_argument("--num-frames", type=int, default=50)
    ap.add_argument("--start", type=float, default=0.0, help="seconds")
    ap.add_argument("--duration", type=float, default=None, help="seconds to sample frames from")
    ap.add_argument("--prompt", default="road")
    ap.add_argument("--moge-model", default="microsoft/moge-2-vitl-normal")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--road-mask", help="override: road mask image (non-zero = road)")
    ap.add_argument("--camera-plane", help='override: JSON {"K": 3x3, "normal": [3], "d": float}')
    ap.add_argument("--dashes", help="override: JSON list of dashes [[[x1, y1], [x2, y2]], ...]")
    ap.add_argument("--scale", type=float, help="override: metres per model unit")
    args = ap.parse_args()

    scfg = ScaleConfig(dash_length_m=args.dash_length, band_length_m=args.band_length,
                       min_dashes=args.min_dashes, tolerance=args.tolerance)

    if args.recompute:
        out = Path(args.recompute)
        prev = json.loads((out / "result.json").read_text())
        if prev.get("camera") is None or prev.get("road_plane") is None:
            print("no camera/plane in previous result; run the full pipeline first", file=sys.stderr)
            return 2
        bg = cv2.cvtColor(cv2.imread(str(out / "background.png")), cv2.COLOR_BGR2RGB)
        road = cv2.imread(str(out / "road_mask.png"), cv2.IMREAD_GRAYSCALE) > 0
        K = np.array(prev["camera"]["K"])
        rp = prev["road_plane"]
        plane = Plane(np.array(rp["normal"]), rp["d"], rp["inlier_ratio"], n_inliers=rp.get("n_inliers", 0))
        dashes = [Dash(tuple(d["p1"]), tuple(d["p2"]), 0, d["source"]) for d in prev["dashes"]]
        method = "user_dashes" if any(d.source == "user" for d in dashes) else "auto_dashes"
        result = calibrate_from_dashes(bg.shape[1], bg.shape[0], K, plane, road, dashes, scfg, method,
                                       scale_override=args.scale)
        result["source"], result["models"] = prev["source"], prev["models"]
        result["overrides"] = sorted(set(prev.get("overrides", [])) | ({"scale"} if args.scale else set()))
        save_outputs(out, result, bg, road)
    else:
        if not (args.video and args.out):
            ap.error("--video and --out are required (or use --recompute)")
        ov = Overrides(scale=args.scale)
        if args.road_mask:
            ov.road_mask = cv2.imread(args.road_mask, cv2.IMREAD_GRAYSCALE) > 0
        if args.camera_plane:
            cp = json.loads(Path(args.camera_plane).read_text())
            ov.K = np.array(cp["K"], dtype=float)
            ov.plane = Plane(np.array(cp["normal"], dtype=float), float(cp["d"]))
        if args.dashes:
            ov.dashes = [Dash(tuple(a), tuple(b), 0, "user") for a, b in json.loads(Path(args.dashes).read_text())]

        frames = sample_video_frames(args.video, args.num_frames, args.start, args.duration)
        bg = median_background(frames)
        seg = geo = None
        if ov.road_mask is None:
            from autocalib.models import Sam3RoadSegmenter
            seg = Sam3RoadSegmenter(prompt=args.prompt, device=args.device)
        if ov.plane is None:
            from autocalib.models import MoGe2Geometry
            geo = MoGe2Geometry(model_id=args.moge_model, device=args.device)
        result, debug = run_stage1(bg, seg, geo, Stage1Config(scale=scfg, dashes=DashConfig(method=args.dash_method)), ov)
        result["source"] = {"video": str(args.video), "frames_used": len(frames)}
        out = Path(args.out)
        save_outputs(out, result, bg, debug["road_mask"])
        if "geometry" in debug:
            np.savez_compressed(out / "points.npz", points=debug["geometry"].points.astype(np.float32),
                                K=debug["geometry"].K)

    print(json.dumps({k: result[k] for k in ("status", "method", "scale", "check")}, indent=2))
    return 0 if result["status"] != "failed" else 1


if __name__ == "__main__":
    sys.exit(main())
