# AutoCalib result format (`autocalib-result/1`)

This is the contract between AutoCalib (Python, this repo) and everything that uses it:
the backend that queues jobs and stores results, the web UI that shows and edits the
calibration, and MLAPI, which turns tracks into speeds. The machine-readable version is
[`schemas/autocalib_result.v1.schema.json`](../schemas/autocalib_result.v1.schema.json);
`tests/test_autocalib.py` checks every result the pipeline makes against it.

Changing the format: bump `schema_version`, update the schema file, this page and the
tests in the same PR, and get the other teammate's review (see CLAUDE.md).

## What a consumer needs

| You are... | Read |
|---|---|
| MLAPI (speed) | `status`, `image_to_road`. Map each vehicle's bottom-centre pixel to road metres, then `v = 3.6 * distance / Δt` km/h. Use the result only if `status == "ok"`. |
| Web UI (review) | `status`, `check.reasons`, `dashes` (draw `p1`-`p2`, colour by `in_band` / `rel_error > check.tolerance`), `band.image_polygon`. |
| Backend (storage/queue) | Store the whole JSON as one document per camera view. `status` decides the next step. |

## Status and the next step

| `status` | Meaning | Next step |
|---|---|---|
| `ok` | Dash check passed (or manual calibration). `image_to_road` is ready. | Stage 2 / start measuring. |
| `needs_review` | A scale exists but the check failed (fewer than `min_dashes` dashes in the band, or a dash differs from L by more than `tolerance`). | Show the dashes. The user fixes them (moves ends, deletes, adds; edited dashes get `"source": "user"`) and AutoCalib recomputes on CPU (`autocalib_cli.py --recompute`), or the user does a manual 4-point calibration. |
| `failed` | No road, no plane, or fewer than 2 usable dashes. `check.reasons` says why. | Manual 4-point calibration (`method: "manual_dlt"`). |

## Coordinates

- **Pixels**: the analysed image (`image.width` x `image.height`), x right, y down. If the
  video is resized for detection, scale pixel coordinates back before applying `image_to_road`.
- **Road metres**: on the road plane. x = along the road, positive away from the camera;
  y = across the road. Origin = centre of the calibration band.
- **Camera / model units** (`camera`, `road_plane`, `road_frame`): OpenCV camera
  coordinates in MoGe-2 units. Only AutoCalib needs these (to recompute after edits).

Applying the homography:

```python
import numpy as np
H = np.array(result["image_to_road"])
x, y, w = H @ [u_px, v_px, 1.0]
road_m = (x / w, y / w)
```

```ts
const [a, b, c] = result.image_to_road;
const w = c[0] * u + c[1] * v + c[2];
const road = [(a[0] * u + a[1] * v + a[2]) / w, (b[0] * u + b[1] * v + b[2]) / w];
```

## Files beside the JSON (`autocalib_cli.py`)

`background.png` (median background, lossless), `road_mask.png`, `overlay.jpg` (band and
dashes drawn on the background), `points.npz` (MoGe-2 point map and K). Together with the
JSON these keep every intermediate output, so each step can be scored on its own.

## Fields

| Field | Type | Notes |
|---|---|---|
| `schema_version` | `"autocalib-result/1"` | |
| `status` | `ok` / `needs_review` / `failed` | see above |
| `method` | `auto_dashes` / `user_dashes` / `manual_dlt` | how the scale was obtained |
| `created_at` | ISO 8601 UTC | |
| `image` | `{width, height}` | |
| `source` | `{video, frames_used}` | frames in the median background |
| `models` | `{road_segmenter, geometry}` | e.g. `sam3:road`, `microsoft/moge-2-vitl-normal` |
| `camera.K` | 3x3 | intrinsics in pixels, from MoGe-2 |
| `road_plane` | `{normal, d, inlier_ratio, n_inliers}` | `n·X + d = 0`, RANSAC on the road mask |
| `road_frame` | `{origin, along, across}` | road axes in camera coordinates |
| `scale` | `{metres_per_unit, dash_length_m, n_dashes_in_band, mean_dash_length_units, overridden}` | `s = L / mean(l_i)` over dashes in the band |
| `band` | `{requested_length_m, length_m, expansions, along_range_m, image_polygon}` | band grows until it holds `min_dashes` dashes; `along_range_m` = its limits in road metres |
| `image_to_road` | 3x3 or null | pixels -> road metres |
| `dashes[]` | `{id, p1, p2, source, status, in_band, length_units, length_m, rel_error}` | `p1` is the end nearer the image bottom; `status`: `ok`, `outlier` (far from the median length, e.g. a solid line), `not_on_road` |
| `manual_points` | null or `{image, road_m, reprojection_error_m}` | only for `manual_dlt` |
| `check` | `{passed, tolerance, max_rel_error, reasons[]}` | |
| `overrides` | list of `road_mask`, `K`, `plane`, `dashes`, `scale` | steps whose output was given instead of computed (step-by-step evaluation) |
| `stage2` | null | reserved for Stage 2: ROI from the band, split by direction/lane, entry/exit lines |

## Example

From the synthetic test scene (1280x720, true dash length 3 m, true scale 1.25 m/unit; only 2 of the dashes shown):

```json
{
  "schema_version": "autocalib-result/1",
  "status": "ok",
  "method": "auto_dashes",
  "created_at": "2026-12-23T08:00:00+00:00",
  "image": {
    "width": 1280,
    "height": 720
  },
  "source": {
    "video": "cam1.mp4",
    "frames_used": 50
  },
  "models": {
    "road_segmenter": "sam3:road",
    "geometry": "microsoft/moge-2-vitl-normal"
  },
  "camera": {
    "K": [[1000.0, 0.0, 640.0],
      [0.0, 1000.0, 360.0],
      [0.0, 0.0, 1.0]
    ]
  },
  "road_plane": {
    "normal": [0.0, -0.9806, -0.1959],
    "d": 6.4003,
    "inlier_ratio": 1.0,
    "n_inliers": 20000
  },
  "road_frame": {
    "origin": [-0.0137, 0.0713, 32.3173],
    "along": [0.052, -0.1956, 0.9793],
    "across": [-0.9986, -0.0102, 0.051]
  },
  "scale": {
    "metres_per_unit": 1.2157,
    "dash_length_m": 3.0,
    "n_dashes_in_band": 4,
    "mean_dash_length_units": 2.4678,
    "overridden": false
  },
  "band": {
    "requested_length_m": 30.0,
    "length_m": 36.4695,
    "expansions": 0,
    "along_range_m": [-18.2348, 18.2348],
    "image_polygon": [[760.1709, 533.6281],
      [433.5193, 527.4433],
      [595.2295, 298.6617],
      [718.0982, 299.5311]
    ]
  },
  "image_to_road": [[-0.0026, 0.2497, -88.7828],
    [0.0494, 0.0131, -36.3673],
    [0.0, -0.0062, 1.0]
  ],
  "dashes": [
    {
      "id": 0,
      "p1": [648.3767, 324.3397],
      "p2": [651.1294, 314.6636],
      "source": "auto",
      "status": "ok",
      "in_band": true,
      "length_units": 2.5453,
      "length_m": 3.0942,
      "rel_error": 0.0314
    },
    {
      "id": 1,
      "p1": [639.4457, 359.6607],
      "p2": [643.4541, 345.9851],
      "source": "auto",
      "status": "ok",
      "in_band": true,
      "length_units": 2.4614,
      "length_m": 2.9922,
      "rel_error": 0.0026
    }
  ],
  "manual_points": null,
  "check": {
    "passed": true,
    "tolerance": 0.15,
    "max_rel_error": 0.0314,
    "reasons": []
  },
  "overrides": [],
  "stage2": null
}
```
