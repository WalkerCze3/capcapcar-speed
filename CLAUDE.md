# CLAUDE.md

Read this first. It is for Ohm, Matt, and the Claude (or other AI) each of them uses, so
everyone builds against the same design and rules.

## Project

Senior project (ICE, Chulalongkorn), group 11A: Ohm (GitHub `WalkerCze3`) and Matt
(`mattananta`). Title: **Vehicle Counting and Speed Estimation System from Surveillance
Video**. Speed comes from **automatic geometric calibration**: no camera specs and no site
measurements; the only prior is the painted lane-dash length L.

## Repository map

| Path | What |
|---|---|
| `src/autocalib/` | **AutoCalib** (current work). Stage 1 is here; Stage 2 not started. |
| `scripts/autocalib_cli.py` | Run Stage 1 on a video (GPU) or recompute the scale from edited dashes (CPU). |
| `schemas/autocalib_result.v1.schema.json`, `docs/autocalib-result-format.md` | The result JSON contract. |
| `tests/test_autocalib.py`, `tests/autocalib_synth.py` | CPU tests on a rendered synthetic road with fake SAM 3 / MoGe-2. |
| `src/speed_lstm/`, `src/speedmodel/`, other `scripts/` and notebooks | Earlier LSTM speed-model research on BrnoCompSpeed / I-24 (uses dataset calibration). Keep working, but it is not the main method any more. |
| `scripts/colab_worker.py`, `experiments/queue.json` | Colab worker that pulls a branch and runs queued jobs. |

## AutoCalib design

**Stage 1: road plane and metric scale** (`autocalib.pipeline.run_stage1`)

1. Median background of ~50 frames, so vehicles disappear (`background.py`).
2. Road mask: SAM 3 with the text prompt `"road"` (`models.Sam3RoadSegmenter`).
3. Point map + intrinsics: MoGe-2 (`models.MoGe2Geometry`).
4. Road plane: RANSAC on the point map inside the road mask (`geometry.fit_plane_ransac`).
5. Dashes: after Liu et al., graph-based (Felzenszwalb) segmentation of the road, keep
   bright elongated segments, find both ends (`dashes.py`; FAST corners optional with
   `endpoints="fast"`; default walks the centre line to the paint's half-level edge).
6. Lift dash ends onto the plane, length l_i in model units. Keep only dashes in a
   **central band** of the road (default 30 m along the road); widen the band x1.5 until it
   holds at least 4 dashes. **s = L / mean(l_i)** (`scale.py`).
7. Check: every dash in the band must be within `tolerance` (default 15%) of L after
   scaling. Pass -> `status: "ok"`. Fail -> `needs_review`: the user fixes dashes in the UI
   (then `--recompute`) or does a manual 4-point DLT (`pipeline.manual_dlt`).
8. Output: `image_to_road` homography (pixels -> road metres) plus everything needed to
   recompute. See `docs/autocalib-result-format.md`.

**Step-by-step evaluation:** every intermediate output is kept (JSON + `background.png`,
`road_mask.png`, `points.npz`), and any step can be replaced by a given value (e.g. ground
truth) with `pipeline.Overrides` / CLI flags `--road-mask`, `--camera-plane`, `--dashes`,
`--scale`; the result lists them in `overrides`. With `--road-mask` and `--camera-plane`
the GPU models are not loaded at all.

**Stage 2 (not built): ROI** from the same band, split by direction/lane, entry/exit lines
at the band ends (~20-30 m apart), user-adjustable. Goes in the result's `stage2` field.

**MLAPI (speed):** YOLO11L + ByteTrack -> bottom-centre of each box -> `image_to_road` ->
`v = 3.6 * Δd / Δt` km/h (Theil-Sen optional). Vehicles that cannot be measured are
reported as "not measured". Store trajectories so speeds can be recomputed after a
recalibration.

**System:** later, AutoCalib becomes a service in Matt's `capcapcar-backend` that takes
jobs from RabbitMQ and returns the result JSON. Deploy with Docker Compose.

Open choices to confirm with data: L for each dataset/country (do not assume it; the CLI
requires `--dash-length`), the tolerance, and the band length (planned experiment on
BrnoCompSpeed: band 20/30/40/60 m vs one global scale).

## Who does what

- **Ohm:** AutoCalib (road, plane, dashes, scale, then Stage 2).
- **Matt:** integration: RabbitMQ queue, backend storage, web UI for review/editing.
- The meeting point is the result JSON. Agree on any change to it before building on it.

## Working rules

- Work on a branch per task and open a PR; the other person reviews before merge. Do not
  push to `main` directly.
- Branch names: no parentheses, `#` or spaces (the Colab worker pulls branches by name).
- Changing the result format = bump `schema_version` + schema file + docs + tests, in one PR.
- Never read, print or commit `.env` files or any secrets/tokens.
- Never modify the original AutoROI code in the capcapcar app.
- Leave the `autocalib-vp-cnn` branch (older VP-CNN approach, PR #3) alone.
- Tests must pass on a CPU-only machine: GPU models are imported lazily, and tests inject
  fakes through the `RoadSegmenter` / `GeometryModel` interfaces in `models.py`.
- Do not commit videos, model weights, or run outputs (`runs/` is ignored). Results go to
  the shared Google Drive folder.
- Code, comments and commit messages in English.

## Commands

```bash
pip install -r requirements-dev.txt          # CPU: everything needed for the tests
python -m pytest                              # all tests
python -m pytest tests/test_autocalib.py      # AutoCalib only (~3 s)
```

GPU run (Colab, T4 or better):

```bash
pip install -r requirements-autocalib.txt
pip install git+https://github.com/facebookresearch/sam3   # gated: request access on HF, then `hf auth login`
pip install git+https://github.com/microsoft/MoGe.git
python scripts/autocalib_cli.py --video /content/cam.mp4 --dash-length <L> --out runs/autocalib/cam
# after editing runs/autocalib/cam/result.json dashes (set "source": "user"):
python scripts/autocalib_cli.py --recompute runs/autocalib/cam --dash-length <L>
```

As a Colab worker job (`experiments/queue.json`):
`{"id": "autocalib_cam1", "type": "shell", "needs_gpu": true, "cmd": "python scripts/autocalib_cli.py --video $BRNO/... --dash-length <L> --out $PROJECT/runs/autocalib/cam1"}`
