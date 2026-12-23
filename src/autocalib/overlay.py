"""Debug drawing for a Stage 1 result (for Colab / the review UI)."""

from __future__ import annotations

import cv2
import numpy as np

COLOURS = {  # RGB
    "band_ok": (0, 200, 0),
    "band_bad": (230, 0, 0),
    "out_of_band": (255, 200, 0),
    "rejected": (150, 150, 150),
    "band": (0, 160, 255),
}


def draw_result(image: np.ndarray, result: dict, road_mask: np.ndarray | None = None) -> np.ndarray:
    out = image.copy()
    if road_mask is not None:
        tint = out.copy()
        tint[road_mask] = (0.6 * tint[road_mask] + 0.4 * np.array([255, 0, 255])).astype(np.uint8)
        out = tint
    band = (result.get("band") or {}).get("image_polygon")
    if band:
        cv2.polylines(out, [np.round(band).astype(np.int32)], True, COLOURS["band"], 2)
    tol = result["check"].get("tolerance")
    for d in result.get("dashes", []):
        if d["status"] != "ok":
            c = COLOURS["rejected"]
        elif not d["in_band"]:
            c = COLOURS["out_of_band"]
        elif tol is not None and d["rel_error"] is not None and d["rel_error"] > tol:
            c = COLOURS["band_bad"]
        else:
            c = COLOURS["band_ok"]
        p1 = tuple(int(round(v)) for v in d["p1"])
        p2 = tuple(int(round(v)) for v in d["p2"])
        cv2.line(out, p1, p2, c, 2)
        label = f'{d["id"]}' + (f' {d["length_m"]:.2f}m' if d["length_m"] is not None else "")
        cv2.putText(out, label, (p2[0] + 4, p2[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1, cv2.LINE_AA)
    s = result.get("scale")
    head = f'{result["status"]}  ' + (f's={s["metres_per_unit"]:.4f} m/unit  n={s["n_dashes_in_band"]}' if s else "no scale")
    cv2.putText(out, head, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return out
