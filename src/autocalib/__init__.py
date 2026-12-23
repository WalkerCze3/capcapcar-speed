"""AutoCalib: automatic road-plane calibration from one surveillance video, no camera specs
or site measurements. Stage 1 (this package): road plane + metric scale from lane dashes.
Stage 2 (ROI / lanes / entry-exit lines) is not built yet; its slot in the result is `stage2`.

GPU models (SAM 3, MoGe-2) live in autocalib.models and are imported only when used.
"""

from .dashes import Dash, DashConfig, detect_dashes
from .geometry import Plane, apply_homography, fit_plane_ransac, image_to_road_homography, lift_pixels
from .pipeline import SCHEMA_VERSION, Overrides, Stage1Config, calibrate_from_dashes, manual_dlt, run_stage1
from .scale import ScaleConfig, compute_scale

__all__ = [
    "SCHEMA_VERSION", "Dash", "Overrides", "DashConfig", "Plane", "ScaleConfig", "Stage1Config", "apply_homography",
    "calibrate_from_dashes", "compute_scale", "detect_dashes", "fit_plane_ransac", "image_to_road_homography",
    "lift_pixels", "manual_dlt", "run_stage1",
]
