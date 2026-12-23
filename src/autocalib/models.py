"""Model wrappers (GPU, Colab). Imported lazily so the rest of the package and the tests
run without torch, SAM 3 or MoGe installed.

Any callable with the same signature works in the pipeline, which is how the tests inject
synthetic road masks and point maps:
    RoadSegmenter: image_rgb (H, W, 3) uint8 -> bool mask (H, W)
    GeometryModel: image_rgb -> GeometryOutput
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class GeometryOutput:
    points: np.ndarray        # (H, W, 3) camera coords (x right, y down, z forward), model units
    K: np.ndarray             # (3, 3) intrinsics in pixels
    valid: np.ndarray | None = None  # (H, W) bool


class RoadSegmenter(Protocol):
    name: str

    def __call__(self, image: np.ndarray) -> np.ndarray: ...


class GeometryModel(Protocol):
    name: str

    def __call__(self, image: np.ndarray) -> GeometryOutput: ...


class Sam3RoadSegmenter:
    """SAM 3 with a text prompt (default "road"); union of instance masks above min_score.
    Needs `pip install git+https://github.com/facebookresearch/sam3` and access to the
    gated facebook/sam3 checkpoint on Hugging Face (`hf auth login`)."""

    def __init__(self, prompt: str = "road", min_score: float = 0.5, device: str = "cuda"):
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.prompt, self.min_score = prompt, min_score
        self.name = f"sam3:{prompt}"
        model = build_sam3_image_model()
        if hasattr(model, "to"):
            model = model.to(device)
        self.processor = Sam3Processor(model)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        from PIL import Image

        state = self.processor.set_image(Image.fromarray(image))
        out = self.processor.set_text_prompt(state=state, prompt=self.prompt)
        masks, scores = out["masks"], out["scores"]
        masks = masks.detach().cpu().numpy() if hasattr(masks, "detach") else np.asarray(masks)
        scores = scores.detach().cpu().numpy() if hasattr(scores, "detach") else np.asarray(scores)
        masks = masks.reshape(-1, *masks.shape[-2:])
        keep = scores.reshape(-1) >= self.min_score
        if not keep.any():
            return np.zeros(image.shape[:2], dtype=bool)
        return masks[keep].astype(bool).any(axis=0)


class MoGe2Geometry:
    """MoGe-2 point map + intrinsics. `pip install git+https://github.com/microsoft/MoGe.git`."""

    def __init__(self, model_id: str = "microsoft/moge-2-vitl-normal", device: str = "cuda"):
        import torch
        from moge.model.v2 import MoGeModel

        self.torch, self.device = torch, device
        self.name = model_id
        self.model = MoGeModel.from_pretrained(model_id).to(device).eval()

    def __call__(self, image: np.ndarray) -> GeometryOutput:
        from .geometry import intrinsics_to_pixels

        torch = self.torch
        H, W = image.shape[:2]
        x = torch.tensor(image / 255.0, dtype=torch.float32, device=self.device).permute(2, 0, 1)
        with torch.no_grad():
            out = self.model.infer(x)
        pts = out["points"].detach().cpu().numpy()
        Kn = out["intrinsics"].detach().cpu().numpy()
        valid = out["mask"].detach().cpu().numpy().astype(bool) if "mask" in out else None
        return GeometryOutput(points=pts, K=intrinsics_to_pixels(Kn, W, H), valid=valid)
