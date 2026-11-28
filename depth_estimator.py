"""Depth Anything V2 (metric) wrapper. Returns a depth map in meters."""

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


class DepthEstimator:
    def __init__(self, model_id: str, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = (
            AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device).eval()
        )

    @torch.no_grad()
    def predict(self, pil_image: Image.Image) -> np.ndarray:
        """Return an (H, W) float array of depth in meters, same size as the input image."""
        width, height = pil_image.size
        inputs = self.processor(images=pil_image, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        depth = outputs.predicted_depth  # (1, h, w)
        if depth.dim() == 3:
            depth = depth.unsqueeze(1)  # (1, 1, h, w)
        depth = torch.nn.functional.interpolate(
            depth, size=(height, width), mode="bicubic", align_corners=False
        )
        return depth.squeeze().float().cpu().numpy()
