# app/model.py
from typing import Tuple
import logging

import torch  # used indirectly via YOLO tensors
from ultralytics import YOLO

from .utils.image_io import load_image_from_bytes

logger = logging.getLogger(__name__)

# Fallback mapping if class IDs are exactly 0/1
CLASS_ID_TO_LABEL = {
    0: "balance",
    1: "activity",
}


class TableTypeModel:
    """Wrapper around the Ultralytics YOLO table-type model."""

    def __init__(self, model_path: str, device: str = "cpu") -> None:
        self.device = device
        logger.info("Loading YOLO model from %s on device %s", model_path, self.device)

        # This will internally handle the PyTorch 2.6 weights_only change
        # and knows how to construct the DetectionModel class.
        self.model = YOLO(model_path)

        logger.info("Model loaded successfully")

    def predict(self, image_bytes: bytes) -> Tuple[str, float]:
        """
        Run inference on raw image bytes with YOLO detection model.

        Strategy:
        - Run full-image detection
        - Take the detection with highest confidence
        - Map YOLO class name / id to 'balance' or 'activity'
        """
        img = load_image_from_bytes(image_bytes)

        # Run inference. You can force the device; YOLO accepts str devices.
        results = self.model(img, device=self.device, verbose=False)

        if not results:
            logger.warning("YOLO returned no results")
            return "unknown", 0.0

        res = results[0]
        boxes = res.boxes  # Detection boxes with cls and conf tensors

        if (
            boxes is None
            or boxes.cls is None
            or boxes.conf is None
            or boxes.cls.numel() == 0
        ):
            logger.info("No detections, returning 'unknown'")
            return "unknown", 0.0

        # Pick the box with the highest confidence
        best_idx = int(boxes.conf.argmax().item())
        cls_id = int(boxes.cls[best_idx].item())
        confidence = float(boxes.conf[best_idx].item())

        # Map YOLO class name -> canonical label (balance/activity)
        raw_name = ""
        if hasattr(self.model, "names"):
            name_map = getattr(self.model, "names")
            if isinstance(name_map, dict):
                raw_name = str(name_map.get(cls_id, "")).lower()
            elif isinstance(name_map, (list, tuple)) and 0 <= cls_id < len(name_map):
                raw_name = str(name_map[cls_id]).lower()

        if "balance" in raw_name:
            label = "balance"
        elif "activity" in raw_name:
            label = "activity"
        else:
            # Fallback: assume simple 0/1 mapping if names are non-standard
            label = CLASS_ID_TO_LABEL.get(cls_id, "unknown")

        logger.info(
            "Predicted label=%s (raw_name=%s, class=%d) with confidence=%.4f",
            label,
            raw_name,
            cls_id,
            confidence,
        )

        return label, confidence
