import logging
from typing import Optional

import cv2
import numpy as np

from app.model_loader import ModelManager

logger = logging.getLogger(__name__)


class InferenceError(RuntimeError):
    """Raised when RT-DETR inference or frame annotation fails."""


def _class_color(class_id: int) -> tuple[int, int, int]:
    """Deterministic bright BGR color per class ID."""
    return (
        int((class_id * 67 + 90) % 255),
        int((class_id * 137 + 60) % 255),
        int((class_id * 211 + 40) % 255),
    )


class ObjectDetector:
    """Runs RT-DETR inference on frames and renders bounding boxes, labels, and confidence."""

    def __init__(
        self,
        model_manager: ModelManager,
        confidence_threshold: float = 0.5,
        image_size: int = 640,
        jpeg_quality: int = 80,
    ) -> None:
        self.model_manager = model_manager
        self.confidence_threshold = confidence_threshold
        self.image_size = image_size
        self.jpeg_quality = jpeg_quality

    def detect_and_annotate(
        self,
        frame: np.ndarray,
        conf_threshold: Optional[float] = None,
    ) -> np.ndarray:
        """Run RT-DETR on a BGR frame and return an annotated copy."""
        if not self.model_manager.is_loaded or self.model_manager.model is None:
            raise InferenceError(
                self.model_manager.error or "RT-DETR model is not loaded."
            )

        conf = self.confidence_threshold if conf_threshold is None else conf_threshold

        try:
            results = self.model_manager.model.predict(
                source=frame,
                conf=conf,
                imgsz=self.image_size,
                device=self.model_manager.device,
                verbose=False,
            )
        except Exception as exc:
            msg = f"RT-DETR inference failed: {exc}"
            logger.exception(msg)
            raise InferenceError(msg) from exc

        annotated = frame.copy()
        if not results:
            return annotated

        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return annotated

        names = getattr(result, "names", None) or getattr(self.model_manager.model, "names", {})

        for box in boxes:
            coords = box.xyxy[0].tolist()
            x1, y1, x2, y2 = (int(round(v)) for v in coords)
            cls_id = int(box.cls[0].item())
            score = float(box.conf[0].item())

            label_name = names.get(cls_id, f"class_{cls_id}") if isinstance(names, dict) else str(cls_id)
            label_text = f"{label_name} {score:.2f}"
            color = _class_color(cls_id)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            (text_w, text_h), baseline = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            label_top = max(0, y1 - text_h - baseline - 6)
            label_bottom = max(text_h + baseline + 6, y1)
            cv2.rectangle(
                annotated,
                (x1, label_top),
                (x1 + text_w + 8, label_bottom),
                color,
                cv2.FILLED,
            )
            cv2.putText(
                annotated,
                label_text,
                (x1 + 4, label_bottom - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return annotated

    def encode_jpeg(self, frame: np.ndarray) -> bytes:
        """Encode a BGR frame as JPEG bytes."""
        ok, buffer = cv2.imencode(
            ".jpg",
            frame,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
        )
        if not ok:
            raise InferenceError("Failed to encode annotated frame to JPEG.")
        return buffer.tobytes()
