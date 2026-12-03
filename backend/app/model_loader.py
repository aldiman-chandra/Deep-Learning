import logging
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)


class ModelNotFoundError(FileNotFoundError):
    """Raised when the RT-DETR weights file cannot be found."""


class ModelLoadError(RuntimeError):
    """Raised when the RT-DETR model fails to load."""


class ModelManager:
    """Manages loading and lifecycle of the RT-DETR model (loaded once at startup)."""

    def __init__(self, model_path: Path, device: str = "auto") -> None:
        self.model_path = Path(model_path)
        self.requested_device = device
        self.device: str = "cpu"
        self.model: Optional[Any] = None
        self.is_loaded: bool = False
        self.error: Optional[str] = None

    def _resolve_device(self) -> str:
        import torch

        if self.requested_device == "cpu":
            return "cpu"
        if self.requested_device == "cuda":
            if not torch.cuda.is_available():
                logger.warning("CUDA requested but not available. Falling back to CPU.")
                return "cpu"
            return "cuda"
        return "cuda" if torch.cuda.is_available() else "cpu"

    def load(self) -> None:
        """Load the RT-DETR weights from disk into memory once."""
        if self.is_loaded and self.model is not None:
            logger.info("Model already loaded; skipping reload.")
            return

        self.error = None
        if not self.model_path.exists():
            msg = f"Model weights file not found at: {self.model_path}"
            self.error = msg
            self.is_loaded = False
            raise ModelNotFoundError(msg)

        try:
            from ultralytics import RTDETR

            self.device = self._resolve_device()
            logger.info(
                "Loading RT-DETR model from '%s' on device '%s'...",
                self.model_path,
                self.device,
            )
            model = RTDETR(str(self.model_path))
            model.to(self.device)

            self.model = model
            self.is_loaded = True
            logger.info("RT-DETR model loaded successfully on '%s'.", self.device)
        except ModelNotFoundError:
            raise
        except Exception as exc:
            msg = f"Failed to load RT-DETR model from '{self.model_path}': {exc}"
            self.error = msg
            self.model = None
            self.is_loaded = False
            logger.exception(msg)
            raise ModelLoadError(msg) from exc

    def unload(self) -> None:
        """Release model references on shutdown."""
        self.model = None
        self.is_loaded = False
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
