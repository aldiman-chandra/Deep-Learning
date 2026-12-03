import logging
import platform
import threading
import time
from typing import Optional

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CameraNotFoundError(RuntimeError):
    """Raised when the requested camera index is not detected."""


class CameraAccessError(RuntimeError):
    """Raised when the camera is busy, inaccessible, or fails to deliver frames."""


class CameraManager:
    """Thread-safe webcam manager with background frame capture to avoid buffer lag."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps

        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._frame_lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._last_error: Optional[str] = None

    @property
    def is_running(self) -> bool:
        return self._running and self._cap is not None and self._cap.isOpened()

    @property
    def last_error(self) -> Optional[str]:
        return self._last_error

    def _open_capture(self) -> cv2.VideoCapture:
        # Use DirectShow on Windows for faster/cleaner webcam initialization when available.
        if platform.system() == "Windows":
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(self.camera_index)
        else:
            cap = cv2.VideoCapture(self.camera_index)
        return cap

    def start(self) -> None:
        """Initialize the webcam and start the background capture thread."""
        with self._lock:
            if self.is_running:
                logger.info("Camera %d is already running.", self.camera_index)
                return

            self._last_error = None
            cap = self._open_capture()
            if cap is None or not cap.isOpened():
                if cap is not None:
                    cap.release()
                msg = (
                    f"Camera index {self.camera_index} could not be opened. "
                    "Ensure a webcam is connected and not in use by another application."
                )
                self._last_error = msg
                raise CameraNotFoundError(msg)

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)

            ret, frame = cap.read()
            if not ret or frame is None:
                cap.release()
                msg = (
                    f"Camera index {self.camera_index} opened but failed to read an initial frame. "
                    "It may be in use by another application or disconnected."
                )
                self._last_error = msg
                raise CameraAccessError(msg)

            with self._frame_lock:
                self._latest_frame = frame

            self._cap = cap
            self._running = True
            self._thread = threading.Thread(
                target=self._capture_loop,
                name=f"webcam-{self.camera_index}",
                daemon=True,
            )
            self._thread.start()
            logger.info("Camera %d started successfully.", self.camera_index)

    def _capture_loop(self) -> None:
        consecutive_failures = 0
        max_failures = 30

        while self._running:
            cap = self._cap
            if cap is None or not cap.isOpened():
                self._last_error = f"Camera {self.camera_index} is no longer open."
                break

            ret, frame = cap.read()
            if not ret or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= max_failures:
                    self._last_error = (
                        f"Camera {self.camera_index} stopped returning frames "
                        f"after {max_failures} consecutive attempts."
                    )
                    logger.error(self._last_error)
                    self._running = False
                    break
                time.sleep(0.01)
                continue

            consecutive_failures = 0
            with self._frame_lock:
                self._latest_frame = frame

        logger.info("Camera %d capture loop exited.", self.camera_index)

    def get_frame(self) -> np.ndarray:
        """Return a copy of the most recent captured frame."""
        if not self.is_running:
            raise CameraAccessError(
                self._last_error
                or f"Camera {self.camera_index} is not running. Start it via POST /camera/start."
            )

        with self._frame_lock:
            if self._latest_frame is None:
                raise CameraAccessError(f"No frame available yet from camera {self.camera_index}.")
            return self._latest_frame.copy()

    def stop(self) -> None:
        """Stop the background capture thread and release the webcam."""
        with self._lock:
            self._running = False
            thread = self._thread
            self._thread = None

            if thread is not None and thread.is_alive():
                thread.join(timeout=2.0)

            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception as exc:
                    logger.warning("Error releasing camera %d: %s", self.camera_index, exc)
                finally:
                    self._cap = None

            with self._frame_lock:
                self._latest_frame = None

            logger.info("Camera %d stopped and released.", self.camera_index)
