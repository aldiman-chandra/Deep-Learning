from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.camera import CameraNotFoundError
from app.main import app


def test_root_endpoint():
    with TestClient(app) as client:
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "running"
        assert "/video_feed" in data["endpoints"].values()


def test_health_when_model_missing():
    with TestClient(app) as client:
        response = client.get("/health")
        # Without models/best.pt present, health reports degraded (503) with informative error
        assert response.status_code == 503
        data = response.json()
        assert data["status"] == "degraded"
        assert data["model_loaded"] is False
        assert "not found" in data["error"].lower()


def test_health_when_model_loaded():
    with TestClient(app) as client:
        app.state.model_manager.is_loaded = True
        app.state.model_manager.error = None
        app.state.model_manager.device = "cpu"

        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"
        assert data["model_loaded"] is True


def test_camera_start_and_stop_success():
    with TestClient(app) as client:
        mock_cam = MagicMock()
        mock_cam.camera_index = 0
        mock_cam.is_running = True
        app.state.camera_manager = mock_cam

        start_resp = client.post("/camera/start")
        assert start_resp.status_code == 200
        assert start_resp.json()["status"] == "running"
        mock_cam.start.assert_called_once()

        stop_resp = client.post("/camera/stop")
        assert stop_resp.status_code == 200
        assert stop_resp.json()["status"] == "stopped"
        mock_cam.stop.assert_called_once()


def test_camera_start_not_found_returns_404():
    with TestClient(app) as client:
        mock_cam = MagicMock()
        mock_cam.start.side_effect = CameraNotFoundError("Camera index 0 could not be opened.")
        app.state.camera_manager = mock_cam

        resp = client.post("/camera/start")
        assert resp.status_code == 404
        assert "could not be opened" in resp.json()["detail"]


def test_video_feed_returns_503_when_model_not_loaded():
    with TestClient(app) as client:
        resp = client.get("/video_feed")
        assert resp.status_code == 503


def test_video_feed_streams_mjpeg_frames():
    class FakeCamera:
        camera_index = 0

        def __init__(self, frame: np.ndarray) -> None:
            self._frame = frame
            self._checks = 0

        @property
        def is_running(self) -> bool:
            self._checks += 1
            # True for initial check in /video_feed and first loop iteration, then False to stop stream
            return self._checks <= 2

        def get_frame(self) -> np.ndarray:
            return self._frame

        def stop(self) -> None:
            pass

    with TestClient(app) as client:
        app.state.model_manager.is_loaded = True
        app.state.model_manager.error = None

        fake_frame = np.zeros((120, 160, 3), dtype=np.uint8)
        app.state.camera_manager = FakeCamera(fake_frame)

        mock_detector = MagicMock()
        mock_detector.detect_and_annotate.return_value = fake_frame
        mock_detector.encode_jpeg.return_value = b"\xff\xd8\xff\xe0FAKEJPEG\xff\xd9"
        app.state.detector = mock_detector

        with client.stream("GET", "/video_feed") as resp:
            assert resp.status_code == 200
            assert "multipart/x-mixed-replace; boundary=frame" in resp.headers["content-type"]
            body = b"".join(resp.iter_bytes())
            assert b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" in body
            assert b"FAKEJPEG" in body
