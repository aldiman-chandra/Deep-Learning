import asyncio
import logging
import time
from typing import AsyncGenerator, Optional

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse

from app.camera import CameraAccessError, CameraManager, CameraNotFoundError
from app.config import settings
from app.detector import InferenceError, ObjectDetector
from app.model_loader import ModelManager

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Detection"])


async def _mjpeg_frame_generator(
    camera_manager: CameraManager,
    detector: ObjectDetector,
    conf: Optional[float],
    fps_limit: int,
) -> AsyncGenerator[bytes, None]:
    min_interval = 1.0 / max(1, fps_limit)

    try:
        while True:
            loop_start = time.perf_counter()

            if not camera_manager.is_running:
                logger.info("Camera stopped during active stream; closing MJPEG stream.")
                break

            try:
                frame = camera_manager.get_frame()
                annotated = await asyncio.to_thread(
                    detector.detect_and_annotate, frame, conf
                )
                jpeg_bytes = await asyncio.to_thread(detector.encode_jpeg, annotated)
            except (CameraAccessError, InferenceError) as exc:
                logger.error("Streaming frame error: %s", exc)
                break

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpeg_bytes + b"\r\n"
            )

            elapsed = time.perf_counter() - loop_start
            sleep_time = min_interval - elapsed
            if sleep_time > 0:
                await asyncio.sleep(sleep_time)
            else:
                await asyncio.sleep(0)
    except (asyncio.CancelledError, GeneratorExit, BrokenPipeError, ConnectionResetError):
        logger.info("Client disconnected from /video_feed.")


@router.get("/video_feed", summary="Stream real-time RT-DETR detection over MJPEG")
async def video_feed(
    request: Request,
    conf: Optional[float] = Query(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional confidence threshold override (0.0 - 1.0).",
    ),
) -> StreamingResponse:
    """Stream webcam frames annotated with RT-DETR bounding boxes, labels, and confidence scores."""
    model_manager: ModelManager = request.app.state.model_manager
    camera_manager: CameraManager = request.app.state.camera_manager
    detector: ObjectDetector = request.app.state.detector

    if not model_manager.is_loaded:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=model_manager.error or "RT-DETR model is not loaded.",
        )

    if not camera_manager.is_running:
        try:
            camera_manager.start()
        except CameraNotFoundError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=str(exc),
            ) from exc
        except CameraAccessError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

    return StreamingResponse(
        _mjpeg_frame_generator(
            camera_manager=camera_manager,
            detector=detector,
            conf=conf,
            fps_limit=settings.STREAM_FPS_LIMIT,
        ),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        },
    )
