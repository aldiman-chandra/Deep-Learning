from fastapi import APIRouter, HTTPException, Request, status

from app.camera import CameraAccessError, CameraManager, CameraNotFoundError

router = APIRouter(prefix="/camera", tags=["Camera"])


@router.post("/start", summary="Start webcam capture")
def start_camera(request: Request) -> dict:
    """Initialize and start the webcam capture thread."""
    camera_manager: CameraManager = request.app.state.camera_manager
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
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Unexpected error starting camera: {exc}",
        ) from exc

    return {
        "status": "running",
        "camera_index": camera_manager.camera_index,
        "message": "Camera started successfully.",
    }


@router.post("/stop", summary="Stop webcam capture")
def stop_camera(request: Request) -> dict:
    """Stop the webcam capture thread and release the hardware device."""
    camera_manager: CameraManager = request.app.state.camera_manager
    was_running = camera_manager.is_running
    camera_manager.stop()

    return {
        "status": "stopped",
        "camera_index": camera_manager.camera_index,
        "message": "Camera stopped and released." if was_running else "Camera was already stopped.",
    }
