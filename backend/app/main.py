import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.camera import CameraManager
from app.config import settings
from app.detector import ObjectDetector
from app.model_loader import ModelLoadError, ModelManager, ModelNotFoundError
from app.routes import camera_router, detection_router

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load RT-DETR model once at startup and release resources on shutdown."""
    model_manager = ModelManager(
        model_path=settings.MODEL_PATH,
        device=settings.DEVICE,
    )
    camera_manager = CameraManager(
        camera_index=settings.CAMERA_INDEX,
        width=settings.CAMERA_WIDTH,
        height=settings.CAMERA_HEIGHT,
        fps=settings.CAMERA_FPS,
    )
    detector = ObjectDetector(
        model_manager=model_manager,
        confidence_threshold=settings.CONFIDENCE_THRESHOLD,
        image_size=settings.IMAGE_SIZE,
        jpeg_quality=settings.JPEG_QUALITY,
    )

    try:
        model_manager.load()
    except (ModelNotFoundError, ModelLoadError) as exc:
        logger.error("Startup model load warning: %s", exc)

    app.state.model_manager = model_manager
    app.state.camera_manager = camera_manager
    app.state.detector = detector

    try:
        yield
    finally:
        logger.info("Shutting down backend; releasing camera and model resources...")
        camera_manager.stop()
        model_manager.unload()


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(camera_router)
app.include_router(detection_router)


@app.get("/", tags=["Status"], summary="Backend root status")
def root() -> dict:
    """Return basic backend service information."""
    return {
        "service": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "status": "running",
        "endpoints": {
            "health": "/health",
            "video_feed": "/video_feed",
            "camera_start": "/camera/start",
            "camera_stop": "/camera/stop",
        },
    }


@app.get("/health", tags=["Status"], summary="Check server and model health")
def health() -> JSONResponse:
    """Return server, RT-DETR model, and camera status."""
    model_manager: ModelManager = app.state.model_manager
    camera_manager: CameraManager = app.state.camera_manager

    is_healthy = model_manager.is_loaded
    payload = {
        "status": "ok" if is_healthy else "degraded",
        "model_loaded": model_manager.is_loaded,
        "model_path": str(model_manager.model_path),
        "device": model_manager.device,
        "confidence_threshold": settings.CONFIDENCE_THRESHOLD,
        "camera_running": camera_manager.is_running,
        "error": model_manager.error,
    }
    return JSONResponse(
        status_code=status.HTTP_200_OK if is_healthy else status.HTTP_503_SERVICE_UNAVAILABLE,
        content=payload,
    )
