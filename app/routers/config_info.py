"""GET /api/config: the active recognition configuration, read-only (PRD section 7 F4, Keputusan v2.1)."""

from fastapi import APIRouter, Depends

from app.auth import require_admin
from app.config import get_settings

router = APIRouter(prefix="/api", tags=["config"], dependencies=[Depends(require_admin)])


@router.get("/config")
def read_config() -> dict:
    """What the dashboard shows. There is deliberately no way to change it from the web; edit .env instead."""
    settings = get_settings()
    return {
        "model": settings.model_name,
        "detector": settings.detector_backend,
        "threshold": settings.threshold,
        "threshold_is_default": settings.threshold_is_default,
        "gallery_strategy": settings.gallery_strategy,
        "confirm_frames": settings.confirm_frames,
    }
