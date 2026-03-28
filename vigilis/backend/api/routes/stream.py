"""
Stream API Routes
Endpoints for managing video stream operations.
"""
from fastapi import APIRouter

router = APIRouter()


@router.get("/")
async def list_streams():
    """List active video streams."""
    return {"streams": [], "message": "No active streams"}


@router.post("/start")
async def start_stream(source: str):
    """Start a video stream."""
    return {"message": f"Stream start requested for: {source}", "status": "pending"}


@router.post("/stop")
async def stop_stream(source: str):
    """Stop a video stream."""
    return {"message": f"Stream stopped: {source}"}
