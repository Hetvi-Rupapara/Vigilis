"""
Analytics API Routes
Endpoints for system analytics and reporting.
"""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from datetime import datetime, timedelta

from backend.database.db import get_db
from backend.database.models import Detection, Alert

router = APIRouter()


@router.get("/summary")
async def get_summary(db: Session = Depends(get_db)):
    """Get analytics summary."""
    total_detections = db.query(Detection).count()
    total_alerts = db.query(Alert).count()

    yesterday = datetime.utcnow() - timedelta(days=1)
    recent_detections = db.query(Detection).filter(
        Detection.detected_at >= yesterday
    ).count()

    return {
        "total_detections": total_detections,
        "total_alerts": total_alerts,
        "detections_last_24h": recent_detections,
    }
