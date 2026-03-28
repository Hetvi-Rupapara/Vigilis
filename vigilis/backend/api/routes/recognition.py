"""
Recognition API Routes
Endpoints for face recognition operations.
"""
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Query, Request
from sqlalchemy.orm import Session
from sqlalchemy import func
from typing import List, Optional
import numpy as np
from datetime import datetime, timedelta
import cv2

from backend.database.db import get_db
from backend.database.models import Detection, Alert, WatchlistEntry
from backend.api.schemas import DetectionResponse, AlertResponse, RecognitionStats


router = APIRouter()


@router.get("/detections", response_model=List[DetectionResponse])
async def get_detections(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    video_source: Optional[str] = None,
    suspect_id: Optional[int] = None,
    min_confidence: Optional[float] = None,
    db: Session = Depends(get_db)
):
    """
    Get detection records.
    
    Args:
        skip: Number of records to skip
        limit: Maximum number of records to return
        video_source: Filter by video source
        suspect_id: Filter by suspect ID
        min_confidence: Minimum match confidence
    """
    query = db.query(Detection)
    
    # Apply filters
    if video_source:
        query = query.filter(Detection.video_source == video_source)
    
    if suspect_id:
        query = query.filter(Detection.suspect_id == suspect_id)
    
    if min_confidence:
        query = query.filter(Detection.match_confidence >= min_confidence)
    
    # Order by most recent
    query = query.order_by(Detection.detected_at.desc())
    
    # Pagination
    detections = query.offset(skip).limit(limit).all()
    
    return detections


@router.get("/detections/{detection_id}", response_model=DetectionResponse)
async def get_detection(detection_id: int, db: Session = Depends(get_db)):
    """Get specific detection by ID."""
    detection = db.query(Detection).filter(Detection.id == detection_id).first()
    
    if not detection:
        raise HTTPException(status_code=404, detail="Detection not found")
    
    return detection


@router.get("/alerts", response_model=List[AlertResponse])
async def get_alerts(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    is_read: Optional[bool] = None,
    is_resolved: Optional[bool] = None,
    severity: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """
    Get alert records.
    
    Args:
        skip: Number of records to skip
        limit: Maximum number of records to return
        is_read: Filter by read status
        is_resolved: Filter by resolved status
        severity: Filter by severity level
    """
    query = db.query(Alert)
    
    # Apply filters
    if is_read is not None:
        query = query.filter(Alert.is_read == is_read)
    
    if is_resolved is not None:
        query = query.filter(Alert.is_resolved == is_resolved)
    
    if severity:
        query = query.filter(Alert.severity == severity)
    
    # Order by most recent
    query = query.order_by(Alert.created_at.desc())
    
    # Pagination
    alerts = query.offset(skip).limit(limit).all()
    
    return alerts


@router.put("/alerts/{alert_id}/read")
async def mark_alert_read(alert_id: int, db: Session = Depends(get_db)):
    """Mark alert as read."""
    alert = db.query(Alert).filter(Alert.id == alert_id).first()
    
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    
    alert.is_read = True
    db.commit()
    
    return {"message": "Alert marked as read", "alert_id": alert_id}


@router.put("/alerts/{alert_id}/resolve")
async def resolve_alert(
    alert_id: int,
    resolved_by: str,
    db: Session = Depends(get_db)
):
    """Resolve an alert."""
    alert = db.query(Alert).filter(Alert.id == alert_id).first()
    
    if not alert:
        raise HTTPException(status_code=404, detail="Alert not found")
    
    alert.is_resolved = True
    alert.resolved_by = resolved_by
    alert.resolved_at = datetime.utcnow()
    db.commit()
    
    return {"message": "Alert resolved", "alert_id": alert_id}


@router.get("/stats", response_model=RecognitionStats)
async def get_statistics(db: Session = Depends(get_db)):
    """Get recognition system statistics."""
    
    # Total counts
    total_detections = db.query(Detection).count()
    total_alerts = db.query(Alert).count()
    
    # Recent activity (last 24 hours)
    yesterday = datetime.utcnow() - timedelta(days=1)
    recent_detections = db.query(Detection).filter(
        Detection.detected_at >= yesterday
    ).count()
    
    recent_alerts = db.query(Alert).filter(
        Alert.created_at >= yesterday
    ).count()
    
    # Unread alerts
    unread_alerts = db.query(Alert).filter(
        Alert.is_read == False
    ).count()
    
    # Top suspects (most detected)
    top_suspects = db.query(
        Detection.suspect_id,
        WatchlistEntry.name,
        func.count(Detection.id).label('count')
    ).join(
        WatchlistEntry, Detection.suspect_id == WatchlistEntry.id
    ).group_by(
        Detection.suspect_id, WatchlistEntry.name
    ).order_by(
        func.count(Detection.id).desc()
    ).limit(5).all()
    
    return {
        'total_detections': total_detections,
        'total_alerts': total_alerts,
        'recent_detections': recent_detections,
        'recent_alerts': recent_alerts,
        'unread_alerts': unread_alerts,
        'top_suspects': [
            {'suspect_id': s[0], 'name': s[1], 'detection_count': s[2]}
            for s in top_suspects
        ]
    }


@router.post("/recognize")
async def recognize_face(
    file: UploadFile = File(...),
    request: Request = None
):
    """
    Recognize face from uploaded image.
    
    Args:
        file: Image file
    """
    try:
        # Read image
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise HTTPException(status_code=400, detail="Invalid image file")
        
        # Get recognition service from app state
        recognition_service = request.app.state.recognition_service
        
        # Extract faces
        faces = recognition_service.face_extractor.extract_faces_from_image(image)
        
        if not faces:
            return {"message": "No faces detected", "matches": []}
        
        # Process each face
        results = []
        for face_data in faces:
            # Generate embedding
            embedding = recognition_service.embedding_generator.generate_embedding(
                face_data['face']
            )
            
            # Search watchlist
            match = recognition_service._search_watchlist(embedding)
            
            bbox = [int(v) for v in face_data['bbox']]
            conf = float(face_data['confidence'])

            result = {
                'bbox': bbox,
                'detection_confidence': conf,
                'match': match
            }
            results.append(result)

            # Save detection to DB
            recognition_service._save_detection({
                'video_source': file.filename or 'upload',
                'frame_number': 0,
                'timestamp': 0.0,
                'bbox': bbox,
                'detection_confidence': conf,
                'match': match
            })

        return {
            'num_faces': len(faces),
            'matches': results
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing image: {str(e)}")


@router.delete("/detections/{detection_id}")
async def delete_detection(detection_id: int, db: Session = Depends(get_db)):
    """Delete a detection record."""
    detection = db.query(Detection).filter(Detection.id == detection_id).first()
    
    if not detection:
        raise HTTPException(status_code=404, detail="Detection not found")
    
    db.delete(detection)
    db.commit()
    
    return {"message": "Detection deleted", "detection_id": detection_id}