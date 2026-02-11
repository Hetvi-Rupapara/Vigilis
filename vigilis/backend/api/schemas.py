"""
API Schemas
Pydantic models for request/response validation.
"""
from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime


# Watchlist Schemas
class WatchlistCreate(BaseModel):
    """Schema for creating watchlist entry."""
    name: str = Field(..., min_length=1, max_length=255)
    alias: Optional[str] = Field(None, max_length=255)
    description: Optional[str] = None
    risk_level: str = Field(default="medium", pattern="^(low|medium|high|critical)$")
    image_path: Optional[str] = None


class WatchlistUpdate(BaseModel):
    """Schema for updating watchlist entry."""
    name: Optional[str] = Field(None, min_length=1, max_length=255)
    alias: Optional[str] = Field(None, max_length=255)
    description: Optional[str] = None
    risk_level: Optional[str] = Field(None, pattern="^(low|medium|high|critical)$")
    is_active: Optional[bool] = None


class WatchlistResponse(BaseModel):
    """Schema for watchlist response."""
    id: int
    name: str
    alias: Optional[str]
    description: Optional[str]
    risk_level: str
    image_path: Optional[str]
    is_active: bool
    created_at: datetime
    updated_at: datetime
    
    class Config:
        from_attributes = True


# Detection Schemas
class DetectionResponse(BaseModel):
    """Schema for detection response."""
    id: int
    suspect_id: Optional[int]
    video_source: str
    frame_number: int
    timestamp: float
    detected_at: datetime
    bbox_x1: int
    bbox_y1: int
    bbox_x2: int
    bbox_y2: int
    detection_confidence: float
    match_confidence: Optional[float]
    match_distance: Optional[float]
    snapshot_path: Optional[str]
    alert_sent: bool
    
    class Config:
        from_attributes = True


# Alert Schemas
class AlertResponse(BaseModel):
    """Schema for alert response."""
    id: int
    detection_id: int
    alert_type: str
    severity: str
    message: str
    is_read: bool
    is_resolved: bool
    resolved_by: Optional[str]
    resolved_at: Optional[datetime]
    created_at: datetime
    
    class Config:
        from_attributes = True


# Video Stream Schemas
class VideoStreamCreate(BaseModel):
    """Schema for creating video stream."""
    name: str = Field(..., min_length=1, max_length=255)
    source_path: str = Field(..., min_length=1, max_length=500)


class VideoStreamResponse(BaseModel):
    """Schema for video stream response."""
    id: int
    name: str
    source_path: str
    fps: Optional[float]
    width: Optional[int]
    height: Optional[int]
    duration: Optional[float]
    is_active: bool
    is_processed: bool
    frames_processed: int
    total_frames: Optional[int]
    created_at: datetime
    started_at: Optional[datetime]
    completed_at: Optional[datetime]
    
    class Config:
        from_attributes = True


# Recognition Schemas
class FaceMatch(BaseModel):
    """Schema for face match result."""
    matched: bool
    person_name: Optional[str]
    person_id: Optional[int]
    confidence: float
    distance: float


class RecognitionResult(BaseModel):
    """Schema for recognition result."""
    bbox: tuple[int, int, int, int]
    detection_confidence: float
    match: Optional[FaceMatch]


class RecognitionRequest(BaseModel):
    """Schema for recognition request."""
    video_path: Optional[str] = None
    image_data: Optional[str] = None  # Base64 encoded


# Statistics Schemas
class SuspectStats(BaseModel):
    """Schema for suspect statistics."""
    suspect_id: int
    name: str
    detection_count: int


class RecognitionStats(BaseModel):
    """Schema for system statistics."""
    total_detections: int
    total_alerts: int
    recent_detections: int
    recent_alerts: int
    unread_alerts: int
    top_suspects: List[SuspectStats]


# Processing Schemas
class ProcessingStatus(BaseModel):
    """Schema for processing status."""
    stream_id: int
    status: str
    progress: float
    frames_processed: int
    total_frames: int
    estimated_time_remaining: Optional[float]


# Response Schemas
class MessageResponse(BaseModel):
    """Generic message response."""
    message: str
    detail: Optional[dict] = None


class ErrorResponse(BaseModel):
    """Error response schema."""
    error: str
    detail: Optional[str] = None
    status_code: int