"""
Database Models
SQLAlchemy ORM models for the application.
"""
from sqlalchemy import Column, Integer, String, Float, DateTime, Boolean, Text, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from datetime import datetime

Base = declarative_base()


class WatchlistEntry(Base):
    """Watchlist entry for suspects."""
    __tablename__ = "watchlist"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), unique=True, nullable=False, index=True)
    alias = Column(String(255), nullable=True)
    description = Column(Text, nullable=True)
    risk_level = Column(String(50), default="medium")  # low, medium, high, critical
    image_path = Column(String(500), nullable=True)
    embedding_id = Column(Integer, nullable=True)  # Reference to FAISS index
    
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    is_active = Column(Boolean, default=True)
    
    # Relationships
    detections = relationship("Detection", back_populates="suspect")
    
    def __repr__(self):
        return f"<WatchlistEntry(name='{self.name}', risk_level='{self.risk_level}')>"


class Detection(Base):
    """Face detection record."""
    __tablename__ = "detections"
    
    id = Column(Integer, primary_key=True, index=True)
    suspect_id = Column(Integer, ForeignKey("watchlist.id"), nullable=True)
    
    # Detection metadata
    video_source = Column(String(500), nullable=False)
    frame_number = Column(Integer, nullable=False)
    timestamp = Column(Float, nullable=False)  # Video timestamp in seconds
    detected_at = Column(DateTime, default=datetime.utcnow)
    
    # Bounding box
    bbox_x1 = Column(Integer, nullable=False)
    bbox_y1 = Column(Integer, nullable=False)
    bbox_x2 = Column(Integer, nullable=False)
    bbox_y2 = Column(Integer, nullable=False)
    
    # Confidence scores
    detection_confidence = Column(Float, nullable=False)  # Face detection confidence
    match_confidence = Column(Float, nullable=True)  # Matching confidence
    match_distance = Column(Float, nullable=True)  # Distance metric
    
    # Snapshot
    snapshot_path = Column(String(500), nullable=True)
    
    # Alert status
    alert_sent = Column(Boolean, default=False)
    alert_sent_at = Column(DateTime, nullable=True)
    
    # Relationships
    suspect = relationship("WatchlistEntry", back_populates="detections")
    
    def __repr__(self):
        return f"<Detection(id={self.id}, suspect_id={self.suspect_id}, timestamp={self.timestamp})>"


class Alert(Base):
    """Alert notifications."""
    __tablename__ = "alerts"
    
    id = Column(Integer, primary_key=True, index=True)
    detection_id = Column(Integer, ForeignKey("detections.id"), nullable=False)
    
    alert_type = Column(String(50), default="match")  # match, unknown, multiple
    severity = Column(String(50), default="medium")  # low, medium, high, critical
    message = Column(Text, nullable=False)
    
    # Status
    is_read = Column(Boolean, default=False)
    is_resolved = Column(Boolean, default=False)
    resolved_by = Column(String(255), nullable=True)
    resolved_at = Column(DateTime, nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    def __repr__(self):
        return f"<Alert(id={self.id}, type='{self.alert_type}', severity='{self.severity}')>"


class VideoStream(Base):
    """Video stream metadata."""
    __tablename__ = "video_streams"
    
    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    source_path = Column(String(500), nullable=False, unique=True)
    
    # Stream info
    fps = Column(Float, nullable=True)
    width = Column(Integer, nullable=True)
    height = Column(Integer, nullable=True)
    duration = Column(Float, nullable=True)
    
    # Processing status
    is_active = Column(Boolean, default=False)
    is_processed = Column(Boolean, default=False)
    frames_processed = Column(Integer, default=0)
    total_frames = Column(Integer, nullable=True)
    
    # Timestamps
    created_at = Column(DateTime, default=datetime.utcnow)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    
    def __repr__(self):
        return f"<VideoStream(name='{self.name}', source='{self.source_path}')>"


class ProcessingLog(Base):
    """Processing logs for debugging and monitoring."""
    __tablename__ = "processing_logs"
    
    id = Column(Integer, primary_key=True, index=True)
    stream_id = Column(Integer, ForeignKey("video_streams.id"), nullable=True)
    
    level = Column(String(50), default="INFO")  # DEBUG, INFO, WARNING, ERROR
    message = Column(Text, nullable=False)
    details = Column(Text, nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    def __repr__(self):
        return f"<ProcessingLog(level='{self.level}', message='{self.message[:50]}...')>"