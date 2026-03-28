"""
Watchlist API Routes
Endpoints for managing watchlist entries.
"""
from fastapi import APIRouter, Depends, HTTPException, UploadFile, File, Query, Form, Request
from sqlalchemy.orm import Session
from typing import List, Optional
from datetime import datetime
import shutil
import numpy as np
import cv2
from pathlib import Path
from PIL import Image
import io

from backend.database.db import get_db
from backend.database.models import WatchlistEntry
from backend.api.schemas import (
    WatchlistCreate, 
    WatchlistUpdate, 
    WatchlistResponse,
    MessageResponse
)


router = APIRouter()


@router.get("/", response_model=List[WatchlistResponse])
async def get_watchlist(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    risk_level: Optional[str] = None,
    is_active: bool = True,
    search: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """
    Get watchlist entries.
    
    Args:
        skip: Number of records to skip
        limit: Maximum number of records
        risk_level: Filter by risk level
        is_active: Filter by active status
        search: Search in name/alias
    """
    query = db.query(WatchlistEntry)
    
    # Apply filters
    if is_active is not None:
        query = query.filter(WatchlistEntry.is_active == is_active)
    
    if risk_level:
        query = query.filter(WatchlistEntry.risk_level == risk_level)
    
    if search:
        search_term = f"%{search}%"
        query = query.filter(
            (WatchlistEntry.name.ilike(search_term)) |
            (WatchlistEntry.alias.ilike(search_term))
        )
    
    # Order by created date
    query = query.order_by(WatchlistEntry.created_at.desc())
    
    # Pagination
    entries = query.offset(skip).limit(limit).all()
    
    return entries


@router.get("/{entry_id}", response_model=WatchlistResponse)
async def get_watchlist_entry(entry_id: int, db: Session = Depends(get_db)):
    """Get specific watchlist entry by ID."""
    entry = db.query(WatchlistEntry).filter(WatchlistEntry.id == entry_id).first()
    
    if not entry:
        raise HTTPException(status_code=404, detail="Watchlist entry not found")
    
    return entry


@router.post("/", response_model=WatchlistResponse)
async def create_watchlist_entry(
    entry: WatchlistCreate,
    db: Session = Depends(get_db)
):
    """
    Create new watchlist entry.
    
    Args:
        entry: Watchlist entry data
    """
    # Check if name already exists
    existing = db.query(WatchlistEntry).filter(
        WatchlistEntry.name == entry.name
    ).first()
    
    if existing:
        raise HTTPException(
            status_code=400,
            detail=f"Entry with name '{entry.name}' already exists"
        )
    
    # Create entry
    db_entry = WatchlistEntry(
        name=entry.name,
        alias=entry.alias,
        description=entry.description,
        risk_level=entry.risk_level,
        image_path=entry.image_path
    )
    
    db.add(db_entry)
    db.commit()
    db.refresh(db_entry)
    
    return db_entry


@router.put("/{entry_id}", response_model=WatchlistResponse)
async def update_watchlist_entry(
    entry_id: int,
    entry_update: WatchlistUpdate,
    db: Session = Depends(get_db)
):
    """
    Update watchlist entry.
    
    Args:
        entry_id: Entry ID
        entry_update: Updated data
    """
    db_entry = db.query(WatchlistEntry).filter(
        WatchlistEntry.id == entry_id
    ).first()
    
    if not db_entry:
        raise HTTPException(status_code=404, detail="Watchlist entry not found")
    
    # Update fields
    update_data = entry_update.dict(exclude_unset=True)
    for field, value in update_data.items():
        setattr(db_entry, field, value)
    
    db_entry.updated_at = datetime.utcnow()
    
    db.commit()
    db.refresh(db_entry)
    
    return db_entry


@router.delete("/{entry_id}", response_model=MessageResponse)
async def delete_watchlist_entry(
    entry_id: int,
    permanent: bool = False,
    db: Session = Depends(get_db)
):
    """
    Delete watchlist entry.
    
    Args:
        entry_id: Entry ID
        permanent: If True, permanently delete. Otherwise, just deactivate.
    """
    db_entry = db.query(WatchlistEntry).filter(
        WatchlistEntry.id == entry_id
    ).first()
    
    if not db_entry:
        raise HTTPException(status_code=404, detail="Watchlist entry not found")
    
    if permanent:
        # Permanently delete
        db.delete(db_entry)
        message = f"Watchlist entry '{db_entry.name}' permanently deleted"
    else:
        # Just deactivate
        db_entry.is_active = False
        message = f"Watchlist entry '{db_entry.name}' deactivated"
    
    db.commit()
    
    return {"message": message}


@router.post("/add-with-photo")
async def add_watchlist_with_photo(
    request: Request,
    name: str = Form(...),
    alias: str = Form(""),
    description: str = Form(""),
    risk_level: str = Form("medium"),
    photo: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """Create watchlist entry with photo and immediately add to FAISS index."""
    # Check duplicate
    existing = db.query(WatchlistEntry).filter(WatchlistEntry.name == name).first()
    if existing:
        raise HTTPException(status_code=400, detail=f"Entry '{name}' already exists")

    # Read and decode photo
    contents = await photo.read()
    nparr = np.frombuffer(contents, np.uint8)
    image_cv = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image_cv is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    # Save photo
    upload_dir = Path("data/processed/watchlist/images")
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = name.replace(" ", "_")
    file_ext = (photo.filename or "jpg").rsplit(".", 1)[-1]
    file_path = upload_dir / f"{safe_name}.{file_ext}"
    with open(file_path, "wb") as f:
        f.write(contents)

    # Create DB entry
    db_entry = WatchlistEntry(
        name=name, alias=alias or None, description=description or None,
        risk_level=risk_level, image_path=str(file_path)
    )
    db.add(db_entry)
    db.commit()
    db.refresh(db_entry)

    # Generate embedding and add to FAISS
    try:
        recognition_service = request.app.state.recognition_service

        # Detect face in uploaded photo
        faces = recognition_service.face_extractor.extract_faces_from_image(image_cv)
        if not faces:
            # No face detected — clean up DB entry and reject
            db.delete(db_entry)
            db.commit()
            import os; os.remove(file_path) if file_path.exists() else None
            raise HTTPException(
                status_code=400,
                detail="No face detected in the uploaded photo. Please upload a clear, front-facing photo."
            )

        face_img = faces[0]['face']  # best (highest confidence) face crop
        embedding = recognition_service.embedding_generator.generate_embedding(face_img)
        recognition_service.faiss_index.add_embeddings(
            embedding.reshape(1, -1).astype(np.float32),
            [{'name': name, 'id': db_entry.id, 'image_path': str(file_path)}],
            normalize=True
        )
        index_path = Path(recognition_service.config['data']['processed']['watchlist']) / "faiss_index.bin"
        recognition_service.faiss_index.save_index(str(index_path))
        indexed = True
    except HTTPException:
        raise
    except Exception as e:
        indexed = False

    return {
        "id": db_entry.id, "name": db_entry.name, "alias": db_entry.alias,
        "description": db_entry.description, "risk_level": db_entry.risk_level,
        "is_active": db_entry.is_active, "created_at": db_entry.created_at,
        "updated_at": db_entry.updated_at, "image_path": db_entry.image_path,
        "indexed": indexed
    }


@router.post("/{entry_id}/upload-image")
async def upload_image(
    entry_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Upload reference image for watchlist entry.
    
    Args:
        entry_id: Entry ID
        file: Image file
    """
    # Get entry
    db_entry = db.query(WatchlistEntry).filter(
        WatchlistEntry.id == entry_id
    ).first()
    
    if not db_entry:
        raise HTTPException(status_code=404, detail="Watchlist entry not found")
    
    # Validate file type
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File must be an image")
    
    # Create upload directory
    upload_dir = Path("data/processed/watchlist/images")
    upload_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate unique filename
    file_ext = file.filename.split('.')[-1]
    filename = f"{db_entry.name.replace(' ', '_')}_{entry_id}.{file_ext}"
    file_path = upload_dir / filename
    
    # Save file
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error saving file: {str(e)}")
    
    # Update entry
    db_entry.image_path = str(file_path)
    db_entry.updated_at = datetime.utcnow()
    db.commit()
    
    return {
        "message": "Image uploaded successfully",
        "file_path": str(file_path)
    }


@router.post("/{entry_id}/add-to-index")
async def add_to_faiss_index(
    entry_id: int,
    request = None,
    db: Session = Depends(get_db)
):
    """
    Add watchlist entry to FAISS index for recognition.
    
    Args:
        entry_id: Entry ID
    """
    # Get entry
    db_entry = db.query(WatchlistEntry).filter(
        WatchlistEntry.id == entry_id
    ).first()
    
    if not db_entry:
        raise HTTPException(status_code=404, detail="Watchlist entry not found")
    
    if not db_entry.image_path:
        raise HTTPException(
            status_code=400,
            detail="No reference image. Upload image first."
        )
    
    try:
        # Get recognition service
        recognition_service = request.app.state.recognition_service
        
        # Add to watchlist
        success = recognition_service.add_to_watchlist(
            name=db_entry.name,
            image_path=db_entry.image_path,
            metadata={
                'id': db_entry.id,
                'risk_level': db_entry.risk_level
            }
        )
        
        if success:
            return {
                "message": f"Added '{db_entry.name}' to recognition index",
                "entry_id": entry_id
            }
        else:
            raise HTTPException(
                status_code=500,
                detail="Failed to add entry to index"
            )
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error adding to index: {str(e)}"
        )


@router.get("/stats/risk-distribution")
async def get_risk_distribution(db: Session = Depends(get_db)):
    """Get distribution of watchlist entries by risk level."""
    
    distribution = db.query(
        WatchlistEntry.risk_level,
        db.func.count(WatchlistEntry.id).label('count')
    ).filter(
        WatchlistEntry.is_active == True
    ).group_by(
        WatchlistEntry.risk_level
    ).all()
    
    return {
        risk: count for risk, count in distribution
    }