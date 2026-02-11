"""
FastAPI Backend Application
Main entry point for the CCTV Facial Recognition API.
"""
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from contextlib import asynccontextmanager
import yaml
import sys
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent.parent))

from backend.api.routes import recognition, watchlist, stream, analytics
from backend.database.db import init_db, close_db
from backend.services.recognition_service import RecognitionService


# Global services
recognition_service = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    global recognition_service
    
    # Startup
    print("Starting up...")
    
    # Initialize database
    init_db()
    
    # Initialize recognition service
    recognition_service = RecognitionService()
    app.state.recognition_service = recognition_service
    
    print("Application ready!")
    
    yield
    
    # Shutdown
    print("Shutting down...")
    close_db()


# Create FastAPI app
app = FastAPI(
    title="CCTV Facial Recognition API",
    description="Production-grade facial recognition system for CCTV surveillance",
    version="1.0.0",
    lifespan=lifespan
)

# Load config
with open("config.yaml", 'r') as f:
    config = yaml.safe_load(f)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=config['api']['cors_origins'],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(recognition.router, prefix="/api/recognition", tags=["recognition"])
app.include_router(watchlist.router, prefix="/api/watchlist", tags=["watchlist"])
app.include_router(stream.router, prefix="/api/stream", tags=["stream"])
app.include_router(analytics.router, prefix="/api/analytics", tags=["analytics"])


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "CCTV Facial Recognition API",
        "version": "1.0.0",
        "status": "running"
    }


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "database": "connected",
        "model": "loaded" if recognition_service else "not loaded"
    }


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "main:app",
        host=config['api']['host'],
        port=config['api']['port'],
        reload=config['api']['reload']
    )