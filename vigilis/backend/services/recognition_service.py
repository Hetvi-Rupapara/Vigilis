"""
Recognition Service
Core business logic for face recognition and matching.
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

import numpy as np
from typing import List, Dict, Optional, Tuple
import yaml
from datetime import datetime

from src.data.face_extractor import FaceExtractor
from src.models.embedding_generator import EmbeddingGenerator
from src.matching.faiss_index import FAISSIndex
from src.tracking.temporal_tracker import TemporalTracker
from backend.database.db import get_db_context
from backend.database.models import Detection, WatchlistEntry, Alert


class RecognitionService:
    """Service for face recognition operations."""
    
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Initialize components
        self.face_extractor = FaceExtractor(config_path)
        self.embedding_generator = EmbeddingGenerator(config_path)
        self.faiss_index = FAISSIndex(config_path)
        self.tracker = TemporalTracker(config_path)
        
        # Load FAISS index if exists
        self._load_faiss_index()
        
        # Thresholds
        self.similarity_threshold = self.config['matching']['similarity_threshold']
        self.distance_threshold = self.config['matching']['distance_threshold']
        self.alert_confidence = self.config['alerts']['min_confidence']
        self.use_cosine = self.config['matching']['use_cosine_similarity']
    
    def _load_faiss_index(self):
        """Load existing FAISS index."""
        index_path = Path(self.config['data']['processed']['watchlist']) / "faiss_index.bin"
        
        if index_path.exists():
            try:
                self.faiss_index.load_index(str(index_path))
                print(f"Loaded FAISS index with {self.faiss_index.index.ntotal} entries")
            except Exception as e:
                print(f"Error loading FAISS index: {e}")
                self.faiss_index.create_index()
        else:
            self.faiss_index.create_index()
            print("Created new FAISS index")
    
    def process_frame(self, frame: np.ndarray, 
                     video_source: str,
                     frame_number: int,
                     timestamp: float) -> List[Dict]:
        """
        Process a single frame for face detection and recognition.
        
        Args:
            frame: Video frame
            video_source: Video source identifier
            frame_number: Frame number
            timestamp: Video timestamp
            
        Returns:
            List of detection results
        """
        results = []
        
        # Detect faces
        faces = self.face_extractor.extract_faces_from_image(frame)
        
        if not faces:
            return results
        
        # Process each detected face
        for face_data in faces:
            # Generate embedding
            embedding = self.embedding_generator.generate_embedding(face_data['face'])
            
            # Search in watchlist
            match_result = self._search_watchlist(embedding)
            
            # Create detection record
            detection = {
                'video_source': video_source,
                'frame_number': frame_number,
                'timestamp': timestamp,
                'bbox': face_data['bbox'],
                'detection_confidence': face_data['confidence'],
                'match': match_result
            }
            
            results.append(detection)
            
            # Save to database if significant match
            if match_result and match_result['confidence'] >= self.alert_confidence:
                self._save_detection(detection)
        
        return results
    
    def _search_watchlist(self, embedding: np.ndarray) -> Optional[Dict]:
        """
        Search embedding against watchlist.
        
        Returns:
            Match information or None
        """
        if self.faiss_index.index.ntotal == 0:
            return None
        
        try:
            # Search
            distances, indices, metadata_list = self.faiss_index.search(
                embedding.reshape(1, -1), k=1
            )
            
            distance = float(distances[0][0])
            metadata = metadata_list[0][0]
            
            # Check threshold
            if self.use_cosine:
                # Convert distance to similarity (for cosine)
                similarity = 1 - (distance ** 2) / 2
                is_match = similarity >= self.similarity_threshold
                confidence = similarity
            else:
                # Euclidean distance (lower is better)
                is_match = distance <= self.distance_threshold
                confidence = 1 / (1 + distance)  # Convert to 0-1 range
            
            if is_match and metadata:
                return {
                    'matched': True,
                    'person_name': metadata.get('name', 'Unknown'),
                    'person_id': metadata.get('id'),
                    'confidence': confidence,
                    'distance': distance
                }
        
        except Exception as e:
            print(f"Error in watchlist search: {e}")
        
        return None
    
    def _save_detection(self, detection: Dict):
        """Save detection to database."""
        try:
            with get_db_context() as db:
                # Get suspect from watchlist
                suspect = None
                if detection['match']:
                    person_name = detection['match']['person_name']
                    suspect = db.query(WatchlistEntry).filter(
                        WatchlistEntry.name == person_name
                    ).first()
                
                # Create detection record
                db_detection = Detection(
                    suspect_id=suspect.id if suspect else None,
                    video_source=detection['video_source'],
                    frame_number=detection['frame_number'],
                    timestamp=detection['timestamp'],
                    bbox_x1=detection['bbox'][0],
                    bbox_y1=detection['bbox'][1],
                    bbox_x2=detection['bbox'][2],
                    bbox_y2=detection['bbox'][3],
                    detection_confidence=detection['detection_confidence'],
                    match_confidence=detection['match']['confidence'] if detection['match'] else None,
                    match_distance=detection['match']['distance'] if detection['match'] else None,
                )
                
                db.add(db_detection)
                db.flush()
                
                # Create alert if high confidence
                if detection['match'] and detection['match']['confidence'] >= self.alert_confidence:
                    alert = Alert(
                        detection_id=db_detection.id,
                        alert_type='match',
                        severity=self._get_severity(suspect) if suspect else 'medium',
                        message=f"Suspect {detection['match']['person_name']} detected at {detection['timestamp']:.1f}s"
                    )
                    db.add(alert)
                
                db.commit()
        
        except Exception as e:
            print(f"Error saving detection: {e}")
    
    def _get_severity(self, suspect: WatchlistEntry) -> str:
        """Get alert severity based on suspect risk level."""
        risk_to_severity = {
            'low': 'low',
            'medium': 'medium',
            'high': 'high',
            'critical': 'critical'
        }
        return risk_to_severity.get(suspect.risk_level, 'medium')
    
    def add_to_watchlist(self, name: str, image_path: str, 
                        metadata: Optional[Dict] = None) -> bool:
        """
        Add person to watchlist.
        
        Args:
            name: Person name
            image_path: Path to reference image
            metadata: Additional metadata
            
        Returns:
            Success status
        """
        try:
            # Load image
            from PIL import Image
            image = Image.open(image_path).convert('RGB')
            
            # Generate embedding
            embedding = self.embedding_generator.generate_embedding(image)
            
            # Add to FAISS index
            meta = {'name': name, 'image_path': image_path}
            if metadata:
                meta.update(metadata)
            
            self.faiss_index.add_embeddings(
                embedding.reshape(1, -1),
                [meta]
            )
            
            # Save updated index
            index_path = Path(self.config['data']['processed']['watchlist']) / "faiss_index.bin"
            self.faiss_index.save_index(str(index_path))
            
            print(f"Added {name} to watchlist")
            return True
        
        except Exception as e:
            print(f"Error adding to watchlist: {e}")
            return False
    
    def remove_from_watchlist(self, name: str) -> bool:
        """Remove person from watchlist."""
        try:
            self.faiss_index.remove_by_name(name)
            
            # Save updated index
            index_path = Path(self.config['data']['processed']['watchlist']) / "faiss_index.bin"
            self.faiss_index.save_index(str(index_path))
            
            return True
        except Exception as e:
            print(f"Error removing from watchlist: {e}")
            return False
    
    def get_statistics(self) -> Dict:
        """Get system statistics."""
        stats = self.faiss_index.get_statistics()
        
        with get_db_context() as db:
            total_detections = db.query(Detection).count()
            total_alerts = db.query(Alert).count()
            unread_alerts = db.query(Alert).filter(Alert.is_read == False).count()
        
        stats.update({
            'total_detections': total_detections,
            'total_alerts': total_alerts,
            'unread_alerts': unread_alerts
        })
        
        return stats


if __name__ == "__main__":
    # Test recognition service
    service = RecognitionService()
    stats = service.get_statistics()
    print(f"Service statistics: {stats}")