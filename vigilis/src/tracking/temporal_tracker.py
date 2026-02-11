"""
Temporal Tracker
Track faces across video frames for improved recognition accuracy.
"""
import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import deque
import yaml


class Track:
    """Represents a single face track across frames."""
    
    def __init__(self, track_id: int, bbox: Tuple[int, int, int, int], 
                 embedding: np.ndarray, frame_num: int):
        self.track_id = track_id
        self.bboxes = deque(maxlen=30)  # Keep last 30 bboxes
        self.embeddings = deque(maxlen=10)  # Keep last 10 embeddings
        self.frame_numbers = deque(maxlen=30)
        
        self.bboxes.append(bbox)
        self.embeddings.append(embedding)
        self.frame_numbers.append(frame_num)
        
        self.last_seen = frame_num
        self.hits = 1  # Number of times detected
        self.age = 0  # Frames since creation
        self.time_since_update = 0  # Frames since last detection
        
        self.identity = None  # Assigned identity from watchlist
        self.identity_confidence = 0.0
    
    def update(self, bbox: Tuple[int, int, int, int], 
              embedding: np.ndarray, frame_num: int):
        """Update track with new detection."""
        self.bboxes.append(bbox)
        self.embeddings.append(embedding)
        self.frame_numbers.append(frame_num)
        
        self.last_seen = frame_num
        self.hits += 1
        self.time_since_update = 0
    
    def predict_bbox(self) -> Tuple[int, int, int, int]:
        """Predict next bounding box location (simple motion model)."""
        if len(self.bboxes) < 2:
            return self.bboxes[-1]
        
        # Simple linear prediction
        last_bbox = np.array(self.bboxes[-1])
        prev_bbox = np.array(self.bboxes[-2])
        
        velocity = last_bbox - prev_bbox
        predicted = last_bbox + velocity
        
        return tuple(predicted.astype(int))
    
    def get_average_embedding(self) -> np.ndarray:
        """Get average embedding from track history."""
        if not self.embeddings:
            return None
        
        embeddings = np.array(list(self.embeddings))
        avg_embedding = np.mean(embeddings, axis=0)
        
        # Normalize
        return avg_embedding / (np.linalg.norm(avg_embedding) + 1e-8)
    
    def is_confirmed(self, min_hits: int = 3) -> bool:
        """Check if track is confirmed (has enough detections)."""
        return self.hits >= min_hits
    
    def mark_missed(self):
        """Mark that track was not detected in current frame."""
        self.time_since_update += 1
        self.age += 1


class TemporalTracker:
    """Track faces across video frames."""
    
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.max_age = self.config['tracking']['max_age']
        self.min_hits = self.config['tracking']['min_hits']
        self.iou_threshold = self.config['tracking']['iou_threshold']
        
        self.tracks: List[Track] = []
        self.next_track_id = 0
        self.frame_count = 0
    
    def update(self, detections: List[Dict], frame_num: int) -> List[Track]:
        """
        Update tracks with new detections.
        
        Args:
            detections: List of detection dicts with 'bbox' and 'embedding'
            frame_num: Current frame number
            
        Returns:
            List of active tracks
        """
        self.frame_count = frame_num
        
        # Predict new locations for existing tracks
        for track in self.tracks:
            track.age += 1
        
        # Match detections to existing tracks
        if detections and self.tracks:
            matched, unmatched_dets, unmatched_tracks = self._match_detections(detections)
            
            # Update matched tracks
            for det_idx, track_idx in matched:
                self.tracks[track_idx].update(
                    detections[det_idx]['bbox'],
                    detections[det_idx]['embedding'],
                    frame_num
                )
            
            # Mark unmatched tracks as missed
            for track_idx in unmatched_tracks:
                self.tracks[track_idx].mark_missed()
            
            # Create new tracks for unmatched detections
            for det_idx in unmatched_dets:
                self._create_track(detections[det_idx], frame_num)
        
        elif detections:
            # No existing tracks, create new ones
            for detection in detections:
                self._create_track(detection, frame_num)
        
        else:
            # No detections, mark all tracks as missed
            for track in self.tracks:
                track.mark_missed()
        
        # Remove dead tracks
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]
        
        # Return confirmed tracks
        return [t for t in self.tracks if t.is_confirmed(self.min_hits)]
    
    def _match_detections(self, detections: List[Dict]) -> Tuple[List, List, List]:
        """
        Match detections to existing tracks using IoU and embedding similarity.
        
        Returns:
            (matched_pairs, unmatched_detections, unmatched_tracks)
        """
        if not self.tracks or not detections:
            return [], list(range(len(detections))), list(range(len(self.tracks)))
        
        # Compute IoU matrix
        iou_matrix = np.zeros((len(detections), len(self.tracks)))
        
        for d, det in enumerate(detections):
            for t, track in enumerate(self.tracks):
                predicted_bbox = track.predict_bbox()
                iou_matrix[d, t] = self._compute_iou(det['bbox'], predicted_bbox)
        
        # Greedy matching based on IoU
        matched_pairs = []
        unmatched_dets = list(range(len(detections)))
        unmatched_tracks = list(range(len(self.tracks)))
        
        # Match in order of highest IoU
        while iou_matrix.size > 0:
            max_iou_idx = np.unravel_index(iou_matrix.argmax(), iou_matrix.shape)
            max_iou = iou_matrix[max_iou_idx]
            
            if max_iou < self.iou_threshold:
                break
            
            det_idx, track_idx = max_iou_idx
            
            # Map to original indices
            det_idx_orig = unmatched_dets[det_idx]
            track_idx_orig = unmatched_tracks[track_idx]
            
            matched_pairs.append((det_idx_orig, track_idx_orig))
            
            # Remove matched from unmatched lists
            unmatched_dets.pop(det_idx)
            unmatched_tracks.pop(track_idx)
            
            # Remove row and column from IoU matrix
            iou_matrix = np.delete(iou_matrix, det_idx, axis=0)
            iou_matrix = np.delete(iou_matrix, track_idx, axis=1)
        
        return matched_pairs, unmatched_dets, unmatched_tracks
    
    def _compute_iou(self, bbox1: Tuple[int, int, int, int],
                     bbox2: Tuple[int, int, int, int]) -> float:
        """Compute Intersection over Union of two bboxes."""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        
        # Compute intersection
        x1_i = max(x1_1, x1_2)
        y1_i = max(y1_1, y1_2)
        x2_i = min(x2_1, x2_2)
        y2_i = min(y2_1, y2_2)
        
        if x2_i < x1_i or y2_i < y1_i:
            return 0.0
        
        intersection = (x2_i - x1_i) * (y2_i - y1_i)
        
        # Compute union
        area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
        area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0.0
    
    def _create_track(self, detection: Dict, frame_num: int):
        """Create new track from detection."""
        track = Track(
            self.next_track_id,
            detection['bbox'],
            detection['embedding'],
            frame_num
        )
        
        self.tracks.append(track)
        self.next_track_id += 1
    
    def get_track_by_id(self, track_id: int) -> Optional[Track]:
        """Get track by ID."""
        for track in self.tracks:
            if track.track_id == track_id:
                return track
        return None
    
    def reset(self):
        """Reset tracker state."""
        self.tracks = []
        self.next_track_id = 0
        self.frame_count = 0


if __name__ == "__main__":
    # Test tracker
    tracker = TemporalTracker()
    
    # Simulate detections
    for frame in range(10):
        detections = [
            {
                'bbox': (100 + frame * 5, 100, 200 + frame * 5, 200),
                'embedding': np.random.randn(512)
            }
        ]
        
        tracks = tracker.update(detections, frame)
        print(f"Frame {frame}: {len(tracks)} confirmed tracks")
    
    print(f"Total tracks created: {tracker.next_track_id}")