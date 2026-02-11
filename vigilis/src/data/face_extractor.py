"""
Face Extractor using YOLOv8
Detects and extracts faces from images and video frames.
"""
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Optional
import yaml
from ultralytics import YOLO
import torch


class FaceExtractor:
    """Extract faces from images/videos using YOLOv8."""
    
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.model_path = self.config['data']['models']['yolo']
        self.conf_threshold = self.config['model']['yolo']['conf_threshold']
        self.iou_threshold = self.config['model']['yolo']['iou_threshold']
        self.img_size = self.config['model']['yolo']['img_size']
        
        self.min_face_size = self.config['detection']['min_face_size']
        self.max_face_size = self.config['detection']['max_face_size']
        self.padding = self.config['detection']['padding']
        
        # Load YOLOv8 model
        self._load_model()
    
    def _load_model(self):
        """Load YOLOv8 face detection model."""
        try:
            # Try loading custom face model
            self.model = YOLO(self.model_path)
        except:
            # Fallback to regular YOLOv8n for person detection
            print("Custom face model not found, using YOLOv8n")
            self.model = YOLO('yolov8n.pt')
        
        # Set device
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.model.to(device)
        print(f"YOLOv8 model loaded on {device}")
    
    def detect_faces(self, image: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        """
        Detect faces in an image.
        
        Args:
            image: Input image (BGR format)
            
        Returns:
            List of (x1, y1, x2, y2, confidence) tuples
        """
        results = self.model(image, 
                           conf=self.conf_threshold,
                           iou=self.iou_threshold,
                           imgsz=self.img_size,
                           verbose=False)
        
        faces = []
        
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Get bounding box coordinates
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                conf = float(box.conf[0])
                
                # Filter by face size
                width = x2 - x1
                height = y2 - y1
                
                if (self.min_face_size <= width <= self.max_face_size and 
                    self.min_face_size <= height <= self.max_face_size):
                    faces.append((x1, y1, x2, y2, conf))
        
        return faces
    
    def extract_face_roi(self, image: np.ndarray, 
                        bbox: Tuple[int, int, int, int],
                        target_size: Tuple[int, int] = (112, 112)) -> np.ndarray:
        """
        Extract face ROI with padding.
        
        Args:
            image: Input image
            bbox: Bounding box (x1, y1, x2, y2)
            target_size: Output size (width, height)
            
        Returns:
            Cropped and resized face image
        """
        x1, y1, x2, y2 = bbox
        h, w = image.shape[:2]
        
        # Add padding
        width = x2 - x1
        height = y2 - y1
        pad_w = int(width * self.padding)
        pad_h = int(height * self.padding)
        
        # Ensure coordinates are within image bounds
        x1 = max(0, x1 - pad_w)
        y1 = max(0, y1 - pad_h)
        x2 = min(w, x2 + pad_w)
        y2 = min(h, y2 + pad_h)
        
        # Extract and resize face
        face = image[y1:y2, x1:x2]
        
        if face.size == 0:
            return None
        
        face_resized = cv2.resize(face, target_size, interpolation=cv2.INTER_LANCZOS4)
        return face_resized
    
    def extract_faces_from_image(self, image: np.ndarray, 
                                target_size: Tuple[int, int] = (112, 112)) -> List[dict]:
        """
        Detect and extract all faces from an image.
        
        Args:
            image: Input image
            target_size: Output face size
            
        Returns:
            List of dicts with 'face', 'bbox', 'confidence'
        """
        faces_data = []
        
        # Detect faces
        detections = self.detect_faces(image)
        
        # Extract each face
        for x1, y1, x2, y2, conf in detections:
            face = self.extract_face_roi(image, (x1, y1, x2, y2), target_size)
            
            if face is not None:
                faces_data.append({
                    'face': face,
                    'bbox': (x1, y1, x2, y2),
                    'confidence': conf
                })
        
        return faces_data
    
    def draw_detections(self, image: np.ndarray, 
                       detections: List[Tuple[int, int, int, int, float]],
                       labels: Optional[List[str]] = None) -> np.ndarray:
        """
        Draw bounding boxes on image.
        
        Args:
            image: Input image
            detections: List of (x1, y1, x2, y2, conf)
            labels: Optional list of labels for each detection
            
        Returns:
            Image with drawn boxes
        """
        img_copy = image.copy()
        
        for idx, (x1, y1, x2, y2, conf) in enumerate(detections):
            # Draw box
            cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label
            label = labels[idx] if labels and idx < len(labels) else f"Face {conf:.2f}"
            
            # Get text size for background
            (text_width, text_height), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
            )
            
            # Draw background rectangle
            cv2.rectangle(img_copy, 
                         (x1, y1 - text_height - 10),
                         (x1 + text_width, y1),
                         (0, 255, 0), -1)
            
            # Draw text
            cv2.putText(img_copy, label, (x1, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        
        return img_copy
    
    def process_video_frame(self, frame: np.ndarray) -> List[dict]:
        """
        Process a single video frame.
        
        Args:
            frame: Video frame (BGR)
            
        Returns:
            List of detected faces with metadata
        """
        return self.extract_faces_from_image(frame)


if __name__ == "__main__":
    # Test face extractor
    extractor = FaceExtractor()
    
    # Test with sample image
    test_image = cv2.imread("test.jpg")
    
    if test_image is not None:
        faces = extractor.extract_faces_from_image(test_image)
        print(f"Detected {len(faces)} faces")
        
        # Draw detections
        detections = [(f['bbox'][0], f['bbox'][1], f['bbox'][2], f['bbox'][3], f['confidence']) 
                     for f in faces]
        result = extractor.draw_detections(test_image, detections)
        
        cv2.imwrite("output.jpg", result)
        print("Saved output.jpg")