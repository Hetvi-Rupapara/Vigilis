"""
Video Processor
Handles video loading, frame extraction, and processing for CCTV footage.
"""
import cv2
import numpy as np
from pathlib import Path
from typing import Generator, Tuple, Optional
import yaml
from tqdm import tqdm


class VideoProcessor:
    """Process video files and streams for face detection."""
    
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.target_fps = self.config['video']['fps']
        self.frame_skip = self.config['video']['frame_skip']
        self.resize_width = self.config['video']['resize_width']
        self.resize_height = self.config['video']['resize_height']
        self.buffer_size = self.config['video']['buffer_size']
        
        self.cctv_path = Path(self.config['data']['raw']['cctv_videos'])
    
    def get_video_files(self, extensions: list = ['.mp4', '.avi', '.mov']) -> list:
        """Get all video files in CCTV directory."""
        if not self.cctv_path.exists():
            raise FileNotFoundError(f"CCTV directory not found: {self.cctv_path}")
        
        video_files = []
        for ext in extensions:
            video_files.extend(self.cctv_path.rglob(f"*{ext}"))
        
        return [str(f) for f in video_files]
    
    def get_video_info(self, video_path: str) -> dict:
        """
        Get video metadata.
        
        Returns:
            Dict with fps, frame_count, width, height, duration
        """
        cap = cv2.VideoCapture(video_path)
        
        info = {
            'fps': cap.get(cv2.CAP_PROP_FPS),
            'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        }
        
        info['duration'] = info['frame_count'] / info['fps'] if info['fps'] > 0 else 0
        
        cap.release()
        return info
    
    def read_frames(self, video_path: str, 
                   resize: bool = True,
                   show_progress: bool = True) -> Generator[Tuple[np.ndarray, int, float], None, None]:
        """
        Read frames from video file.
        
        Args:
            video_path: Path to video file
            resize: Whether to resize frames
            show_progress: Show progress bar
            
        Yields:
            Tuple of (frame, frame_number, timestamp)
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        frame_num = 0
        processed_frames = 0
        
        pbar = tqdm(total=total_frames, desc="Processing video") if show_progress else None
        
        while True:
            ret, frame = cap.read()
            
            if not ret:
                break
            
            # Skip frames if needed
            if frame_num % self.frame_skip == 0:
                if resize:
                    frame = cv2.resize(frame, 
                                     (self.resize_width, self.resize_height),
                                     interpolation=cv2.INTER_LANCZOS4)
                
                timestamp = frame_num / fps if fps > 0 else 0
                yield frame, frame_num, timestamp
                processed_frames += 1
            
            frame_num += 1
            
            if pbar:
                pbar.update(1)
        
        cap.release()
        if pbar:
            pbar.close()
        
        print(f"Processed {processed_frames}/{total_frames} frames")
    
    def extract_frame_at_time(self, video_path: str, 
                             timestamp: float,
                             resize: bool = True) -> Optional[np.ndarray]:
        """
        Extract a specific frame at given timestamp.
        
        Args:
            video_path: Path to video
            timestamp: Time in seconds
            resize: Whether to resize frame
            
        Returns:
            Frame at timestamp or None
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            return None
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_num = int(timestamp * fps)
        
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        
        cap.release()
        
        if ret:
            if resize:
                frame = cv2.resize(frame, 
                                 (self.resize_width, self.resize_height),
                                 interpolation=cv2.INTER_LANCZOS4)
            return frame
        
        return None
    
    def save_frame(self, frame: np.ndarray, output_path: str):
        """Save a frame to disk."""
        cv2.imwrite(output_path, frame)
    
    def create_video_from_frames(self, frames: list, 
                                 output_path: str,
                                 fps: float = 30.0):
        """
        Create video from list of frames.
        
        Args:
            frames: List of frames (numpy arrays)
            output_path: Output video path
            fps: Frame rate
        """
        if not frames:
            print("No frames to save")
            return
        
        height, width = frames[0].shape[:2]
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        for frame in tqdm(frames, desc="Writing video"):
            out.write(frame)
        
        out.release()
        print(f"Video saved to {output_path}")
    
    def stream_video(self, video_path: str) -> Generator[np.ndarray, None, None]:
        """
        Stream video frames (for real-time processing).
        
        Yields:
            Video frames
        """
        cap = cv2.VideoCapture(video_path)
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            if self.frame_skip > 1:
                # Skip frames to match target FPS
                for _ in range(self.frame_skip - 1):
                    cap.read()
            
            yield frame
        
        cap.release()
    
    def extract_thumbnails(self, video_path: str, 
                          num_thumbnails: int = 10,
                          output_dir: Optional[str] = None) -> list:
        """
        Extract evenly spaced thumbnails from video.
        
        Args:
            video_path: Path to video
            num_thumbnails: Number of thumbnails to extract
            output_dir: Directory to save thumbnails (optional)
            
        Returns:
            List of thumbnail frames
        """
        info = self.get_video_info(video_path)
        total_frames = info['frame_count']
        
        # Calculate frame indices
        indices = np.linspace(0, total_frames - 1, num_thumbnails, dtype=int)
        
        thumbnails = []
        cap = cv2.VideoCapture(video_path)
        
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            
            if ret:
                thumbnails.append(frame)
                
                if output_dir:
                    Path(output_dir).mkdir(parents=True, exist_ok=True)
                    output_path = Path(output_dir) / f"thumbnail_{idx:06d}.jpg"
                    cv2.imwrite(str(output_path), frame)
        
        cap.release()
        return thumbnails


if __name__ == "__main__":
    processor = VideoProcessor()
    
    # Get all video files
    videos = processor.get_video_files()
    print(f"Found {len(videos)} video files")
    
    if videos:
        # Process first video
        video_path = videos[0]
        info = processor.get_video_info(video_path)
        print(f"Video info: {info}")
        
        # Extract thumbnails
        thumbnails = processor.extract_thumbnails(video_path, num_thumbnails=5)
        print(f"Extracted {len(thumbnails)} thumbnails")