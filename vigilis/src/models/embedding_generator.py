"""
Embedding Generator
Generates face embeddings using pretrained InceptionResnetV1 (facenet-pytorch).
"""
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from typing import List, Union
import yaml
from PIL import Image
from torchvision import transforms
from tqdm import tqdm

from facenet_pytorch import InceptionResnetV1


class EmbeddingGenerator:
    """Generate face embeddings using pretrained InceptionResnetV1 (VGGFace2)."""

    def __init__(self, config_path: str = "config.yaml", model_path: str = None):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.embedding_size = 512
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # InceptionResnetV1 expects 160x160 RGB, normalised to [-1, 1]
        self.transform = transforms.Compose([
            transforms.Resize((160, 160)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])

        self.model = self._load_model()

    def _load_model(self):
        """Load pretrained InceptionResnetV1 (VGGFace2)."""
        model = InceptionResnetV1(pretrained='vggface2').eval().to(self.device)
        print(f"Pretrained InceptionResnetV1 (VGGFace2) loaded on {self.device}")
        return model
    
    def preprocess_image(self, image: Union[np.ndarray, Image.Image]) -> torch.Tensor:
        """
        Preprocess image for model input.
        
        Args:
            image: Input image (numpy array or PIL Image)
            
        Returns:
            Preprocessed tensor
        """
        if isinstance(image, np.ndarray):
            # Convert BGR to RGB if needed
            if len(image.shape) == 3 and image.shape[2] == 3:
                image = Image.fromarray(image[:, :, ::-1])
            else:
                image = Image.fromarray(image)
        
        return self.transform(image)
    
    def generate_embedding(self, image: Union[np.ndarray, Image.Image, torch.Tensor]) -> np.ndarray:
        """
        Generate embedding for a single image.
        
        Args:
            image: Input image
            
        Returns:
            Face embedding (numpy array)
        """
        with torch.no_grad():
            # Preprocess
            if not isinstance(image, torch.Tensor):
                image_tensor = self.preprocess_image(image)
            else:
                image_tensor = image
            
            # Add batch dimension
            if image_tensor.dim() == 3:
                image_tensor = image_tensor.unsqueeze(0)
            
            # Move to device
            image_tensor = image_tensor.to(self.device)
            
            # Generate embedding
            embedding = self.model(image_tensor)
            
            # Convert to numpy
            embedding = embedding.cpu().numpy().flatten()
            
        return embedding
    
    def generate_embeddings_batch(self, images: List[Union[np.ndarray, Image.Image]],
                                  batch_size: int = 16) -> np.ndarray:
        """
        Generate embeddings for multiple images in batches.
        
        Args:
            images: List of images
            batch_size: Batch size for processing
            
        Returns:
            Array of embeddings (N x embedding_size)
        """
        embeddings = []
        
        # Process in batches
        for i in tqdm(range(0, len(images), batch_size), desc="Generating embeddings"):
            batch = images[i:i + batch_size]
            
            # Preprocess batch
            batch_tensors = []
            for img in batch:
                try:
                    tensor = self.preprocess_image(img)
                    batch_tensors.append(tensor)
                except Exception as e:
                    print(f"Error preprocessing image: {e}")
                    continue
            
            if not batch_tensors:
                continue
            
            # Stack into batch
            batch_tensor = torch.stack(batch_tensors).to(self.device)
            
            # Generate embeddings
            with torch.no_grad():
                batch_embeddings = self.model(batch_tensor)
                embeddings.append(batch_embeddings.cpu().numpy())
        
        if embeddings:
            return np.vstack(embeddings)
        else:
            return np.array([])
    
    def generate_embeddings_from_paths(self, image_paths: List[str],
                                      batch_size: int = 16) -> np.ndarray:
        """
        Generate embeddings from image file paths.
        
        Args:
            image_paths: List of image file paths
            batch_size: Batch size
            
        Returns:
            Array of embeddings
        """
        embeddings = []
        valid_paths = []
        
        for i in tqdm(range(0, len(image_paths), batch_size), desc="Loading images"):
            batch_paths = image_paths[i:i + batch_size]
            batch_images = []
            
            for path in batch_paths:
                try:
                    img = Image.open(path).convert('RGB')
                    batch_images.append(img)
                    valid_paths.append(path)
                except Exception as e:
                    print(f"Error loading {path}: {e}")
                    continue
            
            if batch_images:
                batch_embeddings = self.generate_embeddings_batch(batch_images, batch_size)
                embeddings.append(batch_embeddings)
        
        if embeddings:
            all_embeddings = np.vstack(embeddings)
            print(f"Generated {len(all_embeddings)} embeddings from {len(valid_paths)} images")
            return all_embeddings, valid_paths
        else:
            return np.array([]), []
    
    def save_embeddings(self, embeddings: np.ndarray, 
                       metadata: dict,
                       output_path: str):
        """
        Save embeddings with metadata.
        
        Args:
            embeddings: Embedding array
            metadata: Dictionary with metadata (e.g., image paths, labels)
            output_path: Output file path
        """
        data = {
            'embeddings': embeddings,
            'metadata': metadata
        }
        
        np.save(output_path, data)
        print(f"Saved embeddings to {output_path}")
    
    def load_embeddings(self, input_path: str):
        """Load saved embeddings."""
        data = np.load(input_path, allow_pickle=True).item()
        return data['embeddings'], data['metadata']
    
    def compute_similarity(self, embedding1: np.ndarray, 
                          embedding2: np.ndarray,
                          metric: str = 'cosine') -> float:
        """
        Compute similarity between two embeddings.
        
        Args:
            embedding1: First embedding
            embedding2: Second embedding
            metric: Similarity metric ('cosine' or 'euclidean')
            
        Returns:
            Similarity score
        """
        if metric == 'cosine':
            # Cosine similarity (higher is more similar)
            similarity = np.dot(embedding1, embedding2) / (
                np.linalg.norm(embedding1) * np.linalg.norm(embedding2)
            )
            return similarity
        elif metric == 'euclidean':
            # Euclidean distance (lower is more similar)
            distance = np.linalg.norm(embedding1 - embedding2)
            return distance
        else:
            raise ValueError(f"Unknown metric: {metric}")


if __name__ == "__main__":
    # Test embedding generator
    generator = EmbeddingGenerator()
    
    # Test with random image
    test_image = np.random.randint(0, 255, (112, 112, 3), dtype=np.uint8)
    
    embedding = generator.generate_embedding(test_image)
    print(f"Generated embedding shape: {embedding.shape}")
    print(f"Embedding norm: {np.linalg.norm(embedding)}")
    
    # Test similarity
    embedding2 = generator.generate_embedding(test_image)
    similarity = generator.compute_similarity(embedding, embedding2)
    print(f"Similarity (same image): {similarity}")