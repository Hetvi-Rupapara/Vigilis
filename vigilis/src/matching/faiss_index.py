"""
FAISS Index Manager
Manages FAISS vector database for fast face matching.
"""
import faiss
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import yaml
import pickle


class FAISSIndex:
    """FAISS index for efficient similarity search."""
    
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.dimension = self.config['model']['faiss']['dimension']
        self.index_type = self.config['model']['faiss']['index_type']
        
        self.index = None
        self.id_to_metadata = {}  # Maps index ID to metadata
        self.metadata_to_id = {}  # Maps metadata back to index ID
        
    def create_index(self, index_type: Optional[str] = None):
        """
        Create a new FAISS index.
        
        Args:
            index_type: Type of index ('IndexFlatL2', 'IndexIVFFlat', 'IndexHNSWFlat')
        """
        if index_type is None:
            index_type = self.index_type
        
        if index_type == 'IndexFlatL2':
            # Exact L2 distance search (most accurate, slower for large datasets)
            self.index = faiss.IndexFlatL2(self.dimension)
            
        elif index_type == 'IndexFlatIP':
            # Exact inner product (cosine similarity)
            self.index = faiss.IndexFlatIP(self.dimension)
            
        elif index_type == 'IndexIVFFlat':
            # Inverted file with exact post-verification
            nlist = self.config['model']['faiss'].get('nlist', 100)
            quantizer = faiss.IndexFlatL2(self.dimension)
            self.index = faiss.IndexIVFFlat(quantizer, self.dimension, nlist)
            
        elif index_type == 'IndexHNSWFlat':
            # Hierarchical Navigable Small World graph
            self.index = faiss.IndexHNSWFlat(self.dimension, 32)
            
        else:
            raise ValueError(f"Unknown index type: {index_type}")
        
        print(f"Created FAISS index: {index_type}")
    
    def train_index(self, embeddings: np.ndarray):
        """
        Train index (required for some index types like IVF).
        
        Args:
            embeddings: Training embeddings (N x dimension)
        """
        if hasattr(self.index, 'train'):
            print("Training FAISS index...")
            self.index.train(embeddings.astype(np.float32))
            print("Index trained")
    
    def add_embeddings(self, embeddings: np.ndarray, 
                      metadata: List[Dict],
                      normalize: bool = True):
        """
        Add embeddings to index.
        
        Args:
            embeddings: Face embeddings (N x dimension)
            metadata: List of metadata dicts (e.g., {'name': 'John', 'image_path': '...'})
            normalize: Whether to L2 normalize embeddings
        """
        if self.index is None:
            self.create_index()
        
        # Normalize if needed (for cosine similarity)
        if normalize:
            embeddings = self._normalize_embeddings(embeddings)
        
        # Convert to float32
        embeddings = embeddings.astype(np.float32)
        
        # Get current count
        current_count = self.index.ntotal
        
        # Add to index
        self.index.add(embeddings)
        
        # Store metadata
        for i, meta in enumerate(metadata):
            idx = current_count + i
            self.id_to_metadata[idx] = meta
            
            # Create reverse mapping if name exists
            if 'name' in meta:
                if meta['name'] not in self.metadata_to_id:
                    self.metadata_to_id[meta['name']] = []
                self.metadata_to_id[meta['name']].append(idx)
        
        print(f"Added {len(embeddings)} embeddings. Total: {self.index.ntotal}")
    
    def search(self, query_embeddings: np.ndarray, 
              k: int = 5,
              normalize: bool = True) -> Tuple[np.ndarray, np.ndarray, List[List[Dict]]]:
        """
        Search for similar faces.
        
        Args:
            query_embeddings: Query embeddings (N x dimension)
            k: Number of nearest neighbors
            normalize: Whether to normalize query embeddings
            
        Returns:
            Tuple of (distances, indices, metadata_list)
        """
        if self.index is None or self.index.ntotal == 0:
            raise ValueError("Index is empty. Add embeddings first.")
        
        # Ensure 2D array
        if query_embeddings.ndim == 1:
            query_embeddings = query_embeddings.reshape(1, -1)
        
        # Normalize if needed
        if normalize:
            query_embeddings = self._normalize_embeddings(query_embeddings)
        
        # Convert to float32
        query_embeddings = query_embeddings.astype(np.float32)
        
        # Set nprobe for IVF indexes
        if hasattr(self.index, 'nprobe'):
            self.index.nprobe = self.config['model']['faiss'].get('nprobe', 10)
        
        # Search
        distances, indices = self.index.search(query_embeddings, k)
        
        # Retrieve metadata
        metadata_list = []
        for idx_list in indices:
            meta_list = []
            for idx in idx_list:
                if idx != -1 and idx in self.id_to_metadata:
                    meta_list.append(self.id_to_metadata[idx])
                else:
                    meta_list.append(None)
            metadata_list.append(meta_list)
        
        return distances, indices, metadata_list
    
    def search_by_threshold(self, query_embeddings: np.ndarray,
                           threshold: float,
                           max_results: int = 100,
                           normalize: bool = True) -> List[List[Tuple[float, Dict]]]:
        """
        Search for faces within a distance threshold.
        
        Args:
            query_embeddings: Query embeddings
            threshold: Distance threshold
            max_results: Maximum results per query
            normalize: Whether to normalize
            
        Returns:
            List of [(distance, metadata), ...] for each query
        """
        distances, indices, metadata_list = self.search(
            query_embeddings, k=min(max_results, self.index.ntotal), normalize=normalize
        )
        
        results = []
        for dist_list, meta_list in zip(distances, metadata_list):
            matches = []
            for dist, meta in zip(dist_list, meta_list):
                if dist <= threshold and meta is not None:
                    matches.append((float(dist), meta))
            results.append(matches)
        
        return results
    
    def _normalize_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """L2 normalize embeddings."""
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / (norms + 1e-8)
    
    def remove_by_name(self, name: str):
        """
        Remove all embeddings for a person.
        Note: This requires rebuilding the index.
        """
        if name not in self.metadata_to_id:
            print(f"Name '{name}' not found in index")
            return
        
        # Get indices to remove
        indices_to_remove = set(self.metadata_to_id[name])
        
        # Get all embeddings except those to remove
        all_embeddings = []
        new_metadata = []
        
        for idx in range(self.index.ntotal):
            if idx not in indices_to_remove:
                # Reconstruct embedding
                emb = self.index.reconstruct(int(idx))
                all_embeddings.append(emb)
                new_metadata.append(self.id_to_metadata[idx])
        
        # Rebuild index
        self.create_index()
        if all_embeddings:
            all_embeddings = np.array(all_embeddings)
            self.add_embeddings(all_embeddings, new_metadata, normalize=False)
        
        print(f"Removed {len(indices_to_remove)} embeddings for '{name}'")
    
    def save_index(self, filepath: str):
        """Save index and metadata to disk."""
        # Save FAISS index
        faiss.write_index(self.index, filepath)
        
        # Save metadata
        metadata_path = filepath + ".metadata"
        with open(metadata_path, 'wb') as f:
            pickle.dump({
                'id_to_metadata': self.id_to_metadata,
                'metadata_to_id': self.metadata_to_id
            }, f)
        
        print(f"Saved index to {filepath}")
    
    def load_index(self, filepath: str):
        """Load index and metadata from disk."""
        # Load FAISS index
        self.index = faiss.read_index(filepath)
        
        # Load metadata
        metadata_path = filepath + ".metadata"
        with open(metadata_path, 'rb') as f:
            data = pickle.load(f)
            self.id_to_metadata = data['id_to_metadata']
            self.metadata_to_id = data['metadata_to_id']
        
        print(f"Loaded index with {self.index.ntotal} embeddings")
    
    def get_statistics(self) -> Dict:
        """Get index statistics."""
        stats = {
            'total_embeddings': self.index.ntotal if self.index else 0,
            'dimension': self.dimension,
            'unique_identities': len(self.metadata_to_id),
            'index_type': self.index_type
        }
        return stats


if __name__ == "__main__":
    # Test FAISS index
    faiss_index = FAISSIndex()
    faiss_index.create_index('IndexFlatL2')
    
    # Create test embeddings
    test_embeddings = np.random.randn(100, 512).astype(np.float32)
    test_metadata = [{'name': f'person_{i % 10}', 'id': i} for i in range(100)]
    
    # Add to index
    faiss_index.add_embeddings(test_embeddings, test_metadata)
    
    # Search
    query = np.random.randn(1, 512).astype(np.float32)
    distances, indices, metadata = faiss_index.search(query, k=5)
    
    print(f"Search results:")
    print(f"Distances: {distances[0]}")
    print(f"Metadata: {metadata[0]}")
    
    # Get statistics
    stats = faiss_index.get_statistics()
    print(f"Index statistics: {stats}") 