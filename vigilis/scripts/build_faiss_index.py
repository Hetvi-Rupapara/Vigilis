"""
Build FAISS Index Script
Create FAISS index from LFW watchlist for fast face matching.
"""
import sys
from pathlib import Path
import argparse
import yaml
import numpy as np
from tqdm import tqdm

# Add parent to path
sys.path.append(str(Path(__file__).parent.parent))

from src.data.lfw_processor import LFWProcessor
from src.models.embedding_generator import EmbeddingGenerator
from src.matching.faiss_index import FAISSIndex
from backend.database.db import get_db_context
from backend.database.models import WatchlistEntry


def main(args):
    """Main function."""
    
    print("""
    ╔════════════════════════════════════════════════════════════╗
    ║              Build FAISS Index for Watchlist              ║
    ╚════════════════════════════════════════════════════════════╝
    """)
    
    # Load config
    with open("config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    # Initialize components
    print("\n" + "="*60)
    print("Initializing Components...")
    print("="*60)
    
    processor = LFWProcessor()
    embedding_generator = EmbeddingGenerator()
    faiss_index = FAISSIndex()
    
    # Load or create watchlist
    watchlist_path = Path(config['data']['processed']['watchlist']) / "watchlist.npy"
    
    if watchlist_path.exists() and not args.rebuild:
        print(f"Loading existing watchlist from {watchlist_path}")
        watchlist = np.load(watchlist_path, allow_pickle=True).item()
    else:
        print("Creating new watchlist from LFW dataset...")
        
        # Load full LFW dataset
        dataset = processor.load_dataset(min_images_per_person=2)
        
        # Create watchlist
        watchlist = processor.create_watchlist(dataset, num_suspects=args.watchlist_size)
    
    print(f"Watchlist size: {len(watchlist)} identities")
    
    # Generate embeddings for watchlist
    print("\n" + "="*60)
    print("Generating Embeddings...")
    print("="*60)
    
    all_embeddings = []
    all_metadata = []
    
    for person_name, image_paths in tqdm(watchlist.items(), desc="Processing identities"):
        # Take first image as reference (or all images for better accuracy)
        num_images = min(args.images_per_person, len(image_paths))
        
        for img_path in image_paths[:num_images]:
            try:
                # Generate embedding
                from PIL import Image
                image = Image.open(img_path).convert('RGB')
                embedding = embedding_generator.generate_embedding(image)
                
                all_embeddings.append(embedding)
                all_metadata.append({
                    'name': person_name,
                    'image_path': img_path
                })
                
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                continue
    
    print(f"\nGenerated {len(all_embeddings)} embeddings from {len(watchlist)} identities")
    
    if not all_embeddings:
        print("❌ No embeddings generated. Exiting.")
        return
    
    # Convert to numpy array
    embeddings_array = np.array(all_embeddings)
    
    # Create FAISS index
    print("\n" + "="*60)
    print("Building FAISS Index...")
    print("="*60)
    
    faiss_index.create_index(args.index_type)
    
    # Train index if needed (for IVF types)
    if 'IVF' in args.index_type:
        faiss_index.train_index(embeddings_array)
    
    # Add embeddings
    faiss_index.add_embeddings(embeddings_array, all_metadata, normalize=True)
    
    # Save index
    output_path = Path(config['data']['processed']['watchlist']) / "faiss_index.bin"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    faiss_index.save_index(str(output_path))
    
    print(f"✓ FAISS index saved to {output_path}")
    
    # Update database
    if args.update_db:
        print("\n" + "="*60)
        print("Updating Database...")
        print("="*60)
        
        with get_db_context() as db:
            # Clear existing watchlist (optional)
            if args.clear_db:
                db.query(WatchlistEntry).delete()
                print("Cleared existing watchlist from database")
            
            # Add watchlist entries
            for person_name in watchlist.keys():
                # Check if already exists
                existing = db.query(WatchlistEntry).filter(
                    WatchlistEntry.name == person_name
                ).first()
                
                if not existing:
                    entry = WatchlistEntry(
                        name=person_name,
                        risk_level='medium',
                        description=f'Generated from LFW dataset'
                    )
                    db.add(entry)
            
            db.commit()
            
            total = db.query(WatchlistEntry).count()
            print(f"✓ Database updated. Total watchlist entries: {total}")
    
    # Test search
    print("\n" + "="*60)
    print("Testing Search...")
    print("="*60)
    
    # Test with first embedding
    test_embedding = embeddings_array[0:1]
    distances, indices, metadata = faiss_index.search(test_embedding, k=5)
    
    print(f"\nTest query results:")
    for i, (dist, meta) in enumerate(zip(distances[0], metadata[0])):
        if meta:
            print(f"  {i+1}. {meta['name']} - Distance: {dist:.4f}")
    
    # Statistics
    print("\n" + "="*60)
    print("Statistics")
    print("="*60)
    
    stats = faiss_index.get_statistics()
    print(f"Total embeddings: {stats['total_embeddings']}")
    print(f"Unique identities: {stats['unique_identities']}")
    print(f"Dimension: {stats['dimension']}")
    print(f"Index type: {stats['index_type']}")
    
    print("\n" + "="*60)
    print("✓ Build Complete!")
    print("="*60)
    print("\nNext steps:")
    print("1. Start the backend: python backend/main.py")
    print("2. Or use Streamlit: streamlit run streamlit_app/app.py")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build FAISS index for watchlist")
    
    parser.add_argument('--watchlist_size', type=int, default=100,
                       help='Number of identities in watchlist')
    parser.add_argument('--images_per_person', type=int, default=3,
                       help='Number of images per person to index')
    parser.add_argument('--index_type', type=str, default='IndexFlatL2',
                       choices=['IndexFlatL2', 'IndexFlatIP', 'IndexIVFFlat', 'IndexHNSWFlat'],
                       help='FAISS index type')
    parser.add_argument('--rebuild', action='store_true',
                       help='Rebuild watchlist from scratch')
    parser.add_argument('--update_db', action='store_true',
                       help='Update database with watchlist entries')
    parser.add_argument('--clear_db', action='store_true',
                       help='Clear existing database entries before updating')
    
    args = parser.parse_args()
    
    main(args)