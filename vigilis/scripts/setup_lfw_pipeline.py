"""
LFW Pipeline Setup
Downloads LFW dataset, generates ArcFace embeddings, builds FAISS watchlist index,
and populates the database. Run this once before using the recognition API.
"""
import sys
from pathlib import Path
import shutil
import numpy as np
from tqdm import tqdm

# Must run from vigilis/ directory
sys.path.append(str(Path(__file__).parent.parent))

import yaml
with open("config.yaml", "r") as f:
    config = yaml.safe_load(f)


def download_lfw():
    """Download LFW from HuggingFace (logasja/lfw) and organise into folder-per-person layout."""
    lfw_target = Path(config['data']['raw']['lfw'])

    if lfw_target.exists() and any(lfw_target.iterdir()):
        n = sum(1 for d in lfw_target.iterdir() if d.is_dir())
        print(f"[OK] LFW already present: {n} identities at {lfw_target}")
        return

    print("\n[1/4] Downloading LFW from HuggingFace (logasja/lfw) -~200MB...")
    # Remove scripts/ dir from path to avoid shadowing the HF datasets library
    scripts_dir = str(Path(__file__).parent)
    if scripts_dir in sys.path:
        sys.path.remove(scripts_dir)
    from datasets import load_dataset

    ds = load_dataset('logasja/lfw', split='train')
    label_names = ds.features['label'].names  # index → person name

    lfw_target.mkdir(parents=True, exist_ok=True)
    counters = {}

    print(f"Saving {len(ds)} images to {lfw_target} ...")
    for item in tqdm(ds, desc="Saving LFW images"):
        person_name = label_names[item['label']]
        person_dir = lfw_target / person_name
        person_dir.mkdir(exist_ok=True)

        idx = counters.get(person_name, 0)
        img_path = person_dir / f"{person_name}_{idx:04d}.jpg"
        item['image'].save(str(img_path), 'JPEG')
        counters[person_name] = idx + 1

    n = sum(1 for d in lfw_target.iterdir() if d.is_dir())
    print(f"[OK] LFW saved: {n} identities, {len(ds)} images")


def build_faiss_index(watchlist_size=200, images_per_person=3):
    """Generate embeddings from LFW and build FAISS watchlist index."""
    from src.data.lfw_processor import LFWProcessor
    from src.models.embedding_generator import EmbeddingGenerator
    from src.matching.faiss_index import FAISSIndex
    from PIL import Image

    print("\n[2/4] Loading LFW dataset...")
    processor = LFWProcessor()
    dataset = processor.load_dataset(min_images_per_person=2)

    print(f"\n[3/4] Creating watchlist ({watchlist_size} suspects, {images_per_person} imgs each)...")
    watchlist = processor.create_watchlist(dataset, num_suspects=watchlist_size)

    print("\nInitialising ArcFace embedding generator...")
    embedding_gen = EmbeddingGenerator()
    faiss_index = FAISSIndex()
    faiss_index.create_index()

    all_embeddings = []
    all_metadata = []
    errors = 0

    for person_name, image_paths in tqdm(watchlist.items(), desc="Generating embeddings"):
        for img_path in image_paths[:images_per_person]:
            try:
                image = Image.open(img_path).convert('RGB')
                embedding = embedding_gen.generate_embedding(image)
                all_embeddings.append(embedding)
                all_metadata.append({'name': person_name, 'image_path': img_path})
            except Exception as e:
                if errors < 3:
                    print(f"Error on {img_path}: {type(e).__name__}: {e}")
                errors += 1

    print(f"\nGenerated {len(all_embeddings)} embeddings from {len(watchlist)} identities ({errors} errors)")

    if not all_embeddings:
        print("[ERROR] No embeddings generated. Check LFW data path.")
        sys.exit(1)

    embeddings_array = np.array(all_embeddings, dtype=np.float32)
    faiss_index.add_embeddings(embeddings_array, all_metadata, normalize=True)

    out_dir = Path(config['data']['processed']['watchlist'])
    out_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_dir / "faiss_index.bin"
    faiss_index.save_index(str(index_path))
    print(f"[OK] FAISS index saved → {index_path} ({faiss_index.index.ntotal} vectors)")

    return watchlist, faiss_index


def populate_database(watchlist: dict):
    """Add watchlist persons to the SQLite database."""
    print("\n[4/4] Populating database...")
    from backend.database.db import init_db, get_db_context
    from backend.database.models import WatchlistEntry

    init_db()

    with get_db_context() as db:
        added = 0
        for person_name in watchlist.keys():
            existing = db.query(WatchlistEntry).filter(
                WatchlistEntry.name == person_name
            ).first()
            if not existing:
                db.add(WatchlistEntry(
                    name=person_name,
                    risk_level='medium',
                    description='LFW benchmark identity -Person of Interest (LFW)'
                ))
                added += 1
        db.commit()
        total = db.query(WatchlistEntry).count()
        print(f"[OK] Database: added {added} new entries, {total} total in watchlist")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="LFW surveillance pipeline setup")
    parser.add_argument('--watchlist_size', type=int, default=200,
                        help='Number of LFW identities to index as suspects')
    parser.add_argument('--images_per_person', type=int, default=3,
                        help='Reference images per suspect')
    args = parser.parse_args()

    print("=== Vigilis LFW Surveillance Pipeline Setup ===")

    download_lfw()
    watchlist, _ = build_faiss_index(args.watchlist_size, args.images_per_person)
    populate_database(watchlist)

    print("\n=== Pipeline ready! Upload a face image at http://localhost:3000 (Detection page) ===")
