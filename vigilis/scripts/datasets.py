"""
Download Datasets Script
Downloads LFW and CCTV datasets from Kaggle.
"""
import os
import sys
from pathlib import Path
import zipfile
import shutil
import yaml

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))


def download_with_kaggle(dataset: str, output_dir: str):
    """
    Download dataset using Kaggle API.
    
    Args:
        dataset: Kaggle dataset identifier (username/dataset-name)
        output_dir: Output directory
    """
    try:
        import kaggle
        
        print(f"Downloading {dataset}...")
        kaggle.api.dataset_download_files(
            dataset,
            path=output_dir,
            unzip=True
        )
        print(f"✓ Downloaded {dataset} to {output_dir}")
        
    except ImportError:
        print("❌ Kaggle API not installed. Install with: pip install kaggle")
        print("Also, set up Kaggle API credentials: https://github.com/Kaggle/kaggle-api#api-credentials")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error downloading {dataset}: {e}")
        sys.exit(1)


def setup_kaggle_credentials():
    """Check if Kaggle credentials are set up."""
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    
    if not kaggle_json.exists():
        print("\n⚠️  Kaggle credentials not found!")
        print("\nTo download datasets, you need to:")
        print("1. Create a Kaggle account at https://www.kaggle.com")
        print("2. Go to Account settings → API → Create New API Token")
        print("3. Place the downloaded kaggle.json file in ~/.kaggle/")
        print("4. On Linux/Mac, run: chmod 600 ~/.kaggle/kaggle.json")
        
        response = input("\nHave you set up Kaggle credentials? (y/n): ")
        if response.lower() != 'y':
            print("\nPlease set up Kaggle credentials and run this script again.")
            sys.exit(1)


def download_lfw_dataset(config: dict):
    """Download LFW People dataset."""
    print("\n" + "="*60)
    print("Downloading LFW People Dataset")
    print("="*60)
    
    output_dir = Path(config['data']['raw']['lfw'])
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    
    # LFW dataset on Kaggle
    dataset_id = "atulanandjha/lfwpeople"
    
    download_with_kaggle(dataset_id, str(output_dir.parent))
    
    # The dataset might be in a subdirectory, let's check
    if not output_dir.exists():
        # Look for lfw folder
        for item in output_dir.parent.iterdir():
            if item.is_dir() and 'lfw' in item.name.lower():
                if item != output_dir:
                    item.rename(output_dir)
                break
    
    # Verify download
    if output_dir.exists():
        num_people = len([d for d in output_dir.iterdir() if d.is_dir()])
        print(f"✓ LFW dataset downloaded: {num_people} identities")
    else:
        print("❌ LFW dataset directory not found")


def download_cctv_dataset(config: dict):
    """Download CCTV Action Recognition dataset."""
    print("\n" + "="*60)
    print("Downloading CCTV Action Recognition Dataset")
    print("="*60)
    
    output_dir = Path(config['data']['raw']['cctv_videos'])
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    
    # CCTV dataset on Kaggle
    dataset_id = "jonathannield/cctv-action-recognition-dataset"
    
    download_with_kaggle(dataset_id, str(output_dir.parent))
    
    # The dataset might be in a subdirectory
    if not output_dir.exists():
        for item in output_dir.parent.iterdir():
            if item.is_dir() and 'cctv' in item.name.lower():
                if item != output_dir:
                    item.rename(output_dir)
                break
    
    # Verify download
    if output_dir.exists():
        video_files = list(output_dir.rglob("*.mp4")) + list(output_dir.rglob("*.avi"))
        print(f"✓ CCTV dataset downloaded: {len(video_files)} videos")
    else:
        print("❌ CCTV dataset directory not found")


def download_yolo_weights():
    """Download YOLOv8 face detection weights."""
    print("\n" + "="*60)
    print("Downloading YOLOv8 Weights")
    print("="*60)
    
    try:
        from ultralytics import YOLO
        
        # This will auto-download YOLOv8n
        model = YOLO('yolov8n.pt')
        print("✓ YOLOv8 weights downloaded")
        
    except Exception as e:
        print(f"⚠️  Error downloading YOLOv8 weights: {e}")
        print("YOLOv8 weights will be downloaded automatically on first use")


def main():
    """Main function."""
    print("""
    ╔════════════════════════════════════════════════════════════╗
    ║       LFW-CCTV Facial Recognition - Dataset Downloader    ║
    ╚════════════════════════════════════════════════════════════╝
    """)
    
    # Load config
    config_path = Path(__file__).parent.parent / "config.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # Check Kaggle credentials
    setup_kaggle_credentials()
    
    # Ask which datasets to download
    print("\nWhich datasets would you like to download?")
    print("1. LFW People Dataset (~200MB)")
    print("2. CCTV Action Recognition Dataset (~500MB)")
    print("3. Both datasets")
    print("4. Skip download (datasets already available)")
    
    choice = input("\nEnter choice (1-4): ").strip()
    
    if choice == '1':
        download_lfw_dataset(config)
    elif choice == '2':
        download_cctv_dataset(config)
    elif choice == '3':
        download_lfw_dataset(config)
        download_cctv_dataset(config)
    elif choice == '4':
        print("\nSkipping dataset download...")
    else:
        print("Invalid choice!")
        sys.exit(1)
    
    # Download YOLOv8 weights
    download_yolo_weights()
    
    # Create additional directories
    print("\n" + "="*60)
    print("Setting up directory structure...")
    print("="*60)
    
    dirs_to_create = [
        config['data']['processed']['lfw_embeddings'],
        config['data']['processed']['extracted_faces'],
        config['data']['processed']['watchlist'],
        Path(config['data']['models']['arcface']).parent,
        'logs'
    ]
    
    for dir_path in dirs_to_create:
        Path(dir_path).mkdir(parents=True, exist_ok=True)
        print(f"✓ Created {dir_path}")
    
    print("\n" + "="*60)
    print("✓ Setup complete!")
    print("="*60)
    print("\nNext steps:")
    print("1. Run: python scripts/setup_database.py")
    print("2. Run: python scripts/train_model.py")
    print("3. Run: python scripts/build_faiss_index.py")
    print("4. Start the backend: python backend/main.py")


if __name__ == "__main__":
    main()