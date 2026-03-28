
import os
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict
import yaml
from PIL import Image
from torchvision import transforms
from tqdm import tqdm
import torch


class LFWProcessor: 
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f);
        self.lfw_path = Path(self.config['data']['raw']['lfw'])
        self.output_path = Path(self.config['data']['processed']['lfw_embeddings'])
        self.output_path.mkdir(parents=True, exist_ok=True)

        self.transform = transforms.Compose([
            transforms.Resize((112,112)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5,0.5,0.5], std=[0.5,0.5,0.5])
        ])
    def load_dataset(self, min_images_per_person: int = 2) -> Dict[str, List[str]]:
        dataset = {}
        if not self.lfw_path.exists():
            raise FileNotFoundError(f"LFW dataset path {self.lfw_path} does not exist")
        for person_dir in tqdm(list(self.lfw_path.iterdir()), desc="Loading LFW"):
            if not person_dir.is_dir():
                continue
            person_name = person_dir.name
            image_files = list(person_dir.glob("*.jpg")) + list(person_dir.glob("*.png"))
            
            if len(image_files) >= min_images_per_person:
                dataset[person_name] = [str(img) for img in image_files]
        
        print(f"Loaded {len(dataset)} identities with {sum(len(v) for v in dataset.values())} images")
        return dataset
            
        
    
    
    
    def get_train_val_split(self, dataset: Dict[str, List[str]], 
                           val_split: float = 0.2) -> Tuple[Dict, Dict]:
        
        train_data = {}
        val_data = {}
        
        for person, images in dataset.items():
            np.random.shuffle(images)
            split_idx = int(len(images) * (1 - val_split))
            
            if split_idx > 0:
                train_data[person] = images[:split_idx]
                if split_idx < len(images):
                    val_data[person] = images[split_idx:]
        
        return train_data, val_data
    
    def load_image(self, image_path: str) -> torch.Tensor:
        try:
            img = Image.open(image_path).convert('RGB')
            img = self.transform(img)
        except:
            print(f"Error loading image {image_path}")
            return None
    
    def create_pairs_dataset(self, dataset: Dict[str, List[str]], 
                            num_pairs: int = 10000) -> List[Tuple[str, str, int]]:
        
        pairs = []
        identities = list(dataset.keys())
        
        for _ in range(num_pairs):
            # Generate positive or negative pair randomly
            if np.random.random() > 0.5:
                # Positive pair (same person)
                person = np.random.choice(identities)
                if len(dataset[person]) >= 2:
                    img1, img2 = np.random.choice(dataset[person], 2, replace=False)
                    pairs.append((img1, img2, 1))
            else:
                # Negative pair (different people)
                person1, person2 = np.random.choice(identities, 2, replace=False)
                img1 = np.random.choice(dataset[person1])
                img2 = np.random.choice(dataset[person2])
                pairs.append((img1, img2, 0))
        
        return pairs
    
    def save_processed_dataset(self, dataset: Dict[str, List[str]], 
                              output_file: str = "lfw_dataset.npy"):
        """Save processed dataset to disk."""
        output_path = self.output_path / output_file
        np.save(output_path, dataset)
        print(f"Saved dataset to {output_path}")
    
    def load_processed_dataset(self, input_file: str = "lfw_dataset.npy") -> Dict:
       
        input_path = self.output_path / input_file
        return np.load(input_path, allow_pickle=True).item()
    
    def get_identity_labels(self, dataset: Dict[str, List[str]]) -> Tuple[List[str], Dict[str, int]]:
       
        identities = sorted(dataset.keys())
        identity_to_idx = {name: idx for idx, name in enumerate(identities)}
        return identities, identity_to_idx
    
    def create_watchlist(self, dataset: Dict[str, List[str]], 
                        num_suspects: int = 100) -> Dict[str, List[str]]:
        
        identities = list(dataset.keys())
        selected = np.random.choice(identities, 
                                   min(num_suspects, len(identities)), 
                                   replace=False)
        
        watchlist = {name: dataset[name] for name in selected}
        
        # Save watchlist
        watchlist_path = Path(self.config['data']['processed']['watchlist'])
        watchlist_path.mkdir(parents=True, exist_ok=True)
        
        np.save(watchlist_path / "watchlist.npy", watchlist)
        print(f"Created watchlist with {len(watchlist)} suspects")
        
        return watchlist


if __name__ == "__main__":
    processor = LFWProcessor()
    
    
    dataset = processor.load_dataset(min_images_per_person=2)

    train_data, val_data = processor.get_train_val_split(dataset, val_split=0.2)
    
    
    processor.save_processed_dataset(train_data, "train_dataset.npy")
    processor.save_processed_dataset(val_data, "val_dataset.npy")
    
   
    watchlist = processor.create_watchlist(dataset, num_suspects=100)
    
    print(f"Training identities: {len(train_data)}")
    print(f"Validation identities: {len(val_data)}")
    print(f"Watchlist size: {len(watchlist)}")