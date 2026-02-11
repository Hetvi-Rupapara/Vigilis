"""
Train ArcFace Model Script
Train the face recognition model on LFW dataset.
"""
import sys
from pathlib import Path
import argparse
import yaml

# Add parent to path
sys.path.append(str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm import tqdm

from src.data.lfw_processor import LFWProcessor
from src.models.arcface import create_arcface_model


class LFWDataset(Dataset):
    """LFW dataset for training."""
    
    def __init__(self, dataset_dict, identity_to_idx, transform=None):
        self.samples = []
        self.transform = transform
        
        # Create samples list
        for identity, image_paths in dataset_dict.items():
            label = identity_to_idx[identity]
            for img_path in image_paths:
                self.samples.append((img_path, label))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        
        try:
            image = Image.open(img_path).convert('RGB')
            
            if self.transform:
                image = self.transform(image)
            
            return image, label
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            # Return a random sample instead
            return self.__getitem__((idx + 1) % len(self))


def train_epoch(model, dataloader, criterion, optimizer, device, epoch):
    """Train for one epoch."""
    model.train()
    
    running_loss = 0.0
    correct = 0
    total = 0
    
    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    
    for images, labels in pbar:
        images = images.to(device)
        labels = labels.to(device)
        
        # Forward pass
        optimizer.zero_grad()
        embeddings, logits = model(images, labels)
        loss = criterion(logits, labels)
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        # Statistics
        running_loss += loss.item()
        _, predicted = torch.max(logits, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f"{running_loss / (pbar.n + 1):.4f}",
            'acc': f"{100 * correct / total:.2f}%"
        })
    
    return running_loss / len(dataloader), 100 * correct / total


def validate(model, dataloader, criterion, device):
    """Validate the model."""
    model.eval()
    
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in tqdm(dataloader, desc="Validating"):
            images = images.to(device)
            labels = labels.to(device)
            
            embeddings, logits = model(images, labels)
            loss = criterion(logits, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    return running_loss / len(dataloader), 100 * correct / total


def main(args):
    """Main training function."""
    
    print("""
    ╔════════════════════════════════════════════════════════════╗
    ║            ArcFace Model Training - LFW Dataset           ║
    ╚════════════════════════════════════════════════════════════╝
    """)
    
    # Load config
    with open("config.yaml", 'r') as f:
        config = yaml.safe_load(f)
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load LFW dataset
    print("\n" + "="*60)
    print("Loading LFW Dataset...")
    print("="*60)
    
    processor = LFWProcessor()
    
    # Check if processed dataset exists
    train_path = Path(config['data']['processed']['lfw_embeddings']) / "train_dataset.npy"
    val_path = Path(config['data']['processed']['lfw_embeddings']) / "val_dataset.npy"
    
    if train_path.exists() and val_path.exists():
        train_data = processor.load_processed_dataset("train_dataset.npy")
        val_data = processor.load_processed_dataset("val_dataset.npy")
    else:
        # Process dataset
        dataset = processor.load_dataset(min_images_per_person=args.min_images)
        train_data, val_data = processor.get_train_val_split(dataset, val_split=0.2)
        
        # Save processed datasets
        processor.save_processed_dataset(train_data, "train_dataset.npy")
        processor.save_processed_dataset(val_data, "val_dataset.npy")
    
    # Get identity mappings
    identities, identity_to_idx = processor.get_identity_labels(train_data)
    num_classes = len(identities)
    
    print(f"Training identities: {len(train_data)}")
    print(f"Validation identities: {len(val_data)}")
    print(f"Total classes: {num_classes}")
    
    # Data transforms
    transform = transforms.Compose([
        transforms.Resize((112, 112)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((112, 112)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    ])
    
    # Create datasets
    train_dataset = LFWDataset(train_data, identity_to_idx, transform)
    val_dataset = LFWDataset(val_data, identity_to_idx, val_transform)
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True if device.type == 'cuda' else False
    )
    
    # Create model
    print("\n" + "="*60)
    print("Creating Model...")
    print("="*60)
    
    model = create_arcface_model(
        embedding_size=args.embedding_size,
        num_classes=num_classes
    )
    model = model.to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=args.step_size,
        gamma=args.gamma
    )
    
    # Training loop
    print("\n" + "="*60)
    print("Training...")
    print("="*60)
    
    best_val_acc = 0.0
    
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        print("-" * 60)
        
        # Train
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device, epoch
        )
        
        # Validate
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        # Update learning rate
        scheduler.step()
        
        print(f"\nTrain Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
        print(f"Learning Rate: {scheduler.get_last_lr()[0]:.6f}")
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            
            model_path = Path(config['data']['models']['arcface'])
            model_path.parent.mkdir(parents=True, exist_ok=True)
            
            torch.save(model.state_dict(), model_path)
            print(f"✓ Saved best model (Val Acc: {val_acc:.2f}%)")
        
        # Save checkpoint
        if epoch % args.save_interval == 0:
            checkpoint_path = model_path.parent / f"checkpoint_epoch_{epoch}.pth"
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'val_acc': val_acc
            }, checkpoint_path)
            print(f"✓ Saved checkpoint: {checkpoint_path}")
    
    print("\n" + "="*60)
    print("Training Complete!")
    print("="*60)
    print(f"Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"Model saved to: {config['data']['models']['arcface']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ArcFace model on LFW dataset")
    
    parser.add_argument('--epochs', type=int, default=50, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.0005, help='Weight decay')
    parser.add_argument('--step_size', type=int, default=10, help='LR scheduler step size')
    parser.add_argument('--gamma', type=float, default=0.1, help='LR scheduler gamma')
    parser.add_argument('--embedding_size', type=int, default=512, help='Embedding size')
    parser.add_argument('--min_images', type=int, default=2, help='Min images per person')
    parser.add_argument('--num_workers', type=int, default=4, help='Num dataloader workers')
    parser.add_argument('--save_interval', type=int, default=5, help='Checkpoint save interval')
    
    args = parser.parse_args()
    
    main(args)