"""
ArcFace Model Implementation
Deep face recognition model using ArcFace loss.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional


class MobileFaceNet(nn.Module):
    """Lightweight face recognition backbone."""
    
    def __init__(self, embedding_size: int = 512):
        super(MobileFaceNet, self).__init__()
        
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.prelu1 = nn.PReLU(64)
        
        # Depthwise separable convolutions
        self.conv2_dw = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, groups=64, bias=False)
        self.bn2_dw = nn.BatchNorm2d(64)
        self.prelu2_dw = nn.PReLU(64)
        
        self.conv2_pw = nn.Conv2d(64, 128, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn2_pw = nn.BatchNorm2d(128)
        self.prelu2_pw = nn.PReLU(128)
        
        # Bottleneck blocks (first_stride=2 each to reduce 56→28→14→7)
        self.bottleneck1 = self._make_bottleneck(128, 128, 2, first_stride=2)
        self.bottleneck2 = self._make_bottleneck(128, 256, 4, first_stride=2)
        self.bottleneck3 = self._make_bottleneck(256, 512, 2, first_stride=2)
        
        # Output layers
        self.conv3 = nn.Conv2d(512, 512, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn3 = nn.BatchNorm2d(512)
        self.prelu3 = nn.PReLU(512)
        
        self.conv4 = nn.Conv2d(512, 512, kernel_size=7, stride=1, padding=0, bias=False)
        self.bn4 = nn.BatchNorm2d(512)
        
        self.fc = nn.Linear(512, embedding_size, bias=False)
        self.bn5 = nn.BatchNorm1d(embedding_size)
    
    def _make_bottleneck(self, in_channels, out_channels, num_blocks, first_stride=1):
        layers = []
        for i in range(num_blocks):
            stride = first_stride if i == 0 else 1
            layers.append(Bottleneck(in_channels if i == 0 else out_channels, out_channels, stride=stride))
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.prelu1(self.bn1(self.conv1(x)))
        x = self.prelu2_dw(self.bn2_dw(self.conv2_dw(x)))
        x = self.prelu2_pw(self.bn2_pw(self.conv2_pw(x)))
        
        x = self.bottleneck1(x)
        x = self.bottleneck2(x)
        x = self.bottleneck3(x)
        
        x = self.prelu3(self.bn3(self.conv3(x)))
        x = self.bn4(self.conv4(x))
        
        x = x.view(x.size(0), -1)
        x = self.bn5(self.fc(x))
        
        return x


class Bottleneck(nn.Module):
    """Bottleneck block for MobileFaceNet."""
    
    def __init__(self, in_channels, out_channels, stride=1):
        super(Bottleneck, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.prelu1 = nn.PReLU(out_channels)
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, 
                              stride=stride, padding=1, groups=out_channels, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.prelu2 = nn.PReLU(out_channels)
        
        self.conv3 = nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels)
        
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
    
    def forward(self, x):
        out = self.prelu1(self.bn1(self.conv1(x)))
        out = self.prelu2(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        return out


class ArcFaceLoss(nn.Module):
    """ArcFace loss for face recognition."""
    
    def __init__(self, embedding_size: int, num_classes: int, 
                 s: float = 64.0, m: float = 0.5):
        super(ArcFaceLoss, self).__init__()
        self.embedding_size = embedding_size
        self.num_classes = num_classes
        self.s = s  # Scale
        self.m = m  # Margin
        
        self.weight = nn.Parameter(torch.FloatTensor(num_classes, embedding_size))
        nn.init.xavier_uniform_(self.weight)
    
    def forward(self, embeddings, labels):
        # Normalize embeddings and weights
        embeddings = F.normalize(embeddings, p=2, dim=1)
        weight = F.normalize(self.weight, p=2, dim=1)
        
        # Compute cosine similarity
        cosine = F.linear(embeddings, weight)
        
        # Compute theta
        theta = torch.acos(torch.clamp(cosine, -1.0 + 1e-7, 1.0 - 1e-7))
        
        # Add angular margin
        target_logits = torch.cos(theta + self.m)
        
        # Create one-hot encoded labels
        one_hot = torch.zeros_like(cosine)
        one_hot.scatter_(1, labels.view(-1, 1).long(), 1)
        
        # Apply margin to target class
        output = (one_hot * target_logits) + ((1.0 - one_hot) * cosine)
        output *= self.s
        
        return output


class ArcFaceModel(nn.Module):
    """Complete ArcFace model with backbone and loss."""
    
    def __init__(self, embedding_size: int = 512, 
                 num_classes: int = 5749,
                 backbone: str = 'mobilefacenet'):
        super(ArcFaceModel, self).__init__()
        
        self.embedding_size = embedding_size
        self.num_classes = num_classes
        
        # Backbone network
        if backbone == 'mobilefacenet':
            self.backbone = MobileFaceNet(embedding_size)
        else:
            raise ValueError(f"Unknown backbone: {backbone}")
        
        # ArcFace loss
        self.arcface = ArcFaceLoss(embedding_size, num_classes)
    
    def forward(self, x, labels=None):
        # Get embeddings
        embeddings = self.backbone(x)
        
        if labels is not None:
            # Training mode: compute loss
            logits = self.arcface(embeddings, labels)
            return embeddings, logits
        else:
            # Inference mode: return normalized embeddings
            return F.normalize(embeddings, p=2, dim=1)
    
    def extract_features(self, x):
        """Extract normalized face embeddings."""
        self.eval()
        with torch.no_grad():
            embeddings = self.backbone(x)
            return F.normalize(embeddings, p=2, dim=1)


def create_arcface_model(embedding_size: int = 512,
                        num_classes: int = 5749,
                        pretrained: bool = False,
                        weights_path: Optional[str] = None):
    """
    Create ArcFace model.
    
    Args:
        embedding_size: Dimension of face embeddings
        num_classes: Number of identities in training set
        pretrained: Whether to load pretrained weights
        weights_path: Path to model weights
        
    Returns:
        ArcFace model
    """
    model = ArcFaceModel(embedding_size, num_classes)
    
    if pretrained and weights_path:
        try:
            state_dict = torch.load(weights_path, map_location='cpu')
            model.load_state_dict(state_dict)
            print(f"Loaded pretrained weights from {weights_path}")
        except Exception as e:
            print(f"Error loading weights: {e}")
    
    return model


if __name__ == "__main__":
    # Test model
    model = create_arcface_model(embedding_size=512, num_classes=100)
    
    # Test forward pass
    x = torch.randn(4, 3, 112, 112)
    labels = torch.randint(0, 100, (4,))
    
    embeddings, logits = model(x, labels)
    print(f"Embeddings shape: {embeddings.shape}")
    print(f"Logits shape: {logits.shape}")
    
    # Test inference
    features = model.extract_features(x)
    print(f"Features shape: {features.shape}")