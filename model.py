import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2, MobileNet_V2_Weights

class IgnisMobileNet(nn.Module):
    def __init__(self, num_classes: int = 1, freeze_features: bool = True):
        super(IgnisMobileNet, self).__init__()
        
        # Load pre-trained MobileNetV2
        # `weights` instead of `pretrained=True` is the modern PyTorch way
        self.backbone = mobilenet_v2(weights=MobileNet_V2_Weights.IMAGENET1K_V1)
        
        # Optionally freeze early layers to speed up training
        if freeze_features:
            for param in self.backbone.features.parameters():
                param.requires_grad = False
                
        # Replace the classifier head
        # We want to do Binary Classification (fire vs no_fire)
        # MobileNetV2's final feature map size is 1280
        in_features = self.backbone.classifier[1].in_features
        
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=0.4),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)
