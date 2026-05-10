import torch
from torch import nn
from torchvision import models

class FrameBackboneTemporalHead(nn.Module):
    def __init__(self, backbone='efficientnet_b0', hidden=256, num_classes=2, pretrained=True):
        super().__init__()
        if backbone == 'resnet18':
            m = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
            feat_dim = m.fc.in_features; m.fc = nn.Identity(); self.encoder = m
        else:
            m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
            feat_dim = m.classifier[1].in_features; m.classifier = nn.Identity(); self.encoder = m
        self.temporal = nn.GRU(feat_dim, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.LayerNorm(hidden*2), nn.Dropout(0.25), nn.Linear(hidden*2, num_classes))
    def forward(self, x):
        # x: B,T,C,H,W
        b,t,c,h,w = x.shape
        feat = self.encoder(x.reshape(b*t,c,h,w)).reshape(b,t,-1)
        out,_ = self.temporal(feat)
        pooled = out.mean(dim=1)
        return self.head(pooled)
