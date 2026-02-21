import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

class ResNet18GRUTwoHead(nn.Module):
    def __init__(self, num_classes=33, hidden_size=256, pretrained=True, freeze_backbone=False):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        r = resnet18(weights=weights)

        # Drop classifier, keep pooled feature (512)
        self.backbone = nn.Sequential(*list(r.children())[:-1])  # -> (B,512,1,1)
        self.feat_dim = 512

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.gru = nn.GRU(
            input_size=self.feat_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
        )

        self.head_action = nn.Linear(hidden_size, num_classes)
        self.head_next = nn.Linear(hidden_size, num_classes)

    def forward(self, x):
        """
        x: (B,3,T,H,W) in [0,1] 
        """
        B, C, T, H, W = x.shape
        x = x.permute(0, 2, 1, 3, 4).contiguous()  # (B,T,3,H,W)
        x = x.view(B * T, C, H, W)                 # (B*T,3,H,W)

        f = self.backbone(x).flatten(1)            # (B*T,512)
        f = f.view(B, T, self.feat_dim)            # (B,T,512)

        _, h = self.gru(f)                         # (1,B,H)
        h = h[-1]                                  # (B,H)

        return self.head_action(h), self.head_next(h)