
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision.models import resnet50


class MixVPRBackbone(nn.Module):
    """
    ResNet50 backbone для MixVPR.

    Используются слои до layer3 включительно.
    Последний блок layer4 удалён.
    """

    def __init__(self):

        super().__init__()

        self.model = resnet50(weights=None)

        self.model.layer4 = nn.Identity()
        self.model.avgpool = nn.Identity()
        self.model.fc = nn.Identity()

    def forward(self, x):

        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)

        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)

        return x


class FeatureMixerLayer(nn.Module):
    """
    Один блок Feature Mixing.
    """

    def __init__(self, in_dim, mlp_ratio=1):

        super().__init__()

        hidden_dim = int(in_dim * mlp_ratio)

        self.mix = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, in_dim)
        )

    def forward(self, x):

        return x + self.mix(x)


class MixVPRAggregator(nn.Module):
    """
    Агрегатор MixVPR.
    """

    def __init__(
        self,
        in_channels=1024,
        in_h=20,
        in_w=20,
        out_channels=256,
        mix_depth=4,
        mlp_ratio=1,
        out_rows=2
    ):

        super().__init__()

        self.in_channels = in_channels
        self.in_h = in_h
        self.in_w = in_w

        self.out_channels = out_channels
        self.out_rows = out_rows

        spatial_dim = in_h * in_w

        self.mix = nn.Sequential(*[
            FeatureMixerLayer(
                in_dim=spatial_dim,
                mlp_ratio=mlp_ratio
            )
            for _ in range(mix_depth)
        ])

        self.channel_proj = nn.Linear(
            in_channels,
            out_channels
        )

        self.row_proj = nn.Linear(
            spatial_dim,
            out_rows
        )

    def forward(self, x):

        x = x.flatten(2)

        x = self.mix(x)

        x = x.permute(0, 2, 1)

        x = self.channel_proj(x)

        x = x.permute(0, 2, 1)

        x = self.row_proj(x)

        x = F.normalize(
            x.flatten(1),
            p=2,
            dim=-1
        )

        return x


class MixVPRNetwork(nn.Module):
    """
    Полная архитектура MixVPR.
    """

    def __init__(self):

        super().__init__()

        self.backbone = MixVPRBackbone()

        self.aggregator = MixVPRAggregator(
            in_channels=1024,
            in_h=20,
            in_w=20,
            out_channels=256,
            mix_depth=4,
            mlp_ratio=1,
            out_rows=2
        )

    def forward(self, x):

        features = self.backbone(x)

        descriptors = self.aggregator(features)

        return descriptors
