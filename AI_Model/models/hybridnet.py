
import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1):
        super(ConvBlock, self).__init__()

        padding = kernel_size // 2

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.block(x)


class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(ResidualBlock, self).__init__()

        self.conv1 = ConvBlock(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels)
        )

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )
        else:
            self.shortcut = nn.Identity()

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = self.shortcut(x)

        out = self.conv1(x)
        out = self.conv2(out)

        out = out + identity
        out = self.relu(out)

        return out


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(DepthwiseSeparableConv, self).__init__()

        self.depthwise = nn.Sequential(
            nn.Conv2d(
                in_channels,
                in_channels,
                kernel_size=3,
                stride=stride,
                padding=1,
                groups=in_channels,
                bias=False
            ),
            nn.BatchNorm2d(in_channels),
            nn.ReLU(inplace=True)
        )

        self.pointwise = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super(SEBlock, self).__init__()

        self.pool = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        batch_size, channels, _, _ = x.size()

        weights = self.pool(x).view(batch_size, channels)
        weights = self.fc(weights)
        weights = weights.view(batch_size, channels, 1, 1)

        return x * weights


class HybridNet(nn.Module):
    def __init__(self, feature_dim=512):
        super(HybridNet, self).__init__()

        # Initial feature extraction
        self.stem = ConvBlock(3, 32, kernel_size=3, stride=2)

        # Residual feature extraction
        self.residual1 = ResidualBlock(32, 64, stride=2)
        self.residual2 = ResidualBlock(64, 128, stride=2)

        # Depthwise-separable feature extraction
        self.depthwise1 = DepthwiseSeparableConv(128, 256, stride=2)
        self.se1 = SEBlock(256)

        self.depthwise2 = DepthwiseSeparableConv(256, 512, stride=2)
        self.se2 = SEBlock(512)

        # Global average pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # Feature projection with normalization and activation
        self.feature_layer = nn.Sequential(
            nn.Linear(512, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU(inplace=True)
        )

    def forward_features(self, x):
        x = self.stem(x)

        x = self.residual1(x)
        x = self.residual2(x)

        x = self.depthwise1(x)
        x = self.se1(x)

        x = self.depthwise2(x)
        x = self.se2(x)

        return x

    def forward(self, x):
        x = self.forward_features(x)

        x = self.global_pool(x)
        x = torch.flatten(x, 1)

        features = self.feature_layer(x)

        return features
