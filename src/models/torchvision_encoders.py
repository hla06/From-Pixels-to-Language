from torch import nn
from torchvision import models as tvm

from src.models.base import Encoder
from src.models.registry import register


class _ResNetEncoder(Encoder):
    def __init__(self, net: nn.Module, feature_dim: int, feature_channels: tuple):
        super().__init__()
        net.fc = nn.Identity()  # drop the ImageNet classifier, keep global pooling
        self.net = net
        self.feature_dim = feature_dim
        self.feature_channels = feature_channels

    def forward(self, x):
        return self.net(x)

    def forward_features(self, x):
        n = self.net
        x0 = n.relu(n.bn1(n.conv1(x)))  # stride 2
        x1 = n.layer1(n.maxpool(x0))    # stride 4
        x2 = n.layer2(x1)               # stride 8
        x3 = n.layer3(x2)               # stride 16
        x4 = n.layer4(x3)               # stride 32
        return [x0, x1, x2, x3, x4]

    def gradcam_layer(self):
        return self.net.layer4


class _EfficientNetEncoder(Encoder):
    def __init__(self, net: nn.Module, feature_dim: int):
        super().__init__()
        net.classifier = nn.Identity()
        self.net = net
        self.feature_dim = feature_dim

    def forward(self, x):
        return self.net(x)

    def gradcam_layer(self):
        return self.net.features[-1]


@register("resnet18")
def _resnet18(pretrained: bool) -> Encoder:
    w = tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    return _ResNetEncoder(tvm.resnet18(weights=w), 512, (64, 64, 128, 256, 512))


@register("resnet50")
def _resnet50(pretrained: bool) -> Encoder:
    w = tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    return _ResNetEncoder(tvm.resnet50(weights=w), 2048, (64, 256, 512, 1024, 2048))


@register("efficientnet_b0")
def _efficientnet_b0(pretrained: bool) -> Encoder:
    w = tvm.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
    return _EfficientNetEncoder(tvm.efficientnet_b0(weights=w), 1280)
