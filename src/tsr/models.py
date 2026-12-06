"""Model zoo: custom multi-scale baseline CNN + transfer-learning backbones."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models as tvm

# Default input resolution per architecture (decided in Stage 4 design). Training runs on a
# free cloud GPU (Google Colab T4); inference stays CPU-friendly.
DEFAULT_IMG_SIZE = {"baseline_cnn": 48, "resnet18": 64, "mobilenet_v2": 64}


def _block(cin: int, cout: int, convs: int = 2) -> nn.Sequential:
    layers: list[nn.Module] = []
    for i in range(convs):
        layers += [nn.Conv2d(cin if i == 0 else cout, cout, 3, padding=1, bias=False),
                   nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
    return nn.Sequential(*layers, nn.MaxPool2d(2))


class BaselineCNN(nn.Module):
    """Lightweight multi-scale CNN inspired by Sermanet & LeCun (2011).

    Stage-2 features (local detail, pooled to 4x4) and stage-3 features (global
    shape, 4x4) are flattened and concatenated before the classifier, so the
    spatial layout that separates e.g. speed-limit digits is preserved.
    """

    def __init__(self, num_classes: int = 43, dropout: float = 0.3):
        super().__init__()
        self.stage1 = _block(3, 32, convs=1)
        self.stage2 = _block(32, 64)
        self.stage3 = _block(64, 128)
        self.skip_pool = nn.AdaptiveMaxPool2d(4)
        self.final_pool = nn.AdaptiveAvgPool2d(4)
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(dropout), nn.Linear(64 * 16 + 128 * 16, 256), nn.ReLU(inplace=True),
            nn.Dropout(dropout), nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s2 = self.stage2(self.stage1(x))
        s3 = self.stage3(s2)
        feats = torch.cat([self.skip_pool(s2).flatten(1), self.final_pool(s3).flatten(1)], dim=1)
        return self.head(feats)


def build_model(name: str, num_classes: int = 43, pretrained: bool = True) -> nn.Module:
    if name == "baseline_cnn":
        return BaselineCNN(num_classes)
    if name == "resnet18":
        m = tvm.resnet18(weights=tvm.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, num_classes))
        return m
    if name == "mobilenet_v2":
        m = tvm.mobilenet_v2(weights=tvm.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None)
        m.classifier[-1] = nn.Linear(m.classifier[-1].in_features, num_classes)
        return m
    raise ValueError(f"Unknown model '{name}'. Choose from {list(DEFAULT_IMG_SIZE)}.")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save_checkpoint(path, model: nn.Module, name: str, img_size: int, extra: dict | None = None,
                    clahe: bool = True) -> None:
    from .classes import CLASS_NAMES
    from .config import MEAN, STD

    torch.save({
        "model_name": name, "img_size": img_size,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "class_names": CLASS_NAMES, "mean": MEAN, "std": STD,
        "clahe": clahe,
        "preprocessing": ("RGB -> CLAHE(L channel, clip=2.0, tiles=4x4) -> resize -> ImageNet normalise" if clahe
                          else "RGB -> resize -> ImageNet normalise (no CLAHE; ablation model)"),
        **(extra or {}),
    }, path)


def load_checkpoint(path, map_location: str = "cpu") -> tuple[nn.Module, dict]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model = build_model(ckpt["model_name"], len(ckpt["class_names"]), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
