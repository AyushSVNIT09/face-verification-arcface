"""ResNet face-embedding network + the two training objectives.

    Face image (3x112x112)
        -> ResNet-50 trunk (ImageNet init, max-pool removed so the last stage
           keeps a 7x7 map at 112 px input, like ArcFace's IR-ResNets)
        -> global average pool (2048-D)
        -> embedding head: BN -> Dropout -> Linear(2048, 512) -> BN
        -> 512-D embedding -> L2 normalisation

Training objectives (implemented here, not imported):
  * ArcMarginProduct  - additive angular margin softmax (ArcFace, Deng et al.
                        2019): cross-entropy over identities computed on the
                        cosine between the normalised embedding and
                        normalised class centres, with a margin m added to the
                        angle of the true class.
  * BatchHardTripletLoss - triplet loss with batch-hard mining (Hermans et al.
                        2017) on cosine distance, using P identities x K
                        images per batch.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

_ARCHS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet34": (models.resnet34, models.ResNet34_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
}


class FaceEmbeddingNet(nn.Module):
    def __init__(self, arch: str = "resnet50", emb_dim: int = 512,
                 pretrained: bool = True, dropout: float = 0.2,
                 remove_maxpool: bool = True):
        super().__init__()
        if arch not in _ARCHS:
            raise ValueError(f"arch must be one of {list(_ARCHS)}")
        ctor, weights = _ARCHS[arch]
        trunk = ctor(weights=weights if pretrained else None)
        if remove_maxpool:
            # 112 px input: with the max-pool the final map would be 4x4;
            # without it the final map is 7x7 (better spatial detail for faces).
            trunk.maxpool = nn.Identity()
        feat_dim = trunk.fc.in_features
        trunk.fc = nn.Identity()            # keep conv trunk + global avg pool
        self.trunk = trunk
        self.head = nn.Sequential(
            nn.BatchNorm1d(feat_dim),
            nn.Dropout(dropout),
            nn.Linear(feat_dim, emb_dim, bias=False),
            nn.BatchNorm1d(emb_dim),
        )
        self.config = dict(arch=arch, emb_dim=emb_dim, dropout=dropout,
                           remove_maxpool=remove_maxpool)

    def forward(self, x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        e = self.head(self.trunk(x))
        return F.normalize(e, dim=1) if normalize else e


class ImageNetBaseline(nn.Module):
    """Reference point only: an ImageNet ResNet-50 with NO face training,
    using its 2048-D pooled features as the 'embedding'. Shows how much the
    face-specific fine-tuning adds."""

    def __init__(self):
        super().__init__()
        trunk = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
        trunk.fc = nn.Identity()
        self.trunk = trunk

    def forward(self, x):
        return F.normalize(self.trunk(x), dim=1)


class ArcMarginProduct(nn.Module):
    """logit_j = s * cos(theta_j)            for j != y
       logit_y = s * cos(theta_y + m)        for the true class y
    where theta_j is the angle between the embedding and class centre W_j."""

    def __init__(self, emb_dim: int, n_classes: int, s: float = 30.0, m: float = 0.30):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_classes, emb_dim))
        nn.init.xavier_uniform_(self.weight)
        self.s, self.m = s, m
        self.cos_m, self.sin_m = math.cos(m), math.sin(m)
        # if theta + m > pi, cos(theta + m) is no longer monotonic in theta;
        # fall back to the CosFace-style penalty cos(theta) - m*sin(m) there.
        self.th = math.cos(math.pi - m)
        self.mm = math.sin(math.pi - m) * m

    def forward(self, emb: torch.Tensor, labels: torch.Tensor):
        cosine = F.linear(F.normalize(emb, dim=1), F.normalize(self.weight, dim=1))
        cosine = cosine.clamp(-1 + 1e-7, 1 - 1e-7)
        sine = torch.sqrt(1.0 - cosine ** 2)
        phi = cosine * self.cos_m - sine * self.sin_m           # cos(theta + m)
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        one_hot = F.one_hot(labels, num_classes=cosine.size(1)).to(cosine.dtype)
        logits = self.s * (one_hot * phi + (1.0 - one_hot) * cosine)
        return logits, cosine


class BatchHardTripletLoss(nn.Module):
    """For every anchor in the batch: hardest positive (farthest same-identity
    sample) and hardest negative (closest other-identity sample), hinge on
    d(a,p) - d(a,n) + margin, with d = 1 - cosine similarity."""

    def __init__(self, margin: float = 0.3):
        super().__init__()
        self.margin = margin

    def forward(self, emb: torch.Tensor, labels: torch.Tensor):
        emb = F.normalize(emb, dim=1)
        dist = 1.0 - emb @ emb.t()
        same = labels.unsqueeze(0) == labels.unsqueeze(1)
        eye = torch.eye(len(labels), dtype=torch.bool, device=emb.device)
        pos_mask = same & ~eye
        neg_mask = ~same
        hardest_pos = (dist * pos_mask).max(dim=1).values
        # mask positives with a large value so min() picks a true negative
        hardest_neg = dist.masked_fill(~neg_mask, 4.0).min(dim=1).values
        valid = pos_mask.any(dim=1) & neg_mask.any(dim=1)
        losses = F.relu(hardest_pos - hardest_neg + self.margin)[valid]
        active = (losses > 0).float().mean() if losses.numel() else torch.tensor(0.0)
        return (losses.mean() if losses.numel() else emb.sum() * 0.0), active


def build_model_from_checkpoint(path, device) -> FaceEmbeddingNet:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["model_config"]
    model = FaceEmbeddingNet(arch=cfg["arch"], emb_dim=cfg["emb_dim"], pretrained=False,
                             dropout=cfg["dropout"], remove_maxpool=cfg["remove_maxpool"])
    model.load_state_dict(ckpt["model_state"])
    return model.to(device).eval()
