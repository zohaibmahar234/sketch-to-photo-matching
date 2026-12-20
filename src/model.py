"""
Two face encoders (one for sketches, one for photos) are fine-tuned together
with contrastive (InfoNCE) loss so a witness sketch lands near its matching
photo in a shared embedding space — and far from every non-matching photo in
the same training batch.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DualEncoder(nn.Module):
    """One branch per modality, projected into a shared normalized space."""

    def __init__(self, embed_dim: int = 512, backbone: str = "facenet"):
        super().__init__()
        if backbone == "facenet":
            from facenet_pytorch import InceptionResnetV1
            self.sketch = InceptionResnetV1(pretrained="vggface2")
            self.photo = InceptionResnetV1(pretrained="vggface2")
            feat_dim = 512
        else:
            raise ValueError(backbone)
        self.sketch_proj = nn.Linear(feat_dim, embed_dim) if feat_dim != embed_dim else nn.Identity()
        self.photo_proj = nn.Linear(feat_dim, embed_dim) if feat_dim != embed_dim else nn.Identity()

    def forward(self, sketches: torch.Tensor, photos: torch.Tensor):
        s = F.normalize(self.sketch_proj(self.sketch(sketches)), dim=-1)
        p = F.normalize(self.photo_proj(self.photo(photos)), dim=-1)
        return s, p

    def encode_sketch(self, sketches: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.sketch_proj(self.sketch(sketches)), dim=-1)

    def encode_photo(self, photos: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.photo_proj(self.photo(photos)), dim=-1)


class ToyEncoder(nn.Module):
    """Tiny conv encoder used only for the synthetic smoke test (no download,
    no pretrained VGGFace2 weights needed) — same interface as DualEncoder.
    """

    def __init__(self, embed_dim: int = 64, in_ch: int = 3):
        super().__init__()

        def branch():
            return nn.Sequential(
                nn.Conv2d(in_ch, 16, 3, stride=2, padding=1), nn.ReLU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool2d(4),
                nn.Flatten(),
                nn.Linear(32 * 4 * 4, embed_dim),
            )

        self.sketch = branch()
        self.photo = branch()

    def forward(self, sketches, photos):
        s = F.normalize(self.sketch(sketches), dim=-1)
        p = F.normalize(self.photo(photos), dim=-1)
        return s, p

    def encode_sketch(self, sketches):
        return F.normalize(self.sketch(sketches), dim=-1)

    def encode_photo(self, photos):
        return F.normalize(self.photo(photos), dim=-1)


def info_nce(s: torch.Tensor, p: torch.Tensor, temperature: float = 0.07) -> torch.Tensor:
    """Symmetric InfoNCE: sketch i should match photo i, every other photo in
    the batch is a negative, and the same holds in the photo->sketch direction.
    """
    logits = s @ p.T / temperature
    targets = torch.arange(len(s), device=s.device)
    return (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)) / 2


def rank_k(sketch_emb, photo_emb, ks=(1, 5, 10)) -> dict[str, float]:
    """sketch_emb[i] and photo_emb[i] must be the same identity. Returns the
    fraction of sketches whose true photo is ranked in the top-k by similarity.
    """
    sim = sketch_emb @ photo_emb.T
    diag = sim.diagonal()
    beaten = (sim > diag[:, None]).sum(1)  # how many photos rank above the true match
    return {f"rank-{k}": float((beaten < k).float().mean()) for k in ks}
