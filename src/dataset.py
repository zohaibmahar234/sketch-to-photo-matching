"""
CUHK Face Sketch dataset (CUFS): aligned (sketch, photo) pairs, split by
identity so no test person's face appears in training in either modality.

Expected layout after alignment (see preprocess.py):
    data/cufs/photos/<id>.png   160x160, eyes aligned
    data/cufs/sketches/<id>.png 160x160, eyes aligned
"""
from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    from PIL import Image
except ImportError:  # Pillow is only needed for real images, not the synthetic demo
    Image = None


def list_ids(root: Path) -> list[str]:
    root = Path(root)
    photo_ids = {p.stem for p in (root / "photos").glob("*.png")}
    sketch_ids = {p.stem for p in (root / "sketches").glob("*.png")}
    return sorted(photo_ids & sketch_ids)


def person_split(ids: list[str], test_fraction: float = 0.2, seed: int = 0) -> tuple[list[str], list[str]]:
    ids = sorted(ids)
    rng = random.Random(seed)
    rng.shuffle(ids)
    n_test = max(1, int(len(ids) * test_fraction))
    return ids[n_test:], ids[:n_test]


def augment_sketch(arr: np.ndarray, rng: np.random.RandomState) -> np.ndarray:
    """Small rotation/shift/contrast jitter — real hand sketches vary a lot
    more than photos do, so the sketch branch gets heavier augmentation.
    """
    if Image is not None:
        img = Image.fromarray(arr)
        angle = rng.uniform(-8, 8)
        img = img.rotate(angle, resample=Image.BILINEAR, fillcolor=(0, 0, 0))
        dx, dy = rng.randint(-5, 6), rng.randint(-5, 6)
        img = img.transform(img.size, Image.AFFINE, (1, 0, dx, 0, 1, dy))
        arr = np.asarray(img).astype(np.float32)
    contrast = rng.uniform(0.8, 1.2)
    arr = np.clip((arr - 127.5) * contrast + 127.5, 0, 255)
    return arr


class CUFSDataset(Dataset):
    def __init__(self, root: Path, ids: list[str], train: bool, size: int = 160, seed: int = 0):
        self.root = Path(root)
        self.ids = ids
        self.train = train
        self.size = size
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return len(self.ids)

    def _load(self, path: Path) -> np.ndarray:
        img = Image.open(path).convert("RGB").resize((self.size, self.size))
        return np.asarray(img).astype(np.float32)

    def __getitem__(self, i: int):
        pid = self.ids[i]
        sketch = self._load(self.root / "sketches" / f"{pid}.png")
        photo = self._load(self.root / "photos" / f"{pid}.png")
        if self.train:
            sketch = augment_sketch(sketch, self.rng)
        sketch_t = torch.from_numpy(((sketch / 127.5) - 1.0).transpose(2, 0, 1)).float()
        photo_t = torch.from_numpy(((photo / 127.5) - 1.0).transpose(2, 0, 1)).float()
        return sketch_t, photo_t, pid


def make_synthetic_dataset(n_people: int = 60, size: int = 32, seed: int = 0):
    """In-memory synthetic (sketch, photo) pairs: each identity is a random
    'face' image; the sketch is an edge-like transform of the photo plus
    noise, so a real encoder trained with InfoNCE has actual signal to learn,
    unlike pure random noise pairs.
    """
    rng = np.random.RandomState(seed)
    base = rng.rand(n_people, size, size, 3).astype(np.float32)
    sketches, photos = [], []
    for i in range(n_people):
        photo = base[i]
        # crude 'sketch': inverted + blurred-ish version, same identity signal
        sketch = 1.0 - photo + rng.randn(size, size, 3).astype(np.float32) * 0.05
        sketch = np.clip(sketch, 0, 1)
        sketches.append(sketch)
        photos.append(photo)
    sketches = np.stack(sketches)
    photos = np.stack(photos)
    ids = [f"p{i:03d}" for i in range(n_people)]
    return sketches, photos, ids


class InMemoryPairDataset(Dataset):
    def __init__(self, sketches: np.ndarray, photos: np.ndarray, ids: list[str]):
        self.sketches, self.photos, self.ids = sketches, photos, ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i: int):
        s = torch.from_numpy((self.sketches[i] * 2 - 1).transpose(2, 0, 1)).float()
        p = torch.from_numpy((self.photos[i] * 2 - 1).transpose(2, 0, 1)).float()
        return s, p, self.ids[i]
