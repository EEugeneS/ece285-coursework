"""Deterministic, disjoint image splits of the assigned Histopathology collection."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def manifest_digest(root):
    return hashlib.sha256((Path(root) / "manifest.json.gz").read_bytes()).hexdigest()


class Histopathology(Dataset):
    def __init__(self, root, split, augment=False):
        root = Path(root)
        with gzip.open(root / "manifest.json.gz", "rt") as stream:
            manifest = json.load(stream)
        self.indices = manifest["splits"][split]
        self.images = np.load(root / "images.npy", mmap_mode="r")
        self.augment = augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        x = torch.from_numpy(self.images[self.indices[index]].copy()).permute(2, 0, 1).float() / 127.5 - 1
        if self.augment:
            if torch.rand(()) < .5:
                x = x.flip(-1)
            if torch.rand(()) < .5:
                x = x.flip(-2)
        return x
