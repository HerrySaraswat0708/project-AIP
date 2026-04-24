from __future__ import annotations
from pathlib import Path
from typing import Tuple, List
from torch.utils.data import Dataset
from torchvision.datasets import ImageFolder, EuroSAT, OxfordIIITPet, Caltech101, DTD

IMAGENET_1K_CLASSNAMES = None  # Use folder names unless you provide a mapping.

class IndexedDataset(Dataset):
    def __init__(self, base: Dataset, classnames: List[str], image_paths=None):
        self.base = base; self.classnames = classnames; self.image_paths = image_paths
    def __len__(self): return len(self.base)
    def __getitem__(self, idx):
        x, y = self.base[idx]
        path = '' if self.image_paths is None else self.image_paths[idx]
        return x, int(y), int(idx), path


def _clean(names):
    return [str(n).replace('_', ' ').replace('-', ' ') for n in names]


def build_dataset(name: str, root: str, preprocess, download: bool=True) -> Tuple[Dataset, List[str]]:
    root = Path(root)
    n = name.lower()
    if n == 'imagenet':
        ds_root = root / 'imagenet' / 'val'
        base = ImageFolder(str(ds_root), transform=preprocess)
        classnames = _clean(base.classes)
        paths = [s[0] for s in base.samples]
        return IndexedDataset(base, classnames, paths), classnames
    if n == 'eurosat':
        base = EuroSAT(str(root), transform=preprocess, download=download)
        classnames = _clean(base.classes)
        paths = [getattr(base, 'root', '')] * len(base)
        return IndexedDataset(base, classnames, paths), classnames
    if n in {'pets', 'oxford_pets', 'oxfordiiitpet'}:
        base = OxfordIIITPet(str(root), split='test', target_types='category', transform=preprocess, download=download)
        classnames = _clean(base.classes)
        paths = getattr(base, '_images', [''] * len(base))
        return IndexedDataset(base, classnames, paths), classnames
    if n in {'caltech', 'caltech101'}:
        base = Caltech101(str(root), transform=preprocess, download=download)
        classnames = _clean(base.categories)
        paths = [''] * len(base)
        return IndexedDataset(base, classnames, paths), classnames
    if n == 'dtd':
        base = DTD(str(root), split='test', transform=preprocess, download=download)
        classnames = _clean(base.classes)
        paths = [p for p, _ in base._image_files]
        return IndexedDataset(base, classnames, paths), classnames
    raise ValueError(f'Unknown dataset: {name}')
