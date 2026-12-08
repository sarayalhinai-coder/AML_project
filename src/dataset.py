# src/dataset.py
import random, numpy as np, pandas as pd, torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

CLASSES = ["NonDemented", "VeryMildDemented", "MildDemented", "ModerateDemented"]
MEAN, STD = [0.5]*3, [0.5]*3   # replace with train-set statistics later

def get_transforms(train, size=128):
    base = [transforms.Resize((size, size))]
    if train:   # light augmentation only, data is already pre-augmented
        base += [transforms.RandomRotation(10),
                 transforms.RandomAffine(0, translate=(0.05, 0.05)),
                 transforms.ColorJitter(brightness=0.1, contrast=0.1)]
    return transforms.Compose(base + [transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

class MRIDataset(Dataset):
    def __init__(self, csv, split, size=128):
        df = pd.read_csv(csv)
        self.df = df[df.split == split].reset_index(drop=True)
        self.tf = get_transforms(split == "train", size)
        self.c2i = {c: i for i, c in enumerate(CLASSES)}
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        return self.tf(Image.open(str(r.path).replace("\\", "/")).convert("RGB")), self.c2i[r.label]

def _seed_worker(wid):
    s = torch.initial_seed() % 2**32
    np.random.seed(s); random.seed(s)

def get_dataloaders(csv="splits/split_seed42.csv", bs=64, size=128, seed=42, workers=2):
    g = torch.Generator().manual_seed(seed)
    mk = lambda s, sh: DataLoader(MRIDataset(csv, s, size), batch_size=bs, shuffle=sh,
                                  num_workers=workers, worker_init_fn=_seed_worker, generator=g)
    return mk("train", True), mk("val", False), mk("test", False)