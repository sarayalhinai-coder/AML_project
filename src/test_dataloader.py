# src/test_dataloader.py
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent))   # so "from dataset import ..." works

import torch
import pandas as pd
from collections import Counter
from dataset import get_dataloaders, MRIDataset, CLASSES

CSV = "splits/split_seed42.csv"

if __name__ == "__main__":   # required on Windows when num_workers > 0
    train_loader, val_loader, test_loader = get_dataloaders(CSV, bs=64, size=128, workers=0)

    # 1. Batch shapes and value range
    x, y = next(iter(train_loader))
    print("Batch images:", x.shape)          # expect [64, 3, 128, 128]
    print("Batch labels:", y.shape, y.dtype) # expect [64], torch.int64
    print("Pixel range: min %.2f, max %.2f" % (x.min(), x.max()))  # about -1 to 1

    # 2. Label counts per split (read from the dataset, not just one batch)
    for name, loader in [("train", train_loader), ("val", val_loader), ("test", test_loader)]:
        ds = loader.dataset
        counts = Counter(ds.df.label)
        print(f"\n{name}: {len(ds)} images")
        for c in CLASSES:
            print(f"  {c:18s} {counts.get(c, 0)}")

    # 3. Val/test must contain no augmented images
    df = pd.read_csv(CSV)
    for s in ["val", "test"]:
        n_aug = df[(df.split == s) & (df.is_augmented)].shape[0]
        assert n_aug == 0, f"{s} contains {n_aug} augmented images!"
    print("\nOK: val/test contain no augmented images.")

    # 4. No overlap of file paths between splits
    sets = {s: set(df[df.split == s].path) for s in ["train", "val", "test"]}
    assert not (sets["train"] & sets["val"]) and not (sets["train"] & sets["test"]) \
        and not (sets["val"] & sets["test"]), "Paths overlap between splits!"
    print("OK: no path overlap between splits.")

    # 5. Reproducibility: the same seed should give the same first batch
    a, _ = next(iter(get_dataloaders(CSV, seed=42, workers=0)[1]))  # val loader, no random aug
    b, _ = next(iter(get_dataloaders(CSV, seed=42, workers=0)[1]))
    assert torch.equal(a, b), "Val batches differ between runs!"
    print("OK: val loader is deterministic.")

    # 6. Visual check of the training augmentation
    import matplotlib.pyplot as plt
    Path("results/eda").mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(2, 8, figsize=(16, 4.5))
    xs, ys = next(iter(train_loader))
    xv, yv = next(iter(val_loader))
    for j in range(8):
        ax[0, j].imshow((xs[j, 0] * 0.5 + 0.5), cmap="gray"); ax[0, j].set_title(CLASSES[ys[j]], fontsize=7)
        ax[1, j].imshow((xv[j, 0] * 0.5 + 0.5), cmap="gray"); ax[1, j].set_title(CLASSES[yv[j]], fontsize=7)
        ax[0, j].axis("off"); ax[1, j].axis("off")
    ax[0, 0].text(-0.1, 0.5, "Train", transform=ax[0, 0].transAxes, rotation=90, va="center", ha="right")
    ax[1, 0].text(-0.1, 0.5, "Val", transform=ax[1, 0].transAxes, rotation=90, va="center", ha="right")
    plt.tight_layout()
    plt.savefig("results/eda/loader_batches.png", dpi=200)
    print("Saved results/eda/loader_batches.png")