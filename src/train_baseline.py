"""Baseline run. From the repo root:  python src/train_baseline.py --seed 1"""
import argparse, json, os, random, time
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from dataset import CLASSES, get_dataloaders
from model import SimpleCNN
from train_utils import evaluate, fit


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--seed", type=int, default=1)          # training seed (the split stays fixed)
    a.add_argument("--split", default="splits/split_seed42.csv")
    a.add_argument("--epochs", type=int, default=20)
    a.add_argument("--lr", type=float, default=1e-3)
    a.add_argument("--batch_size", type=int, default=64)
    a.add_argument("--img_size", type=int, default=128)
    a.add_argument("--out", default=None)
    a = a.parse_args()
    out = a.out or f"results/baseline_seed{a.seed}"
    os.makedirs(out, exist_ok=True)

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_dl, val_dl, test_dl = get_dataloaders(a.split, a.batch_size, a.img_size, a.seed)
    model = SimpleCNN(len(CLASSES))
    n_params = sum(p.numel() for p in model.parameters())
    json.dump({**vars(a), "classes": CLASSES, "device": device}, open(f"{out}/config.json", "w"), indent=2)

    t0 = time.time()
    hist = fit(model, train_dl, val_dl, device, a.epochs, a.lr, ckpt=f"{out}/best.pt")
    train_time = time.time() - t0
    hist.to_csv(f"{out}/history.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for i, m in enumerate(["loss", "acc"]):
        ax[i].plot(hist.epoch, hist[f"train_{m}"], label="train"); ax[i].plot(hist.epoch, hist[f"val_{m}"], label="val")
        ax[i].set_title(m); ax[i].set_xlabel("epoch"); ax[i].legend()
    plt.tight_layout(); plt.savefig(f"{out}/curves.png", dpi=150)

    t1 = time.time()  # test set: used once, at the very end
    _, acc, y, p = evaluate(model, test_dl, device)
    res = dict(seed=a.seed, params=n_params, train_time_s=train_time, infer_s_per_img=(time.time() - t1) / len(y),
               test_acc=float(acc), macro_f1=f1_score(y, p, average="macro"),
               macro_precision=precision_score(y, p, average="macro", zero_division=0),
               macro_recall=recall_score(y, p, average="macro", zero_division=0),
               per_class_f1=dict(zip(CLASSES, f1_score(y, p, average=None).tolist())),
               confusion_matrix=confusion_matrix(y, p).tolist())
    json.dump(res, open(f"{out}/metrics.json", "w"), indent=2)
    print({k: v for k, v in res.items() if k != "confusion_matrix"})


if __name__ == "__main__":
    main()
