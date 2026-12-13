"""Student 5: final training of the GA's best solution, then one test evaluation.
Same data, training loop, epochs and saved files as Student 3's baseline (src/train_baseline.py);
only the settings found by Student 4's GA are different.
From the repo root:  python experiments/train_final_hybrid.py --seed 1"""
import argparse, json, os, platform, random, sys, time
import numpy as np, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

sys.path.insert(0, "src")
from dataset import CLASSES, get_dataloaders   # Student 2
from model import SimpleCNN                    # Student 3
from train_utils import evaluate, fit          # Student 3


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--seed", type=int, default=1)        # same training seeds as the baseline: 1, 2, 3
    a.add_argument("--split", default="splits/split_seed42.csv")
    a.add_argument("--epochs", type=int, default=20)     # same as the baseline
    a.add_argument("--img_size", type=int, default=128)
    a = a.parse_args()

    best = json.load(open(f"results/ga_seed{a.seed}/best_config.json"))   # Student 4's GA result
    out = f"results/hybrid_ga_seed{a.seed}"
    os.makedirs(out, exist_ok=True)

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_dl, val_dl, test_dl = get_dataloaders(a.split, best["train"]["batch_size"], a.img_size, a.seed)
    m = best["model"]
    model = SimpleCNN(len(CLASSES), channels=tuple(m["channels"]), kernel=m["kernel"],
                      dropout=m["dropout"], fc=m["fc"])
    n_params = sum(p.numel() for p in model.parameters())

    config = {**vars(a), "ga_best_config": best, "classes": CLASSES, "device": device,
              "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
              "python": platform.python_version(), "torch": torch.__version__}
    json.dump(config, open(f"{out}/config.json", "w"), indent=2)

    t0 = time.time()
    hist = fit(model, train_dl, val_dl, device, a.epochs, best["train"]["lr"],
               wd=best["train"]["weight_decay"], ckpt=f"{out}/best.pt")
    train_time = time.time() - t0
    hist.to_csv(f"{out}/history.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for i, k in enumerate(["loss", "acc"]):
        ax[i].plot(hist.epoch, hist[f"train_{k}"], label="train"); ax[i].plot(hist.epoch, hist[f"val_{k}"], label="val")
        ax[i].set_title(k); ax[i].set_xlabel("epoch"); ax[i].legend()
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
