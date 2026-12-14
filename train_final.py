import argparse, json, os, random, time
import numpy as np, pandas as pd, torch, torch.nn as nn
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from dataset import CLASSES, get_dataloaders
from model import SimpleCNN
from train_utils import evaluate, run_epoch

def fit_config(model, train_dl, val_dl, device, epochs, cfg, ckpt=None):
    model.to(device)
    lr, wd = cfg["train"]["lr"], cfg["train"]["weight_decay"]
    if cfg["train"]["optimizer"] == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    else:
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=wd)
    hist, best, state = [], -1, None
    for ep in range(1, epochs + 1):
        tl, ta, _, _ = run_epoch(model, train_dl, device, opt)
        vl, va, _, _ = run_epoch(model, val_dl, device)
        hist.append(dict(epoch=ep, train_loss=tl, train_acc=ta, val_loss=vl, val_acc=va))
        print(f"ep {ep:02d} train {tl:.4f}/{ta:.4f} val {vl:.4f}/{va:.4f}")
        if va > best:
            best, state = va, {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(state)
    if ckpt:
        torch.save(state, ckpt)
    return pd.DataFrame(hist)

def main():
    a = argparse.ArgumentParser()
    a.add_argument("--mode", choices=["ga", "random"], required=True)
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--split", default="splits/split_seed42.csv")
    a.add_argument("--epochs", type=int, default=20)
    a.add_argument("--img_size", type=int, default=128)
    a.add_argument("--search_dir", default=None)
    a.add_argument("--out", default=None)
    a = a.parse_args()

    search_dir = a.search_dir or f"results/{a.mode}_seed{a.seed}"
    out = a.out or f"results/hybrid_{a.mode}_seed{a.seed}"
    os.makedirs(out, exist_ok=True)
    cfg = json.load(open(f"{search_dir}/best_config.json"))
    summ = json.load(open(f"{search_dir}/summary.json"))

    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bs = cfg["train"]["batch_size"]
    train_dl, val_dl, test_dl = get_dataloaders(a.split, bs, a.img_size, a.seed)
    m = cfg["model"]
    model = SimpleCNN(len(CLASSES), channels=tuple(m["channels"]), kernel=m["kernel"],
                      dropout=m["dropout"], fc=m["fc"])
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == cfg["params"], f"param count {n_params} != searched model {cfg['params']}"
    json.dump({**vars(a), "classes": CLASSES, "device": device, "chromosome": cfg["genes"]},
              open(f"{out}/config.json", "w"), indent=2)

    t0 = time.time()
    hist = fit_config(model, train_dl, val_dl, device, a.epochs, cfg, ckpt=f"{out}/best.pt")
    train_time = time.time() - t0
    hist.to_csv(f"{out}/history.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for i, k in enumerate(["loss", "acc"]):
        ax[i].plot(hist.epoch, hist[f"train_{k}"], label="train"); ax[i].plot(hist.epoch, hist[f"val_{k}"], label="val")
        ax[i].set_title(k); ax[i].set_xlabel("epoch"); ax[i].legend()
    plt.tight_layout(); plt.savefig(f"{out}/curves.png", dpi=150)

    t1 = time.time()
    _, acc, y, p = evaluate(model, test_dl, device)
    search_min = summ["search_compute_min"]
    res = dict(seed=a.seed, mode=a.mode, params=n_params, train_time_s=train_time,
               infer_s_per_img=(time.time() - t1) / len(y),
               test_acc=float(acc), macro_f1=f1_score(y, p, average="macro"),
               macro_precision=precision_score(y, p, average="macro", zero_division=0),
               macro_recall=recall_score(y, p, average="macro", zero_division=0),
               per_class_f1=dict(zip(CLASSES, f1_score(y, p, average=None, labels=range(len(CLASSES))).tolist())),
               confusion_matrix=confusion_matrix(y, p, labels=range(len(CLASSES))).tolist(),
               search_evals=summ["n_evaluations"], search_min=search_min,
               total_compute_min=search_min + train_time / 60)
    json.dump(res, open(f"{out}/metrics.json", "w"), indent=2)
    print({k: v for k, v in res.items() if k != "confusion_matrix"})

if __name__ == "__main__":
    main()
