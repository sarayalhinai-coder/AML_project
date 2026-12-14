import argparse, glob, json, subprocess, sys
from importlib import metadata
from pathlib import Path
import numpy as np, pandas as pd

ok_all = True

def check(cond, msg):
    global ok_all
    ok_all &= bool(cond)
    print(("  [ OK ] " if cond else "  [FAIL] ") + msg)

def cnn_params(channels, kernel, fc, n_classes=4):
    total, c_in = 0, 3
    for c in channels:
        total += c_in * c * kernel * kernel + c + 2 * c
        c_in = c
    return total + c_in * fc + fc + fc * n_classes + n_classes

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--rerun", type=int, default=None)
    args = ap.parse_args()

    print("1) package versions (requirements.txt vs installed)")
    mism = []
    raw = open("requirements.txt", "rb").read()
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig")
    for line in text.splitlines():
        if "==" in line:
            pkg, ver = line.strip().split("==")
            try:
                inst = metadata.version(pkg)
                if inst != ver:
                    mism.append(f"{pkg} pinned {ver}, installed {inst}")
            except metadata.PackageNotFoundError:
                mism.append(f"{pkg} not installed")
    print("  " + ("all pinned packages match" if not mism else f"{len(mism)} differences (informational):"))
    for m in mism[:12]:
        print("     -", m)

    print("2) leakage-free split")
    f = pd.read_csv("splits/split_seed42.csv")
    check(f.path.is_unique, "every image path appears once")
    check((f.groupby("group_id").split.nunique() == 1).all(), "every group_id (original + its copies) lives in ONE split")
    check(f[f.split != "train"].is_augmented.sum() == 0, "no augmented image in val/test")
    sizes = f.groupby("split").size().to_dict()
    check(sizes == {"test": 960, "train": 28066, "val": 960}, f"split sizes {sizes}")

    print("3) saved metrics vs confusion matrices")
    for p in sorted(glob.glob("results/*seed*/metrics.json")):
        m = json.load(open(p)); cm = np.array(m["confusion_matrix"], float)
        tp = np.diag(cm); prec = tp / np.maximum(cm.sum(0), 1); rec = tp / np.maximum(cm.sum(1), 1)
        f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
        check(abs(tp.sum() / cm.sum() - m["test_acc"]) < 1e-6 and abs(f1.mean() - m["macro_f1"]) < 1e-6, p)

    print("4) parameter counts recomputed from the architecture")
    check(cnn_params((32, 64, 128, 256), 3, 128) == 422788, "baseline = 422,788 parameters")
    for p in sorted(glob.glob("results/*_seed*/best_config.json")):
        c = json.load(open(p)); mm = c["model"]
        check(cnn_params(mm["channels"], mm["kernel"], mm["fc"]) == c["params"], f"{p}: {c['params']:,}")

    print("5) documented seeds / protocol of the saved baseline runs")
    for p in sorted(glob.glob("results/baseline_seed*/config.json")):
        c = json.load(open(p))
        check(c["epochs"] == 20 and c["split"].endswith("split_seed42.csv") and c["img_size"] == 128 and c["lr"] == 1e-3,
              f"{p}: seed {c['seed']}, 20 epochs, split_seed42, 128 px, lr 1e-3")

    if args.rerun is not None:
        print(f"6) re-running baseline seed {args.rerun} (this trains for ~25 min on a T4)")
        out = f"results/_rerun_baseline_seed{args.rerun}"
        subprocess.run([sys.executable, "src/train_baseline.py", "--seed", str(args.rerun), "--out", out], check=True)
        new = json.load(open(f"{out}/metrics.json")); old = json.load(open(f"results/baseline_seed{args.rerun}/metrics.json"))
        saved = [json.load(open(p)) for p in glob.glob("results/baseline_seed*/metrics.json")]
        spread = np.std([s["macro_f1"] for s in saved], ddof=1)
        for k in ("test_acc", "macro_f1"):
            print(f"   {k}: saved {old[k]:.4f}  rerun {new[k]:.4f}  diff {new[k] - old[k]:+.4f}")
        print(f"   seed-to-seed std of macro-F1 in the saved runs: {spread:.4f}  (a rerun diff of this size is expected)")
        print(f"   parameters equal: {new['params'] == old['params']}")

    print("\nRESULT:", "ALL STATIC CHECKS PASSED" if ok_all else "SOME CHECKS FAILED")
    sys.exit(0 if ok_all else 1)

if __name__ == "__main__":
    main()
