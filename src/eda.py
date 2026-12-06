# src/eda.py
import pandas as pd, matplotlib.pyplot as plt, random
from PIL import Image
from pathlib import Path

df = pd.read_csv("splits/all_images.csv")
out = Path("results/eda"); out.mkdir(parents=True, exist_ok=True)

# 1. Class balance
for src, g in df.groupby("source"):
    g["label"].value_counts().plot(kind="bar", title=f"Class distribution – {src}")
    plt.tight_layout(); plt.savefig(out/f"class_balance_{src}.png", dpi=200); plt.clf()

# 2. Image sizes / modes (sample 2000 per source to be quick)
sizes = []
for _, r in df.groupby("source").sample(2000, random_state=42).iterrows():
    with Image.open(r.path) as im:
        sizes.append({"source": r.source, "w": im.size[0], "h": im.size[1], "mode": im.mode})
sz = pd.DataFrame(sizes)
print(sz.groupby("source")[["w", "h"]].describe())
print(sz["mode"].value_counts())

# 3. Sample grid: 1 row per class, 5 images each
random.seed(42)
classes = sorted(df.label.unique())
fig, ax = plt.subplots(len(classes), 5, figsize=(12, 10))
for i, c in enumerate(classes):
    paths = df[(df.label == c) & (df.source == "original")].path.tolist()
    for j, p in enumerate(random.sample(paths, 5)):
        ax[i, j].imshow(Image.open(p).convert("L"), cmap="gray"); ax[i, j].axis("off")
    ax[i, 0].set_title(c, loc="left")
plt.tight_layout(); plt.savefig(out/"sample_grid.png", dpi=200)