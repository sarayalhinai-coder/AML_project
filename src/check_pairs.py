# src/check_pairs.py
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

SEED = 42
out = Path("results/eda"); out.mkdir(parents=True, exist_ok=True)

# Rebuild the originals table exactly as in make_splits.py,
# so that group_id (an index into it) points to the right image
allimg = pd.read_csv("splits/all_images.csv")
orig = allimg[allimg.source == "original"].reset_index(drop=True)
aug = pd.read_csv("splits/augmented_matches.csv")

def pair_figure(rows, title, fname):
    n = len(rows)
    fig, ax = plt.subplots(2, n, figsize=(2.2 * n, 5))
    for j, (_, r) in enumerate(rows.iterrows()):
        o = orig.loc[r.group_id]
        ax[0, j].imshow(Image.open(r.path).convert("L"), cmap="gray")
        ax[0, j].set_title(f"{r.label}\nsim={r.match_sim:.3f}", fontsize=7)
        ax[1, j].imshow(Image.open(o.path).convert("L"), cmap="gray")
        ax[0, j].axis("off"); ax[1, j].axis("off")
    ax[0, 0].text(-0.1, 0.5, "Augmented", transform=ax[0, 0].transAxes,
                  rotation=90, va="center", ha="right")
    ax[1, 0].text(-0.1, 0.5, "Matched original", transform=ax[1, 0].transAxes,
                  rotation=90, va="center", ha="right")
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(out / fname, dpi=200)
    plt.close()

# 1. Ten random pairs
pair_figure(aug.sample(10, random_state=SEED),
            "Random augmented images and their matched originals",
            "match_pairs_random.png")

# 2. Ten WORST matches (lowest similarity): the most informative check
pair_figure(aug.nsmallest(10, "match_sim"),
            "Lowest-similarity matches",
            "match_pairs_worst.png")

# 3. Sanity assertions on the final split file
final = pd.read_csv(f"splits/split_seed{SEED}.csv")

assert final.path.is_unique, "A file path appears more than once!"

splits_per_group = final.groupby("group_id")["split"].nunique()
assert (splits_per_group == 1).all(), "A group_id appears in more than one split!"

assert not final[(final.split != "train") & (final.is_augmented)].shape[0], \
    "Augmented images found in val/test!"

print("All sanity checks passed.")
print(final.groupby(["split", "is_augmented"]).size())