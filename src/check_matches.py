# src/check_matches.py
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

aug = pd.read_csv("splits/augmented_matches.csv")
out = Path("results/eda"); out.mkdir(parents=True, exist_ok=True)

THRESH = 0.80  # same value used in make_splits.py

plt.figure(figsize=(8, 5))
plt.hist(aug["match_sim"], bins=60, color="steelblue", edgecolor="black")
plt.axvline(THRESH, color="red", linestyle="--", label=f"Threshold = {THRESH}")
plt.axvline(aug["match_sim"].median(), color="green", linestyle="-",
            label=f"Median = {aug['match_sim'].median():.3f}")
plt.xlabel("Cosine similarity to matched original")
plt.ylabel("Number of augmented images")
plt.title("Similarity between augmented images and their matched originals")
plt.legend()
plt.tight_layout()
plt.savefig(out / "match_sim_hist.png", dpi=200)
plt.show()

# How many images would each threshold drop?
for t in [0.80, 0.85, 0.90, 0.95]:
    print(f"threshold {t}: drops {(aug.match_sim < t).sum()} images "
          f"({(aug.match_sim < t).mean()*100:.2f}%)")