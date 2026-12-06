# src/data_audit.py
from pathlib import Path
import pandas as pd

ROOT = Path("data")
SETS = {"augmented": ROOT/"AugmentedAlzheimerDataset", "original": ROOT/"OriginalDataset"}
rows = []
for name, d in SETS.items():
    for cls_dir in sorted(p for p in d.iterdir() if p.is_dir()):
        for f in cls_dir.glob("*"):
            if f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                rows.append({"source": name, "label": cls_dir.name, "path": str(f)})

df = pd.DataFrame(rows)
df.to_csv("splits/all_images.csv", index=False)
print(df.groupby(["source", "label"]).size().unstack(0))
print(df.groupby("source").size())