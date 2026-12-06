import os, pandas as pd
from config import *

rows = []
for root, _, files in os.walk(DATA_ROOT):
    for f in files:
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            p = os.path.join(root, f)
            parts = p.replace("\\", "/").split("/")
            source = "original" if any("Original" in x for x in parts) else "augmented"
            label = next((c for c in CLASSES if c in parts), None)
            rows.append(dict(path=p, label=label, source=source))
df = pd.DataFrame(rows)
df.to_csv("splits/index.csv", index=False)
print(df.groupby(["source", "label"]).size().unstack())
print("Total:", len(df))