"""Checks that every picture listed in the split CSV exists on this computer. Run from the repo root."""
import os
import pandas as pd

df = pd.read_csv("splits/split_seed42.csv")
df["exists"] = df.path.apply(os.path.exists)
print(df.groupby(["source", "split"]).exists.agg(found="sum", total="count"))
print("missing:", int((~df.exists).sum()), "of", len(df))
if (~df.exists).any():
    print("example missing path:", df[~df.exists].path.iloc[0])
