# src/make_splits.py
import torch, numpy as np, pandas as pd
from torchvision import models, transforms
from PIL import Image
from sklearn.model_selection import train_test_split
from tqdm import tqdm

SEED = 42
torch.manual_seed(SEED); np.random.seed(SEED)
dev = "cuda" if torch.cuda.is_available() else "cpu"

df = pd.read_csv("splits/all_images.csv")

net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
net.fc = torch.nn.Identity(); net.eval().to(dev)
tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                         transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

@torch.no_grad()
def embed(paths, bs=64):
    out = []
    for i in tqdm(range(0, len(paths), bs)):
        x = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[i:i+bs]]).to(dev)
        out.append(torch.nn.functional.normalize(net(x), dim=1).cpu())
    return torch.cat(out)

orig = df[df.source == "original"].reset_index(drop=True)
aug = df[df.source == "augmented"].reset_index(drop=True)
orig["group_id"] = orig.index  # each original is its own group
E_o, E_a = embed(orig.path.tolist()), embed(aug.path.tolist())

# match each augmented image to nearest original of the SAME class
aug["group_id"], aug["match_sim"] = -1, 0.0
for c in orig.label.unique():
    oi = orig.index[orig.label == c].to_numpy()
    ai = aug.index[aug.label == c].to_numpy()
    sim = E_a[ai] @ E_o[oi].T
    best_sim, best = sim.max(1)
    aug.loc[ai, "group_id"] = oi[best.numpy()]
    aug.loc[ai, "match_sim"] = best_sim.numpy()

aug.to_csv("splits/augmented_matches.csv", index=False)
print(aug.match_sim.describe())          # inspect! see Step 4b

# split the ORIGINALS, stratified: 70/15/15
tr_idx, tmp_idx = train_test_split(orig.index, test_size=0.30, stratify=orig.label, random_state=SEED)
va_idx, te_idx = train_test_split(tmp_idx, test_size=0.50, stratify=orig.label[tmp_idx], random_state=SEED)
orig["split"] = "x"
orig.loc[tr_idx, "split"], orig.loc[va_idx, "split"], orig.loc[te_idx, "split"] = "train", "val", "test"

THRESH = 0.80   # tune after looking at the match_sim histogram
aug["split"] = aug.group_id.map(orig.split)
aug = aug[(aug.split == "train") & (aug.match_sim >= THRESH)]   # drop everything else

final = pd.concat([orig, aug], ignore_index=True)
final["is_augmented"] = final.source == "augmented"
final.to_csv(f"splits/split_seed{SEED}.csv", index=False)
print(final.groupby(["split", "label"]).size().unstack())