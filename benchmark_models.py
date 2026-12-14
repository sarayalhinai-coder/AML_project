import glob, json, os, time
import pandas as pd, torch, torch.nn as nn
from model import SimpleCNN

IMG, N_CLASSES, REPEATS, WARMUP = 128, 4, 30, 5
device = "cuda" if torch.cuda.is_available() else "cpu"

def count_macs(model, x):
    total = [0]

    def conv_hook(m, i, o):
        total[0] += o.numel() // o.shape[0] * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]

    def lin_hook(m, i, o):
        total[0] += m.in_features * m.out_features

    hooks = [m.register_forward_hook(conv_hook) for m in model.modules() if isinstance(m, nn.Conv2d)]
    hooks += [m.register_forward_hook(lin_hook) for m in model.modules() if isinstance(m, nn.Linear)]
    with torch.no_grad():
        model(x[:1])
    for h in hooks:
        h.remove()
    return total[0]

@torch.no_grad()
def latency_ms(model, batch):
    x = torch.randn(batch, 3, IMG, IMG, device=device)
    for _ in range(WARMUP):
        model(x)
    times = []
    for _ in range(REPEATS):
        if device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1000 / batch)
    return float(pd.Series(times).median())

def main():
    specs = [("baseline", None, dict(channels=(32, 64, 128, 256), kernel=3, dropout=0.3, fc=128))]
    for mode in ["ga", "random"]:
        for f in sorted(glob.glob(f"results/{mode}_seed*/best_config.json")):
            seed = int(f.split("seed")[-1].split("/")[0])
            m = json.load(open(f))["model"]
            specs.append((mode, seed, dict(channels=tuple(m["channels"]), kernel=m["kernel"],
                                           dropout=m["dropout"], fc=m["fc"])))
    rows = []
    for name, seed, kw in specs:
        model = SimpleCNN(N_CLASSES, **kw).to(device).eval()
        x = torch.randn(2, 3, IMG, IMG, device=device)
        rows.append(dict(model=name, seed=seed, channels=str(list(kw["channels"])), kernel=kw["kernel"], fc=kw["fc"],
                         params=sum(p.numel() for p in model.parameters()),
                         mmacs=count_macs(model, x) / 1e6,
                         ms_per_img_bs1=latency_ms(model, 1), ms_per_img_bs64=latency_ms(model, 64),
                         device=torch.cuda.get_device_name(0) if device == "cuda" else "cpu"))
        print(rows[-1])
    os.makedirs("results", exist_ok=True)
    pd.DataFrame(rows).to_csv("results/benchmark_models.csv", index=False)
    print("saved results/benchmark_models.csv")

if __name__ == "__main__":
    main()
