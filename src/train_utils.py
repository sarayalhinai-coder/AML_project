"""Shared train/eval loop. Used by BOTH the baseline and the GA hybrid.
Data loading comes from dataset.py (get_dataloaders)."""
import pandas as pd, torch, torch.nn as nn


def run_epoch(model, loader, device, opt=None):
    """One pass over the data. Learns only if an optimizer is given."""
    model.train(opt is not None)
    loss_fn, total, ys, ps = nn.CrossEntropyLoss(), 0.0, [], []
    with torch.set_grad_enabled(opt is not None):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = loss_fn(out, y)
            if opt:
                opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(y)
            ys.append(y.cpu()); ps.append(out.argmax(1).cpu())
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()
    return total / len(y), (y == p).mean(), y, p


def evaluate(model, loader, device):
    return run_epoch(model, loader, device)


def fit(model, train_dl, val_dl, device, epochs, lr, wd=1e-4, ckpt=None):
    """Train on train, check on val (never test). Restores best-val weights; returns history DataFrame."""
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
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
