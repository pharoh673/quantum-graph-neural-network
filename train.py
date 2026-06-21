"""Train the QGNN and produce the 4-panel training animation.

Step 3 of the build order is the plain training loop (verifies the synthetic
task is learned).  Step 4 wires viz.FuncAnimation in and exports MP4 + GIF.

Usage:
    python train.py                      # synthetic task, CPU, video on
    python train.py --dataset mutag      # MUTAG-small (needs torch_geometric)
    python train.py --no-video           # just train + metrics + curve PNG
    python train.py --gpu                # use lightning.gpu (optional)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

from config import CONFIG, seed_everything
from data import load_mutag, make_synthetic, train_val_split
from qgnn import QGNN, permutation_test


def accuracy(model: QGNN, data) -> float:
    if not data:
        return 0.0
    correct = 0
    with torch.no_grad():
        for f, e, y in data:
            pred = int(model.forward_one(f, e).argmax())
            correct += int(pred == y)
    return correct / len(data)


def train_model(cfg, train_data, val_data) -> Dict:
    """Train and return a history dict with everything the animation needs."""
    model = QGNN(L=cfg.L, n_classes=cfg.n_classes, pool=cfg.pool,
                 device_name=cfg.device_name())

    # equivariance must hold before training (sanity)
    delta0 = permutation_test(model)
    print(f"[init] permutation max delta = {delta0:.2e} ({'PASS' if delta0 < 1e-4 else 'FAIL'})")

    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.CrossEntropyLoss()

    history = {
        "loss": [], "train_acc": [], "val_acc": [],
        "theta": [], "phi": [], "states": [],
    }

    for epoch in range(cfg.epochs):
        model.train()
        opt.zero_grad()
        logits = model([(f, e) for f, e, _ in train_data])
        labels = torch.tensor([y for _, _, y in train_data])
        loss = loss_fn(logits, labels)
        loss.backward()
        opt.step()

        tr_acc = accuracy(model, train_data)
        va_acc = accuracy(model, val_data)
        history["loss"].append(float(loss.item()))
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        history["theta"].append(model.theta.detach().cpu().numpy().copy())
        history["phi"].append(model.phi.detach().cpu().numpy().copy())
        history["states"].append(copy.deepcopy(model.state_dict()))

        if epoch % 5 == 0 or epoch == cfg.epochs - 1:
            print(f"epoch {epoch:3d} | loss {loss.item():.4f} | "
                  f"train acc {tr_acc:.3f} | val acc {va_acc:.3f}")

    delta1 = permutation_test(model)
    print(f"[final] permutation max delta = {delta1:.2e} "
          f"({'PASS' if delta1 < 1e-4 else 'FAIL'})")
    history["model"] = model
    history["perm_delta_final"] = delta1
    return history


def save_metrics(history: Dict, cfg, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    metrics = {
        "final_loss": history["loss"][-1],
        "final_train_acc": history["train_acc"][-1],
        "final_val_acc": history["val_acc"][-1],
        "best_val_acc": max(history["val_acc"]),
        "perm_delta_final": history["perm_delta_final"],
        "L": cfg.L, "lr": cfg.lr, "epochs": cfg.epochs, "seed": __import__("config").SEED,
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
        json.dump(metrics, fh, indent=2)
    print("[metrics]", json.dumps(metrics, indent=2))


def save_model(history: Dict, cfg, class_names, out_dir: str):
    """Persist trained weights + metadata for interactive.py to reload."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "model.pt")
    torch.save({
        "state_dict": history["model"].state_dict(),
        "L": cfg.L,
        "pool": cfg.pool,
        "n_classes": cfg.n_classes,
        "class_names": list(class_names),
    }, path)
    print(f"[model] saved {path}")


def save_static_curve(history: Dict, out_dir: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(history["loss"], color="#ff5a1f")
    ax1.set_title("Cost"); ax1.set_xlabel("iteration"); ax1.set_ylabel("loss")
    ax2.plot(history["train_acc"], label="train", color="#1f77b4")
    ax2.plot(history["val_acc"], label="val", color="#2ca02c")
    ax2.set_title("Accuracy %"); ax2.set_xlabel("iteration"); ax2.set_ylim(0, 1.02)
    ax2.legend()
    fig.tight_layout()
    path = os.path.join(out_dir, "training_curve.png")
    fig.savefig(path, dpi=110)
    plt.close(fig)
    print(f"[curve] saved {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["synthetic", "mutag"], default="synthetic")
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    cfg = CONFIG
    cfg.use_gpu = args.gpu
    if args.epochs:
        cfg.epochs = args.epochs
    seed_everything()

    # ---- data ----
    if args.dataset == "mutag":
        data = load_mutag(max_atoms=cfg.mutag_max_atoms, seed=__import__("config").SEED)
        if not data:
            print("Falling back to synthetic dataset.")
            args.dataset = "synthetic"
    if args.dataset == "synthetic":
        data = make_synthetic(cfg.n_train + cfg.n_val, max_nodes=cfg.max_nodes_live,
                              seed=__import__("config").SEED)

    train_data, val_data = train_val_split(data, seed=__import__("config").SEED)
    print(f"[data] {args.dataset}: {len(train_data)} train / {len(val_data)} val")

    class_names = (("No triangle", "Has triangle") if args.dataset == "synthetic"
                   else ("Non-mutagenic", "Mutagenic"))

    # ---- train ----
    history = train_model(cfg, train_data, val_data)
    save_metrics(history, cfg, cfg.out_dir)
    save_static_curve(history, cfg.out_dir)
    save_model(history, cfg, class_names, cfg.out_dir)

    # ---- animation (step 4) ----
    if not args.no_video:
        from viz import build_animation
        examples = val_data[:4] if len(val_data) >= 4 else val_data + train_data[:4]
        # balanced dataset gallery: 3 of each class
        neg = [g for g in train_data if g[2] == 0][:3]
        pos = [g for g in train_data if g[2] == 1][:3]
        gallery = neg + pos
        build_animation(history, examples, cfg, class_names=class_names,
                        dataset_samples=gallery)


if __name__ == "__main__":
    main()
