"""Model zoo: train several QGNNs of increasing complexity on ONE fixed dataset.

The interactive app (`interactive.py`) loads this zoo so you can switch between
models of different complexity and watch the accuracy change while you edit the
graph.  The dataset is fixed (the synthetic "does the graph contain a triangle?"
task) so the only thing that varies is the *model*.

Complexity axis = number of message-passing hops (L):
    L=0  no message passing  -> sees node features only, cannot really see edges
    L=1  shallow             -> 1 hop
    L=2  medium              -> 2 hops, enough to detect a triangle
    L=3  deep                -> 3 hops, most expressive

Run:
    python zoo.py            # trains the whole zoo, writes outputs/zoo/
"""
from __future__ import annotations

import json
import os
from typing import Dict, List

import torch
import torch.nn as nn

from config import CONFIG, SEED, seed_everything
from data import make_synthetic, train_val_split
from qgnn import QGNN

ZOO_DIR = os.path.join("outputs", "zoo")
TASK_NAME = "Does the graph contain a triangle?"
CLASS_NAMES = ("No triangle", "Has triangle")

# (key, label, hops L, pooling, one-line description)
VARIANTS = [
    ("L0", "L=0 · no hops",  0, "mean", "No message passing — sees node features only"),
    ("L1", "L=1 · shallow",  1, "mean", "1 hop of message passing"),
    ("L2", "L=2 · medium",   2, "mean", "2 hops — enough to detect a triangle"),
    ("L3", "L=3 · deep",     3, "mean", "3 hops — most expressive"),
]


def _accuracy(model: QGNN, data) -> float:
    if not data:
        return 0.0
    c = 0
    with torch.no_grad():
        for f, e, y in data:
            c += int(int(model.forward_one(f, e).argmax()) == y)
    return c / len(data)


def _fixed_dataset(cfg):
    """The single fixed dataset shared by every model in the zoo."""
    data = make_synthetic(cfg.n_train + cfg.n_val,
                          max_nodes=cfg.max_nodes_live, seed=SEED)
    return train_val_split(data, seed=SEED)


def train_zoo(cfg=CONFIG, epochs: int = 70) -> Dict:
    os.makedirs(ZOO_DIR, exist_ok=True)
    train_data, val_data = _fixed_dataset(cfg)
    print(f"[zoo] fixed dataset: {len(train_data)} train / {len(val_data)} val "
          f"(task: {TASK_NAME})")

    manifest = {
        "task": TASK_NAME,
        "class_names": list(CLASS_NAMES),
        "seed": SEED,
        "epochs": epochs,
        "n_train": len(train_data),
        "n_val": len(val_data),
        "models": [],
    }

    for key, label, L, pool, desc in VARIANTS:
        seed_everything()  # identical init/data handling for a fair comparison
        model = QGNN(L=L, n_classes=cfg.n_classes, pool=pool,
                     device_name=cfg.device_name())
        opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
        loss_fn = nn.CrossEntropyLoss()

        loss_curve, val_curve = [], []
        labels = torch.tensor([y for _, _, y in train_data])
        graphs = [(f, e) for f, e, _ in train_data]
        for ep in range(epochs):
            opt.zero_grad()
            loss = loss_fn(model(graphs), labels)
            loss.backward()
            opt.step()
            loss_curve.append(float(loss.item()))
            val_curve.append(_accuracy(model, val_data))

        tr_acc = _accuracy(model, train_data)
        va_acc = _accuracy(model, val_data)
        path = os.path.join(ZOO_DIR, f"{key}.pt")
        torch.save({
            "state_dict": model.state_dict(),
            "L": L, "pool": pool, "n_classes": cfg.n_classes,
        }, path)
        manifest["models"].append({
            "key": key, "label": label, "desc": desc, "L": L, "pool": pool,
            "train_acc": tr_acc, "val_acc": va_acc,
            "loss_curve": loss_curve, "val_curve": val_curve,
            "weights": os.path.basename(path),
        })
        print(f"[zoo] {label:<16s} train={tr_acc:.3f} val={va_acc:.3f}")

    with open(os.path.join(ZOO_DIR, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"[zoo] saved {len(VARIANTS)} models -> {ZOO_DIR}/")
    return manifest


def load_zoo() -> Dict:
    """Load the manifest and instantiate every model with its trained weights."""
    mpath = os.path.join(ZOO_DIR, "manifest.json")
    if not os.path.exists(mpath):
        raise SystemExit(
            f"No zoo at {mpath}. Run `python zoo.py` first.")
    with open(mpath) as fh:
        manifest = json.load(fh)
    for m in manifest["models"]:
        ckpt = torch.load(os.path.join(ZOO_DIR, m["weights"]),
                          map_location="cpu", weights_only=False)
        model = QGNN(L=ckpt["L"], n_classes=ckpt["n_classes"], pool=ckpt["pool"])
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        m["model"] = model
    return manifest


if __name__ == "__main__":
    train_zoo()
