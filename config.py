"""Global configuration for the QGNN-viz project.

Everything that affects reproducibility or model size lives here so a reviewer
can read the whole story in one short file.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
SEED = 1234


def seed_everything(seed: int = SEED) -> None:
    """Seed Python, NumPy and Torch for a deterministic run."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except Exception:  # torch always present, but keep config import-light
        pass


# --------------------------------------------------------------------------- #
# Model / training hyper-parameters
# --------------------------------------------------------------------------- #
@dataclass
class Config:
    # --- quantum model -----------------------------------------------------
    L: int = 3                       # number of message-passing (entangling) layers / hops
    pool: str = "mean"               # node-pooling mode: "mean" or "sum"
    n_classes: int = 2               # binary classification everywhere here

    # --- device ------------------------------------------------------------
    use_gpu: bool = False            # --gpu flag flips this to lightning.gpu
    cpu_device: str = "lightning.qubit"
    gpu_device: str = "lightning.gpu"

    # --- graph-size caps (hard constraints from the brief) -----------------
    max_nodes_live: int = 10         # statevector sim cap for the live demo
    mutag_max_atoms: int = 14        # MUTAG molecules above this are dropped (documented)

    # --- training ----------------------------------------------------------
    lr: float = 0.12
    epochs: int = 70
    n_train: int = 64                # synthetic dataset sizes
    n_val: int = 32
    batch_examples_per_epoch: int = 3  # graphs sampled per epoch for the animation title

    # --- animation ---------------------------------------------------------
    fps: int = 12
    out_dir: str = "outputs"

    def device_name(self) -> str:
        return self.gpu_device if self.use_gpu else self.cpu_device


CONFIG = Config()
