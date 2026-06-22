"""Architecture-as-a-graph variational quantum model for 1-D regression.

The GUI lets you *design the model* by drawing a graph:

    node  = a qubit
    edge  = an entangling gate (IsingZZ) between two qubits

That graph defines a variational quantum circuit.  We then TRAIN it (Adam) on a
small regression dataset and read off its accuracy (R^2).  Different
architectures -> different accuracy:

  * With NO edges the measured output of each qubit is an independent, low-
    frequency function of x (frequency <= number of reuploading layers L).
    A sum of such functions still has frequency <= L, so it CANNOT fit a higher
    frequency target like sin(3x).
  * EDGES (entanglement) let the qubits combine their data encodings, unlocking
    higher frequencies -> the model can finally fit the curve.

So entangling edges aren't decoration: they change what the model can represent.
"""
from __future__ import annotations

import functools
import math
from typing import List, Tuple

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn

Edge = Tuple[int, int]


# --------------------------------------------------------------------------- #
# dataset
# --------------------------------------------------------------------------- #
def _target(kind: str, x: np.ndarray) -> np.ndarray:
    if kind == "chirp":      # frequency-sweep wave: gets wigglier toward the edges
        return np.sin(1.2 * x * x)
    if kind == "multi":      # two mixed frequencies
        return np.sin(2 * x) + 0.7 * np.sin(5 * x)
    if kind == "sine":       # simple single frequency
        return np.sin(3 * x)
    raise ValueError(kind)


_NAMES = {
    "chirp": "chirp wave  sin(1.2·x²)",
    "multi": "mixed wave  sin(2x)+0.7·sin(5x)",
    "sine": "sin(3x)",
}


def make_dataset(kind: str = "chirp", n: int = 60, noise: float = 0.03,
                 seed: int = 0):
    """A 1-D regression dataset, split into train / test subsets.

    Default is the ``chirp`` wave -- hard enough that accuracy improves
    *gradually* as you add qubits and entangling edges.
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(-math.pi, math.pi, n).astype(np.float32)
    y = _target(kind, x).astype(np.float32)
    y = y / (np.max(np.abs(y)) + 1e-9)               # normalise to ~[-1, 1]
    y = y + rng.normal(0, noise, n).astype(np.float32)
    idx = rng.permutation(n)
    n_test = max(n // 3, 1)
    te, tr = idx[:n_test], idx[n_test:]
    return {
        "x_train": torch.tensor(x[tr]), "y_train": torch.tensor(y[tr]),
        "x_test": torch.tensor(x[te]), "y_test": torch.tensor(y[te]),
        "kind": kind, "name": _NAMES[kind],
    }


# backwards-compatible alias
def make_sine_dataset(seed: int = 0):
    return make_dataset("chirp", seed=seed)


# --------------------------------------------------------------------------- #
# circuit (rebuilt per architecture; cached)
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=128)
def _qnode(n: int, edges: Tuple[Edge, ...], L: int):
    dev = qml.device("default.qubit", wires=max(n, 1))

    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(x, rot, ent):
        for l in range(L):
            for q in range(n):                       # data re-uploading (broadcast over batch)
                qml.RX(x, wires=q)
            for q in range(n):                       # trainable single-qubit rotations
                qml.RY(rot[l, q, 0], wires=q)
                qml.RZ(rot[l, q, 1], wires=q)
            for k, (u, v) in enumerate(edges):       # entangling gates = the edges you drew
                qml.IsingZZ(ent[l, k], wires=[u, v])
        return [qml.expval(qml.PauliZ(q)) for q in range(n)]

    return circuit


class ArchVQC(nn.Module):
    """A variational circuit whose entangling topology is the drawn graph."""

    def __init__(self, n: int, edges: List[Edge], L: int = 2, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.n = n
        self.edges = tuple(tuple(e) for e in edges)
        self.L = L
        self.rot = nn.Parameter(0.1 * torch.randn(L, max(n, 1), 2))
        self.ent = nn.Parameter(0.1 * torch.randn(L, max(len(self.edges), 1)))
        self.a = nn.Parameter(0.1 * torch.randn(max(n, 1)))   # readout weights
        self.b = nn.Parameter(torch.zeros(1))                 # bias
        self._circuit = _qnode(n, self.edges, L) if n > 0 else None

    def n_params(self) -> int:
        return self.L * self.n * 2 + self.L * len(self.edges) + self.n + 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.n == 0:
            return self.b.expand(x.shape[0])
        out = self._circuit(x, self.rot, self.ent)   # list of (batch,) tensors
        z = torch.stack(list(out), dim=-1).to(self.a.dtype)   # (batch, n)
        return z @ self.a + self.b


# --------------------------------------------------------------------------- #
# persistent process worker (runs in a SEPARATE process so the GUI never blocks)
# --------------------------------------------------------------------------- #
def persistent_worker(cmd_q, res_q, stop_ev):
    """Long-lived training process.

    Started ONCE at GUI launch (so PyTorch/PennyLane import only once and every
    Train press is instant). It waits for jobs on ``cmd_q``, trains, and streams
    snapshots back on ``res_q``.  A job is cancelled by setting ``stop_ev`` — the
    worker abandons the current run and returns to waiting (no process is ever
    killed, which avoids Queue-teardown hangs on Windows).
    """
    import torch as _torch

    while True:
        job = cmd_q.get()                 # blocks until there is work
        if job is None:                   # shutdown sentinel
            return
        stop_ev.clear()                   # this job owns the stop flag now
        try:
            _run_job(job, res_q, stop_ev, _torch)
        except Exception as exc:          # surface failures instead of hanging
            res_q.put({"id": job.get("id"), "error": repr(exc), "done": True})


def _run_job(job, res_q, stop_ev, _torch):
    jid = job["id"]
    n, edges = job["n"], [tuple(e) for e in job["edges"]]
    L, lr, epochs, chunk = job["L"], job["lr"], job["epochs"], job["chunk"]
    d = job["data"]
    xtr = _torch.tensor(d["x_train"]); ytr = _torch.tensor(d["y_train"])
    xte = _torch.tensor(d["x_test"]); yte = _torch.tensor(d["y_test"])
    xg = _torch.tensor(d["grid"])
    model = ArchVQC(n, edges, L=L, seed=0)
    opt = _torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for ep in range(1, epochs + 1):
        if stop_ev.is_set():              # cancelled by the GUI -> abandon job
            return
        opt.zero_grad()
        loss = ((model(xtr) - ytr) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
        if ep % chunk == 0 or ep == epochs:
            with _torch.no_grad():
                pred = model(xg).detach().numpy().astype("float32")
                r2te = r2_score(model(xte), yte)
                r2tr = r2_score(model(xtr), ytr)
            a = model.a.detach().abs().numpy().astype("float32")
            res_q.put({"id": jid, "ep": ep, "pred": pred, "losses": list(losses),
                       "r2_te": r2te, "r2_tr": r2tr, "loss": losses[-1], "a": a,
                       "n_params": model.n_params(), "done": ep >= epochs})


# --------------------------------------------------------------------------- #
# training + metric
# --------------------------------------------------------------------------- #
def r2_score(pred: torch.Tensor, y: torch.Tensor) -> float:
    ss_res = ((y - pred) ** 2).sum()
    ss_tot = ((y - y.mean()) ** 2).sum() + 1e-12
    return float(1.0 - ss_res / ss_tot)


def train_arch(n: int, edges: List[Edge], data: dict, L: int = 2,
               epochs: int = 200, lr: float = 0.1, seed: int = 0):
    """Train the architecture on the dataset; return model, loss curve, R^2s."""
    model = ArchVQC(n, edges, L=L, seed=seed)
    xtr, ytr = data["x_train"], data["y_train"]
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((model(xtr) - ytr) ** 2).mean()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    with torch.no_grad():
        r2_tr = r2_score(model(xtr), ytr)
        r2_te = r2_score(model(data["x_test"]), data["y_test"])
    return model, losses, r2_tr, r2_te


if __name__ == "__main__":
    data = make_dataset("chirp", seed=0)
    print(f"dataset: {data['name']}  "
          f"({len(data['x_train'])} train / {len(data['x_test'])} test)")
    trials = [
        ("2 qubits, no edges", 2, []),
        ("2 qubits, 1 edge", 2, [(0, 1)]),
        ("3 qubits, no edges", 3, []),
        ("3 qubits, chain", 3, [(0, 1), (1, 2)]),
        ("4 qubits, chain", 4, [(0, 1), (1, 2), (2, 3)]),
        ("4 qubits, dense", 4, [(0, 1), (1, 2), (2, 3), (0, 2), (1, 3)]),
    ]
    for name, n, edges in trials:
        m, losses, r2tr, r2te = train_arch(n, edges, data, L=3, epochs=250, lr=0.1)
        print(f"{name:<22s} params={m.n_params():3d}  "
              f"train R2={r2tr:+.3f}  test R2={r2te:+.3f}")
