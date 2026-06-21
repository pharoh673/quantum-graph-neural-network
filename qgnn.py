"""Permutation-equivariant Quantum Graph Neural Network.

Mapping (see README):
    qubit            = graph node
    IsingZZ on (u,v) = entangling gate on edge (u,v)  -> "message passing"
    theta[l]         = shared trainable angle for *every* edge in layer l (weight sharing)
    phi[l]           = shared trainable single-qubit update angle in layer l
    <Z_v>            = node embedding / activation (drawn as node colour)

The circuit topology is rebuilt for whatever graph it is handed, but the
trainable parameter vector has a FIXED size (2*L + head) independent of graph
size.  That fixed size is exactly what lets us add/remove nodes and edges at
inference time without touching the weights, and -- together with node pooling
-- is what makes the model permutation-equivariant.
"""
from __future__ import annotations

import functools
import math
from typing import List, Sequence, Tuple

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn

Edge = Tuple[int, int]


# --------------------------------------------------------------------------- #
# QNode factory (one cached QNode per (#qubits, device))
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=64)
def _make_qnode(n: int, device_name: str):
    """Return a QNode on ``n`` wires.

    The edge list is passed as a *runtime* argument, so a single QNode handles
    any edge set on ``n`` nodes -- PennyLane re-traces the Python control flow
    each call.  Only ``features``/``theta``/``phi`` are torch tensors and carry
    gradients; ``edges`` and ``stop_layer`` are plain Python.
    """
    dev = qml.device(device_name, wires=max(n, 1))

    @qml.qnode(dev, interface="torch", diff_method="adjoint")
    def circuit(features, theta, phi, edges, stop_layer):
        L = theta.shape[0] if stop_layer is None else stop_layer
        # 1) node encoding: one qubit per node
        for v in range(n):
            qml.RY(math.pi * features[v], wires=v)
        # 2) L message-passing layers
        for layer in range(L):
            # entangle along every edge with the SAME shared angle (weight sharing)
            for (u, v) in edges:
                qml.IsingZZ(theta[layer], wires=[u, v])
            # shared single-qubit node update
            for v in range(n):
                qml.RX(phi[layer], wires=v)
        # 3) readout: per-node <Z>
        return [qml.expval(qml.PauliZ(v)) for v in range(n)]

    return circuit


def node_expvals(
    features: torch.Tensor,
    edges: Sequence[Edge],
    theta: torch.Tensor,
    phi: torch.Tensor,
    device_name: str = "lightning.qubit",
    stop_layer: int | None = None,
) -> torch.Tensor:
    """Run the circuit and return the per-node ``<Z_v>`` vector, shape ``(n,)``.

    ``stop_layer`` truncates message passing after that many layers -- used by
    the visualiser to animate information flowing hop by hop.
    """
    n = features.shape[0]
    if n == 0:
        return torch.empty(0)
    qnode = _make_qnode(int(n), device_name)
    out = qnode(features, theta, phi, tuple(map(tuple, edges)), stop_layer)
    return torch.stack(list(out)) if isinstance(out, (list, tuple)) else out


# --------------------------------------------------------------------------- #
# Pooling
# --------------------------------------------------------------------------- #
POOL_DIM = 4


def pool_nodes(z: torch.Tensor, mode: str = "mean") -> torch.Tensor:
    """Permutation-invariant pool of node embeddings -> fixed-size vector.

    We return four order-invariant statistics ``[<z>, <z^2>, min z, max z]``.
    All four are invariant to node relabeling and independent of graph size, so
    they preserve the permutation symmetry while giving the tiny linear head
    enough signal to separate the classes crisply.
    """
    if z.numel() == 0:
        return torch.zeros(POOL_DIM)
    if mode == "sum":
        first = z.sum()
        second = (z ** 2).sum()
    else:  # mean (default)
        first = z.mean()
        second = (z ** 2).mean()
    return torch.stack([first, second, z.min(), z.max()])


# --------------------------------------------------------------------------- #
# Full model: quantum message passing + tiny classical head
# --------------------------------------------------------------------------- #
class QGNN(nn.Module):
    """QGNN with shared per-layer angles and a small linear readout head."""

    def __init__(
        self,
        L: int = 2,
        n_classes: int = 2,
        pool: str = "mean",
        device_name: str = "lightning.qubit",
    ):
        super().__init__()
        self.L = L
        self.pool = pool
        self.device_name = device_name
        # shared message-passing angles (fixed size, independent of graph size)
        self.theta = nn.Parameter(0.1 * torch.randn(L))
        self.phi = nn.Parameter(0.1 * torch.randn(L))
        # tiny classical head on the pooled vector
        self.head = nn.Linear(POOL_DIM, n_classes)

    # -- single graph -------------------------------------------------------
    def node_embeddings(
        self, features: torch.Tensor, edges: Sequence[Edge], stop_layer: int | None = None
    ) -> torch.Tensor:
        return node_expvals(
            features, edges, self.theta, self.phi, self.device_name, stop_layer
        )

    def forward_one(
        self, features: torch.Tensor, edges: Sequence[Edge]
    ) -> torch.Tensor:
        z = self.node_embeddings(features, edges)
        pooled = pool_nodes(z, self.pool)
        return self.head(pooled)  # logits, shape (n_classes,)

    # -- batch (python loop; graphs have different sizes) -------------------
    def forward(self, graphs: List[Tuple[torch.Tensor, Sequence[Edge]]]) -> torch.Tensor:
        logits = [self.forward_one(f, e) for (f, e) in graphs]
        return torch.stack(logits)  # (batch, n_classes)

    @torch.no_grad()
    def predict_proba(self, features: torch.Tensor, edges: Sequence[Edge]) -> torch.Tensor:
        return torch.softmax(self.forward_one(features, edges), dim=-1)


# --------------------------------------------------------------------------- #
# Self-test: forward pass + permutation equivariance (run before training)
# --------------------------------------------------------------------------- #
def _permute_graph(features: torch.Tensor, edges: Sequence[Edge], perm: np.ndarray):
    """Relabel nodes by ``perm`` (perm[old] = new)."""
    new_features = features[np.argsort(perm)]  # node at new position i is old node argsort(perm)[i]
    inv = perm
    new_edges = [(int(inv[u]), int(inv[v])) for (u, v) in edges]
    return new_features, new_edges


def permutation_test(model: QGNN, n: int = 4, tol: float = 1e-4, trials: int = 5) -> float:
    """Return the max prediction delta over random node relabelings."""
    torch.manual_seed(0)
    np.random.seed(0)
    features = torch.rand(n)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]
    base = model.predict_proba(features, edges)
    max_delta = 0.0
    for _ in range(trials):
        perm = np.random.permutation(n)
        f2, e2 = _permute_graph(features, edges, perm)
        p2 = model.predict_proba(f2, e2)
        max_delta = max(max_delta, float((base - p2).abs().max()))
    return max_delta


if __name__ == "__main__":
    from config import CONFIG, seed_everything

    seed_everything()
    model = QGNN(L=CONFIG.L, n_classes=CONFIG.n_classes, pool=CONFIG.pool)

    # forward pass on a 4-node graph returns finite logits
    feats = torch.rand(4)
    edges = [(0, 1), (1, 2), (2, 3), (3, 0)]
    logits = model.forward_one(feats, edges)
    assert torch.isfinite(logits).all(), "non-finite logits!"
    print("forward pass OK, logits =", logits.detach().numpy())

    # permutation test must pass BEFORE any training
    delta = permutation_test(model)
    print(f"permutation max delta = {delta:.2e}  ->  {'PASS' if delta < 1e-4 else 'FAIL'}")
    assert delta < 1e-4, "permutation equivariance broken!"
    print("qgnn.py self-test passed.")
