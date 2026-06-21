"""Datasets for the QGNN.

Two sources, selectable by flag:

1. synthetic (default for the live demo) -- small labelled graphs (6-10 nodes)
   whose label is a learnable graph property: "does the graph contain a
   triangle".  Class 0 graphs are trees/cycles (0 triangles); class 1 graphs
   have chords added to force triangles.  Node feature = normalised degree.
   The two classes are cleanly separable, so loss visibly drops within a clip.

2. MUTAG (the real run) -- loaded via torch_geometric's TUDataset if available,
   filtered to molecules with <= ``mutag_max_atoms`` atoms so #qubits stays
   simulable.  Node feature = atom-type index normalised to [0,1].
"""
from __future__ import annotations

from typing import List, Sequence, Tuple

import networkx as nx
import numpy as np
import torch

Graph = Tuple[torch.Tensor, List[Tuple[int, int]], int]  # (features, edges, label)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _from_nx(g: nx.Graph, label: int) -> Graph:
    """Build a (features, edges, label) sample from a networkx graph.

    Node feature = degree / (n-1)  (normalised to [0,1]).
    """
    g = nx.convert_node_labels_to_integers(g)
    n = g.number_of_nodes()
    deg = np.array([d for _, d in sorted(g.degree())], dtype=np.float32)
    denom = max(n - 1, 1)
    features = torch.tensor(deg / denom, dtype=torch.float32)
    edges = [(int(u), int(v)) for u, v in g.edges()]
    return features, edges, int(label)


def has_triangle(edges: Sequence[Tuple[int, int]], n: int) -> bool:
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(edges)
    return sum(nx.triangles(g).values()) > 0


# --------------------------------------------------------------------------- #
# synthetic generator
# --------------------------------------------------------------------------- #
def _random_triangle_free(n: int, rng: np.random.Generator) -> nx.Graph:
    """Tree or cycle -> guaranteed 0 triangles."""
    if rng.random() < 0.5:
        # random tree
        g = nx.random_labeled_tree(n, seed=int(rng.integers(1 << 30)))
    else:
        # simple cycle (n>3 => triangle-free)
        g = nx.cycle_graph(n)
    return g


def _random_with_triangles(n: int, rng: np.random.Generator) -> nx.Graph:
    """Start from a tree, add chords until at least one triangle exists."""
    g = nx.random_labeled_tree(n, seed=int(rng.integers(1 << 30)))
    nodes = list(g.nodes())
    attempts = 0
    while sum(nx.triangles(g).values()) == 0 and attempts < 50:
        u, v = rng.choice(nodes, size=2, replace=False)
        g.add_edge(int(u), int(v))
        attempts += 1
    return g


def make_synthetic(
    n_samples: int,
    min_nodes: int = 6,
    max_nodes: int = 10,
    seed: int = 0,
) -> List[Graph]:
    """Generate a balanced 'has-triangle' dataset."""
    rng = np.random.default_rng(seed)
    data: List[Graph] = []
    for i in range(n_samples):
        n = int(rng.integers(min_nodes, max_nodes + 1))
        label = i % 2  # balanced
        g = _random_with_triangles(n, rng) if label == 1 else _random_triangle_free(n, rng)
        # label from the actual graph (robust to generation failures)
        f, e, _ = _from_nx(g, label)
        true_label = int(has_triangle(e, f.shape[0]))
        data.append((f, e, true_label))
    return data


# --------------------------------------------------------------------------- #
# MUTAG loader (optional)
# --------------------------------------------------------------------------- #
def load_mutag(max_atoms: int = 14, seed: int = 0) -> List[Graph]:
    """Load MUTAG via torch_geometric, filtered to small molecules.

    Returns [] (with a printed note) if torch_geometric is not installed so the
    project still runs fully on the synthetic task.
    """
    try:
        from torch_geometric.datasets import TUDataset
    except Exception:
        print("[data] torch_geometric not installed -> MUTAG unavailable; "
              "use the synthetic dataset (default). Install with "
              "`pip install torch_geometric` to enable MUTAG.")
        return []

    ds = TUDataset(root="./.tudata", name="MUTAG")
    kept: List[Graph] = []
    n_total = len(ds)
    for d in ds:
        n = int(d.num_nodes)
        if n > max_atoms:
            continue
        # atom-type one-hot -> index, normalised to [0,1]
        x = d.x.numpy()
        atom_idx = x.argmax(axis=1).astype(np.float32)
        denom = max(x.shape[1] - 1, 1)
        features = torch.tensor(atom_idx / denom, dtype=torch.float32)
        ei = d.edge_index.numpy()
        edges = sorted({tuple(sorted((int(a), int(b)))) for a, b in zip(ei[0], ei[1])})
        label = int(d.y.item())
        kept.append((features, [tuple(e) for e in edges], label))
    print(f"[data] MUTAG: kept {len(kept)}/{n_total} molecules with <= {max_atoms} atoms.")
    return kept


# --------------------------------------------------------------------------- #
# split
# --------------------------------------------------------------------------- #
def train_val_split(data: List[Graph], val_frac: float = 0.33, seed: int = 0):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(data))
    n_val = int(len(data) * val_frac)
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    train = [data[i] for i in train_idx]
    val = [data[i] for i in val_idx]
    return train, val


if __name__ == "__main__":
    data = make_synthetic(20, seed=0)
    pos = sum(l for _, _, l in data)
    sizes = [f.shape[0] for f, _, _ in data]
    print(f"synthetic: {len(data)} graphs, {pos} positive, "
          f"sizes {min(sizes)}-{max(sizes)}")
    f, e, y = data[0]
    print("sample:", f.numpy().round(2), "edges", e, "label", y)
