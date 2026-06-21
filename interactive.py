"""Interactive graph editor for the trained QGNN (step 5).

Load the trained weights and let the user reshape the *input graph* live while
the quantum model re-templates its circuit and re-predicts after every edit:

    Add node     -> click empty canvas  : new qubit + RY encoding gate
    Remove node  -> click a node        : drop that qubit and its incident edges
    Toggle edge  -> click two nodes     : add/remove the IsingZZ entangler
    Permute      -> button              : randomly relabel nodes; prediction must
                                          stay identical (equivariance proof)
    Reset        -> button              : reload the default seed graph

Because the message-passing angles are *shared* across edges and the readout is
a permutation-invariant pool, the fixed-size weight vector is reused unchanged
no matter how many nodes/edges the graph has -- that is exactly what makes live
editing (and the equivariance guarantee) possible.

Run:
    python interactive.py            # uses outputs/model.pt (run train.py first)
"""
from __future__ import annotations

import os
from typing import Dict, Tuple

import numpy as np
import torch

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.widgets import Button
import networkx as nx

from qgnn import QGNN, pool_nodes

# ---- palette -------------------------------------------------------------- #
NODE_CMAP = plt.get_cmap("YlOrRd")     # matches the training video
NODE_NORM = Normalize(vmin=-1.0, vmax=1.0)
EDGE_COLOR = "#ff7a3c"
BG = "#f5f6f8"
PANEL = "#ffffff"
INK = "#222831"
ACCENT = "#2d6cdf"
PRED_BAR = "#2ca02c"
IDLE_BAR = "#cfd3da"
BTN_IDLE = "#e7e9ee"
BTN_ACTIVE = "#cfe0ff"

PICK_RADIUS = 0.07                     # click tolerance in axis (0..1) coords
MODEL_PATH = os.path.join("outputs", "model.pt")


# --------------------------------------------------------------------------- #
# model loading
# --------------------------------------------------------------------------- #
def load_model(path: str = MODEL_PATH):
    if not os.path.exists(path):
        raise SystemExit(
            f"No trained model at {path}. Run `python train.py` first.")
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = QGNN(L=ckpt["L"], n_classes=ckpt["n_classes"], pool=ckpt["pool"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt.get("class_names", ["Class 0", "Class 1"])


# --------------------------------------------------------------------------- #
# editor
# --------------------------------------------------------------------------- #
class GraphEditor:
    """Stateful, click-driven graph editor wired to the QGNN."""

    MODES = [("add", "Add node"), ("remove", "Remove node"), ("edge", "Toggle edge")]

    def __init__(self, model: QGNN, class_names):
        self.model = model
        self.class_names = list(class_names)
        self.mode = "add"
        self.edge_anchor = None
        self.prev_probs = None
        self.perm_delta = None
        self.status = "Click empty space to add a node."

        # stable node ids -> (x, y) in [0,1]^2 ; edges are id pairs
        self.node_pos: Dict[int, Tuple[float, float]] = {}
        self.edges: set = set()
        self._next_id = 0

        self._build_figure()
        self._seed_graph()
        self.redraw()

    # ---- figure scaffolding ----------------------------------------------
    def _build_figure(self):
        self.fig = plt.figure(figsize=(12.5, 7.2), facecolor=BG)
        self.fig.canvas.manager.set_window_title("QGNN interactive editor")

        # title + status banner
        self.fig.text(0.5, 0.955, "Quantum Graph Neural Network — live editor",
                      ha="center", fontsize=15, fontweight="bold", color=INK)
        self.status_txt = self.fig.text(
            0.5, 0.915, "", ha="center", fontsize=10.5, color=ACCENT,
            fontstyle="italic")

        # graph canvas + colour legend
        self.ax = self.fig.add_axes([0.04, 0.20, 0.45, 0.66])
        self.ax.set_facecolor(PANEL)
        self.ax_cbar = self.fig.add_axes([0.505, 0.20, 0.013, 0.66])
        sm = mpl.cm.ScalarMappable(norm=NODE_NORM, cmap=NODE_CMAP)
        self.cbar = self.fig.colorbar(sm, cax=self.ax_cbar)
        self.cbar.set_label("node activation  ⟨Z_v⟩", fontsize=9, color=INK)
        self.cbar.ax.tick_params(labelsize=8)

        # prediction bars + stats
        self.ax_pred = self.fig.add_axes([0.68, 0.54, 0.29, 0.32])
        self.ax_stats = self.fig.add_axes([0.62, 0.20, 0.36, 0.27])
        self.ax_stats.set_axis_off()

        # bottom button bar: 3 modes (left) + 2 actions (right)
        self.mode_buttons = {}
        for i, (mode, label) in enumerate(self.MODES):
            bax = self.fig.add_axes([0.045 + i * 0.135, 0.05, 0.12, 0.075])
            b = Button(bax, label, color=BTN_IDLE, hovercolor="#dfe7f7")
            b.label.set_fontsize(10)
            b.on_clicked(self._set_mode(mode))
            self.mode_buttons[mode] = b
        for j, (label, cb) in enumerate(
                [("⟲ Permute (test)", self._on_permute),
                 ("Reset", self._on_reset)]):
            bax = self.fig.add_axes([0.62 + j * 0.18, 0.05, 0.17, 0.075])
            b = Button(bax, label, color=BTN_IDLE, hovercolor="#dfe7f7")
            b.label.set_fontsize(10)
            b.on_clicked(cb)

        self.fig.canvas.mpl_connect("button_press_event", self._on_click)

    def _refresh_buttons(self):
        for mode, b in self.mode_buttons.items():
            active = (mode == self.mode)
            b.color = BTN_ACTIVE if active else BTN_IDLE
            b.ax.set_facecolor(b.color)
            b.label.set_fontweight("bold" if active else "normal")
            b.label.set_color(ACCENT if active else INK)

    def _set_mode(self, mode):
        def cb(_event):
            self.mode = mode
            self.edge_anchor = None
            self.status = {
                "add": "Click empty space to add a node.",
                "remove": "Click a node to remove it (and its edges).",
                "edge": "Click two nodes to toggle the entangler between them.",
            }[mode]
            self.redraw()
        return cb

    # ---- graph state ------------------------------------------------------
    def _seed_graph(self):
        """Default 5-node graph with a triangle so there is something to edit."""
        self.node_pos.clear()
        self.edges.clear()
        self._next_id = 0
        coords = [(0.30, 0.75), (0.62, 0.78), (0.46, 0.50),
                  (0.22, 0.34), (0.70, 0.36)]
        for (x, y) in coords:
            self._add_node_at(x, y)
        for (a, b) in [(0, 1), (0, 2), (1, 2), (2, 3), (2, 4)]:
            self.edges.add((a, b))
        self.prev_probs = None
        self.perm_delta = None

    def _add_node_at(self, x, y):
        nid = self._next_id
        self.node_pos[nid] = (float(x), float(y))
        self._next_id += 1
        return nid

    def _nearest_node(self, x, y):
        best, best_d = None, PICK_RADIUS
        for nid, (px, py) in self.node_pos.items():
            d = np.hypot(px - x, py - y)
            if d < best_d:
                best, best_d = nid, d
        return best

    # ---- circuit-facing snapshot -----------------------------------------
    def _snapshot(self):
        """Map stable ids -> contiguous qubit indices; compute features/edges."""
        ids = sorted(self.node_pos)
        idx = {nid: i for i, nid in enumerate(ids)}
        n = len(ids)
        g = nx.Graph()
        g.add_nodes_from(range(n))
        g.add_edges_from((idx[a], idx[b]) for (a, b) in self.edges)
        deg = np.array([g.degree(i) for i in range(n)], dtype=np.float32)
        feats = torch.tensor(deg / max(n - 1, 1), dtype=torch.float32)
        eidx = [(idx[a], idx[b]) for (a, b) in self.edges]
        return ids, idx, n, feats, eidx

    # ---- event handlers ---------------------------------------------------
    def _on_click(self, event):
        if event.inaxes is not self.ax or event.xdata is None:
            return
        x, y = event.xdata, event.ydata
        hit = self._nearest_node(x, y)

        if self.mode == "add":
            if hit is None:
                nid = self._add_node_at(x, y)
                self.status = f"Added node {nid}  (+1 qubit, +1 RY gate)."
            else:
                self.status = "That spot is occupied — click empty space."
        elif self.mode == "remove":
            if hit is not None:
                del self.node_pos[hit]
                self.edges = {(a, b) for (a, b) in self.edges
                              if a != hit and b != hit}
                self.status = f"Removed node {hit}  (-1 qubit + its edges)."
            else:
                self.status = "Click directly on a node to remove it."
        elif self.mode == "edge":
            if hit is None:
                self.status = "Click on a node (not empty space)."
            elif self.edge_anchor is None:
                self.edge_anchor = hit
                self.status = f"Node {hit} selected — pick a second node."
            elif hit != self.edge_anchor:
                e = (min(self.edge_anchor, hit), max(self.edge_anchor, hit))
                if e in self.edges:
                    self.edges.discard(e)
                    self.status = f"Removed entangler {e[0]}–{e[1]}."
                else:
                    self.edges.add(e)
                    self.status = f"Added IsingZZ entangler {e[0]}–{e[1]}."
                self.edge_anchor = None
            else:
                self.edge_anchor = None
                self.status = "Selection cleared."
        self.redraw()

    def _on_reset(self, _event):
        self._seed_graph()
        self.status = "Reset to the seed graph."
        self.redraw()

    def _on_permute(self, _event):
        """Relabel nodes randomly; prediction must be invariant (equivariance)."""
        ids, idx, n, feats, eidx = self._snapshot()
        if n == 0:
            self.status = "Nothing to permute — add some nodes first."
            self.redraw()
            return
        with torch.no_grad():
            base = self.model.predict_proba(feats, eidx).numpy()
        perm = np.random.permutation(n)
        feats_p = feats[np.argsort(perm)]
        eidx_p = [(int(perm[a]), int(perm[b])) for (a, b) in eidx]
        with torch.no_grad():
            permd = self.model.predict_proba(feats_p, eidx_p).numpy()
        self.perm_delta = float(np.abs(base - permd).max())
        # visually shuffle on-canvas positions of the same ids
        positions = list(self.node_pos.values())
        shuffled = [positions[i] for i in np.random.permutation(len(positions))]
        for nid, p in zip(sorted(self.node_pos), shuffled):
            self.node_pos[nid] = p
        ok = self.perm_delta < 1e-4
        self.status = (f"Permuted nodes → prediction "
                       f"{'UNCHANGED' if ok else 'CHANGED'} "
                       f"(Δ = {self.perm_delta:.1e}).")
        self.redraw()

    # ---- rendering --------------------------------------------------------
    def redraw(self):
        ids, idx, n, feats, eidx = self._snapshot()
        self._refresh_buttons()
        self.status_txt.set_text(self.status)

        # ---- graph canvas ----
        self.ax.clear()
        self.ax.set_xlim(0, 1)
        self.ax.set_ylim(0, 1)
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        for spine in self.ax.spines.values():
            spine.set_color("#d0d3da")
        self.ax.set_title("Input graph   (qubit = node · edge = IsingZZ entangler)",
                          fontsize=11, color=INK, pad=8)

        probs = z = None
        if n > 0:
            with torch.no_grad():
                z = self.model.node_embeddings(feats, eidx).numpy()
                probs = self.model.predict_proba(feats, eidx).numpy()
            for (a, b) in self.edges:
                (xa, ya), (xb, yb) = self.node_pos[a], self.node_pos[b]
                self.ax.plot([xa, xb], [ya, yb], color=EDGE_COLOR,
                             lw=2.4, alpha=0.8, zorder=1)
            colors = NODE_CMAP(NODE_NORM(z))
            for nid in ids:
                x, y = self.node_pos[nid]
                sel = (nid == self.edge_anchor)
                self.ax.scatter([x], [y], s=950,
                                c=[colors[idx[nid]]],
                                edgecolors=ACCENT if sel else "#333333",
                                linewidths=3.2 if sel else 1.2, zorder=2)
                self.ax.text(x, y, str(nid), ha="center", va="center",
                             fontsize=10.5, fontweight="bold",
                             color="#1a1a1a", zorder=3)
        else:
            self.ax.text(0.5, 0.5, "empty graph — switch to “Add node” and click",
                         ha="center", va="center", color="#999999", fontsize=11)

        self._draw_pred(n, probs)
        self._draw_stats(n, z)
        self.fig.canvas.draw_idle()

    def _draw_pred(self, n, probs):
        ax = self.ax_pred
        ax.clear()
        ax.set_title("Class prediction", fontsize=11, color=INK, fontweight="bold")
        if probs is None:
            ax.set_axis_off()
            return
        pred = int(np.argmax(probs))
        ypos = np.arange(len(self.class_names))
        bars = ax.barh(ypos, probs,
                       color=[PRED_BAR if k == pred else IDLE_BAR
                              for k in range(len(self.class_names))])
        ax.set_yticks(ypos)
        ax.set_yticklabels(self.class_names, fontsize=10)
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xlabel("probability", fontsize=9)
        ax.tick_params(labelsize=8)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
        for k, b in enumerate(bars):
            ax.text(min(probs[k] + 0.02, 0.92), b.get_y() + b.get_height() / 2,
                    f"{probs[k]:.2f}", va="center", fontsize=9,
                    fontweight="bold" if k == pred else "normal", color=INK)

    def _draw_stats(self, n, z):
        ax = self.ax_stats
        ax.clear()
        ax.set_axis_off()
        rows = [f"nodes (qubits): {n}        edges: {len(self.edges)}"]
        if z is not None and n > 0:
            pv = pool_nodes(torch.tensor(z), self.model.pool).numpy()
            rows.append("pooled  [⟨z⟩ ⟨z²⟩ min max]:")
            rows.append("   " + np.array2string(pv, precision=3,
                                                suppress_small=True))
        if self.prev_probs is not None and z is not None and n > 0:
            with torch.no_grad():
                cur = self.model.predict_proba(*self._snapshot()[3:5]).numpy()
            d = float(np.abs(cur - self.prev_probs).max())
            rows.append(f"Δ prediction vs previous edit:  {d:.4f}")
        if z is not None and n > 0:
            self.prev_probs = self.model.predict_proba(
                *self._snapshot()[3:5]).detach().numpy()
        if self.perm_delta is not None:
            verdict = "PASS ✓" if self.perm_delta < 1e-4 else "FAIL ✗"
            rows.append(f"equivariance max Δ:  {self.perm_delta:.1e}  [{verdict}]")

        ax.text(0.0, 1.0, "\n\n".join(rows), va="top", ha="left",
                family="monospace", fontsize=9.5, color=INK,
                transform=ax.transAxes)


def main():
    model, class_names = load_model()
    print(f"[interactive] loaded model ({len(class_names)} classes: "
          f"{', '.join(class_names)})")
    GraphEditor(model, class_names)
    plt.show()


if __name__ == "__main__":
    main()
