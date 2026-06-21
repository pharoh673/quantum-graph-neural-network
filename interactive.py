"""Interactive QGNN playground (model comparison + live graph editor).

ONE fixed dataset (the synthetic "does the graph contain a triangle?" task) and
a *zoo* of models of increasing complexity (L=0..3 message-passing hops).  You:

  * pick a model      -> see how its accuracy compares to the others
  * edit the graph    -> add/remove nodes, toggle edges with the mouse
  * watch it predict  -> node colours = <Z_v>, live class probabilities
  * press Permute     -> relabel nodes; the prediction must stay identical

The teachable story: simpler models (few hops) cannot "see" a triangle and score
lower; deeper models reach 100% on this fixed dataset.  Editing the graph shows
the *selected* model re-running its quantum message passing in real time.

Run:
    python zoo.py            # once: trains the model zoo into outputs/zoo/
    python interactive.py    # opens this app
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import torch

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.widgets import Button
import networkx as nx

from qgnn import pool_nodes
from zoo import load_zoo
from data import make_synthetic
from config import CONFIG, SEED

# ---- palette -------------------------------------------------------------- #
NODE_CMAP = plt.get_cmap("YlOrRd")
NODE_NORM = Normalize(vmin=-1.0, vmax=1.0)
EDGE_COLOR = "#ff7a3c"
BG = "#f5f6f8"
PANEL = "#ffffff"
INK = "#222831"
ACCENT = "#2d6cdf"
PRED_BAR = "#2ca02c"
IDLE_BAR = "#cfd3da"
SEL_BAR = "#2d6cdf"
BTN_IDLE = "#e7e9ee"
BTN_ACTIVE = "#cfe0ff"

PICK_RADIUS = 0.07


# --------------------------------------------------------------------------- #
class Playground:
    MODES = [("add", "Add node"), ("remove", "Remove node"), ("edge", "Toggle edge")]

    def __init__(self, manifest: Dict):
        self.manifest = manifest
        self.models = manifest["models"]
        self.class_names = list(manifest["class_names"])
        self.task = manifest.get("task", "graph classification")
        self.sel = len(self.models) - 1          # start on the most complex model
        self.mode = "add"
        self.edge_anchor = None
        self.prev_probs = None
        self.perm_delta = None
        self.status = "Pick a model on the right, then edit the graph on the left."

        self.node_pos: Dict[int, Tuple[float, float]] = {}
        self.edges: set = set()
        self._next_id = 0

        # a few fixed-dataset examples for the bottom strip
        ds = make_synthetic(40, max_nodes=CONFIG.max_nodes_live, seed=SEED)
        neg = [g for g in ds if g[2] == 0][:2]
        pos = [g for g in ds if g[2] == 1][:2]
        self.examples = neg + pos

        self._build_figure()
        self._seed_graph()
        self.redraw()

    # ---- model helpers ----------------------------------------------------
    def _model(self):
        return self.models[self.sel]["model"]

    # ---- figure scaffolding ----------------------------------------------
    def _build_figure(self):
        self.fig = plt.figure(figsize=(14, 8.2), facecolor=BG)
        self.fig.canvas.manager.set_window_title("QGNN playground")

        self.fig.text(0.5, 0.965, "Quantum Graph Neural Network — model playground",
                      ha="center", fontsize=16, fontweight="bold", color=INK)
        self.fig.text(0.5, 0.932, f"Fixed dataset · task: {self.task}",
                      ha="center", fontsize=10.5, color="#555")
        self.status_txt = self.fig.text(0.5, 0.912, "", ha="center",
                                        fontsize=10.5, color=ACCENT, fontstyle="italic")

        # ---- left: graph editor + colour legend ----
        self.ax = self.fig.add_axes([0.025, 0.33, 0.375, 0.52])
        self.ax.set_facecolor(PANEL)
        self.ax_cbar = self.fig.add_axes([0.405, 0.33, 0.011, 0.52])
        sm = mpl.cm.ScalarMappable(norm=NODE_NORM, cmap=NODE_CMAP)
        self.cbar = self.fig.colorbar(sm, cax=self.ax_cbar)
        self.cbar.set_label("node activation  ⟨Z_v⟩", fontsize=9, color=INK)
        self.cbar.ax.tick_params(labelsize=8)

        # edit-mode buttons under the graph
        self.mode_buttons = {}
        for i, (mode, label) in enumerate(self.MODES):
            bax = self.fig.add_axes([0.025 + i * 0.135, 0.255, 0.12, 0.05])
            b = Button(bax, label, color=BTN_IDLE, hovercolor="#dfe7f7")
            b.label.set_fontsize(10)
            b.on_clicked(self._set_mode(mode))
            self.mode_buttons[mode] = b

        # ---- middle: model picker + accuracy comparison ----
        self.fig.text(0.48, 0.875, "Choose a model  (simple → complex):",
                      fontsize=10.5, fontweight="bold", color=INK)
        self.model_buttons = []
        ys = [0.815, 0.755, 0.695, 0.635]
        for i, m in enumerate(self.models):
            y = ys[i] if i < len(ys) else 0.635 - 0.06 * (i - 3)
            bax = self.fig.add_axes([0.48, y, 0.235, 0.05])
            b = Button(bax, f"{m['label']}   ·   val {m['val_acc']:.0%}",
                       color=BTN_IDLE, hovercolor="#dfe7f7")
            b.label.set_fontsize(9.5)
            b.on_clicked(self._select_model(i))
            self.model_buttons.append(b)

        self.ax_acc = self.fig.add_axes([0.515, 0.33, 0.19, 0.25])

        # permute / reset
        for label, x, cb in [("⟲ Permute", 0.48, self._on_permute),
                             ("Reset", 0.60, self._on_reset)]:
            bax = self.fig.add_axes([x, 0.255, 0.115, 0.05])
            b = Button(bax, label, color=BTN_IDLE, hovercolor="#dfe7f7")
            b.label.set_fontsize(10)
            b.on_clicked(cb)

        # ---- right: prediction + stats ----
        self.ax_pred = self.fig.add_axes([0.745, 0.62, 0.24, 0.24])
        self.ax_stats = self.fig.add_axes([0.745, 0.30, 0.245, 0.27])
        self.ax_stats.set_axis_off()

        # ---- bottom: fixed-dataset example strip ----
        self.fig.text(0.5, 0.205, "Fixed dataset — example graphs "
                      "(node colour = feature = normalised degree)",
                      ha="center", fontsize=9.5, fontweight="bold", color=INK)
        self._draw_examples()

        self.fig.canvas.mpl_connect("button_press_event", self._on_click)

    def _draw_examples(self):
        for k, (f, e, y) in enumerate(self.examples):
            ax = self.fig.add_axes([0.085 + k * 0.215, 0.04, 0.17, 0.135])
            g = nx.Graph(); g.add_nodes_from(range(f.shape[0])); g.add_edges_from(e)
            pos = nx.spring_layout(g, seed=7)
            colors = NODE_CMAP(Normalize(0, 1)(f.numpy()))
            nx.draw_networkx_edges(g, pos, ax=ax, edge_color="#999", width=0.8)
            nx.draw_networkx_nodes(g, pos, ax=ax, node_color=colors, node_size=70,
                                   edgecolors="black", linewidths=0.4)
            ax.set_title(f"{self.class_names[int(y)]} (n={f.shape[0]})", fontsize=8)
            ax.margins(0.15)
            ax.set_axis_off()

    # ---- button callbacks -------------------------------------------------
    def _set_mode(self, mode):
        def cb(_e):
            self.mode = mode
            self.edge_anchor = None
            self.status = {
                "add": "Click empty space to add a node.",
                "remove": "Click a node to remove it (and its edges).",
                "edge": "Click two nodes to toggle the entangler between them.",
            }[mode]
            self.redraw()
        return cb

    def _select_model(self, i):
        def cb(_e):
            self.sel = i
            m = self.models[i]
            self.status = (f"Model: {m['label']} — {m['desc']}  "
                           f"(val acc {m['val_acc']:.0%}).")
            self.redraw()
        return cb

    def _on_reset(self, _e):
        self._seed_graph()
        self.status = "Reset to the seed graph."
        self.redraw()

    def _on_permute(self, _e):
        ids, idx, n, feats, eidx = self._snapshot()
        if n == 0:
            self.status = "Nothing to permute — add nodes first."
            self.redraw(); return
        model = self._model()
        with torch.no_grad():
            base = model.predict_proba(feats, eidx).numpy()
        perm = np.random.permutation(n)
        feats_p = feats[np.argsort(perm)]
        eidx_p = [(int(perm[a]), int(perm[b])) for (a, b) in eidx]
        with torch.no_grad():
            permd = model.predict_proba(feats_p, eidx_p).numpy()
        self.perm_delta = float(np.abs(base - permd).max())
        positions = list(self.node_pos.values())
        shuffled = [positions[i] for i in np.random.permutation(len(positions))]
        for nid, p in zip(sorted(self.node_pos), shuffled):
            self.node_pos[nid] = p
        ok = self.perm_delta < 1e-4
        self.status = (f"Permuted nodes → prediction "
                       f"{'UNCHANGED' if ok else 'CHANGED'} (Δ={self.perm_delta:.1e}).")
        self.redraw()

    # ---- graph state ------------------------------------------------------
    def _seed_graph(self):
        self.node_pos.clear(); self.edges.clear(); self._next_id = 0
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

    def _snapshot(self):
        ids = sorted(self.node_pos)
        idx = {nid: i for i, nid in enumerate(ids)}
        n = len(ids)
        g = nx.Graph(); g.add_nodes_from(range(n))
        g.add_edges_from((idx[a], idx[b]) for (a, b) in self.edges)
        deg = np.array([g.degree(i) for i in range(n)], dtype=np.float32)
        feats = torch.tensor(deg / max(n - 1, 1), dtype=torch.float32)
        eidx = [(idx[a], idx[b]) for (a, b) in self.edges]
        return ids, idx, n, feats, eidx

    # ---- click on the canvas ---------------------------------------------
    def _on_click(self, event):
        if event.inaxes is not self.ax or event.xdata is None:
            return
        x, y = event.xdata, event.ydata
        hit = self._nearest_node(x, y)
        if self.mode == "add":
            if hit is None:
                nid = self._add_node_at(x, y)
                self.status = f"Added node {nid}  (+1 qubit)."
            else:
                self.status = "Occupied — click empty space."
        elif self.mode == "remove":
            if hit is not None:
                del self.node_pos[hit]
                self.edges = {(a, b) for (a, b) in self.edges
                              if a != hit and b != hit}
                self.status = f"Removed node {hit}."
            else:
                self.status = "Click on a node to remove it."
        elif self.mode == "edge":
            if hit is None:
                self.status = "Click on a node (not empty space)."
            elif self.edge_anchor is None:
                self.edge_anchor = hit
                self.status = f"Node {hit} selected — pick a second node."
            elif hit != self.edge_anchor:
                e = (min(self.edge_anchor, hit), max(self.edge_anchor, hit))
                if e in self.edges:
                    self.edges.discard(e); self.status = f"Removed edge {e[0]}–{e[1]}."
                else:
                    self.edges.add(e); self.status = f"Added entangler {e[0]}–{e[1]}."
                self.edge_anchor = None
            else:
                self.edge_anchor = None; self.status = "Selection cleared."
        self.redraw()

    # ---- rendering --------------------------------------------------------
    def redraw(self):
        ids, idx, n, feats, eidx = self._snapshot()
        model = self._model()
        self._refresh_buttons()
        self.status_txt.set_text(self.status)

        # graph canvas
        self.ax.clear()
        self.ax.set_xlim(0, 1); self.ax.set_ylim(0, 1)
        self.ax.set_xticks([]); self.ax.set_yticks([])
        for s in self.ax.spines.values():
            s.set_color("#d0d3da")
        self.ax.set_title("Your graph   (qubit = node · edge = IsingZZ entangler)",
                          fontsize=11, color=INK, pad=8)

        probs = z = None
        if n > 0:
            with torch.no_grad():
                z = model.node_embeddings(feats, eidx).numpy()
                probs = model.predict_proba(feats, eidx).numpy()
            for (a, b) in self.edges:
                (xa, ya), (xb, yb) = self.node_pos[a], self.node_pos[b]
                self.ax.plot([xa, xb], [ya, yb], color=EDGE_COLOR,
                             lw=2.4, alpha=0.8, zorder=1)
            colors = NODE_CMAP(NODE_NORM(z))
            for nid in ids:
                x, y = self.node_pos[nid]
                sel = (nid == self.edge_anchor)
                self.ax.scatter([x], [y], s=900, c=[colors[idx[nid]]],
                                edgecolors=ACCENT if sel else "#333",
                                linewidths=3.2 if sel else 1.2, zorder=2)
                self.ax.text(x, y, str(nid), ha="center", va="center",
                             fontsize=10.5, fontweight="bold", zorder=3)
        else:
            self.ax.text(0.5, 0.5, "empty graph — switch to “Add node” and click",
                         ha="center", va="center", color="#999", fontsize=11)

        self._draw_acc()
        self._draw_pred(probs)
        self._draw_stats(n, z, probs)
        self.fig.canvas.draw_idle()

    def _refresh_buttons(self):
        for mode, b in self.mode_buttons.items():
            active = (mode == self.mode)
            b.color = BTN_ACTIVE if active else BTN_IDLE
            b.ax.set_facecolor(b.color)
            b.label.set_fontweight("bold" if active else "normal")
            b.label.set_color(ACCENT if active else INK)
        for i, b in enumerate(self.model_buttons):
            active = (i == self.sel)
            b.color = BTN_ACTIVE if active else BTN_IDLE
            b.ax.set_facecolor(b.color)
            b.label.set_fontweight("bold" if active else "normal")
            b.label.set_color(ACCENT if active else INK)

    def _draw_acc(self):
        ax = self.ax_acc; ax.clear()
        labels = [m["label"].split(" ")[0] for m in self.models]  # "L=0" etc.
        accs = [m["val_acc"] for m in self.models]
        xs = np.arange(len(self.models))
        colors = [SEL_BAR if i == self.sel else IDLE_BAR
                  for i in range(len(self.models))]
        bars = ax.bar(xs, accs, color=colors)
        ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("val accuracy", fontsize=9)
        ax.set_title("Accuracy vs model complexity", fontsize=10.5,
                     fontweight="bold", color=INK)
        ax.tick_params(labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for b, a in zip(bars, accs):
            ax.text(b.get_x() + b.get_width() / 2, a + 0.02, f"{a:.0%}",
                    ha="center", fontsize=8.5, fontweight="bold", color=INK)

    def _draw_pred(self, probs):
        ax = self.ax_pred; ax.clear()
        ax.set_title("Prediction for your graph", fontsize=11,
                     fontweight="bold", color=INK)
        if probs is None:
            ax.set_axis_off(); return
        pred = int(np.argmax(probs))
        yp = np.arange(len(self.class_names))
        bars = ax.barh(yp, probs, color=[PRED_BAR if k == pred else IDLE_BAR
                                         for k in range(len(self.class_names))])
        ax.set_yticks(yp); ax.set_yticklabels(self.class_names, fontsize=10)
        ax.invert_yaxis(); ax.set_xlim(0, 1)
        ax.set_xlabel("probability", fontsize=9); ax.tick_params(labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for k, b in enumerate(bars):
            ax.text(min(probs[k] + 0.02, 0.9), b.get_y() + b.get_height() / 2,
                    f"{probs[k]:.2f}", va="center", fontsize=9,
                    fontweight="bold" if k == pred else "normal", color=INK)

    def _draw_stats(self, n, z, probs):
        ax = self.ax_stats; ax.clear(); ax.set_axis_off()
        m = self.models[self.sel]
        rows = [f"selected model:  {m['label']}",
                f"   {m['desc']}",
                f"   validation accuracy: {m['val_acc']:.0%}",
                "",
                f"your graph:  {n} nodes,  {len(self.edges)} edges"]
        if z is not None and n > 0:
            pv = pool_nodes(torch.tensor(z), m["pool"]).numpy()
            rows.append("pooled [⟨z⟩ ⟨z²⟩ min max]:")
            rows.append("   " + np.array2string(pv, precision=3, suppress_small=True))
            if self.prev_probs is not None:
                d = float(np.abs(probs - self.prev_probs).max())
                rows.append(f"Δ prediction vs previous: {d:.4f}")
            self.prev_probs = probs.copy()
        if self.perm_delta is not None:
            v = "PASS ✓" if self.perm_delta < 1e-4 else "FAIL ✗"
            rows.append(f"equivariance Δ: {self.perm_delta:.1e} [{v}]")
        ax.text(0.0, 1.0, "\n".join(rows), va="top", ha="left",
                family="monospace", fontsize=9.5, color=INK,
                transform=ax.transAxes)


def main():
    manifest = load_zoo()
    print(f"[playground] loaded {len(manifest['models'])} models · "
          f"task: {manifest['task']}")
    Playground(manifest)
    plt.show()


if __name__ == "__main__":
    main()
