"""Quantum model architecture lab (GUI).

The graph you draw IS the model:

    node  = a qubit
    edge  = an entangling gate (IsingZZ) between two qubits

Design an architecture by adding/removing nodes and edges, press **Train**, and
the variational quantum circuit is trained on a regression dataset (shown on the
right with its TRUE values).  You then read off its accuracy (R^2).

The lesson you can see live: a model with no edges can only produce low-frequency
curves and fails on sin(3x) (R^2 ~ 0).  Add a chain of entangling edges and the
same data suddenly fits (R^2 ~ 1).  Architecture -> capability -> accuracy.

Run:
    python interactive.py
"""
from __future__ import annotations

import multiprocessing as mp
from queue import Empty
from typing import Dict, Tuple

import numpy as np
import torch

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.widgets import Button

from circuit_model import make_dataset, persistent_worker

# ---- palette -------------------------------------------------------------- #
BG = "#f5f6f8"
PANEL = "#ffffff"
INK = "#222831"
ACCENT = "#2d6cdf"
EDGE_COLOR = "#ff7a3c"
TRAIN_GREEN = "#2ca02c"
DATA_COLOR = "#2d6cdf"
PRED_COLOR = "#d62728"
BTN_IDLE = "#e7e9ee"
BTN_ACTIVE = "#cfe0ff"
NODE_CMAP = plt.get_cmap("viridis")

PICK_RADIUS = 0.08
MAX_QUBITS = 6
N_LAYERS = 3          # data re-uploading depth (fixed); edges control expressivity
EPOCHS = 250
CHUNK_EPOCHS = 10     # worker publishes a fresh curve every this many epochs
LR = 0.1


class ArchLab:
    MODES = [("add", "Add qubit"), ("remove", "Remove qubit"), ("edge", "Toggle edge")]

    def __init__(self, data: Dict):
        self.data = data
        self.mode = "edge"
        self.edge_anchor = None
        self.status = ("Design a model: nodes = qubits, edges = entangling gates. "
                       "Then press Train.")

        # trained-model display state (the model itself lives in the worker
        # process; the GUI keeps only picklable snapshots it receives back)
        self.trained_key = None       # (n, frozenset(edges)) being trained/shown
        self.r2_tr = self.r2_te = None
        self.final_loss = None
        self._n_params = None
        self._node_w = None           # learned |readout weight| per qubit (colour)
        self._pred_curve = None       # (x_np, y_np) drawn as the prediction line
        self._losses = None           # training-loss history (cost vs iteration)
        self._grid = torch.linspace(-np.pi, np.pi, 200)

        # ONE long-lived worker process does all the number-crunching (no shared
        # GIL) and streams snapshots back through a queue; the main process only
        # runs light redraws, so the window never freezes. Jobs are cancelled
        # with an Event (the worker is never killed -> no Queue-teardown hangs).
        self._training = False
        self._timer = None
        self._job_id = 0
        self._cmd_q = mp.Queue()
        self._res_q = mp.Queue()
        self._stop_ev = mp.Event()
        self._proc = mp.Process(target=persistent_worker,
                                args=(self._cmd_q, self._res_q, self._stop_ev),
                                daemon=True)
        self._proc.start()

        # graph state (stable ids -> position)
        self.node_pos: Dict[int, Tuple[float, float]] = {}
        self.edges: set = set()
        self._next_id = 0

        self._build_figure()
        self._seed_graph()
        self.redraw()

    # ---- figure ----------------------------------------------------------
    def _build_figure(self):
        self.fig = plt.figure(figsize=(13.5, 8.0), facecolor=BG)
        self.fig.canvas.manager.set_window_title("Quantum model architecture lab")
        self.fig.text(0.5, 0.96, "Quantum model architecture lab",
                      ha="center", fontsize=16, fontweight="bold", color=INK)
        self.fig.text(0.5, 0.925, "The graph you draw is the model · "
                      "node = qubit · edge = entangling gate",
                      ha="center", fontsize=10.5, color="#555")
        self.status_txt = self.fig.text(0.5, 0.895, "", ha="center", fontsize=10.5,
                                        color=ACCENT, fontstyle="italic")

        # left: architecture editor
        self.ax = self.fig.add_axes([0.035, 0.34, 0.45, 0.50])
        self.ax.set_facecolor(PANEL)

        # right column: prediction (top), cost curve (middle), metrics (bottom)
        self.ax_data = self.fig.add_axes([0.56, 0.585, 0.41, 0.255])
        self.ax_cost = self.fig.add_axes([0.56, 0.345, 0.41, 0.16])
        self.ax_metrics = self.fig.add_axes([0.56, 0.05, 0.41, 0.22])
        self.ax_metrics.set_axis_off()

        # edit-mode buttons (left)
        self.mode_buttons = {}
        for i, (mode, label) in enumerate(self.MODES):
            bax = self.fig.add_axes([0.035 + i * 0.15, 0.235, 0.135, 0.06])
            b = Button(bax, label, color=BTN_IDLE, hovercolor="#dfe7f7")
            b.label.set_fontsize(10)
            b.on_clicked(self._set_mode(mode))
            self.mode_buttons[mode] = b

        # Train (prominent) + Reset
        tax = self.fig.add_axes([0.035, 0.10, 0.28, 0.085])
        self.train_btn = Button(tax, "▶  Train this model", color=TRAIN_GREEN,
                                hovercolor="#3cb043")
        self.train_btn.label.set_fontsize(12)
        self.train_btn.label.set_color("white")
        self.train_btn.label.set_fontweight("bold")
        self.train_btn.on_clicked(self._on_train)

        rax = self.fig.add_axes([0.34, 0.10, 0.14, 0.085])
        self.reset_btn = Button(rax, "Reset", color=BTN_IDLE, hovercolor="#dfe7f7")
        self.reset_btn.label.set_fontsize(11)
        self.reset_btn.on_clicked(self._on_reset)

        self.fig.canvas.mpl_connect("button_press_event", self._on_click)

    # ---- graph state -----------------------------------------------------
    def _seed_graph(self):
        self.node_pos.clear(); self.edges.clear(); self._next_id = 0
        coords = [(0.30, 0.72), (0.50, 0.50), (0.70, 0.72)]
        for (x, y) in coords:
            self._add_node_at(x, y)
        self.edges.update({(0, 1), (1, 2)})           # a 3-qubit chain
        self._invalidate()

    def _add_node_at(self, x, y):
        nid = self._next_id
        self.node_pos[nid] = (float(x), float(y))
        self._next_id += 1
        return nid

    def _nearest(self, x, y):
        best, bd = None, PICK_RADIUS
        for nid, (px, py) in self.node_pos.items():
            d = np.hypot(px - x, py - y)
            if d < bd:
                best, bd = nid, d
        return best

    def _snapshot(self):
        ids = sorted(self.node_pos)
        idx = {nid: i for i, nid in enumerate(ids)}
        n = len(ids)
        eidx = sorted({(min(idx[a], idx[b]), max(idx[a], idx[b]))
                       for (a, b) in self.edges})
        return ids, idx, n, eidx

    def _current_key(self):
        _, _, n, eidx = self._snapshot()
        return (n, frozenset(eidx))

    def _invalidate(self):
        """Mark the trained model stale (architecture changed)."""
        self.edge_anchor = None
        self._cancel_training()

    def _is_trained(self):
        if self.trained_key != self._current_key():
            return False
        return self._training or self._pred_curve is not None

    # ---- callbacks -------------------------------------------------------
    def _set_mode(self, mode):
        def cb(_e):
            self.mode = mode
            self.edge_anchor = None
            self.status = {
                "add": f"Click empty space to add a qubit (max {MAX_QUBITS}).",
                "remove": "Click a qubit to remove it.",
                "edge": "Click two qubits to add/remove an entangling gate.",
            }[mode]
            self.redraw()
        return cb

    def _on_reset(self, _e):
        self._cancel_training()
        self.trained_key = None
        self.r2_tr = self.r2_te = self.final_loss = None
        self._pred_curve = self._node_w = self._n_params = self._losses = None
        self._seed_graph()
        self.status = "Reset to a 3-qubit chain. Press Train."
        self.redraw()

    def _stop_timer(self):
        if self._timer is not None:
            try:
                self._timer.stop()
            except Exception:
                pass
            self._timer = None

    def _cancel_training(self):
        """Tell the worker to abandon the current job (instant, no kill)."""
        self._job_id += 1            # any in-flight results are now stale
        self._stop_ev.set()          # worker breaks out within one epoch
        self._stop_timer()
        self._training = False

    def _drain_results(self):
        try:
            while True:
                self._res_q.get_nowait()
        except Exception:
            pass

    def _on_train(self, _e):
        ids, idx, n, eidx = self._snapshot()
        if n == 0:
            self.status = "Add at least one qubit before training."
            self.redraw(); return
        # cancel anything running, then queue a fresh job for the live worker
        self._job_id += 1
        self._stop_ev.set()
        self._drain_results()
        job = {
            "id": self._job_id, "n": n, "edges": [list(e) for e in eidx],
            "L": N_LAYERS, "lr": LR, "epochs": EPOCHS, "chunk": CHUNK_EPOCHS,
            "data": {
                "x_train": self.data["x_train"].numpy(),
                "y_train": self.data["y_train"].numpy(),
                "x_test": self.data["x_test"].numpy(),
                "y_test": self.data["y_test"].numpy(),
                "grid": self._grid.numpy(),
            },
        }
        self._cmd_q.put(job)
        self._training = True
        self.trained_key = self._current_key()
        self.r2_tr = self.r2_te = self.final_loss = None
        self._pred_curve = self._node_w = self._n_params = self._losses = None
        self.status = f"Training…  0/{EPOCHS}"
        self.redraw()
        if self._timer is None:
            self._timer = self.fig.canvas.new_timer(interval=200)
            self._timer.add_callback(self._poll_training)
        self._timer.start()

    def _poll_training(self):
        if not self._training:
            return False
        msg = None
        try:
            while True:                       # drain to the latest snapshot
                m = self._res_q.get_nowait()
                if m.get("id") == self._job_id:   # ignore stale jobs
                    msg = m
        except Empty:
            pass
        except Exception:
            pass
        if msg is not None:
            if "error" in msg:
                print("[archlab] worker error:", msg["error"])
                self.status = "Training failed (see console)."
                self._training = False
                self._stop_timer()
                self.redraw(); return False
            self._pred_curve = (self._grid.numpy(), msg["pred"])
            self.r2_te, self.r2_tr = msg["r2_te"], msg["r2_tr"]
            self.final_loss, self._node_w = msg["loss"], msg["a"]
            self._n_params, self._losses = msg["n_params"], msg["losses"]
            if msg["done"]:
                verdict = ("great fit!" if self.r2_te > 0.9 else
                           "decent" if self.r2_te > 0.5 else "poor — try adding edges")
                self.status = (f"Trained: test R² = {self.r2_te:.3f}  ({verdict})  ·  "
                               f"{self._n_params} weights.")
                self._training = False
                self._stop_timer()
                self.redraw(); return False
            self.status = (f"Training…  {msg['ep']}/{EPOCHS}    "
                           f"test R² = {self.r2_te:.3f}")
        self.redraw()
        return True

    def _on_click(self, event):
        if event.inaxes is not self.ax or event.xdata is None:
            return
        x, y = event.xdata, event.ydata
        hit = self._nearest(x, y)
        if self.mode == "add":
            if hit is not None:
                self.status = "Occupied — click empty space."
            elif len(self.node_pos) >= MAX_QUBITS:
                self.status = f"Qubit limit reached ({MAX_QUBITS})."
            else:
                nid = self._add_node_at(x, y)
                self.status = f"Added qubit {nid}. Press Train to refit."
                self._invalidate()
        elif self.mode == "remove":
            if hit is not None:
                del self.node_pos[hit]
                self.edges = {(a, b) for (a, b) in self.edges
                              if a != hit and b != hit}
                self.status = f"Removed qubit {hit}. Press Train to refit."
                self._invalidate()
            else:
                self.status = "Click on a qubit to remove it."
        elif self.mode == "edge":
            if hit is None:
                self.status = "Click on a qubit."
            elif self.edge_anchor is None:
                self.edge_anchor = hit
                self.status = f"Qubit {hit} selected — pick a second qubit."
            elif hit != self.edge_anchor:
                e = (min(self.edge_anchor, hit), max(self.edge_anchor, hit))
                if e in self.edges:
                    self.edges.discard(e); self.status = f"Removed gate {e[0]}–{e[1]}."
                else:
                    self.edges.add(e); self.status = f"Added entangler {e[0]}–{e[1]}."
                self.edge_anchor = None
                self._invalidate()
            else:
                self.edge_anchor = None; self.status = "Selection cleared."
        self.redraw()

    # ---- rendering -------------------------------------------------------
    def redraw(self):
        ids, idx, n, eidx = self._snapshot()
        self._refresh_buttons()
        self.status_txt.set_text(self.status)
        trained = self._is_trained()
        done = trained and not self._training          # finished run (have weights)

        # ---- architecture panel ----
        self.ax.clear()
        self.ax.set_xlim(0, 1); self.ax.set_ylim(0, 1)
        self.ax.set_xticks([]); self.ax.set_yticks([])
        for s in self.ax.spines.values():
            s.set_color("#d0d3da")
        self.ax.set_title("Your quantum model  (node = qubit · edge = entangler)",
                          fontsize=11, color=INK, pad=8)
        # node colours = learned readout weight |a| once training has finished,
        # else neutral (avoid reading model params while the worker writes them)
        ncolors = {nid: "#9aa3b2" for nid in ids}
        if done and self._node_w is not None and len(self._node_w) == n:
            a = self._node_w / (self._node_w.max() + 1e-9)
            ncolors = {nid: NODE_CMAP(0.15 + 0.8 * a[idx[nid]]) for nid in ids}
        for (a, b) in self.edges:
            (xa, ya), (xb, yb) = self.node_pos[a], self.node_pos[b]
            self.ax.plot([xa, xb], [ya, yb], color=EDGE_COLOR, lw=3, alpha=0.85, zorder=1)
        for nid in ids:
            x, y = self.node_pos[nid]
            sel = (nid == self.edge_anchor)
            self.ax.scatter([x], [y], s=950, c=[ncolors[nid]],
                            edgecolors=ACCENT if sel else "#333",
                            linewidths=3.2 if sel else 1.2, zorder=2)
            self.ax.text(x, y, str(nid), ha="center", va="center", color="white",
                         fontsize=11, fontweight="bold", zorder=3)
        if n == 0:
            self.ax.text(0.5, 0.5, "no qubits — switch to “Add qubit” and click",
                         ha="center", va="center", color="#999")

        # ---- dataset panel ----
        self._draw_data(n, eidx, trained)
        self._draw_cost()
        self._draw_metrics(n, eidx, trained)
        self.fig.canvas.draw_idle()

    def _draw_cost(self):
        ax = self.ax_cost; ax.clear()
        ax.set_title("Cost (training loss vs iteration)", fontsize=10.5,
                     color=INK, fontweight="bold")
        ax.set_xlabel("iteration (epoch)", fontsize=8.5)
        ax.set_ylabel("MSE loss", fontsize=8.5)
        ax.tick_params(labelsize=8)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if self._losses:
            ax.plot(range(1, len(self._losses) + 1), self._losses,
                    color=ACCENT, lw=2)
            ax.set_xlim(0, EPOCHS)
            ax.set_ylim(0, max(self._losses) * 1.05 + 1e-6)
        else:
            ax.set_xlim(0, EPOCHS); ax.set_ylim(0, 1)
            ax.text(0.5, 0.5, "press Train to see the loss fall",
                    ha="center", va="center", color="#aaa", fontsize=9,
                    transform=ax.transAxes)

    def _draw_data(self, n, eidx, trained):
        ax = self.ax_data; ax.clear()
        d = self.data
        ax.set_title(f"Dataset: {d['name']}   (points = true values)",
                     fontsize=11, color=INK)
        ax.scatter(d["x_train"].numpy(), d["y_train"].numpy(), s=22,
                   color=DATA_COLOR, alpha=0.8, label="train (true y)")
        ax.scatter(d["x_test"].numpy(), d["y_test"].numpy(), s=40,
                   facecolors="none", edgecolors="#222", linewidths=1.0,
                   label="test (true y)")
        if trained and self._pred_curve is not None:
            xg, yg = self._pred_curve
            ax.plot(xg, yg, color=PRED_COLOR, lw=2.4, label="model prediction")
        ax.set_xlabel("x", fontsize=9); ax.set_ylabel("y", fontsize=9)
        ax.tick_params(labelsize=8)
        ax.legend(fontsize=8.5, loc="upper right", framealpha=0.9)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    def _draw_metrics(self, n, eidx, trained):
        ax = self.ax_metrics; ax.clear(); ax.set_axis_off()
        rows = [f"qubits: {n}     edges: {len(eidx)}     "
                f"re-uploading layers: {N_LAYERS}"]
        have_score = trained and self.r2_te is not None
        if have_score:
            r2 = self.r2_te
            pct = max(0.0, r2) * 100
            rows.append("")
            rows.append(f"TEST ACCURACY (R²):  {r2:+.3f}   ≈ {pct:.0f}%")
            rows.append(f"train R²: {self.r2_tr:+.3f}     final MSE: {self.final_loss:.4f}")
            rows.append(f"trainable weights: {self._n_params}")
        elif self._training:
            rows.append("")
            rows.append("training…  (the window stays responsive)")
        else:
            rows.append("")
            rows.append("architecture changed — press  ▶ Train  to fit & score")
        ax.text(0.0, 1.0, "\n".join(rows), va="top", ha="left", family="monospace",
                fontsize=11, color=INK, transform=ax.transAxes)
        # accuracy bar
        if have_score:
            pct = max(0.0, min(1.0, self.r2_te))
            ax.add_patch(plt.Rectangle((0.0, -0.15), 1.0, 0.10,
                                       transform=ax.transAxes, color="#e0e0e0"))
            ax.add_patch(plt.Rectangle((0.0, -0.15), pct, 0.10,
                                       transform=ax.transAxes, color=TRAIN_GREEN))

    def _refresh_buttons(self):
        for mode, b in self.mode_buttons.items():
            active = (mode == self.mode)
            b.color = BTN_ACTIVE if active else BTN_IDLE
            b.ax.set_facecolor(b.color)
            b.label.set_fontweight("bold" if active else "normal")
            b.label.set_color(ACCENT if active else INK)


def main():
    data = make_dataset("chirp", seed=0)
    print(f"[archlab] dataset: {data['name']}")
    ArchLab(data)
    plt.show()


if __name__ == "__main__":
    mp.freeze_support()   # safe no-op for scripts; required if ever frozen to .exe
    main()
