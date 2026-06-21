"""Four-panel training animation for the QGNN.

Reproduces the look & feel of the classic feedforward "shape classifier"
training video, adapted so every panel is meaningful for a *graph* model:

    top-left      "Cost"        -> training loss vs iteration
    middle-left   "Accuracy %"  -> train/val accuracy vs iteration
    bottom-left   current input -> networkx drawing of the graph being classified
    right (main)  the QGNN      -> qubits=nodes coloured by <Z_v>, edges=entanglers
                                   labelled with the live shared angle theta_l;
                                   message passing animated hop by hop
    bottom-right  output        -> class-probability bars
    suptitle                    -> "Epoch e   Graph g   True t   Pred p"

Frames are precomputed from the recorded training history, then rendered with
FuncAnimation and exported to MP4 + GIF.
"""
from __future__ import annotations

import os
from typing import Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Point matplotlib at the ffmpeg binary bundled with imageio-ffmpeg so MP4
# export works without a system-wide ffmpeg install / PATH entry.
try:
    import imageio_ffmpeg
    matplotlib.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
except Exception:
    pass
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter
from matplotlib.colors import Normalize
import networkx as nx
import numpy as np
import torch

from qgnn import QGNN

NODE_CMAP = plt.get_cmap("YlOrRd")   # low <Z> -> yellow, high <Z> -> red
NODE_NORM = Normalize(vmin=-1.0, vmax=1.0)
ACTIVE_EDGE = "#ff5a1f"
IDLE_EDGE = "#bbbbbb"


def _graph_layout(n: int, edges: Sequence[Tuple[int, int]]):
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from(edges)
    return g, nx.spring_layout(g, seed=7)


# --------------------------------------------------------------------------- #
# precompute one frame per (epoch, hop)
# --------------------------------------------------------------------------- #
def _precompute_frames(history: Dict, examples, cfg) -> List[Dict]:
    model = QGNN(L=cfg.L, n_classes=cfg.n_classes, pool=cfg.pool,
                 device_name=cfg.device_name())

    # stable layout + graph object per example
    prepared = []
    for (f, e, y) in examples:
        g, pos = _graph_layout(f.shape[0], e)
        prepared.append({"f": f, "e": e, "y": int(y), "g": g, "pos": pos})

    frames: List[Dict] = []
    epochs = len(history["loss"])
    for ep in range(epochs):
        model.load_state_dict(history["states"][ep])
        model.eval()
        ex = prepared[ep % len(prepared)]
        theta = history["theta"][ep]
        with torch.no_grad():
            probs = model.predict_proba(ex["f"], ex["e"]).numpy()
        pred = int(probs.argmax())
        for hop in range(cfg.L + 1):           # hop 0 = encoding only, then 1..L
            with torch.no_grad():
                z = model.node_embeddings(ex["f"], ex["e"], stop_layer=hop).numpy()
            frames.append({
                "ep": ep, "hop": hop, "ex_idx": ep % len(prepared),
                "z": z, "theta": theta, "probs": probs,
                "pred": pred, "true": ex["y"],
            })
        if ep % 10 == 0:
            print(f"[viz] precomputed frames up to epoch {ep}")
    return frames, prepared


# --------------------------------------------------------------------------- #
# build & export
# --------------------------------------------------------------------------- #
def _draw_gallery(axes, samples, class_names):
    """Draw a static strip of dataset-sample thumbnails (node colour=feature)."""
    for ax in axes:
        ax.set_axis_off()
    if not samples:
        return
    for ax, (f, e, y) in zip(axes, samples):
        g = nx.Graph()
        g.add_nodes_from(range(f.shape[0]))
        g.add_edges_from(e)
        pos = nx.spring_layout(g, seed=7)
        colors = NODE_CMAP(Normalize(0, 1)(f.numpy()))
        nx.draw_networkx_edges(g, pos, ax=ax, edge_color="#999999", width=0.8)
        nx.draw_networkx_nodes(g, pos, ax=ax, node_color=colors, node_size=70,
                               edgecolors="black", linewidths=0.4)
        ax.set_title(f"{class_names[int(y)]} (n={f.shape[0]})", fontsize=6.5)
        ax.margins(0.15)
        ax.set_axis_off()


def build_animation(history: Dict, examples, cfg,
                    class_names=("Class 0", "Class 1"),
                    dataset_samples=None):
    frames, prepared = _precompute_frames(history, examples, cfg)
    losses = np.array(history["loss"])
    tr_acc = np.array(history["train_acc"])
    va_acc = np.array(history["val_acc"])
    epochs = len(losses)

    fig = plt.figure(figsize=(11, 9))
    fig.patch.set_facecolor("white")
    # main 4-panel grid is confined to the top portion; the gallery gets its
    # own reserved band at the bottom so nothing overlaps.
    gs = fig.add_gridspec(4, 6, hspace=0.75, wspace=0.35,
                          left=0.07, right=0.97, top=0.89, bottom=0.31)
    ax_cost = fig.add_subplot(gs[0, 0:2])
    ax_acc = fig.add_subplot(gs[1, 0:2])
    ax_in = fig.add_subplot(gs[2:4, 0:2])
    ax_net = fig.add_subplot(gs[0:3, 2:6])
    ax_out = fig.add_subplot(gs[3, 2:6])

    # static dataset-sample gallery strip along the bottom (explicit positions)
    n_gal = min(6, len(dataset_samples)) if dataset_samples else 0
    gx0, gx1, gy, gh = 0.06, 0.98, 0.04, 0.15
    gw = (gx1 - gx0) / 6
    gallery_axes = [fig.add_axes([gx0 + k * gw + 0.008, gy,
                                  gw - 0.016, gh]) for k in range(6)]
    _draw_gallery(gallery_axes, (dataset_samples or [])[:6], class_names)
    if n_gal:
        fig.text(0.5, 0.235,
                 "Dataset samples  (node colour = feature = normalised degree)",
                 ha="center", fontsize=9, fontweight="bold")

    def draw(i: int):
        fr = frames[i]
        ep = fr["ep"]
        ex = prepared[fr["ex_idx"]]

        # ---- Cost ----
        ax_cost.clear()
        ax_cost.plot(range(ep + 1), losses[:ep + 1], color=ACTIVE_EDGE, lw=2)
        ax_cost.set_xlim(0, max(epochs - 1, 1))
        ax_cost.set_ylim(0, losses.max() * 1.05)
        ax_cost.set_title("Cost", fontsize=11, fontweight="bold")
        ax_cost.tick_params(labelsize=7)

        # ---- Accuracy ----
        ax_acc.clear()
        ax_acc.plot(range(ep + 1), tr_acc[:ep + 1], color="#1f77b4", lw=2, label="train")
        ax_acc.plot(range(ep + 1), va_acc[:ep + 1], color="#2ca02c", lw=2, label="val")
        ax_acc.set_xlim(0, max(epochs - 1, 1))
        ax_acc.set_ylim(0, 1.03)
        ax_acc.set_title("Accuracy %", fontsize=11, fontweight="bold")
        ax_acc.set_xlabel("iteration", fontsize=8)
        ax_acc.tick_params(labelsize=7)
        ax_acc.legend(fontsize=7, loc="lower right")

        # ---- Input graph ----
        ax_in.clear()
        ax_in.set_title("Current input graph", fontsize=10, fontweight="bold")
        feat_colors = NODE_CMAP(Normalize(0, 1)(ex["f"].numpy()))
        nx.draw_networkx_edges(ex["g"], ex["pos"], ax=ax_in, edge_color="#888888")
        nx.draw_networkx_nodes(ex["g"], ex["pos"], ax=ax_in, node_color=feat_colors,
                               node_size=220, edgecolors="black", linewidths=0.5)
        ax_in.set_aspect("equal")
        ax_in.set_axis_off()

        # ---- Main QGNN network ----
        ax_net.clear()
        g, pos = ex["g"], ex["pos"]
        hop = fr["hop"]
        node_colors = NODE_CMAP(NODE_NORM(fr["z"]))
        # edges: highlight the active layer's entanglers
        if hop >= 1:
            active_theta = float(fr["theta"][hop - 1])
            width = 1.0 + 5.0 * abs(active_theta)
            nx.draw_networkx_edges(g, pos, ax=ax_net, edge_color=ACTIVE_EDGE,
                                   width=width, alpha=0.9)
            # label a readable subset of edges with the shared angle
            subset = list(g.edges())[:4]
            labels = {e: f"{active_theta:.4f}" for e in subset}
            nx.draw_networkx_edge_labels(g, pos, edge_labels=labels, ax=ax_net,
                                         font_size=7, font_color="#7a2600",
                                         bbox=dict(boxstyle="round,pad=0.1",
                                                   fc="white", ec="none", alpha=0.7))
        else:
            nx.draw_networkx_edges(g, pos, ax=ax_net, edge_color=IDLE_EDGE, width=1.2)
        nx.draw_networkx_nodes(g, pos, ax=ax_net, node_color=node_colors,
                               node_size=620, edgecolors="black", linewidths=1.0)
        nx.draw_networkx_labels(g, pos, ax=ax_net, font_size=9, font_color="black")
        hop_txt = "encoding" if hop == 0 else f"message-passing layer {hop}/{cfg.L}"
        ax_net.set_title(f"QGNN  (qubit = node,  edge = IsingZZ entangler)\n"
                         f"node colour = ⟨Z_v⟩   |   {hop_txt}",
                         fontsize=10, fontweight="bold")
        ax_net.set_aspect("equal")
        ax_net.set_axis_off()

        # ---- Output bars ----
        ax_out.clear()
        bar_colors = ["#2ca02c" if k == fr["pred"] else "#cccccc"
                      for k in range(len(class_names))]
        ax_out.barh(range(len(class_names)), fr["probs"], color=bar_colors)
        ax_out.set_yticks(range(len(class_names)))
        ax_out.set_yticklabels(class_names, fontsize=8)
        ax_out.set_xlim(0, 1)
        ax_out.set_title("Class probabilities", fontsize=9, fontweight="bold")
        ax_out.tick_params(labelsize=7)
        ax_out.invert_yaxis()

        # ---- title ----
        correct = "OK" if fr["pred"] == fr["true"] else "X"
        fig.suptitle(
            f"Epoch: {ep}    Graph: {fr['ex_idx']}    "
            f"True: {class_names[fr['true']]}    "
            f"Pred: {class_names[fr['pred']]}  [{correct}]",
            fontsize=13, fontweight="bold",
        )
        return []

    anim = FuncAnimation(fig, draw, frames=len(frames), interval=1000 / cfg.fps, blit=False)

    os.makedirs(cfg.out_dir, exist_ok=True)
    mp4_path = os.path.join(cfg.out_dir, "qgnn_training.mp4")
    gif_path = os.path.join(cfg.out_dir, "qgnn_training.gif")

    print(f"[viz] rendering {len(frames)} frames -> {mp4_path}")
    try:
        anim.save(mp4_path, writer=FFMpegWriter(fps=cfg.fps, bitrate=2400))
        print(f"[viz] saved {mp4_path}")
    except Exception as exc:
        print(f"[viz] MP4 export failed ({exc}); GIF will still be written.")

    print(f"[viz] rendering GIF -> {gif_path}")
    anim.save(gif_path, writer=PillowWriter(fps=cfg.fps))
    print(f"[viz] saved {gif_path}")
    plt.close(fig)
    return mp4_path, gif_path
