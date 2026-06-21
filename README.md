# 🧬⚛️ Quantum Graph Neural Network — watch it learn, then edit it live

A tiny, **fully offline** project that trains a *quantum* neural network to read
graphs (think molecules or social networks) and tells you something about their
shape. It comes with two things you can actually look at:

1. **A training movie** — you watch the network learn in real time.
2. **A live editor** — you add/remove dots and lines with your mouse and the
   quantum model instantly re-decides.

> Everything runs on a normal desktop PC. No cloud, no real quantum computer, no
> paid services. The quantum circuit is *simulated* on your CPU.

<p align="center">
  <img src="outputs/qgnn_training.gif" width="760" alt="QGNN training animation">
</p>

---

## 🧠 What is this, in plain English?

Imagine each **dot (node)** in a graph is a tiny quantum bit ("qubit"), and each
**line (edge)** lets two dots "talk" to each other. The model passes messages
along the lines a few times, then makes a guess about the whole graph.

In the demo it learns a simple yes/no question:

> **"Does this graph contain a triangle?"** (three dots all connected to each other)

That's it. The point isn't the puzzle — it's *how* a quantum model can be built
to respect the structure of graphs, and to let you **reshape the graph on the
fly** without retraining.

---

## 👀 What you're looking at (the movie)

The animation is laid out like a classic "neural network learning" video, but
every panel means something for a *graph* model:

| Panel | What it shows |
|---|---|
| **Cost** (top-left) | The model's error. It should fall as it learns. |
| **Accuracy %** (mid-left) | How often it's right. It should climb toward 100%. |
| **Current input graph** (bottom-left) | The exact graph being judged right now. |
| **QGNN** (big, right) | The quantum model. Dots = qubits, colour = how "excited" each qubit is, lines = quantum connections. You can watch information ripple along the edges, hop by hop. |
| **Class probabilities** | The model's live guess: *triangle* vs *no triangle*. |
| **Dataset samples** (bottom strip) | Examples of the kind of graphs it's trained on. |

---

## ✨ Key takeaways

- ✅ **It learns.** On the built-in task it reaches **100% validation accuracy**
  within the clip (final training accuracy ~92%).
- 🔄 **It respects symmetry.** Shuffle/relabel the dots and the answer **does not
  change** — the measured difference is **0.0** (a property called *permutation
  equivariance*). This is the real scientific point.
- 🧩 **It's flexible.** Because the model's "knobs" (weights) are *shared* and
  fixed in number, you can add or remove dots and lines **without retraining**.
- 🖥️ **It's honest & local.** This is **not** a "quantum is faster" claim. It's a
  demonstration of a quantum model with the *right built-in structure* for
  graphs, running entirely on your own machine.

---

## 🖱️ The interactive playground

Run `python interactive.py` to get a hands-on app built around **one fixed
dataset** (the triangle task). On the right you **pick a model** of a given
complexity; on the left you **reshape the graph** with your mouse. The chosen
quantum model re-runs its message passing and re-predicts after **every** edit.

**Pick the deep model (L=3):** it scores 100% on the dataset and reads your
graph confidently.

<p align="center">
  <img src="assets/playground_deep.png" width="820" alt="Playground with the deep model selected">
</p>

**Pick the simplest model (L=0) — same graph:** the accuracy bar chart drops to
87%, because a model with **no message passing can't really "see" edges**. This
is the whole point: *more capable model → higher accuracy on the same data.*

<p align="center">
  <img src="assets/playground_simple.png" width="820" alt="Playground with the simplest model selected">
</p>

**Choose a model (simple → complex), all trained on the same fixed dataset:**

| Model | Message-passing hops | Validation accuracy |
|---|---|---|
| L=0 · no hops | 0 | 87% |
| L=1 · shallow | 1 | 87% |
| L=2 · medium | 2 | 97% |
| L=3 · deep | 3 | **100%** |

> 💡 You need **at least 2 hops** for the quantum model to detect a triangle —
> a clear, honest example of *model complexity vs accuracy*.

What you can do:
- **Choose a model** — click any model button or its bar; everything updates.
- **Add node** — click empty space (adds a qubit).
- **Remove node** — click a dot (removes it and its lines).
- **Toggle edge** — click two dots (adds/removes a quantum connection).
  Try: 3 nodes + 2 edges (*no triangle*) → add the third edge (*triangle!*) and
  watch the prediction flip.
- **⟲ Permute** — randomly relabel the dots; the prediction must stay the same.
  The screen prints the difference (it's ~0), proving the symmetry.
- **Reset** — back to the starting graph.

---

## 📈 Results

Training curves from the default run (`outputs/training_curve.png`):

<p align="center">
  <img src="outputs/training_curve.png" width="720" alt="Loss and accuracy curves">
</p>

| metric | value |
|---|---|
| best validation accuracy | **1.00** |
| final training accuracy | 0.92 |
| permutation-equivariance error | **0.0** (target < 1e-4) |
| message-passing layers (hops) | 3 |
| seed | 1234 (reproducible) |

---

## 🚀 Quick start

```bash
pip install -r requirements.txt

python train.py          # trains + writes the movie (MP4 + GIF) and metrics
python zoo.py            # trains the model zoo (simple→complex) for the playground
python interactive.py    # opens the interactive model playground
```

`python train.py` writes the movie and metrics into `outputs/`
(`qgnn_training.mp4`, `qgnn_training.gif`, `training_curve.png`, `metrics.json`,
`model.pt`). `python zoo.py` writes the comparison models into `outputs/zoo/`,
which the playground loads.

Handy flags:
```bash
python train.py --no-video        # train + metrics only (fast)
python train.py --epochs 70       # set epoch count
python train.py --gpu             # use lightning.gpu  (pip install pennylane-lightning-gpu)
python train.py --dataset mutag   # real molecules     (pip install torch_geometric)
```

---

## 🔬 How it works under the hood (for the curious)

Each node becomes a qubit; each edge becomes a 2-qubit entangling gate
(`IsingZZ`). The model does `L` rounds of "message passing", then reads out one
number per node and pools them into a fixed-size summary for a tiny classifier.

```python
for v in range(n):          qml.RY(pi * feature[v], wires=v)     # 1) encode each node
for l in range(L):
    for (u, v) in edges:    qml.IsingZZ(theta[l], [u, v])        # 2) nodes "talk" (shared θ)
    for v in range(n):      qml.RX(phi[l], wires=v)              #    shared node update
return [qml.expval(qml.PauliZ(v)) for v in range(n)]             # 3) read out each node
```

The mapping from the classic neural-net picture to this one:

| Classic NN video | This project (QGNN) |
|---|---|
| Network = the model | **Graph = the input**; the circuit is built around it |
| Neuron | **One qubit per node** |
| Node colour = activation | Node colour = **⟨Z_v⟩** (a measurement, −1…+1) |
| Edge = weighted link | **IsingZZ entangler on that edge** |
| Weight on an edge | **Shared angle θₗ** (same for every edge in a layer) |
| Forward pass | **Message passing** = L entangling layers |
| Backprop updates weights | Adam updates the shared angles + a tiny linear head |

**Why "shared angles" matter:** using the *same* angle for every edge in a layer
(weight sharing) is what makes the model permutation-equivariant **and** keeps
the number of trainable parameters constant no matter how big the graph is —
which is exactly what lets you edit the graph live.

---

## ⚖️ Honest scope

This is a teaching/visualisation project. It demonstrates a
**permutation-equivariant quantum graph neural network** and the
qubit=node / gate=edge / angle=weight mapping. It deliberately makes **no claim
of quantum advantage** — the synthetic task is easy and the simulation is
classical. The value is the clear, hands-on intuition for *structure-aware*
quantum models.

---

## 📦 Repository layout

```
.
├── README.md           # this file
├── requirements.txt    # pinned, CPU-only stack
├── config.py           # seed, #layers, learning rate, device flag, size caps
├── data.py             # synthetic graph generator + MUTAG-small loader
├── qgnn.py             # the quantum model (QNode + pooling + head) + self-test
├── train.py            # training loop + movie export + saves model.pt
├── viz.py              # the 4-panel animation
├── zoo.py              # trains the model zoo (L=0..3) on the fixed dataset
├── interactive.py      # the interactive model playground (compare + edit)
├── assets/             # screenshots used in this README
└── outputs/            # movie, curves, metrics, trained weights, zoo/
```

Run the built-in checks anytime:
```bash
python qgnn.py     # forward pass + permutation-equivariance test (must PASS)
python data.py     # prints a dataset summary
```

---

*Built with [PennyLane](https://pennylane.ai/) (lightning.qubit), PyTorch,
NetworkX and Matplotlib. Runs offline on CPU.*
