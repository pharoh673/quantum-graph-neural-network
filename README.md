# ⚛️ Quantum model architecture lab — *the graph you draw is the model*

A tiny, **fully offline** app where you **design a quantum machine-learning model
by drawing a graph**, then train it on a dataset and see how good it is.

- **node = a qubit**
- **edge = an entangling gate** (a quantum connection between two qubits)

Add/remove nodes and edges to change the model's architecture, press **Train**,
and watch its accuracy on the dataset change in real time.

> Everything runs on a normal desktop PC. No cloud, no real quantum computer, no
> paid services. The quantum circuit is *simulated* on your CPU.

<p align="center">
  <img src="assets/lab_good.png" width="860" alt="Architecture lab: a 4-qubit chain fits the wave">
</p>

---

## 🧠 What is this, in plain English?

A neural network is just a structure with tunable knobs (weights). Here **the
structure is a graph you draw yourself**, and the knobs are angles inside a
quantum circuit.

- Each **dot** you place is a **qubit**.
- Each **line** you draw is an **entangling gate** that links two qubits.

Press **Train** and the app tunes the circuit's knobs (with ordinary gradient
descent) to fit a dataset. The dataset is shown on the right as **true data
points**, and the model's prediction is drawn on top as a red curve.

The demo dataset is a **chirp wave, `y = sin(1.2·x²)`** — a wave that gets
wigglier toward the edges, so it's genuinely hard and rewards a richer model.

---

## 👀 The big idea you can see for yourself

**Accuracy climbs as you add edges, then qubits — step by step.**

| Your architecture | Test accuracy (R²) | What the curve does |
|---|---|---|
| any qubits, **no edges** | ≈ **−0.40** (≈ 0%) | nearly flat — can't bend at all |
| **2 qubits + 1 edge** | ≈ **0.67** | catches the shape, misses fast wiggles |
| **3 qubits + chain** | ≈ **0.93** | follows the wave well |
| **4 qubits + chain** | ≈ **0.94** | fits even the tight wiggles |

Two lessons fall out of this:

1. **Edges unlock learning.** With *no* entangling edges, each qubit can only make
   a slow wiggle — adding more qubits changes nothing (still ≈ −0.40). You need
   edges for the qubits to combine and reach higher frequencies.
2. **Then qubits add capacity.** Once edges exist, adding qubits keeps pushing the
   accuracy up (0.67 → 0.93 → 0.94).

<p align="center">
  <img src="assets/lab_fail.png" width="430" alt="no edges: flat, fails">
  <img src="assets/lab_partial.png" width="430" alt="2 qubits 1 edge: partial fit">
</p>

*Left: no edges → flat line (fails). Right: 2 qubits + 1 edge → partial fit. Add
more qubits/edges (top image) → near-perfect.*

---

## ✨ Key takeaways

- 🧩 **Architecture = capability.** The graph you draw literally sets what the
  model can represent. More/better-connected = more expressive.
- 🔗 **Edges do real work.** No edges ⇒ the model stays flat (≈ 0%) no matter how
  many qubits you add. Adding entangling edges is what unlocks the fit.
- 📈 **A real gradient.** Accuracy climbs smoothly (≈0% → 67% → 93% → 94%) as you
  enrich the architecture — not an all-or-nothing switch.
- 🎛️ **You train it.** Each architecture gets its own weights via gradient descent
  and its own measured accuracy (R²) on a held-out test subset.
- 🖥️ **Local & honest.** This is **not** a "quantum is faster" claim — it's a
  hands-on way to feel how a quantum model's *structure* drives its power, all on
  your own machine.

---

## 🖱️ How to use the app

```bash
python interactive.py
```

On the **left** you build your model; on the **right** you see the dataset
(true points) with your model's prediction, a **cost-vs-iteration** curve, and
the accuracy.

- **Add qubit** — click empty space (adds a qubit, up to 6).
- **Remove qubit** — click a qubit.
- **Toggle edge** — click two qubits to add/remove an entangling gate.
- **▶ Train this model** — fits the current architecture. Training runs in a
  **separate process**, so the window never freezes — you watch the prediction
  curve fit and the **cost (loss) fall** live, then it reports R².
- **Reset** — back to the starting 3-qubit chain.

**Try this:** start from the 3-qubit chain → press **Train** (~93%). Switch to
*Toggle edge* and remove both edges → **Train** again: the curve goes flat and
accuracy collapses to ~0%. Add the edges back, then add a 4th qubit + edge →
**Train**: watch the accuracy climb past 94%.

---

## 🚀 Quick start

```bash
pip install -r requirements.txt
python interactive.py        # opens the architecture lab (trains on a click)
```

That's all you need for the lab. (Optional bonus movie below has its own command.)

---

## 🔬 How it works under the hood (for the curious)

The graph defines a **variational quantum circuit**. For `n` qubits, your edge
set `E`, and `L` re-uploading layers:

```python
for l in range(L):
    for q in range(n):       qml.RX(x, wires=q)            # 1) feed the input x into every qubit
    for q in range(n):       qml.RY(rot[l,q,0], q)         # 2) trainable single-qubit knobs
                             qml.RZ(rot[l,q,1], q)
    for (u, v) in E:         qml.IsingZZ(ent[l,k], [u, v]) # 3) YOUR edges = entangling gates
y = sum(a_q * <Z_q>) + b                                   # 4) read out + tiny linear head
```

| Concept | In this app |
|---|---|
| The model's structure | **The graph you draw** |
| A neuron / unit | **A qubit (node)** |
| A connection | **An entangling gate (edge)** |
| Weights | Trainable angles `rot`, `ent` + readout `a, b` (set by training) |
| Accuracy | **R²** on a held-out test subset |

**Why no edges = failure:** without entanglers, each qubit's measurement is its
*own* independent function of `x`, limited to slow, low-frequency wiggles. A sum
of slow wiggles is still slow, so it can't follow the fast parts of the chirp —
and adding more qubits doesn't help. Entangling edges let the qubits *combine*
their encodings, reaching the higher frequencies needed to fit the curve. (This
is the [data-encoding expressivity](https://arxiv.org/abs/2008.08605) result,
made clickable.)

---

## 🎬 Bonus: a quantum graph *classifier* learning (training movie)

The repo also includes a separate, classic-style **training animation** for a
different idea — a quantum model that reads whole graphs *as input data* and
learns to classify them. (Here the graph is the data, not the model.)

```bash
python train.py        # writes outputs/qgnn_training.mp4 and .gif
```

<p align="center">
  <img src="outputs/qgnn_training.gif" width="720" alt="Quantum graph classifier training animation">
</p>

---

## ⚖️ Honest scope

A teaching/visualisation project. It makes **no claim of quantum advantage** —
the datasets are small and the circuits are *simulated* classically on CPU. The
value is the hands-on intuition for how a quantum model's **structure** (which
qubits, which entanglers) drives what it can learn.

---

## 📦 Repository layout

```
.
├── README.md           # this file
├── requirements.txt    # pinned, CPU-only stack
├── circuit_model.py    # architecture-as-a-graph quantum model + training (the lab)
├── interactive.py      # the GUI: draw a model, train it, see its accuracy
├── config.py           # seed, layers, learning rate, device flag, size caps
├── data.py             # graph datasets for the bonus classifier movie
├── qgnn.py             # the bonus graph-classifier model + self-test
├── train.py            # bonus: trains the classifier + exports the movie
├── viz.py              # bonus: the 4-panel training animation
├── assets/             # screenshots used in this README
└── outputs/            # the bonus movie, curves, metrics
```

---

*Built with [PennyLane](https://pennylane.ai/), PyTorch and Matplotlib.
Runs offline on CPU.*
