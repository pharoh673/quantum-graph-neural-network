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
  <img src="assets/lab_chain.png" width="860" alt="Architecture lab: a 3-qubit chain fits the data">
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

The demo dataset is a **wavy line, `y = sin(3x)`** — a deliberately tricky
regression problem.

---

## 👀 The big idea you can see for yourself

**Edges are not decoration — they decide what the model can learn.**

| Your architecture | Result |
|---|---|
| 3 qubits, **no edges** | red curve is nearly flat — **fails** (accuracy ≈ 0%) |
| 3 qubits, **a chain of 2 edges** | red curve matches the wave — **fits** (accuracy ≈ 100%) |

Without entangling edges, each qubit can only make a slow, low-frequency wiggle,
so the model *cannot* bend enough to follow `sin(3x)`. Add the entangling edges
and the qubits combine their efforts — suddenly the same data fits almost
perfectly.

<p align="center">
  <img src="assets/lab_noedges.png" width="860" alt="Architecture lab: no edges fails to fit">
</p>

*Same 3 qubits, edges removed → the model can no longer follow the curve.*

---

## ✨ Key takeaways

- 🧩 **Architecture = capability.** The graph you draw literally sets what the
  model can represent. More/better-connected = more expressive.
- 🔗 **Entanglement does real work.** Removing the edges drops accuracy from
  ~100% to ~0% on the very same data — a clean, honest demonstration.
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
(true points) and your model's prediction.

- **Add qubit** — click empty space (adds a qubit, up to 6).
- **Remove qubit** — click a qubit.
- **Toggle edge** — click two qubits to add/remove an entangling gate.
- **▶ Train this model** — fits the current architecture and reports accuracy.
- **Reset** — back to the starting 3-qubit chain.

**Try this:** start from the 3-qubit chain → press **Train** (≈100%). Now switch
to *Toggle edge*, remove both edges → press **Train** again. Watch the red curve
go flat and the accuracy collapse. Add the edges back → it fits again.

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
*own* independent function of `x`, and with `L=2` layers that function can only
wiggle slowly (low frequency). A sum of slow wiggles is still slow, so it can't
follow `sin(3x)`. Entangling edges let the qubits *combine* their encodings,
reaching the higher frequencies needed to fit the curve. (This is the
[data-encoding expressivity](https://arxiv.org/abs/2008.08605) result, made
clickable.)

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
