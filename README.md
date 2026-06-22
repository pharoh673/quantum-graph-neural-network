# ⚛️ Quantum Model Architecture Lab

**Draw a quantum machine‑learning model with your mouse, press Train, and watch it learn.**

This is a small, friendly desktop app for *seeing* how a quantum neural network
works. You build the model yourself by drawing a little graph:

- **a dot = a qubit** (the quantum version of a neuron)
- **a line = an entangling gate** (a quantum connection between two qubits)

Then you press **Train**, and the app fits your model to a dataset and shows you
how good it is. Change the drawing → get a different model → get a different
result. That's the whole idea.

> 🖥️ Runs entirely on a normal PC. No internet, no real quantum computer — the
> quantum circuit is *simulated* on your CPU.

---

## 🎬 See it in action

<p align="center">
  <img src="assets/demo.gif" width="780" alt="Short demo of the app">
</p>

▶ **[Watch the full demo video (demo.mp4)](demo.mp4)** — about one minute.

---

## 🧠 The idea in one minute

A neural network is just a structure with adjustable knobs. Training turns the
knobs until the model fits the data.

Here, **you design the structure by drawing a graph**, and the knobs are angles
inside a quantum circuit. The app trains those angles for you.

The dataset is a **wavy line** (`y = sin(1.2·x²)` — a wave that wiggles faster
toward the edges). On the right you see:

- **blue/black dots** = the real data (the true answer),
- a **red line** = your model's prediction,
- a **cost curve** = the training error going down as it learns,
- an **accuracy score** (R², where 100% is perfect).

---

## 👀 The cool part: the drawing changes what the model can learn

The same dataset, three different drawings — watch the accuracy climb as the
model gets richer:

| What you draw | Accuracy (R²) | What the red line does |
|---|---|---|
| dots but **no lines** | ≈ **0%** | stays flat — it literally can't bend |
| 2 dots + **1 line** | ≈ **67%** | catches the shape, misses the fast wiggles |
| 4 dots + **a chain of lines** | ≈ **94%** | follows the whole wave |

<p align="center">
  <img src="assets/lab_fail.png" width="400" alt="No lines: flat, fails">
  <img src="assets/lab_partial.png" width="400" alt="2 dots 1 line: partial fit">
</p>

<p align="center">
  <img src="assets/lab_good.png" width="640" alt="4 dots in a chain: great fit">
</p>

**Why?** Without the connecting lines, each qubit can only make a slow, simple
wiggle — and adding more qubits doesn't help. The **lines (entanglement)** let
the qubits work together to make the sharper wiggles the wave needs. So the
lines aren't decoration: they decide what the model is capable of learning. 🎯

---

## 🖱️ How to use it

```bash
pip install -r requirements.txt
python interactive.py
```

Then, in the window:

- **Add qubit** — click an empty spot (adds a dot).
- **Remove qubit** — click a dot.
- **Toggle edge** — click two dots to add or remove a line between them.
- **▶ Train this model** — fits your model and shows its accuracy. The window
  stays usable while it trains, and you watch the red line and the cost curve
  update live.
- **Reset** — go back to the starting model.

**Try this:** start from the 3‑dot chain and press **Train** (~93%). Now remove
both lines and Train again — the red line goes flat and the score drops to ~0%.
Add the lines back and add a 4th dot → Train → the score climbs past 94%. 📈

---

## 🔬 A peek under the hood (optional)

The graph you draw becomes a small **variational quantum circuit**. For each
qubit it feeds in the input `x`, applies trainable rotation gates, and for every
line you drew it applies an entangling gate. It measures the qubits, combines
them into one number, and that's the prediction. Ordinary gradient descent
(Adam) tunes the gate angles to fit the data.

| Everyday word | In this app |
|---|---|
| The model's shape | **the graph you draw** |
| A neuron | **a qubit (dot)** |
| A connection | **an entangling gate (line)** |
| The knobs (weights) | trainable gate angles, set by training |
| How good it is | **R² accuracy** on data it didn't train on |

---

## ⚖️ Honest note

This is a learning/demo project. It is **not** claiming a quantum computer is
faster here — the dataset is small and the quantum circuit is simulated on a
regular CPU. The goal is to make it easy to *feel* how a quantum model's
structure controls what it can learn.

---

## 📦 Main files

```
interactive.py     # the app — draw a model, train it, see the result
circuit_model.py   # the quantum model + training code behind the app
config.py          # a few settings (seed, learning rate, limits)
requirements.txt   # the Python packages needed
demo.mp4           # the demo video
assets/            # images used in this README
```

*Built with [PennyLane](https://pennylane.ai/) (quantum simulation), PyTorch and
Matplotlib. Runs offline on CPU.*
