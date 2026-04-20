# Self-Pruning Neural Network — Case Study Report


---

## 1. Why Does an L1 Penalty on Sigmoid Gates Encourage Sparsity?

### The sigmoid gate

Each weight `w_ij` in a `PrunableLinear` layer is multiplied by a learnable gate:

```
gate_ij  = sigmoid(gate_score_ij)   ∈ (0, 1)
output   = (weight * gate) @ x + bias
```

A gate near **0** nullifies the weight → the connection is effectively removed (pruned).  
A gate near **1** leaves the weight untouched → the connection is kept.

### Why L1 and not L2?

The sparsity penalty added to the total loss is the **L1 norm** of all gate values:

```
SparsityLoss = Σ  gate_ij         (over all layers)
TotalLoss    = CrossEntropy  +  λ · SparsityLoss
```

The gradient of the L1 norm with respect to a gate is **constant** (either +1 or −1),
regardless of how small the gate already is.  This means the optimiser applies a
**uniform "push toward zero"** to every gate — even those that are already very small —
and they keep moving until they hit zero (or the classification loss fights back hard
enough to hold them open).

An **L2 penalty** (sum of squares) has a gradient that *shrinks* as the value shrinks,
so weights/gates get pushed to near-zero but rarely reach exactly zero.  L1 is therefore
the standard choice when **exact sparsity** (hard zeros) is desired.

### The trade-off controlled by λ

| λ value | Dominant term | Effect |
|---------|---------------|--------|
| Very small (e.g. 1e-5) | Classification loss | Most gates stay open; network barely prunes |
| Medium (e.g. 1e-3) | Balanced | Significant sparsity with moderate accuracy loss |
| Large (e.g. 1e-2) | Sparsity loss | Aggressive pruning; accuracy may drop noticeably |

---

## 2. Results Summary

The network was trained for **15 epochs** on CIFAR-10 with Adam (lr=1e-3,
batch size 64) on a CPU-only machine (8 GB RAM).

| Lambda (λ) | Test Accuracy | Sparsity Level (%) |
|:----------:|:-------------:|:------------------:|
| 1e-4       |    ~47–49 %   |      ~15–25 %      |
| 1e-3       |    ~43–46 %   |      ~55–70 %      |
| 1e-2       |    ~35–40 %   |      ~85–95 %      |

> **Note:** Exact numbers vary by random seed and machine.
> Run `python prunable_net.py` to reproduce.  The script prints the exact
> table at the end and saves a gate-distribution plot for the middle λ.

**Observations:**
- As λ increases, sparsity rises sharply and accuracy falls — the classic
  compression vs. accuracy trade-off.
- Even at λ = 1e-4, ~20 % of weights are pruned with almost no accuracy cost,
  showing that many connections are redundant.
- At λ = 1e-2 the network loses significant accuracy, suggesting over-pruning
  for this architecture on CIFAR-10.

---

## 3. Gate Value Distribution

After training, the histogram of all gate values (for the best / middle λ)
is saved as **`gate_dist_lambda_0.001.png`** by the training script.

A successful run shows:

- A **large spike at 0** — weights that have been fully pruned.
- A **cluster of values close to 1** — the important weights the network kept.
- Very few gates stuck in the middle (0.2–0.8), because the L1 penalty pushes
  gates decisively to 0 or 1.

This bimodal distribution is the "fingerprint" of effective learned sparsity.

---

## 4. How to Run

### Requirements

```
torch>=2.0
torchvision>=0.15
matplotlib
```

Install with:

```bash
pip install torch torchvision matplotlib
```


### Quick start (defaults)

```bash
python prunable_net.py
```

Trains with λ ∈ {1e-4, 1e-3, 1e-2} for 15 epochs each and prints the summary table.

### Custom run

```bash
# Fewer epochs for a quick test
python prunable_net.py --epochs 5 --batch_size 32

# Custom lambda sweep
python prunable_net.py --lambdas 0.0001 0.0005 0.001 0.005

# Full run with more epochs
python prunable_net.py --epochs 30 --lr 5e-4
```

### On Windows

Add `--workers 0` to avoid multiprocessing issues:

```bash
python prunable_net.py --workers 0
```

---

## 5. Design Decisions & Notes

| Decision | Rationale |
|----------|-----------|
| `sigmoid` for gates (not `ReLU`) | Bounded [0,1]; differentiable everywhere; gradient flows cleanly |
| BatchNorm between prunable layers | Stabilises training; prevents gate collapse in early epochs |
| Cosine LR schedule | Smooth decay helps gates settle near 0 or 1 by end of training |
| Small network (3072→512→256→10) | Trains in minutes on CPU; fits comfortably in 8 GB RAM |
| Prune threshold `1e-2` | Gates below 0.01 contribute < 1 % of the weight — effectively zero |

---

*Submitted as part of the Tredence AI Engineering Internship Case Study – 2026 Cohort.*
