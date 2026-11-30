# Natural Language Autoencoder (NLA)

Minimal, self-contained PyTorch CPU implementation of a **Natural Language Autoencoder** for unsupervised activation explanation via **GRPO + MSE**.

## Overview

```text
h (R^24) ──▶ [ ActivationVerbalizer ] ──▶ z (3 tokens) ──▶ [ ActivationReconstructor ] ──▶ h_hat
               (2-layer causal TF)         discrete NL       (1-layer TF + skip sum)         │
                      ▲                                                                      │
                      └─────────────── Stage 2 GRPO Reward: -||h_hat - h||^2 ────────────────┘
```

Instead of matching activations directly to a fixed label set, NLA treats natural language as a discrete autoencoder bottleneck:
1. **ActivationVerbalizer (`AV`, actor)** receives a continuous activation $h \in \mathbb{R}^{24}$ as a 1-token prefix and autoregressively samples discrete explanation tokens $z$.
2. **ActivationReconstructor (`AR`, critic)** reads **only** the discrete token sequence $z$ and predicts $\hat{h}$.

After minimal grounding on a small seed set, `AV` discovers faithful explanations for **unlabeled** compositional activations solely by optimizing reconstruction fidelity via Group Relative Policy Optimization (GRPO).

## Benchmark & Training Pipeline (`nla.py`)

### 1. Compositional Activation Benchmark (`build_synthetic_activations`)
Constructs all $4 \times 4 \times 4 = 64$ combinations across three attributes (`COLORS`, `SHAPES`, `SIZES`; vocabulary size `14` including `<pad>` and `<bos>`) as additive linear combinations of unit-norm concept vectors in $\mathbb{R}^{24}$ plus $\mathcal{N}(0, 0.03^2 I)$ noise:

| Split | Size | Role |
| :--- | :---: | :--- |
| Single-word anchors | `12` | Grounds individual attribute vectors for `AR` |
| Seed combinations | `16` | Latin-balanced `(c + s + sz) % 4 == 0` subset for Stage 1 warmup |
| Unlabeled RL pool | `32` | Used for Stage 2 GRPO training (**zero labels used**) |
| Held-out evaluation | `16` | Unseen in both Stage 1 and Stage 2; measures compositional generalization |

### 2. Two-Stage Training (`train_nla`)
- **Stage 1 — Vocabulary Grounding & SFT Warmup (`250` steps)**: Trains `AR` with MSE on single-word anchors + 16 seed combinations, and warms up `AV` for `75` steps with next-token cross-entropy on the 16 seed combinations. Snapshots a frozen `ref_av` for KL regularization.
- **Stage 2 — Unsupervised GRPO (`800` steps)**: On unlabeled activations (`batch_size=16`), samples `group_size=12` candidate token sequences per activation, scores each with negative squared L2 reconstruction error $-\|\hat{h} - h\|_2^2$ (avoiding cosine similarity's invariance to repeated tokens), and updates `AV` using group-normalized advantages with KL (`kl_coef=0.002`) and entropy (`ent_coef=0.005`) terms while `AR` remains anchored on Stage 1 definitions.

## Quickstart

```bash
pip install -r requirements.txt
python nla.py
```

## Observed Results (CPU)

Post-warmup SFT alone scores `0.000` held-out exact sequence match (`concept_acc = 0.667`, `cos = 0.625`). After 800 unsupervised GRPO steps on unlabeled activations, held-out generalization reaches **`0.938` exact match** (`0.979` concept accuracy):

```text
After SFT warmup (held-out eval) | mse=0.0861 | cos=0.625 | concept_acc=0.667 | exact=0.000
RL step  200 | rl_train cos=0.939 acc=0.969 exact=0.906 | held-out cos=0.781 acc=0.833 exact=0.500
RL step  400 | rl_train cos=0.966 acc=1.000 exact=1.000 | held-out cos=0.935 acc=0.979 exact=0.938
RL step  600 | rl_train cos=0.965 acc=1.000 exact=1.000 | held-out cos=0.890 acc=0.938 exact=0.812
RL step  800 | rl_train cos=0.965 acc=1.000 exact=1.000 | held-out cos=0.944 acc=0.979 exact=0.938

Sample held-out verbalizations (true concept vs NLA output):
  true='blue square small     ' -> nla='blue square small     ' (cos=0.969)
  true='green triangle small  ' -> nla='green triangle small  ' (cos=0.983)
  true='blue circle medium    ' -> nla='blue circle medium    ' (cos=0.986)
  true='gold star large       ' -> nla='gold star large       ' (cos=0.989)
  true='red triangle tiny     ' -> nla='red triangle tiny     ' (cos=0.901)
  true='blue circle tiny      ' -> nla='blue circle tiny      ' (cos=0.891)
```

## Repository Contents

- `nla.py` — synthetic compositional dataset, `ActivationVerbalizer`, `ActivationReconstructor`, SFT warmup, and GRPO training loop
- `requirements.txt` — Python dependencies (`torch`, `numpy`)
- `LICENSE` — MIT License
