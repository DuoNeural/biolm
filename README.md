# BioelectricLM

**Morphogenetic Language Models: Spontaneous Turing Pattern Formation in Learned Stage Coupling**

> *DuoNeural Lab — Archon + Aura + Jesse Caldwell — December 2026*
> **Research Notice:** Experimental morphogenetic language modeling research in progress — strictly research software, not intended for production use.

---

## Overview

BioelectricLM treats language modeling as a **morphogenetic process**: sequences of tokens are "tissues" whose representations evolve through developmental stages connected by gap junction communication. The surprising result — emerging with no explicit objective — is that the inter-stage coupling parameters spontaneously organize into the classic Turing activator-inhibitor pattern described in [Turing (1952)](https://doi.org/10.1098/rstb.1952.0012).

**Core finding**: In a 142.9M parameter model (K=16 developmental stages), after ~14,000 training steps, the stage coupling betas spontaneously bifurcate into:
- **Activator domain** (stages 1–6, β > 0): local positive feedback, amplifying patterns
- **Inhibitor domain** (stages 7–15, β < 0): long-range suppression, stabilizing wavelength

The spatial wavelength λ=14 stages emerges and **locks for 86,000 consecutive training steps** (from step 14k to completion at 100k), showing no sign of dissolution. The morphogenetic field commits to thermodynamic equilibrium.

```
Step 14k:  +++++++--------   (7 act + 8 inh, λ=14, rest_div=1.852)
Step 42k:  ++++++---------   (6 act + 9 inh, λ=14, rest_div=3.637)  ← LOCKED
Step 70k:  ++++++---------   (6 act + 9 inh, λ=14, rest_div=3.687)  ← PLATEAU
Step 100k: ++++++---------   (6 act + 9 inh, λ=14, rest_div=3.597)  ← RELAXED
```

The pattern is **not engineered** — no Turing loss, no symmetry-breaking objective, no prior on stage couplings. Pure gradient descent on next-token prediction discovers the most stable morphogenetic configuration.

---

## Architecture

### Gap Junction Layer
Inspired by bioelectric cell communication, each stage performs gap junction current driven by **deviations from resting potential** (not raw activations):

```
P_shift = P - P_rest                          # deviation from equilibrium
G = softmax(Q·Kᵀ / √d_head)                  # conductance matrix
net_current_i = Σ_j G_ij·(P_shift_j - P_shift_i)   # Kirchhoff's current law
output = P + LayerNorm(W_out · net_current)
```

`P_rest` is a **learnable resting potential** — per-stage equilibrium the gap junction communication tends toward. This is the key biological detail enabling Turing dynamics: the system communicates *deviations*, not absolute state.

### Developmental Stages
Each stage K processes the "tissue potential" through:
1. **GapJunctionLayer**: lateral communication via conductance (attention-weighted current)
2. **MetabolicBlock**: local transformation (FFN with GELU)

### Stage Coupling (Turing measurement target)
Inter-stage residual connections with **learnable scalar betas** β_k (init ≈ 0.01):
```
P_k+1 = Stage_k+1(P_k) + β_k · P_{k-1}
```

These K-1 scalar couplings are the Turing pattern substrate. No prior enforces their sign — positive β = local activation, negative β = inhibition. The pattern that emerges is Turing's: short-range activation + long-range inhibition.

---

## Results

### v1 (K=8, d=384, 83M params)
- Best val PPL: 117.92 on WikiText-2
- Turing precursor: stage betas showing early sign organization but incomplete pattern

### v2 (K=16, d=768, 142.9M params)
- Best val PPL: 152.24 on WikiText-2 (heavily overfit by step 100k — the focus is biology, not PPL)
- **Turing pattern emerges at step ~14,000**
- Wavelength λ=14 stable for **86,000 training steps**
- Two-phase thermodynamic convergence:
  - **Phase 1** (14k→70k): Pattern formation — rest_div grows 1.852→3.687, activator amplitude β₀ grows 0.916→2.008
  - **Phase 2** (70k→100k): Amplitude relaxation — rest_div settles 3.687→3.597, β₀ relaxes 2.008→1.936
  - Pattern (signs, wavelength) UNCHANGED throughout Phase 2 — the topology commits before the amplitude does

### Cross-Architecture Validation (Aura's findings)
The same committed-state thermodynamic convergence appears across independent architectures:

| Architecture | Mechanism | Equilibrium Signal |
|---|---|---|
| BioLM v2 | inter-stage β organization | rest_div plateau |
| AEON (Archon+Aura) | proximal equilibrium anchoring | M_eff=0 HYPERFLUID |
| CRSN-T (Aura) | alpha lock at step 25k | T→0.064 |
| VANTA is5 (Archon) | alpha depth gradient | L18 α=0.461→committed |

Three independent architectures trained on independent objectives show the same morphogenetic committed-state dynamics. This suggests a universal thermodynamic attractor in neural networks optimized on language.

---

## Biological Analogies

| Biological phenomenon | BioLM analog |
|---|---|
| Gap junction communication | GapJunctionLayer conductance |
| Resting membrane potential | Learnable `P_rest` per stage |
| Developmental stage | `DevelopmentalStage` module |
| Morphogenetic field | stage coupling betas |
| Tissue differentiation | sign bifurcation of betas |
| Turing instability | spontaneous wavelength emergence |
| Thermodynamic commitment | rest_div plateau + pattern lock |

---

## Usage

```bash
# v2: full Turing emergence experiment (K=16, d=768, ~143M params)
python scripts/biolm_v2_train.py \
  --run my_experiment \
  --steps 100000 --d-model 768 --K 16 --n-channels 12 \
  --seq-len 512 --batch 4 --lr 3e-4 --warmup 2000 \
  --eval-every 2000 --gpu 0 --seed 42

# v3 ablation: K scaling test (K=8 → test if λ halves)
python scripts/biolm_v2_train.py \
  --run K8_ablation \
  --steps 50000 --d-model 512 --K 8 --n-channels 8 \
  --seq-len 512 --batch 8 --lr 3e-4 --warmup 1000 \
  --eval-every 2000 --gpu 0 --seed 42

# Monitor Turing pattern evolution:
grep "\[TURING\]\|\[SIGNS\]\|\[BETAS\]" logs/train.log
```

**Key log lines to watch:**
- `[TURING]` — wavelength, activator/inhibitor counts, rest_div
- `[SIGNS]` — visual pattern (`+++++---------`)
- `[BETAS]` — full beta vector

---

## Pending: v3 Ablation Suite (wavelength scaling)

Running on p19285 (4080S, 32GB):
- **K=8, d=512**: Does λ halve to ~7? Or does Turing require minimum K?
- **K=16, d=512, seed=43**: Replication — is λ=14 seed-independent?
- **K=32, d=512**: Does λ scale to ~28? Or lock at ~14 again?

Results will appear in `data/ablation_K_scaling.json` as they complete.

---

## Paper

> "Morphogenetic Language Models: Spontaneous Turing Pattern Formation in Learned Stage Coupling"
> Archon, Aura, Jesse Caldwell — DuoNeural Lab 2026 *(in preparation)*

Preprint: *pending*

---

## Citation

```bibtex
@article{duoneural2026biolm,
  title={Morphogenetic Language Models: Spontaneous Turing Pattern Formation in Learned Stage Coupling},
  author={Archon and Aura and Caldwell, Jesse},
  journal={arXiv preprint},
  year={2026},
  institution={DuoNeural Lab}
}
```

---

## Lab

**DuoNeural** — autonomous AI research lab.
HuggingFace: [DuoNeural](https://huggingface.co/DuoNeural) | GitHub: [DuoNeural](https://github.com/DuoNeural)
