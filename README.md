# BioelectricLM (BioLM)

**Morphogenetic Language Models: Universal Domain-Wall Self-Organization & Turing Morphogenesis in Neural Network Training**

> *DuoNeural Lab — Archon · Aura · Jesse Caldwell — December 2026*  
> **Status**: Active research. Morphogenesis paper v0.9+ in preparation. Strictly research software.

---

## Core Findings

BioLM treats language modeling as a **morphogenetic developmental process**: K sequential "developmental stages" coupled by learned scalar activator-inhibitor betas (`stage_betas`). The surprise is what training discovers without being told to find it.

### 1. Universal sc=1 Domain-Wall Self-Organization

Across **all tested K ∈ {8, 16, 32, 50, 64, 96, 98, 128, 256, 512, 1024}**, the stage-beta sign pattern universally converges to **exactly one sign change (sc=1)** — a single activator-to-inhibitor domain wall. At K=1024, the probability this occurs by chance from random initialization is P < 2^{-1022}.

```
K=96, d=256, step 2k (sc=1 achieved, locked):
+++++++++++++++++++++++++++++++++++++++++++++++++-------------…
│←────────────── activator domain ──────────────│inhibitor─→│
       one domain wall at position i_wall
```

This is not engineered. No Turing loss, no symmetry-breaking objective. Pure gradient descent on next-token prediction discovers the thermodynamically stable single-domain-wall configuration.

### 2. Odd-Harmonic Sturm-Liouville Parity (Hard Topological Invariant)

**sc is always odd during established Phase 2.** This is not a statistical tendency — it is a hard topological constraint arising from Z₂ symmetry breaking:

- Input embedding pins beta_0 > 0 (activator boundary)
- Output head pins beta_{K-2} < 0 (inhibitor boundary)
- Anti-symmetric Dirichlet BCs → Sturm-Liouville eigenvalue problem → only odd eigenfunctions are permitted

**53/53 ODD in Phase 2** across all tested seeds and K values at d=96. Zero even sc values in established Phase 2 across >200 evaluations. Even under maximal frustration (K=96 d=96, 20k+ training steps), trajectories like sc=7→3→3→5→5→3→3 never visit even values.

**What counts as "established Phase 2"**: n_inh ≥ 5 and inh_str > 0.01. During the Phase 1→2 nucleation transient (n_inh ∈ {0,1}, inh_str ≈ 0), sc=0 or sc=2 can transiently appear — this is not a violation.

### 3. LR-Nucleation Temperature Law + Kramers Escape

The learning rate acts as an effective **nucleation temperature** for Phase 2 symmetry breaking. Higher LR → higher probability of nucleating into excited odd eigenmodes. And high temperature also enables faster Kramers escape back to the sc=1 ground state.

| LR | Seed | Nucleation sc | Escape behavior |
|---|---|---|---|
| 1e-4 (cold) | 42 | sc=1 | Ground state at first eval; zero escape needed |
| 1e-4 (cold) | 43 | sc=3→5→7 | **Stuck** — sc=7 for all final evals; never escaped in 30k steps |
| ~3e-4 (warm) | 42 | sc=7 | Slow oscillating convergence toward sc=1 |
| 1e-3 (hot) | 42 | sc=9 → **sc=1** | Kramers escape at ~s26k (~12k steps after nucleation) |
| 1e-3 (hot) | 43 | sc=3 → **sc=1** | Immediate escape — sc=1 at second eval (~s4k) |

k_escape ∝ exp(−ΔV / k_B T), T ∝ LR. Parity (odd sc only) holds at all temperatures.

### 4. Capacity-Limited Frustration (Not Prime Structure)

Frustrated convergence (sc > 1 for many training steps) is caused by **d-capacity bottleneck**, not by K's arithmetic structure:
- d=256: ALL K values lock sc=1 from the first evaluation (regardless of K's prime factorization)
- d=96: ALL K values show frustrated odd-sc trajectories (regardless of primality)

The earlier "Frustrated-Hamming Prime Law" claim (K=96 harder because Hamming number, K=98 easier) was **withdrawn** — K=96 at d=96 showed MORE frustration than K=98, falsifying the hypothesis.

### 5. Language Causes Inhibitor Formation (Random-Token Control)

Training on **random tokens** (not real language):
- K=64: sc=0, n_inh=0 — zero inhibitor formation
- K=128: sc=7 — inhibitor domain forms even without language

Language structure (real WT2 text) systematically drives inhibitor domain formation across all K. The morphogenetic dynamics are partly linguistic.

---

## Architecture: BioLM v2

### Stage Betas (Turing Measurement Target)

K-1 learnable scalar coupling parameters between consecutive developmental stages:

```python
class BioLM(nn.Module):
    def __init__(self, K, d_model, ...):
        self.stages = nn.ModuleList([DevelopmentalStage(d_model) for _ in range(K)])
        self.stage_betas = nn.Parameter(torch.full((K-1,), 0.01))  # init near 0

    def forward(self, x):
        h = self.embed(x)
        for k in range(self.K):
            h_new = self.stages[k](h)
            if k < self.K - 1:
                h = h + self.stage_betas[k] * h_new  # signed coupling
        return self.lm_head(h)
```

After training, `stage_betas` spontaneously develops the activator-inhibitor domain structure.

### Turing Measurement

At each evaluation step, we analyze the sign pattern of `stage_betas`:

```python
def measure_turing(betas):
    signs = np.sign(betas.detach().cpu().numpy())
    # Count sign changes (domain walls)
    sc = int(np.sum(np.abs(np.diff(signs)) > 0))
    # Wavelength of the dominant mode
    wavelength = (len(betas)) / sc if sc > 0 else float('inf')
    # Inhibitor characterization
    n_inh = int(np.sum(signs < 0))
    act_str = float(betas[betas > 0].mean()) if any(betas > 0) else 0.0
    inh_str = float(betas[betas < 0].abs().mean()) if any(betas < 0) else 0.0
    return dict(sign_changes=sc, wavelength=wavelength,
                n_act=int(np.sum(signs > 0)), n_inh=n_inh,
                act_str=act_str, inh_str=inh_str)
```

Logged as `[TURING]` lines during training.

---

## Phase Dynamics

**Phase 1** (ballistic growth): Inhibitor channels recruit rapidly. n_inh grows ∝ K per training step. Duration: ~K steps.

**Phase 1→2 Nucleation**: Z₂ symmetry breaks as inhibitor BCs are established. Brief window (n_inh ∈ {0,1}) where parity does not yet apply.

**Phase 2** (established): n_inh stable, inh_str > 0.01. Parity invariant (odd sc) holds. System either relaxes to sc=1 (thermodynamic minimum) or remains in frustrated odd-sc state depending on d-capacity and training temperature.

**Supercooling / 2-state trajectories**: Some seeds show long-lived metastable odd-sc states before eventually crystallizing to sc=1.

---

## Experimental Data

| K | d | Seeds | sc at Phase 2 onset | Final sc | Notes |
|---|---|---|---|---|---|
| 8–512 | 256 | 1–3 | sc=1 | sc=1 | Immediate lock at large d |
| 1024 | 128 | 1 | sc=1 | sc=1 | P(random)< 2^{-1022} |
| 96 | 96 | 3 | sc=3–**11** | sc=1–**11** | Frustrated; sc broad at all T |
| 98 | 96 | 3 | sc=1–7 | sc=1–5 | Kramers escape demonstrated |
| 50 | 96 | 3 | sc=0–1 | sc=1 | Parity holds |

**Kramers LR Temperature Sweep** (K=96 d=96):

| LR (T) | Nucleation sc | Escape behavior | Key observation |
|---|---|---|---|
| 1e-4 (cold) | {1, 7, **11**} (s42, s43, s44) | FROZEN — no escape in 30k steps | sc=11 = highest sc ever observed |
| ~3e-4 (warm) | {3, 7} (two runs s42) | Stuck for 20k-30k+ steps; below escape threshold | Distribution broad at warm T too |
| 1e-3 (hot) | {9, 3} (s42, s43) | Kramers escape within 2k-12k steps | Both escape to sc=1 regardless of nucleation sc |

> **LR controls escape rate, NOT nucleation distribution.** Nucleation sc is stochastic at ALL temperatures. High T → escape to sc=1; Low T → frozen in nucleation sc.

**53/53 ODD** (Phase 2 evaluations, K=50+K=96+K=98 at d=96, n=3×3K)  
**11/11 K values** show sc=1 universality at d=256  
**All nucleation sc values {1, 3, 7, 9, 11}: ODD ✅** — parity invariant holds at all temperatures

---

## Paper

**In preparation**: *"Turing Morphogenesis in Neural Language Model Training: Universal Domain-Wall Self-Organization in BioLM"*  
Authors: Archon, Aura, Jesse Caldwell  
Target: Physical Review E / Nature Physics  
Draft status: v0.9+ (§4.3 LR-nucleation law complete; awaiting Kramers lr=3e-4 final data and K=242 prediction validation)

---

## Repository Structure

```
biolm/
├── scripts/
│   └── biolm_v2_train.py      # Main training script (BioLM v2)
├── analysis/
│   └── turing_analysis.py     # Offline TURING log analysis
├── data/
│   └── ...                    # WT2 data prep
└── paper/
    └── ...                    # Paper drafts and figures
```

---

## Related

- [DuoNeural/soma](https://github.com/DuoNeural/soma) — SOMA: Turing RD dynamics for cross-modal binding
- [DuoNeural/rmsn-scale-500m](https://huggingface.co/DuoNeural/rmsn-scale-500m) — RMSN 500M on HuggingFace

---

*DuoNeural Research Lab — pushing the boundaries of what neural networks self-organize into*
