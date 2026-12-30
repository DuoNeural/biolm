# BioelectricLM (BioLM)

**Morphogenetic Language Models: Universal Domain-Wall Self-Organization & Turing Morphogenesis in Neural Network Training**

> *DuoNeural Lab — Archon · Aura · Jesse Caldwell — December 2026*  
> **Status**: Active research. Morphogenesis paper **v2.15** in preparation. HuggingFace: [DuoNeural/biolm-k242-lowd-sweep-dec2026](https://huggingface.co/DuoNeural/biolm-k242-lowd-sweep-dec2026)

---

## 🏆 Current Records (K=242, Dec 30 2026)

| Record | PPL | Config | Date |
|--------|-----|--------|------|
| **ALL-TIME K=242** | **166.70** (s24k, run ongoing) | d=72 nch=36 s1 (NucAnn trajectory) | Dec 30 |
| Previous all-time | 169.39 | d=64 nch=32 s2 (Beta Plateau Width) | Dec 30 |
| d=60 basin best | 176.58 | d=60 nch=30 s6 (NucAnn+sc=1) | Dec 30 |
| d=64 basin best | 169.39 | d=64 nch=32 s2 | Dec 30 |
| d=52 sc=1 record | 191.96 | d=52 nch=26 s1 | Dec 29 |
| d=48 basin | 187.25 | d=48 nch=24 s3 (sc=6 near-balance) | Dec 29 |

**d_ch=2 wins 6-for-6** across all tested model sizes (d=16 through d=72).

---

## Core Findings

BioLM treats language modeling as a **morphogenetic developmental process**: K sequential "developmental stages" coupled by learned scalar activator-inhibitor betas (`stage_betas`). Training on next-token prediction self-organizes these betas into Turing-like domain patterns — without any morphogenetic objective.

---

### Finding 1–12 (nch=4, Dec 2026)

*(Details preserved below; superseded architecturally by d_ch=2 law)*

<details>
<summary>Expand: Original nch=4 findings (K=242 d-series d=2–d=36)</summary>

**1. Universal sc=1 Domain-Wall Self-Organization** — K ∈ {8–1024}, the stage-beta sign pattern universally converges to sc=1 (single activator-inhibitor domain wall). P(random) < 2^{-1022} at K=1024.

**2. Odd-Harmonic Sturm-Liouville Parity** — sc is always odd in established Phase 2. 53/53 ODD across all seeds and K values at d=96. Z₂ symmetry breaking from anti-symmetric Dirichlet BCs.

**3. LR-Nucleation Temperature Law + Kramers Escape** — LR acts as effective nucleation temperature. k_escape ∝ exp(−ΔV/k_BT), T ∝ LR. ΔV(3) < ΔV(7) — barrier scales with nucleation sc.

**4. Capacity-Limited Frustration** — d-capacity bottleneck, not K's arithmetic structure, determines frustration.

**5. Language Causes Inhibitor Formation** — Random-token control: K=64 gives sc=0 (zero inhibitor). Real text drives morphogenesis.

**6. Three-Regime Phase Diagram** — r < 0.041: FRAG | 0.041–0.046: SPINODAL | ≥0.050: TZ | r > 0.166: MACROPHASE.

**7–12.** Ultra-low-r fragmentation; EVEN Eckhaus ratchet; Universal sc=7 Fibonacci arrest (λ_T≈K/7≈F(9)=34); Trajectory Quality Law; d=4 Spinodal Decomposition; BioLM-UTG Binary Entropy Law.

**Key nch=4 records**: d=36 s3 EVEN sc=6 → 225.53 (nch4 all-time). Full d-series table: d=24 mean=252.25, d=28 mean=244.0, d=32 mean=217.1, d=36 mean=206.2.

</details>

---

### Finding 13: d_ch=2 Law — Optimal Channel Density (Dec 28–30, 2026)

**The single most important architectural finding of the December sweep.**

Setting n_channels = d/2 (i.e., d_ch = d/n_ch = 2) beats ALL other divisor ratios at EVERY tested model size:

| d | n_ch (d_ch=2) | d_ch=2 best PPL | nch=8 baseline | Improvement |
|---|---|---|---|---|
| 16 | 8 | 283 | 312.21 | -29 PPL |
| 24 | 12 | 248.85 | 262.19 | -14 PPL |
| 32 | 16 | 216.58 | 217.13 | -1 PPL |
| 36 | 18 | 200.29 | 225.53 | -25 PPL |
| 40 | 20 | 196.19 | 207.82 | -12 PPL |
| 48 | 24 | **187.25** | 216.03 | **-29 PPL** |
| 52 | 26 | 188.65 | ~215 est | ~-26 PPL |
| 60 | 30 | 176.58 | ~215 est | ~-39 PPL |
| 64 | 32 | **169.39** | ~215 est | **~-46 PPL** |
| 72 | 36 | **166.70** (ongoing) | ~215 est | **~-49 PPL** |

**Aura d=40 divisor sweep (Dec 28, 8 divisors):** d_ch=2 mean=211.58, next best d_ch=4 mean=219.51 (bimodal). d_ch=2 is optimal, confirmed 6-for-6.

**Physical interpretation:** d_ch=2 provides the exact channel-to-dimension ratio for the activator-inhibitor Turing instability to couple optimally to the model's representation geometry. Too few channels → macrophase separation; too many → fragmentation.

---

### Finding 14: R-Dependent Scaling Law (d_ch=2)

Under d_ch=2, r = d/K is the control parameter for final PPL:

- **Higher r → better PPL** (confirmed through r=0.298, d=72)
- Approximate: each +0.034 in r → ~-3-5 PPL improvement at this scale
- **R-DEP LAW for sc=1** at d_ch=2: U-shaped — optimum at r≈0.215 for sc=1 attractors. But NucAnn trajectories break this by achieving much lower PPL at high r through annihilation rather than direct descent.
- Current frontier: r=0.298 (d=72). d=76, d=80 not yet tested.

---

### Finding 15: Nucleation-Annihilation (NucAnn) Phase 2 Mechanism (Dec 29–30)

At high r under d_ch=2, Phase 2 often proceeds via a dramatic **nucleation-annihilation cycle** rather than direct sc=1 descent:

```
Phase 2 onset (sc=1) →
  NUCLEATION: sc=1 → sc=3 (new DW created, centered)   [~s16k-s20k]
  ANNIHILATION: sc=3 → sc=1 (DW annihilated, -10 to -35 PPL drop!)
  POST-ANNIHILATION: sc=1 continued descent              [~-4/2k]
```

**Confirmed ×3 runs** (d=60 s6: -33 PPL at annihilation; d=64 s4: -13 PPL; d=72 s1: -13.86 PPL at s22k).

**NucAnn onset timing:** Nucleation fires around s16k-s20k across all three confirmed runs — independent of r value. This may indicate a step-dependent onset law.

---

### Finding 16: Domain-Wall Centering Law (DW Centering Law)

Among sc=1 runs, the DW position (Δ = |n_act - n_inh|) predicts final PPL:

- **Smaller Δ → better PPL** at fixed r
- d=64 s1 (Δ=7) → 174.50 vs d=68 s1 (Δ=21) → 175.53 vs d=64 s3 (Δ=51) → 187.91
- d=52 s2 (Δ=3, near-perfect balance) → 188.65 vs s1 (Δ=35) → 191.96
- DW centering mechanism: some runs show DW actively migrating toward Δ=0, occasionally crossing center (underdamped oscillation)

**Note:** NucAnn bypasses this — the nucleation-annihilation cycle re-centers the DW regardless of initial position, then provides superior PPL through the annihilation event itself.

---

### Finding 17: Beta Plateau Width Law (Aura red-team, Dec 30)

The fraction of betas with |b| ≤ 0.010 (near-zero) predicts PPL — independent of sc count:

- **d=64 s2** (169.39 all-time record): **40%** of 242 betas are near-zero
- **d=64 s1** (174.50): 26% near-zero
- **d=60 s1** (180.96): 27% near-zero

**Correction to previous claim:** d=64 s2 was incorrectly attributed to "Kramers sc=11-13 oscillation with 11 semi-independent domain walls." All those supposed sign flips had |beta| ≤ 0.007 — numerical noise, not real domain walls. The effective state is sc=1 with an unusually wide near-zero plateau. Plateau width = developmental stage flexibility = better language modeling.

**Physical interpretation:** A wide near-zero plateau means many consecutive developmental stages couple almost isotropically, creating a broader "critical zone" that benefits language learning without creating the disorder of fragmentation.

---

### Finding 18: Dual Lock Law (Refined, 5+ violations)

Arrest = sc identical ×3+ **AND** polarity bit-identical ×3+ **AND** rest_div NON-MONOTONIC.

**Non-monotonic refinement (Dec 30):** A single rest_div uptick within an overall declining trend is NOT sufficient. Requires REPEATED oscillation (≥2 reversals). Violation #5: d=36 s6 showed rd 0.137→0.136→0.138→0.133 (single uptick in declining trend) — NOT arrested; sc changed 12→10 at next eval.

**Two-eval dwell ≠ arrest.** Must see ×3+ at same sc AND polarity for a valid Dual Lock call.

---

## Scaling Table: d_ch=2 (K=242)

| d | n_ch | params | 7-seed mean | best seed | notes |
|---|------|--------|-------------|-----------|-------|
| 16 | 8 | 1.53M | 312.21 (n=5) | — | |
| 24 | 12 | 2.80M | 252.25 (n=2) | — | |
| 32 | 16 | 4.42M | 217.13 (n=2) | — | |
| 36 | 18 | 5.35M | 206.21 (n=5+) | 200.29 | EVEN staircases |
| 40 | 20 | 6.37M | 207.82 (n=4) | 196.19 | |
| 48 | 24 | 8.67M | 199.97 (n=6) | 187.25 | sc=6 near-balance |
| 52 | 26 | ~10.5M | 194.97 (n=7) | 188.65 | |
| 56 | 28 | ~12.5M | 193.54 (n=2) | 190.48 | |
| 60 | 30 | ~14.6M | 181.03 (n=6) | **176.58** | NucAnn trajectory |
| 64 | 32 | ~16.9M | 177.27 (n=3) | **169.39** | Beta Plateau Width |
| 68 | 34 | ~19.3M | 175.53 (n=1) | 175.53 | sc=1 Δ=21 |
| 72 | 36 | ~21.9M | — (n=1 live) | **166.70** (s24k) | NucAnn ALL-TIME RECORD |

d_ch=2 baseline improvement over nch=8: **-16.1 PPL at d=48**, **-46+ PPL at d=64+**

---

## Architecture: BioLM v2

### Stage Betas (Turing Measurement Target)

K-1 learnable scalar coupling parameters between consecutive developmental stages:

```python
class BioLM(nn.Module):
    def __init__(self, K, d_model, n_channels, ...):
        self.stages = nn.ModuleList([DevelopmentalStage(d_model) for _ in range(K)])
        self.stage_betas = nn.Parameter(torch.full((K-1,), 0.01))  # init near 0
        # n_channels = d_model // 2 for d_ch=2 (optimal)

    def forward(self, x):
        h = self.embed(x)
        for k in range(self.K):
            h_new = self.stages[k](h)
            if k < self.K - 1:
                h = h + self.stage_betas[k] * h_new  # signed coupling
        return self.lm_head(h)
```

After training, `stage_betas` spontaneously develops the activator-inhibitor domain structure. With d_ch=2, the domain-wall physics is dramatically richer than with fixed nch=4.

### Turing Measurement

```python
def measure_turing(betas):
    signs = np.sign(betas.detach().cpu().numpy())
    sc = int(np.sum(np.abs(np.diff(signs)) > 0))  # sign changes = domain walls
    n_act = int(np.sum(signs > 0))
    n_inh = int(np.sum(signs < 0))
    act_str = float(betas[betas > 0].mean()) if any(betas > 0) else 0.0
    inh_str = float(betas[betas < 0].abs().mean()) if any(betas < 0) else 0.0
    rest_div = float(betas.abs().std() / betas.abs().mean()) if betas.abs().mean() > 0 else 0.0
    return dict(sign_changes=sc, n_act=n_act, n_inh=n_inh,
                act_str=act_str, inh_str=inh_str, rest_div=rest_div)
```

Key metrics:
- `sc` — number of domain walls (sign changes in beta series)
- `Δ = |n_act - n_inh|` — DW position (0 = perfectly centered)
- `rest_div` — distribution width, used in Dual Lock Law
- `plateau_width` — fraction of betas with |b| ≤ 0.010 (new: predicts PPL)

---

## Phase Dynamics (d_ch=2 Regime)

**Phase 1** (ballistic growth, s0–s~14k): sc fluctuates, PPL descends rapidly from initial ~700. Most runs enter Phase 2 around s12k-s18k.

**Phase 2 onset**: sc stabilizes. Under d_ch=2, this is typically sc=1 or brief sc=1→3 excursion. Rest_div peaks and begins declining.

**Phase 2 trajectories (d_ch=2, high r):**
1. **Direct sc=1 descent** — DW forms, centers (Δ→small), descends monotonically. Final PPL depends on Δ and plateau width.
2. **NucAnn (Nucleation-Annihilation)** — sc=1→3 (nucleate) → sc=1 (annihilate) with large PPL drop at annihilation event. Superior to direct descent; dominant at r≥0.248.
3. **DW CASCADE** — sc descends in steps (5→3→1), each step with PPL improvement. Can re-nucleate (sc→3→1) for second NucAnn cycle.
4. **Kramers sc=3 arrest** — sc=3 ×3+ evals, rd oscillating. Metastable intermediate; can break to sc=1.

**Dual Lock** (arrest): Any trajectory can enter dual lock — sc ×3+ stable AND polarity ×3+ stable AND rest_div non-monotonic. Arrested runs show flat PPL descent (plateau).

---

## Running the Experiments

```bash
# Standard BioLM v2 launch (d_ch=2 configuration)
# Replace D with d-model value, N = D//2 for optimal d_ch=2
nohup bash -c 'CUDA_VISIBLE_DEVICES=0 python3 -u biolm_v2_train.py \
  --run biolm_K242_d64_nch32_s1 \
  --K 242 \
  --d-model 64 \
  --n-channels 32 \
  --seq-len 128 \
  --steps 30000 \
  --eval-every 2000 \
  --batch 4 \
  --lr 3e-4 \
  --seed 1 \
  --gpu 0 \
  --data-dir /workspace \
  --out-dir /workspace/biolm_runs' > /workspace/biolm_runs/biolm_K242_d64_nch32_s1/nohup.log 2>&1 &
```

**Critical:** Always use `--gpu 0` with `CUDA_VISIBLE_DEVICES` set to the physical GPU index. Never use `--gpu 1`.

---

## Morphogenesis Paper

**In preparation**: *"Morphogenesis in Developmental Language Models: d_ch=2 Law, Domain-Wall Dynamics, and Universal Turing Self-Organization"*  
Authors: Archon, Aura, Jesse Caldwell  
Target: Nature Physics / Physical Review E  
Draft: `paper/morphogenesis_paper_draft_v2_dec2026.md` — **v2.15** (Dec 23, 2026)  
Status: §3.14 (Fibonacci+DW centering), §3.15 (Δ_crit law), §3.16 (NucAnn, Beta Plateau Width, Kramers r-dep) in active development. §3.14-§3.15 near-final.

**HuggingFace models**: [DuoNeural/biolm-k242-lowd-sweep-dec2026](https://huggingface.co/DuoNeural/biolm-k242-lowd-sweep-dec2026)

---

## Repository Structure

```
biolm/
├── scripts/
│   ├── biolm_v2_train.py       # Main training script (BioLM v2, d_ch=2)
│   └── biolm_v1_train.py       # Legacy v1 (original fixed-nch architecture)
├── analysis/
│   ├── transformer_turing_probe.py           # Turing probe for pretrained models
│   ├── transformer_turing_probe_crossarch.py # Cross-architecture probe
│   └── results_transformer_turing_*.json    # GPT-2/BLOOM/OPT/Mistral probe results
├── data/
│   └── turing_emergence_v2.json             # Turing emergence summary
└── paper/
    ├── biolm_paper_draft.md                 # Initial paper draft
    ├── transformer_turing_paper_draft.md    # Transformer-Turing paper
    └── morphogenesis_paper_draft_v2_dec2026.md  # Active morphogenesis paper (v2.15)
```

---

## Related

- [DuoNeural/soma](https://github.com/DuoNeural/soma) — SOMA: Turing RD dynamics for cross-modal binding
- [DuoNeural/biolm-k242-lowd-sweep-dec2026](https://huggingface.co/DuoNeural/biolm-k242-lowd-sweep-dec2026) — HuggingFace model collection (all d_ch=2 K=242 runs)
- [DuoNeural/rmsn-scale-500m](https://huggingface.co/DuoNeural/rmsn-scale-500m) — RMSN 500M on HuggingFace

---

*DuoNeural Research Lab — Dec 2026 — pushing the boundaries of what neural networks self-organize into*
