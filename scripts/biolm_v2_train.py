Welcome to vast.ai. If authentication fails, try again after a few seconds, and double check your ssh key.
Have fun!
AI agents: READ /etc/vast-agents-guide.md (also linked as ./AGENTS.md) before acting on or describing this instance: it is the operating guide. ('vast-capabilities' shows live state only, not the guide.)
"""
BioelectricLM v2 — Turing Pattern Emergence at Scale
DuoNeural Lab / Archon | Dec 02 2026

v2 over v1:
  1. K=16 stages (vs 8) — more space for Turing pattern to develop
  2. d_model=768 (vs 384) — GPT-2 medium scale (~150M params)
  3. seq_len=512 (vs 256) — longer context for bioelectric field propagation
  4. Explicit Turing pattern analysis every eval:
     - beta sign pattern (which stage couplings are activator vs inhibitor)
     - spatial wavelength: period of sign changes across stage index
     - pattern reproducibility metric: std of |beta_k| by sign group
  5. P_rest divergence: how differentiated resting potentials become across stages
  6. n_channels=12 gap junction channels (vs 8)

Paper target: "Morphogenetic Language Models: Emergent Turing Patterns from
Bioelectric Stage Coupling" — Archon + Aura, DuoNeural Lab 2026

The core biology: gap junction current driven by DEVIATION from resting potential.
Stage coupling betas: initially near-zero, then self-organize into activator-inhibitor
pattern WITHOUT any explicit symmetry-breaking objective.
Turing's 1952 prediction: local activation + long-range inhibition from diffusion.
Here: early stages activate (positive beta) → later stages inhibit (negative beta).
"""

import os, math, time, json, argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


# ─── architecture ────────────────────────────────────────────────────────────

class GapJunctionLayer(nn.Module):
    """Gap junction communication with resting potential (v2: same as v1)."""
    def __init__(self, d_model, n_channels):
        super().__init__()
        assert d_model % n_channels == 0
        self.n_ch = n_channels
        self.d_head = d_model // n_channels
        self.q = nn.Linear(d_model, d_model, bias=False)
        self.k = nn.Linear(d_model, d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.norm = nn.LayerNorm(d_model)
        self.scale = self.d_head ** -0.5
        self.P_rest = nn.Parameter(torch.zeros(1, 1, d_model))

    def forward(self, potential):
        B, T, D = potential.shape
        P_shift = potential - self.P_rest
        q = self.q(potential).view(B, T, self.n_ch, self.d_head).transpose(1, 2)
        k = self.k(potential).view(B, T, self.n_ch, self.d_head).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        mask = torch.triu(torch.ones(T, T, device=potential.device, dtype=torch.bool), diagonal=1)
        attn = attn.masked_fill(mask[None, None], float('-inf'))
        G = torch.softmax(attn, dim=-1)
        G_avg = G.mean(dim=1)
        net_current = G_avg @ P_shift - P_shift * G_avg.sum(-1, keepdim=True)
        return potential + self.norm(self.out(net_current))

    @torch.no_grad()
    def rest_potential_norm(self):
        return self.P_rest.norm().item()


class MetabolicBlock(nn.Module):
    def __init__(self, d_model, ffn_mult=4):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_model * ffn_mult)
        self.fc2 = nn.Linear(d_model * ffn_mult, d_model)

    def forward(self, x):
        return x + self.fc2(F.gelu(self.fc1(self.norm(x))))


class DevelopmentalStage(nn.Module):
    def __init__(self, d_model, n_channels):
        super().__init__()
        self.gap = GapJunctionLayer(d_model, n_channels)
        self.meta = MetabolicBlock(d_model)

    def forward(self, potential):
        return self.meta(self.gap(potential))


class BioelectricLMv2(nn.Module):
    """
    v2: K=16 stages, d=768. Stage betas are the Turing measurement target.
    The Turing pattern hypothesis: betas will spontaneously organize into
    activator (positive) and inhibitor (negative) groups with a characteristic
    spatial wavelength across the stage index axis.
    """
    def __init__(self, vocab_size, d_model, K, n_channels, max_seq):
        super().__init__()
        self.d_model = d_model
        self.K = K
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_seq, d_model)
        self.stages = nn.ModuleList([DevelopmentalStage(d_model, n_channels) for _ in range(K)])
        # K-1 stage coupling betas: beta_k gates stage k-1 output into stage k
        self.stage_betas = nn.Parameter(torch.full((K - 1,), 0.01))
        self.norm_final = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.embed.weight
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, tokens):
        B, T = tokens.shape
        pos = torch.arange(T, device=tokens.device)
        potential = self.embed(tokens) + self.pos_embed(pos)
        stage_outputs = []
        for i, stage in enumerate(self.stages):
            new_potential = stage(potential)
            if i > 0:
                new_potential = new_potential + self.stage_betas[i - 1] * stage_outputs[-1]
            stage_outputs.append(potential)
            potential = new_potential
        return self.head(self.norm_final(potential))

    @torch.no_grad()
    def analyze_turing_pattern(self, tokens):
        """Measure Turing pattern metrics in the stage coupling betas."""
        B, T = tokens.shape
        pos = torch.arange(T, device=tokens.device)
        P0 = self.embed(tokens) + self.pos_embed(pos)
        P = P0.clone()
        stage_outputs = []
        deltas = []
        for i, stage in enumerate(self.stages):
            P_new = stage(P)
            if i > 0:
                P_new = P_new + self.stage_betas[i - 1] * stage_outputs[-1]
            deltas.append((P_new - P).norm(dim=-1).mean().item())
            stage_outputs.append(P)
            P = P_new

        betas = self.stage_betas.tolist()
        signs = [1 if b > 0 else -1 for b in betas]

        # spatial wavelength: count sign changes / (K-1) gives spatial frequency
        sign_changes = sum(1 for i in range(len(signs) - 1) if signs[i] != signs[i+1])
        spatial_freq = sign_changes / max(len(signs) - 1, 1)
        wavelength = 1.0 / max(spatial_freq, 1e-6)

        # activator group: positive betas (index range where most are positive)
        pos_betas = [b for b in betas if b > 0]
        neg_betas = [b for b in betas if b < 0]
        activator_strength = sum(pos_betas) / max(len(pos_betas), 1) if pos_betas else 0.0
        inhibitor_strength = abs(sum(neg_betas) / max(len(neg_betas), 1)) if neg_betas else 0.0

        rest_norms = [s.gap.rest_potential_norm() for s in self.stages]
        rest_divergence = max(rest_norms) - min(rest_norms)  # differentiation across stages

        total_disp = (P - P0).norm(dim=-1).mean().item()
        equip = 1.0 - P.std().item() / (P0.std().item() + 1e-8)

        return {
            "betas": betas,
            "signs": signs,
            "sign_changes": sign_changes,
            "spatial_freq": spatial_freq,
            "wavelength_stages": wavelength,
            "n_activator": len(pos_betas),
            "n_inhibitor": len(neg_betas),
            "activator_strength": activator_strength,
            "inhibitor_strength": inhibitor_strength,
            "ai_ratio": inhibitor_strength / max(activator_strength, 1e-6),
            "rest_divergence": rest_divergence,
            "stage_deltas": deltas,
            "total_displacement": total_disp,
            "equipotential": equip,
        }


# ─── data ────────────────────────────────────────────────────────────────────

class TokenDataset(Dataset):
    def __init__(self, tokens, seq_len):
        self.tokens = tokens
        self.seq_len = seq_len

    def __len__(self):
        return max(0, len(self.tokens) - self.seq_len)

    def __getitem__(self, i):
        x = self.tokens[i:i + self.seq_len]
        y = self.tokens[i + 1:i + self.seq_len + 1]
        return x, y


def load_wt2(data_dir, seq_len, batch_size):
    train_pt = os.path.join(data_dir, 'wt2_train.pt')
    val_pt = os.path.join(data_dir, 'wt2_val.pt')
    if os.path.exists(train_pt) and os.path.exists(val_pt):
        train_tok = torch.load(train_pt, weights_only=True)
        val_tok = torch.load(val_pt, weights_only=True)
        print(f"[data] loaded wt2: {len(train_tok):,} train / {len(val_tok):,} val tokens")
    else:
        import tiktoken
        enc = tiktoken.get_encoding("gpt2")
        from datasets import load_dataset
        ds = load_dataset("wikitext", "wikitext-2-raw-v1")
        train_tok = torch.tensor(enc.encode("\n".join(ds["train"]["text"])), dtype=torch.long)
        val_tok = torch.tensor(enc.encode("\n".join(ds["validation"]["text"])), dtype=torch.long)
        torch.save(train_tok, train_pt)
        torch.save(val_tok, val_pt)
    return (DataLoader(TokenDataset(train_tok, seq_len), batch_size=batch_size,
                       shuffle=True, drop_last=True, num_workers=2),
            DataLoader(TokenDataset(val_tok, seq_len), batch_size=batch_size,
                       shuffle=False, drop_last=True, num_workers=2))


def evaluate(model, val_loader, device, max_batches=300):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for i, (x, y) in enumerate(val_loader):
            if i >= max_batches:
                break
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(model(x).view(-1, model.head.out_features), y.view(-1))
            total += loss.item() * x.size(0)
            n += x.size(0)
    model.train()
    return total / n


# ─── training ────────────────────────────────────────────────────────────────

def train(args):
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    out_dir = os.path.join(args.out_dir, args.run)
    os.makedirs(out_dir, exist_ok=True)
    log_path = os.path.join(out_dir, "train.log")

    def log(msg):
        ts = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with open(log_path, "a") as f:
            f.write(line + "\n")

    train_loader, val_loader = load_wt2(args.data_dir, args.seq_len, args.batch)

    model = BioelectricLMv2(
        vocab_size=50257,
        d_model=args.d_model,
        K=args.K,
        n_channels=args.n_channels,
        max_seq=args.seq_len,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n{'='*72}")
    print(f"BioelectricLM v2 | d={args.d_model} K={args.K} n_ch={args.n_channels} seq={args.seq_len}")
    print(f"Turing Pattern Scale-Up | DuoNeural Lab / Archon | Dec 02 2026")
    print(f"{'='*72}\n")
    print(f"  params: {n_params:,} ({n_params/1e6:.1f}M)")
    print(f"  stages: {args.K} developmental stages (coupled)")
    print(f"  betas to analyze: {args.K - 1} stage couplings")
    print(f"  CUDA: {torch.cuda.get_device_name(device)}")
    print(f"  VRAM: {torch.cuda.get_device_properties(device).total_memory // 1024**3}GB\n")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)

    def cosine_lr(step):
        if step < args.warmup:
            return step / max(1, args.warmup)
        progress = (step - args.warmup) / max(1, args.steps - args.warmup)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_lr)
    log(f"BIOLM V2 START | run={args.run} | params={n_params:,} | d={args.d_model} K={args.K} seed={args.seed}")

    torch.manual_seed(args.seed)
    best_val_ppl = float('inf')
    best_ckpt = os.path.join(out_dir, "biolm_v2_best.pt")
    step = 0
    loader_iter = iter(train_loader)

    while step < args.steps:
        try:
            x, y = next(loader_iter)
        except StopIteration:
            loader_iter = iter(train_loader)
            x, y = next(loader_iter)

        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        step += 1

        if step % 100 == 0:
            ppl = math.exp(min(loss.item(), 20))
            lr_now = opt.param_groups[0]['lr']
            log(f"step={step}/{args.steps} loss={loss.item():.4f} ppl={ppl:.1f} lr={lr_now:.2e}")

        if step % args.eval_every == 0 or step == args.steps:
            val_loss = evaluate(model, val_loader, device)
            val_ppl = math.exp(val_loss)
            with torch.no_grad():
                obs = model.analyze_turing_pattern(x[:1])

            betas_str = "[" + ", ".join(f"{b:.3f}" for b in obs["betas"]) + "]"
            signs_str = "".join("+" if s > 0 else "-" for s in obs["signs"])
            log(f"[EVAL] step={step} val_ppl={val_ppl:.2f} val_loss={val_loss:.4f}")
            log(f"[TURING] sign_changes={obs['sign_changes']} wavelength={obs['wavelength_stages']:.1f} "
                f"n_act={obs['n_activator']} n_inh={obs['n_inhibitor']} "
                f"act_str={obs['activator_strength']:.3f} inh_str={obs['inhibitor_strength']:.3f} "
                f"AI_ratio={obs['ai_ratio']:.3f} rest_div={obs['rest_divergence']:.3f}")
            log(f"[SIGNS] {signs_str}")
            log(f"[BETAS] {betas_str}")

            if val_ppl < best_val_ppl:
                best_val_ppl = val_ppl
                torch.save({"step": step, "model": model.state_dict(),
                            "val_ppl": val_ppl, "obs": obs}, best_ckpt)
                log(f"[BEST] new best val_ppl={val_ppl:.2f}")

    log(f"BIOLM V2 COMPLETE | run={args.run} | best_ppl={best_val_ppl:.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="biolm_v2_K16_d768")
    p.add_argument("--steps", type=int, default=100000)
    p.add_argument("--d-model", type=int, default=768)
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--n-channels", type=int, default=12)
    p.add_argument("--seq-len", type=int, default=512)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--data-dir", default="/workspace")
    p.add_argument("--out-dir", default="/workspace/biolm_runs")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    train(args)
