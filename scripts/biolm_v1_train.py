"""
BioelectricLM v1 — Language model as morphogenetic process.
DuoNeural Lab / Archon | Dec 02 2026

v1 changes over v0:
  1. Resting potential P_rest: learnable per-channel equilibrium.
     Gap junction current now = G@(P-P_rest) - (P-P_rest)*rowsum(G)
     Biology: cells communicate deviations from resting potential, not absolute values.
  2. Stage coupling: each stage K sees output of stage K-1 as residual signal.
     beta_k (learnable, init 0.01) controls coupling strength.
     Biology: morphogenetic fields couple across developmental stages.
  3. d_model=384 default (vs 256 in v0) — more capacity.

Key equation (gap junction current as LM):
  P_shift = P - P_rest
  net_current_i = Σ_j G_ij*(P_shift_j - P_shift_i)
               = G@P_shift - P_shift*rowsum(G)
"""

import os, math, time, json, argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader


class GapJunctionLayer(nn.Module):
    """
    Gap junction communication with resting potential.
    Net current driven by DEVIATIONS from P_rest, not absolute potential.
    """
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
        # resting potential: learnable equilibrium the junction tends toward
        self.P_rest = nn.Parameter(torch.zeros(1, 1, d_model))

    def forward(self, potential):
        B, T, D = potential.shape
        P_shift = potential - self.P_rest          # deviation from equilibrium
        q = self.q(potential).view(B, T, self.n_ch, self.d_head).transpose(1, 2)
        k = self.k(potential).view(B, T, self.n_ch, self.d_head).transpose(1, 2)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        mask = torch.triu(torch.ones(T, T, device=potential.device, dtype=torch.bool), diagonal=1)
        attn = attn.masked_fill(mask[None, None], float('-inf'))
        G = torch.softmax(attn, dim=-1)
        G_avg = G.mean(dim=1)
        # current driven by deviation from resting potential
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

    @torch.no_grad()
    def potential_gradient_norm(self, potential):
        new_p = self.forward(potential)
        return (new_p - potential).norm(dim=-1).mean().item()


class BioelectricLM(nn.Module):
    """
    v1: adds resting potential (P_rest in each gap junction)
    and inter-stage coupling (beta_k * prev_stage_output).
    """
    def __init__(self, vocab_size, d_model, K, n_channels, max_seq):
        super().__init__()
        self.d_model = d_model
        self.K = K
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_seq, d_model)
        self.stages = nn.ModuleList(
            [DevelopmentalStage(d_model, n_channels) for _ in range(K)]
        )
        # stage coupling: beta_k scales contribution of stage k-1 output to stage k
        # init near zero so early training is stable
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

    def forward(self, tokens, return_stages=False):
        B, T = tokens.shape
        pos = torch.arange(T, device=tokens.device)
        potential = self.embed(tokens) + self.pos_embed(pos)
        stage_outputs = []
        for i, stage in enumerate(self.stages):
            new_potential = stage(potential)
            # inter-stage coupling: inject previous stage output
            if i > 0:
                new_potential = new_potential + self.stage_betas[i - 1] * stage_outputs[-1]
            stage_outputs.append(potential)   # save input (pre-update) for next stage
            potential = new_potential
        logits = self.head(self.norm_final(potential))
        if return_stages:
            return logits, stage_outputs
        return logits

    @torch.no_grad()
    def measure_morphogenetic_observables(self, tokens):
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
        rest_norms = [s.gap.rest_potential_norm() for s in self.stages]
        return {
            "stage_deltas": deltas,
            "total_displacement": (P - P0).norm(dim=-1).mean().item(),
            "equipotential_index": 1.0 - P.std().item() / (P0.std().item() + 1e-8),
            "rest_potential_norms": rest_norms,              # v1: track P_rest evolution
            "stage_coupling_betas": self.stage_betas.tolist(),  # v1: coupling learned values
        }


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
    train_ds = TokenDataset(train_tok, seq_len)
    val_ds = TokenDataset(val_tok, seq_len)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=True, num_workers=2)
    return train_loader, val_loader


def evaluate(model, val_loader, device, max_batches=500):
    # cap at 500 batches (~1M tokens) for fast eval without full 31k-batch pass
    model.eval()
    total_loss, n = 0.0, 0
    with torch.no_grad():
        for i, (x, y) in enumerate(val_loader):
            if i >= max_batches:
                break
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
            total_loss += loss.item() * x.size(0)
            n += x.size(0)
    model.train()
    return total_loss / n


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

    model = BioelectricLM(
        vocab_size=50257,  # GPT-2 tokenizer
        d_model=args.d_model,
        K=args.K,
        n_channels=args.n_channels,
        max_seq=args.seq_len,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n{'='*72}")
    print(f"BioelectricLM v1 | d={args.d_model} K={args.K} n_ch={args.n_channels}")
    print(f"Morphogenetic LM + resting potential + stage coupling")
    print(f"DuoNeural Lab / Archon | Dec 02 2026")
    print(f"{'='*72}\n")
    print(f"  params: {n_params:,}")
    print(f"  stages: {args.K} developmental stages (coupled)")
    print(f"  junction channels: {args.n_channels}")
    print(f"  resting potential: learnable P_rest per stage")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)

    def cosine_lr(step):
        if step < args.warmup:
            return step / max(1, args.warmup)
        progress = (step - args.warmup) / max(1, args.steps - args.warmup)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine_lr)

    log(f"BIOLM V1 TRAINING START | run={args.run} | params={n_params:,} | d={args.d_model} K={args.K} n_ch={args.n_channels}")

    best_val_ppl = float('inf')
    best_ckpt = os.path.join(out_dir, "biolm_best.pt")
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
        ppl = math.exp(min(loss.item(), 20))
        lr_now = opt.param_groups[0]['lr']
        eta_h = (args.steps - step) * (time.time() / max(step, 1)) / 3600 if step > 10 else 0

        if step % 100 == 0:
            eta_h = (args.steps - step) / max(step, 1) * (step * 0.055 / 60) / 60
            log(f"step={step}/{args.steps} loss={loss.item():.4f} ppl={ppl:.1f} lr={lr_now:.2e} ETA={eta_h:.2f}h")

        if step % args.eval_every == 0 or step == args.steps:
            val_loss = evaluate(model, val_loader, device)
            val_ppl = math.exp(val_loss)
            with torch.no_grad():
                sample_x = x[:1]
                obs = model.measure_morphogenetic_observables(sample_x)
            deltas_str = "[" + ", ".join(f"{d:.4f}" for d in obs["stage_deltas"]) + "]"
            rest_str = "[" + ", ".join(f"{r:.4f}" for r in obs["rest_potential_norms"][:4]) + "...]"
            beta_str = "[" + ", ".join(f"{b:.4f}" for b in obs["stage_coupling_betas"][:4]) + "...]"
            log(f"[EVAL] step={step} val_ppl={val_ppl:.2f} val_loss={val_loss:.4f} | "
                f"total_displacement={obs['total_displacement']:.4f} "
                f"equipotential={obs['equipotential_index']:.4f} "
                f"stage_deltas={deltas_str}")
            log(f"[V1OBS] P_rest_norms={rest_str} stage_betas={beta_str}")
            if val_ppl < best_val_ppl:
                best_val_ppl = val_ppl
                torch.save({"step": step, "model": model.state_dict(),
                            "val_ppl": val_ppl, "obs": obs}, best_ckpt)
                log(f"[BEST] new best val_ppl={val_ppl:.2f} → {best_ckpt}")

    final_val_loss = evaluate(model, val_loader, device)
    final_ppl = math.exp(final_val_loss)
    log(f"BIOLM V1 TRAINING COMPLETE | run={args.run} | best_ppl={best_val_ppl:.2f} | final_ppl={final_ppl:.2f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="biolm_v1_K8_d384")
    p.add_argument("--steps", type=int, default=200000)
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--K", type=int, default=8)
    p.add_argument("--n-channels", type=int, default=8)
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--warmup", type=int, default=2000)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--data-dir", default="/workspace/vanta_data")
    p.add_argument("--out-dir", default="/workspace/biolm_runs")
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()
    train(args)
