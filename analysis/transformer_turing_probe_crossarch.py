#!/usr/bin/env python3
"""
transformer_turing_probe.py — Archon, Dec 4 2026

Hypothesis: FFN neurons in pre-trained transformers spontaneously organize
into Turing-like activator-inhibitor patterns, analogous to BioLM's K-channel
coupling structure discovered Dec 2026 (DuoNeural).

BioLM finding: K channels → spontaneous bipolar split into n_act activators
(positive β) and n_inh inhibitors (negative β), with λ=K-2 law:
  n_act + n_inh = K-1, dominant wavelength = K-2.

Hypothesis tested here: transformer FFN layers, with d_ffn implicit neurons
competing through gradient descent, should exhibit the same bipolar clustering.

If K-2 generalizes to d_ffn:
  Dominant wavelength ≈ d_ffn - 2  (trivially ≈ d_ffn, so we test STRUCTURE not wavelength)

Practical test: Does the sorted mean-activation spectrum show:
  1. Smooth monotonic ordering (BETAS analog)?
  2. Bipolar clustering (top vs bottom half: positive within-cluster,
     negative cross-cluster correlation)?
  3. If yes → Turing-like morphogenetic self-organization confirmed in FFN.

Usage:
  python3 transformer_turing_probe.py --model gpt2 --gpu 0 --n_seqs 500
  python3 transformer_turing_probe.py --model gpt2-medium --gpu 0 --n_seqs 500
"""

import argparse
import json
import os
import sys
import time
import numpy as np
import torch

def parse_args():
    p = argparse.ArgumentParser(description='Transformer FFN Turing Pattern Probe')
    p.add_argument('--model', default='gpt2',
                   help='HuggingFace model name (CausalLM or base transformer)')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--n_seqs', type=int, default=500,
                   help='number of text sequences to analyze')
    p.add_argument('--seq_len', type=int, default=128,
                   help='max tokens per sequence')
    p.add_argument('--layers', type=int, nargs='+', default=None,
                   help='layer indices to analyze (default: all)')
    p.add_argument('--corr_sample', type=int, default=512,
                   help='max neurons for correlation matrix (efficiency)')
    p.add_argument('--n_perm', type=int, default=1000,
                   help='number of random 50/50 split permutations for null baseline')
    p.add_argument('--out', type=str, default=None,
                   help='output JSON path')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--fp16', action='store_true', help='Load model in fp16 for large models')
    p.add_argument('--random-weights', action='store_true',
                   help='Initialize model with random weights from config (negative control)')
    p.add_argument('--hook-target', choices=['ffn', 'attn'], default='ffn',
                   help='Hook FFN down-projection (default) or attention output projection (wrong-layer control)')
    return p.parse_args()


def _find_blocks_and_proj(model):
    """
    Detect model family and return (blocks, proj_getter).
    proj_getter(block) returns the module whose input[0] is the FFN intermediate activation.
    Supports: GPT-2, GPT-Neo, OPT, LLaMA/Mistral/Gemma, BLOOM, Falcon, RWKV, RecurrentGemma, LFM2.

    AutoModel.from_pretrained() loads the BASE model class (LlamaModel, BloomModel, etc.)
    not the CausalLM wrapper. Each family needs both paths: base class AND ForCausalLM wrapper.
    """
    # GPT-Neo bare / BloomModel / GPT-J (AutoModel loads base class with direct .h)
    if hasattr(model, 'h') and not hasattr(model, 'transformer'):
        h0 = model.h[0]
        if hasattr(h0.mlp, 'dense_4h_to_h'):
            return model.h, lambda b: b.mlp.dense_4h_to_h  # BLOOM / Falcon
        if hasattr(h0.mlp, 'fc_out'):
            return model.h, lambda b: b.mlp.fc_out          # GPT-J (fc_in→act→fc_out)
        return model.h, lambda b: b.mlp.c_proj              # GPT-Neo
    # GPT-2 / GPT-J / BLOOM-CausalLM / Falcon via transformer.h
    if hasattr(model, 'transformer') and hasattr(model.transformer, 'h'):
        blocks = model.transformer.h
        h0 = blocks[0]
        if hasattr(h0.mlp, 'fc_out'):
            return blocks, lambda b: b.mlp.fc_out        # GPT-J (parallel MLP, fc_in→act→fc_out)
        if hasattr(h0.mlp, 'c_proj'):
            return blocks, lambda b: b.mlp.c_proj        # GPT-2
        if hasattr(h0.mlp, 'dense_4h_to_h'):
            return blocks, lambda b: b.mlp.dense_4h_to_h  # BLOOM / Falcon
        return blocks, lambda b: b.mlp.c_proj             # fallback GPT-2 style
    # OPT: .decoder.layers, proj = block.fc2 (input is ReLU(fc1(x)))
    if hasattr(model, 'decoder') and hasattr(model.decoder, 'layers'):
        return model.decoder.layers, lambda b: b.fc2
    # LFM2 (LiquidAI): all layers have .feed_forward.w2 (SwiGLU: w1=gate, w3=up, w2=down)
    # Both conv blocks and attn blocks carry an Lfm2MLP (feed_forward)
    if (hasattr(model, 'layers')
            and not hasattr(model, 'h')
            and not hasattr(model, 'decoder')
            and not hasattr(model, 'transformer')
            and hasattr(model.layers[0], 'feed_forward')
            and hasattr(model.layers[0].feed_forward, 'w2')):
        return model.layers, lambda b: b.feed_forward.w2
    # RecurrentGemma (Griffin): AutoModel returns RecurrentGemmaModel directly
    # Uses .layers[i].mlp_block.down_proj (NOT .mlp)
    if (hasattr(model, 'layers')
            and not hasattr(model, 'h')
            and not hasattr(model, 'decoder')
            and not hasattr(model, 'transformer')
            and hasattr(model.layers[0], 'mlp_block')):
        return model.layers, lambda b: b.mlp_block.down_proj
    # LFM2 / LFM3: .layers[i].feed_forward.w2 (SwiGLU w1=gate, w3=up, w2=down)
    if (hasattr(model, 'layers')
            and not hasattr(model, 'h')
            and not hasattr(model, 'decoder')
            and not hasattr(model, 'transformer')
            and hasattr(model.layers[0], 'feed_forward')
            and hasattr(model.layers[0].feed_forward, 'w2')):
        return model.layers, lambda b: b.feed_forward.w2
    # LlamaModel / MistralModel / GemmaModel — AutoModel loads base class directly
    # Base class has .layers directly (not .model.layers)
    if (hasattr(model, 'layers')
            and not hasattr(model, 'h')
            and not hasattr(model, 'decoder')
            and not hasattr(model, 'transformer')
            and hasattr(model.layers[0], 'mlp')):
        layers = model.layers
        if hasattr(layers[0].mlp, 'down_proj'):
            return layers, lambda b: b.mlp.down_proj      # LLaMA / Mistral / Gemma / Qwen SwiGLU
        if hasattr(layers[0].mlp, 'dense_4h_to_h'):
            return layers, lambda b: b.mlp.dense_4h_to_h  # Pythia / GPT-NeoX
        if hasattr(layers[0].mlp, 'fc2'):
            return layers, lambda b: b.mlp.fc2            # Phi-2 (fc1→gelu→fc2)
        return layers, lambda b: b.mlp.down_proj           # fallback
    # LlamaForCausalLM / MistralForCausalLM / GemmaForCausalLM / PhiForCausalLM wrapper
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        layers = model.model.layers
        if hasattr(layers[0], 'mlp_block') and hasattr(layers[0].mlp_block, 'down_proj'):
            return layers, lambda b: b.mlp_block.down_proj  # RecurrentGemma ForCausalLM
        if hasattr(layers[0], 'feed_forward') and hasattr(layers[0].feed_forward, 'w2'):
            return layers, lambda b: b.feed_forward.w2      # LFM2 ForCausalLM wrapper
        if hasattr(layers[0], 'mlp') and hasattr(layers[0].mlp, 'down_proj'):
            return layers, lambda b: b.mlp.down_proj
        if hasattr(layers[0], 'mlp') and hasattr(layers[0].mlp, 'fc2'):
            return layers, lambda b: b.mlp.fc2            # Phi-2 wrapper path
        if hasattr(layers[0], 'mlp') and hasattr(layers[0].mlp, 'c_proj'):
            return layers, lambda b: b.mlp.c_proj
        if hasattr(layers[0], 'mlp'):
            return layers, lambda b: b.mlp.down_proj       # fallback
    # RWKV (HF-native): .blocks[i].feed_forward.value is the channel-mixing down proj
    # Channel mixing: receptance-gated relu(key(x))^2 → value(x) — analogous to FFN
    if hasattr(model, 'blocks') and hasattr(model.blocks[0], 'feed_forward'):
        return model.blocks, lambda b: b.feed_forward.value
    # RWKV custom (BlinkDL trust_remote_code): .blocks[i].ffn.value
    if hasattr(model, 'blocks') and hasattr(model.blocks[0], 'ffn') and hasattr(model.blocks[0].ffn, 'value'):
        return model.blocks, lambda b: b.ffn.value
    raise AttributeError(
        f"Cannot find FFN blocks in {type(model).__name__}. "
        "Add support in _find_blocks_and_proj()."
    )


def _find_attn_blocks_and_proj(model):
    """Wrong-layer control: hook attention output projection input instead of FFN."""
    if hasattr(model, 'transformer') and hasattr(model.transformer, 'h'):
        blocks = model.transformer.h
        h0 = blocks[0]
        if hasattr(h0, 'attn') and hasattr(h0.attn, 'c_proj'):
            return blocks, lambda b: b.attn.c_proj
        if hasattr(h0, 'self_attention') and hasattr(h0.self_attention, 'dense'):
            return blocks, lambda b: b.self_attention.dense
    if hasattr(model, 'h') and not hasattr(model, 'transformer'):
        h0 = model.h[0]
        if hasattr(h0, 'attn') and hasattr(h0.attn, 'c_proj'):
            return model.h, lambda b: b.attn.c_proj
        if hasattr(h0, 'self_attention') and hasattr(h0.self_attention, 'dense'):
            return model.h, lambda b: b.self_attention.dense
    if hasattr(model, 'decoder') and hasattr(model.decoder, 'layers'):
        return model.decoder.layers, lambda b: b.self_attn.out_proj
    if hasattr(model, 'layers') and hasattr(model.layers[0], 'self_attn'):
        return model.layers, lambda b: b.self_attn.o_proj
    if hasattr(model, 'model') and hasattr(model.model, 'layers'):
        return model.model.layers, lambda b: b.self_attn.o_proj
    raise AttributeError(f"Cannot find attention blocks in {type(model).__name__}.")


def register_ffn_hooks(model, hook_target='ffn'):
    """
    Hook into FFN intermediate activations (pre-down-projection), or attention
    output projection input when hook_target='attn' (wrong-layer control).
    Returns (handles_list, activations_dict).
    activations[layer_idx] = list of arrays (batch, seq_len, d_ffn)
    Supports GPT-2, GPT-Neo, OPT, LLaMA, BLOOM.
    """
    activations = {}
    handles = []

    if hook_target == 'attn':
        blocks, proj_getter = _find_attn_blocks_and_proj(model)
    else:
        blocks, proj_getter = _find_blocks_and_proj(model)
    for i, block in enumerate(blocks):
        activations[i] = []

        def make_hook(idx):
            def hook(module, inp, out):
                # inp[0]: (batch, seq_len, d_ffn) — activation feeding the down-projection
                activations[idx].append(inp[0].detach().cpu().float().numpy())
            return hook

        h = proj_getter(block).register_forward_hook(make_hook(i))
        handles.append(h)

    return handles, activations


def smooth_monotonicity(arr):
    """
    Measure how smooth a descending-sorted array is.
    1.0 = perfectly monotonic, <1.0 = oscillations present.
    """
    diffs = np.diff(arr)
    return float(np.sum(diffs <= 0) / max(len(diffs), 1))


def compute_bipolar_null(corr, n_h, n_perm, rng):
    """Compute random-split permutation null distribution for bipolar_score."""
    n = corr.shape[0]
    n_b = n - n_h
    if n_perm <= 0 or n_h <= 1 or n_b <= 1:
        return None
    c_off = corr.copy()
    np.fill_diagonal(c_off, 0.0)
    masks = np.zeros((n_perm, n), dtype=np.float64)
    for i in range(n_perm):
        masks[i, rng.choice(n, size=n_h, replace=False)] = 1.0
    inv_masks = 1.0 - masks
    wt_sums = np.einsum('pi,ij,pj->p', masks, c_off, masks)
    wb_sums = np.einsum('pi,ij,pj->p', inv_masks, c_off, inv_masks)
    cross_sums = np.einsum('pi,ij,pj->p', masks, c_off, inv_masks)
    wt_means = wt_sums / (n_h * (n_h - 1))
    wb_means = wb_sums / (n_b * (n_b - 1))
    cross_means = cross_sums / (n_h * n_b)
    return 0.5 * (wt_means + wb_means) - cross_means


def analyze_layer(act_matrix, layer_idx, d_ffn, corr_sample, rng, n_perm=1000):
    """
    act_matrix: (n_tokens, d_ffn)
    Returns analysis dict with Turing structure metrics.
    """
    n_tok = act_matrix.shape[0]

    # --- Per-neuron statistics ---
    mean_act = act_matrix.mean(axis=0)  # (d_ffn,)
    std_act  = act_matrix.std(axis=0)

    # Sort descending by mean activation (BETAS ordering analog)
    sort_idx = np.argsort(mean_act)[::-1]
    sorted_spectrum = mean_act[sort_idx]

    mono = smooth_monotonicity(sorted_spectrum)

    # --- Bipolar split at median ---
    median_act = float(np.median(mean_act))
    n_high = int(np.sum(mean_act > median_act))  # activator analog
    n_low  = int(np.sum(mean_act <= median_act)) # inhibitor analog

    # Also at zero threshold (absolute sign)
    n_pos = int(np.sum(mean_act > 0))
    n_neg = int(np.sum(mean_act <= 0))

    # --- Correlation analysis on a neuron sample ---
    # Pass 1: global dead-neuron filter (zero std across full dataset)
    # Catches fully dead ReLU neurons. GELU models have none — no-op.
    live_mask = std_act > 1e-8
    n_dead = int(np.sum(~live_mask))
    live_idx = np.where(live_mask)[0]
    live_sorted = live_idx[np.argsort(mean_act[live_idx])[::-1]]

    n_half = min(corr_sample // 2, len(live_sorted) // 2)
    top_idx = live_sorted[:n_half]
    bot_idx = live_sorted[-n_half:]
    samp_idx = np.concatenate([top_idx, bot_idx])
    samp = act_matrix[:, samp_idx]  # (n_tok, 2*n_half)

    # Token subsample
    if n_tok > 4000:
        tok_samp = rng.choice(n_tok, 4000, replace=False)
        samp = samp[tok_samp]

    # Pass 2: post-subsample dead-neuron filter.
    # Sparse ReLU neurons (fire <1% of tokens) can have std≈0 in a 4k-token sample.
    # Removes them and reports updated n_dead; transparent for GELU models.
    samp_std = samp.std(axis=0)
    subsamp_alive = samp_std > 1e-8
    n_dead += int(np.sum(~subsamp_alive))
    samp = samp[:, subsamp_alive]
    # Rebuild balanced top/bottom split from surviving neurons
    n_surv = samp.shape[1]
    n_h = n_surv // 2
    # Truncate to exactly 2*n_h so corr matrix is symmetric and masks align
    samp = samp[:, :2 * n_h]
    n_b = n_h  # symmetric: n_b = n_h

    corr = np.corrcoef(samp.T)  # (2*n_h, 2*n_h)

    # Within-cluster correlations (off-diagonal)
    wt = corr[:n_h, :n_h]
    wb = corr[n_h:, n_h:]
    cross = corr[:n_h, n_h:]

    diag_mask_t = ~np.eye(n_h, dtype=bool)
    diag_mask_b = ~np.eye(n_b, dtype=bool)

    avg_within = float((wt[diag_mask_t].mean() + wb[diag_mask_b].mean()) / 2)
    avg_cross  = float(cross.mean())

    # bipolar_score > 0 → within-cluster more correlated than cross
    # This is the Turing activator-inhibitor signature
    bipolar_score = avg_within - avg_cross

    # Fraction of cross-correlations that are negative
    neg_cross_frac = float(np.sum(cross < 0) / cross.size)

    # 1000-split random permutation null baseline
    null_scores = compute_bipolar_null(corr, n_h, n_perm, rng)
    null_stats = {}
    if null_scores is not None:
        null_mean = float(null_scores.mean())
        null_std = float(null_scores.std(ddof=1))
        null_p975 = float(np.percentile(null_scores, 97.5))
        null_z = float((bipolar_score - null_mean) / max(null_std, 1e-12))
        null_pval = float((np.sum(null_scores >= bipolar_score) + 1) / (n_perm + 1))
        null_stats = {
            'n_perm': int(n_perm),
            'null_mean': null_mean,
            'null_std': null_std,
            'null_p975': null_p975,
            'null_zscore': null_z,
            'null_pval': null_pval,
            'turing_confirmed': bool(bipolar_score > null_p975 and null_z > 2.0),
        }

    return {
        'layer': layer_idx,
        'd_ffn': d_ffn,
        'n_tokens': n_tok,
        'n_dead_neurons': n_dead,
        'n_live_neurons': int(d_ffn) - n_dead,
        # Spectrum smoothness
        'monotonicity': mono,
        'spectrum_top5': sorted_spectrum[:5].tolist(),
        'spectrum_bot5': sorted_spectrum[-5:].tolist(),
        'spectrum_range': float(sorted_spectrum[0] - sorted_spectrum[-1]),
        # Bipolar split
        'n_high': n_high,
        'n_low': n_low,
        'n_pos_mean': n_pos,
        'n_neg_mean': n_neg,
        'ai_ratio': float(n_high / max(n_low, 1)),
        # Correlation structure — the core Turing test
        'avg_within_corr': avg_within,
        'avg_cross_corr': avg_cross,
        'bipolar_score': float(bipolar_score),
        'neg_cross_frac': neg_cross_frac,
        **null_stats,
        # K-2 reference
        'biolm_k2_pred': d_ffn - 2,
    }


def main():
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f'[PROBE] Device: {device}')
    print(f'[PROBE] Model: {args.model}')

    from transformers import AutoConfig, AutoModel, AutoTokenizer
    # Falcon in legacy trust_remote_code mode has a parallel-block architecture where
    # only L0's hooks capture live activations (MLP shares residual stream oddly).
    # The native HF port (no trust_remote_code) has standard block layout and works.
    _is_falcon = 'falcon' in args.model.lower()
    _trc = not _is_falcon  # skip trust_remote_code for Falcon to use native port
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=_trc)
    tokenizer.pad_token = tokenizer.eos_token
    import torch as _torch
    _dtype = _torch.float16 if args.fp16 else _torch.float32
    if args.random_weights:
        print('[PROBE] Initializing RANDOM WEIGHTS from config (untrained control)')
        cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=_trc)
        model = AutoModel.from_config(cfg, trust_remote_code=_trc).to(dtype=_dtype).eval().to(device)
    else:
        model = AutoModel.from_pretrained(args.model, trust_remote_code=_trc, torch_dtype=_dtype).eval().to(device)

    # Fallback patch for any remaining custom model missing get_head_mask.
    if not hasattr(model, 'get_head_mask'):
        model.get_head_mask = lambda head_mask, num_layers, **kw: [None] * num_layers

    # Handle config attribute naming across architectures:
    # GPT-2: n_layer, n_embd, n_inner
    # GPT-Neo: num_layers, hidden_size, intermediate_size
    # Fallback chain covers both + standard HF names
    n_layers = (getattr(model.config, 'n_layer', None) or
                getattr(model.config, 'num_layers', None) or
                getattr(model.config, 'num_hidden_layers', None))
    d_model  = (getattr(model.config, 'n_embd', None) or
                getattr(model.config, 'hidden_size', None))
    d_ffn    = (getattr(model.config, 'n_inner', None) or
                getattr(model.config, 'intermediate_size', None) or
                4 * d_model)

    print(f'[PROBE] n_layers={n_layers}, d_model={d_model}, d_ffn={d_ffn}')
    print(f'[PROBE] K-2 prediction (if law generalizes): wavelength = {d_ffn - 2}')

    # Load data — try multiple dataset paths, fall back to synthetic
    print('[PROBE] Loading text data...')
    texts = None
    for ds_name in ['Salesforce/wikitext', 'wikitext']:
        try:
            from datasets import load_dataset
            ds = load_dataset(ds_name, 'wikitext-103-raw-v1', split='test',
                              trust_remote_code=True)
            texts = [ex['text'] for ex in ds if len(ex['text'].strip()) > 80]
            print(f'[PROBE] Loaded {len(texts)} sequences from {ds_name}')
            break
        except Exception as e:
            print(f'[PROBE] {ds_name} failed: {e}')

    if texts is None:
        # Fallback: generate pseudo-random token sequences from vocab
        # Still valid for correlation analysis — diverse token contexts
        print('[PROBE] Using synthetic random-token sequences (vocabulary sampling)')
        rng_tok = np.random.default_rng(args.seed + 999)
        vocab_size = tokenizer.vocab_size
        texts = []
        for _ in range(args.n_seqs * 2):
            ids = rng_tok.integers(0, vocab_size, size=args.seq_len).tolist()
            texts.append(tokenizer.decode(ids))
        print(f'[PROBE] Generated {len(texts)} synthetic sequences')

    print(f'[PROBE] {len(texts)} candidate sequences available')

    # Register hooks
    handles, activations = register_ffn_hooks(model, hook_target=args.hook_target)
    target_layers = args.layers or list(range(n_layers))

    # Forward passes
    print(f'[PROBE] Running {args.n_seqs} forward passes...')
    t0 = time.time()
    n_done = 0
    idx = 0

    # Some custom models (e.g. Falcon-RW) reject attention_mask via get_head_mask.
    # On first failure, switch to input_ids-only mode for the remainder.
    _ids_only = False

    with torch.no_grad():
        while n_done < args.n_seqs and idx < len(texts):
            text = texts[idx]; idx += 1
            tok = tokenizer(
                text, return_tensors='pt',
                max_length=args.seq_len, truncation=True
            )
            if tok['input_ids'].shape[1] < 24:
                continue
            try:
                if _ids_only:
                    model(input_ids=tok['input_ids'].to(device))
                else:
                    model(**{k: v.to(device) for k, v in tok.items()})
                n_done += 1
            except Exception as e:
                if not _ids_only and 'get_head_mask' in str(e):
                    print(f'[PROBE] get_head_mask error — switching to input_ids-only mode')
                    _ids_only = True
                    try:
                        model(input_ids=tok['input_ids'].to(device))
                        n_done += 1
                    except Exception as e2:
                        print(f'[WARN] seq {idx}: {e2}')
                else:
                    print(f'[WARN] seq {idx}: {e}')
                continue
            if n_done % 100 == 0:
                print(f'[PROBE] {n_done}/{args.n_seqs} ({time.time()-t0:.1f}s)')

    for h in handles:
        h.remove()

    print(f'[PROBE] Forward passes done: {n_done} seqs. Analyzing...')

    # Analyze each layer
    layer_results = []
    for li in target_layers:
        if li not in activations or not activations[li]:
            continue
        # shape-agnostic: handles (1,seq,d_ffn), (seq,d_ffn), or (batch*seq,d_ffn)
        act_mat = np.concatenate([a.reshape(-1, a.shape[-1]) for a in activations[li]], axis=0)
        print(f'[L{li:02d}] shape={act_mat.shape}')
        res = analyze_layer(act_mat, li, d_ffn, args.corr_sample, rng, n_perm=args.n_perm)
        layer_results.append(res)
        # Key metrics inline
        null_str = f' | z={res["null_zscore"]:+.2f} p={res["null_pval"]:.4f}' if 'null_zscore' in res else ''
        dead_str = f' | dead={res["n_dead_neurons"]}' if res["n_dead_neurons"] > 0 else ''
        print(f'  mono={res["monotonicity"]:.4f} | '
              f'bipolar={res["bipolar_score"]:+.4f}{null_str} | '
              f'within={res["avg_within_corr"]:+.4f} cross={res["avg_cross_corr"]:+.4f} | '
              f'neg_cross={res["neg_cross_frac"]:.3f}{dead_str} | '
              f'n_high={res["n_high"]} n_low={res["n_low"]}')
        del act_mat
        activations[li] = []

    # Summary
    bipolar_scores = [r['bipolar_score'] for r in layer_results]
    mono_scores    = [r['monotonicity']  for r in layer_results]
    neg_cross      = [r['neg_cross_frac'] for r in layer_results]

    # Use nanmean/nanmax for robustness: NaN layers (structural dead neurons, e.g. 2.7B L00/L02)
    # do not block confirmation. Detection uses majority-positive + nanmean > 0:
    # this handles both GELU (high bipolar) and ReLU (lower bipolar, more dead neurons).
    bp_arr = np.array(bipolar_scores, dtype=float)
    mean_bp  = float(np.nanmean(bp_arr))
    max_bp   = float(np.nanmax(bp_arr))
    min_bp   = float(np.nanmin(bp_arr))
    n_valid  = int(np.sum(~np.isnan(bp_arr)))
    n_pos    = int(np.sum(bp_arr[~np.isnan(bp_arr)] > 0))
    # Confirmed by null stats (z>2, p<0.05) if available
    n_null_confirmed = sum(1 for r in layer_results if r.get('turing_confirmed', False))
    # Turing detected: majority of valid layers positive + mean > 0, OR majority null-confirmed
    turing_detected = bool(
        (n_pos > n_valid // 2 and mean_bp > 0) or
        (n_null_confirmed > n_valid // 2)
    )
    summary = {
        'mean_bipolar':     mean_bp,
        'max_bipolar':      max_bp,
        'min_bipolar':      min_bp,
        'layers_positive_bipolar': n_pos,
        'layers_valid':     n_valid,
        'layers_null_confirmed': n_null_confirmed,
        'mean_monotonicity': float(np.mean(mono_scores)),
        'mean_neg_cross':   float(np.mean(neg_cross)),
        'turing_detected':  turing_detected,
        'verdict': (
            'TURING STRUCTURE CONFIRMED: FFN neurons show bipolar activator-inhibitor clustering. '
            'K-2 law may generalize to transformer FFN layers.'
            if turing_detected else
            'TURING STRUCTURE NOT FOUND: FFN neuron correlations are uniform (no bipolar split).'
        )
    }

    print(f'\n[SUMMARY] {args.model}')
    print(f'  Mean bipolar score : {summary["mean_bipolar"]:+.4f}')
    print(f'  Max bipolar score  : {summary["max_bipolar"]:+.4f}')
    print(f'  Positive layers    : {summary["layers_positive_bipolar"]}/{summary["layers_valid"]} valid ({len(layer_results)} total)')
    print(f'  Mean monotonicity  : {summary["mean_monotonicity"]:.4f}')
    print(f'  Turing detected    : {summary["turing_detected"]}')
    print(f'  VERDICT: {summary["verdict"]}')

    out_path = args.out or f'/workspace/transformer_turing_{args.model.replace("-","_")}.json'
    full_result = {
        'experiment': 'transformer_turing_probe',
        'date': '2026-12-04',
        'author': 'Archon (DuoNeural Lab Dir)',
        'hypothesis': 'BioLM K-2 Turing law generalizes to transformer FFN activations',
        'model': args.model,
        'n_layers': n_layers,
        'd_model': d_model,
        'd_ffn': d_ffn,
        'n_seqs_analyzed': n_done,
        'seq_len': args.seq_len,
        'biolm_reference': 'K=64 → n_act=28, n_inh=35, ai_ratio=0.8, smooth BETAS spectrum',
        'summary': summary,
        'layers': layer_results,
    }

    os.makedirs(os.path.dirname(out_path) if os.path.dirname(out_path) else '.', exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(full_result, f, indent=2)

    print(f'\n[PROBE] Results → {out_path}')
    print(f'[PROBE] Total time: {time.time()-t0:.1f}s')


if __name__ == '__main__':
    main()
