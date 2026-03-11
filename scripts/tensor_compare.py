#!/usr/bin/env python3
"""
tensor_compare.py — per-step logit comparison between static and CB decoders.

Runs both implementations on the same encoder outputs (identical input), dumps:
  out_dir/static_logits.npy  — (steps, n_slots, vocab)
  out_dir/static_tokens.npy  — (n_slots, 1+steps) including BOS
  out_dir/cb_logits.npy      — (steps, n_slots, vocab)
  out_dir/cb_tokens.npy      — (n_slots, steps) generated tokens only

Then prints a per-slot, per-step diff report.

Usage:
    python tensor_compare.py [--pdf PATH] [--pages 0 1 2] [--out /tmp/cmp]
"""

from __future__ import annotations
import argparse, sys, time
from pathlib import Path

import numpy as np
import torch
from transformers.modeling_outputs import BaseModelOutput
from transformers.generation.stopping_criteria import StoppingCriteriaList

from nougat_pdf    import NougatConverter as StaticConv, _RepetitionStop
from apazchive.nougat.cb import NougatConverter as CbConv


# ---------------------------------------------------------------------------
# Static decode — step-by-step logits via output_logits=True
# ---------------------------------------------------------------------------

def run_static(conv: StaticConv, enc_tensors: list[torch.Tensor]):
    """
    Returns:
        logits : np.ndarray (steps, n_slots, vocab_size)  float32
        tokens : np.ndarray (n_slots, 1+steps)            int32  (col 0 = BOS)
    """
    lhs = torch.cat(enc_tensors, dim=0).to(conv.device, torch.float16)
    enc_out = BaseModelOutput(last_hidden_state=lhs)
    stopping = StoppingCriteriaList([_RepetitionStop()])
    t0 = time.time()
    with torch.no_grad():
        out = conv.model.generate(
            encoder_outputs   = enc_out,
            min_length        = 1,
            max_new_tokens    = 3000,
            bad_words_ids     = [[conv.processor.tokenizer.unk_token_id]],
            stopping_criteria = stopping,
            return_dict_in_generate = True,
            output_logits           = True,
        )
    print(f"  static: {len(out.logits)} steps in {time.time()-t0:.1f}s")
    logits = np.stack([l.float().cpu().numpy() for l in out.logits])  # (S, B, V)
    tokens = out.sequences.cpu().numpy().astype(np.int32)             # (B, 1+S)
    del lhs, enc_out, out
    torch.cuda.empty_cache()
    return logits, tokens


# ---------------------------------------------------------------------------
# CB decode — manually mirroring _decode_continuous, with logit capture
# ---------------------------------------------------------------------------

def run_cb(conv: CbConv, enc_tensors: list[torch.Tensor]):
    """
    Returns:
        logits     : np.ndarray (steps, n_slots, vocab_size)  float32
        slot_toks  : list[list[int]]  generated tokens per slot (no BOS)
    """
    BOS      = conv.processor.tokenizer.bos_token_id
    EOS      = conv.processor.tokenizer.eos_token_id
    MAX_TOKS = 4096
    DEV      = conv.device

    n_init          = len(enc_tensors)
    slot_local_step = [0] * n_init
    slot_done       = [False] * n_init
    slot_toks       = [[] for _ in range(n_init)]

    enc_hs  = torch.cat([e.to(DEV, torch.float16) for e in enc_tensors], dim=0)
    dec_ids = torch.full((n_init, 1), BOS, dtype=torch.long, device=DEV)

    _mbart     = conv.model.decoder.model.decoder
    pos_weight = _mbart.embed_positions.weight
    pos_offset = _mbart.embed_positions.offset
    max_pos    = pos_weight.shape[0] - pos_offset - 1

    sa_k_buf = sa_v_buf = ca_k_buf = ca_v_buf = None
    n_layers = 0
    ref_past_kv = None

    all_logits = []
    step = 0
    t0 = time.time()

    while not all(slot_done):
        # ── Build inputs ───────────────────────────────────────────────
        if sa_k_buf is None:
            past_kv = None
            fwd_kwargs: dict = dict(decoder_input_ids=dec_ids)
        else:
            max_write = max(slot_local_step)
            sa = ref_past_kv.self_attention_cache
            ca = ref_past_kv.cross_attention_cache
            for li in range(n_layers):
                if sa_k_buf[li] is None:
                    continue
                sa.layers[li].keys   = sa_k_buf[li][:, :, :max_write, :]
                sa.layers[li].values = sa_v_buf[li][:, :, :max_write, :]
                ca.layers[li].keys   = ca_k_buf[li]
                ca.layers[li].values = ca_v_buf[li]

            lookup     = min(max_write, max_pos)
            tok_embeds = _mbart.embed_tokens(dec_ids)
            wrong_pe   = pos_weight[lookup + pos_offset]
            for i in range(n_init):
                loc = min(slot_local_step[i], max_pos)
                if loc != lookup:
                    tok_embeds[i, 0] += (pos_weight[loc + pos_offset] - wrong_pe).to(tok_embeds.dtype)

            cache_pos  = torch.tensor([lookup], dtype=torch.long, device=DEV)
            attn_mask  = conv._make_decoder_attn_mask(slot_local_step, max_write, DEV)
            fwd_kwargs = dict(
                decoder_inputs_embeds  = tok_embeds,
                decoder_attention_mask = attn_mask,
                cache_position         = cache_pos,
            )
            past_kv = ref_past_kv

        # ── Forward ────────────────────────────────────────────────────
        with torch.no_grad():
            out = conv.model(
                encoder_outputs = BaseModelOutput(last_hidden_state=enc_hs),
                past_key_values = past_kv,
                use_cache       = True,
                return_dict     = True,
                **fwd_kwargs,
            )

        next_toks = out.logits[:, -1, :].argmax(dim=-1)
        all_logits.append(out.logits[:, -1, :].float().cpu().numpy())  # (n_init, vocab)
        out_kv = out.past_key_values

        # ── Init or update buffers ─────────────────────────────────────
        if sa_k_buf is None:
            n_layers = len(out_kv.self_attention_cache.layers)
            sa_k_buf = [None]*n_layers;  sa_v_buf = [None]*n_layers
            ca_k_buf = [None]*n_layers;  ca_v_buf = [None]*n_layers
            for li in range(n_layers):
                sa_l = out_kv.self_attention_cache.layers[li]
                ca_l = out_kv.cross_attention_cache.layers[li]
                if sa_l.keys is None:
                    continue
                H, D, enc_len = sa_l.keys.shape[1], sa_l.keys.shape[3], ca_l.keys.shape[2]
                dt = sa_l.keys.dtype
                bk  = torch.zeros(n_init, H, MAX_TOKS, D, dtype=dt, device=DEV)
                bv  = torch.zeros(n_init, H, MAX_TOKS, D, dtype=dt, device=DEV)
                bck = torch.zeros(n_init, H, enc_len,  D, dtype=dt, device=DEV)
                bcv = torch.zeros(n_init, H, enc_len,  D, dtype=dt, device=DEV)
                bk[:,:,0,:] = sa_l.keys  [:,:,0,:]
                bv[:,:,0,:] = sa_l.values[:,:,0,:]
                bck[:] = ca_l.keys;  bcv[:] = ca_l.values
                sa_k_buf[li] = bk;  sa_v_buf[li] = bv
                ca_k_buf[li] = bck; ca_v_buf[li] = bcv
            ref_past_kv = out_kv
            for li in range(n_layers):
                ref_past_kv.is_updated[li] = True
            for i in range(n_init):
                slot_local_step[i] = 1
        else:
            sa = out_kv.self_attention_cache
            for li in range(n_layers):
                if sa_k_buf[li] is None:
                    continue
                sa_l = sa.layers[li]
                for i in range(n_init):
                    wp = slot_local_step[i]
                    if wp < MAX_TOKS:
                        sa_k_buf[li][i,:,wp,:] = sa_l.keys  [i,:,max_write,:]
                        sa_v_buf[li][i,:,wp,:] = sa_l.values[i,:,max_write,:]
            for i in range(n_init):
                if not slot_done[i]:
                    slot_local_step[i] += 1

        del out_kv, out

        # ── Token bookkeeping ──────────────────────────────────────────
        new_dec = list(next_toks.unsqueeze(1))
        for i in range(n_init):
            tok = int(next_toks[i])
            if not slot_done[i]:
                slot_toks[i].append(tok)
                ng = 32
                if len(slot_toks[i]) >= 2 * ng:
                    tail = slot_toks[i][-2 * ng:]
                    rep  = sum(a == b for a, b in zip(tail[:ng], tail[ng:])) / ng
                    if rep > 0.75:
                        tok = EOS
                if tok == EOS or len(slot_toks[i]) >= MAX_TOKS:
                    slot_done[i] = True
            if slot_done[i]:
                new_dec[i] = torch.full((1,), EOS, dtype=torch.long, device=DEV)

        dec_ids = torch.stack(new_dec)
        step += 1
        if step % 200 == 0:
            print(f"    CB step {step}, local_steps={slot_local_step}")

    print(f"  cb:     {step} steps in {time.time()-t0:.1f}s")
    logits = np.stack(all_logits)   # (steps, n_init, vocab)
    return logits, slot_toks


# ---------------------------------------------------------------------------
# Comparison report
# ---------------------------------------------------------------------------

def compare(st_logits, st_tokens, cb_logits, cb_toks, tokenizer, out: Path):
    n_steps_st = st_logits.shape[0]
    n_steps_cb = cb_logits.shape[0]
    n_slots    = st_logits.shape[1]
    n_common   = min(n_steps_st, n_steps_cb)

    print(f"\nStatic: {n_steps_st} steps | CB: {n_steps_cb} steps | comparing first {n_common}")

    for slot in range(n_slots):
        sl = st_logits[:n_common, slot]  # (T, V)
        cl = cb_logits[:n_common, slot]  # (T, V)

        diff      = np.abs(sl - cl)
        max_diff  = diff.max(axis=1)          # (T,)
        mean_diff = diff.mean(axis=1)         # (T,)

        st_pred = sl.argmax(axis=1)           # (T,) static argmax at each step
        cb_pred = cl.argmax(axis=1)           # (T,) cb argmax at each step
        agree   = st_pred == cb_pred

        first_tok_diff = int(np.argmax(~agree)) if not agree.all() else n_common

        print(f"\nSlot {slot}:")
        print(f"  steps:   static={n_steps_st}  cb={n_steps_cb}")
        print(f"  token agreement: {agree.sum()}/{n_common}  ({100*agree.mean():.2f}%)")
        print(f"  logit max-diff:  mean={max_diff.mean():.5f}  max={max_diff.max():.5f}  "
              f"p99={np.percentile(max_diff,99):.5f}")
        print(f"  logit mean-diff: mean={mean_diff.mean():.5f}  max={mean_diff.max():.5f}")

        if not agree.all():
            s = first_tok_diff
            st_tok = int(st_pred[s])
            cb_tok = int(cb_pred[s])
            print(f"  first mismatch at step {s}:")
            print(f"    static pred: {st_tok!r} = {tokenizer.decode([st_tok])!r}")
            print(f"    cb     pred: {cb_tok!r} = {tokenizer.decode([cb_tok])!r}")
            print(f"    max logit diff at that step: {max_diff[s]:.5f}")
            # Print a few tokens around the mismatch from static
            ctx = st_tokens[slot, max(1, s-5) : s+2].tolist()
            print(f"    static context around mismatch: {tokenizer.decode(ctx)!r}")
        else:
            print(f"  PERFECT MATCH on all {n_common} steps")

        # Per-step diff plot (ascii)
        bucket = max(1, n_common // 80)
        bucketed = [max_diff[i:i+bucket].max() for i in range(0, n_common, bucket)]
        bar = ''.join('▁▂▃▄▅▆▇█'[min(7, int(v / (max_diff.max()+1e-9) * 8))] for v in bucketed)
        print(f"  logit max-diff over steps: [{bar}]")

    # Save full diff arrays
    diff_full = np.abs(st_logits[:n_common] - cb_logits[:n_common])
    np.save(out / 'logit_diff.npy', diff_full.astype(np.float16))
    print(f"\nSaved logit_diff.npy  shape={diff_full.shape}  "
          f"({diff_full.nbytes/1024/1024:.1f} MB)")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdf',   default='test_pdfs/2603.04647v1.pdf', help='PDF to test')
    ap.add_argument('--pages', type=int, nargs='+', default=[0],
                    help='Page indices to use (default: page 0 only)')
    ap.add_argument('--out',   default='/tmp/tensor_cmp', help='Output directory')
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("Loading models …")
    import logging; logging.basicConfig(level=logging.WARNING)
    static = StaticConv(device='cuda', decode_batch=len(args.pages))
    cb     = CbConv   (device='cuda', decode_batch=len(args.pages))

    print(f"Rendering {args.pdf} pages {args.pages} …")
    images = static._render_pdf(args.pdf)
    pages  = [images[p] for p in args.pages if p < len(images)]
    if not pages:
        sys.exit(f"No valid pages in {args.pdf}")

    print(f"Encoding {len(pages)} page(s) …")
    enc_tensors = static._encode_all(pages)

    print(f"\n=== Static ({len(pages)} page(s)) ===")
    st_logits, st_tokens = run_static(static, enc_tensors)
    np.save(out / 'static_logits.npy', st_logits.astype(np.float16))
    np.save(out / 'static_tokens.npy', st_tokens)

    print(f"\n=== CB ({len(pages)} page(s)) ===")
    cb_logits, cb_toks = run_cb(cb, enc_tensors)
    np.save(out / 'cb_logits.npy', cb_logits.astype(np.float16))
    np.save(out / 'cb_tokens.npy',
            np.array([t + [0]*(max(len(x) for x in cb_toks)-len(t))
                      for t in cb_toks], dtype=np.int32))

    print(f"\n=== Comparison ===")
    compare(st_logits, st_tokens, cb_logits, cb_toks, static.processor.tokenizer, out)


if __name__ == '__main__':
    main()
