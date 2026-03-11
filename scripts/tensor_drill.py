#!/usr/bin/env python3
"""
tensor_drill.py — per-step analysis of where diffs first appear.

Runs both loops on pages 0+1 (page 0 finishes ~step 889, page 1 continues).
Investigates: are the diffs at step 890+ caused by:
  (A) Non-contiguous KV slice (CB uses view into pre-alloc buffer)
  (B) PE correction carrying rounding error
  (C) Cascade: diffs in KV written to buffer → diffs in future steps

Tests:
  1. Single page — confirms baseline zero diff
  2. Two pages same-length (pages 1+2) — steps where both still running, no slot divergence
  3. Two pages different length — steps after shorter finishes
  4. CB with contiguous() on KV before each step — check if layout is the cause
"""

from __future__ import annotations
import argparse, time
from pathlib import Path

import numpy as np
import torch
from transformers.modeling_outputs import BaseModelOutput

from apazchive.nougat.cb import NougatConverter


def run_loops(conv, enc_tensors, force_contiguous=False, max_steps=None):
    """
    Run static loop and CB loop, returning per-step per-slot diff stats.
    Returns list of dicts: [{'step': t, 'slot': i, 'layer': l, 'max_diff': f, 'mean_diff': f}]
    """
    BOS = conv.processor.tokenizer.bos_token_id
    EOS = conv.processor.tokenizer.eos_token_id
    MAX_TOKS = 4096
    DEV = conv.device
    n   = len(enc_tensors)

    enc_hs = torch.cat([e.to(DEV, torch.float16) for e in enc_tensors], dim=0)

    # ── Static loop ───────────────────────────────────────────────────────
    static_hidden : list[np.ndarray] = []   # list of (n, n_layers, hidden)
    static_logits : list[np.ndarray] = []

    hidden_capture = []
    hooks = []
    for li, layer in enumerate(conv.model.decoder.model.decoder.layers):
        def _h(m, i, o, _li=li):
            hidden_capture.append((_li, o[0][:, -1, :].float().detach().cpu().numpy()))
        hooks.append(layer.register_forward_hook(_h))

    dec_ids = torch.full((n, 1), BOS, dtype=torch.long, device=DEV)
    past_kv = None
    done_st = [False] * n
    step    = 0
    t0 = time.time()
    while not all(done_st) and (max_steps is None or step < max_steps):
        hidden_capture.clear()
        with torch.no_grad():
            out = conv.model(
                encoder_outputs=BaseModelOutput(last_hidden_state=enc_hs),
                decoder_input_ids=dec_ids, past_key_values=past_kv,
                use_cache=True, return_dict=True,
            )
        # Collect hidden states in layer order
        layer_outs = [None] * len(hooks)
        for li, h in hidden_capture:
            layer_outs[li] = h
        static_hidden.append(np.stack(layer_outs))   # (n_layers, n_slots, hidden)
        static_logits.append(out.logits[:, -1, :].float().cpu().numpy())
        next_toks = out.logits[:, -1, :].argmax(dim=-1)
        past_kv   = out.past_key_values
        del out
        new_dec = list(next_toks.unsqueeze(1))
        for i in range(n):
            tok = int(next_toks[i])
            if not done_st[i] and tok == EOS:
                done_st[i] = True
            if done_st[i]:
                new_dec[i] = torch.full((1,), EOS, dtype=torch.long, device=DEV)
        dec_ids = torch.stack(new_dec)
        step += 1
    for h in hooks: h.remove()
    t_st = time.time() - t0

    # ── CB loop ────────────────────────────────────────────────────────────
    cb_hidden : list[np.ndarray] = []
    cb_logits : list[np.ndarray] = []

    _mbart     = conv.model.decoder.model.decoder
    pos_weight = _mbart.embed_positions.weight
    pos_offset = _mbart.embed_positions.offset
    max_pos    = pos_weight.shape[0] - pos_offset - 1

    slot_local_step = [0] * n
    slot_done       = [False] * n
    slot_toks       = [[] for _ in range(n)]

    sa_k_buf = sa_v_buf = ca_k_buf = ca_v_buf = None
    n_layers = 0; ref_past_kv = None

    dec_ids = torch.full((n, 1), BOS, dtype=torch.long, device=DEV)
    step = 0
    t0 = time.time()

    hooks2 = []
    hidden_capture2 = []
    for li, layer in enumerate(conv.model.decoder.model.decoder.layers):
        def _h2(m, i, o, _li=li):
            hidden_capture2.append((_li, o[0][:, -1, :].float().detach().cpu().numpy()))
        hooks2.append(layer.register_forward_hook(_h2))

    while not all(slot_done) and (max_steps is None or step < max_steps):
        if sa_k_buf is None:
            past_kv2   = None
            fwd_kwargs : dict = dict(decoder_input_ids=dec_ids)
        else:
            max_write = max(slot_local_step)
            sa = ref_past_kv.self_attention_cache
            ca = ref_past_kv.cross_attention_cache
            for li in range(n_layers):
                if sa_k_buf[li] is None: continue
                kv = sa_k_buf[li][:, :, :max_write, :]
                vv = sa_v_buf[li][:, :, :max_write, :]
                sa.layers[li].keys   = kv.contiguous() if force_contiguous else kv
                sa.layers[li].values = vv.contiguous() if force_contiguous else vv
                ca.layers[li].keys   = ca_k_buf[li]
                ca.layers[li].values = ca_v_buf[li]
            lookup     = min(max_write, max_pos)
            tok_embeds = _mbart.embed_tokens(dec_ids)
            wrong_pe   = pos_weight[lookup + pos_offset]
            for i in range(n):
                loc = min(slot_local_step[i], max_pos)
                if loc != lookup:
                    tok_embeds[i,0] += (pos_weight[loc+pos_offset]-wrong_pe).to(tok_embeds.dtype)
            cache_pos  = torch.tensor([lookup], dtype=torch.long, device=DEV)
            needs_mask = any(slot_local_step[i] != max_write
                             for i in range(n) if not slot_done[i])
            attn_mask  = (conv._make_decoder_attn_mask(slot_local_step, max_write, DEV)
                          if needs_mask else None)
            fwd_kwargs = dict(
                decoder_inputs_embeds=tok_embeds,
                decoder_attention_mask=attn_mask,
                cache_position=cache_pos,
            )
            past_kv2 = ref_past_kv

        hidden_capture2.clear()
        with torch.no_grad():
            out = conv.model(
                encoder_outputs=BaseModelOutput(last_hidden_state=enc_hs),
                past_key_values=past_kv2, use_cache=True, return_dict=True,
                **fwd_kwargs,
            )
        layer_outs2 = [None] * len(hooks2)
        for li, h in hidden_capture2:
            layer_outs2[li] = h
        cb_hidden.append(np.stack(layer_outs2))
        cb_logits.append(out.logits[:, -1, :].float().cpu().numpy())
        next_toks = out.logits[:, -1, :].argmax(dim=-1)
        out_kv    = out.past_key_values
        del out

        if sa_k_buf is None:
            n_layers = len(out_kv.self_attention_cache.layers)
            sa_k_buf = [None]*n_layers; sa_v_buf = [None]*n_layers
            ca_k_buf = [None]*n_layers; ca_v_buf = [None]*n_layers
            for li in range(n_layers):
                sa_l = out_kv.self_attention_cache.layers[li]
                ca_l = out_kv.cross_attention_cache.layers[li]
                if sa_l.keys is None: continue
                H,D,enc_len = sa_l.keys.shape[1],sa_l.keys.shape[3],ca_l.keys.shape[2]
                dt = sa_l.keys.dtype
                bk  = torch.zeros(n,H,MAX_TOKS,D,dtype=dt,device=DEV)
                bv  = torch.zeros(n,H,MAX_TOKS,D,dtype=dt,device=DEV)
                bck = torch.zeros(n,H,enc_len,D,dtype=dt,device=DEV)
                bcv = torch.zeros(n,H,enc_len,D,dtype=dt,device=DEV)
                bk[:,:,0,:]=sa_l.keys[:,:,0,:]; bv[:,:,0,:]=sa_l.values[:,:,0,:]
                bck[:]=ca_l.keys; bcv[:]=ca_l.values
                sa_k_buf[li]=bk; sa_v_buf[li]=bv; ca_k_buf[li]=bck; ca_v_buf[li]=bcv
            ref_past_kv = out_kv
            for li in range(n_layers): ref_past_kv.is_updated[li] = True
            for i in range(n): slot_local_step[i] = 1
        else:
            sa = out_kv.self_attention_cache
            for li in range(n_layers):
                if sa_k_buf[li] is None: continue
                sa_l = sa.layers[li]
                for i in range(n):
                    wp = slot_local_step[i]
                    if wp < MAX_TOKS:
                        sa_k_buf[li][i,:,wp,:] = sa_l.keys[i,:,max_write,:]
                        sa_v_buf[li][i,:,wp,:] = sa_l.values[i,:,max_write,:]
            for i in range(n):
                if not slot_done[i]: slot_local_step[i] += 1
        del out_kv

        new_dec = list(next_toks.unsqueeze(1))
        for i in range(n):
            tok = int(next_toks[i])
            if not slot_done[i]:
                slot_toks[i].append(tok)
                ng = 32
                if len(slot_toks[i]) >= 2*ng:
                    tail = slot_toks[i][-2*ng:]
                    if sum(a==b for a,b in zip(tail[:ng],tail[ng:]))/ng > 0.75:
                        tok = EOS
                if tok == EOS or len(slot_toks[i]) >= MAX_TOKS:
                    slot_done[i] = True
            if slot_done[i]:
                new_dec[i] = torch.full((1,), EOS, dtype=torch.long, device=DEV)
        dec_ids = torch.stack(new_dec)
        step += 1
    for h in hooks2: h.remove()
    t_cb = time.time() - t0

    # ── Compare ────────────────────────────────────────────────────────────
    T   = min(len(static_hidden), len(cb_hidden))
    SH  = np.stack(static_hidden[:T])    # (T, n_layers, n_slots, hidden)
    CH  = np.stack(cb_hidden[:T])
    SL  = np.stack(static_logits[:T])    # (T, n_slots, vocab)
    CL  = np.stack(cb_logits[:T])

    print(f"  static: {len(static_hidden)} steps {t_st:.1f}s | "
          f"cb: {len(cb_hidden)} steps {t_cb:.1f}s | comparing {T}")

    n_layers_used = SH.shape[1]
    for slot in range(n):
        sh = SH[:, :, slot, :]   # (T, n_layers, hidden)
        ch = CH[:, :, slot, :]
        sl = SL[:, slot, :]      # (T, vocab)
        cl = CL[:, slot, :]

        layer_maxdiff = np.abs(sh - ch).max(axis=(0, 2))  # (n_layers,)
        logit_maxdiff = float(np.abs(sl - cl).max())
        agree         = (sl.argmax(1) == cl.argmax(1)).mean()

        print(f"\n  Slot {slot}: agree={100*agree:.2f}%  logit_max={logit_maxdiff:.5f}")
        print(f"  per-layer max_diff: " +
              "  ".join(f"L{li}={v:.4f}" for li, v in enumerate(layer_maxdiff)))

        # Find first bad step per layer
        for li in range(n_layers_used):
            diffs = np.abs(sh[:, li, :] - ch[:, li, :]).max(axis=1)  # (T,)
            bad = np.where(diffs > 1e-3)[0]
            if len(bad):
                print(f"    Layer {li}: first diff>1e-3 at step {bad[0]}, "
                      f"max_diff={diffs.max():.5f}, n_bad={len(bad)}")

    return SH, CH, SL, CL


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdf',  default='test_pdfs/2603.04647v1.pdf')
    ap.add_argument('--out',  default='/tmp/drill')
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    import logging; logging.basicConfig(level=logging.WARNING)

    print("Loading model …")
    conv = NougatConverter(device='cuda', decode_batch=4)
    images = conv._render_pdf(args.pdf)

    # ── Test 1: single page (no slot interaction) ──────────────────────
    print("\n=== TEST 1: single page (batch=1) ===")
    enc = conv._encode_all(images[:1])
    run_loops(conv, enc)

    # ── Test 2: two equal-length pages (no divergence) ─────────────────
    # pages 2 and 3 have lengths 974 and 1137 — pick two similar-length pages
    # Use same page twice to guarantee equal length
    print("\n=== TEST 2: same page twice (two identical slots, should be zero diff) ===")
    enc = conv._encode_all([images[0], images[0]])
    run_loops(conv, enc, max_steps=200)

    # ── Test 3: two different pages (page 0 ~889 tok, page 1 ~1028 tok) ─
    print("\n=== TEST 3: two pages, different length (page 0 finishes first) ===")
    enc = conv._encode_all(images[:2])
    run_loops(conv, enc)

    # ── Test 4: same as test 3 but with force_contiguous=True ──────────
    print("\n=== TEST 4: same but KV slices made contiguous before each step ===")
    enc = conv._encode_all(images[:2])
    run_loops(conv, enc, force_contiguous=True)

    # ── Test 5: first 50 steps of test 3, print step-by-step for layer 0 ─
    print("\n=== TEST 5: first 950 steps, first bad step detail ===")
    enc = conv._encode_all(images[:2])
    SH, CH, SL, CL = run_loops(conv, enc, max_steps=960)
    # Find exact first divergence step and value for each layer
    slot = 1
    print(f"\nSlot {slot} per-step max-diff across layers (steps 885-895):")
    for t in range(885, min(895, SH.shape[0])):
        layer_diffs = np.abs(SH[t, :, slot, :] - CH[t, :, slot, :]).max(axis=1)
        print(f"  step {t:4d}: " + " ".join(f"{v:.5f}" for v in layer_diffs))

    np.save(out/'SH_slot1.npy', SH[:, :, 1, :].astype(np.float16))
    np.save(out/'CH_slot1.npy', CH[:, :, 1, :].astype(np.float16))


if __name__ == '__main__':
    main()
