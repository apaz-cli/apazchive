#!/usr/bin/env python3
"""
tensor_dump.py — dump and compare intermediate tensors step-by-step.

For each decode step captures:
  - decoder input embeddings (after PE is added internally)
  - per-layer hidden state outputs
  - final logits

Runs the same decode loop manually for both "static" (no CB tricks) and CB,
on the same inputs.  For single-page batch=1, every tensor should be
bit-for-bit identical.  For multi-slot with position correction, any
difference beyond fp16 rounding (< 0.001) is a bug.

Output (numpy, float32):
  /OUT/static_embeds.npy      (steps, batch, 1, hidden)
  /OUT/static_layer_NNN.npy   (steps, batch, 1, hidden)  for each layer
  /OUT/static_logits.npy      (steps, batch, vocab)
  /OUT/cb_embeds.npy          ...
  /OUT/cb_layer_NNN.npy       ...
  /OUT/cb_logits.npy          ...
  /OUT/diff_report.txt

Usage:
    python tensor_dump.py [--pdf PATH] [--pages 0 1] [--out /tmp/tdump]
"""

from __future__ import annotations
import argparse, time
from pathlib import Path

import numpy as np
import torch
from transformers.modeling_outputs import BaseModelOutput

from apazchive.nougat.cb import NougatConverter


# ---------------------------------------------------------------------------
# Hook infrastructure
# ---------------------------------------------------------------------------

class TensorRecorder:
    """Attach forward hooks to every MBartDecoderLayer and the embed layer."""

    def __init__(self, model):
        self._hooks   : list = []
        self.embeds   : list[np.ndarray] = []   # one per step
        self.layers   : dict[int, list[np.ndarray]] = {}  # layer_idx -> per-step list
        self.logits   : list[np.ndarray] = []

        decoder = model.decoder.model.decoder

        # Hook on the embed_positions + embed_tokens output.
        # MBartDecoder.forward() builds:  hidden_states = embed_tokens(ids) + positions
        # We capture it right after via the whole decoder's first sub-op.
        # Simplest: hook the first layer's INPUT (= decoder input after embed+pos).
        def _embed_hook(mod, inp, out):
            # inp[0] is hidden_states going into the first layer (B, T, H)
            self.embeds.append(inp[0][:, -1, :].float().detach().cpu().numpy())

        self._hooks.append(decoder.layers[0].register_forward_hook(
            lambda m, i, o: self.embeds.append(i[0][:, -1, :].float().detach().cpu().numpy())
        ))

        # Hook each decoder layer output (hidden_states only — index 0 of tuple).
        for li, layer in enumerate(decoder.layers):
            self.layers[li] = []
            def _layer_hook(mod, inp, out, _li=li):
                # output: (hidden_states, self_attn_weights, cross_attn_weights, present_kv)
                # hidden_states shape: (B, T, H)
                self.layers[_li].append(out[0][:, -1, :].float().detach().cpu().numpy())
            self._hooks.append(layer.register_forward_hook(_layer_hook))

    def remove(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def arrays(self):
        """Return dict of name → (steps, batch, hidden) arrays."""
        out = {}
        if self.embeds:
            out['embeds'] = np.stack(self.embeds)   # (steps, B, H)
        for li, lst in self.layers.items():
            if lst:
                out[f'layer_{li:02d}'] = np.stack(lst)
        return out


# ---------------------------------------------------------------------------
# Manual static decode loop (no CB tricks — raw model call each step)
# ---------------------------------------------------------------------------

def run_static_loop(conv, enc_tensors):
    """Step-by-step static decode, hooks active.  Returns recorder."""
    BOS = conv.processor.tokenizer.bos_token_id
    EOS = conv.processor.tokenizer.eos_token_id
    DEV = conv.device
    n   = len(enc_tensors)

    enc_hs  = torch.cat([e.to(DEV, torch.float16) for e in enc_tensors], dim=0)
    dec_ids = torch.full((n, 1), BOS, dtype=torch.long, device=DEV)
    past_kv = None

    rec      = TensorRecorder(conv.model)
    logits_l : list[np.ndarray] = []
    done     = [False] * n
    step     = 0

    t0 = time.time()
    while not all(done):
        with torch.no_grad():
            out = conv.model(
                encoder_outputs = BaseModelOutput(last_hidden_state=enc_hs),
                decoder_input_ids = dec_ids,
                past_key_values   = past_kv,
                use_cache=True, return_dict=True,
            )
        logits_l.append(out.logits[:, -1, :].float().cpu().numpy())
        next_toks = out.logits[:, -1, :].argmax(dim=-1)
        past_kv   = out.past_key_values
        del out

        new_dec = list(next_toks.unsqueeze(1))
        for i in range(n):
            tok = int(next_toks[i])
            if not done[i] and tok == EOS:
                done[i] = True
            if done[i]:
                new_dec[i] = torch.full((1,), EOS, dtype=torch.long, device=DEV)

        dec_ids = torch.stack(new_dec)
        step += 1
        if step % 200 == 0:
            print(f"    static step {step}")

    rec.remove()
    rec.logits = logits_l
    print(f"  static: {step} steps in {time.time()-t0:.1f}s")
    return rec


# ---------------------------------------------------------------------------
# CB decode loop with hooks (mirrors _decode_continuous exactly)
# ---------------------------------------------------------------------------

def run_cb_loop(conv, enc_tensors):
    """CB decode loop with hooks active.  Returns recorder."""
    BOS      = conv.processor.tokenizer.bos_token_id
    EOS      = conv.processor.tokenizer.eos_token_id
    MAX_TOKS = 4096
    DEV      = conv.device
    n_init   = len(enc_tensors)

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
    n_layers = 0; ref_past_kv = None

    rec      = TensorRecorder(conv.model)
    logits_l : list[np.ndarray] = []
    step     = 0

    t0 = time.time()
    while not all(slot_done):

        if sa_k_buf is None:
            past_kv    = None
            fwd_kwargs : dict = dict(decoder_input_ids=dec_ids)
        else:
            max_write  = max(slot_local_step)
            sa = ref_past_kv.self_attention_cache
            ca = ref_past_kv.cross_attention_cache
            for li in range(n_layers):
                if sa_k_buf[li] is None: continue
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
                    tok_embeds[i, 0] += (pos_weight[loc+pos_offset]-wrong_pe).to(tok_embeds.dtype)
            cache_pos  = torch.tensor([lookup], dtype=torch.long, device=DEV)
            attn_mask  = conv._make_decoder_attn_mask(slot_local_step, max_write, DEV)
            fwd_kwargs = dict(
                decoder_inputs_embeds  = tok_embeds,
                decoder_attention_mask = attn_mask,
                cache_position         = cache_pos,
            )
            past_kv = ref_past_kv

        with torch.no_grad():
            out = conv.model(
                encoder_outputs = BaseModelOutput(last_hidden_state=enc_hs),
                past_key_values = past_kv, use_cache=True, return_dict=True,
                **fwd_kwargs,
            )

        logits_l.append(out.logits[:, -1, :].float().cpu().numpy())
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
                bk  = torch.zeros(n_init,H,MAX_TOKS,D,dtype=dt,device=DEV)
                bv  = torch.zeros(n_init,H,MAX_TOKS,D,dtype=dt,device=DEV)
                bck = torch.zeros(n_init,H,enc_len,D,dtype=dt,device=DEV)
                bcv = torch.zeros(n_init,H,enc_len,D,dtype=dt,device=DEV)
                bk[:,:,0,:]=sa_l.keys[:,:,0,:]; bv[:,:,0,:]=sa_l.values[:,:,0,:]
                bck[:]=ca_l.keys; bcv[:]=ca_l.values
                sa_k_buf[li]=bk; sa_v_buf[li]=bv; ca_k_buf[li]=bck; ca_v_buf[li]=bcv
            ref_past_kv = out_kv
            for li in range(n_layers): ref_past_kv.is_updated[li] = True
            for i in range(n_init): slot_local_step[i] = 1
        else:
            sa = out_kv.self_attention_cache
            for li in range(n_layers):
                if sa_k_buf[li] is None: continue
                sa_l = sa.layers[li]
                for i in range(n_init):
                    wp = slot_local_step[i]
                    if wp < MAX_TOKS:
                        sa_k_buf[li][i,:,wp,:] = sa_l.keys[i,:,max_write,:]
                        sa_v_buf[li][i,:,wp,:] = sa_l.values[i,:,max_write,:]
            for i in range(n_init):
                if not slot_done[i]: slot_local_step[i] += 1
        del out_kv

        new_dec = list(next_toks.unsqueeze(1))
        for i in range(n_init):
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
        if step % 200 == 0:
            print(f"    CB step {step}, local={slot_local_step}")

    rec.remove()
    rec.logits = logits_l
    print(f"  CB:     {step} steps in {time.time()-t0:.1f}s")
    return rec


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def report(st: TensorRecorder, cb: TensorRecorder, out: Path, slot: int = 0):
    n_st = len(st.logits)
    n_cb = len(cb.logits)
    n    = min(n_st, n_cb)

    lines = [f"Comparing {n} steps (static={n_st}, cb={n_cb}), slot {slot}\n"]
    lines.append(f"{'tensor':<18}  {'max_diff':>10}  {'mean_diff':>10}  "
                 f"{'steps>1e-3':>10}  {'steps>1e-1':>10}  {'first_bad':>10}\n")
    lines.append("-" * 72 + "\n")

    def analyse(name, sarr, carr):
        S = sarr[:n, slot]   # (steps, hidden or vocab)
        C = carr[:n, slot]
        diff = np.abs(S.astype(np.float32) - C.astype(np.float32))
        step_max  = diff.max(axis=1)           # (steps,)
        bad_1e3   = int((step_max > 1e-3).sum())
        bad_1e1   = int((step_max > 1e-1).sum())
        first_bad = int(np.argmax(step_max > 1e-3)) if bad_1e3 else n
        return (name, step_max.max(), diff.mean(), bad_1e3, bad_1e1, first_bad, step_max)

    all_step_maxes = {}
    for name in ['embeds'] + [f'layer_{li:02d}' for li in range(12)] + ['logits']:
        if name == 'logits':
            sarr = np.stack(st.logits)
            carr = np.stack(cb.logits)
        else:
            sarr = st.arrays().get(name)
            carr = cb.arrays().get(name)
            if sarr is None or carr is None:
                continue

        nm, mx, mn, b3, b1, fb, smax = analyse(name, sarr, carr)
        lines.append(f"{nm:<18}  {mx:>10.6f}  {mn:>10.6f}  "
                     f"{b3:>10d}  {b1:>10d}  {fb:>10d}\n")
        all_step_maxes[name] = smax

    txt = "".join(lines)
    print(txt)
    (out / 'diff_report.txt').write_text(txt)

    # Per-step detail for the worst tensor
    worst_name = max(all_step_maxes, key=lambda k: all_step_maxes[k].max())
    worst_smax  = all_step_maxes[worst_name]
    np.save(out / f'step_maxdiff_{worst_name}.npy', worst_smax.astype(np.float32))
    print(f"Per-step max-diff for worst tensor ({worst_name}) saved.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdf',   default='test_pdfs/2603.04647v1.pdf')
    ap.add_argument('--pages', type=int, nargs='+', default=[0],
                    help='Pages to decode (use 1 for clean single-page test, 2+ for slot mixing)')
    ap.add_argument('--out',   default='/tmp/tdump')
    ap.add_argument('--slot',  type=int, default=0,
                    help='Which slot to report on (default 0)')
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    import logging; logging.basicConfig(level=logging.WARNING)
    print("Loading model …")
    conv = NougatConverter(device='cuda', decode_batch=len(args.pages))

    print(f"Rendering pages {args.pages} …")
    images = conv._render_pdf(args.pdf)
    pages  = [images[p] for p in args.pages if p < len(images)]
    print(f"Encoding {len(pages)} page(s) …")
    enc_tensors = conv._encode_all(pages)

    print(f"\n=== Static loop ===")
    st_rec = run_static_loop(conv, enc_tensors)

    print(f"\n=== CB loop ===")
    cb_rec = run_cb_loop(conv, enc_tensors)

    print(f"\n=== Saving arrays ===")
    for name, arr in st_rec.arrays().items():
        np.save(out/f'static_{name}.npy', arr.astype(np.float16))
    np.save(out/'static_logits.npy', np.stack(st_rec.logits).astype(np.float16))
    for name, arr in cb_rec.arrays().items():
        np.save(out/f'cb_{name}.npy', arr.astype(np.float16))
    np.save(out/'cb_logits.npy', np.stack(cb_rec.logits).astype(np.float16))
    print(f"Saved {len(list(out.glob('*.npy')))} arrays to {out}")

    print(f"\n=== Diff report (slot {args.slot}) ===")
    report(st_rec, cb_rec, out, slot=args.slot)


if __name__ == '__main__':
    main()
