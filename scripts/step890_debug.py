#!/usr/bin/env python3
"""
step890_debug.py — dump exact model inputs at step 890 for both static and CB.

Checks whether the diffs come from:
  A) Different SA KV cache values going INTO the forward at step 890
  B) Different input embeddings
  C) Something else (non-determinism, CA keys, etc.)
"""

from __future__ import annotations
import numpy as np
import torch
from transformers.modeling_outputs import BaseModelOutput
from apazchive.nougat.cb import NougatConverter

def main():
    import logging; logging.basicConfig(level=logging.WARNING)
    print("Loading model …")
    conv = NougatConverter(device='cuda', decode_batch=4)
    images = conv._render_pdf('test_pdfs/2603.04647v1.pdf')
    enc_tensors = conv._encode_all(images[:2])

    BOS = conv.processor.tokenizer.bos_token_id
    EOS = conv.processor.tokenizer.eos_token_id
    MAX_TOKS = 4096
    DEV = conv.device

    enc_hs = torch.cat([e.to(DEV, torch.float16) for e in enc_tensors], dim=0)
    _mbart     = conv.model.decoder.model.decoder
    pos_weight = _mbart.embed_positions.weight
    pos_offset = _mbart.embed_positions.offset
    max_pos    = pos_weight.shape[0] - pos_offset - 1

    TARGET = 889  # capture INPUTS to this step (0-indexed), i.e., what feeds step 889

    # ── STATIC loop ─────────────────────────────────────────────────────────
    print("Running static loop to capture step 890 inputs …")
    static_sa_keys = {}   # {step: {li: tensor (2,H,T,D)}}
    static_embeds  = {}   # {step: tensor (2,1,hidden)}

    dec_ids = torch.full((2, 1), BOS, dtype=torch.long, device=DEV)
    past_kv = None
    done_st = [False, False]
    step = 0
    while not all(done_st) and step <= TARGET + 2:
        if step == TARGET or step == TARGET + 1:
            # Capture what's about to be fed
            if past_kv is not None:
                sa_snap = {}
                sa = past_kv.self_attention_cache
                for li in range(len(sa.layers)):
                    k = sa.layers[li].keys
                    if k is not None:
                        sa_snap[li] = k.detach().cpu().float().numpy()
                static_sa_keys[step] = sa_snap
            # Capture embeddings
            with torch.no_grad():
                emb = _mbart.embed_tokens(dec_ids).float().detach().cpu().numpy()
            static_embeds[step] = emb

        with torch.no_grad():
            out = conv.model(
                encoder_outputs=BaseModelOutput(last_hidden_state=enc_hs),
                decoder_input_ids=dec_ids, past_key_values=past_kv,
                use_cache=True, return_dict=True,
            )
        next_toks = out.logits[:, -1, :].argmax(dim=-1)
        past_kv = out.past_key_values
        del out
        new_dec = list(next_toks.unsqueeze(1))
        for i in range(2):
            tok = int(next_toks[i])
            if not done_st[i] and tok == EOS:
                done_st[i] = True
            if done_st[i]:
                new_dec[i] = torch.full((1,), EOS, dtype=torch.long, device=DEV)
        dec_ids = torch.stack(new_dec)
        step += 1
        if step % 100 == 0:
            print(f"  static step {step}, done={done_st}")

    print(f"  static: captured steps {list(static_sa_keys.keys())}, done={done_st}")

    # ── CB loop ──────────────────────────────────────────────────────────────
    print("Running CB loop to capture step 890 inputs …")
    cb_sa_keys = {}
    cb_embeds  = {}

    slot_local_step = [0, 0]
    slot_done = [False, False]
    slot_toks = [[], []]
    sa_k_buf = sa_v_buf = ca_k_buf = ca_v_buf = None
    n_layers = 0; ref_past_kv = None
    dec_ids = torch.full((2, 1), BOS, dtype=torch.long, device=DEV)
    step = 0

    while not all(slot_done) and step <= TARGET + 2:
        if sa_k_buf is None:
            past_kv2 = None
            fwd_kwargs = dict(decoder_input_ids=dec_ids)
        else:
            max_write = max(slot_local_step)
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
            for i in range(2):
                loc = min(slot_local_step[i], max_pos)
                if loc != lookup:
                    tok_embeds[i,0] += (pos_weight[loc+pos_offset]-wrong_pe).to(tok_embeds.dtype)
            cache_pos  = torch.tensor([lookup], dtype=torch.long, device=DEV)
            attn_mask  = conv._make_decoder_attn_mask(slot_local_step, max_write, DEV)
            fwd_kwargs = dict(
                decoder_inputs_embeds=tok_embeds,
                decoder_attention_mask=attn_mask,
                cache_position=cache_pos,
            )
            past_kv2 = ref_past_kv

            if step == TARGET or step == TARGET + 1:
                # Capture SA KV being assembled
                sa_snap = {}
                for li in range(n_layers):
                    if sa_k_buf[li] is None: continue
                    sa_snap[li] = sa_k_buf[li][:, :, :max_write, :].detach().cpu().float().numpy()
                cb_sa_keys[step] = sa_snap
                cb_embeds[step] = tok_embeds.detach().cpu().float().numpy()
                print(f"  CB step {step}: slot_local_step={slot_local_step}, max_write={max_write}, "
                      f"lookup={lookup}, slot_done={slot_done}, attn_mask={'None' if attn_mask is None else attn_mask.shape}")

        with torch.no_grad():
            out = conv.model(
                encoder_outputs=BaseModelOutput(last_hidden_state=enc_hs),
                past_key_values=past_kv2, use_cache=True, return_dict=True,
                **fwd_kwargs,
            )
        next_toks = out.logits[:, -1, :].argmax(dim=-1)
        out_kv = out.past_key_values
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
                bk  = torch.zeros(2,H,MAX_TOKS,D,dtype=dt,device=DEV)
                bv  = torch.zeros(2,H,MAX_TOKS,D,dtype=dt,device=DEV)
                bck = torch.zeros(2,H,enc_len,D,dtype=dt,device=DEV)
                bcv = torch.zeros(2,H,enc_len,D,dtype=dt,device=DEV)
                bk[:,:,0,:]=sa_l.keys[:,:,0,:]; bv[:,:,0,:]=sa_l.values[:,:,0,:]
                bck[:]=ca_l.keys; bcv[:]=ca_l.values
                sa_k_buf[li]=bk; sa_v_buf[li]=bv; ca_k_buf[li]=bck; ca_v_buf[li]=bcv
            ref_past_kv = out_kv
            for li in range(n_layers): ref_past_kv.is_updated[li] = True
            for i in range(2): slot_local_step[i] = 1
        else:
            sa = out_kv.self_attention_cache
            for li in range(n_layers):
                if sa_k_buf[li] is None: continue
                sa_l = sa.layers[li]
                for i in range(2):
                    wp = slot_local_step[i]
                    if wp < MAX_TOKS:
                        sa_k_buf[li][i,:,wp,:] = sa_l.keys[i,:,max_write,:]
                        sa_v_buf[li][i,:,wp,:] = sa_l.values[i,:,max_write,:]
            for i in range(2):
                if not slot_done[i]: slot_local_step[i] += 1
        del out_kv

        new_dec = list(next_toks.unsqueeze(1))
        for i in range(2):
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
        if step % 100 == 0:
            print(f"  CB step {step}, local={slot_local_step}, done={slot_done}")

    print(f"  CB: captured steps {list(cb_sa_keys.keys())}, done={slot_done}")

    # ── Compare inputs at TARGET and TARGET+1 ────────────────────────────────
    for t in [TARGET, TARGET+1]:
        label = "step890_inputs" if t == TARGET else "step891_inputs"
        print(f"\n=== {label} (step {t}) ===")

        if t not in static_sa_keys or t not in cb_sa_keys:
            print(f"  Missing data for step {t}")
            continue

        print(f"  Static SA keys captured: {list(static_sa_keys[t].keys())}")
        print(f"  CB SA keys captured: {list(cb_sa_keys[t].keys())}")

        for li in sorted(static_sa_keys[t].keys()):
            if li not in cb_sa_keys[t]:
                print(f"  Layer {li}: CB missing")
                continue
            sk = static_sa_keys[t][li]   # (2, H, T_st, D)
            ck = cb_sa_keys[t][li]        # (2, H, T_cb, D)
            T = min(sk.shape[2], ck.shape[2])
            diff = np.abs(sk[:,:,:T,:] - ck[:,:,:T,:])
            print(f"  Layer {li} SA keys: static shape={sk.shape} cb shape={ck.shape}  "
                  f"max_diff={diff.max():.6f}  mean_diff={diff.mean():.8f}  "
                  f"n_nonzero={np.count_nonzero(diff > 1e-6)}")
            if diff.max() > 1e-5:
                # Show which positions differ
                pos_max = np.unravel_index(diff.argmax(), diff.shape)
                print(f"    worst diff at slot={pos_max[0]}, head={pos_max[1]}, pos={pos_max[2]}, dim={pos_max[3]}: "
                      f"static={sk[pos_max]:.6f} cb={ck[pos_max]:.6f}")

        # Compare embeddings
        if t in static_embeds and t in cb_embeds:
            se = static_embeds[t]   # (2, 1, hidden) — token embedding only, no PE
            ce = cb_embeds[t]       # (2, 1, hidden) — tok_embeds with PE correction
            # Note: static_embeds is embed_tokens output (no PE added yet)
            # cb_embeds is also embed_tokens output with PE delta correction
            # They should be the same if both slots at same local step
            diff_e = np.abs(se - ce)
            print(f"\n  Input embeddings (embed_tokens, no internal PE): "
                  f"max_diff={diff_e.max():.6f}  mean={diff_e.mean():.8f}")
            for slot in range(2):
                d = np.abs(se[slot] - ce[slot]).max()
                print(f"    Slot {slot}: max_diff={d:.6f}")

        # Also check if static SA key SHAPE matches CB
        for li in sorted(static_sa_keys[t].keys()):
            if li in cb_sa_keys[t]:
                sk = static_sa_keys[t][li]
                ck = cb_sa_keys[t][li]
                if sk.shape[2] != ck.shape[2]:
                    print(f"  Layer {li}: SA key length MISMATCH static={sk.shape[2]} cb={ck.shape[2]}")


if __name__ == '__main__':
    main()
