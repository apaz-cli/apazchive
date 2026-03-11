#!/usr/bin/env python3
"""
replacement_compare.py — verify slot replacement doesn't corrupt outputs.

For each page in a PDF:
  1. Run static single-page decode → ground-truth logits per step
  2. Run CB on ALL pages with decode_batch < n_pages (forces slot replacement)
     — capture per-step logits for every page regardless of when it enters a slot
  3. Compare per-page logit sequences step-by-step

Bootstrap logit is captured inline so page 0-alignment is preserved.

Usage:
    python replacement_compare.py [--pdf PATH] [--pages 0 1 2 3] [--batch 2]
"""

from __future__ import annotations
import argparse, time
from pathlib import Path

import numpy as np
import torch
from transformers.modeling_outputs import BaseModelOutput
from transformers.generation.stopping_criteria import StoppingCriteriaList

from nougat_pdf    import NougatConverter as StaticConv, _RepetitionStop
from apazchive.nougat.cb import NougatConverter as CbConv


# ---------------------------------------------------------------------------
# Static single-page decode (ground truth)
# ---------------------------------------------------------------------------

def static_single(conv, enc_tensor):
    """Returns (logits: (steps, vocab) float32, tokens: list[int])."""
    enc_out = BaseModelOutput(last_hidden_state=enc_tensor.to(conv.device, torch.float16))
    stopping = StoppingCriteriaList([_RepetitionStop()])
    with torch.no_grad():
        out = conv.model.generate(
            encoder_outputs=enc_out, min_length=1, max_new_tokens=3000,
            bad_words_ids=[[conv.processor.tokenizer.unk_token_id]],
            stopping_criteria=stopping,
            return_dict_in_generate=True, output_logits=True,
        )
    logits = np.stack([l[0].float().cpu().numpy() for l in out.logits])
    tokens = out.sequences[0, 1:].cpu().tolist()
    del enc_out, out; torch.cuda.empty_cache()
    return logits, tokens


# ---------------------------------------------------------------------------
# Bootstrap helper that also returns the first-step logits
# ---------------------------------------------------------------------------

def bootstrap_with_logit(conv, enc_tensor):
    """Returns (first_tok, past_kv, first_logit: (vocab,) float32)."""
    bos = torch.full((1,1), conv.processor.tokenizer.bos_token_id,
                     dtype=torch.long, device=conv.device)
    with torch.no_grad():
        out = conv.model(
            decoder_input_ids=bos,
            encoder_outputs=BaseModelOutput(last_hidden_state=enc_tensor),
            past_key_values=None, use_cache=True, return_dict=True,
        )
    first_tok  = int(out.logits[0, -1].argmax())
    first_logit = out.logits[0, -1].float().cpu().numpy()  # (vocab,)
    return first_tok, out.past_key_values, first_logit


# ---------------------------------------------------------------------------
# CB decode with per-page logit tracking
# ---------------------------------------------------------------------------

def cb_with_tracking(conv, enc_tensors, decode_batch):
    """
    Returns dict: page_rank → np.ndarray (steps, vocab) float32
    Steps are aligned with the static single-page decode steps (step 0 = BOS→tok1).
    """
    BOS      = conv.processor.tokenizer.bos_token_id
    EOS      = conv.processor.tokenizer.eos_token_id
    MAX_TOKS = 4096
    DEV      = conv.device

    n_total    = len(enc_tensors)
    n_init     = min(decode_batch, n_total)
    page_queue = list(range(n_total))

    slot_orig       = []
    slot_local_step = []
    slot_done       = []
    slot_toks       = []
    enc_parts       = []

    for _ in range(n_init):
        idx = page_queue.pop(0)
        slot_orig.append(idx); slot_local_step.append(0)
        slot_done.append(False); slot_toks.append([])
        enc_parts.append(enc_tensors[idx].to(DEV, torch.float16))

    enc_hs  = torch.cat(enc_parts, dim=0)
    dec_ids = torch.full((n_init, 1), BOS, dtype=torch.long, device=DEV)

    _mbart     = conv.model.decoder.model.decoder
    pos_weight = _mbart.embed_positions.weight
    pos_offset = _mbart.embed_positions.offset
    max_pos    = pos_weight.shape[0] - pos_offset - 1

    sa_k_buf = sa_v_buf = ca_k_buf = ca_v_buf = None
    n_layers = 0; ref_past_kv = None

    # page_rank → list of (vocab,) arrays, one per generated token
    page_logits: dict[int, list[np.ndarray]] = {i: [] for i in range(n_total)}

    step = 0
    t0   = time.time()

    while not (all(slot_done) and not page_queue):

        # ── Build inputs ───────────────────────────────────────────────
        if sa_k_buf is None:
            past_kv = None
            fwd_kwargs: dict = dict(decoder_input_ids=dec_ids)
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
                    tok_embeds[i,0] += (pos_weight[loc+pos_offset]-wrong_pe).to(tok_embeds.dtype)
            cache_pos  = torch.tensor([lookup], dtype=torch.long, device=DEV)
            attn_mask  = conv._make_decoder_attn_mask(slot_local_step, max_write, DEV)
            fwd_kwargs = dict(
                decoder_inputs_embeds=tok_embeds,
                decoder_attention_mask=attn_mask,
                cache_position=cache_pos,
            )
            past_kv = ref_past_kv

        # ── Forward ────────────────────────────────────────────────────
        with torch.no_grad():
            out = conv.model(
                encoder_outputs=BaseModelOutput(last_hidden_state=enc_hs),
                past_key_values=past_kv, use_cache=True, return_dict=True,
                **fwd_kwargs,
            )

        logits_np = out.logits[:, -1, :].float().cpu().numpy()  # (n_init, vocab)
        next_toks = out.logits[:, -1, :].argmax(dim=-1)
        out_kv    = out.past_key_values

        # Record logit for each active slot
        for i in range(n_init):
            if not slot_done[i]:
                page_logits[slot_orig[i]].append(logits_np[i])

        # ── Init or update buffers ─────────────────────────────────────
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

        del out_kv, out

        # ── Token bookkeeping & slot replacement ───────────────────────
        new_enc = [enc_hs[i:i+1] for i in range(n_init)]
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

            if slot_done[i] and page_queue:
                idx = page_queue.pop(0)
                et  = enc_tensors[idx].to(DEV, torch.float16)

                # Bootstrap with logit capture (step 0 for the new page)
                ftok, bkv, ftok_logit = bootstrap_with_logit(conv, et)
                page_logits[idx].append(ftok_logit)   # step 0

                for li in range(n_layers):
                    if sa_k_buf[li] is None: continue
                    sa_b = bkv.self_attention_cache.layers[li]
                    ca_b = bkv.cross_attention_cache.layers[li]
                    if sa_b.keys is None: continue
                    sa_k_buf[li][i,:,0,:] = sa_b.keys[0,:,0,:]
                    sa_v_buf[li][i,:,0,:] = sa_b.values[0,:,0,:]
                    ca_k_buf[li][i] = ca_b.keys[0]
                    ca_v_buf[li][i] = ca_b.values[0]

                slot_orig[i]       = idx
                slot_toks[i]       = [ftok] if ftok != EOS else []
                slot_done[i]       = (ftok == EOS)
                slot_local_step[i] = 1
                new_enc[i] = et
                new_dec[i] = torch.tensor([ftok], dtype=torch.long, device=DEV)
                if slot_done[i]:
                    page_logits[idx] = []
            elif slot_done[i]:
                new_dec[i] = torch.full((1,), EOS, dtype=torch.long, device=DEV)

        enc_hs  = torch.cat(new_enc, dim=0)
        dec_ids = torch.stack(new_dec)
        step += 1
        if step % 200 == 0:
            active = sum(1 for d in slot_done if not d)
            print(f"    step {step}, local={slot_local_step}, queue={len(page_queue)}, active={active}")

    print(f"  CB: {step} steps in {time.time()-t0:.1f}s")
    return {pg: np.stack(lg) if lg else np.zeros((0, 50000))
            for pg, lg in page_logits.items()}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pdf',   default='test_pdfs/2603.04647v1.pdf')
    ap.add_argument('--pages', type=int, nargs='+', default=[0, 1, 2, 3])
    ap.add_argument('--batch', type=int, default=2,
                    help='CB decode_batch — use < n_pages to force slot replacement')
    ap.add_argument('--out',   default='/tmp/repl_cmp')
    args = ap.parse_args()

    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

    import logging; logging.basicConfig(level=logging.WARNING)
    print("Loading models …")
    static = StaticConv(device='cuda', decode_batch=1)
    cb     = CbConv(device='cuda', decode_batch=args.batch)

    print(f"Rendering pages {args.pages} …")
    images = static._render_pdf(args.pdf)
    pages  = [images[p] for p in args.pages if p < len(images)]
    n_pages = len(pages)
    print(f"Encoding {n_pages} pages …")
    enc_tensors = static._encode_all(pages)

    print(f"\n=== Static single-page baselines ({n_pages} pages) ===")
    st_data: dict[int, dict] = {}
    for rank in range(n_pages):
        print(f"  Page {rank} …", end='', flush=True)
        lg, toks = static_single(static, enc_tensors[rank])
        st_data[rank] = {'logits': lg, 'tokens': toks}
        print(f" {len(toks)} tokens", flush=True)
        np.save(out/f'static_p{rank}.npy', lg.astype(np.float16))

    n_replacements = max(0, n_pages - args.batch)
    print(f"\n=== CB decode (batch={args.batch}, {n_pages} pages, "
          f"~{n_replacements} replacements) ===")
    cb_data = cb_with_tracking(cb, enc_tensors, args.batch)
    for rank, lg in cb_data.items():
        np.save(out/f'cb_p{rank}.npy', lg.astype(np.float16))

    print(f"\n=== Per-page comparison ===")
    print(f"{'page':>4}  {'static_steps':>12}  {'cb_steps':>8}  "
          f"{'common':>6}  {'agree%':>7}  {'max_diff':>9}  {'replaced':>8}")
    print("-" * 70)

    for rank in range(n_pages):
        st_lg = st_data[rank]['logits']
        cb_lg = cb_data[rank]
        replaced = (rank >= args.batch)

        if cb_lg.shape[0] == 0:
            print(f"{rank:>4}  {st_lg.shape[0]:>12}  {'—':>8}  {'—':>6}  {'—':>7}  {'—':>9}  {'YES' if replaced else 'no':>8}")
            continue

        n = min(st_lg.shape[0], cb_lg.shape[0])
        sl, cl = st_lg[:n], cb_lg[:n]
        diff     = np.abs(sl - cl)
        max_diff = diff.max(axis=1)
        agree    = sl.argmax(axis=1) == cl.argmax(axis=1)

        flag = "YES" if replaced else "no"
        print(f"{rank:>4}  {st_lg.shape[0]:>12}  {cb_lg.shape[0]:>8}  "
              f"{n:>6}  {100*agree.mean():>7.2f}  {max_diff.max():>9.5f}  {flag:>8}")

        if not agree.all():
            s = int(np.argmax(~agree))
            st_tok = int(sl[s].argmax())
            cb_tok = int(cl[s].argmax())
            tok_str = static.processor.tokenizer
            print(f"       first mismatch step {s}: "
                  f"static={tok_str.decode([st_tok])!r} "
                  f"cb={tok_str.decode([cb_tok])!r}")

    print("\nArrays saved to", out)


if __name__ == '__main__':
    main()
