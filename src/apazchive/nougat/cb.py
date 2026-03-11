"""
cb.py – PDF → Markdown via facebook/nougat-base, with continuous batching.

Optimisation strategy
---------------------
Same encode-first + sorted-queue approach as static.py, but the decode
step uses *continuous batching* instead of static batching:

Static batching: a batch of N slots runs until the SLOWEST sequence finishes.
Every slot that finishes early sits idle (emitting padding), wasting GPU cycles.

Continuous batching: the moment a slot emits EOS it is replaced by the next
page from the queue.  The new slot is bootstrapped with one cheap forward pass
(BOS → first token), giving us its cross-attention KV.  Its self-attention KV
is zero-padded to the current step count, and a per-slot decoder attention mask
hides those phantom prefix positions from the model.  This masking makes the
computation for the new slot *numerically identical* to running it in isolation,
so outputs match static.py exactly on a token-by-token basis.

Usage
-----
    from apazchive.nougat.cb import NougatConverter

    conv = NougatConverter(device="cuda:1")

    markdown = conv.convert_pdf("paper.pdf")
    results  = conv.convert_pdfs(["a.pdf", "b.pdf"])
"""

from __future__ import annotations

import logging
from pathlib import Path

import fitz  # PyMuPDF
import torch
from PIL import Image
from transformers import NougatProcessor, VisionEncoderDecoderModel
from transformers.modeling_outputs import BaseModelOutput
from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList

log = logging.getLogger(__name__)

MODEL_ID     = "facebook/nougat-base"
ENCODE_BATCH = 32   # vision encoder is fast; fills ~845 MB VRAM on a 4070
DECODE_BATCH = 4    # decoder sweet-spot on 4070 (0.94 p/s in benchmarks)
DPI          = 96   # matches nougat's training resolution


# ---------------------------------------------------------------------------
# Repetition stopping criterion
# ---------------------------------------------------------------------------

class _RepetitionStop(StoppingCriteria):
    """Halt a sequence once it starts looping (nougat failure mode)."""

    def __init__(self, ngram: int = 32, threshold: float = 0.75):
        self.ngram = ngram
        self.threshold = threshold

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **_) -> torch.BoolTensor:
        n = self.ngram
        if input_ids.shape[-1] < 2 * n:
            return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)
        tail   = input_ids[:, -2 * n:]
        first  = tail[:, :n]
        second = tail[:, n:]
        repeat_frac = (first == second).float().mean(dim=-1)
        return repeat_frac > self.threshold


# ---------------------------------------------------------------------------
# Main converter
# ---------------------------------------------------------------------------

class NougatConverter:
    def __init__(
        self,
        device: str = "cuda",
        encode_batch: int = ENCODE_BATCH,
        decode_batch: int = DECODE_BATCH,
        model_id: str = MODEL_ID,
        dpi: int = DPI,
    ):
        self.device       = device
        self.encode_batch = encode_batch
        self.decode_batch = decode_batch
        self.dpi          = dpi

        log.info("Loading %s …", model_id)
        self.processor = NougatProcessor.from_pretrained(model_id, use_fast=False)
        self.model = VisionEncoderDecoderModel.from_pretrained(
            model_id, torch_dtype=torch.float16
        )
        self.model = self.model.to(device)
        self.model.eval()
        log.info(
            "Model ready. VRAM: %.0f MB",
            torch.cuda.memory_allocated(device) / 1024 ** 2,
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _render_pdf(self, pdf_path: str | Path) -> list[Image.Image]:
        doc = fitz.open(str(pdf_path))
        images = []
        for page in doc:
            mat = fitz.Matrix(self.dpi / 72, self.dpi / 72)
            pix = page.get_pixmap(matrix=mat)
            images.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
        return images

    def _encode_all(self, images: list[Image.Image]) -> list[torch.Tensor]:
        """
        Run the vision encoder over *images* in large batches.
        Returns a list of CPU tensors, one per image, shape (1, S, H).
        """
        results: list[torch.Tensor] = []
        for i in range(0, len(images), self.encode_batch):
            batch = images[i : i + self.encode_batch]
            pv = self.processor(batch, return_tensors="pt").pixel_values
            pv = pv.to(self.device, torch.float16)
            with torch.no_grad():
                enc = self.model.encoder(pixel_values=pv, return_dict=True)
            for j in range(len(batch)):
                results.append(enc.last_hidden_state[j : j + 1].cpu())
            del pv, enc
            torch.cuda.empty_cache()
        return results

    @staticmethod
    def _complexity(enc: torch.Tensor) -> float:
        """enc_max: max L2-norm across sequence positions. r=0.72 with output token count."""
        return enc.norm(dim=-1).max().item()

    # ------------------------------------------------------------------
    # Continuous batching helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _make_decoder_attn_mask(
        slot_local_steps: list[int],
        max_write: int,
        device: str,
    ) -> torch.Tensor | None:
        """
        Per-slot decoder self-attention mask for right-padded KV layout.

        KV buffers store each slot's real history left-aligned (positions
        0..local_step-1) with unused positions to the right.  The mask
        allows attending to the real positions plus the current token slot.

        Returns (n_slots, max_write+1) long tensor, or None if all slots
        are at max_write (no masking needed).
        """
        if all(s == max_write for s in slot_local_steps):
            return None
        n = len(slot_local_steps)
        mask = torch.zeros(n, max_write + 1, dtype=torch.long, device=device)
        for i, s in enumerate(slot_local_steps):
            mask[i, :s] = 1           # real past positions
            mask[i, max_write] = 1    # current token position
        return mask

    def _bootstrap_slot(
        self,
        enc_tensor: torch.Tensor,          # (1, S, H) on device
    ) -> tuple[int, tuple]:
        """
        Run one decoder step from BOS to get the new slot's initial KV cache
        (cross-attention populated, self-attention length = 1).
        Returns (first_token_id, past_key_values).
        """
        bos = torch.full((1, 1), self.processor.tokenizer.bos_token_id,
                         dtype=torch.long, device=self.device)
        with torch.no_grad():
            out = self.model(
                decoder_input_ids=bos,
                encoder_outputs=BaseModelOutput(last_hidden_state=enc_tensor),
                past_key_values=None,
                use_cache=True,
                return_dict=True,
            )
        first_tok = int(out.logits[0, -1].argmax())
        return first_tok, out.past_key_values

    def _decode_continuous(self, enc_tensors: list[torch.Tensor]) -> list[str]:
        """
        Decode all pages via continuous batching with pre-allocated KV buffers.

        Memory design (right-padded layout)
        ------------------------------------
        SA buffers are pre-allocated to (n_slots, H, MAX_TOKS, D) and NEVER
        grown.  Each slot's real KV is stored left-aligned (positions
        0..local_step-1); unused positions sit to the right.  The per-slot
        attention mask hides those unused positions from every other slot.

        Before each step:
          sa_l.keys = sa_k_buf[li][:, :, :max_write, :]   (a view, no copy)
        After each step:
          sa_k_buf[li][i, :, slot_local_step[i], :] = new_k[i]   (in-place)

        CA buffers are similarly pre-allocated per slot and replaced in-place
        on slot recycling via _bootstrap_slot().

        Position-embedding correction
        ------------------------------
        MBart uses absolute learned positional embeddings keyed on cache_position.
        All slots share one cache_position = max_write, so shorter slots receive
        the wrong PE.  We pre-correct their input embeddings:

            tok_embeds[i] += pos_weight[local_step[i]+offset] - pos_weight[max_write+offset]

        The decoder then adds pos_weight[max_write+offset], which cancels, leaving
        the correct local position for each slot.
        """
        n_slots  = self.decode_batch
        BOS      = self.processor.tokenizer.bos_token_id
        EOS      = self.processor.tokenizer.eos_token_id
        MAX_TOKS = 4096  # MBart pos-emb table has 4096 positions (0..4095)

        n_total = len(enc_tensors)
        results  : list[str] = [''] * n_total
        page_queue = list(range(n_total))

        def pop_enc() -> tuple[int, torch.Tensor]:
            idx = page_queue.pop(0)
            return idx, enc_tensors[idx].to(self.device, torch.float16)

        # ── Initialise slots ──────────────────────────────────────────────────
        n_init          = min(n_slots, n_total)
        slot_orig       : list[int]           = []
        slot_toks       : list[list[int]]     = []
        slot_done       : list[bool]          = []
        slot_local_step : list[int]           = []  # valid SA KV positions per slot
        enc_parts       : list[torch.Tensor]  = []

        for _ in range(n_init):
            oi, et = pop_enc()
            slot_orig.append(oi);  slot_toks.append([])
            slot_done.append(False);  slot_local_step.append(0)
            enc_parts.append(et)

        enc_hs  = torch.cat(enc_parts, dim=0)  # (n_init, S, H)
        dec_ids = torch.full((n_init, 1), BOS, dtype=torch.long, device=self.device)

        # Positional embedding state (MBartForCausalLM → MBartDecoderWrapper → MBartDecoder)
        _mbart     = self.model.decoder.model.decoder
        pos_weight = _mbart.embed_positions.weight   # (max_pos + offset, hidden)
        pos_offset = _mbart.embed_positions.offset   # = 2
        max_pos    = pos_weight.shape[0] - pos_offset - 1  # = 4095

        # Pre-allocated KV buffers — dimensions known after first forward pass.
        # sa_k_buf[li] : (n_init, H, MAX_TOKS, D)   — self-attention, right-padded
        # ca_k_buf[li] : (n_init, H, enc_len, D)    — cross-attention, one row per slot
        sa_k_buf : list[torch.Tensor | None] | None = None
        sa_v_buf : list[torch.Tensor | None] | None = None
        ca_k_buf : list[torch.Tensor | None] | None = None
        ca_v_buf : list[torch.Tensor | None] | None = None
        n_layers : int = 0
        ref_past_kv = None  # EncoderDecoderCache; layer tensors swapped each step

        # ── Main decode loop ──────────────────────────────────────────────────
        while not (all(slot_done) and not page_queue):

            # ── Build inputs for this step ────────────────────────────────────
            if sa_k_buf is None:
                # First step: BOS, no past KV — position correction not needed.
                past_kv    = None
                fwd_kwargs : dict = dict(decoder_input_ids=dec_ids)
            else:
                max_write = max(slot_local_step)  # real KV positions to expose

                # Point each layer's KV at the appropriate slice of our buffers (no copy)
                sa = ref_past_kv.self_attention_cache
                ca = ref_past_kv.cross_attention_cache
                for li in range(n_layers):
                    if sa_k_buf[li] is None:
                        continue
                    sa.layers[li].keys   = sa_k_buf[li][:, :, :max_write, :]
                    sa.layers[li].values = sa_v_buf[li][:, :, :max_write, :]
                    ca.layers[li].keys   = ca_k_buf[li]
                    ca.layers[li].values = ca_v_buf[li]

                # Position-corrected input embeddings
                lookup     = min(max_write, max_pos)
                tok_embeds = _mbart.embed_tokens(dec_ids)         # (n_init, 1, hidden)
                wrong_pe   = pos_weight[lookup + pos_offset]      # (hidden,)
                for i in range(n_init):
                    loc = min(slot_local_step[i], max_pos)
                    if loc != lookup:
                        tok_embeds[i, 0] += (
                            pos_weight[loc + pos_offset] - wrong_pe
                        ).to(tok_embeds.dtype)

                cache_pos  = torch.tensor([lookup], dtype=torch.long, device=self.device)
                # Only pass a custom mask when active (non-done) slots have divergent
                # local steps (i.e. during slot replacement).  Done-slot divergence
                # doesn't need masking — their outputs are discarded — and passing an
                # explicit mask changes the model's internal code path, producing a
                # spurious FP16 diff for the still-active slots.
                needs_mask = any(
                    slot_local_step[i] != max_write
                    for i in range(n_init)
                    if not slot_done[i]
                )
                attn_mask  = (
                    self._make_decoder_attn_mask(slot_local_step, max_write, self.device)
                    if needs_mask else None
                )
                fwd_kwargs = dict(
                    decoder_inputs_embeds  = tok_embeds,
                    decoder_attention_mask = attn_mask,
                    cache_position         = cache_pos,
                )
                past_kv = ref_past_kv

            # ── Forward pass ──────────────────────────────────────────────────
            with torch.no_grad():
                out = self.model(
                    encoder_outputs=BaseModelOutput(last_hidden_state=enc_hs),
                    past_key_values=past_kv,
                    use_cache=True,
                    return_dict=True,
                    **fwd_kwargs,
                )

            next_toks = out.logits[:, -1, :].argmax(dim=-1)  # (n_init,)
            out_kv    = out.past_key_values

            # ── Initialise buffers (first pass) or write new KV position ──────
            if sa_k_buf is None:
                # Allocate fixed-size buffers and copy BOS KV into position 0.
                n_layers = len(out_kv.self_attention_cache.layers)
                sa_k_buf = [None] * n_layers;  sa_v_buf = [None] * n_layers
                ca_k_buf = [None] * n_layers;  ca_v_buf = [None] * n_layers

                for li in range(n_layers):
                    sa_l = out_kv.self_attention_cache.layers[li]
                    ca_l = out_kv.cross_attention_cache.layers[li]
                    if sa_l.keys is None:
                        continue
                    H       = sa_l.keys.shape[1]
                    D       = sa_l.keys.shape[3]
                    enc_len = ca_l.keys.shape[2]
                    dt      = sa_l.keys.dtype

                    bk  = torch.zeros(n_init, H, MAX_TOKS, D, dtype=dt, device=self.device)
                    bv  = torch.zeros(n_init, H, MAX_TOKS, D, dtype=dt, device=self.device)
                    bck = torch.zeros(n_init, H, enc_len,  D, dtype=dt, device=self.device)
                    bcv = torch.zeros(n_init, H, enc_len,  D, dtype=dt, device=self.device)

                    bk[:, :, 0, :] = sa_l.keys  [:, :, 0, :]  # BOS SA KV → pos 0
                    bv[:, :, 0, :] = sa_l.values[:, :, 0, :]
                    bck[:]         = ca_l.keys                  # full CA KV per slot
                    bcv[:]         = ca_l.values

                    sa_k_buf[li] = bk;  sa_v_buf[li] = bv
                    ca_k_buf[li] = bck; ca_v_buf[li] = bcv

                ref_past_kv = out_kv
                # Lock CA: model will reuse buffered values instead of recomputing
                for li in range(n_layers):
                    ref_past_kv.is_updated[li] = True

                for i in range(n_init):
                    slot_local_step[i] = 1  # BOS at pos 0; next write at pos 1

            else:
                # Write the newly generated SA KV position into the buffers in-place.
                # DynamicLayer.update() cat'd new_k onto the exposed slice, so the new
                # position is always at index max_write in out_kv.
                sa = out_kv.self_attention_cache
                for li in range(n_layers):
                    if sa_k_buf[li] is None:
                        continue
                    sa_l = sa.layers[li]
                    for i in range(n_init):
                        wp = slot_local_step[i]
                        if wp < MAX_TOKS:
                            sa_k_buf[li][i, :, wp, :] = sa_l.keys  [i, :, max_write, :]
                            sa_v_buf[li][i, :, wp, :] = sa_l.values[i, :, max_write, :]
                for i in range(n_init):
                    if not slot_done[i]:
                        slot_local_step[i] += 1

            # Discard output KV — pre-allocated buffers are the source of truth.
            del out_kv, out

            # ── Token bookkeeping & slot replacement ──────────────────────────
            new_enc = [enc_hs[i : i + 1] for i in range(n_init)]
            new_dec = list(next_toks.unsqueeze(1))  # list of (1,) tensors

            for i in range(n_init):
                tok = int(next_toks[i])

                if not slot_done[i]:
                    slot_toks[i].append(tok)

                    # Per-slot repetition stopping (mirrors _RepetitionStop in static.py)
                    ng = 32
                    if len(slot_toks[i]) >= 2 * ng:
                        tail = slot_toks[i][-2 * ng:]
                        rep  = sum(a == b for a, b in zip(tail[:ng], tail[ng:])) / ng
                        if rep > 0.75:
                            tok = EOS  # force stop

                    if tok == EOS or len(slot_toks[i]) >= MAX_TOKS:
                        results[slot_orig[i]] = self.processor.tokenizer.decode(
                            slot_toks[i], skip_special_tokens=True
                        )
                        slot_done[i] = True

                if slot_done[i] and page_queue:
                    # Recycle slot: bootstrap the next page from the queue.
                    oi, et    = pop_enc()
                    ftok, bkv = self._bootstrap_slot(et)

                    for li in range(n_layers):
                        if sa_k_buf[li] is None:
                            continue
                        sa_b = bkv.self_attention_cache.layers[li]
                        ca_b = bkv.cross_attention_cache.layers[li]
                        if sa_b.keys is None:
                            continue
                        # SA: write BOS KV at position 0 (stale positions hidden by mask)
                        sa_k_buf[li][i, :, 0, :] = sa_b.keys  [0, :, 0, :]
                        sa_v_buf[li][i, :, 0, :] = sa_b.values[0, :, 0, :]
                        # CA: replace this slot's encoder cross-attention
                        ca_k_buf[li][i] = ca_b.keys  [0]
                        ca_v_buf[li][i] = ca_b.values[0]

                    slot_orig[i]       = oi
                    slot_toks[i]       = [ftok] if ftok != EOS else []
                    slot_done[i]       = (ftok == EOS)
                    slot_local_step[i] = 1  # BOS at pos 0; next write at pos 1
                    new_enc[i]         = et
                    new_dec[i]         = torch.tensor([ftok], dtype=torch.long, device=self.device)
                    if slot_done[i]:
                        results[oi] = ''

                elif slot_done[i]:
                    # Queue exhausted; keep slot alive with EOS to maintain batch shape.
                    new_dec[i] = torch.full((1,), EOS, dtype=torch.long, device=self.device)

            enc_hs  = torch.cat(new_enc, dim=0)
            dec_ids = torch.stack(new_dec)  # (n_init, 1)

        return results

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def convert_images(self, images: list[Image.Image]) -> list[str]:
        """
        Convert a list of page images to markdown strings (order preserved).
        Uses encode-first + complexity-sorted queue + continuous batching.
        """
        if not images:
            return []

        enc_tensors = self._encode_all(images)

        # Sort by complexity so the queue feeds like-sized pages to slots
        order = sorted(range(len(images)), key=lambda i: self._complexity(enc_tensors[i]))
        sorted_enc = [enc_tensors[j] for j in order]

        sorted_results = self._decode_continuous(sorted_enc)

        # Restore original page order
        results: list[str] = [''] * len(images)
        for rank, orig_idx in enumerate(order):
            results[orig_idx] = sorted_results[rank]
        return results

    def convert_pdf(self, pdf_path: str | Path) -> str:
        """Convert a single PDF to a markdown string (pages joined by blank lines)."""
        images = self._render_pdf(pdf_path)
        pages  = self.convert_images(images)
        return "\n\n".join(p for p in pages if p)

    def convert_pdfs(
        self,
        pdf_paths: list[str | Path],
        *,
        progress: bool = True,
    ) -> dict[str, str]:
        """
        Convert multiple PDFs.  All pages are pooled into a single global
        queue, sorted by complexity, and decoded together – maximising GPU
        utilisation when page-content varies across PDFs.

        Returns {pdf_path_str: markdown_string}.
        """
        if not pdf_paths:
            return {}

        # (pdf_idx, page_idx, image)
        all_pages: list[tuple[int, int, Image.Image]] = []
        for pdf_idx, path in enumerate(pdf_paths):
            try:
                imgs = self._render_pdf(path)
            except Exception as exc:
                log.warning("Could not render %s: %s", path, exc)
                imgs = []
            for page_idx, img in enumerate(imgs):
                all_pages.append((pdf_idx, page_idx, img))

        if not all_pages:
            return {str(p): "" for p in pdf_paths}

        if progress:
            log.info("Encoding %d pages from %d PDFs …", len(all_pages), len(pdf_paths))

        images      = [img for _, _, img in all_pages]
        enc_tensors = self._encode_all(images)

        # Sort globally by complexity, feed sorted queue to continuous batcher
        order = sorted(range(len(images)), key=lambda i: self._complexity(enc_tensors[i]))
        sorted_enc = [enc_tensors[j] for j in order]

        if progress:
            log.info("Decoding %d pages via continuous batching …", len(sorted_enc))
        sorted_results = self._decode_continuous(sorted_enc)

        flat_results: list[str] = [''] * len(images)
        for rank, orig_idx in enumerate(order):
            flat_results[orig_idx] = sorted_results[rank]

        # Reassemble per-PDF, sorted by page index
        per_pdf: dict[int, list[tuple[int, str]]] = {}
        for i, (pdf_idx, page_idx, _) in enumerate(all_pages):
            per_pdf.setdefault(pdf_idx, []).append((page_idx, flat_results[i] or ""))

        return {
            str(pdf_paths[pdf_idx]): "\n\n".join(
                seq for _, seq in sorted(pages)
            )
            for pdf_idx, pages in per_pdf.items()
        }
