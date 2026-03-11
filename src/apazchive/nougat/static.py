"""
static.py – PDF → Markdown via facebook/nougat-base, static batching.

Optimisation strategy
---------------------
Autoregressive generation cost is dominated by the *longest* sequence in a
batch.  The vision encoder (Swin-T) is cheap and fully parallel, so we run it
ahead of time in large batches, then sort every page across *all* queued PDFs
by enc_max (the maximum L2-norm of the encoder output tokens, which correlates
r=0.72 with output token count) and fill decode batches with like-sized pages.
This minimises padding waste in the decoder without needing ground-truth lengths.

Usage
-----
    from apazchive.nougat.static import NougatConverter

    conv = NougatConverter(device="cuda:1")           # load once

    # One PDF
    markdown = conv.convert_pdf("paper.pdf")

    # Many PDFs – pages pooled into a single sorted global queue
    results = conv.convert_pdfs(["a.pdf", "b.pdf"])   # {path: markdown, …}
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

    def _decode_batch(self, enc_tensors: list[torch.Tensor]) -> list[str]:
        """Decode a batch of pre-computed encoder outputs to markdown strings."""
        lhs = torch.cat(enc_tensors, dim=0).to(self.device, torch.float16)
        enc_out = BaseModelOutput(last_hidden_state=lhs)
        stopping = StoppingCriteriaList([_RepetitionStop()])
        with torch.no_grad():
            out = self.model.generate(
                encoder_outputs=enc_out,
                min_length=1,
                max_new_tokens=3000,
                bad_words_ids=[[self.processor.tokenizer.unk_token_id]],
                stopping_criteria=stopping,
            )
        seqs = self.processor.batch_decode(out, skip_special_tokens=True)
        del lhs, enc_out, out
        torch.cuda.empty_cache()
        return seqs

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def convert_images(self, images: list[Image.Image]) -> list[str]:
        """
        Convert a list of page images to markdown strings (order preserved).
        Uses encode-first + complexity-sorted decode batches.
        """
        if not images:
            return []

        enc_tensors = self._encode_all(images)

        # Sort by complexity so each decode batch contains like-sized pages
        order = sorted(range(len(images)), key=lambda i: self._complexity(enc_tensors[i]))

        results: list[str | None] = [None] * len(images)
        for i in range(0, len(order), self.decode_batch):
            chunk = order[i : i + self.decode_batch]
            seqs  = self._decode_batch([enc_tensors[j] for j in chunk])
            for orig_idx, seq in zip(chunk, seqs):
                results[orig_idx] = seq

        return results  # type: ignore[return-value]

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

        # Sort globally by complexity
        order = sorted(range(len(images)), key=lambda i: self._complexity(enc_tensors[i]))

        flat_results: list[str | None] = [None] * len(images)
        n_batches = (len(order) + self.decode_batch - 1) // self.decode_batch
        for b, i in enumerate(range(0, len(order), self.decode_batch)):
            chunk = order[i : i + self.decode_batch]
            if progress:
                log.info("Decoding batch %d/%d (%d pages) …", b + 1, n_batches, len(chunk))
            seqs = self._decode_batch([enc_tensors[j] for j in chunk])
            for orig_idx, seq in zip(chunk, seqs):
                flat_results[orig_idx] = seq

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
