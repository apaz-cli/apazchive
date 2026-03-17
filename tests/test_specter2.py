"""
test_specter2.py – Integration tests for SPECTER2 semantic filtering.

Covers:
  1. Embedding sanity (shape, L2 norm, relevance ordering)
  2. Threshold mode: pipeline with --query / --min-similarity
  3. Ranking mode:   pipeline with --query / --top-n

All tests hit the real SPECTER2 model (downloaded on first run) and the real
arXiv OAI-PMH endpoint.  Set APAZCHIVE_DEVICE=cpu to run without a GPU.

Run:
    pytest tests/test_specter2.py -v -s
    python tests/test_specter2.py
"""

from __future__ import annotations

import os
from datetime import date, timedelta

import numpy as np
import pytest

from apazchive.pipeline import _embed_papers, _embed_query, run

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DEVICE     = os.environ.get("APAZCHIVE_DEVICE", "cpu")
QUERY      = "sparse autoencoders for mechanistic interpretability in language models"
SINCE_DATE = date.today() - timedelta(days=14)   # narrow window → fast

PAPERS_DIR_THRESHOLD = "/tmp/apazchive_test_specter2_threshold"
PAPERS_DIR_RANKING   = "/tmp/apazchive_test_specter2_ranking"

# SPECTER2 base hidden size (BERT-base architecture)
HIDDEN_DIM = 768

# Separator used when formatting embed inputs; matches BERT tokenizer sep_token
SEP = " [SEP] "


# ---------------------------------------------------------------------------
# 1. Embedding sanity tests
# ---------------------------------------------------------------------------

def test_embed_query_shape_and_norm():
    """_embed_query returns a 1-D unit vector of the correct dimension."""
    vec = _embed_query(QUERY, DEVICE)

    assert isinstance(vec, np.ndarray),          "expected numpy array"
    assert vec.ndim == 1,                        f"expected 1-D, got shape {vec.shape}"
    assert vec.shape[0] == HIDDEN_DIM,           f"expected dim {HIDDEN_DIM}, got {vec.shape[0]}"

    norm = float(np.linalg.norm(vec))
    assert abs(norm - 1.0) < 1e-4,              f"expected L2 norm ≈ 1.0, got {norm:.6f}"


def test_embed_papers_shape_and_norms():
    """_embed_papers returns an (N, D) array of unit vectors."""
    texts = [
        "Scaling and evaluating sparse autoencoders" + SEP +
        "We train sparse autoencoders on language model activations and evaluate "
        "the resulting features for interpretability.",

        "Attention Is All You Need" + SEP +
        "The dominant sequence transduction models are based on complex recurrent "
        "or convolutional neural networks. We propose the Transformer architecture.",
    ]
    vecs = _embed_papers(texts, DEVICE, batch_size=2)

    assert isinstance(vecs, np.ndarray),         "expected numpy array"
    assert vecs.shape == (len(texts), HIDDEN_DIM), \
        f"expected shape ({len(texts)}, {HIDDEN_DIM}), got {vecs.shape}"

    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-4),  f"row norms not ≈ 1: {norms}"


def test_relevant_paper_scores_higher_than_irrelevant():
    """
    A paper closely related to the query should have a higher cosine similarity
    than one from a completely different domain.
    """
    relevant_text = (
        "Towards Monosemanticity: Decomposing Language Models With Dictionary Learning" + SEP +
        "We use sparse autoencoders to find interpretable features in a one-layer "
        "transformer, showing that individual neurons respond to multiple unrelated "
        "concepts and that sparser dictionaries yield more monosemantic features."
    )
    irrelevant_text = (
        "Highly Accurate Protein Structure Prediction With AlphaFold" + SEP +
        "Proteins are essential to life, and understanding their structure is key "
        "to understanding their function. AlphaFold predicts protein 3D structure "
        "from sequence with unprecedented accuracy."
    )

    query_vec  = _embed_query(QUERY, DEVICE)
    paper_vecs = _embed_papers([relevant_text, irrelevant_text], DEVICE, batch_size=2)
    scores     = paper_vecs @ query_vec   # cosine similarity (both L2-normed)

    assert scores[0] > scores[1], (
        f"Expected relevant paper (score={scores[0]:.4f}) to rank above "
        f"irrelevant paper (score={scores[1]:.4f}) for query: '{QUERY}'"
    )


def test_single_paper_embed_matches_batch():
    """Embedding one paper alone should match the result from a larger batch."""
    text_a = "Sparse Autoencoders Find Interpretable Features" + SEP + "We find features."
    text_b = "Some Other Paper" + SEP + "Unrelated content."

    vec_single = _embed_papers([text_a], DEVICE, batch_size=1)[0]
    vec_batch  = _embed_papers([text_a, text_b], DEVICE, batch_size=2)[0]

    assert np.allclose(vec_single, vec_batch, atol=1e-3), (
        "Single-paper embedding diverged from batch embedding "
        f"(max diff={np.abs(vec_single - vec_batch).max():.6f})"
    )


# ---------------------------------------------------------------------------
# 2. Threshold mode — end-to-end pipeline
# ---------------------------------------------------------------------------

def test_threshold_mode_pipeline():
    """
    Threshold mode: papers above min_similarity are downloaded.
    With a low threshold (0.5) and a broad ML query we expect at least one hit
    in a 14-day window.
    """
    os.makedirs(PAPERS_DIR_THRESHOLD, exist_ok=True)

    run(
        created_since=SINCE_DATE,
        limit=20,           # cap OAI-PMH records scanned
        papers_dir=PAPERS_DIR_THRESHOLD,
        query=QUERY,
        min_similarity=0.5, # permissive — we just want to confirm the path runs
        device=DEVICE,
        batch_size=8,
        verbose=True,
    )

    md_files = [f for f in os.listdir(PAPERS_DIR_THRESHOLD) if f.endswith(".md")]
    assert len(md_files) >= 1, (
        "Threshold mode produced no downloaded papers — either the similarity "
        "threshold is too strict or OAI-PMH returned no records for the window."
    )

    # Each file should be non-empty markdown
    for fname in md_files:
        path = os.path.join(PAPERS_DIR_THRESHOLD, fname)
        with open(path, encoding="utf-8") as f:
            content = f.read()
        assert content.strip(),                       f"{fname} is empty"
        assert any(l.startswith("#") for l in content.splitlines()), \
            f"{fname} has no markdown heading"


# ---------------------------------------------------------------------------
# 3. Ranking mode — end-to-end pipeline
# ---------------------------------------------------------------------------

def test_ranking_mode_pipeline():
    """
    Ranking mode: score all candidates, download top-N.
    We ask for top-3; we expect exactly min(3, available) papers to be downloaded.
    """
    TOP_N = 3
    os.makedirs(PAPERS_DIR_RANKING, exist_ok=True)

    run(
        created_since=SINCE_DATE,
        papers_dir=PAPERS_DIR_RANKING,
        query=QUERY,
        top_n=TOP_N,
        device=DEVICE,
        batch_size=8,
        verbose=True,
    )

    md_files = [f for f in os.listdir(PAPERS_DIR_RANKING) if f.endswith(".md")]
    assert 1 <= len(md_files) <= TOP_N, (
        f"Expected 1–{TOP_N} downloaded papers, got {len(md_files)}"
    )

    for fname in md_files:
        path = os.path.join(PAPERS_DIR_RANKING, fname)
        with open(path, encoding="utf-8") as f:
            content = f.read()
        assert content.strip(),                       f"{fname} is empty"
        assert any(l.startswith("#") for l in content.splitlines()), \
            f"{fname} has no markdown heading"


# ---------------------------------------------------------------------------
# 4. No SPECTER2 load without --query
# ---------------------------------------------------------------------------

def test_no_specter2_without_query():
    """
    When no query is given, the SPECTER2 model should not be loaded.
    We verify by checking the module-level globals before the call.
    """
    import apazchive.pipeline as pl

    # Reset to simulate fresh state (avoids cross-test contamination)
    original_model     = pl._specter2_model
    original_tokenizer = pl._specter2_tokenizer
    pl._specter2_model     = None
    pl._specter2_tokenizer = None

    try:
        # run() with no query and limit=0 so it returns immediately
        run(
            created_since=SINCE_DATE,
            limit=0,
            papers_dir="/tmp/apazchive_test_no_specter2",
            query=None,
            verbose=False,
        )
        assert pl._specter2_model is None, \
            "SPECTER2 model was loaded even though no --query was given"
    finally:
        # Restore whatever was there before (may have been loaded by earlier tests)
        pl._specter2_model     = original_model
        pl._specter2_tokenizer = original_tokenizer


# ---------------------------------------------------------------------------
# Standalone runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== 1. Embed query shape/norm ===")
    test_embed_query_shape_and_norm()
    print("  PASS")

    print("=== 2. Embed papers shape/norms ===")
    test_embed_papers_shape_and_norms()
    print("  PASS")

    print("=== 3. Relevance ordering ===")
    test_relevant_paper_scores_higher_than_irrelevant()
    print("  PASS")

    print("=== 4. Single vs batch consistency ===")
    test_single_paper_embed_matches_batch()
    print("  PASS")

    print("=== 5. Threshold mode pipeline ===")
    test_threshold_mode_pipeline()
    print("  PASS")

    print("=== 6. Ranking mode pipeline ===")
    test_ranking_mode_pipeline()
    print("  PASS")

    print("=== 7. No SPECTER2 without query ===")
    test_no_specter2_without_query()
    print("  PASS")

    print("\nAll checks passed.")
