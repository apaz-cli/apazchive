"""
test_pipeline.py – Integration test for the arXiv download pipeline.

Downloads 100 recent ML papers to /tmp/apazchive_test/ and verifies that
every single one produced a valid paper.md. A PDF is always available on
arXiv, so 100% coverage is expected: HTML papers are converted directly,
HTML-less papers fall back to nougat PDF conversion.

Run:
    pytest tests/test_pipeline.py -v -s
    python tests/test_pipeline.py
"""

from __future__ import annotations

import os
import sys

from apazchive.pipeline import run

PAPERS_DIR = "/tmp/apazchive_test"
N_PAPERS   = 100


def _verify_paper(paper_id: str, md_path: str) -> str | None:
    """
    Verify one <paper_id>.md. Returns an error string on failure, None on success.
    """
    if not os.path.exists(md_path):
        return f"{paper_id}.md missing"

    try:
        with open(md_path, encoding="utf-8") as f:
            content = f.read()
    except UnicodeDecodeError as e:
        return f"invalid UTF-8: {e}"

    if not content.strip():
        return "paper.md is empty"

    if len(content) < 200:
        return f"suspiciously short ({len(content)} chars)"

    if not any(line.startswith("#") for line in content.splitlines()):
        return "no markdown heading found"

    return None


def test_download_pipeline():
    os.makedirs(PAPERS_DIR, exist_ok=True)

    run(limit=N_PAPERS, verbose=False, inline_refs=True, papers_dir=PAPERS_DIR)

    try:
        entries = os.listdir(PAPERS_DIR)
    except FileNotFoundError:
        assert False, f"Output directory {PAPERS_DIR} was not created"

    md_files = sorted(e for e in entries if e.endswith(".md") and e != "skipped.md")

    assert len(md_files) == N_PAPERS, (
        f"Expected {N_PAPERS} markdown files, found {len(md_files)}"
    )

    failures = []
    for filename in md_files:
        paper_id = filename[:-3]  # strip .md
        md_path = os.path.join(PAPERS_DIR, filename)
        err = _verify_paper(paper_id, md_path)
        if err:
            failures.append((paper_id, err))

    n_ok   = N_PAPERS - len(failures)
    n_fail = len(failures)
    print(f"\nResults: {n_ok}/{N_PAPERS} ok, {n_fail} failed")

    if failures:
        print(f"\nFailed papers:")
        for pid, err in failures:
            print(f"  {pid}: {err}")

    assert not failures, f"{n_fail}/{N_PAPERS} paper(s) failed"


if __name__ == "__main__":
    test_download_pipeline()
    print("All checks passed.")
