"""
pipeline.py – Multi-threaded arXiv paper download pipeline.
"""

from __future__ import annotations

import os
import queue
import tempfile
import threading
from datetime import datetime, timedelta

import arxiv
import requests

from apazchive.html import fetch_html, html_to_markdown

# ML-relevant categories
CATEGORIES = ["cs.LG", "cs.AI", "cs.CV", "cs.CL", "cs.NE", "stat.ML"]

PAPERS_DIR  = "papers"
MAX_WORKERS = 20

# ---------------------------------------------------------------------------
# Nougat PDF fallback (lazy-loaded, GPU-serialised)
# ---------------------------------------------------------------------------

_nougat_init_lock = threading.Lock()   # guards one-time model load
_nougat_gpu_lock  = threading.Lock()   # serialises GPU conversion calls
_nougat_conv = None                    # NougatConverter instance, created on first use


def _get_nougat():
    """Return the shared NougatConverter, loading it on first call."""
    global _nougat_conv
    with _nougat_init_lock:
        if _nougat_conv is None:
            from apazchive.nougat.cb import NougatConverter
            _nougat_conv = NougatConverter()
    return _nougat_conv


def _fetch_pdf(paper_id: str, dest: str) -> None:
    url = f"https://arxiv.org/pdf/{paper_id}"
    resp = requests.get(url, timeout=120, stream=True)
    resp.raise_for_status()
    with open(dest, "wb") as f:
        for chunk in resp.iter_content(65536):
            f.write(chunk)


# ---------------------------------------------------------------------------
# Per-paper processing
# ---------------------------------------------------------------------------

def process_paper(paper, papers_dir, dl_lock, skip_lock, print_lock, verbose, inline_refs, skip_nougat=False):
    paper_id = paper.entry_id.split("/")[-1]
    out_path = os.path.join(papers_dir, f"{paper_id}.md")

    if os.path.exists(out_path):
        return paper_id, "skipped"

    try:
        with dl_lock:
            if verbose:
                with print_lock:
                    print(f"  GET https://arxiv.org/html/{paper_id}")
            html = fetch_html(paper_id)
        md = html_to_markdown(html, inline_refs=inline_refs)
        with open(out_path, "w") as f:
            f.write(md)
        return paper_id, "ok"
    except ValueError as e:
        if "no HTML version available" not in str(e):
            with skip_lock:
                with open(os.path.join(papers_dir, "skipped.txt"), "a") as f:
                    f.write(f"{paper_id}: {e}\n")
            return paper_id, f"skipped: {e}"
        # Fall through to PDF conversion below.
    except Exception as e:
        with skip_lock:
            with open(os.path.join(papers_dir, "skipped.txt"), "a") as f:
                f.write(f"{paper_id}: {e}\n")
        return paper_id, f"skipped: {e}"

    # HTML unavailable — skip or convert PDF via nougat.
    if skip_nougat:
        with skip_lock:
            with open(os.path.join(papers_dir, "skipped.txt"), "a") as f:
                f.write(f"{paper_id}: no HTML version available\n")
        return paper_id, "skipped: no HTML version available"

    pdf_fd, pdf_path = tempfile.mkstemp(suffix=".pdf", prefix=f"apazchive_{paper_id}_")
    os.close(pdf_fd)
    try:
        with dl_lock:
            if verbose:
                with print_lock:
                    print(f"  GET https://arxiv.org/pdf/{paper_id}")
            _fetch_pdf(paper_id, pdf_path)
        # GPU conversion is serialised: only one thread converts at a time.
        with _nougat_gpu_lock:
            conv = _get_nougat()
            md   = conv.convert_pdf(pdf_path)
        if not md.strip():
            raise ValueError("nougat produced empty output")
        with open(out_path, "w") as f:
            f.write(md)
        return paper_id, "ok (pdf)"
    except Exception as e:
        with skip_lock:
            with open(os.path.join(papers_dir, "skipped.txt"), "a") as f:
                f.write(f"{paper_id}: {e}\n")
        return paper_id, f"skipped: {e}"
    finally:
        os.remove(pdf_path)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run(
    limit: int | None = None,
    verbose: bool = False,
    inline_refs: bool = True,
    papers_dir: str = PAPERS_DIR,
    max_workers: int = MAX_WORKERS,
    skip_nougat: bool = False,
):
    os.makedirs(papers_dir, exist_ok=True)

    print_lock = threading.Lock()
    skip_lock  = threading.Lock()
    dl_lock    = threading.Semaphore(1)
    work_q     = queue.Queue(maxsize=max_workers * 2)
    done_count = 0
    done_lock  = threading.Lock()

    query = " OR ".join(f"cat:{cat}" for cat in CATEGORIES)
    three_months_ago = datetime.now() - timedelta(days=90)
    search = arxiv.Search(
        query=query,
        max_results=float("inf"),
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending,
    )
    client = arxiv.Client(page_size=100, delay_seconds=3, num_retries=5)

    def worker():
        nonlocal done_count
        while True:
            paper = work_q.get()
            if paper is None:
                work_q.task_done()
                break
            paper_id, status = process_paper(
                paper, papers_dir, dl_lock, skip_lock, print_lock, verbose, inline_refs, skip_nougat
            )
            work_q.task_done()
            with done_lock:
                done_count += 1
            if not status.startswith("skipped"):
                with print_lock:
                    print(f"{paper_id}: {status}")

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(max_workers)]
    for t in threads:
        t.start()

    if verbose:
        print(f"Fetching metadata: {query}")
    submitted = 0
    for result in client.results(search):
        if verbose:
            print(f"Got result: {result.entry_id} — {result.title}")
        if result.published < three_months_ago.replace(tzinfo=result.published.tzinfo):
            break
        work_q.put(result)
        submitted += 1
        if limit and submitted >= limit:
            break

    print(f"Fetched {submitted} papers, waiting for downloads...")
    for _ in threads:
        work_q.put(None)
    for t in threads:
        t.join()
    print(f"Done. Processed {done_count} papers.")
