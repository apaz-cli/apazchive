"""
pipeline.py – Multi-threaded arXiv paper download pipeline.
"""

from __future__ import annotations

import os
import queue
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta

import arxiv
import requests

from apazchive.html import fetch_html, html_to_markdown

# ML-relevant categories
CATEGORIES = ["cs.LG", "cs.AI", "cs.CV", "cs.CL", "cs.NE", "stat.ML"]

PAPERS_DIR  = "papers"
MAX_WORKERS = 20

# ---------------------------------------------------------------------------
# OAI-PMH harvesting
# ---------------------------------------------------------------------------

OAI_PMH_BASE  = "https://oaipmh.arxiv.org/oai"
OAI_PMH_DELAY = 3  # seconds between paginated requests (arxiv policy)

# Map category names to OAI-PMH set specs
_OAI_SETS = {
    "cs.LG": "cs:cs:LG",
    "cs.AI": "cs:cs:AI",
    "cs.CV": "cs:cs:CV",
    "cs.CL": "cs:cs:CL",
    "cs.NE": "cs:cs:NE",
    "stat.ML": "stat:stat:ML",
}

_OAI_NS = {
    "oai":   "http://www.openarchives.org/OAI/2.0/",
    "arxiv": "http://arxiv.org/OAI/arXiv/",
}


def _oai_pmh_papers(categories, from_date, limit=None, verbose=False):
    """Yield arXiv paper IDs via OAI-PMH for the given categories and start date."""
    seen  = set()
    count = 0
    from_str = from_date.strftime("%Y-%m-%d")

    for cat in categories:
        set_spec = _OAI_SETS.get(cat)
        if set_spec is None:
            print(f"Warning: no OAI-PMH set known for category {cat!r}, skipping")
            continue

        params: dict = {
            "verb": "ListRecords",
            "metadataPrefix": "arXiv",
            "set": set_spec,
            "from": from_str,
        }

        while True:
            if verbose:
                print(f"  OAI-PMH {params}")
            resp = requests.get(OAI_PMH_BASE, params=params, timeout=60)
            resp.raise_for_status()

            root = ET.fromstring(resp.text)

            error = root.find("oai:error", _OAI_NS)
            if error is not None:
                code = error.get("code", "")
                msg  = (error.text or "").strip()
                if code == "noRecordsMatch":
                    break
                raise RuntimeError(f"OAI-PMH error [{code}]: {msg}")

            for record in root.findall(".//oai:record", _OAI_NS):
                header = record.find("oai:header", _OAI_NS)
                if header is None or header.get("status") == "deleted":
                    continue
                id_el = header.find("oai:identifier", _OAI_NS)
                if id_el is None:
                    continue
                # identifier format: oai:arXiv.org:PAPER_ID
                paper_id = id_el.text.split(":")[-1]
                if paper_id in seen:
                    continue
                seen.add(paper_id)
                yield paper_id
                count += 1
                if limit and count >= limit:
                    return

            token_el = root.find(".//oai:resumptionToken", _OAI_NS)
            if token_el is None or not (token_el.text or "").strip():
                break

            params = {"verb": "ListRecords", "resumptionToken": token_el.text.strip()}
            time.sleep(OAI_PMH_DELAY)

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

def process_paper(paper_id, papers_dir, dl_lock, skip_lock, print_lock, verbose, inline_refs, skip_nougat=False):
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
    oai_pmh: bool = False,
):
    os.makedirs(papers_dir, exist_ok=True)

    print_lock = threading.Lock()
    skip_lock  = threading.Lock()
    dl_lock    = threading.Semaphore(1)
    work_q     = queue.Queue(maxsize=max_workers * 2)
    done_count = 0
    done_lock  = threading.Lock()

    three_months_ago = datetime.now() - timedelta(days=90)

    def worker():
        nonlocal done_count
        while True:
            paper_id = work_q.get()
            if paper_id is None:
                work_q.task_done()
                break
            _, status = process_paper(
                paper_id, papers_dir, dl_lock, skip_lock, print_lock, verbose, inline_refs, skip_nougat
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

    submitted = 0
    if oai_pmh:
        if verbose:
            print(f"Fetching via OAI-PMH from {three_months_ago.date()} for: {', '.join(CATEGORIES)}")
        for paper_id in _oai_pmh_papers(CATEGORIES, three_months_ago, limit=limit, verbose=verbose):
            work_q.put(paper_id)
            submitted += 1
    else:
        query = " OR ".join(f"cat:{cat}" for cat in CATEGORIES)
        search = arxiv.Search(
            query=query,
            max_results=float("inf"),
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Descending,
        )
        client = arxiv.Client(page_size=100, delay_seconds=3, num_retries=5)
        if verbose:
            print(f"Fetching metadata: {query}")
        for result in client.results(search):
            if verbose:
                print(f"Got result: {result.entry_id} — {result.title}")
            if result.published < three_months_ago.replace(tzinfo=result.published.tzinfo):
                break
            work_q.put(result.entry_id.split("/")[-1])
            submitted += 1
            if limit and submitted >= limit:
                break

    print(f"Fetched {submitted} papers, waiting for downloads...")
    for _ in threads:
        work_q.put(None)
    for t in threads:
        t.join()
    print(f"Done. Processed {done_count} papers.")
