"""
pipeline.py – Multi-threaded arXiv paper download pipeline.
"""

from __future__ import annotations

import heapq
import os
import queue
import re
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta

import numpy as np
import requests
import torch

from apazchive.html import fetch_html, html_to_markdown

# ML-relevant categories (default)
CATEGORIES = ["cs.LG", "cs.AI", "cs.CV", "cs.CL", "cs.NE", "stat.ML"]

PAPERS_DIR    = "papers"
MAX_WORKERS   = 20
LOOKBACK_DAYS = 90

# ---------------------------------------------------------------------------
# OAI-PMH harvesting
# ---------------------------------------------------------------------------

OAI_PMH_BASE  = "https://oaipmh.arxiv.org/oai"
OAI_PMH_DELAY = 3  # seconds between paginated requests (arxiv policy)

_OAI_NS = {
    "oai":   "http://www.openarchives.org/OAI/2.0/",
    "arxiv": "http://arxiv.org/OAI/arXiv/",
}


def _parse_date(el) -> date | None:
    if el is None:
        return None
    try:
        return datetime.strptime(el.text.strip(), "%Y-%m-%d").date()
    except ValueError:
        return None


class _RateLimiter:
    """Serialises access and enforces a minimum interval between exits.

    Drop-in replacement for threading.Semaphore(1): use as a context manager.
    The sleep happens *inside* the held lock so the next waiter can't start
    until both the previous request finished and the cooldown elapsed.
    """
    def __init__(self, interval: float):
        self._interval  = interval
        self._lock      = threading.Lock()
        self._last_exit = 0.0

    def __enter__(self):
        self._lock.acquire()
        wait = self._interval - (time.time() - self._last_exit)
        if wait > 0:
            time.sleep(wait)
        return self

    def __exit__(self, *_):
        self._last_exit = time.time()
        self._lock.release()


_OAI_RETRY_STATUSES = {406, 429, 500, 502, 503, 504}
_OAI_RETRY_DELAYS   = [30, 60, 120]  # seconds between attempts


def _oai_get(url_or_params, timeout: int = 60) -> "requests.Response":
    """Make one OAI-PMH GET request, retrying on transient errors.

    Pass a dict for the initial request (requests will URL-encode the params).
    Pass a plain URL string when resuming with a resumption token — the token
    is already URL-encoded by the server, so embedding it verbatim in the URL
    avoids double-encoding (which causes 406 errors).

    arXiv's CDN (Fastly) returns 406 with an empty body when rate-limiting;
    we treat it like any other transient error and back off before retrying.
    """
    for attempt, delay in enumerate([0] + _OAI_RETRY_DELAYS):
        if delay:
            print(f"  OAI-PMH: waiting {delay}s before retry (attempt {attempt + 1}/{len(_OAI_RETRY_DELAYS) + 1})...")
            time.sleep(delay)
        if isinstance(url_or_params, str):
            resp = requests.get(url_or_params, timeout=timeout)
        else:
            resp = requests.get(OAI_PMH_BASE, params=url_or_params, timeout=timeout)
        if resp.ok:
            return resp
        if resp.status_code not in _OAI_RETRY_STATUSES or attempt == len(_OAI_RETRY_DELAYS):
            break

    snippet = resp.text[:300].strip().replace("\n", " ")
    raise requests.HTTPError(
        f"OAI-PMH HTTP {resp.status_code} ({resp.reason}) for {resp.url!r}: {snippet}",
        response=resp,
    )


def _parse_record(record, wanted, seen, created_since, created_until,
                  updated_since, updated_until, title_re, abstract_re, cc_only=False):
    """Validate one OAI record against all non-embedding filters.
    Returns (paper_id, title_text, abstract_text) or None.
    Mutates `seen` on success."""
    header = record.find("oai:header", _OAI_NS)
    if header is None or header.get("status") == "deleted":
        return None
    id_el = header.find("oai:identifier", _OAI_NS)
    if id_el is None:
        return None
    paper_id = id_el.text.split(":")[-1]
    if paper_id in seen:
        return None
    cats_el = record.find(".//arxiv:categories", _OAI_NS)
    if cats_el is None or not (set(cats_el.text.split()) & wanted):
        return None
    created = _parse_date(record.find(".//arxiv:created", _OAI_NS))
    if created_since is not None and created is not None and created < created_since:
        return None
    if created_until is not None and created is not None and created > created_until:
        return None
    if updated_since is not None or updated_until is not None:
        updated = _parse_date(record.find(".//arxiv:updated", _OAI_NS))
        if updated_since is not None and updated is not None and updated < updated_since:
            return None
        if updated_until is not None and updated is not None and updated > updated_until:
            return None
    if title_re is not None:
        title_el = record.find(".//arxiv:title", _OAI_NS)
        if title_el is None or not title_re.search(title_el.text or ""):
            return None
    if abstract_re is not None:
        abstract_el = record.find(".//arxiv:abstract", _OAI_NS)
        if abstract_el is None or not abstract_re.search(abstract_el.text or ""):
            return None
    if cc_only:
        license_el = record.find(".//arxiv:license", _OAI_NS)
        if license_el is None or "creativecommons.org" not in (license_el.text or ""):
            return None
    title_text    = (record.find(".//arxiv:title",    _OAI_NS).text or "").strip()
    abstract_text = (record.find(".//arxiv:abstract", _OAI_NS).text or "").strip()
    seen.add(paper_id)
    return paper_id, title_text, abstract_text


def _oai_pmh_papers(
    categories:       list[str],
    created_since:    date | None  = None,
    created_until:    date | None  = None,
    updated_since:    date | None  = None,
    updated_until:    date | None  = None,
    title_pattern:    str | None   = None,
    abstract_pattern: str | None   = None,
    limit:            int | None   = None,
    verbose:          bool         = False,
    query_embedding:  "np.ndarray | None" = None,
    min_similarity:   float        = 0.7,
    top_n:            int | None   = None,
    device:           str          = "cuda",
    batch_size:       int          = 64,
    cc_only:          bool         = False,
    papers_dir:       str | None   = None,
):
    """
    Yield arXiv paper IDs via OAI-PMH.

    Fetches each unique parent set once (e.g. one request stream for all cs.*
    categories, one for stat.*) and filters records client-side by:
      - requested categories (paper must list at least one)
      - created_since / created_until bounds on <created>
      - updated_since bound on <updated>
      - title_pattern / abstract_pattern regex (case-insensitive)
      - SPECTER2 semantic similarity (if query_embedding is provided)

    When query_embedding is set and top_n is None (threshold mode), each page
    of records is embedded and only those above min_similarity are yielded.

    When top_n is set (ranking mode), ALL matching records across ALL pages are
    scored first (OAI-PMH fetching runs in a background thread), then the top-N
    paper IDs are yielded in descending similarity order.
    NOTE: with a broad date range this may score 50k+ papers before any
    downloads begin. Memory is O(top_n) — only (score, paper_id) tuples are
    kept in a min-heap; title/abstract strings are discarded after embedding.
    """
    wanted = set(categories)
    title_re    = re.compile(title_pattern,    re.IGNORECASE) if title_pattern    else None
    abstract_re = re.compile(abstract_pattern, re.IGNORECASE) if abstract_pattern else None

    # Group by parent set (prefix before '.') to minimise request streams.
    parent_sets: dict[str, list[str]] = {}
    for cat in categories:
        parent_sets.setdefault(cat.split(".")[0], []).append(cat)

    # The OAI `from` param filters by datestamp (modification time). Use the
    # earliest relevant date so we don't miss records matching either filter.
    _ARXIV_EPOCH = date(1991, 8, 1)  # arXiv was founded August 1991
    oai_from = min(d for d in [created_since, updated_since] if d is not None) \
               if (created_since or updated_since) else None
    # If the date is before arXiv's epoch (e.g. date.min from --since-forever),
    # clear it so we omit the `from` param entirely and fetch all records.
    if oai_from is not None and oai_from < _ARXIV_EPOCH:
        oai_from = None

    use_semantic   = query_embedding is not None
    ranking_mode   = use_semantic and top_n is not None
    threshold_mode = use_semantic and top_n is None

    # ------------------------------------------------------------------
    # Helper: extract a page of pre-filtered (paper_id, embed_text) pairs
    # from a parsed OAI XML root.  Shared by both modes.
    # ------------------------------------------------------------------
    def _extract_page(root, seen: set[str], tokenizer_sep: str) -> list[tuple[str, str]]:
        """Return list of (paper_id, embed_text) for records that pass all
        non-embedding filters on this page.  Updates `seen` in-place."""
        page_records = []
        for record in root.findall(".//oai:record", _OAI_NS):
            result = _parse_record(record, wanted, seen, created_since,
                                   created_until, updated_since, updated_until, title_re, abstract_re,
                                   cc_only=cc_only)
            if result is None:
                continue
            paper_id, title_text, abstract_text = result
            if _paper_exists(papers_dir, paper_id):
                continue
            page_records.append((paper_id, title_text + tokenizer_sep + abstract_text))
        return page_records

    # ------------------------------------------------------------------
    # Ranking mode: background thread fetches all pages into page_queue.
    # Main thread consumes pages, embeds them, updates a min-heap of size
    # top_n. Yields top-N IDs in descending order after all pages done.
    # ------------------------------------------------------------------
    if ranking_mode:
        sep = _get_specter2(device)[0].sep_token

        page_queue: queue.Queue = queue.Queue(maxsize=4)
        _SENTINEL = object()

        def _fetch_all_pages():
            seen_bg: set[str] = set()
            total_candidates = 0
            done = False
            for parent, cats in parent_sets.items():
                if done:
                    break
                if verbose:
                    print(f"  OAI-PMH: fetching set '{parent}' (filtering for: {', '.join(cats)})")

                params: dict = {
                    "verb":           "ListRecords",
                    "metadataPrefix": "arXiv",
                    "set":            parent,
                }
                if oai_from:
                    params["from"] = oai_from.strftime("%Y-%m-%d")

                while True:
                    if verbose:
                        print(f"  OAI-PMH request: {params}")
                    resp = _oai_get(params)
                    root = ET.fromstring(resp.text)

                    error = root.find("oai:error", _OAI_NS)
                    if error is not None:
                        code = error.get("code", "")
                        msg  = (error.text or "").strip()
                        if code == "noRecordsMatch":
                            break
                        raise RuntimeError(f"OAI-PMH error [{code}]: {msg}")

                    page_records = _extract_page(root, seen_bg, sep)
                    if page_records:
                        page_queue.put(page_records)
                        total_candidates += len(page_records)
                    if limit is not None and total_candidates >= limit:
                        done = True
                        break

                    token_el = root.find(".//oai:resumptionToken", _OAI_NS)
                    if token_el is None or not (token_el.text or "").strip():
                        break
                    params = f"{OAI_PMH_BASE}?verb=ListRecords&resumptionToken={token_el.text.strip()}"
                    time.sleep(OAI_PMH_DELAY)

            page_queue.put(_SENTINEL)

        fetch_thread = threading.Thread(target=_fetch_all_pages, daemon=True)
        fetch_thread.start()

        # min-heap of (score, paper_id); size bounded by top_n
        heap: list[tuple[float, str]] = []
        scored = 0

        while True:
            page_records = page_queue.get()
            if page_records is _SENTINEL:
                break

            ids   = [r[0] for r in page_records]
            texts = [r[1] for r in page_records]
            vecs  = _embed_papers(texts, device, batch_size)   # (N, D) float32
            scores = vecs @ query_embedding                    # dot product = cosine (both L2-normed)

            for paper_id, score in zip(ids, scores.tolist()):
                scored += 1
                if len(heap) < top_n:
                    heapq.heappush(heap, (score, paper_id))
                elif score > heap[0][0]:
                    heapq.heapreplace(heap, (score, paper_id))

        if verbose:
            print(f"  SPECTER2: scored {scored} candidates, yielding top {min(top_n, len(heap))}")

        fetch_thread.join()
        for score, paper_id in sorted(heap, reverse=True):
            yield paper_id
        return

    # ------------------------------------------------------------------
    # Normal / threshold mode: stream pages, embed per-page if needed.
    # ------------------------------------------------------------------
    if threshold_mode:
        sep = _get_specter2(device)[0].sep_token
    else:
        sep = None  # unused

    seen:  set[str] = set()
    count: int      = 0

    for parent, cats in parent_sets.items():
        if verbose:
            print(f"  OAI-PMH: fetching set '{parent}' (filtering for: {', '.join(cats)})")

        params: dict = {
            "verb":           "ListRecords",
            "metadataPrefix": "arXiv",
            "set":            parent,
        }
        if oai_from:
            params["from"] = oai_from.strftime("%Y-%m-%d")

        while True:
            if verbose:
                print(f"  OAI-PMH request: {params}")
            resp = _oai_get(params)

            root = ET.fromstring(resp.text)

            error = root.find("oai:error", _OAI_NS)
            if error is not None:
                code = error.get("code", "")
                msg  = (error.text or "").strip()
                if code == "noRecordsMatch":
                    break
                raise RuntimeError(f"OAI-PMH error [{code}]: {msg}")

            if threshold_mode:
                page_records = _extract_page(root, seen, sep)
                if page_records:
                    ids   = [r[0] for r in page_records]
                    texts = [r[1] for r in page_records]
                    vecs  = _embed_papers(texts, device, batch_size)
                    scores = vecs @ query_embedding
                    for paper_id, score in zip(ids, scores.tolist()):
                        if score >= min_similarity:
                            yield paper_id
                            count += 1
                            if limit is not None and count >= limit:
                                return
            else:
                for record in root.findall(".//oai:record", _OAI_NS):
                    result = _parse_record(record, wanted, seen, created_since,
                                           created_until, updated_since, updated_until, title_re, abstract_re,
                                           cc_only=cc_only)
                    if result is None:
                        continue
                    paper_id, _, _ = result
                    if _paper_exists(papers_dir, paper_id):
                        continue
                    yield paper_id
                    count += 1
                    if limit is not None and count >= limit:
                        return

            token_el = root.find(".//oai:resumptionToken", _OAI_NS)
            if token_el is None or not (token_el.text or "").strip():
                break

            params = f"{OAI_PMH_BASE}?verb=ListRecords&resumptionToken={token_el.text.strip()}"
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


# ---------------------------------------------------------------------------
# SPECTER2 semantic embeddings (lazy-loaded)
# ---------------------------------------------------------------------------

_specter2_lock      = threading.Lock()
_specter2_tokenizer = None
_specter2_model     = None


def _get_specter2(device: str):
    """Return the shared SPECTER2 tokenizer and model, loading on first call."""
    global _specter2_tokenizer, _specter2_model
    with _specter2_lock:
        if _specter2_model is None:
            from adapters import AutoAdapterModel
            from transformers import AutoTokenizer
            _specter2_tokenizer = AutoTokenizer.from_pretrained("allenai/specter2_base")
            _specter2_model = AutoAdapterModel.from_pretrained(
                "allenai/specter2_base"
            ).to(device).eval()
    return _specter2_tokenizer, _specter2_model


def _embed_query(text: str, device: str) -> np.ndarray:
    """Embed a free-text query using the adhoc_query adapter. Returns L2-normalised vector."""
    tokenizer, model = _get_specter2(device)
    model.load_adapter("allenai/specter2_adhoc_query", source="hf", load_as="adhoc_query", set_active=True)
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512).to(device)
    with torch.no_grad():
        out = model(**inputs)
    vec = out.last_hidden_state[:, 0, :].squeeze(0).float().cpu().numpy()
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec


def _embed_papers(texts: list[str], device: str, batch_size: int) -> np.ndarray:
    """
    Embed a list of pre-formatted 'title + sep + abstract' strings using the
    proximity adapter. Returns an (N, D) array of L2-normalised vectors (CPU).

    Texts are sorted by token length before batching to minimise padding waste,
    then un-sorted back to the original order before returning.
    """
    tokenizer, model = _get_specter2(device)
    model.load_adapter("allenai/specter2", source="hf", load_as="proximity", set_active=True)

    # Tokenize all texts on CPU, record lengths for sort-by-length batching.
    encodings = tokenizer(
        texts,
        padding=False,
        truncation=True,
        max_length=512,
        return_tensors=None,
    )
    lengths = [len(ids) for ids in encodings["input_ids"]]
    order   = sorted(range(len(texts)), key=lambda i: lengths[i])

    all_vecs = [None] * len(texts)
    with torch.no_grad():
        for start in range(0, len(order), batch_size):
            batch_indices = order[start : start + batch_size]
            batch_inputs  = tokenizer(
                [texts[i] for i in batch_indices],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(device)
            out  = model(**batch_inputs)
            vecs = out.last_hidden_state[:, 0, :].float().cpu().numpy()
            for local_i, orig_i in enumerate(batch_indices):
                all_vecs[orig_i] = vecs[local_i]

    result = np.stack(all_vecs)
    norms  = np.linalg.norm(result, axis=1, keepdims=True)
    norms  = np.where(norms > 0, norms, 1.0)
    result /= norms
    return result


def _is_cc_licensed(paper_id: str) -> bool:
    """Check whether a paper has a CC license via OAI-PMH GetRecord."""
    resp = requests.get(OAI_PMH_BASE, params={
        "verb":           "GetRecord",
        "metadataPrefix": "arXiv",
        "identifier":     f"oai:arXiv.org:{paper_id}",
    }, timeout=30)
    resp.raise_for_status()
    root = ET.fromstring(resp.text)
    license_el = root.find(".//arxiv:license", _OAI_NS)
    return license_el is not None and "creativecommons.org" in (license_el.text or "")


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

def _paper_exists(papers_dir: str | None, paper_id: str) -> bool:
    return bool(papers_dir) and os.path.exists(os.path.join(papers_dir, f"{paper_id}.md"))


def _write_skipped(papers_dir: str, skip_lock, paper_id: str, reason: str,
                   filename: str = "skipped.txt") -> None:
    with skip_lock:
        with open(os.path.join(papers_dir, filename), "a") as f:
            f.write(f"{paper_id}: {reason}\n")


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
            _write_skipped(papers_dir, skip_lock, paper_id, str(e))
            return paper_id, f"skipped: {e}"
        # Fall through to PDF conversion below.
    except Exception as e:
        _write_skipped(papers_dir, skip_lock, paper_id, str(e))
        return paper_id, f"skipped: {e}"

    # HTML unavailable — skip or convert PDF via nougat.
    if skip_nougat:
        # Don't record: a future run without --skip-pdf should still attempt this paper.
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
        _write_skipped(papers_dir, skip_lock, paper_id, str(e), filename="conversion_failures.txt")
        return paper_id, f"skipped: {e}"
    finally:
        os.remove(pdf_path)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run(
    categories:       list[str]   = CATEGORIES,
    created_since:    date | None  = None,
    created_until:    date | None  = None,
    updated_since:    date | None  = None,
    updated_until:    date | None  = None,
    title:            str | None   = None,
    abstract:         str | None   = None,
    limit:            int | None   = None,
    verbose:          bool         = False,
    inline_refs:      bool         = True,
    papers_dir:       str          = PAPERS_DIR,
    max_workers:      int          = MAX_WORKERS,
    skip_nougat:      bool         = False,
    query:            str | None   = None,
    min_similarity:   float        = 0.7,
    top_n:            int | None   = None,
    device:           str          = "cuda",
    batch_size:       int          = 64,
    ids:              list[str] | None = None,
    cc_only:          bool         = False,
):
    os.makedirs(papers_dir, exist_ok=True)

    previously_skipped: set[str] = set()
    for _skip_file in ("skipped.txt", "conversion_failures.txt"):
        _skip_path = os.path.join(papers_dir, _skip_file)
        if os.path.exists(_skip_path):
            with open(_skip_path) as _f:
                for _line in _f:
                    if ": " in _line:
                        previously_skipped.add(_line.split(": ", 1)[0])

    print_lock = threading.Lock()
    skip_lock  = threading.Lock()
    dl_lock    = _RateLimiter(OAI_PMH_DELAY)
    work_q     = queue.Queue(maxsize=max_workers * 2)

    if ids is None and created_since is None and updated_since is None:
        created_since = (datetime.now() - timedelta(days=LOOKBACK_DAYS)).date()

    # Pre-compute query embedding once before starting workers.
    query_embedding = None
    if query is not None:
        if verbose:
            print(f"Encoding query with SPECTER2 ({'ranking' if top_n else 'threshold'} mode)...")
        query_embedding = _embed_query(query, device)

    def worker():
        while True:
            paper_id = work_q.get()
            if paper_id is None:
                work_q.task_done()
                break
            _, status = process_paper(
                paper_id, papers_dir, dl_lock, skip_lock, print_lock, verbose, inline_refs, skip_nougat
            )
            work_q.task_done()
            if not status.startswith("skipped"):
                with print_lock:
                    print(f"{paper_id}: {status}")

    # Start workers before OAI/scoring so they're ready the moment IDs arrive.
    threads = [threading.Thread(target=worker, daemon=True) for _ in range(max_workers)]
    for t in threads:
        t.start()

    submitted = 0
    if ids is not None:
        def _cc_filtered_ids():
            for pid in ids:
                pid = pid.strip()
                if _paper_exists(papers_dir, pid):
                    continue
                if cc_only and not _is_cc_licensed(pid):
                    _write_skipped(papers_dir, skip_lock, pid, "no CC license")
                    continue
                yield pid
        paper_source = _cc_filtered_ids()
    else:
        if verbose:
            print(f"Fetching via OAI-PMH for: {', '.join(categories)}")
        paper_source = _oai_pmh_papers(
            categories,
            created_since=created_since,
            created_until=created_until,
            updated_since=updated_since,
            updated_until=updated_until,
            title_pattern=title,
            abstract_pattern=abstract,
            limit=limit,
            verbose=verbose,
            query_embedding=query_embedding,
            min_similarity=min_similarity,
            top_n=top_n,
            device=device,
            batch_size=batch_size,
            cc_only=cc_only,
            papers_dir=papers_dir,
        )
    for paper_id in paper_source:
        if _paper_exists(papers_dir, paper_id) or paper_id in previously_skipped:
            continue
        work_q.put(paper_id)
        submitted += 1

    print(f"Fetched {submitted} papers, waiting for downloads...")
    for _ in threads:
        work_q.put(None)
    for t in threads:
        t.join()
    print("Done.")
