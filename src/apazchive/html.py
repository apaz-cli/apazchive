"""
html.py – Fetch arXiv HTML pages and convert them to Markdown.
"""

from __future__ import annotations

import re

import requests
from bs4 import BeautifulSoup, NavigableString, Tag

# Compiled patterns
_LATEX_SPACING_RE = re.compile(
    r'\\(?:vskip|hskip|vspace\*?|hspace\*?|kern|mskip|mkern)\s*[-\d.]+\s*'
    r'(?:pt|em|ex|mu|cm|mm|in|bp|dd|cc|sp)'
)
_URL_RE   = re.compile(r'^https?://\S+$')
_CITE_RE  = re.compile(r'\{\{CITE:([^}]+)\}\}')
_LABEL_RE = re.compile(r'\bLABEL:[\w:.-]+')

# Post-processing: LaTeX commands that are never meaningful in markdown output.
# Applied globally (inside and outside math) since they're all rendering artifacts.
_MD_STRIP_RES = [
    # colortbl / custom table-coloring macros: \cellcolor..., \rowcolor..., \columncolor...
    # May carry optional [arg], {arg}, and !percent modifiers (including chained like !0!low!30)
    re.compile(r'\\(?:cell|row|column)color\w*(?:\[[^\]]*\])?(?:\{[^}]*\})?(?:![^\s|{}\[\]\\]*)?'),
    # PGF/TikZ internal plumbing
    re.compile(r'\\pgfsys@[a-zA-Z@.]+(?:\{[^}]*\})*'),
    # Hyperref internals
    re.compile(r'\\(?:hyper@\w+|EdefEscapeHex)\w*(?:\{[^}]*\})*'),
    # APA bibliography style macros
    re.compile(r'\\(?:APACyear|BOthers|BBA\w*|BBOP|BBCP)\w*(?:\{[^}]*\})*'),
    # Unresolved structural cross-refs not caught by _LABEL_RE
    re.compile(r'\\(?:tableref|figurereff?|sectionref|appendixref)\w*'),
]


# ---------------------------------------------------------------------------
# HTML fetch
# ---------------------------------------------------------------------------

def fetch_html(paper_id: str) -> str:
    url = f"https://arxiv.org/html/{paper_id}"
    resp = requests.get(url, timeout=30)
    if resp.status_code == 404:
        raise ValueError("no HTML version available")
    resp.raise_for_status()
    return resp.text


# ---------------------------------------------------------------------------
# HTML → Markdown conversion
# ---------------------------------------------------------------------------

def _inline_text(node) -> str:
    """Recursively render inline elements to markdown."""
    if isinstance(node, NavigableString):
        return str(node)
    if not isinstance(node, Tag):
        return ""

    tag = node.name
    classes = node.get("class", [])
    children_md = lambda: "".join(_inline_text(c) for c in node.children)

    if tag == "math" and node.get("display") == "inline":
        alttext = _LATEX_SPACING_RE.sub("", node.get("alttext", "")).strip()
        return f"${alttext}$"

    if tag == "a" and "ltx_ref" in classes:
        text = node.get_text()
        return text[6:] if text.startswith("LABEL:") else text

    if tag in ("em", "i") or "ltx_font_italic" in classes:
        return f"*{children_md()}*"

    if tag in ("strong", "b") or "ltx_font_bold" in classes:
        return f"**{children_md()}**"

    if tag == "code" or "ltx_font_typewriter" in classes:
        return f"`{children_md()}`"

    if tag == "cite" and "ltx_cite" in classes:
        hrefs = [a["href"].lstrip("#") for a in node.find_all("a", href=True)
                 if a.get("href", "").startswith("#")]
        return ("{{CITE:" + ",".join(hrefs) + "}}") if hrefs else node.get_text()

    return children_md()


def _heading_text(node) -> str:
    """Heading text with ltx_tag (section numbers) stripped."""
    return "".join(
        _inline_text(child) for child in node.children
        if not (isinstance(child, Tag) and "ltx_tag" in child.get("class", []))
    ).strip()


def _table_to_markdown(table_node) -> str:
    rows = [
        [_inline_text(cell).strip() for cell in tr.find_all(["td", "th"])]
        for tr in table_node.find_all("tr")
    ]
    rows = [r for r in rows if r]
    if not rows:
        return ""
    col_count = max(len(r) for r in rows)
    rows = [r + [""] * (col_count - len(r)) for r in rows]
    sep = "| " + " | ".join(["---"] * col_count) + " |"
    lines = ["| " + " | ".join(row) + " |" for row in rows]
    lines.insert(1, sep)
    return "\n".join(lines)


def _parse_biblist(soup) -> dict:
    """Return {bib_id: (label, url)} for every entry in the bibliography."""
    biblist = soup.find("ul", class_="ltx_biblist")
    if not biblist:
        return {}

    bib_map = {}
    for item in biblist.find_all("li", recursive=False):
        bib_id = item.get("id", "")
        if not bib_id:
            continue

        tag_span = item.find(class_="ltx_tag")
        label = (tag_span.get_text(" ", strip=True) if tag_span else bib_id).replace("\xa0", " ")

        url = None
        for a in item.find_all("a", href=True):
            href = a["href"].strip()
            if not _URL_RE.match(href):
                continue
            if "arxiv.org/abs/" in href:
                url = href
                break
            url = url or href

        if not url:
            m = re.search(r'arXiv[:\s]+(\d{4}\.\d{4,5})', item.get_text(" ", strip=True), re.I)
            if m:
                url = f"https://arxiv.org/abs/{m.group(1)}"

        bib_map[bib_id] = (label, url)

    return bib_map


def _resolve_citations(md: str, bib_map: dict) -> str:
    """Replace {{CITE:id,...}} placeholders with inline citation text."""
    def replace(m):
        entries = [bib_map.get(i, (i, None)) for i in m.group(1).split(",")]
        parts = []
        for label, url in entries:
            safe = label.replace("[", "(").replace("]", ")")
            parts.append(f"[{safe}]({url})" if url else safe)
        return "; ".join(parts)
    return _CITE_RE.sub(replace, md)


def html_to_markdown(html: str, inline_refs: bool = True) -> str:
    soup = BeautifulSoup(html, "html.parser")
    article = soup.find("article", class_="ltx_document") or soup.find("body") or soup
    bib_map = _parse_biblist(soup) if inline_refs else {}
    parts = []

    _SKIP_TAGS    = {"nav", "header", "footer", "script", "style"}
    _SKIP_CLASSES = {"ltx_note", "ltx_authors", "ltx_author_notes",
                     "ltx_dates", "ltx_role", "ltx_contact"}

    def walk(node):
        if not isinstance(node, Tag):
            return
        tag = node.name
        classes = set(node.get("class") or [])

        if tag in _SKIP_TAGS or _SKIP_CLASSES & classes:
            return

        if tag == "h1" and "ltx_title_document" in classes:
            parts.append(f"# {_heading_text(node)}\n")
            return

        if tag == "div" and "ltx_abstract" in classes:
            text = node.get_text(" ", strip=True)
            if text.lower().startswith("abstract"):
                text = text[len("abstract"):].lstrip(". \n")
            parts.append(f"## Abstract\n\n{text}\n")
            return

        if tag == "h2" and "ltx_title_section" in classes:
            parts.append(f"## {_heading_text(node)}\n")
            return

        if tag == "h3" and "ltx_title_subsection" in classes:
            parts.append(f"### {_heading_text(node)}\n")
            return

        if tag == "h4" or "ltx_title_subsubsection" in classes:
            parts.append(f"#### {_heading_text(node)}\n")
            return

        if tag == "p" and "ltx_p" in classes:
            text = _inline_text(node).strip()
            if text:
                parts.append(f"{text}\n")
            return

        if tag == "table" and "ltx_equation" in classes:
            math = node.find("math", attrs={"display": "block"})
            if math:
                alttext = _LATEX_SPACING_RE.sub("", math.get("alttext", "")).strip()
                parts.append(f"$${alttext}$$\n")
            return

        if tag == "figure" and "ltx_figure" in classes:
            caption = node.find(class_="ltx_caption")
            if caption:
                tag_span = caption.find(class_="ltx_tag")
                if tag_span:
                    label = tag_span.get_text(strip=True)
                    rest = "".join(
                        _inline_text(c) if isinstance(c, Tag) else str(c)
                        for c in caption.children
                        if not (isinstance(c, Tag) and "ltx_tag" in c.get("class", []))
                    ).strip()
                    parts.append(f"**{label}** {rest}\n")
                else:
                    parts.append(f"{_inline_text(caption).strip()}\n")
            return

        if tag == "table" and "ltx_tabular" in classes:
            md_table = _table_to_markdown(node)
            if md_table:
                parts.append(md_table + "\n")
            return

        if tag == "ul" and "ltx_biblist" in classes:
            if not inline_refs:
                parts.append("## References\n")
                for i, item in enumerate(node.find_all("li", recursive=False), 1):
                    parts.append(f"{i}. {item.get_text(' ', strip=True)}\n")
            return

        for child in node.children:
            walk(child)

    walk(article)

    md = "\n".join(p for p in parts if p.strip()) + "\n"
    if inline_refs:
        md = _resolve_citations(md, bib_map)
    md = _LABEL_RE.sub("", md)
    for pat in _MD_STRIP_RES:
        md = pat.sub("", md)
    return md
