"""FLOSSK historical newspapers, v2: full-text passages instead of search snippets.

The v1 pipeline (03b_flossk_historical_sources_utils.py) used the archive's
search form, which returns short OCR snippets around a keyword, and labeled a
snippet "sarcastic" if it contained an irony word. That gave cut-off texts and
keyword labels. v2 instead:

1. samples issue dates at random from the archive's own list of issues,
2. downloads the issue PDFs (which carry an OCR text layer),
3. rebuilds readable passages column by column, repairs OCR line-break
   hyphenation and drops garbled text,
4. saves every passage with its provenance (newspaper, date, page, PDF URL)
   and NO sarcasm label. Labels come later from the same LLM prompt as the
   news articles (03a v2), so both sources are labeled the same way.
"""
from __future__ import annotations

import random
import re
import time
from pathlib import Path
from urllib.parse import urlencode
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import fitz  # PyMuPDF
import pandas as pd

GAZETA_URL = "https://books.flossk.org/gazetat/"
PDF_URL = "https://books.flossk.org/wp-content/plugins/gazetat/repo/{name}"
PREFIX = {"rilindja": "RV", "bujku": "BU"}
USER_AGENT = "Mozilla/5.0 (research; sarcasm-detection thesis)"

IRONY_STEMS = re.compile(
    r"\b(ironi\w*|satir\w*|sarkaz\w*|parod\w*|thumb\w*|tall\w*|qesharak\w*|grotesk\w*|absurd\w*)\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------- archive ---

def fetch(url: str, payload: dict | None = None, timeout: int = 120) -> bytes:
    data = urlencode(payload).encode() if payload else None
    req = Request(url, data=data, headers={"User-Agent": USER_AGENT}, method="POST" if data else "GET")
    with urlopen(req, timeout=timeout) as resp:
        return resp.read()


def issue_dates() -> dict[str, list[str]]:
    """All issue dates per newspaper, as listed by the archive page."""
    page = fetch(GAZETA_URL).decode("utf-8", errors="ignore")
    out = {}
    for repo in PREFIX:
        m = re.search(rf"alldates\['{repo}'\]\s*=\s*\[(.*?)\];", page, re.S)
        out[repo] = re.findall(r'"(\d{4}-\d{2}-\d{2})"', m.group(1)) if m else []
    return out


def sample_issues(n_per_repo: int, seed: int = 42, repos: list[str] | None = None,
                  start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Random issues per newspaper, optionally limited to a date range (YYYY-MM-DD, inclusive)."""
    rng = random.Random(seed)
    rows = []
    for repo, dates in issue_dates().items():
        if repos and repo not in repos:
            continue
        dates = [d for d in dates if (not start or d >= start) and (not end or d <= end)]
        for d in sorted(rng.sample(dates, min(n_per_repo, len(dates)))):
            name = f"{PREFIX[repo]}-{d.replace('-', '')}.pdf"
            rows.append({"repo": repo, "date": d, "pdf": name, "pdf_url": PDF_URL.format(name=name)})
    return pd.DataFrame(rows)


def open_issue(repo: str, date: str) -> None:
    """Open the issue in the archive's browse view.

    The archive only places an issue's PDF in its download folder after the
    issue has been opened once (checked October 2026: a PDF returns 404 before
    this request and 200 after it), so this must run before the download.
    """
    fetch(GAZETA_URL, {"browseDate": date, "repo": repo, "formId": "browse"})


def download_pdf(url: str, dest: Path, pause: float = 1.0,
                 repo: str | None = None, date: str | None = None) -> Path | None:
    """Download once into dest (cache). Returns None if the archive has no PDF."""
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    if repo and date:
        try:
            open_issue(repo, date)
        except (HTTPError, URLError, TimeoutError):
            pass
    data = b""
    for attempt in range(4):
        try:
            data = fetch(url, timeout=300)
        except HTTPError as e:
            if e.code == 404:          # the archive lists some dates it has no PDF for
                return None
            data = b""
        except (URLError, TimeoutError):
            data = b""
        if data.startswith(b"%PDF"):
            break
        # A 200 with "File not found or invalid format" happens when the
        # archive's backend is briefly unavailable: wait and retry.
        time.sleep(10 * (attempt + 1))
    time.sleep(pause)  # be polite to a volunteer-run archive
    if not data.startswith(b"%PDF"):
        return None
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    return dest


# --------------------------------------------------------------- passages ---

def repair_ocr(text: str) -> str:
    text = re.sub(r"(\w)[-­]\s*\n\s*(\w)", r"\1\2", text)   # "amerika-\nne" -> "amerikane"
    text = re.sub(r"(\w)- (\w)", r"\1\2", text)                    # "ha- pur" -> "hapur"
    text = re.sub(r"\s*\n\s*", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def looks_clean(text: str, min_alpha: float = 0.80) -> bool:
    """Reject OCR garbage: too few letters, or too many 1-2 letter fragments."""
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return False
    alpha = sum(c.isalpha() for c in chars) / len(chars)
    words = text.split()
    short = sum(len(w) <= 2 for w in words) / max(1, len(words))
    return alpha >= min_alpha and short <= 0.35


def split_long(text: str, max_chars: int) -> list[str]:
    """Split at sentence ends into chunks of at most max_chars."""
    if len(text) <= max_chars:
        return [text]
    sentences = re.split(r"(?<=[.!?»”])\s+", text)
    out, cur = [], ""
    for s in sentences:
        if cur and len(cur) + len(s) + 1 > max_chars:
            out.append(cur.strip())
            cur = ""
        cur += " " + s
    if cur.strip():
        out.append(cur.strip())
    return out


def page_passages(page: "fitz.Page", n_columns: int = 6,
                  min_chars: int = 300, max_chars: int = 2000) -> list[str]:
    """Rebuild passages in reading order: column by column, top to bottom.

    Consecutive text blocks in the same column are joined until a block ends a
    sentence, so a passage never jumps to another column (that is where v1-style
    joins mixed two articles).
    """
    width = page.rect.width
    blocks = [b for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
    blocks.sort(key=lambda b: (int(b[0] // (width / n_columns)), b[1]))
    passages, cur, cur_col = [], "", None
    for x0, y0, x1, y1, text, *_ in blocks:
        col = int(x0 // (width / n_columns))
        text = repair_ocr(text)
        if cur and col != cur_col:          # new column: close the passage
            passages.append(cur)
            cur = ""
        cur = (cur + " " + text).strip()
        cur_col = col
        if re.search(r"[.!?»”\"]$", text) and len(cur) >= min_chars:
            passages.append(cur)
            cur = ""
    if cur:
        passages.append(cur)
    out = []
    for p in passages:
        p = repair_ocr(p)   # again: a word can also be split across two blocks
        for chunk in split_long(p, max_chars):
            if len(chunk) >= min_chars and looks_clean(chunk) and chunk[0].isupper():
                out.append(chunk)
    return out


def pdf_passages(pdf_path: Path, **kw) -> list[dict]:
    rows = []
    with fitz.open(pdf_path) as doc:
        for i, page in enumerate(doc, start=1):
            for j, text in enumerate(page_passages(page, **kw), start=1):
                rows.append({"page": i, "passage": j, "content": text, "n_chars": len(text),
                             "has_irony_stem": bool(IRONY_STEMS.search(text))})
    return rows


def build_passages(issues: pd.DataFrame, pdf_dir: Path, **kw) -> pd.DataFrame:
    """Download every sampled issue and extract its passages."""
    rows = []
    for k, issue in enumerate(issues.itertuples(index=False), start=1):
        path = download_pdf(issue.pdf_url, pdf_dir / issue.pdf, repo=issue.repo, date=issue.date)
        if path is None:
            print(f"[{k}/{len(issues)}] {issue.pdf}: not available, skipped")
            continue
        found = pdf_passages(path, **kw)
        for r in found:
            rows.append({"repo": issue.repo, "date": issue.date, "pdf": issue.pdf,
                         "pdf_url": issue.pdf_url, **r})
        print(f"[{k}/{len(issues)}] {issue.pdf}: {len(found)} passages")
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["content_norm"] = df["content"].str.lower().str.replace(r"\s+", " ", regex=True)
    df = df.drop_duplicates("content_norm").drop(columns="content_norm").reset_index(drop=True)
    df.insert(0, "passage_id", [f"{r.pdf[:-4]}-p{r.page}-{r.passage}" for r in df.itertuples()])
    return df
