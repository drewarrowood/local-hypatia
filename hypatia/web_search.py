"""web_search.py: Live web search + automatic Alexandria shelving for Local Hypatia.

Backends (multi-fallback, zero API keys):
  1. ddgs (vendored in /workspace/hypatia/vendor) — fast general web search
  2. Bing RSS fallback — clean XML results
  3. Google News RSS fallback — fresh current-events coverage
  4. Wikipedia Search API fallback — reliable encyclopedic fallback

Features:
  - Bounded, clean context formatting tailored for Gemma-3-4B's 4096-token window.
  - Top-result excerpt fetch (4s timeout) with automatic PDF/OCR handling via ingest.py.
  - "Alexandria always made copies": automatically shelves every pulled web source
    into Hypatia's deck-mem shelves, deduplicated by canonical URL, without blocking
    token streaming.
  - Junk guard: drops generic news homepages (root path "/") and results that share
    no keyword with the query, so they never reach the prompt or the shelves.
"""
import datetime as _dt
import os
import re
import sys
import tempfile
import threading
import time
import urllib.parse
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

VENDOR = "/workspace/hypatia/vendor"
if os.path.isdir(VENDOR) and VENDOR not in sys.path:
    sys.path.insert(0, VENDOR)

import requests
from bs4 import BeautifulSoup

import ingest

TZ = ZoneInfo("America/New_York")
UA_BROWSER = ingest.UA_BROWSER
UA_APP = "HypatiaAlexandriaBot/1.0 (https://localhost/hypatia; local-research)"

MAX_WEB_CONTEXT_CHARS = 3000
MAX_SNIPPET_CHARS = 320
MAX_EXCERPT_CHARS = 850

_GREETING_RE = re.compile(
    r"^(hi|hello|hey|yo|sup|greetings|good\s+(morning|afternoon|evening|night)|how\s+are\s+you|"
    r"what'?s\s+up|thanks?|thank\s+you|ok|okay|cool|nice|bye|goodbye)[!?. ]*$",
    re.I,
)
_CREATIVE_ONLY_RE = re.compile(
    r"^(write\s+me\s+a\s+(poem|sonnet|haiku|story|limerick|joke)|tell\s+me\s+a\s+joke|"
    r"flirt\s+with\s+me|tease\s+me)\b",
    re.I,
)
_FACTUAL_CUE_RE = re.compile(
    r"\b(latest|recent|today|yesterday|current|currently|now|news|price|weather|forecast|score|"
    r"winner|won|released?|launch|update|version|202\d|19\d\d|who\s+is|who\s+was|who\s+won|"
    r"what\s+is|what\s+happened|when\s+did|when\s+was|where\s+is|how\s+many|how\s+much|"
    r"search|look\s+up|find\s+out|check\s+online|internet|web)\b|https?://",
    re.I,
)

# Generic news front pages that search backends sometimes return instead of an article.
NEWS_HOMEPAGE_DOMAINS = {
    "foxnews.com", "cnn.com", "apnews.com", "abcnews.go.com", "abcnews.com",
    "news.google.com", "bbc.com", "bbc.co.uk", "nbcnews.com", "cbsnews.com",
    "reuters.com", "nytimes.com", "washingtonpost.com", "theguardian.com",
    "usatoday.com", "npr.org", "wsj.com", "cnbc.com", "msnbc.com", "aljazeera.com",
}
_STOPWORDS = {
    "the", "and", "for", "with", "from", "that", "this", "what", "who", "whom", "whose",
    "when", "where", "which", "why", "how", "are", "was", "were", "been", "being", "is",
    "did", "does", "doe", "have", "has", "had", "will", "would", "shall", "should", "can",
    "could", "may", "might", "must", "about", "into", "onto", "over", "under", "than",
    "then", "there", "their", "they", "them", "you", "your", "our", "his", "her", "its",
    "not", "but", "any", "all", "some", "latest", "recent", "today", "news", "please",
    "tell", "give", "find", "search", "look", "show", "www", "http", "https", "com", "org",
}


def should_search(question, mode="auto"):
    """Decide whether to run live web search for a question."""
    mode = (mode or "auto").lower()
    if mode in ("on", "true", "always", "1"):
        return True
    if mode in ("off", "false", "never", "0"):
        return False
    q = (question or "").strip()
    if not q or len(q) < 4:
        return False
    if _GREETING_RE.match(q):
        return False
    if _CREATIVE_ONLY_RE.match(q) and not _FACTUAL_CUE_RE.search(q):
        return False
    if "?" in q or _FACTUAL_CUE_RE.search(q) or len(q.split()) >= 4:
        return True
    return False


def _clean_snippet(s, max_len=MAX_SNIPPET_CHARS):
    s = re.sub(r"\s+", " ", (s or "").strip())
    if len(s) > max_len:
        s = s[: max_len - 1].rsplit(" ", 1)[0] + "…"
    return s


def _query_keywords(query):
    words = re.findall(r"[a-z0-9]+", (query or "").lower())
    return {w for w in words if len(w) >= 3 and w not in _STOPWORDS}


def is_junk_homepage(url):
    """True for a news site's front page: a known news domain at root path '/' (or empty)."""
    try:
        p = urllib.parse.urlsplit(url or "")
    except ValueError:
        return False
    host = (p.netloc or "").lower().split(":")[0]
    if host.startswith("www."):
        host = host[4:]
    if p.path not in ("", "/"):
        return False
    if host in NEWS_HOMEPAGE_DOMAINS:
        return True
    return any(host.endswith("." + d) for d in NEWS_HOMEPAGE_DOMAINS)


def _has_keyword_overlap(item, keywords):
    if not keywords:
        return True
    hay = " ".join(str(item.get(k) or "") for k in ("title", "snippet", "excerpt", "url")).lower()
    hay_words = set(re.findall(r"[a-z0-9]+", hay))
    for kw in keywords:
        if kw in hay_words:
            return True
        # tolerate plurals / simple inflections ("election" vs "elections")
        if len(kw) >= 5 and kw in hay:
            return True
    return False


def filter_junk_results(results, query):
    """Drop news homepages and results with zero query-keyword overlap.

    Returns (kept, rejected) where rejected is a list of (url, reason).
    """
    keywords = _query_keywords(query)
    kept, rejected = [], []
    for item in results or []:
        url = item.get("url") or ""
        if is_junk_homepage(url):
            rejected.append((url, "news homepage"))
            continue
        if not _has_keyword_overlap(item, keywords):
            rejected.append((url, "no query keyword overlap"))
            continue
        kept.append(item)
    return kept, rejected


def _item(title, url, domain, snippet, is_pdf, backend):
    return {"title": title, "url": url, "domain": domain, "snippet": snippet,
            "excerpt": "", "is_pdf": is_pdf, "backend": backend}


def _search_ddgs(query, max_results=5):
    from ddgs import DDGS
    raw = DDGS(timeout=5).text(query, max_results=max_results + 4) or []
    out = []
    seen = set()
    for r in raw:
        url = (r.get("href") or r.get("url") or "").strip()
        if not re.match(r"^https?://", url, re.I):
            continue
        canon = ingest.canonical_url(url)
        if not canon or canon in seen:
            continue
        seen.add(canon)
        out.append(_item(
            _clean_snippet(r.get("title") or ingest.domain_of(canon) or canon, 140),
            canon,
            ingest.domain_of(canon),
            _clean_snippet(r.get("body") or r.get("snippet") or ""),
            canon.lower().endswith(".pdf"),
            "ddgs",
        ))
        if len(out) >= max_results:
            break
    return out


def _search_gnews_rss(query, max_results=5):
    r = requests.get(
        "https://news.google.com/rss/search",
        params={"q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"},
        headers={"User-Agent": UA_APP},
        timeout=6,
    )
    r.raise_for_status()
    root = ET.fromstring(r.text)
    out = []
    seen = set()
    for it in root.findall(".//item"):
        title = _clean_snippet(it.findtext("title") or "", 140)
        link = (it.findtext("link") or "").strip()
        pub = (it.findtext("pubDate") or "").strip()
        desc_html = it.findtext("description") or ""
        desc = _clean_snippet(BeautifulSoup(desc_html, "lxml").get_text(" ", strip=True))
        if pub and pub[:16] not in desc:
            desc = "%s · %s" % (pub[:16], desc) if desc else pub[:16]
        if not re.match(r"^https?://", link, re.I):
            continue
        canon = ingest.canonical_url(link)
        if canon in seen:
            continue
        seen.add(canon)
        out.append(_item(title or ingest.domain_of(canon), canon, ingest.domain_of(canon),
                         desc, False, "google-news-rss"))
        if len(out) >= max_results:
            break
    return out


def _search_bing_rss(query, max_results=5):
    r = requests.get(
        "https://www.bing.com/search",
        params={"q": query, "format": "rss"},
        headers={"User-Agent": UA_BROWSER},
        timeout=6,
    )
    r.raise_for_status()
    if "<rss" not in r.text[:300]:
        return []
    root = ET.fromstring(r.text)
    out = []
    seen = set()
    for it in root.findall(".//item"):
        title = _clean_snippet(it.findtext("title") or "", 140)
        link = (it.findtext("link") or "").strip()
        desc = _clean_snippet(it.findtext("description") or "")
        if not re.match(r"^https?://", link, re.I):
            continue
        canon = ingest.canonical_url(link)
        if canon in seen:
            continue
        seen.add(canon)
        out.append(_item(title or ingest.domain_of(canon), canon, ingest.domain_of(canon),
                         desc, canon.lower().endswith(".pdf"), "bing-rss"))
        if len(out) >= max_results:
            break
    return out


def _search_wikipedia(query, max_results=4):
    r = requests.get(
        "https://en.wikipedia.org/w/api.php",
        params={"action": "query", "list": "search", "srsearch": query,
                "format": "json", "srlimit": max_results},
        headers={"User-Agent": UA_APP},
        timeout=6,
    )
    r.raise_for_status()
    hits = r.json().get("query", {}).get("search", []) or []
    out = []
    for h in hits:
        title = h.get("title") or ""
        slug = urllib.parse.quote(title.replace(" ", "_"))
        url = "https://en.wikipedia.org/wiki/" + slug
        snip = _clean_snippet(BeautifulSoup(h.get("snippet") or "", "lxml").get_text(" ", strip=True))
        out.append(_item(title + " - Wikipedia", url, "en.wikipedia.org", snip, False, "wikipedia"))
    return out


def _fetch_excerpt(item, timeout=4.0):
    """Fetch a short clean text excerpt (or PDF text via ingest.py) for a top result."""
    url = item.get("url") or ""
    if not url or "news.google.com/rss/articles" in url:
        return ("", None)
    try:
        r = requests.get(url, headers={"User-Agent": UA_BROWSER, "Accept-Language": "en-US,en;q=0.9"},
                         timeout=timeout, stream=True)
        if r.status_code != 200:
            return ("", None)
        ctype = (r.headers.get("Content-Type") or "").lower()
        is_pdf = "application/pdf" in ctype or url.lower().endswith(".pdf")
        max_b = 6000000 if is_pdf else 512000
        buf = bytearray()
        for ch in r.iter_content(chunk_size=32768):
            buf.extend(ch)
            if len(buf) >= max_b:
                break
        data = bytes(buf)
        if is_pdf or data.startswith(b"%PDF"):
            item["is_pdf"] = True
            fd, tmp = tempfile.mkstemp(prefix="hypatia-webpdf-", suffix=".pdf")
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(data)
                ex = ingest.extract_pdf(tmp, max_pages=5)
                txt = _clean_snippet(ex.get("text") or "", MAX_EXCERPT_CHARS)
                return (txt, data)
            finally:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
        if ("text/html" in ctype or "application/xhtml" in ctype
                or b"<html" in data[:1024].lower()):
            txt = ingest.html_to_text(data.decode("utf-8", "replace"))
            return (_clean_snippet(txt, MAX_EXCERPT_CHARS), None)
        return ("", None)
    except Exception:
        return ("", None)


def _shelve_results_worker(results, query, pdf_payloads, stats_out):
    """Shelve new web sources into deck-mem (runs in background thread or inline)."""
    today = ingest.today_local()
    new_urls = []
    existing_urls = []
    for item in results:
        canon = item["url"]
        if item.get("shelved") == "existing":
            existing_urls.append(canon)
            continue
        if canon in pdf_payloads and pdf_payloads[canon]:
            fd, tmp = tempfile.mkstemp(prefix="hypatia-shelvepdf-", suffix=".pdf")
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(pdf_payloads[canon])
                res = ingest.ingest_file(tmp, title=item.get("title") or "PDF", url=canon,
                                         tags="web,pdf,auto-shelved", max_pages=20)
                if res.get("ok") and res.get("chunks_new", 0) > 0:
                    new_urls.append(canon)
                else:
                    existing_urls.append(canon)
            finally:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
            continue
        lines = [
            "[Web scroll] %s" % item["title"],
            "URL: %s" % canon,
            "Retrieved: %s | Query: %s" % (today, query),
        ]
        if item.get("snippet"):
            lines.append(item["snippet"])
        if item.get("excerpt") and item["excerpt"] not in (item.get("snippet") or ""):
            lines.append("Excerpt: " + item["excerpt"])
        body = "\n".join(lines)
        res = ingest.shelve_entry(body, src=canon, kind="artifact", tags="web,auto-shelved",
                                  dedup_by_src=True)
        if not res.get("ok"):
            continue
        if res.get("status") in ("exists", "duplicate"):
            existing_urls.append(canon)
        else:
            new_urls.append(canon)
    stats_out["shelved_new"] = len(new_urls)
    stats_out["shelved_existing"] = len(existing_urls)
    stats_out["shelved_urls"] = new_urls


def search_web(query, max_results=5, fetch_top=1, auto_shelve=True, shelve_async=True):
    """Search the live web with multi-backend fallback + automatic Alexandria shelving."""
    t0 = time.time()
    query = (query or "").strip()
    if not query:
        return {"query": "", "results": [], "backend": "none", "warning": "empty query",
                "elapsed_ms": 0, "shelved_new": 0, "shelved_existing": 0, "shelved_urls": [],
                "_shelve_thread": None}

    results = []
    errors = []
    backend_used = "none"
    rejected_all = []
    backends = (
        ("ddgs", _search_ddgs),
        ("bing-rss", _search_bing_rss),
        ("google-news-rss", _search_gnews_rss),
        ("wikipedia", _search_wikipedia),
    )
    for name, fn in backends:
        try:
            hits = fn(query, max_results=max_results)
            if hits:
                hits, rejected = filter_junk_results(hits, query)
                rejected_all.extend(rejected)
            if hits:
                results = hits
                backend_used = name
                break
        except Exception as e:
            errors.append("%s: %s" % (name, e))

    pdf_payloads = {}
    fetched = 0
    for item in results:
        if fetched >= fetch_top:
            break
        ex, pdf_bytes = _fetch_excerpt(item, timeout=4.0)
        if ex:
            item["excerpt"] = ex
            fetched += 1
        if pdf_bytes:
            pdf_payloads[item["url"]] = pdf_bytes

    # An excerpt can reveal relevance, but a homepage stays junk; re-check overlap only.
    if results:
        results, rejected = filter_junk_results(results, query)
        rejected_all.extend(rejected)

    existing_map = (ingest.find_existing_srcs([r["url"] for r in results])
                    if auto_shelve and results else {})
    planned_new = 0
    planned_existing = 0
    for item in results:
        if item["url"] in existing_map:
            item["shelved"] = "existing"
            item["shelf_id"] = existing_map[item["url"]]
            planned_existing += 1
        else:
            item["shelved"] = "new" if auto_shelve else "off"
            if auto_shelve:
                planned_new += 1
    shelve_stats = {
        "shelved_new": planned_new,
        "shelved_existing": planned_existing,
        "shelved_urls": [r["url"] for r in results if r["shelved"] == "new"],
    }
    shelve_thread = None
    if auto_shelve and results and planned_new > 0:
        if shelve_async:
            shelve_thread = threading.Thread(
                target=_shelve_results_worker,
                args=(list(results), query, pdf_payloads, shelve_stats),
                daemon=True, name="hypatia-shelve",
            )
            shelve_thread.start()
        else:
            _shelve_results_worker(list(results), query, pdf_payloads, shelve_stats)

    warning = None
    if not results:
        warning = "web search returned no results"
        if errors:
            warning += " (" + "; ".join(errors[:2]) + ")"
        elif rejected_all:
            warning += " (%d junk results filtered)" % len(rejected_all)
    return {
        "query": query,
        "results": results,
        "backend": backend_used,
        "warning": warning,
        "elapsed_ms": round((time.time() - t0) * 1000),
        "shelved_new": shelve_stats["shelved_new"],
        "shelved_existing": shelve_stats["shelved_existing"],
        "shelved_urls": shelve_stats["shelved_urls"],
        "_shelve_stats": shelve_stats,
        "_shelve_thread": shelve_thread,
        "filtered_junk": [{"url": u, "reason": why} for u, why in rejected_all],
    }


def format_web_block(search_res):
    """Format compact, bounded web results for Gemma-3-4B (4096-token context)."""
    today = _dt.datetime.now(TZ).strftime("%A, %B %d, %Y")
    if not search_res:
        return ""
    results = search_res.get("results") or []
    warn = search_res.get("warning")
    if not results:
        return "Live web search (%s): no results (%s)." % (today, warn or "unavailable")
    lines = [
        "Live web search results (today is %s):" % today,
        "Use these results when relevant, cite sources as [Title](URL), and never invent URLs or facts not present here.",
    ]
    used = sum(len(x) for x in lines)
    for idx, r in enumerate(results, 1):
        entry = "[W%d] %s\nURL: %s" % (idx, r["title"], r["url"])
        if r.get("snippet"):
            entry += "\nSnippet: " + r["snippet"]
        if r.get("excerpt"):
            rem = MAX_WEB_CONTEXT_CHARS - used - len(entry) - 40
            if rem > 160:
                entry += "\nExcerpt: " + r["excerpt"][:rem]
        if used + len(entry) > MAX_WEB_CONTEXT_CHARS and idx > 2:
            break
        lines.append(entry)
        used += len(entry) + 2
    return "\n\n".join(lines)
