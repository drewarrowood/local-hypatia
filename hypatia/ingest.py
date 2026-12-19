"""ingest.py: PDF, image (OCR), and web-scroll ingestion into Hypatia's deck-mem shelves.

"Alexandria always made copies."
- Native PDF text extraction via pdftotext (poppler-utils).
- Automatic OCR fallback via pdftoppm + tesseract when a PDF is scanned/sparse.
- Direct OCR via tesseract on image files (.png, .jpg, .jpeg, .webp, .tif, .tiff, .bmp).
- Clean chunking and URL/hash deduplication against /workspace/deck-memory/deck.db.
"""
import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile
import urllib.parse
from zoneinfo import ZoneInfo

import requests
from bs4 import BeautifulSoup

DECK_MEM = "/workspace/bin/deck-mem"
DB_PATH = os.environ.get("DECK_MEM_DB", "/workspace/deck-memory/deck.db")
AGENT = "hypatia"
TZ = ZoneInfo("America/New_York")

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp", ".gif"}
TEXT_EXTS = {".txt", ".md", ".rst", ".log", ".csv", ".json", ".html", ".htm"}
TRACKING_PARAMS = {
    "utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "utm_id",
    "fbclid", "gclid", "dclid", "msclkid", "msockid", "mc_cid", "mc_eid",
    "ref", "ref_src", "ref_url", "si", "feature", "spm",
}
UA_BROWSER = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/131.0.0.0 Safari/537.36"
)


def today_local():
    return _dt.datetime.now(TZ).strftime("%Y-%m-%d")


def canonical_url(url):
    """Normalize a URL for reliable deduplication."""
    url = (url or "").strip()
    if not url:
        return ""
    try:
        p = urllib.parse.urlsplit(url)
        scheme = (p.scheme or "https").lower()
        netloc = (p.netloc or "").lower()
        if netloc.endswith(":80") and scheme == "http":
            netloc = netloc[:-3]
        elif netloc.endswith(":443") and scheme == "https":
            netloc = netloc[:-4]
        path = p.path or "/"
        if path != "/" and path.endswith("/"):
            path = path.rstrip("/")
        qs = urllib.parse.parse_qsl(p.query, keep_blank_values=False)
        qs = [(k, v) for k, v in qs
              if not (k.lower() in TRACKING_PARAMS or k.lower().startswith("utm_"))]
        qs.sort()
        query = urllib.parse.urlencode(qs)
        return urllib.parse.urlunsplit((scheme, netloc, path, query, ""))
    except ValueError:
        return url


def domain_of(url):
    try:
        host = urllib.parse.urlsplit(url).netloc.lower()
        if host.startswith("www."):
            return host[4:]
        return host
    except Exception:
        return ""


def find_existing_src(src, agent=AGENT):
    """Fast read-only SQLite check for whether src is already shelved for agent."""
    if not src or not os.path.exists(DB_PATH):
        return None
    try:
        con = sqlite3.connect("file:%s?mode=ro" % DB_PATH, uri=True, timeout=2.0)
        try:
            row = con.execute(
                "SELECT id FROM entries WHERE agent=? AND src=? LIMIT 1", (agent, src)
            ).fetchone()
            return row[0] if row else None
        finally:
            con.close()
    except Exception:
        return None


def find_existing_srcs(srcs, agent=AGENT):
    """Batch read-only SQLite check returning {src: id} for already-shelved sources."""
    srcs = [s for s in set(srcs) if s]
    if not srcs or not os.path.exists(DB_PATH):
        return {}
    try:
        con = sqlite3.connect("file:%s?mode=ro" % DB_PATH, uri=True, timeout=2.0)
        try:
            placeholders = ",".join("?" for _ in srcs)
            rows = con.execute(
                "SELECT src, id FROM entries WHERE agent=? AND src IN (%s)" % placeholders,
                [agent] + srcs,
            ).fetchall()
            return {r[0]: r[1] for r in rows}
        finally:
            con.close()
    except Exception:
        return {}


def shelve_entry(text, src, kind="artifact", tags="web,auto-shelved", agent=AGENT, dedup_by_src=True):
    """Store one entry in deck-mem, deduplicating by canonical src."""
    text = (text or "").strip()
    if not text:
        return {"ok": False, "status": "empty", "src": src}
    if dedup_by_src:
        existing_id = find_existing_src(src, agent=agent)
        if existing_id is not None:
            return {"ok": True, "status": "exists", "id": existing_id, "src": src}
    try:
        p = subprocess.run(
            [DECK_MEM, "put", "--agent", agent, "--kind", kind,
             "--src", src, "--tags", tags, "--json", "--stdin"],
            input=text, capture_output=True, text=True, timeout=120,
        )
    except Exception as e:
        return {"ok": False, "status": "error", "error": str(e), "src": src}
    if p.returncode != 0:
        return {"ok": False, "status": "error",
                "error": (p.stderr or p.stdout).strip()[:300], "src": src}
    try:
        out = json.loads(p.stdout)
    except ValueError:
        out = {"raw": p.stdout.strip()}
    out["ok"] = True
    out["src"] = src
    return out


def pdf_page_count(path):
    try:
        p = subprocess.run(["pdfinfo", path], capture_output=True, text=True, timeout=15)
        if p.returncode == 0:
            m = re.search(r"^Pages:\s+(\d+)", p.stdout, re.M)
            if m:
                return int(m.group(1))
    except Exception:
        pass
    try:
        from pypdf import PdfReader
        return len(PdfReader(path).pages)
    except Exception:
        return 1


def ocr_image_file(path):
    """Run tesseract OCR on a single image file."""
    p = subprocess.run(
        ["tesseract", path, "stdout", "-l", "eng", "--psm", "3"],
        capture_output=True, text=True, timeout=60,
    )
    if p.returncode != 0:
        raise RuntimeError("tesseract failed: %s" % (p.stderr or "").strip()[:300])
    return _clean_text(p.stdout)


def _clean_text(s):
    s = (s or "").replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _result(text, pages, pages_processed, ocr_used, method, error):
    return {"text": text, "pages": pages, "pages_processed": pages_processed,
            "ocr_used": ocr_used, "method": method, "error": error}


def extract_pdf(path, max_pages=25, ocr_min_chars_per_page=35):
    """Extract text from a PDF via pdftotext; automatically fall back to pdftoppm + tesseract for scans."""
    pages = max(1, pdf_page_count(path))
    capped_pages = min(pages, max_pages)
    text = ""
    try:
        cmd = ["pdftotext", "-f", "1", "-l", str(capped_pages), path, "-"]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
        if p.returncode == 0:
            text = _clean_text(p.stdout)
    except Exception:
        text = ""

    alnum_chars = len(re.findall(r"[A-Za-z0-9]", text))
    threshold = max(30, min(capped_pages, 3) * ocr_min_chars_per_page)
    if alnum_chars >= threshold:
        return _result(text, pages, capped_pages, False, "pdftotext", None)

    tmpdir = tempfile.mkdtemp(prefix="hypatia-ocr-")
    try:
        prefix = os.path.join(tmpdir, "page")
        p = subprocess.run(
            ["pdftoppm", "-png", "-r", "200", "-f", "1", "-l", str(capped_pages), path, prefix],
            capture_output=True, text=True, timeout=90,
        )
        if p.returncode != 0:
            return _result(text, pages, capped_pages, False, "pdftotext",
                           "pdftoppm failed: %s" % (p.stderr or "").strip()[:200])
        imgs = sorted(os.path.join(tmpdir, f) for f in os.listdir(tmpdir)
                      if f.startswith("page") and f.endswith(".png"))
        ocr_parts = []
        for idx, img in enumerate(imgs, 1):
            try:
                page_txt = ocr_image_file(img)
                if page_txt:
                    ocr_parts.append("[Page %d]\n%s" % (idx, page_txt) if len(imgs) > 1 else page_txt)
            except Exception as e:
                ocr_parts.append("[Page %d OCR error: %s]" % (idx, e))
        ocr_text = _clean_text("\n\n".join(ocr_parts))
        final_text = ocr_text if len(ocr_text) >= len(text) else text
        return _result(final_text, pages, len(imgs), True, "pdftoppm+tesseract", None)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def extract_image(path):
    """Extract text from an image file using tesseract OCR."""
    try:
        txt = ocr_image_file(path)
        return _result(txt, 1, 1, True, "tesseract", None)
    except Exception as e:
        return _result("", 1, 1, True, "tesseract", str(e))


def extract_file(path, max_pages=25):
    """Dispatch extraction by magic bytes / file extension."""
    ext = os.path.splitext(path)[1].lower()
    head = b""
    try:
        with open(path, "rb") as f:
            head = f.read(16)
    except OSError as e:
        return _result("", 0, 0, False, "none", str(e))
    if head.startswith(b"%PDF") or ext == ".pdf":
        return extract_pdf(path, max_pages=max_pages)
    if ext in IMAGE_EXTS or head.startswith((b"\x89PNG", b"\xff\xd8\xff", b"GIF8", b"II*\x00", b"MM\x00*", b"RIFF")):
        return extract_image(path)
    try:
        if ext in (".html", ".htm"):
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                raw = f.read()
            return _result(html_to_text(raw), 1, 1, False, "html", None)
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            txt = _clean_text(f.read())
        return _result(txt, 1, 1, False, "text", None)
    except Exception as e:
        return _result("", 0, 0, False, "text", str(e))


def html_to_text(html):
    soup = BeautifulSoup(html or "", "lxml")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript", "svg", "form"]):
        tag.decompose()
    main = soup.find("article") or soup.find("main") or soup.body or soup
    lines = []
    for el in main.find_all(["h1", "h2", "h3", "p", "li", "blockquote", "pre"]):
        t = el.get_text(" ", strip=True)
        if t and len(t) > 15:
            lines.append(t)
    if not lines:
        raw = main.get_text("\n", strip=True)
        return _clean_text(raw)
    return _clean_text("\n\n".join(lines))


def chunk_text(text, max_chars=1400, overlap=120):
    """Split text into clean chunks suitable for bge-small-en-v1.5 embeddings."""
    text = _clean_text(text)
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    cur = ""
    for p in paras:
        if len(p) > max_chars:
            if cur:
                chunks.append(cur.strip())
                cur = ""
            start = 0
            while start < len(p):
                end = min(len(p), start + max_chars)
                if end < len(p):
                    cut = p.rfind(". ", start + max_chars // 2, end)
                    if cut > start:
                        end = cut + 1
                chunks.append(p[start:end].strip())
                if end >= len(p):
                    break
                start = max(start + 1, end - overlap)
            continue
        candidate = cur + "\n\n" + p if cur else p
        if len(candidate) <= max_chars:
            cur = candidate
            continue
        if cur:
            chunks.append(cur.strip())
        tail = cur[-overlap:].strip() if overlap and cur else ""
        if tail and len(tail) + len(p) + 2 <= max_chars:
            cur = (tail + "\n\n" + p).strip()
        else:
            cur = p
    if cur:
        chunks.append(cur.strip())
    return chunks


def _file_sha12(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(65536), b""):
            h.update(blk)
    return h.hexdigest()[:12]


def ingest_file(path, title=None, url=None, tags="scroll,ingested", max_pages=25, max_chunks=40):
    """Extract text (with OCR fallback), chunk, and shelve into deck-mem with deduplication."""
    if not os.path.exists(path):
        return {"ok": False, "error": "file not found: %s" % path}
    info = extract_file(path, max_pages=max_pages)
    if info.get("error") and not info.get("text"):
        return {"ok": False, "error": info["error"], "method": info.get("method"),
                "ocr_used": info.get("ocr_used", False)}
    text = info.get("text", "").strip()
    if not text:
        return {"ok": False, "error": "no readable text could be extracted",
                "pages": info.get("pages", 0), "ocr_used": info.get("ocr_used", False),
                "method": info.get("method")}

    fname = os.path.basename(path)
    label = title or fname
    if url:
        base_src = canonical_url(url)
    else:
        base_src = "scroll:%s:%s" % (fname, _file_sha12(path))

    tag_list = [t.strip() for t in tags.split(",") if t.strip()]
    if info.get("ocr_used") and "ocr" not in tag_list:
        tag_list.append("ocr")
    if info.get("method", "").startswith("pdf") and "pdf" not in tag_list:
        tag_list.append("pdf")
    elif info.get("method") == "tesseract" and "image" not in tag_list:
        tag_list.append("image")
    final_tags = ",".join(tag_list)

    chunks = chunk_text(text)[:max_chunks]
    total = len(chunks)
    today = today_local()
    new_count = 0
    existing_count = 0
    ids = []
    errors = []
    for idx, ch in enumerate(chunks, 1):
        src = base_src if total == 1 else "%s#part%d/%d" % (base_src, idx, total)
        header = "[Scroll: %s | %s%s]\n" % (
            label, today, " | part %d/%d" % (idx, total) if total > 1 else "")
        if url:
            header += "URL: %s\n" % base_src
        res = shelve_entry(header + ch, src=src, kind="artifact", tags=final_tags, dedup_by_src=True)
        if res.get("ok"):
            if res.get("id") is not None:
                ids.append(res["id"])
            if res.get("status") in ("exists", "duplicate"):
                existing_count += 1
            else:
                new_count += 1
        else:
            errors.append(res.get("error") or "shelve failed")
    return {
        "ok": True,
        "title": label,
        "source": base_src,
        "pages": info.get("pages", 1),
        "pages_processed": info.get("pages_processed", 1),
        "ocr_used": bool(info.get("ocr_used")),
        "method": info.get("method"),
        "chars": len(text),
        "chunks_total": total,
        "chunks_new": new_count,
        "chunks_existing": existing_count,
        "ids": ids,
        "preview": text[:400],
        "errors": errors,
    }


def ingest_bytes(data, filename, tags="upload,scroll", max_pages=25):
    """Ingest uploaded bytes (PDF, image, or text) by saving to a temp file with the right suffix."""
    safe_name = os.path.basename(filename or "scroll.bin")
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", safe_name) or "scroll.bin"
    tmpdir = tempfile.mkdtemp(prefix="hypatia-upload-")
    try:
        fpath = os.path.join(tmpdir, safe_name)
        with open(fpath, "wb") as f:
            f.write(data)
        return ingest_file(fpath, title=safe_name, tags=tags, max_pages=max_pages)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def ingest_url(url, timeout=12, max_bytes=15000000, max_pages=20, tags="web,auto-shelved"):
    """Download a URL (PDF, image, or HTML page), extract text/OCR, and shelve into deck-mem."""
    canon = canonical_url(url)
    try:
        r = requests.get(url, headers={"User-Agent": UA_BROWSER, "Accept-Language": "en-US,en;q=0.9"},
                         timeout=timeout, stream=True)
        r.raise_for_status()
        ctype = (r.headers.get("Content-Type") or "").lower()
        buf = bytearray()
        for chunk in r.iter_content(chunk_size=65536):
            buf.extend(chunk)
            if len(buf) > max_bytes:
                break
        data = bytes(buf)
    except Exception as e:
        return {"ok": False, "error": "fetch failed: %s" % e, "source": canon}

    path_part = urllib.parse.urlsplit(url).path
    ext = os.path.splitext(path_part)[1].lower()

    if "application/pdf" in ctype or ext == ".pdf" or data.startswith(b"%PDF"):
        fname = os.path.basename(path_part) or "document.pdf"
        if not fname.lower().endswith(".pdf"):
            fname += ".pdf"
        tmpdir = tempfile.mkdtemp(prefix="hypatia-urlpdf-")
        try:
            fpath = os.path.join(tmpdir, fname)
            with open(fpath, "wb") as f:
                f.write(data)
            return ingest_file(fpath, title=fname, url=canon, tags=tags + ",pdf", max_pages=max_pages)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    if ctype.startswith("image/") or ext in IMAGE_EXTS:
        fname = os.path.basename(path_part) or "image.png"
        tmpdir = tempfile.mkdtemp(prefix="hypatia-urlimg-")
        try:
            fpath = os.path.join(tmpdir, fname)
            with open(fpath, "wb") as f:
                f.write(data)
            return ingest_file(fpath, title=fname, url=canon, tags=tags + ",image", max_pages=1)
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

    if "html" in ctype or b"<html" in data[:1024].lower():
        text = html_to_text(data.decode("utf-8", "replace"))
    else:
        text = _clean_text(data.decode("utf-8", "replace"))
    if not text:
        return {"ok": False, "error": "no readable text at URL", "source": canon}
    tmpdir = tempfile.mkdtemp(prefix="hypatia-urltxt-")
    try:
        fpath = os.path.join(tmpdir, "page.txt")
        with open(fpath, "w", encoding="utf-8") as f:
            f.write(text)
        return ingest_file(fpath, title=domain_of(canon) or canon, url=canon, tags=tags, max_pages=1)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def ingest_target(target, tags="scroll,ingested"):
    """Ingest either a local file path or an http(s) URL."""
    target = (target or "").strip()
    if re.match(r"^https?://", target, re.I):
        return ingest_url(target, tags=tags)
    return ingest_file(target, tags=tags)
