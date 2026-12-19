# Local Hypatia + Antikythera

A local, private librarian modelled on Hypatia of Alexandria. She runs **Gemma 3 12B-it abliterated (Q4_K_M)** on CPU through **llama.cpp**, answers from her own shelves (`deck-mem`), searches the live web and copies what she finds onto those shelves, and reads PDFs and images (with OCR). The **Reading Room** web UI adds the **Antikythera Mechanism** brain panel: live Shannon-entropy telemetry, brass rotary sampling knobs, and a **Concept Algebra** calculator.

Everything runs on `127.0.0.1`. No API keys are needed for search or inference.

## Architecture

```
                 ┌────────────────────────────┐
  browser ─────► │ hypatia/web.py  :8765      │  Reading Room + Antikythera panel
  (Reading Room) │  SSE chat stream + telemetry│
                 └──────┬───────────┬─────────┘
  terminal ────► bin/hypatia        │
                        │           │
        ┌───────────────┼───────────┼───────────────────┐
        ▼               ▼           ▼                   ▼
 hypatia/antikythera.py  hypatia/web_search.py   hypatia/ingest.py
 entropy, runner-ups,    ddgs → Bing RSS →       pdftotext, pdftoppm +
 presets, Concept        Google News RSS →       tesseract OCR, chunking,
 Algebra                 Wikipedia; junk guard   URL/hash dedup
        │               │           │                   │
        └───────────────┴─────┬─────┴───────────────────┘
                              ▼
                    bin/deck-mem  (SQLite FTS5 + bge-small-en-v1.5 vectors)
                              │
                              ▼
   llama-server :8766  ──  Gemma 3 12B-it abliterated Q4_K_M   (bin/deck-llm = cold fallback)
```

| Path | Role |
| --- | --- |
| `hypatia/web.py` | Reading Room server: chat (JSON and SSE streaming), per-token entropy telemetry, Concept Algebra endpoint, web search with source pills, PDF/image upload ingestion. |
| `hypatia/antikythera.py` | Shannon entropy and top-K runner-up words from llama-server logprobs, brain presets, and the Concept Algebra engine over `bge-small-en-v1.5` embeddings. |
| `hypatia/web_search.py` | Zero-key web search with four fallbacks, top-result excerpt fetch (PDF-aware), junk-result guard, and automatic shelving into `deck-mem`. |
| `hypatia/ingest.py` | PDF text extraction, OCR fallback for scanned PDFs, image OCR, HTML/text extraction, chunking, and deduplication by canonical URL or file hash. |
| `hypatia/system_prompt.txt` | Hypatia's persona and library rules (ground answers in shelf excerpts, cite `[#n]`, never invent sources). |
| `hypatia/hypatia-icon-ofey.jpg` | The hand-drawn Ofey charcoal portrait used as her avatar. |
| `bin/hypatia` | Command-line client and chat. |
| `bin/hypatia-web` | Starts the Reading Room. |
| `bin/deck-llm` | One-shot llama.cpp wrapper; cold fallback when the warm server is down. |
| `bin/deck-mem` | Shared hybrid memory (SQLite FTS5 BM25 + dense vectors, fused with reciprocal rank fusion). |

Model weights, the memory database, embedding models, caches and the vendored `ddgs` packages are **not** in this repository (see `.gitignore`).

## Model setup

```bash
# llama.cpp (CPU build) unpacked to /workspace/local-llm/llama.cpp
mkdir -p /workspace/local-llm/models
huggingface-cli download bartowski/mlabonne_gemma-3-12b-it-abliterated-GGUF \
  mlabonne_gemma-3-12b-it-abliterated-Q4_K_M.gguf --local-dir /workspace/local-llm/models

# warm server (about 8.6 GiB RSS)
/workspace/local-llm/llama.cpp/llama-server \
  -m /workspace/local-llm/models/mlabonne_gemma-3-12b-it-abliterated-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8766 -t 6 -c 4096 --jinja -np 1
```

Both the CLI and the Reading Room send inference to this warm server. Only if it is unreachable does the CLI fall back to `deck-llm`, which loads its own copy of the model, and it refuses rather than risk running out of memory when less than 9.5 GiB RAM is free. `deck-llm`'s fallback path runs through `deck-run` (a local job queue), which is not included here.

Other runtime pieces:

- Python 3 with `numpy`, `requests`, `beautifulsoup4`, `lxml`; `onnxruntime` + `tokenizers` for `deck-mem` embeddings (it falls back to FTS5-only without them).
- `bge-small-en-v1.5` int8 ONNX in `/workspace/deck-memory/models/bge-small-en-v1.5/`.
- `poppler-utils` (`pdftotext`, `pdftoppm`, `pdfinfo`) and `tesseract-ocr` (English) for PDF/OCR ingestion.
- Optional: `ddgs` (+ `primp`) vendored into `/workspace/hypatia/vendor`. Without it, search starts at the Bing RSS fallback.

The code expects the layout `/workspace/hypatia/` and `/workspace/bin/`:

```bash
mkdir -p /workspace/hypatia /workspace/bin
cp hypatia/* /workspace/hypatia/
cp bin/* /workspace/bin/ && chmod +x /workspace/bin/*
```

## Reading Room

```bash
hypatia-web            # http://127.0.0.1:8765/
```

- Two-column conversation view with Hypatia's portrait, a **Search the web** toggle, clickable source pills with a "Copied to shelves" badge, and **+ Add scroll (PDF / image)** upload.
- Answers stream token by token over Server-Sent Events.

## Antikythera brain panel

**I · Telemetry Orrery.** For every generated token, llama-server returns logprobs. `antikythera.py` turns them into Shannon entropy (in bits) over the reported candidates, the probability of the chosen token, and the runner-up tokens. The panel shows dials for Entropy, Confidence, Peak Surprise and Pulse (tokens/s). With the **Entropy Lens** on, each token in the answer is shaded by its entropy; hovering or clicking a token opens the **Token Orrery** inspector with the words she almost chose.

**II · Rotary Brain Knobs.** Brass knobs set the sampling parameters for the next turn:

| Knob | Parameter | Range |
| --- | --- | --- |
| Temp (Fire) | temperature | 0.00 – 1.60 |
| Top-P (Aper.) | top_p | 0.10 – 1.00 |
| Min-P (Sieve) | min_p | 0.00 – 0.30 |
| Rep. (Nov.) | repeat_penalty | 1.00 – 1.40 |
| Scroll Len | max_tokens | 128 – 1536 |

Presets: **Alexandrian** (default), **Geometer** (low temperature, precise), **Oracle** (high temperature, metaphorical) and **Skeptic** (critical inquiry). Presets also add a short style instruction to the system prompt.

**III · Concept Algebra Gear.** Type an expression over concepts; each concept is embedded with `bge-small-en-v1.5`, the expression is evaluated in vector space, and the result lists the nearest lexicon concepts and the nearest scrolls on the shelves. Quoted phrases and parentheses are supported.

| Operator | Meaning |
| --- | --- |
| `a + b` | add the concept vectors |
| `a - b` | subtract |
| `a * b` | shared-polarity resonance: keeps dimensions where both agree in sign (geometric mean of magnitudes) |
| `a ^ b` | same resonance as `a * b` between two concepts; `a ^ k` (number) sharpens or flattens the vector |
| `a % b` | orthogonal strip: the part of `a` perpendicular to `b` (`a - proj_b(a)`) |
| `a / b` | concept ÷ concept: same orthogonal strip; concept ÷ number: scaling |
| `k * a`, `a / k` | scale a concept by a number |

Examples: `king - man + woman`, `astronomy + poetry`, `order ^ chaos`.

## Live web search and shelving

Search tries, in order, `ddgs`, Bing RSS, Google News RSS, and the Wikipedia search API, stopping at the first backend that returns usable results. In `auto` mode, greetings and purely creative requests skip the web; factual cues, questions, and longer queries trigger it.

A junk guard drops results before they reach the prompt or the shelves:

- news front pages, i.e. a known news domain at root path `/` (`foxnews.com`, `cnn.com`, `apnews.com`, `abcnews.go.com`, `news.google.com`, and similar);
- results that share no keyword with the query.

"Alexandria always made copies": every kept source is written to `deck-mem` as a `[Web scroll]` entry tagged `web,auto-shelved`, deduplicated by canonical URL (tracking parameters stripped). Shelving runs in a background thread so it does not hold up streaming.

## PDF and OCR ingestion

`ingest.py` detects the type by magic bytes and extension:

- **PDF:** `pdftotext`; if the text layer is sparse (likely a scan), pages are rendered with `pdftoppm` at 200 dpi and read with `tesseract`.
- **Images** (png, jpg, webp, tif, bmp, gif): `tesseract`.
- **HTML / text:** cleaned text, with navigation and script removed.

Text is chunked (about 1400 characters with overlap), labelled `[Scroll: … | date]`, and shelved with deduplication: URLs by canonical form, local files by `scroll:<filename>:<sha256-12>`, with `#part i/n` suffixes for multi-chunk scrolls.

## Command line

```bash
hypatia "What did Hypatia teach?"        # grounded in deck-mem + web search (auto)
hypatia --web "latest Antikythera research"
hypatia --no-web "offline answer from the shelves only"
hypatia ingest paper.pdf                 # PDF / image (OCR) / text file
hypatia ingest https://example.org/scroll.pdf
hypatia chat                             # /web on|off|auto, /ingest <file|url>, /search <q>, /remember <text>, /rag on|off
hypatia --json "question"                # machine-readable answer with sources

deck-mem query "Antikythera" --top 5     # search the shelves
deck-mem stats
```

## HTTP endpoints (Reading Room)

| Route | Purpose |
| --- | --- |
| `GET /` | Reading Room + Antikythera panel |
| `GET /api/health` | warm-server status, model, enabled features, `deck-mem` stats |
| `GET /api/search` | shelf search |
| `POST /api/chat`, `POST /api/chat/stream` | answers; the stream carries per-token telemetry |
| `POST /api/concept-math` | Concept Algebra |
| `POST /api/ingest` | upload a scroll or ingest a URL |
| `POST /api/remember` | save a note to the shelves |

## Note on the recovered modules

`web_search.py` and `ingest.py` were reconstructed from their compiled Python 3.13 bytecode after the original sources were lost, then checked against that bytecode function by function and by differential tests. The junk-result guard in `web_search.py` is new.
