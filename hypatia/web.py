#!/usr/bin/env python3
"""hypatia-web: Alexandrian Reading Room + Antikythera Brain Instrument Panel.

  hypatia-web [--host 127.0.0.1] [--port 8765]

Routes all inference through the warm Gemma-3-12B llama-server on 127.0.0.1:8766
with live per-token logprobs, Shannon entropy telemetry, rotary sampling knobs,
Concept Algebra (bge-small-en-v1.5 + deck-mem), live web search + auto-shelving,
and PDF/image OCR ingestion.
"""

import argparse
import base64
import importlib.machinery
import importlib.util
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = "/workspace/hypatia"
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import antikythera as ak

SYSTEM_PROMPT = os.path.join(HERE, "system_prompt.txt")
AVATAR = os.path.join(HERE, "hypatia-icon-ofey.jpg")
DECK_MEM = "/workspace/bin/deck-mem"
LLAMA = os.environ.get("HYPATIA_LLAMA_URL", "http://127.0.0.1:8766").rstrip("/")
SCRATCH = "/tmp/deck/hypatia"
os.makedirs(SCRATCH, exist_ok=True)

MIN_COSINE = 0.62
MIN_FTS_COSINE = 0.55
MAX_EXCERPT_CHARS = 900


def _load_optional_module(name):
    """Import module from /workspace/hypatia, falling back to __pycache__/*.pyc if needed."""
    try:
        return __import__(name)
    except Exception:
        pass
    pyc_dir = os.path.join(HERE, "__pycache__")
    if os.path.isdir(pyc_dir):
        for fn in sorted(os.listdir(pyc_dir)):
            if fn.startswith(name + ".") and fn.endswith(".pyc"):
                path = os.path.join(pyc_dir, fn)
                try:
                    loader = importlib.machinery.SourcelessFileLoader(name, path)
                    spec = importlib.util.spec_from_loader(name, loader)
                    mod = importlib.util.module_from_spec(spec)
                    sys.modules[name] = mod
                    loader.exec_module(mod)
                    return mod
                except Exception:
                    pass
    return None


ingest_mod = _load_optional_module("ingest")
web_search_mod = _load_optional_module("web_search")


def load_system_prompt():
    try:
        with open(SYSTEM_PROMPT, encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return "You are Hypatia of Alexandria, the deck's librarian: witty, warm, exact."


def warm_status():
    """Query the warm llama-server on 127.0.0.1:8766/v1/models."""
    url = LLAMA + "/v1/models"
    try:
        with urllib.request.urlopen(url, timeout=2.5) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
        models = data.get("data") or data.get("models") or []
        m0 = models[0] if models else {}
        model_id = m0.get("id") or m0.get("model") or m0.get("name") or "gemma-3-12b"
        base = os.path.basename(str(model_id))
        low = base.lower()
        if "12b" in low:
            label = "Gemma-3-12B"
        elif "4b" in low:
            label = "Gemma-3-4B"
        elif "27b" in low:
            label = "Gemma-3-27B"
        else:
            label = base[:28]
        meta = m0.get("meta") or {}
        return {
            "warm": True,
            "warm_status": "ready",
            "model_id": model_id,
            "model": base,
            "model_label": label,
            "n_ctx": int(meta.get("n_ctx") or 4096),
            "n_params": meta.get("n_params"),
            "ftype": meta.get("ftype"),
        }
    except Exception as e:
        return {
            "warm": False,
            "warm_status": "offline: %s" % e,
            "model_id": "",
            "model": "gemma-3-12b (offline)",
            "model_label": "Gemma-3-12B",
            "n_ctx": 4096,
        }


def search_memory(query, limit=5):
    """Query deck-mem hybrid search and return (relevant, all_hits, error)."""
    query = (query or "").strip()
    if not query:
        return [], [], None
    try:
        p = subprocess.run(
            [DECK_MEM, "query", query, "--top", str(limit), "--json"],
            capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL
        )
    except Exception as e:
        return [], [], "deck-mem failed: %s" % e
    if p.returncode != 0:
        return [], [], "deck-mem exited %d" % p.returncode
    try:
        data = json.loads(p.stdout)
    except ValueError:
        return [], [], "deck-mem returned non-JSON"
    hits = []
    rel = []
    for r in data.get("results", []) or []:
        cos = float(r.get("cosine") or 0.0)
        fts = r.get("fts_rank")
        is_rel = (cos >= MIN_COSINE) or (fts is not None and cos >= MIN_FTS_COSINE)
        item = {
            "id": r.get("id"),
            "key": "#%s" % r.get("id"),
            "score": round(float(r.get("score") or 0.0), 4),
            "cosine": round(cos, 4),
            "fts_rank": fts,
            "agent": r.get("agent") or "",
            "kind": r.get("kind") or "",
            "src": r.get("src") or "",
            "text": (r.get("text") or "")[:MAX_EXCERPT_CHARS],
            "relevant": is_rel,
        }
        hits.append(item)
        if is_rel:
            rel.append(item)
    return rel, hits, None


def remember_text(text):
    text = (text or "").strip()
    if not text:
        return {"ok": False, "error": "empty text"}
    try:
        p = subprocess.run(
            [DECK_MEM, "put", "--agent", "hypatia", "--kind", "note", "--src", "reading-room", "--", text],
            capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL
        )
        if p.returncode == 0:
            return {"ok": True, "output": p.stdout.strip()}
        return {"ok": False, "error": (p.stderr or p.stdout or "deck-mem put failed").strip()[:300]}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def clean_history(raw_hist):
    out = []
    for m in raw_hist or []:
        if isinstance(m, dict) and m.get("role") in ("user", "assistant") and isinstance(m.get("content"), str):
            c = m["content"].strip()
            if c:
                out.append({"role": m["role"], "content": c[:3000]})
    return out[-12:]


def build_messages(question, history, memories, web_block, brain):
    sys_parts = [load_system_prompt()]
    if brain.get("system_addendum"):
        sys_parts.append(brain["system_addendum"])
    if memories:
        lines = ["Relevant scrolls from the shelves (cite by #id when used):"]
        for m in memories[:5]:
            lines.append("- [%s] (%s, src=%s): %s" % (m["key"], m["kind"], m["src"], m["text"]))
        sys_parts.append("\n".join(lines))
    if web_block:
        sys_parts.append(web_block)
    msgs = [{"role": "system", "content": "\n\n".join(sys_parts)}]
    msgs.extend(history)
    msgs.append({"role": "user", "content": question})
    return msgs


def run_web_search(question, web_flag):
    """Run live web search + auto-shelving if enabled and web_search module is available."""
    if not web_flag or web_search_mod is None:
        return None, ""
    try:
        res = web_search_mod.search_web(question, max_results=5, fetch_top=1, auto_shelve=True, shelve_async=True)
        block = web_search_mod.format_web_block(res) if res else ""
        items = []
        for r in (res or {}).get("results") or []:
            items.append({
                "title": r.get("title") or r.get("url") or "Source",
                "url": r.get("url") or "",
                "domain": r.get("domain") or "",
                "snippet": (r.get("snippet") or "")[:240],
            })
        payload = {
            "query": (res or {}).get("query") or question,
            "results": items,
            "copied_to_shelves": bool(items),
            "engine": (res or {}).get("engine") or "web",
        }
        return payload, block
    except Exception as e:
        return {"query": question, "results": [], "copied_to_shelves": False, "error": str(e)}, ""


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Hypatia · Alexandrian Reading Room &amp; Antikythera Mechanism</title>
<link rel="icon" href="data:,">
<style>
  :root{
    --papyrus:#f3e6c8; --papyrus-2:#e7d3a7; --sheet:#fbf3df; --ink:#2b1f14; --ink-soft:#5b4731;
    --brass:#b8893a; --brass-dark:#8c6223; --brass-hi:#dfba6b; --bronze-bg:#2a2016; --bronze-panel:#34271a;
    --bronze-edge:#6f4f20; --verdigris:#3d7a6e; --verdigris-hi:#5fa899; --terra:#b55239; --lapis:#23497a;
    --line:#d5bc89; --shadow:0 8px 24px rgba(55,35,12,.18);
    --mono:ui-monospace,Menlo,Consolas,monospace;
  }
  *{box-sizing:border-box}
  html,body{height:100%}
  body{
    margin:0; color:var(--ink); height:100vh; overflow:hidden;
    font-family:"Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif;
    background:
      radial-gradient(1200px 500px at 50% -200px, rgba(255,225,150,.55), transparent 70%),
      repeating-linear-gradient(90deg, rgba(120,80,30,.032) 0 2px, transparent 2px 7px),
      linear-gradient(180deg,var(--papyrus),var(--papyrus-2));
    display:flex; flex-direction:column;
  }
  header{
    flex:none; padding:7px 14px; border-bottom:1px solid var(--line);
    display:flex; align-items:center; gap:10px; flex-wrap:wrap;
    background:linear-gradient(180deg, rgba(255,248,228,.9), rgba(246,232,199,.6));
  }
  .seal{width:38px;height:38px;border-radius:50%;flex:none;object-fit:cover;border:2px solid var(--brass);
        box-shadow:0 2px 8px rgba(0,0,0,.22);background:#f4e6c8}
  h1{font-size:18px;margin:0;letter-spacing:.25px;font-weight:600;white-space:nowrap}
  .pill{font-size:12px;padding:3px 9px;border-radius:999px;border:1px solid var(--line);
        background:#fff8e6;color:var(--ink-soft);font-family:var(--mono);white-space:nowrap}
  .pill.warm{border-color:#8cb8ab;background:#e7f4f0;color:#23574d}
  .pill.cold{border-color:#d8b775;background:#fcf1d6;color:#7b5318}
  .pill.down{border-color:#d69989;background:#fbe9e4;color:#8a331e}
  .controls{margin-left:auto;display:flex;gap:8px;align-items:center;flex-wrap:wrap;font-size:13px}
  .switch{display:inline-flex;align-items:center;gap:5px;cursor:pointer;user-select:none}
  .switch input{accent-color:var(--verdigris);width:15px;height:15px}
  button{
    font:inherit; cursor:pointer; border-radius:999px; border:1px solid var(--brass);
    background:linear-gradient(180deg,#fff7e2,#edd7a8); color:var(--ink); padding:5px 12px;
    transition:filter .15s, transform .08s;
  }
  button:hover:not(:disabled){filter:brightness(1.03)}
  button:active:not(:disabled){transform:translateY(1px)}
  button:disabled{opacity:.5;cursor:default}
  button.primary{background:linear-gradient(180deg,#2f5b93,var(--lapis));color:#fff6e0;border-color:#1b3a63}
  button.brass-btn{
    background:linear-gradient(180deg,#c99b49,#8c6223); color:#fff7e3;
    border:1px solid #6b4917; font-weight:600; box-shadow:inset 0 1px 0 rgba(255,240,190,.4);
  }
  button.brass-btn.active{
    background:linear-gradient(180deg,#3d7a6e,#275249); border-color:#1b3a33;
  }
  button.ghost{background:transparent;border-color:var(--line);color:var(--ink-soft)}
  .ingest-toast{font-size:12px;padding:3px 9px;border-radius:999px;display:none;max-width:280px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .ingest-toast.ok{display:inline-block;background:#e7f4f0;border:1px solid #8cb8ab;color:#23574d}
  .ingest-toast.err{display:inline-block;background:#fbe9e4;border:1px solid #d69989;color:#8a331e}
  .ingest-toast.busy{display:inline-block;background:#fcf1d6;border:1px solid #d8b775;color:#7b5318}

  /* ===================== ANTIKYTHERA MECHANISM DECK ===================== */
  #antikythera-deck{
    flex:none; border-bottom:2px solid var(--bronze-edge);
    background:
      radial-gradient(900px 180px at 18% 0%, rgba(184,137,58,.18), transparent 70%),
      radial-gradient(700px 180px at 85% 0%, rgba(61,122,110,.15), transparent 70%),
      linear-gradient(180deg, #35271a 0%, #261c12 100%);
    color:#f3e4c3;
    padding:9px 14px 10px;
    box-shadow:inset 0 1px 0 rgba(235,198,125,.28), 0 6px 18px rgba(35,22,8,.28);
  }
  #antikythera-deck.collapsed{display:none}
  .deck-grid{
    display:grid; grid-template-columns: 1.15fr 1.05fr 1.15fr; gap:10px; align-items:stretch;
  }
  .comp{
    position:relative; border:1px solid #755628; border-radius:10px;
    background:linear-gradient(180deg, rgba(64,47,30,.92), rgba(40,29,19,.95));
    padding:7px 10px 8px;
    box-shadow:inset 0 1px 0 rgba(223,186,107,.22), inset 0 -1px 0 rgba(0,0,0,.45);
    display:flex; flex-direction:column; gap:6px; min-width:0;
  }
  .comp-head{
    display:flex; align-items:center; justify-content:space-between; gap:8px;
    border-bottom:1px solid rgba(184,137,58,.32); padding-bottom:4px;
  }
  .comp-title{
    font-size:11.5px; letter-spacing:1.1px; text-transform:uppercase;
    color:var(--brass-hi); font-weight:600;
  }
  .comp-sub{font-size:11px; color:#c8b48e; font-family:var(--mono)}

  /* Compartment A: Orrery Gears + Brass Dials */
  .orrery-row{display:flex; align-items:center; gap:8px}
  .gear-box{
    width:82px; height:82px; flex:none; border-radius:50%;
    background:radial-gradient(circle at 40% 35%, #463420, #1f160e);
    border:1.5px solid var(--brass); box-shadow:inset 0 2px 8px rgba(0,0,0,.6);
    display:grid; place-items:center;
  }
  .dials-grid{
    flex:1; display:grid; grid-template-columns:repeat(4, 1fr); gap:5px; min-width:0;
  }
  .dial{
    background:radial-gradient(circle at 50% 30%, #3d2e1e, #21180f);
    border:1px solid #6d4f24; border-radius:8px; padding:3px 3px 4px;
    display:flex; flex-direction:column; align-items:center; min-width:0;
  }
  .dial svg{width:100%; max-width:68px; height:40px; display:block}
  .dial-val{font-family:var(--mono); font-size:11.5px; color:#f9e8c3; font-weight:600; line-height:1.1}
  .dial-lbl{font-size:9.5px; letter-spacing:.5px; text-transform:uppercase; color:#c4ae86; margin-top:1px; text-align:center}
  .ctx-row{display:flex; align-items:center; gap:8px; font-size:11px; font-family:var(--mono); color:#d8c49e}
  .ctx-track{flex:1; height:7px; border-radius:999px; background:#1b130b; border:1px solid #6b4e24; overflow:hidden}
  .ctx-fill{height:100%; width:0%; background:linear-gradient(90deg, var(--verdigris), var(--brass-hi), var(--terra)); transition:width .25s}
  .lens-switch{display:inline-flex; align-items:center; gap:5px; font-size:11.5px; color:#e9d6b0; cursor:pointer; user-select:none}
  .lens-switch input{accent-color:var(--verdigris-hi); width:14px; height:14px}

  /* Compartment B: Rotary Brass Knobs + Presets */
  .knobs-row{display:grid; grid-template-columns:repeat(5, 1fr); gap:6px; align-items:start}
  .knob-wrap{display:flex; flex-direction:column; align-items:center; gap:2px; user-select:none}
  .knob-svg{width:54px; height:54px; cursor:ns-resize; touch-action:none; display:block}
  .knob-svg:hover .knob-cap{filter:brightness(1.12)}
  .knob-val{font-family:var(--mono); font-size:11px; color:#fae8c2; font-weight:600}
  .knob-lbl{font-size:9.5px; letter-spacing:.4px; text-transform:uppercase; color:#c4ae86; text-align:center; line-height:1.15}
  .presets-row{display:flex; gap:5px; flex-wrap:wrap; margin-top:auto}
  .preset-btn{
    flex:1; min-width:68px; font-size:11px; padding:3px 7px; border-radius:6px;
    border:1px solid #755628; background:linear-gradient(180deg,#4c3823,#2f2214);
    color:#ebd8b2; letter-spacing:.3px;
  }
  .preset-btn.active{
    border-color:var(--verdigris-hi); background:linear-gradient(180deg,#3b756a,#244b43);
    color:#f7fff9; box-shadow:0 0 8px rgba(95,168,153,.35);
  }

  /* Compartment C: Concept Algebra Gear */
  .ca-form{display:flex; gap:5px}
  .ca-input{
    flex:1; min-width:0; padding:5px 8px; border-radius:7px;
    border:1px solid #7e5d2b; background:#1c140c; color:#faeccd;
    font-family:var(--mono); font-size:12px; outline:none;
  }
  .ca-input:focus{border-color:var(--brass-hi)}
  .ca-chips{display:flex; gap:4px; flex-wrap:wrap}
  .ca-chip{
    font-size:10.5px; font-family:var(--mono); padding:2px 6px; border-radius:999px;
    border:1px solid #6b4e24; background:#2b2014; color:#dbc499; cursor:pointer;
  }
  .ca-chip:hover{border-color:var(--brass-hi); color:#fff4d8}
  .ca-legend{font-size:10.5px; color:#b9a37b; font-family:var(--mono)}
  .ca-out{
    background:rgba(22,15,9,.72); border:1px solid #5e441f; border-radius:7px;
    padding:5px 7px; font-size:11.5px; min-height:58px; display:flex; flex-direction:column; gap:4px;
  }
  .ca-pills{display:flex; flex-wrap:wrap; gap:4px; align-items:center}
  .ca-pill{
    font-family:var(--mono); font-size:11px; padding:1px 7px; border-radius:999px;
    background:linear-gradient(180deg,#523c22,#382816); border:1px solid var(--brass); color:#fcecc8;
  }
  .ca-pill .sim{color:var(--verdigris-hi); margin-left:3px}
  .ca-shelf{font-size:11px; color:#cbb792; white-space:nowrap; overflow:hidden; text-overflow:ellipsis}
  .ca-foot{display:flex; align-items:center; justify-content:space-between; gap:6px; margin-top:2px}
  .ca-angle{font-family:var(--mono); font-size:10.5px; color:#e5c37a}
  .ca-feed{font-size:11px; padding:2px 9px; border-radius:999px}

  /* ===================== TWO-BAR READING ROOM ===================== */
  main{
    flex:1; min-height:0; display:grid; grid-template-columns: 340px 1fr; gap:12px;
    padding:10px 14px 12px; overflow:hidden;
  }
  .bar{
    display:flex; flex-direction:column; min-height:0; border:1px solid var(--line);
    border-radius:14px; background:rgba(251,243,223,.72); box-shadow:var(--shadow); overflow:hidden;
  }
  .bar-head{
    flex:none; padding:8px 12px; border-bottom:1px solid var(--line);
    display:flex; align-items:center; justify-content:space-between;
    background:linear-gradient(180deg, rgba(255,248,228,.9), rgba(243,228,195,.65));
    font-size:13px; letter-spacing:.5px; font-variant:small-caps; font-weight:600; color:var(--ink-soft);
  }
  .bar-head .cnt{font-family:var(--mono); font-size:11.5px; color:var(--brass-dark)}
  #qlist{flex:1; overflow-y:auto; padding:8px; display:flex; flex-direction:column; gap:7px}
  .qitem{
    padding:8px 10px; border-radius:10px; border:1px solid var(--line);
    background:#fffaf0; cursor:pointer; transition:border-color .15s, background .15s;
  }
  .qitem:hover{border-color:var(--brass); background:#fff4db}
  .qitem .qn{font-size:11px; font-family:var(--mono); color:var(--terra); font-weight:600}
  .qitem .qt{font-size:13.5px; margin-top:2px; line-height:1.35; overflow-wrap:anywhere}
  .empty{padding:18px 12px; text-align:center; color:var(--ink-soft); font-style:italic; font-size:14px}
  .composer{
    flex:none; padding:8px; border-top:1px solid var(--line);
    background:rgba(247,235,206,.85); display:flex; gap:7px; align-items:flex-end;
  }
  #input{
    flex:1; resize:none; min-height:42px; max-height:140px; padding:8px 10px;
    border-radius:10px; border:1px solid var(--brass); background:#fffdf7;
    color:var(--ink); font:inherit; font-size:14.5px; line-height:1.35; outline:none;
  }
  #input:focus{box-shadow:0 0 0 2px rgba(184,137,58,.3)}

  #answers{flex:1; overflow-y:auto; padding:12px 14px; display:flex; flex-direction:column; gap:12px}
  .welcome{text-align:center; padding:26px 16px; max-width:540px; margin:auto}
  .welcome-portrait{
    width:154px; height:154px; border-radius:16px; object-fit:cover;
    border:2px solid var(--brass); box-shadow:0 6px 20px rgba(70,45,15,.18);
    margin:0 auto 12px; display:block;
  }
  .welcome .big{font-size:19px; font-style:italic; color:var(--ink); line-height:1.4}
  .welcome .sub{font-size:13.5px; color:var(--ink-soft); margin-top:8px; line-height:1.45}

  .card{display:flex; gap:10px; align-items:flex-start}
  .avatar{width:34px;height:34px;border-radius:50%;flex:none;overflow:hidden;border:1.5px solid var(--brass);background:#f4e6c8}
  .avatar img{width:100%;height:100%;object-fit:cover;display:block}
  .sheet{
    flex:1; min-width:0; background:var(--sheet); border:1px solid var(--line);
    border-radius:15px; border-top-left-radius:4px; padding:10px 14px 11px;
    box-shadow:0 2px 8px rgba(70,45,15,.08);
  }
  .card.flash .sheet{box-shadow:0 0 0 3px rgba(61,122,110,.35)}
  .qhead{display:flex; gap:8px; align-items:baseline; border-bottom:1px dashed var(--line); padding-bottom:5px; margin-bottom:8px; flex-wrap:wrap}
  .qhead .n{font-size:12px; font-family:var(--mono); color:var(--terra); font-weight:600}
  .qhead .q{font-style:italic; color:var(--ink-soft); overflow-wrap:anywhere; flex:1; font-size:14px}
  .qhead .lat{
    margin-left:auto; flex:none; font-size:11px; color:var(--ink-soft); border:1px solid var(--line);
    border-radius:999px; padding:1px 8px; background:#fff7e3; font-family:var(--mono);
  }
  .reply{line-height:1.6; overflow-wrap:anywhere; font-size:15.5px}
  .reply p{margin:.35em 0}
  .reply p:first-child{margin-top:0}
  .reply p:last-child{margin-bottom:0}
  .reply a{color:var(--lapis); text-decoration:underline; text-underline-offset:2px}
  .reply code{font-family:var(--mono); font-size:.88em; background:#f0e3c2; padding:1px 5px; border-radius:4px}
  .reply pre{white-space:pre-wrap; background:#f0e3c2; padding:8px 10px; border-radius:8px; font-size:.88em}
  .reply ul,.reply ol{margin:.3em 0 .3em 1.2em; padding:0}
  .cursor::after{content:"▍"; color:var(--brass); animation:blink 1s infinite}
  @keyframes blink{50%{opacity:.15}}
  .thinking{font-style:italic; color:var(--ink-soft)}
  .err{color:var(--terra)}

  /* Entropy Lens Token Spans */
  .tok-stream{white-space:pre-wrap; word-break:break-word}
  .tok{
    border-radius:3px; padding:0 .5px; cursor:pointer;
    transition:outline-color .1s, background .15s;
  }
  .tok:hover,.tok.selected{outline:1.5px solid var(--brass-dark); background-clip:padding-box}
  body.lens-on .tok.h0{background:rgba(61,122,110,.09)}
  body.lens-on .tok.h1{background:rgba(184,137,58,.15)}
  body.lens-on .tok.h2{background:rgba(209,136,42,.28)}
  body.lens-on .tok.h3{background:rgba(181,82,57,.34); border-bottom:1.5px solid rgba(181,82,57,.7)}
  .lens-key{
    display:flex; gap:8px; align-items:center; flex-wrap:wrap; font-size:11px;
    color:var(--ink-soft); font-family:var(--mono); margin-top:7px; padding-top:6px;
    border-top:1px dotted var(--line);
  }
  .sw{display:inline-block; width:10px; height:10px; border-radius:2px; vertical-align:middle; margin-right:3px}

  .meta{margin-top:8px; display:flex; gap:7px; flex-wrap:wrap; align-items:center}
  .websources{
    flex:1 1 100%; display:flex; flex-wrap:wrap; gap:6px; align-items:center;
    padding:6px 9px; border:1px solid #e1c79a; border-radius:10px;
    background:linear-gradient(180deg, rgba(255,247,226,.9), rgba(247,232,199,.7)); font-size:12px;
  }
  .websources .wlabel{color:var(--terra); font-variant:small-caps; letter-spacing:.5px; font-weight:600}
  .websources .wbadge{
    margin-left:auto; font-size:11px; color:#23574d; background:#e7f4f0;
    border:1px solid #8cb8ab; border-radius:999px; padding:1px 8px; white-space:nowrap;
  }
  .wpill{
    display:inline-flex; align-items:center; gap:5px; max-width:250px;
    padding:2px 8px; border-radius:999px; border:1px solid var(--brass);
    background:#fffaf0; color:var(--lapis); text-decoration:none;
    white-space:nowrap; overflow:hidden; text-overflow:ellipsis;
  }
  .wpill:hover{border-color:var(--terra); color:var(--terra)}
  .wpill .wdom{font-size:10.5px; color:var(--ink-soft)}
  details.shelves{flex:1 1 100%; border:1px dashed var(--line); border-radius:9px; background:rgba(255,250,236,.75); font-size:13px}
  details.shelves summary{cursor:pointer; padding:5px 9px; color:var(--lapis); font-variant:small-caps; letter-spacing:.4px}
  .hit{padding:6px 9px; border-top:1px solid #eadcb9}
  .hit.dim{opacity:.6}
  .hit .k{font-weight:600; color:var(--terra)}
  .hit .nums{color:var(--ink-soft); font-family:var(--mono); font-size:11.5px}
  .hit .src{color:var(--lapis); font-size:12px; word-break:break-all}
  .hit .txt{margin-top:3px; white-space:pre-wrap; font-size:12.5px}
  .save{font-size:12px; padding:3px 9px}
  .saved{color:#23574d; font-size:12px}

  /* ===================== TOKEN ORRERY INSPECTOR POPOVER ===================== */
  #tok-popover{
    position:fixed; z-index:999; display:none; width:285px;
    background:linear-gradient(180deg, #35271a, #231910); color:#f6e7c6;
    border:1.5px solid var(--brass); border-radius:10px; padding:9px 11px;
    box-shadow:0 12px 30px rgba(20,12,4,.45); font-family:var(--mono); font-size:11.5px;
  }
  #tok-popover.open{display:block}
  .tp-head{display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid rgba(184,137,58,.35); padding-bottom:5px; margin-bottom:6px}
  .tp-chosen{font-size:13px; color:#fff5d8; background:#4b3721; padding:1px 6px; border-radius:5px; border:1px solid var(--brass)}
  .tp-stats{display:flex; gap:10px; color:#d7c196; margin-bottom:6px; font-size:11px}
  .tp-bars{display:flex; flex-direction:column; gap:4px}
  .tp-row{display:grid; grid-template-columns: 78px 1fr 44px; gap:6px; align-items:center}
  .tp-tok{white-space:pre; overflow:hidden; text-overflow:ellipsis; color:#f2dfba}
  .tp-track{height:8px; background:#181009; border:1px solid #5c431f; border-radius:999px; overflow:hidden}
  .tp-bar{height:100%; background:linear-gradient(90deg, var(--verdigris), var(--brass-hi))}
  .tp-bar.chosen{background:linear-gradient(90deg, var(--brass), var(--terra))}
  .tp-pct{text-align:right; color:#e5c98b}

  @media (max-width:1050px){
    .deck-grid{grid-template-columns:1fr}
    body{overflow:auto; height:auto; min-height:100vh}
    main{grid-template-columns:1fr; overflow:visible}
    #qlist{max-height:28vh}
    #answers{min-height:48vh; overflow:visible}
  }
</style>
</head>
<body class="lens-on">
<header>
  <img class="seal" src="/avatar.jpg" alt="Hypatia of Alexandria">
  <h1>Hypatia · Alexandrian Reading Room</h1>
  <span class="pill" id="model-pill">connecting…</span>
  <div class="controls">
    <button type="button" class="brass-btn active" id="toggle-ak" title="Toggle Antikythera Mechanism">⚙ Antikythera</button>
    <label class="switch"><input type="checkbox" id="rag" checked> Consult the shelves</label>
    <label class="switch"><input type="checkbox" id="web" checked> Search the web</label>
    <button type="button" id="add-scroll">+ Add scroll (PDF / image)</button>
    <input type="file" id="scroll-file" accept=".pdf,image/*,.txt,.md" style="display:none">
    <span class="ingest-toast" id="ingest-toast"></span>
    <button type="button" class="ghost" id="clear">New scroll</button>
  </div>
</header>

<!-- ===================== ANTIKYTHERA MECHANISM DECK ===================== -->
<section id="antikythera-deck" aria-label="Antikythera Brain Instrument Panel">
  <div class="deck-grid">
    <!-- COMPARTMENT A: LIVE TELEMETRY ORRERY -->
    <div class="comp">
      <div class="comp-head">
        <span class="comp-title">I · Telemetry Orrery</span>
        <label class="lens-switch"><input type="checkbox" id="entropy-lens" checked> Entropy Lens</label>
      </div>
      <div class="orrery-row">
        <div class="gear-box" title="Interlocked brass gears spin at Gemma-3-12B token velocity">
          <svg id="gears-svg" viewBox="0 0 100 100" width="76" height="76">
            <defs>
              <radialGradient id="brg" cx="35%" cy="30%" r="70%">
                <stop offset="0%" stop-color="#e8c778"/>
                <stop offset="55%" stop-color="#b8893a"/>
                <stop offset="100%" stop-color="#6b4a18"/>
              </radialGradient>
              <radialGradient id="vdg" cx="35%" cy="30%" r="70%">
                <stop offset="0%" stop-color="#6eb5a6"/>
                <stop offset="65%" stop-color="#3d7a6e"/>
                <stop offset="100%" stop-color="#20453d"/>
              </radialGradient>
            </defs>
            <g id="gear-a" transform="translate(36,42)"></g>
            <g id="gear-b" transform="translate(71,32)"></g>
            <g id="gear-c" transform="translate(65,68)"></g>
          </svg>
        </div>
        <div class="dials-grid">
          <div class="dial">
            <svg viewBox="0 0 80 46">
              <path d="M 10 40 A 30 30 0 0 1 70 40" fill="none" stroke="#5e4420" stroke-width="5" stroke-linecap="round"/>
              <path d="M 10 40 A 30 30 0 0 1 38 10" fill="none" stroke="#3d7a6e" stroke-width="3" stroke-linecap="round"/>
              <path d="M 52 12 A 30 30 0 0 1 70 40" fill="none" stroke="#b55239" stroke-width="3" stroke-linecap="round"/>
              <g id="needle-H" transform="rotate(-90 40 40)">
                <line x1="40" y1="40" x2="40" y2="13" stroke="#f6dfa4" stroke-width="2" stroke-linecap="round"/>
                <circle cx="40" cy="40" r="3.5" fill="#d9ae55"/>
              </g>
            </svg>
            <div class="dial-val" id="val-H">0.00 b</div>
            <div class="dial-lbl">Entropy</div>
          </div>
          <div class="dial">
            <svg viewBox="0 0 80 46">
              <path d="M 10 40 A 30 30 0 0 1 70 40" fill="none" stroke="#5e4420" stroke-width="5" stroke-linecap="round"/>
              <path d="M 45 11 A 30 30 0 0 1 70 40" fill="none" stroke="#3d7a6e" stroke-width="3" stroke-linecap="round"/>
              <g id="needle-C" transform="rotate(-90 40 40)">
                <line x1="40" y1="40" x2="40" y2="13" stroke="#7dd1be" stroke-width="2" stroke-linecap="round"/>
                <circle cx="40" cy="40" r="3.5" fill="#d9ae55"/>
              </g>
            </svg>
            <div class="dial-val" id="val-C">— %</div>
            <div class="dial-lbl">Confidence</div>
          </div>
          <div class="dial">
            <svg viewBox="0 0 80 46">
              <path d="M 10 40 A 30 30 0 0 1 70 40" fill="none" stroke="#5e4420" stroke-width="5" stroke-linecap="round"/>
              <path d="M 52 12 A 30 30 0 0 1 70 40" fill="none" stroke="#b55239" stroke-width="3" stroke-linecap="round"/>
              <g id="needle-P" transform="rotate(-90 40 40)">
                <line x1="40" y1="40" x2="40" y2="13" stroke="#e88a6e" stroke-width="2" stroke-linecap="round"/>
                <circle cx="40" cy="40" r="3.5" fill="#d9ae55"/>
              </g>
            </svg>
            <div class="dial-val" id="val-P">0.00 b</div>
            <div class="dial-lbl" id="lbl-P">Peak Surp.</div>
          </div>
          <div class="dial">
            <svg viewBox="0 0 80 46">
              <path d="M 10 40 A 30 30 0 0 1 70 40" fill="none" stroke="#5e4420" stroke-width="5" stroke-linecap="round"/>
              <path d="M 28 13 A 30 30 0 0 1 65 25" fill="none" stroke="#b8893a" stroke-width="3" stroke-linecap="round"/>
              <g id="needle-T" transform="rotate(-90 40 40)">
                <line x1="40" y1="40" x2="40" y2="13" stroke="#f6dfa4" stroke-width="2" stroke-linecap="round"/>
                <circle cx="40" cy="40" r="3.5" fill="#d9ae55"/>
              </g>
            </svg>
            <div class="dial-val" id="val-T">0.0 t/s</div>
            <div class="dial-lbl">Pulse</div>
          </div>
        </div>
      </div>
      <div class="ctx-row">
        <span>CTX</span>
        <div class="ctx-track"><div class="ctx-fill" id="ctx-fill"></div></div>
        <span id="ctx-txt">0 / 4096</span>
      </div>
    </div>

    <!-- COMPARTMENT B: ROTARY BRAIN KNOBS -->
    <div class="comp">
      <div class="comp-head">
        <span class="comp-title">II · Rotary Brain Knobs</span>
        <span class="comp-sub">drag · wheel · dbl-click reset</span>
      </div>
      <div class="knobs-row" id="knobs-row"></div>
      <div class="presets-row" id="presets-row">
        <button type="button" class="preset-btn active" data-preset="alexandrian">Alexandrian</button>
        <button type="button" class="preset-btn" data-preset="geometer">Geometer</button>
        <button type="button" class="preset-btn" data-preset="oracle">Oracle</button>
        <button type="button" class="preset-btn" data-preset="skeptic">Skeptic</button>
      </div>
    </div>

    <!-- COMPARTMENT C: CONCEPT ALGEBRA GEAR -->
    <div class="comp">
      <div class="comp-head">
        <span class="comp-title">III · Concept Algebra Gear</span>
        <span class="comp-sub">bge-small-en-v1.5</span>
      </div>
      <form class="ca-form" id="ca-form">
        <input type="text" class="ca-input" id="ca-input" placeholder="king - man + woman" value="king - man + woman" autocomplete="off">
        <button type="submit" class="brass-btn" id="ca-go">Compute</button>
      </form>
      <div class="ca-chips" id="ca-chips">
        <span class="ca-chip" data-expr="king - man + woman">king - man + woman</span>
        <span class="ca-chip" data-expr="astronomy ^ poetry">astronomy ^ poetry</span>
        <span class="ca-chip" data-expr="order ^ chaos">order ^ chaos</span>
        <span class="ca-chip" data-expr="truth % dogma">truth % dogma</span>
        <span class="ca-chip" data-expr="paris - france + egypt">paris - france + egypt</span>
      </div>
      <div class="ca-legend">+ combine · - subtract · ^ resonance · % orthogonal · * weight</div>
      <div class="ca-out" id="ca-out">
        <div style="color:#b9a37b;font-style:italic">Turn the gear to compute nearest concepts &amp; shelf scrolls…</div>
      </div>
    </div>
  </div>
</section>

<!-- ===================== TWO-BAR READING ROOM ===================== -->
<main>
  <section class="bar" aria-label="Questions">
    <div class="bar-head"><span>Questions</span><span class="cnt" id="qcnt">0</span></div>
    <div id="qlist"><div class="empty" id="qempty">Your questions will collect here.</div></div>
    <div class="composer">
      <textarea id="input" rows="2" placeholder="Ask Hypatia anything… (Enter to send, Shift+Enter for newline)"></textarea>
      <button type="button" class="primary" id="send">Ask</button>
    </div>
  </section>

  <section class="bar" aria-label="Hypatia's Answers">
    <div class="bar-head"><span>Hypatia’s Answers</span><span class="cnt" id="acnt">hover/click any token to inspect</span></div>
    <div id="answers">
      <div class="welcome" id="welcome">
        <img class="welcome-portrait" src="/avatar.jpg" alt="Hypatia of Alexandria, charcoal portrait">
        <div class="big">“Come in, come in. The sun is on the harbour, the brass gears are meshed, and the scrolls are in order.”</div>
        <div class="sub">Warm Gemma-3-12B with live Shannon-entropy telemetry, rotary sampling knobs, Concept Algebra, live web search (copied to shelves), and PDF/image OCR.</div>
      </div>
    </div>
  </section>
</main>

<!-- TOKEN ORRERY INSPECTOR POPOVER -->
<div id="tok-popover" role="dialog" aria-label="Token Orrery Inspector">
  <div class="tp-head">
    <span style="color:#dfba6b;letter-spacing:.6px;text-transform:uppercase;font-size:10.5px">Token Orrery</span>
    <span class="tp-chosen" id="tp-chosen"></span>
  </div>
  <div class="tp-stats">
    <span>p = <strong id="tp-prob" style="color:#fff4d4"></strong></span>
    <span>H = <strong id="tp-H" style="color:#e88a6e"></strong> bits</span>
  </div>
  <div class="tp-bars" id="tp-bars"></div>
</div>

<script>
(function(){
  const $ = id => document.getElementById(id);
  const modelPill = $('model-pill');
  const akDeck = $('antikythera-deck');
  const toggleAk = $('toggle-ak');
  const ragBox = $('rag');
  const webBox = $('web');
  const lensBox = $('entropy-lens');
  const addScrollBtn = $('add-scroll');
  const scrollFile = $('scroll-file');
  const ingestToast = $('ingest-toast');
  const qlist = $('qlist');
  const answers = $('answers');
  const input = $('input');
  const send = $('send');
  const qcnt = $('qcnt');
  const popover = $('tok-popover');

  let turns = [];
  try { turns = JSON.parse(sessionStorage.getItem('hypatia-ak-turns') || '[]'); } catch(e){ turns = []; }
  if (!Array.isArray(turns)) turns = [];
  let busy = false;
  let activePreset = 'alexandrian';
  let lastConceptRes = null;

  // ===================== SVG INTERLOCKED GEARS =====================
  function buildGear(groupEl, rOuter, rInner, teeth, fillUrl){
    const pts = [];
    const step = (Math.PI * 2) / teeth;
    for (let i = 0; i < teeth; i++){
      const a0 = i * step;
      const a1 = a0 + step * 0.22;
      const a2 = a0 + step * 0.34;
      const a3 = a0 + step * 0.66;
      const a4 = a0 + step * 0.78;
      pts.push((Math.cos(a0)*rInner).toFixed(2)+','+(Math.sin(a0)*rInner).toFixed(2));
      pts.push((Math.cos(a1)*rInner).toFixed(2)+','+(Math.sin(a1)*rInner).toFixed(2));
      pts.push((Math.cos(a2)*rOuter).toFixed(2)+','+(Math.sin(a2)*rOuter).toFixed(2));
      pts.push((Math.cos(a3)*rOuter).toFixed(2)+','+(Math.sin(a3)*rOuter).toFixed(2));
      pts.push((Math.cos(a4)*rInner).toFixed(2)+','+(Math.sin(a4)*rInner).toFixed(2));
    }
    const rHole = rInner * 0.42;
    const html =
      '<polygon points="' + pts.join(' ') + '" fill="url(#' + fillUrl + ')" stroke="#4c3312" stroke-width="1"/>' +
      '<circle r="' + (rInner*0.76).toFixed(1) + '" fill="none" stroke="rgba(255,235,180,.35)" stroke-width="1"/>' +
      '<line x1="' + (-rInner*0.7) + '" y1="0" x2="' + (rInner*0.7) + '" y2="0" stroke="#4c3312" stroke-width="2"/>' +
      '<line x1="0" y1="' + (-rInner*0.7) + '" x2="0" y2="' + (rInner*0.7) + '" stroke="#4c3312" stroke-width="2"/>' +
      '<circle r="' + rHole.toFixed(1) + '" fill="#24190f" stroke="#dfba6b" stroke-width="1.3"/>' +
      '<circle r="' + (rHole*0.35).toFixed(1) + '" fill="#dfba6b"/>';
    groupEl.innerHTML = html;
  }
  const gearA = $('gear-a'), gearB = $('gear-b'), gearC = $('gear-c');
  buildGear(gearA, 25, 20, 14, 'brg');
  buildGear(gearB, 16, 12.5, 10, 'vdg');
  buildGear(gearC, 19, 15, 12, 'brg');

  let gearAngle = 0, gearVel = 0, targetVel = 0, lastFrame = performance.now();
  function tickGears(now){
    const dt = Math.min(0.1, (now - lastFrame) / 1000);
    lastFrame = now;
    gearVel += (targetVel - gearVel) * Math.min(1, dt * 6);
    if (Math.abs(gearVel) > 0.05){
      gearAngle = (gearAngle + gearVel * dt) % 3600;
      gearA.setAttribute('transform', 'translate(36,42) rotate(' + (gearAngle).toFixed(1) + ')');
      gearB.setAttribute('transform', 'translate(71,32) rotate(' + (-gearAngle * 1.4 + 14).toFixed(1) + ')');
      gearC.setAttribute('transform', 'translate(65,68) rotate(' + (-gearAngle * 1.16 + 8).toFixed(1) + ')');
    }
    requestAnimationFrame(tickGears);
  }
  requestAnimationFrame(tickGears);

  function setDial(needleId, frac){
    const f = Math.max(0, Math.min(1, frac));
    const deg = -90 + f * 180;
    $(needleId).setAttribute('transform', 'rotate(' + deg.toFixed(1) + ' 40 40)');
  }
  function updateTelemetryUI(s){
    if (!s) return;
    const H = Number(s.mean_H != null ? s.mean_H : (s.mean_entropy || 0));
    const C = Number(s.mean_conf || 0);
    const P = Number(s.peak_H != null ? s.peak_H : (s.peak_entropy || 0));
    const T = Number(s.tps != null ? s.tps : (s.tok_per_s || 0));
    const pt = s.peak_t != null ? s.peak_t : (s.peak_token || '');
    setDial('needle-H', H / 3.5);
    setDial('needle-C', C / 100);
    setDial('needle-P', P / 5.0);
    setDial('needle-T', T / 10.0);
    $('val-H').textContent = H.toFixed(2) + ' b';
    $('val-C').textContent = C > 0 ? C.toFixed(0) + ' %' : '— %';
    $('val-P').textContent = P.toFixed(2) + ' b';
    $('lbl-P').textContent = pt ? ('Peak: ' + pt.trim().slice(0,8)) : 'Peak Surp.';
    $('val-T').textContent = T.toFixed(1) + ' t/s';
    if (busy) targetVel = Math.max(28, Math.min(180, T * 22));
    if (s.used_ctx != null && s.ctx_limit){
      const pct = Math.min(100, (100 * s.used_ctx / s.ctx_limit));
      $('ctx-fill').style.width = pct.toFixed(1) + '%';
      $('ctx-txt').textContent = s.used_ctx + ' / ' + s.ctx_limit;
    }
  }

  // ===================== ROTARY BRASS KNOBS =====================
  const KNOB_SPECS = [
    { key:'temperature',    label:'Temp (Fire)',    min:0.00, max:1.60, step:0.05, def:0.70, fmt:v=>v.toFixed(2) },
    { key:'top_p',          label:'Top-P (Aper.)',  min:0.10, max:1.00, step:0.01, def:0.95, fmt:v=>v.toFixed(2) },
    { key:'min_p',          label:'Min-P (Sieve)',  min:0.00, max:0.30, step:0.01, def:0.05, fmt:v=>v.toFixed(2) },
    { key:'repeat_penalty', label:'Rep. (Nov.)',    min:1.00, max:1.40, step:0.01, def:1.10, fmt:v=>v.toFixed(2) },
    { key:'max_tokens',     label:'Scroll Len',     min:128,  max:1536, step:32,   def:512,  fmt:v=>String(Math.round(v)) }
  ];
  const PRESET_VALS = {
    alexandrian: { temperature:0.70, top_p:0.95, min_p:0.05, repeat_penalty:1.10, max_tokens:512 },
    geometer:    { temperature:0.20, top_p:0.85, min_p:0.08, repeat_penalty:1.05, max_tokens:512 },
    oracle:      { temperature:1.15, top_p:0.98, min_p:0.02, repeat_penalty:1.15, max_tokens:640 },
    skeptic:     { temperature:0.45, top_p:0.90, min_p:0.06, repeat_penalty:1.12, max_tokens:512 }
  };
  const knobState = {};
  const knobUpdaters = {};
  const knobsRow = $('knobs-row');

  KNOB_SPECS.forEach(spec => {
    knobState[spec.key] = spec.def;
    const wrap = document.createElement('div');
    wrap.className = 'knob-wrap';
    // Build degree tick marks
    let ticks = '';
    for (let i = 0; i <= 10; i++){
      const ang = (-135 + i * 27) * Math.PI / 180;
      const x1 = (30 + Math.sin(ang)*23).toFixed(1), y1 = (30 - Math.cos(ang)*23).toFixed(1);
      const x2 = (30 + Math.sin(ang)*27).toFixed(1), y2 = (30 - Math.cos(ang)*27).toFixed(1);
      ticks += '<line x1="'+x1+'" y1="'+y1+'" x2="'+x2+'" y2="'+y2+'" stroke="#b8893a" stroke-width="1.2" opacity=".75"/>';
    }
    wrap.innerHTML =
      '<svg class="knob-svg" viewBox="0 0 60 60" tabindex="0" aria-label="'+spec.label+'">' +
        ticks +
        '<circle cx="30" cy="30" r="20" fill="#1e150c" stroke="#8c6223" stroke-width="1.8"/>' +
        '<g class="knob-rot">' +
          '<circle class="knob-cap" cx="30" cy="30" r="16.5" fill="url(#brg)" stroke="#4c3312" stroke-width="1"/>' +
          '<circle cx="30" cy="30" r="12" fill="none" stroke="rgba(255,240,200,.35)" stroke-width="1"/>' +
          '<line x1="30" y1="30" x2="30" y2="15" stroke="#24170a" stroke-width="2.6" stroke-linecap="round"/>' +
          '<circle cx="30" cy="18" r="1.8" fill="#fff4d4"/>' +
        '</g>' +
      '</svg>' +
      '<div class="knob-val"></div>' +
      '<div class="knob-lbl">' + spec.label + '</div>';
    knobsRow.appendChild(wrap);

    const svg = wrap.querySelector('.knob-svg');
    const rot = wrap.querySelector('.knob-rot');
    const valEl = wrap.querySelector('.knob-val');

    function setVal(v){
      const clamped = Math.max(spec.min, Math.min(spec.max, Math.round(v / spec.step) * spec.step));
      knobState[spec.key] = Number(clamped.toFixed(4));
      const frac = (knobState[spec.key] - spec.min) / (spec.max - spec.min);
      const deg = -135 + frac * 270;
      rot.setAttribute('transform', 'rotate(' + deg.toFixed(1) + ' 30 30)');
      valEl.textContent = spec.fmt(knobState[spec.key]);
    }
    knobUpdaters[spec.key] = setVal;
    setVal(spec.def);

    // Drag vertically to turn knob
    let dragging = false, startY = 0, startV = 0;
    svg.addEventListener('pointerdown', e => {
      dragging = true; startY = e.clientY; startV = knobState[spec.key];
      svg.setPointerCapture(e.pointerId);
    });
    svg.addEventListener('pointermove', e => {
      if (!dragging) return;
      const dy = startY - e.clientY;
      const span = spec.max - spec.min;
      setVal(startV + (dy / 130) * span);
    });
    svg.addEventListener('pointerup', () => { dragging = false; });
    svg.addEventListener('pointercancel', () => { dragging = false; });
    svg.addEventListener('wheel', e => {
      e.preventDefault();
      const dir = e.deltaY < 0 ? 1 : -1;
      setVal(knobState[spec.key] + dir * spec.step);
    }, { passive: false });
    svg.addEventListener('dblclick', () => setVal(spec.def));
    svg.addEventListener('keydown', e => {
      if (e.key === 'ArrowUp' || e.key === 'ArrowRight') { e.preventDefault(); setVal(knobState[spec.key] + spec.step); }
      if (e.key === 'ArrowDown' || e.key === 'ArrowLeft') { e.preventDefault(); setVal(knobState[spec.key] - spec.step); }
    });
  });

  $('presets-row').addEventListener('click', e => {
    const btn = e.target.closest('.preset-btn');
    if (!btn) return;
    const key = btn.dataset.preset;
    const vals = PRESET_VALS[key];
    if (!vals) return;
    activePreset = key;
    document.querySelectorAll('.preset-btn').forEach(b => b.classList.toggle('active', b === btn));
    Object.keys(vals).forEach(k => { if (knobUpdaters[k]) knobUpdaters[k](vals[k]); });
  });

  toggleAk.addEventListener('click', () => {
    const collapsed = akDeck.classList.toggle('collapsed');
    toggleAk.classList.toggle('active', !collapsed);
  });
  lensBox.addEventListener('change', () => {
    document.body.classList.toggle('lens-on', lensBox.checked);
  });

  // ===================== CONCEPT ALGEBRA GEAR =====================
  const caForm = $('ca-form'), caInput = $('ca-input'), caOut = $('ca-out'), caGo = $('ca-go');
  async function runConceptMath(expr){
    const q = (expr != null ? expr : caInput.value).trim();
    if (!q) return;
    caInput.value = q;
    caGo.disabled = true;
    caOut.innerHTML = '<div style="color:#d7c196;font-style:italic">Meshing concept gears…</div>';
    try {
      const resp = await fetch('/api/concept-math', {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify({ expr: q })
      });
      const j = await resp.json();
      if (!resp.ok || !j.ok){
        caOut.innerHTML = '<div style="color:#e88a6e">' + esc(j.error || 'Concept error') + '</div>';
      } else {
        lastConceptRes = j;
        const pills = (j.nearest_concepts || []).slice(0, 6).map(c =>
          '<span class="ca-pill">' + esc(c.word) + '<span class="sim">' + Number(c.sim).toFixed(2) + '</span></span>'
        ).join('');
        const s0 = (j.nearest_shelves || [])[0];
        const shelfLine = s0
          ? '<div class="ca-shelf">Shelf ' + esc(s0.key) + ' (' + Number(s0.sim).toFixed(2) + '): ' + esc(s0.excerpt) + '</div>'
          : '';
        const st = j.vector_stats || {};
        const angTxt = st.angle_deg != null
          ? ('∠ ' + st.angle_deg + '° (' + esc(st.primary_pair[0]) + ', ' + esc(st.primary_pair[1]) + ') · ' + j.elapsed_ms + ' ms')
          : ('‖v‖=' + (st.norm || 1) + ' · ' + j.elapsed_ms + ' ms');
        caOut.innerHTML =
          '<div class="ca-pills">' + pills + '</div>' +
          shelfLine +
          '<div class="ca-foot">' +
            '<span class="ca-angle">' + angTxt + '</span>' +
            '<button type="button" class="brass-btn ca-feed" id="ca-feed-btn">Feed to Hypatia</button>' +
          '</div>';
        $('ca-feed-btn').addEventListener('click', () => {
          const topWords = (j.nearest_concepts || []).slice(0, 5).map(c => c.word + ' (' + c.sim + ')').join(', ');
          const angleNote = st.angle_deg != null ? (' (angle between "' + st.primary_pair[0] + '" and "' + st.primary_pair[1] + '" = ' + st.angle_deg + '°)') : '';
          input.value = 'In the Antikythera Concept Algebra, I computed: ' + j.expr + angleNote +
            '. Nearest concepts: ' + topWords + '. What do you make of this geometric bridge?';
          input.focus();
        });
      }
    } catch(err){
      caOut.innerHTML = '<div style="color:#e88a6e">Failed: ' + esc(err) + '</div>';
    } finally {
      caGo.disabled = false;
    }
  }
  caForm.addEventListener('submit', e => { e.preventDefault(); runConceptMath(); });
  $('ca-chips').addEventListener('click', e => {
    const ch = e.target.closest('.ca-chip');
    if (ch) runConceptMath(ch.dataset.expr);
  });

  // ===================== TOKEN ORRERY INSPECTOR =====================
  function showTokenPopover(spanEl, tokObj, evt){
    if (!tokObj) return;
    $('tp-chosen').textContent = JSON.stringify(tokObj.t || '').slice(1, -1);
    $('tp-prob').textContent = ((tokObj.prob || 0) * 100).toFixed(1) + '%';
    $('tp-H').textContent = Number(tokObj.entropy || 0).toFixed(3);
    const bars = $('tp-bars');
    const top = tokObj.top || [];
    bars.innerHTML = top.map(item => {
      const pct = Math.max(0, Math.min(100, (item.p || 0) * 100));
      const isChosen = item.t === tokObj.t;
      const disp = JSON.stringify(item.t || '').slice(1, -1);
      return '<div class="tp-row">' +
        '<span class="tp-tok" title="' + esc(disp) + '">' + esc(disp) + '</span>' +
        '<div class="tp-track"><div class="tp-bar' + (isChosen ? ' chosen' : '') + '" style="width:' + pct.toFixed(1) + '%"></div></div>' +
        '<span class="tp-pct">' + pct.toFixed(1) + '%</span>' +
      '</div>';
    }).join('') || '<div style="color:#b9a37b">No runner-up logprobs</div>';

    popover.classList.add('open');
    const rect = spanEl.getBoundingClientRect();
    const pw = 290, ph = popover.offsetHeight || 190;
    let left = rect.left;
    if (left + pw > window.innerWidth - 10) left = window.innerWidth - pw - 10;
    if (left < 10) left = 10;
    let topPos = rect.bottom + 6;
    if (topPos + ph > window.innerHeight - 10) topPos = Math.max(10, rect.top - ph - 6);
    popover.style.left = left + 'px';
    popover.style.top = topPos + 'px';
  }
  let pinnedSpan = null;
  document.addEventListener('click', e => {
    if (!e.target.closest('.tok') && !e.target.closest('#tok-popover')){
      popover.classList.remove('open');
      if (pinnedSpan){ pinnedSpan.classList.remove('selected'); pinnedSpan = null; }
    }
  });

  // ===================== HELPERS & RENDERING =====================
  function esc(s){
    return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  }
  function entropyClass(H){
    if (H == null) return '';
    if (H < 0.35) return 'h0';
    if (H < 1.00) return 'h1';
    if (H < 2.00) return 'h2';
    return 'h3';
  }
  function persist(){
    try { sessionStorage.setItem('hypatia-ak-turns', JSON.stringify(turns.slice(-20))); } catch(e){}
  }
  function updateCounts(){
    qcnt.textContent = String(turns.length);
  }
  function makeTokenSpan(tokObj){
    const sp = document.createElement('span');
    sp.className = 'tok ' + entropyClass(tokObj.entropy);
    sp.textContent = tokObj.t || '';
    sp.addEventListener('mouseenter', e => { if (!pinnedSpan) showTokenPopover(sp, tokObj, e); });
    sp.addEventListener('mouseleave', () => { if (!pinnedSpan) popover.classList.remove('open'); });
    sp.addEventListener('click', e => {
      e.stopPropagation();
      if (pinnedSpan === sp){
        sp.classList.remove('selected'); pinnedSpan = null; popover.classList.remove('open');
      } else {
        if (pinnedSpan) pinnedSpan.classList.remove('selected');
        pinnedSpan = sp; sp.classList.add('selected');
        showTokenPopover(sp, tokObj, e);
      }
    });
    return sp;
  }

  function addQuestionItem(idx){
    const empty = $('qempty'); if (empty) empty.remove();
    const t = turns[idx];
    const div = document.createElement('div');
    div.className = 'qitem';
    div.innerHTML = '<div class="qn">Q' + (idx + 1) + '</div><div class="qt">' + esc(t.q) + '</div>';
    div.addEventListener('click', () => {
      const card = $('card-' + idx);
      if (card){
        card.scrollIntoView({ behavior:'smooth', block:'nearest' });
        card.classList.add('flash');
        setTimeout(() => card.classList.remove('flash'), 900);
      }
    });
    qlist.appendChild(div);
    qlist.scrollTop = qlist.scrollHeight;
  }

  function addAnswerCard(idx){
    const w = $('welcome'); if (w) w.remove();
    const t = turns[idx];
    const card = document.createElement('div');
    card.className = 'card';
    card.id = 'card-' + idx;
    card.innerHTML =
      '<div class="avatar"><img src="/avatar.jpg" alt="Hypatia"></div>' +
      '<div class="sheet">' +
        '<div class="qhead">' +
          '<span class="n">Q' + (idx + 1) + '</span>' +
          '<span class="q">' + esc(t.q) + '</span>' +
          '<span class="lat" id="lat-' + idx + '">' + (t.done ? (t.lat || '') : 'meshing…') + '</span>' +
        '</div>' +
        '<div class="reply" id="rep-' + idx + '"></div>' +
        '<div class="meta" id="meta-' + idx + '"></div>' +
      '</div>';
    answers.appendChild(card);
    const rep = $('rep-' + idx);
    if (t.tokens && t.tokens.length){
      const stream = document.createElement('div');
      stream.className = 'tok-stream';
      t.tokens.forEach(tokObj => stream.appendChild(makeTokenSpan(tokObj)));
      rep.appendChild(stream);
    } else if (t.reply){
      rep.textContent = t.reply;
    } else {
      rep.innerHTML = '<span class="thinking">Hypatia is consulting the scrolls &amp; turning the gears…</span>';
    }
    answers.scrollTop = answers.scrollHeight;
    return card;
  }

  function renderWebSources(metaEl, ws){
    if (!ws || !ws.results || !ws.results.length) return;
    let box = metaEl.querySelector('.websources');
    if (!box){
      box = document.createElement('div');
      box.className = 'websources';
      metaEl.prepend(box);
    }
    const pills = ws.results.map(r =>
      '<a class="wpill" href="' + esc(r.url) + '" target="_blank" rel="noopener noreferrer" title="' + esc(r.title) + '">' +
        '<span>' + esc(r.title) + '</span>' +
        (r.domain ? '<span class="wdom">(' + esc(r.domain) + ')</span>' : '') +
      '</a>'
    ).join('');
    box.innerHTML =
      '<span class="wlabel">Web sources</span>' + pills +
      (ws.copied_to_shelves ? '<span class="wbadge">✓ Copied to shelves</span>' : '');
  }

  function renderShelves(metaEl, sh){
    if (!sh) return;
    const all = sh.candidates || [];
    const rel = sh.memories || [];
    if (!all.length) return;
    let det = metaEl.querySelector('details.shelves');
    if (!det){
      det = document.createElement('details');
      det.className = 'shelves';
      metaEl.appendChild(det);
    }
    const rows = all.map(h =>
      '<div class="hit' + (h.relevant ? '' : ' dim') + '">' +
        '<span class="k">' + esc(h.key) + '</span> ' +
        '<span class="nums">cos=' + h.cosine + ' · ' + esc(h.kind) + '</span> ' +
        '<span class="src">' + esc(h.src) + '</span>' +
        '<div class="txt">' + esc(h.text) + '</div>' +
      '</div>'
    ).join('');
    det.innerHTML = '<summary>Shelves consulted (' + rel.length + ' relevant / ' + all.length + ' checked)</summary>' + rows;
  }

  function finishCard(idx){
    const t = turns[idx];
    const metaEl = $('meta-' + idx);
    const latEl = $('lat-' + idx);
    if (!metaEl) return;
    if (t.web_sources) renderWebSources(metaEl, t.web_sources);
    if (t.shelves) renderShelves(metaEl, t.shelves);
    if (t.telemetry){
      const tm = t.telemetry;
      t.lat = 'H=' + tm.mean_entropy + 'b · ' + tm.tok_per_s + ' t/s · ' + tm.elapsed_s + 's';
      if (latEl) latEl.textContent = t.lat;
    }
    if (!metaEl.querySelector('.lens-key') && t.tokens && t.tokens.length){
      const lk = document.createElement('div');
      lk.className = 'lens-key';
      lk.innerHTML =
        '<span>Entropy Lens:</span>' +
        '<span><i class="sw" style="background:rgba(61,122,110,.25)"></i>confident</span>' +
        '<span><i class="sw" style="background:rgba(184,137,58,.3)"></i>moderate</span>' +
        '<span><i class="sw" style="background:rgba(209,136,42,.45)"></i>uncertain</span>' +
        '<span><i class="sw" style="background:rgba(181,82,57,.5)"></i>pivot (&ge;2b)</span>' +
        '<span style="margin-left:auto">click/hover any word</span>';
      metaEl.appendChild(lk);
    }
    if (!metaEl.querySelector('.save') && !metaEl.querySelector('.saved') && t.reply){
      const btn = document.createElement('button');
      btn.type = 'button'; btn.className = 'save'; btn.textContent = 'Copy to shelves';
      btn.addEventListener('click', async () => {
        btn.disabled = true;
        try {
          const r = await fetch('/api/remember', {
            method:'POST', headers:{'Content-Type':'application/json'},
            body: JSON.stringify({ question: t.q, reply: t.reply })
          });
          const j = await r.json();
          if (j.ok){
            const sp = document.createElement('span'); sp.className = 'saved'; sp.textContent = '✓ Shelved';
            btn.replaceWith(sp);
          } else { btn.disabled = false; }
        } catch(e){ btn.disabled = false; }
      });
      metaEl.appendChild(btn);
    }
  }

  // ===================== STREAMING CHAT =====================
  async function ask(){
    const q = input.value.trim();
    if (!q || busy) return;
    busy = true; send.disabled = true; input.value = '';
    targetVel = 45;

    const prior = [];
    turns.forEach(t => {
      if (t.q && t.reply){
        prior.push({ role:'user', content:t.q });
        prior.push({ role:'assistant', content:t.reply });
      }
    });

    const idx = turns.length;
    const turn = { q: q, reply: '', tokens: [], done: false, shelves: null, web_sources: null, telemetry: null };
    turns.push(turn);
    addQuestionItem(idx);
    addAnswerCard(idx);
    updateCounts();

    const repEl = $('rep-' + idx);
    const metaEl = $('meta-' + idx);
    const latEl = $('lat-' + idx);
    let streamEl = null;

    try {
      const resp = await fetch('/api/chat/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          message: q,
          history: prior,
          rag: ragBox.checked,
          web: webBox.checked,
          preset: activePreset,
          temperature: knobState.temperature,
          top_p: knobState.top_p,
          min_p: knobState.min_p,
          repeat_penalty: knobState.repeat_penalty,
          max_tokens: knobState.max_tokens
        })
      });
      if (!resp.ok){
        const errText = await resp.text();
        repEl.innerHTML = '<span class="err">The lamp flickered: ' + esc(errText) + '</span>';
      } else {
        const reader = resp.body.getReader();
        const dec = new TextDecoder();
        let buf = '';
        let curEvent = 'message';
        while (true){
          const { value, done } = await reader.read();
          if (done) break;
          buf += dec.decode(value, { stream: true });
          const lines = buf.split('\n');
          buf = lines.pop() || '';
          for (const rawLine of lines){
            const line = rawLine.replace(/\r$/, '');
            if (line.startsWith('event:')){
              curEvent = line.slice(6).trim();
            } else if (line.startsWith('data:')){
              const dataStr = line.slice(5).trim();
              if (!dataStr) continue;
              let payload = null;
              try { payload = JSON.parse(dataStr); } catch(e){ continue; }

              if (curEvent === 'shelves'){
                turn.shelves = payload;
                renderShelves(metaEl, payload);
              } else if (curEvent === 'web_sources'){
                turn.web_sources = payload;
                renderWebSources(metaEl, payload);
              } else if (curEvent === 'delta'){
                if (!streamEl){
                  repEl.innerHTML = '';
                  streamEl = document.createElement('div');
                  streamEl.className = 'tok-stream cursor';
                  repEl.appendChild(streamEl);
                }
                const tokObj = { t: payload.t || '', prob: payload.prob, entropy: payload.entropy, top: payload.top || [] };
                turn.reply += tokObj.t;
                turn.tokens.push(tokObj);
                streamEl.appendChild(makeTokenSpan(tokObj));
                if (payload.live){
                  updateTelemetryUI(payload.live);
                  latEl.textContent = 'H=' + payload.live.mean_H + 'b · ' + payload.live.tps + ' t/s';
                }
                answers.scrollTop = answers.scrollHeight;
              } else if (curEvent === 'telemetry'){
                turn.telemetry = payload;
                updateTelemetryUI(payload);
              } else if (curEvent === 'error'){
                repEl.innerHTML = '<span class="err">The lamp flickered: ' + esc(payload.error || 'unknown error') + '</span>';
              } else if (curEvent === 'done'){
                if (streamEl) streamEl.classList.remove('cursor');
              }
            }
          }
        }
        if (streamEl) streamEl.classList.remove('cursor');
      }
    } catch(err){
      repEl.innerHTML = '<span class="err">Could not reach the reading room: ' + esc(err) + '</span>';
    } finally {
      turn.done = true;
      busy = false; send.disabled = false; targetVel = 0;
      finishCard(idx);
      persist();
      input.focus();
    }
  }

  // ===================== PDF / IMAGE INGEST =====================
  function showIngest(msg, cls){
    ingestToast.className = 'ingest-toast ' + cls;
    ingestToast.textContent = msg;
    if (cls !== 'busy') setTimeout(() => { ingestToast.className = 'ingest-toast'; }, 7000);
  }
  addScrollBtn.addEventListener('click', () => scrollFile.click());
  scrollFile.addEventListener('change', () => {
    const f = scrollFile.files && scrollFile.files[0];
    scrollFile.value = '';
    if (!f) return;
    addScrollBtn.disabled = true;
    showIngest('Reading ' + f.name + '…', 'busy');
    const reader = new FileReader();
    reader.onload = async () => {
      try {
        const resStr = String(reader.result || '');
        const b64 = resStr.includes(',') ? resStr.split(',')[1] : resStr;
        const r = await fetch('/api/ingest', {
          method: 'POST', headers: {'Content-Type':'application/json'},
          body: JSON.stringify({ filename: f.name, data_base64: b64 })
        });
        const j = await r.json();
        if (!r.ok || !j.ok){
          showIngest('Ingest failed: ' + (j.error || r.status), 'err');
        } else {
          showIngest('✓ Shelved ' + f.name + ' (' + (j.chunks || j.shelved || 1) + ' chunk' + ((j.chunks||1)===1?'':'s') + ', ' + (j.method || 'text') + ')', 'ok');
        }
      } catch(err){
        showIngest('Upload failed: ' + err, 'err');
      } finally {
        addScrollBtn.disabled = false;
      }
    };
    reader.onerror = () => { showIngest('Could not read file.', 'err'); addScrollBtn.disabled = false; };
    reader.readAsDataURL(f);
  });

  // ===================== HEALTH POLLING =====================
  async function health(){
    try {
      const resp = await fetch('/api/health');
      const j = await resp.json();
      const lbl = j.model_label || 'Gemma-3-12B';
      if (j.warm){
        modelPill.className = 'pill warm';
        modelPill.textContent = lbl + ' warm in RAM';
      } else {
        modelPill.className = 'pill down';
        modelPill.textContent = lbl + ' offline';
      }
      modelPill.title = (j.model || '') + ' · ctx=' + (j.n_ctx || 4096) + ' · ' + (j.warm_status || '');
    } catch(e){
      modelPill.className = 'pill down';
      modelPill.textContent = 'reading room offline';
    }
  }

  send.addEventListener('click', e => { e.preventDefault(); ask(); });
  input.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing){ e.preventDefault(); ask(); }
  });
  $('clear').addEventListener('click', () => {
    if (busy) return;
    turns = []; persist();
    qlist.innerHTML = '<div class="empty" id="qempty">Your questions will collect here.</div>';
    answers.innerHTML =
      '<div class="welcome" id="welcome">' +
        '<img class="welcome-portrait" src="/avatar.jpg" alt="Hypatia of Alexandria, charcoal portrait">' +
        '<div class="big">“Come in, come in. The sun is on the harbour, the brass gears are meshed, and the scrolls are in order.”</div>' +
        '<div class="sub">Warm Gemma-3-12B with live Shannon-entropy telemetry, rotary sampling knobs, Concept Algebra, live web search (copied to shelves), and PDF/image OCR.</div>' +
      '</div>';
    updateCounts(); input.focus();
  });

  turns.forEach((t, i) => { t.done = true; addQuestionItem(i); addAnswerCard(i); finishCard(i); });
  updateCounts();
  health(); setInterval(health, 15000);
  runConceptMath('king - man + woman');
  input.focus();
})();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    server_version = "HypatiaAntikythera/2.0"

    def log_message(self, fmt, *args):
        sys.stderr.write("%s - %s\n" % (self.log_date_time_string(), fmt % args))

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False)
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _sse_start(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.close_connection = True
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

    def _sse_emit(self, event, data):
        chunk = "event: %s\ndata: %s\n\n" % (event, json.dumps(data, ensure_ascii=False))
        self.wfile.write(chunk.encode("utf-8"))
        self.wfile.flush()

    def _body(self, max_bytes=25_000_000):
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > max_bytes:
            return {}
        raw = self.rfile.read(n)
        try:
            return json.loads(raw.decode("utf-8"))
        except ValueError:
            return {}

    def do_GET(self):
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            return self._send(200, PAGE, "text/html; charset=utf-8")
        if u.path == "/avatar.jpg":
            if os.path.exists(AVATAR):
                with open(AVATAR, "rb") as f:
                    return self._send(200, f.read(), "image/jpeg")
            return self._send(404, b"Not found", "text/plain")
        if u.path == "/api/health":
            info = warm_status()
            info["ok"] = True
            info["features"] = {
                "antikythera": True,
                "concept_algebra": True,
                "web_search": web_search_mod is not None,
                "ingest": ingest_mod is not None,
            }
            try:
                p = subprocess.run([DECK_MEM, "stats", "--json"], capture_output=True, text=True, timeout=15)
                info["deck_mem"] = json.loads(p.stdout) if p.returncode == 0 else None
            except Exception:
                info["deck_mem"] = None
            return self._send(200, info)
        if u.path == "/api/search":
            q = (parse_qs(u.query).get("q") or [""])[0]
            rel, hits, err = search_memory(q, 5)
            return self._send(200, {"query": q, "memories": rel, "candidates": hits, "error": err})
        return self._send(404, {"error": "not found"})

    def do_POST(self):
        u = urlparse(self.path)
        if u.path == "/api/chat/stream":
            return self.chat_stream()
        if u.path == "/api/chat":
            return self.chat_sync()
        if u.path == "/api/concept-math":
            return self.concept_math()
        if u.path == "/api/ingest":
            return self.ingest()
        if u.path == "/api/remember":
            return self.remember()
        return self._send(404, {"error": "not found"})

    def concept_math(self):
        body = self._body(max_bytes=200_000)
        expr = str(body.get("expr") or body.get("expression") or "").strip()
        res = ak.evaluate_concept_expr(expr)
        return self._send(200 if res.get("ok") else 400, res)

    def ingest(self):
        if ingest_mod is None:
            return self._send(503, {"ok": False, "error": "ingest module unavailable"})
        body = self._body(max_bytes=25_000_000)
        url = str(body.get("url") or "").strip()
        if url:
            try:
                res = ingest_mod.ingest_url(url)
                if isinstance(res, dict):
                    res.setdefault("ok", not res.get("error"))
                    return self._send(200 if res.get("ok") else 400, res)
                return self._send(200, {"ok": True, "result": res})
            except Exception as e:
                return self._send(500, {"ok": False, "error": str(e)})
        filename = str(body.get("filename") or "scroll.bin").strip()
        b64 = body.get("data_base64") or body.get("data") or ""
        if not b64:
            return self._send(400, {"ok": False, "error": "missing data_base64 or url"})
        try:
            raw = base64.b64decode(b64)
            res = ingest_mod.ingest_bytes(raw, filename)
            if isinstance(res, dict):
                res.setdefault("ok", not res.get("error"))
                return self._send(200 if res.get("ok") else 400, res)
            return self._send(200, {"ok": True, "result": res})
        except Exception as e:
            return self._send(500, {"ok": False, "error": str(e)})

    def remember(self):
        body = self._body(max_bytes=500_000)
        text = str(body.get("text") or "").strip()
        if not text:
            q = str(body.get("question") or "").strip()
            r = str(body.get("reply") or "").strip()
            text = (("Q: " + q + "\n") if q else "") + (("Hypatia: " + r) if r else "")
        res = remember_text(text)
        return self._send(200 if res.get("ok") else 400, res)

    def chat_stream(self):
        body = self._body(max_bytes=1_000_000)
        message = str(body.get("message") or "").strip()
        if not message:
            return self._send(400, {"error": "empty message"})
        ws_info = warm_status()
        if not ws_info.get("warm"):
            return self._send(
                503,
                {"error": "Warm Gemma-3-12B server on 127.0.0.1:8766 is unreachable; refusing cold 12B fallback."}
            )
        history = clean_history(body.get("history"))
        rag = body.get("rag", True) is not False
        web_flag = body.get("web", True) is not False
        brain = ak.parse_brain_params(body)

        self._sse_start()
        try:
            memories, candidates, mem_err = ([], [], None)
            if rag:
                memories, candidates, mem_err = search_memory(message, 5)
                self._sse_emit("shelves", {"memories": memories, "candidates": candidates, "error": mem_err})

            web_payload, web_block = run_web_search(message, web_flag)
            if web_payload is not None:
                self._sse_emit("web_sources", web_payload)

            messages = build_messages(message, history, memories, web_block, brain)
            req_body = {
                "model": ws_info["model_id"] or "gemma",
                "messages": messages,
                "stream": True,
                "logprobs": True,
                "top_logprobs": 8,
                "temperature": brain["temperature"],
                "top_p": brain["top_p"],
                "min_p": brain["min_p"],
                "repeat_penalty": brain["repeat_penalty"],
                "max_tokens": brain["max_tokens"],
                "stream_options": {"include_usage": True},
            }
            req = urllib.request.Request(
                LLAMA + "/v1/chat/completions",
                data=json.dumps(req_body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            tel = ak.TurnTelemetry(ctx_limit=ws_info.get("n_ctx") or 4096)
            full_parts = []
            with urllib.request.urlopen(req, timeout=300) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", "replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except ValueError:
                        continue
                    if chunk.get("usage") or chunk.get("timings"):
                        tel.ingest_usage(chunk.get("usage"), chunk.get("timings"))
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    c0 = choices[0]
                    delta = c0.get("delta") or {}
                    tok_text = delta.get("content")
                    if tok_text is None or tok_text == "":
                        continue
                    lp_entry = None
                    lp_obj = c0.get("logprobs") or {}
                    lp_content = lp_obj.get("content") or []
                    if lp_content:
                        lp_entry = ak.parse_logprob_entry(lp_content[0])
                    live = tel.add_token(tok_text, lp_entry)
                    full_parts.append(tok_text)
                    self._sse_emit("delta", {
                        "t": tok_text,
                        "prob": lp_entry["p"] if lp_entry else None,
                        "entropy": lp_entry["H"] if lp_entry else None,
                        "top": lp_entry["top"] if lp_entry else [],
                        "live": live,
                    })

            summary = tel.summary()
            summary["knobs"] = {k: brain[k] for k in ("preset", "temperature", "top_p", "min_p", "repeat_penalty", "max_tokens")}
            summary["model"] = ws_info["model"]
            self._sse_emit("telemetry", summary)
            self._sse_emit("done", {"ok": True, "reply": "".join(full_parts), "telemetry": summary, "model": ws_info["model"]})
        except Exception as e:
            try:
                self._sse_emit("error", {"error": str(e)})
            except Exception:
                pass

    def chat_sync(self):
        body = self._body(max_bytes=1_000_000)
        message = str(body.get("message") or "").strip()
        if not message:
            return self._send(400, {"error": "empty message"})
        ws_info = warm_status()
        if not ws_info.get("warm"):
            return self._send(503, {"error": "Warm Gemma-3-12B server on 127.0.0.1:8766 is unreachable."})
        history = clean_history(body.get("history"))
        rag = body.get("rag", True) is not False
        web_flag = body.get("web", False) is True
        brain = ak.parse_brain_params(body)
        memories, candidates, mem_err = search_memory(message, 5) if rag else ([], [], None)
        web_payload, web_block = run_web_search(message, web_flag)
        messages = build_messages(message, history, memories, web_block, brain)
        req_body = {
            "model": ws_info["model_id"] or "gemma",
            "messages": messages,
            "stream": False,
            "temperature": brain["temperature"],
            "top_p": brain["top_p"],
            "min_p": brain["min_p"],
            "repeat_penalty": brain["repeat_penalty"],
            "max_tokens": brain["max_tokens"],
        }
        t0 = time.time()
        try:
            req = urllib.request.Request(
                LLAMA + "/v1/chat/completions",
                data=json.dumps(req_body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                j = json.loads(resp.read().decode("utf-8", "replace"))
            reply = (((j.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
            return self._send(200, {
                "reply": reply,
                "model": ws_info["model"],
                "elapsed_s": round(time.time() - t0, 2),
                "rag": rag,
                "memories": memories,
                "candidates": candidates,
                "memory_error": mem_err,
                "web_sources": web_payload,
            })
        except Exception as e:
            return self._send(500, {"error": str(e)})


def main():
    ap = argparse.ArgumentParser(prog="hypatia-web", description="Hypatia Reading Room + Antikythera Mechanism")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print("Hypatia's Reading Room + Antikythera: http://%s:%d/" % (args.host, args.port), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
