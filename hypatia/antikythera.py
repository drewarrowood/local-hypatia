#!/usr/bin/env python3
"""antikythera.py — Brain-telemetry (logprobs/Shannon entropy) & Concept Algebra engine for Local Hypatia."""

import hashlib
import importlib.machinery
import importlib.util
import math
import os
import re
import sqlite3
import threading
import time
import numpy as np

DB_PATH = os.environ.get("DECK_MEM_DB", "/workspace/deck-memory/deck.db")
DECK_MEM = "/workspace/bin/deck-mem"
CACHE_DIR = "/tmp/deck/hypatia"
LEXICON_CACHE = os.path.join(CACHE_DIR, "concept-lexicon.npz")
CTX_LIMIT = 4096

# ---------------------------------------------------------------------------
# 1. Brain-tuning presets & parameter sanitization
# ---------------------------------------------------------------------------

PRESETS = {
    "alexandrian": {
        "label": "Alexandrian",
        "temperature": 0.70,
        "top_p": 0.95,
        "min_p": 0.05,
        "repeat_penalty": 1.10,
        "max_tokens": 512,
        "system_addendum": "",
    },
    "geometer": {
        "label": "Geometer",
        "temperature": 0.20,
        "top_p": 0.85,
        "min_p": 0.08,
        "repeat_penalty": 1.05,
        "max_tokens": 512,
        "system_addendum": (
            "Speak with geometric precision: define terms cleanly, prefer tight proofs "
            "and concrete numbers, and trim ornament."
        ),
    },
    "oracle": {
        "label": "Oracle",
        "temperature": 1.15,
        "top_p": 0.98,
        "min_p": 0.02,
        "repeat_penalty": 1.15,
        "max_tokens": 640,
        "system_addendum": (
            "Let metaphor, poetic resonance, and unexpected cross-disciplinary links breathe, "
            "while staying faithful to any cited scrolls."
        ),
    },
    "skeptic": {
        "label": "Skeptic",
        "temperature": 0.45,
        "top_p": 0.90,
        "min_p": 0.06,
        "repeat_penalty": 1.12,
        "max_tokens": 512,
        "system_addendum": (
            "Adopt a rigorous critical-inquiry lens: question unexamined premises, "
            "distinguish primary evidence from hearsay, and flag uncertainty explicitly."
        ),
    },
}


def clamp_float(val, lo, hi, default):
    try:
        v = float(val)
        if math.isnan(v) or math.isinf(v):
            return default
        return max(lo, min(hi, v))
    except (TypeError, ValueError):
        return default


def clamp_int(val, lo, hi, default):
    try:
        return max(lo, min(hi, int(val)))
    except (TypeError, ValueError):
        return default


def parse_brain_params(body):
    """Extract sanitized sampling knobs and optional preset from a request body."""
    preset_key = str(body.get("preset") or "").strip().lower()
    base = PRESETS.get(preset_key, PRESETS["alexandrian"])
    temp_raw = body.get("temperature")
    if temp_raw is None:
        temp_raw = body.get("temp")
    params = {
        "preset": preset_key if preset_key in PRESETS else "alexandrian",
        "temperature": round(clamp_float(temp_raw, 0.0, 1.60, base["temperature"]), 3),
        "top_p": round(clamp_float(body.get("top_p"), 0.10, 1.00, base["top_p"]), 3),
        "min_p": round(clamp_float(body.get("min_p"), 0.00, 0.30, base["min_p"]), 3),
        "repeat_penalty": round(clamp_float(body.get("repeat_penalty"), 1.00, 1.40, base["repeat_penalty"]), 3),
        "max_tokens": clamp_int(body.get("max_tokens"), 64, 1536, base["max_tokens"]),
        "system_addendum": base["system_addendum"],
    }
    return params


# ---------------------------------------------------------------------------
# 2. Live token logprob & Shannon entropy telemetry
# ---------------------------------------------------------------------------

def parse_logprob_entry(entry):
    """Given one item from choices[0].logprobs.content, return {p, H, top}."""
    if not isinstance(entry, dict):
        return None
    lp = entry.get("logprob")
    if lp is None:
        return None
    try:
        p_chosen = math.exp(float(lp))
    except (TypeError, ValueError, OverflowError):
        p_chosen = 0.0
    p_chosen = max(0.0, min(1.0, p_chosen))

    top_raw = entry.get("top_logprobs") or []
    top = []
    probs = []
    for item in top_raw[:8]:
        if not isinstance(item, dict):
            continue
        tok = item.get("token", "")
        ilp = item.get("logprob")
        if ilp is None:
            continue
        try:
            ip = math.exp(float(ilp))
        except (TypeError, ValueError, OverflowError):
            ip = 0.0
        ip = max(0.0, min(1.0, ip))
        probs.append(ip)
        top.append({"t": tok, "p": round(ip, 4)})

    if not probs and p_chosen > 0:
        probs = [p_chosen]

    H = 0.0
    sum_p = 0.0
    for ip in probs:
        sum_p += ip
        if ip > 1e-12:
            H -= ip * math.log2(ip)

    p_tail = max(0.0, 1.0 - sum_p)
    if p_tail > 1e-6:
        # Lower-bound tail entropy contribution
        H -= p_tail * math.log2(p_tail)

    return {
        "p": round(p_chosen, 4),
        "H": round(max(0.0, H), 4),
        "top": top,
    }


class TurnTelemetry:
    """Accumulates per-token entropy, confidence, and throughput for one streamed turn."""

    def __init__(self, ctx_limit=CTX_LIMIT):
        self.t_start = time.time()
        self.t_first = None
        self.ctx_limit = ctx_limit
        self.tok_count = 0
        self.entropy_count = 0
        self.sum_H = 0.0
        self.sum_p = 0.0
        self.peak_H = 0.0
        self.peak_token = ""
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.timings = {}

    def add_token(self, text, lp_info=None):
        now = time.time()
        if self.t_first is None:
            self.t_first = now
        self.tok_count += 1
        if lp_info:
            H = float(lp_info["H"])
            p = float(lp_info["p"])
            self.entropy_count += 1
            self.sum_H += H
            self.sum_p += p
            if H >= self.peak_H:
                self.peak_H = H
                self.peak_token = text
        dt = max(0.001, now - (self.t_first or self.t_start))
        tps = (self.tok_count - 1) / dt if self.tok_count > 1 else 0.0
        return {
            "mean_H": round(self.sum_H / self.entropy_count, 3) if self.entropy_count else 0.0,
            "peak_H": round(self.peak_H, 3),
            "peak_t": self.peak_token,
            "mean_conf": round(100.0 * self.sum_p / self.entropy_count, 1) if self.entropy_count else 0.0,
            "n": self.tok_count,
            "tps": round(tps, 2),
        }

    def ingest_usage(self, usage=None, timings=None):
        if isinstance(usage, dict):
            self.prompt_tokens = int(usage.get("prompt_tokens") or self.prompt_tokens)
            self.completion_tokens = int(usage.get("completion_tokens") or self.completion_tokens)
        if isinstance(timings, dict):
            self.timings = timings

    def summary(self):
        now = time.time()
        elapsed = max(0.001, now - self.t_start)
        ttft_ms = round(((self.t_first or now) - self.t_start) * 1000.0, 1)
        pred_tps = self.timings.get("predicted_per_second")
        if pred_tps is None:
            gen_dt = max(0.001, now - (self.t_first or self.t_start))
            pred_tps = self.tok_count / gen_dt if self.tok_count else 0.0
        used_ctx = self.prompt_tokens + (self.completion_tokens or self.tok_count)
        ctx_pct = round(100.0 * used_ctx / max(1, self.ctx_limit), 1)
        return {
            "mean_entropy": round(self.sum_H / self.entropy_count, 3) if self.entropy_count else 0.0,
            "peak_entropy": round(self.peak_H, 3),
            "peak_token": self.peak_token,
            "mean_conf": round(100.0 * self.sum_p / self.entropy_count, 1) if self.entropy_count else 0.0,
            "tok_count": self.tok_count,
            "tok_per_s": round(float(pred_tps), 2),
            "ttft_ms": ttft_ms,
            "elapsed_s": round(elapsed, 2),
            "prompt_tokens": self.prompt_tokens,
            "used_ctx": used_ctx,
            "ctx_limit": self.ctx_limit,
            "ctx_pct": min(100.0, ctx_pct),
        }


# ---------------------------------------------------------------------------
# 3. Concept Algebra Engine (reuses deck-mem's bge-small-en-v1.5 ONNX embedder)
# ---------------------------------------------------------------------------

CONCEPT_LEXICON = sorted(set([
    # Royalty, kinship, archetypes, people
    "king", "queen", "prince", "princess", "monarch", "emperor", "empress", "pharaoh",
    "sovereign", "crown", "throne", "dynasty", "empire", "kingdom", "republic", "tyrant",
    "citizen", "senator", "consul", "diplomat", "ambassador", "judge", "magistrate",
    "man", "woman", "boy", "girl", "child", "father", "mother", "son", "daughter",
    "brother", "sister", "husband", "wife", "ancestor", "descendant", "elder", "youth",
    "hero", "heroine", "villain", "sage", "prophet", "oracle", "scholar", "philosopher",
    "librarian", "astronomer", "mathematician", "physicist", "chemist", "biologist",
    "engineer", "architect", "inventor", "artisan", "sculptor", "painter", "poet",
    "musician", "composer", "historian", "chronicler", "explorer", "navigator", "sailor",
    "captain", "soldier", "warrior", "general", "strategist", "spy", "merchant", "farmer",
    "physician", "healer", "teacher", "mentor", "student", "apprentice", "scribe", "monk",
    "priest", "priestess", "alchemist", "mystic", "skeptic", "heretic", "rebel", "exile",
    "stranger", "guest", "host", "friend", "rival", "ally", "enemy", "witness", "author",
    # Places, antiquity, Alexandria, geography
    "alexandria", "athens", "rome", "babylon", "cairo", "baghdad", "constantinople",
    "paris", "london", "florence", "venice", "vienna", "tokyo", "kyoto", "beijing",
    "delhi", "jerusalem", "damascus", "carthage", "sparta", "troy", "memphis", "thebes",
    "france", "italy", "greece", "egypt", "persia", "india", "china", "japan", "germany",
    "england", "spain", "russia", "america", "africa", "europe", "asia", "mediterranean",
    "nile", "harbor", "lighthouse", "pharos", "library", "museum", "academy", "lyceum",
    "agora", "forum", "temple", "cathedral", "mosque", "observatory", "laboratory",
    "workshop", "archive", "vault", "citadel", "fortress", "palace", "garden", "labyrinth",
    "city", "village", "metropolis", "frontier", "island", "peninsula", "archipelago",
    "desert", "oasis", "mountain", "volcano", "valley", "canyon", "glacier", "tundra",
    "forest", "jungle", "meadow", "river", "delta", "ocean", "sea", "lagoon", "coast",
    # Astronomy, cosmos, physics, math
    "astronomy", "astrophysics", "cosmology", "cosmos", "universe", "galaxy", "nebula",
    "constellation", "star", "sun", "moon", "planet", "comet", "asteroid", "meteor",
    "eclipse", "solstice", "equinox", "orbit", "trajectory", "epicycle", "parallax",
    "horizon", "zenith", "nadir", "meridian", "equator", "zodiac", "astrolabe",
    "armillary", "sextant", "telescope", "prism", "lens", "mirror", "optics", "spectrum",
    "light", "shadow", "darkness", "dawn", "dusk", "day", "night", "twilight", "noon",
    "midnight", "radiation", "photon", "wave", "particle", "field", "quantum", "relativity",
    "gravity", "inertia", "momentum", "force", "energy", "mass", "velocity", "acceleration",
    "friction", "pressure", "temperature", "heat", "cold", "fire", "flame", "ember",
    "ice", "steam", "water", "air", "wind", "storm", "thunder", "lightning", "rain",
    "earth", "stone", "crystal", "metal", "bronze", "brass", "copper", "iron", "steel",
    "gold", "silver", "mercury", "glass", "sand", "dust", "ash", "smoke", "ether",
    "entropy", "thermodynamics", "equilibrium", "resonance", "frequency", "vibration",
    "electricity", "magnetism", "circuit", "current", "voltage", "plasma", "vacuum",
    "singularity", "black hole", "wormhole", "spacetime", "dimension", "curvature",
    "mathematics", "geometry", "algebra", "calculus", "arithmetic", "topology", "analysis",
    "number", "zero", "infinity", "prime", "ratio", "proportion", "fraction", "vector",
    "matrix", "tensor", "manifold", "polygon", "circle", "sphere", "ellipse", "parabola",
    "hyperbola", "conic", "spiral", "helix", "fractal", "symmetry", "asymmetry",
    "angle", "arc", "chord", "tangent", "diameter", "radius", "axis", "origin", "grid",
    "proof", "theorem", "axiom", "lemma", "conjecture", "paradox", "equation", "formula",
    "function", "limit", "derivative", "integral", "probability", "statistics", "variance",
    "distribution", "randomness", "stochastic", "determinism", "chaos", "turbulence",
    "attractor", "bifurcation", "complexity", "emergence", "feedback", "cybernetics",
    # Computing, gears, mechanisms, AI
    "mechanism", "antikythera", "clockwork", "gear", "cog", "pendulum", "escapement",
    "compass", "sundial", "chronometer", "abacus", "automaton", "engine", "turbine",
    "lever", "pulley", "fulcrum", "wheel", "axle", "spring", "valve", "piston",
    "algorithm", "computation", "computer", "processor", "memory", "database", "index",
    "network", "graph", "tree", "node", "edge", "protocol", "cipher", "cryptography",
    "code", "compiler", "software", "hardware", "silicon", "sensor", "signal", "noise",
    "information", "data", "knowledge", "wisdom", "intelligence", "cognition", "mind",
    "brain", "neuron", "synapse", "consciousness", "attention", "perception", "intuition",
    "reasoning", "inference", "abstraction", "analogy", "metaphor", "symbol", "language",
    "grammar", "syntax", "semantics", "meaning", "translation", "interpretation",
    # Biology, life, medicine
    "life", "death", "birth", "growth", "decay", "evolution", "selection", "mutation",
    "adaptation", "organism", "cell", "gene", "genome", "protein", "enzyme", "metabolism",
    "ecology", "ecosystem", "biosphere", "species", "seed", "root", "bloom", "flower",
    "forest", "coral", "bird", "owl", "eagle", "raven", "wolf", "lion", "whale", "dolphin",
    "bee", "butterfly", "spider", "serpent", "horse", "cat", "dog", "phoenix", "dragon",
    "heart", "blood", "breath", "bone", "nerve", "eye", "ear", "hand", "voice", "sleep",
    "dream", "nightmare", "memory", "forgetting", "health", "disease", "medicine", "poison",
    "cure", "remedy", "vitality", "fatigue", "hunger", "thirst", "pleasure", "pain",
    # Philosophy, logic, epistemology, ethics
    "philosophy", "metaphysics", "epistemology", "ontology", "ethics", "aesthetics",
    "logic", "dialectic", "rhetoric", "sophistry", "syllogism", "deduction", "induction",
    "abduction", "hypothesis", "experiment", "observation", "measurement", "calibration",
    "evidence", "fact", "truth", "falsehood", "lie", "illusion", "mirage", "error", "bias",
    "certainty", "doubt", "skepticism", "curiosity", "wonder", "mystery", "enigma", "secret",
    "revelation", "discovery", "invention", "insight", "epiphany", "understanding", "clarity",
    "confusion", "ambiguity", "dogma", "heresy", "orthodoxy", "tradition", "innovation",
    "reason", "passion", "instinct", "will", "agency", "freedom", "liberty", "autonomy",
    "destiny", "fate", "chance", "luck", "necessity", "contingency", "causality", "purpose",
    "virtue", "vice", "justice", "injustice", "fairness", "mercy", "compassion", "empathy",
    "kindness", "cruelty", "courage", "bravery", "cowardice", "temperance", "prudence",
    "honesty", "integrity", "loyalty", "betrayal", "honor", "shame", "pride", "humility",
    "hubris", "vanity", "greed", "generosity", "charity", "gratitude", "forgiveness",
    "revenge", "duty", "responsibility", "sacrifice", "conscience", "morality", "sin",
    "grace", "sacred", "profane", "divine", "mortal", "immortal", "soul", "spirit", "ghost",
    # Arts, literature, music, scrolls
    "art", "beauty", "sublime", "elegance", "ugliness", "grotesque", "harmony", "discord",
    "melody", "rhythm", "tempo", "cadence", "chord", "symphony", "song", "hymn", "elegy",
    "lyre", "harp", "flute", "drum", "violin", "piano", "choir", "opera", "dance",
    "poetry", "prose", "verse", "sonnet", "epic", "fable", "myth", "mythology", "legend",
    "folklore", "parable", "allegory", "satire", "irony", "comedy", "tragedy", "drama",
    "theater", "tragicomedy", "novel", "essay", "treatise", "dialogue", "letter", "journal",
    "chronicle", "biography", "history", "antiquity", "renaissance", "enlightenment",
    "modernity", "future", "past", "present", "eternity", "ephemera", "nostalgia",
    "scroll", "papyrus", "parchment", "vellum", "codex", "manuscript", "book", "tome",
    "folio", "margin", "footnote", "gloss", "palimpsest", "inscription", "tablet", "ink",
    "quill", "stylus", "calligraphy", "typography", "printing", "map", "atlas", "chart",
    "diagram", "blueprint", "sketch", "portrait", "fresco", "mosaic", "statue", "marble",
    "sculpture", "pottery", "tapestry", "architecture", "column", "arch", "dome", "bridge",
    # Society, politics, economics, war, peace
    "society", "community", "culture", "civilization", "barbarism", "tribe", "nation",
    "state", "government", "democracy", "oligarchy", "monarchy", "anarchy", "bureaucracy",
    "constitution", "law", "statute", "treaty", "contract", "charter", "edict", "decree",
    "rights", "privilege", "power", "authority", "legitimacy", "influence", "persuasion",
    "propaganda", "censorship", "secrecy", "transparency", "revolution", "reform", "order",
    "stability", "upheaval", "crisis", "collapse", "renewal", "progress", "stagnation",
    "trade", "commerce", "market", "currency", "coin", "wealth", "poverty", "abundance",
    "scarcity", "value", "price", "debt", "credit", "investment", "labor", "craft",
    "industry", "agriculture", "harvest", "famine", "feast", "banquet", "wine", "bread",
    "olive", "honey", "salt", "spice", "silk", "amber", "incense", "perfume",
    "war", "peace", "battle", "siege", "victory", "defeat", "truce", "alliance", "conquest",
    "resistance", "liberation", "captivity", "refuge", "sanctuary", "voyage", "odyssey",
    "pilgrimage", "expedition", "migration", "exodus", "homecoming", "shelter", "hearth",
    # Emotions & human states
    "love", "hate", "affection", "desire", "longing", "devotion", "jealousy", "envy",
    "joy", "happiness", "bliss", "delight", "amusement", "laughter", "wit", "humor",
    "sorrow", "grief", "melancholy", "despair", "loneliness", "solitude", "serenity",
    "calm", "tranquility", "anxiety", "fear", "terror", "dread", "panic", "awe",
    "anger", "wrath", "rage", "indignation", "resentment", "contempt", "disgust",
    "hope", "optimism", "pessimism", "trust", "suspicion", "boredom", "fascination",
    "passion", "apathy", "patience", "impatience", "focus", "distraction", "flow",
    # Abstract qualities & dynamics
    "balance", "tension", "contrast", "unity", "diversity", "duality", "polarity",
    "synthesis", "analysis", "fusion", "fission", "origin", "climax", "resolution",
    "cycle", "spiral", "pendulum", "threshold", "boundary", "bridge", "portal", "catalyst",
    "anchor", "compass", "beacon", "lantern", "spark", "echo", "whisper", "silence",
    "thunder", "stillness", "motion", "speed", "slowness", "weight", "lightness",
    "depth", "surface", "core", "shell", "seed", "fruit", "root", "branch", "web",
    "thread", "loom", "pattern", "mosaic", "constellation", "prism", "alchemy",
    "science", "magic", "religion", "technology", "nature", "artifice", "wilderness",
]))

_embed_lock = threading.RLock()
_embedder = None
_lexicon_vecs = None


def _get_embedder():
    global _embedder
    if _embedder is not None:
        return _embedder
    with _embed_lock:
        if _embedder is not None:
            return _embedder
        loader = importlib.machinery.SourceFileLoader("deck_mem_emb", DECK_MEM)
        spec = importlib.util.spec_from_loader("deck_mem_emb", loader)
        dm = importlib.util.module_from_spec(spec)
        loader.exec_module(dm)
        emb = dm.get_embedder()
        if emb is None:
            raise RuntimeError("deck-mem embedder unavailable")
        _embedder = emb
        return _embedder


def _lexicon_hash():
    return hashlib.sha256("\n".join(CONCEPT_LEXICON).encode("utf-8")).hexdigest()[:16]


def _get_lexicon():
    """Return (words_list, unit_matrix[N, D]) cached on disk for instant queries."""
    global _lexicon_vecs
    if _lexicon_vecs is not None:
        return CONCEPT_LEXICON, _lexicon_vecs
    with _embed_lock:
        if _lexicon_vecs is not None:
            return CONCEPT_LEXICON, _lexicon_vecs
        os.makedirs(CACHE_DIR, exist_ok=True)
        h = _lexicon_hash()
        if os.path.exists(LEXICON_CACHE):
            try:
                data = np.load(LEXICON_CACHE, allow_pickle=False)
                if str(data["hash"]) == h and data["vecs"].shape[0] == len(CONCEPT_LEXICON):
                    _lexicon_vecs = data["vecs"].astype(np.float32)
                    return CONCEPT_LEXICON, _lexicon_vecs
            except Exception:
                pass
        emb = _get_embedder()
        # Embed in batches of 128 to keep RAM peak tiny
        parts = []
        for i in range(0, len(CONCEPT_LEXICON), 128):
            parts.append(emb(CONCEPT_LEXICON[i:i + 128]))
        mat = np.vstack(parts).astype(np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        mat = mat / norms
        try:
            np.savez(LEXICON_CACHE, hash=np.array(h), vecs=mat)
        except Exception:
            pass
        _lexicon_vecs = mat
        return CONCEPT_LEXICON, _lexicon_vecs


def _norm(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


def _wedge_resonance(u, v):
    """Shared-polarity geometric mean: keeps dimensions where u and v agree in sign."""
    u_n = _norm(u)
    v_n = _norm(v)
    same = (u_n * v_n) > 0
    w = np.where(same, np.sign(u_n) * np.sqrt(np.abs(u_n * v_n)), 0.0).astype(np.float32)
    return _norm(w) if float(np.linalg.norm(w)) > 1e-6 else _norm(u_n + v_n)


def _orthogonal_strip(u, v):
    """Component of u perpendicular to v: u - proj_v(u)."""
    v_n = _norm(v)
    res = u - float(np.dot(u, v_n)) * v_n
    return res.astype(np.float32)


def _tokenize_expr(expr):
    """Tokenize concept math expression supporting quoted phrases, numbers, words, and operators."""
    tokens = []
    i = 0
    n = len(expr)
    ops = set("+-*^%/()")
    while i < n:
        ch = expr[i]
        if ch.isspace():
            i += 1
            continue
        if ch in ops:
            tokens.append(("OP", ch))
            i += 1
            continue
        if ch in ('"', "'"):
            q = ch
            i += 1
            start = i
            while i < n and expr[i] != q:
                i += 1
            val = expr[start:i].strip()
            if i < n and expr[i] == q:
                i += 1
            if val:
                tokens.append(("CONCEPT", val))
            continue
        # Check numeric literal
        m_num = re.match(r"(\d+(?:\.\d+)?)(?=$|[\s+\-*^%/()])", expr[i:])
        if m_num:
            tokens.append(("NUM", float(m_num.group(1))))
            i += len(m_num.group(1))
            continue
        # Read a concept phrase up to next operator or quote
        start = i
        while i < n and expr[i] not in ops and expr[i] not in ('"', "'"):
            i += 1
        phrase = " ".join(expr[start:i].strip().split())
        if phrase:
            tokens.append(("CONCEPT", phrase))
    return tokens


class _Parser:
    def __init__(self, tokens, vec_lookup):
        self.tokens = tokens
        self.pos = 0
        self.vec_lookup = vec_lookup

    def peek(self):
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def consume(self):
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def parse(self):
        if not self.tokens:
            raise ValueError("Empty expression")
        val = self.parse_expr()
        if self.pos < len(self.tokens):
            raise ValueError(f"Unexpected token: {self.tokens[self.pos][1]}")
        return val

    def parse_expr(self):
        left = self.parse_term()
        while self.peek() and self.peek()[0] == "OP" and self.peek()[1] in ("+", "-"):
            op = self.consume()[1]
            right = self.parse_term()
            left = self._apply(op, left, right)
        return left

    def parse_term(self):
        left = self.parse_factor()
        while self.peek() and self.peek()[0] == "OP" and self.peek()[1] in ("*", "/", "%"):
            op = self.consume()[1]
            right = self.parse_factor()
            left = self._apply(op, left, right)
        return left

    def parse_factor(self):
        left = self.parse_unary()
        if self.peek() and self.peek()[0] == "OP" and self.peek()[1] == "^":
            self.consume()
            right = self.parse_factor()
            return self._apply("^", left, right)
        return left

    def parse_unary(self):
        if self.peek() and self.peek()[0] == "OP" and self.peek()[1] in ("+", "-"):
            op = self.consume()[1]
            val = self.parse_unary()
            if op == "-":
                return ("NUM", -val[1]) if val[0] == "NUM" else ("VEC", -val[1])
            return val
        return self.parse_atom()

    def parse_atom(self):
        tok = self.peek()
        if not tok:
            raise ValueError("Unexpected end of expression")
        if tok[0] == "NUM":
            self.consume()
            return ("NUM", tok[1])
        if tok[0] == "CONCEPT":
            self.consume()
            return ("VEC", self.vec_lookup[tok[1]])
        if tok[0] == "OP" and tok[1] == "(":
            self.consume()
            val = self.parse_expr()
            if not self.peek() or self.peek() != ("OP", ")"):
                raise ValueError("Missing closing parenthesis ')'")
            self.consume()
            return val
        raise ValueError(f"Unexpected token: {tok[1]}")

    def _apply(self, op, a, b):
        ta, va = a
        tb, vb = b
        if ta == "NUM" and tb == "NUM":
            if op == "+": return ("NUM", va + vb)
            if op == "-": return ("NUM", va - vb)
            if op == "*": return ("NUM", va * vb)
            if op == "/": return ("NUM", va / vb if abs(vb) > 1e-9 else 0.0)
            if op == "%": return ("NUM", va % vb if abs(vb) > 1e-9 else 0.0)
            if op == "^": return ("NUM", va ** vb)
        if op == "+":
            if ta == "VEC" and tb == "VEC":
                return ("VEC", (va + vb).astype(np.float32))
            raise ValueError("Cannot add a concept and a bare number")
        if op == "-":
            if ta == "VEC" and tb == "VEC":
                return ("VEC", (va - vb).astype(np.float32))
            raise ValueError("Cannot subtract a concept and a bare number")
        if op == "*":
            if ta == "VEC" and tb == "NUM":
                return ("VEC", (va * float(vb)).astype(np.float32))
            if ta == "NUM" and tb == "VEC":
                return ("VEC", (float(va) * vb).astype(np.float32))
            if ta == "VEC" and tb == "VEC":
                return ("VEC", _wedge_resonance(va, vb))
        if op == "/":
            if ta == "VEC" and tb == "NUM":
                denom = float(vb) if abs(float(vb)) > 1e-9 else 1.0
                return ("VEC", (va / denom).astype(np.float32))
            if ta == "VEC" and tb == "VEC":
                return ("VEC", _orthogonal_strip(va, vb))
            raise ValueError("Cannot divide a number by a concept")
        if op == "%":
            if ta == "VEC" and tb == "VEC":
                return ("VEC", _orthogonal_strip(va, vb))
            raise ValueError("Orthogonal strip '%' requires two concepts")
        if op == "^":
            if ta == "VEC" and tb == "VEC":
                return ("VEC", _wedge_resonance(va, vb))
            if ta == "VEC" and tb == "NUM":
                k = max(0.1, min(4.0, float(vb)))
                u = _norm(va)
                w = (np.sign(u) * (np.abs(u) ** k)).astype(np.float32)
                return ("VEC", _norm(w))
            raise ValueError("Invalid operands for '^'")
        raise ValueError(f"Unsupported operation: {op}")


def _search_shelves_by_vec(unit_vec, top_k=4):
    """Find nearest scrolls/memories in deck.db by cosine similarity against unit_vec."""
    if not os.path.exists(DB_PATH):
        return []
    hits = []
    try:
        con = sqlite3.connect(DB_PATH, timeout=3.0)
        con.row_factory = sqlite3.Row
        rows = con.execute(
            "SELECT id, agent, kind, src, tags, text, embedding FROM entries WHERE embedding IS NOT NULL"
        ).fetchall()
        con.close()
        dim = unit_vec.shape[0]
        for r in rows:
            blob = r["embedding"]
            if not blob or len(blob) != dim * 4:
                continue
            v = np.frombuffer(blob, dtype="<f4")
            n = float(np.linalg.norm(v))
            if n < 1e-9:
                continue
            sim = float(np.dot(v / n, unit_vec))
            txt = (r["text"] or "").strip()
            excerpt = txt[:220] + ("…" if len(txt) > 220 else "")
            hits.append({
                "id": r["id"],
                "key": f"#{r['id']}",
                "agent": r["agent"] or "",
                "kind": r["kind"] or "",
                "src": r["src"] or "",
                "excerpt": excerpt,
                "sim": round(sim, 4),
            })
        hits.sort(key=lambda x: -x["sim"])
        return hits[:top_k]
    except Exception:
        return []


def evaluate_concept_expr(expr, top_concepts=8, top_shelves=4):
    """Parse & evaluate a concept math expression against bge-small-en-v1.5 + deck-mem."""
    t0 = time.time()
    raw = str(expr or "").strip()
    if not raw:
        return {"ok": False, "error": "Enter a concept expression, e.g. king - man + woman"}
    if len(raw) > 400:
        return {"ok": False, "error": "Expression too long (max 400 characters)"}

    tokens = _tokenize_expr(raw)
    concept_terms = []
    seen = set()
    for kind, val in tokens:
        if kind == "CONCEPT":
            if val not in seen:
                seen.add(val)
                concept_terms.append(val)

    if not concept_terms:
        return {"ok": False, "error": "Expression needs at least one concept word"}

    words, lex_mat = _get_lexicon()
    emb = _get_embedder()

    # Reuse lexicon vectors where exact lowercase match exists, embed novel terms
    lex_index = {w: i for i, w in enumerate(words)}
    to_embed = [t for t in concept_terms if t.lower() not in lex_index]
    embedded_map = {}
    if to_embed:
        vecs = emb(to_embed)
        for t, v in zip(to_embed, vecs):
            embedded_map[t] = _norm(v.astype(np.float32))

    vec_lookup = {}
    for t in concept_terms:
        low = t.lower()
        if low in lex_index:
            vec_lookup[t] = lex_mat[lex_index[low]].copy()
        else:
            vec_lookup[t] = embedded_map[t]

    try:
        kind, result = _Parser(tokens, vec_lookup).parse()
    except ValueError as e:
        return {"ok": False, "error": str(e)}

    if kind != "VEC":
        return {"ok": False, "error": "Expression evaluated to a bare number rather than a concept vector"}

    raw_norm = float(np.linalg.norm(result))
    unit = _norm(result)

    # Nearest lexicon concepts (excluding exact input terms)
    exclude_low = {t.lower() for t in concept_terms}
    sims = lex_mat @ unit
    order = np.argsort(-sims)
    nearest_concepts = []
    for idx in order:
        w = words[int(idx)]
        if w in exclude_low:
            continue
        nearest_concepts.append({"word": w, "sim": round(float(sims[int(idx)]), 4)})
        if len(nearest_concepts) >= top_concepts:
            break

    # Nearest shelves in deck-mem
    nearest_shelves = _search_shelves_by_vec(unit, top_k=top_shelves)

    # Operand geometry (angle between first two distinct concepts)
    vec_stats = {
        "norm": round(raw_norm, 4),
        "dim": int(unit.shape[0]),
        "primary_pair": None,
        "angle_deg": None,
        "cosine_sim": None,
    }
    if len(concept_terms) >= 2:
        a, b = concept_terms[0], concept_terms[1]
        c = float(np.clip(np.dot(vec_lookup[a], vec_lookup[b]), -1.0, 1.0))
        vec_stats["primary_pair"] = [a, b]
        vec_stats["cosine_sim"] = round(c, 4)
        vec_stats["angle_deg"] = round(math.degrees(math.acos(c)), 1)

    return {
        "ok": True,
        "expr": raw,
        "terms": concept_terms,
        "nearest_concepts": nearest_concepts,
        "nearest_shelves": nearest_shelves,
        "vector_stats": vec_stats,
        "lexicon_size": len(words),
        "elapsed_ms": round((time.time() - t0) * 1000.0, 1),
    }
