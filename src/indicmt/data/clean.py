"""Parallel corpus cleaning - Algorithm 5.1 of the dissertation.

Steps: Unicode/script normalisation -> empty/long removal -> script check ->
length-ratio filter (Eq. 5.1) -> evaluation-overlap removal -> deduplication ->
LaBSE similarity filter (Eq. 5.2). Every step records how many pairs it removed
(these counts fill Table 7.2).
"""
from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field

from ..langs import LANGS, SCRIPT_RANGES, script_of

log = logging.getLogger(__name__)
_ws = re.compile(r"\s+")


# ---------------------------------------------------------------- normalisation
_normalizers: dict[str, object] = {}


def normalise(text: str, lang: str) -> str:
    """NFC + whitespace + IndicNLP script normaliser when one exists for the language."""
    text = unicodedata.normalize("NFC", text or "").replace("​", "")
    text = _ws.sub(" ", text).strip()
    code = LANGS.get(lang, (None,) * 5)[3]
    if code:
        try:
            if code not in _normalizers:
                from indicnlp.normalize.indic_normalize import IndicNormalizerFactory
                _normalizers[code] = IndicNormalizerFactory().get_normalizer(code)
            text = _normalizers[code].normalize(text)
        except ImportError:  # IndicNLP not installed -> NFC only
            pass
    return text


def script_ratio(text: str, lang: str) -> float:
    """Share of letters that belong to the expected Unicode block(s)."""
    ranges = SCRIPT_RANGES[script_of(lang)]
    letters = [c for c in text if c.isalpha() or unicodedata.category(c).startswith("M")]
    if not letters:
        return 0.0
    ok = sum(any(a <= ord(c) <= b for a, b in ranges) for c in letters)
    return ok / len(letters)


def key(text: str) -> str:
    return hashlib.md5(_ws.sub(" ", text.lower()).strip().encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- length ratio
def estimate_ratio_bounds(pairs: list[tuple[str, str]], lo_pct: float = 2.5, hi_pct: float = 97.5,
                          slack: float = 0.15) -> tuple[float, float]:
    """r_min/r_max of Eq. 5.1 from clean (dev) data, widened by `slack`."""
    rs = sorted(len(t) / max(len(s), 1) for s, t in pairs if s and t)
    if len(rs) < 20:
        return 0.3, 3.0
    lo = rs[int(len(rs) * lo_pct / 100)]
    hi = rs[min(len(rs) - 1, int(len(rs) * hi_pct / 100))]
    return lo * (1 - slack), hi * (1 + slack)


# ---------------------------------------------------------------- LaBSE
class LabseScorer:
    def __init__(self, model: str = "sentence-transformers/LaBSE", device: str | None = None):
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(model, device=device)

    def scores(self, pairs: list[tuple[str, str]], batch_size: int = 256) -> list[float]:
        import numpy as np
        a = self.m.encode([p[0] for p in pairs], batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True)
        b = self.m.encode([p[1] for p in pairs], batch_size=batch_size, normalize_embeddings=True, show_progress_bar=True)
        return np.sum(a * b, axis=1).tolist()           # cosine similarity (Eq. 5.2)


# ---------------------------------------------------------------- main routine
@dataclass
class CleanReport:
    raw: int = 0
    kept: int = 0
    removed: Counter = field(default_factory=Counter)

    def as_row(self) -> dict:
        return {"raw": self.raw, "after_cleaning": self.kept,
                "removed_pct": round(100 * (1 - self.kept / max(self.raw, 1)), 1), **dict(self.removed)}


def clean_pairs(pairs, src_lang: str, tgt_lang: str, *, max_len: int = 600, min_len: int = 3,
                script_min: float = 0.8, ratio_bounds: tuple[float, float] = (0.3, 3.0),
                eval_sentences: set[str] | None = None, labse: LabseScorer | None = None,
                labse_threshold: float = 0.75) -> tuple[list[tuple[str, str]], CleanReport]:
    rep = CleanReport()
    eval_keys = {key(s) for s in (eval_sentences or ())}
    seen, kept = set(), []
    r_min, r_max = ratio_bounds
    for src, tgt in pairs:
        rep.raw += 1
        src, tgt = normalise(src, src_lang), normalise(tgt, tgt_lang)
        if min(len(src), len(tgt)) < min_len or max(len(src), len(tgt)) > max_len:
            rep.removed["empty_or_long"] += 1
            continue
        if script_ratio(src, src_lang) < script_min or script_ratio(tgt, tgt_lang) < script_min:
            rep.removed["wrong_script"] += 1
            continue
        if not (r_min <= len(tgt) / len(src) <= r_max):
            rep.removed["length_ratio"] += 1
            continue
        if key(src) in eval_keys or key(tgt) in eval_keys:
            rep.removed["eval_overlap"] += 1
            continue
        k = key(src + "\t" + tgt)
        if k in seen:
            rep.removed["duplicate"] += 1
            continue
        seen.add(k)
        kept.append((src, tgt))
    if labse is not None and kept:
        sc = labse.scores(kept)
        before = len(kept)
        kept = [p for p, s in zip(kept, sc) if s >= labse_threshold]
        rep.removed["labse"] += before - len(kept)
    rep.kept = len(kept)
    log.info("%s-%s cleaning: %s", src_lang, tgt_lang, rep.as_row())
    return kept, rep


def tier_of(n_pairs: int, high_min: int = 1_000_000, medium_min: int = 100_000) -> str:
    """Resource tier (Table 3.1)."""
    return "High" if n_pairs > high_min else ("Medium" if n_pairs >= medium_min else "Low")
