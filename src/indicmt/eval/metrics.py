"""Automatic evaluation: BLEU, chrF++, COMET and paired bootstrap resampling (Section 5.10.1)."""
from __future__ import annotations

import random
from functools import lru_cache

from ..langs import ENG


def bleu_metric(tgt_lang: str):
    from sacrebleu.metrics import BLEU
    # 13a for English; the FLORES-200 SentencePiece tokeniser for Indic targets (recorded in the signature)
    return BLEU(tokenize="13a" if tgt_lang == ENG else "flores200")


def chrf_metric():
    from sacrebleu.metrics import CHRF
    return CHRF(word_order=2)                    # chrF++


def corpus_scores(hyps: list[str], refs: list[str], tgt_lang: str) -> dict:
    b, c = bleu_metric(tgt_lang), chrf_metric()
    bs, cs = b.corpus_score(hyps, [refs]), c.corpus_score(hyps, [refs])
    return {"bleu": round(bs.score, 2), "chrf++": round(cs.score, 2),
            "bleu_signature": str(b.get_signature()), "chrf_signature": str(c.get_signature())}


@lru_cache(maxsize=1)
def _comet(model_name: str):
    from comet import download_model, load_from_checkpoint
    return load_from_checkpoint(download_model(model_name))


def comet_score(srcs: list[str], hyps: list[str], refs: list[str], model_name: str = "Unbabel/wmt22-comet-da",
                batch_size: int = 32) -> float:
    import torch
    m = _comet(model_name)
    data = [{"src": s, "mt": h, "ref": r} for s, h, r in zip(srcs, hyps, refs)]
    out = m.predict(data, batch_size=batch_size, gpus=1 if torch.cuda.is_available() else 0, progress_bar=False)
    return round(float(out.system_score), 4)


def paired_bootstrap(sys_a: list[str], sys_b: list[str], refs: list[str], tgt_lang: str, metric: str = "chrf++",
                     n: int = 1000, seed: int = 1) -> dict:
    """Koehn (2004). Returns how often B beats A on resampled test sets and p = 1 - that share."""
    m = chrf_metric() if metric == "chrf++" else bleu_metric(tgt_lang)
    rng = random.Random(seed)
    N, wins = len(refs), 0
    for _ in range(n):
        idx = [rng.randrange(N) for _ in range(N)]
        a = m.corpus_score([sys_a[i] for i in idx], [[refs[i] for i in idx]]).score
        b = m.corpus_score([sys_b[i] for i in idx], [[refs[i] for i in idx]]).score
        wins += b > a
    return {"b_wins": wins / n, "p_value": round(1 - wins / n, 4), "significant": (1 - wins / n) < 0.05}
