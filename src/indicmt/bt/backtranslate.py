"""Filtered and tagged back-translation - Algorithm 5.3.

monolingual Indic text --(reverse model Indic->En)--> synthetic English sources
  -> LaBSE similarity filter -> round-trip chrF check (low tier) -> "<BT>" tag
  -> sample synthetic_ratio x |real data| pairs -> data/synthetic/<tag>/eng_Latn-<lang>/train.*
"""
from __future__ import annotations

import logging
import random
from pathlib import Path

from ..data.clean import tier_of
from ..io_utils import read_lines, read_parallel, write_parallel
from ..langs import ENG

log = logging.getLogger(__name__)


def backtranslate(cfg, lang: str, translator, out_tag: str = "filtered", reverse_model: str | None = None,
                  forward_model: str | None = None) -> dict:
    """translator: models.translator.Translator (its indic_en/en_indic paths may be fine-tuned checkpoints)."""
    from sacrebleu.metrics import CHRF

    bt = cfg.backtranslation
    data = Path(cfg.project.data_dir)
    if reverse_model:
        translator.paths["indic_en"] = reverse_model
    if forward_model:
        translator.paths["en_indic"] = forward_model
    mono = [l for l in read_lines(data / "mono" / f"{lang}.txt") if l.strip()]
    real = read_parallel(data / "clean", ENG, lang)
    tier = tier_of(len(real), cfg.tiers.high_min, cfg.tiers.medium_min)
    need = int(bt.synthetic_ratio * len(real))
    rng = random.Random(cfg.project.seed)
    rng.shuffle(mono)
    mono = mono[: min(len(mono), bt.max_mono_sentences, int(need * 1.6) + 1000)]   # filtering removes some
    stats = {"lang": lang, "tier": tier, "mono_used": len(mono)}

    # 1. reverse translation (beam for low resource, sampling optional for higher tiers)
    sample = bt.decoding == "sample" and tier != "Low"
    synth = translator.translate(mono, lang, ENG, num_beams=cfg.model.num_beams, do_sample=sample)
    pairs = [(s, t) for s, t in zip(synth, mono) if s and s.strip()]

    # 2. similarity filter
    if bt.labse_threshold > -1:
        from ..data.clean import LabseScorer
        sc = LabseScorer().scores(pairs)
        pairs = [p for p, s in zip(pairs, sc) if s >= bt.labse_threshold]
    stats["after_labse"] = len(pairs)

    # 3. round-trip check for the low tier
    if tier == "Low" and bt.round_trip_chrf_min > -1 and pairs:
        chrf = CHRF(word_order=2)
        back = translator.translate([s for s, _ in pairs], ENG, lang, num_beams=cfg.model.num_beams)
        pairs = [p for p, r in zip(pairs, back) if chrf.sentence_score(r, [p[1]]).score >= bt.round_trip_chrf_min]
    stats["after_round_trip"] = len(pairs)

    # 4. tag and sample
    pairs = [(f"{bt.tag} {s}", t) for s, t in pairs]
    rng.shuffle(pairs)
    pairs = pairs[:need]
    stats["synthetic_kept"] = write_parallel(data / "synthetic" / out_tag, ENG, lang, pairs)
    # small sample for manual inspection (Section 6.9)
    write_parallel(data / "synthetic" / out_tag / "_inspect", ENG, lang, pairs[:50])
    log.info("back-translation %s", stats)
    return stats
