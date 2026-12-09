"""Controlled data augmentation - Algorithm 5.4.

1. Entity substitution: if a pair contains an aligned entity (same entry of the entity
   list on both sides), replace it on both sides by another entity of the same type.
2. Rare-form oversampling: repeat pairs whose target contains a rare word form.
The augmented data is capped at `cap_fraction` x the real data.
"""
from __future__ import annotations

import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

Entity = tuple[str, str]  # (english form, indic form)


def load_entities(path: str | Path, lang: str) -> dict[str, list[Entity]]:
    """TSV with columns: type, english, lang, indic. Returns {type: [(en, indic), ...]}."""
    out: dict[str, list[Entity]] = defaultdict(list)
    p = Path(path)
    if not p.exists():
        return out
    with open(p, encoding="utf-8") as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) >= 4 and row[2] == lang and not row[0].startswith("#"):
                out[row[0]].append((row[1], row[3]))
    return out


def _contains(text: str, word: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(word)}(?!\w)", text) is not None


def entity_substitution(pairs, entities: dict[str, list[Entity]], rng: random.Random):
    out = []
    for src, tgt in pairs:
        for etype, ents in entities.items():
            for en, ind in ents:
                if _contains(src, en) and ind in tgt:
                    choices = [e for e in ents if e != (en, ind)]
                    if not choices:
                        continue
                    en2, ind2 = rng.choice(choices)
                    out.append((re.sub(rf"(?<!\w){re.escape(en)}(?!\w)", en2, src), tgt.replace(ind, ind2)))
    return out


def rare_oversampling(pairs, threshold: int = 3, factor: int = 2):
    freq = Counter(w for _, t in pairs for w in t.split())
    out = []
    for src, tgt in pairs:
        if any(freq[w] < threshold for w in tgt.split()):
            out += [(src, tgt)] * factor
    return out


def augment(pairs, entities: dict[str, list[Entity]] | None = None, rare_threshold: int = 3,
            rare_factor: int = 2, cap_fraction: float = 0.5, seed: int = 1):
    """Return real + augmented pairs (augmented part capped). Also returns counts."""
    rng = random.Random(seed)
    ent = entity_substitution(pairs, entities or {}, rng)
    rare = rare_oversampling(pairs, rare_threshold, rare_factor)
    aug = ent + rare
    cap = int(cap_fraction * len(pairs))
    if len(aug) > cap:
        aug = rng.sample(aug, cap)
    return list(pairs) + aug, {"entity_substitution": len(ent), "rare_oversampling": len(rare), "kept": len(aug)}
