"""Temperature-based sampling of language pairs (Equation 4.17)."""
from __future__ import annotations

import random
from typing import Sequence


def temperature_probs(sizes: Sequence[int], T: float) -> list[float]:
    """p_k(T) = q_k^(1/T) / sum_j q_j^(1/T), with q_k = n_k / sum n."""
    total = float(sum(sizes))
    if total <= 0:
        raise ValueError("all corpora are empty")
    w = [(n / total) ** (1.0 / T) if n > 0 else 0.0 for n in sizes]
    z = sum(w)
    return [x / z for x in w]


def mix(datasets: dict[str, list], T: float, total: int, seed: int = 1) -> list[tuple[str, object]]:
    """Draw `total` examples, choosing the language by p_k(T) and the example uniformly
    (with replacement for small corpora). Returns a shuffled list of (lang, example)."""
    rng = random.Random(seed)
    langs = list(datasets)
    probs = temperature_probs([len(datasets[l]) for l in langs], T)
    counts = {l: int(round(p * total)) for l, p in zip(langs, probs)}
    out = []
    for l in langs:
        data = datasets[l]
        if not data:
            continue
        n = counts[l]
        if n <= len(data):
            out += [(l, x) for x in rng.sample(data, n)]
        else:                                    # oversample small corpora
            full, rest = divmod(n, len(data))
            out += [(l, x) for x in data] * full + [(l, x) for x in rng.sample(data, rest)]
    rng.shuffle(out)
    return out
