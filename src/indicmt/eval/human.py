"""Human evaluation sheets (Appendix C) and aggregation for Table 7.10."""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd


def make_sheets(srcs: list[str], systems: dict[str, list[str]], out_dir: str | Path, direction: str,
                n: int = 100, seed: int = 1) -> Path:
    """Blind, shuffled rating sheet + a separate key file mapping codes to systems."""
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(srcs)), min(n, len(srcs))))
    codes = {name: f"S{k + 1}" for k, name in enumerate(rng.sample(list(systems), len(systems)))}
    rows = []
    for i in idx:
        for name, hyps in systems.items():
            rows.append({"item": f"{direction}-{i:04d}", "direction": direction, "source": srcs[i],
                         "system_code": codes[name], "output": hyps[i], "adequacy_1_5": "", "fluency_1_5": "",
                         "entity_or_number_error": "", "comment": ""})
    rng.shuffle(rows)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sheet = out / f"human_eval_{direction}.xlsx"
    pd.DataFrame(rows).to_excel(sheet, index=False)
    pd.DataFrame([{"system_code": c, "system": s} for s, c in codes.items()]).to_csv(out / f"key_{direction}.csv", index=False)
    return sheet


def quadratic_kappa(a: list[int], b: list[int], k: int = 5) -> float:
    """Weighted (quadratic) Cohen's kappa for two raters on a 1..k scale."""
    import numpy as np
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[x - 1, y - 1] += 1
    W = np.array([[(i - j) ** 2 / (k - 1) ** 2 for j in range(k)] for i in range(k)])
    E = np.outer(O.sum(1), O.sum(0)) / max(O.sum(), 1)
    den = (W * E).sum()
    return float(1 - (W * O).sum() / den) if den else 1.0


def aggregate(sheets: list[str | Path], key_csv: str | Path) -> pd.DataFrame:
    """Mean adequacy/fluency per system (Table 7.10). With two raters' sheets, also kappa."""
    key = pd.read_csv(key_csv).set_index("system_code")["system"]
    frames = []
    for r, s in enumerate(sheets):
        df = pd.read_excel(s)
        df["rater"] = r
        frames.append(df)
    df = pd.concat(frames)
    df["system"] = df["system_code"].map(key)
    table = df.groupby(["direction", "system"])[["adequacy_1_5", "fluency_1_5"]].mean().round(2)
    if len(sheets) == 2:
        m = frames[0].merge(frames[1], on=["item", "system_code"], suffixes=("_a", "_b"))
        table.attrs["kappa_adequacy"] = quadratic_kappa(m["adequacy_1_5_a"].astype(int).tolist(),
                                                        m["adequacy_1_5_b"].astype(int).tolist())
    return table
