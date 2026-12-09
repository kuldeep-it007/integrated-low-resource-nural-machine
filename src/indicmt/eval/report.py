"""Evaluate run outputs and build tables in the layout of Chapter 7 (Tables 7.4-7.7).

Every run writes translations to runs/<EXP>/outputs/<testset>/<src>-<tgt>.txt.
`evaluate_runs` scores them; `make_tables` writes CSV + Markdown ready to paste.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from ..io_utils import read_lines
from ..langs import ENG, direction_label

log = logging.getLogger(__name__)
CONFIGS = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7"]


def evaluate_runs(cfg, runs_dir: str | Path, testsets: list[str] | None = None, use_comet: bool = True) -> pd.DataFrame:
    from .metrics import comet_score, corpus_scores

    data = Path(cfg.project.data_dir) / "eval"
    rows = []
    for run in sorted(p for p in Path(runs_dir).iterdir() if (p / "outputs").exists()):
        for ts in testsets or cfg.data.eval_sets:
            for f in sorted((run / "outputs" / ts).glob("*.txt")):
                src_l, tgt_l = f.stem.split("-")
                lang = tgt_l if src_l == ENG else src_l
                d = data / ts / f"{ENG}-{lang}"
                if not (d / f"test.{tgt_l}").exists():
                    continue
                srcs, refs, hyps = read_lines(d / f"test.{src_l}"), read_lines(d / f"test.{tgt_l}"), read_lines(f)
                if len(hyps) != len(refs):
                    log.warning("%s: %d outputs vs %d references - skipped", f, len(hyps), len(refs))
                    continue
                r = {"config": run.name, "testset": ts, "src": src_l, "tgt": tgt_l,
                     "direction": direction_label(src_l, tgt_l), **corpus_scores(hyps, refs, tgt_l)}
                if use_comet:
                    r["comet"] = comet_score(srcs, hyps, refs, cfg.eval.comet_model)
                rows.append(r)
                log.info("%s %s %s BLEU %.2f chrF++ %.2f", run.name, ts, r["direction"], r["bleu"], r["chrf++"])
    df = pd.DataFrame(rows)
    out = Path(runs_dir) / "all_scores.csv"
    df.to_csv(out, index=False)
    return df


def make_tables(scores: pd.DataFrame, out_dir: str | Path, testset: str = "in22_gen",
                tiers: dict[str, str] | None = None) -> dict[str, Path]:
    """Tables 7.4 (BLEU), 7.5 (chrF++), 7.6 (COMET) and 7.7 (tier averages and deltas)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = scores[scores.testset == testset]
    files = {}
    order = sorted(df.direction.unique(), key=lambda d: (not d.startswith("En"), d))
    for metric, name in (("bleu", "table_7_4_bleu"), ("chrf++", "table_7_5_chrf"), ("comet", "table_7_6_comet")):
        if metric not in df:
            continue
        t = df.pivot_table(index="direction", columns="config", values=metric).reindex(order)
        t = t[[c for c in CONFIGS if c in t.columns]]
        t.to_csv(out / f"{name}.csv")
        (out / f"{name}.md").write_text(t.to_markdown(floatfmt=".2f" if metric != "comet" else ".4f"), encoding="utf-8")
        files[name] = out / f"{name}.md"
    if tiers and "chrf++" in df:
        df = df.assign(lang=df.apply(lambda r: r.tgt if r.src == ENG else r.src, axis=1))
        df = df.assign(tier=df.lang.map(tiers))
        avg = df.pivot_table(index="config", columns="tier", values="chrf++")
        rows = {}
        base = lambda c: avg.loc[c] if c in avg.index else None
        for c, ref in (("C0", None), ("C3", "C0"), ("C4", "C3"), ("C5", "C3"), ("C6", "C3"), ("C7", "C6")):
            if c in avg.index:
                rows[c] = avg.loc[c] if ref is None or base(ref) is None else (avg.loc[c] - avg.loc[ref])
        t7 = pd.DataFrame(rows).T.reindex(columns=[x for x in ("High", "Medium", "Low") if x in avg.columns])
        t7.to_csv(out / "table_7_7_tiers.csv")
        (out / "table_7_7_tiers.md").write_text(
            "Row C0 = absolute chrF++; other rows = change vs the configuration named in Table 7.7.\n\n"
            + t7.to_markdown(floatfmt="+.2f"), encoding="utf-8")
        files["table_7_7"] = out / "table_7_7_tiers.md"
    return files


def interaction_term(t7_csv: str | Path) -> dict:
    """Equation 8.1: I = Δ_FULL − (Δ_BT + Δ_LING) per tier, from Table 7.7."""
    t = pd.read_csv(t7_csv, index_col=0)
    return {tier: round(t.loc["C6", tier] - (t.loc["C4", tier] + t.loc["C5", tier]), 2) for tier in t.columns}


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
