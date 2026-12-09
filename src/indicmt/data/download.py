"""Download evaluation sets (IN22, FLORES-200) and import parallel / monolingual data.

All AI4Bharat and FLORES+ repositories on Hugging Face are gated: open each dataset
page once, accept the conditions, then run `huggingface-cli login` before using this.
"""
from __future__ import annotations

import logging
import os
import random
from pathlib import Path

from ..io_utils import read_lines, write_lines, write_parallel
from ..langs import ENG, FLORES_CODE

log = logging.getLogger(__name__)

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def _token() -> str | None:
    from huggingface_hub import get_token
    return get_token()


def _dl(repo: str, filename: str) -> Path:
    """Download one file from a HF dataset repo and return the local path."""
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(repo, repo_type="dataset", filename=filename, token=_token()))


def _repo_parquets(repo: str) -> list[str]:
    from huggingface_hub import list_repo_files
    return [f for f in list_repo_files(repo, repo_type="dataset", token=_token())
            if f.endswith(".parquet")]


# ---------------------------------------------------------------- evaluation sets
def download_in22(langs: list[str], out_root: str | Path) -> None:
    """IN22-Gen and IN22-Conv.

    Both repos ship a single Parquet; columns are plain language codes
    (e.g. 'eng_Latn', 'hin_Deva') with no 'sentence_' prefix.
    """
    import pandas as pd

    for name, repo in (("in22_gen", "ai4bharat/IN22-Gen"),
                       ("in22_conv", "ai4bharat/IN22-Conv")):
        pq_files = _repo_parquets(repo)
        if not pq_files:
            log.warning("No parquet files in %s", repo)
            continue
        df = pd.concat([pd.read_parquet(_dl(repo, f)) for f in pq_files], ignore_index=True)
        log.info("%s: %d rows, cols sample: %s", name, len(df), list(df.columns[:6]))

        # English column may be 'eng_Latn' or 'sentence_eng_Latn'
        eng_col = ENG if ENG in df.columns else f"sentence_{ENG}"
        if eng_col not in df.columns:
            log.error("%s: cannot find English column; available: %s", name, list(df.columns))
            continue

        for lang in langs:
            tgt_col = lang if lang in df.columns else f"sentence_{lang}"
            if tgt_col not in df.columns:
                log.warning("%s: no column for %s; skipping", name, lang)
                continue
            pairs = list(zip(df[eng_col].tolist(), df[tgt_col].tolist()))
            n = write_parallel(Path(out_root) / name, ENG, lang, pairs, split="test")
            log.info("%s %s: %d pairs written", name, lang, n)


def download_flores(langs: list[str], out_root: str | Path) -> None:
    """FLORES+ (dev 997 / devtest 1012 sentences).

    One JSONL per language per split: dev/<code>.jsonl, devtest/<code>.jsonl.
    Each line has keys including 'id', 'text', 'split'.
    We sort by 'id' so English and target are aligned.
    """
    import json

    repo = "openlanguagedata/flores_plus"

    def load_jsonl(code: str, split: str) -> list[tuple[int, str]]:
        fname = f"{split}/{code}.jsonl"
        try:
            path = _dl(repo, fname)
        except Exception as e:
            log.warning("FLORES+ cannot download %s: %s", fname, e)
            return []
        rows = []
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                rows.append((r["id"], r["text"]))
        rows.sort(key=lambda x: x[0])
        return rows

    for split, name in (("dev", "flores_dev"), ("devtest", "flores_devtest")):
        eng_rows = load_jsonl(ENG, split)
        if not eng_rows:
            log.warning("FLORES+: could not load English %s", split)
            continue
        eng_ids  = [r[0] for r in eng_rows]
        eng_text = [r[1] for r in eng_rows]

        for lang in langs:
            code = FLORES_CODE.get(lang, lang)
            if code is None:
                log.warning("%s not in FLORES-200; skipping", lang)
                continue
            tgt_rows = load_jsonl(code, split)
            if not tgt_rows:
                continue
            # Align by id in case sets differ slightly
            tgt_map = {r[0]: r[1] for r in tgt_rows}
            pairs = [(eng_text[i], tgt_map[eid])
                     for i, eid in enumerate(eng_ids) if eid in tgt_map]
            n = write_parallel(Path(out_root) / name, ENG, lang, pairs, split="test")
            log.info("%s %s (%s): %d pairs", name, lang, code, n)


# ---------------------------------------------------------------- training data
def download_bpcc(langs: list[str], cache_dir: str | Path,
                  subsets: tuple[str, ...] = ("bpcc-seed-latest",)) -> Path:
    from huggingface_hub import snapshot_download
    patterns = [f"{s}/*" for s in subsets] + [f"{s}/**" for s in subsets]
    path = snapshot_download(repo_id="ai4bharat/BPCC", repo_type="dataset",
                             allow_patterns=patterns, local_dir=str(cache_dir),
                             token=_token())
    return Path(path)


def import_bpcc(raw_dir: str | Path, langs: list[str], out_root: str | Path) -> dict[str, int]:
    counts = {}
    raw_dir = Path(raw_dir)
    for lang in langs:
        src_all, tgt_all = [], []
        for d in sorted(p for p in raw_dir.rglob(f"*{ENG}-{lang}*") if p.is_dir()):
            for sf in sorted(d.glob(f"*.{ENG}")):
                tf = sf.with_suffix(f".{lang}")
                if tf.exists():
                    s, t = read_lines(sf), read_lines(tf)
                    if len(s) == len(t):
                        src_all += s
                        tgt_all += t
                        log.info("imported %s (%d pairs)", tf, len(t))
                    else:
                        log.warning("length mismatch, skipped: %s", tf)
        if src_all:
            counts[lang] = write_parallel(out_root, ENG, lang, zip(src_all, tgt_all), split="train")
        else:
            log.warning("no BPCC files found for %s under %s", lang, raw_dir)
    return counts


def import_parallel(src_file: str, tgt_file: str, lang: str,
                    out_root: str | Path, append: bool = True) -> int:
    s, t = read_lines(src_file), read_lines(tgt_file)
    if len(s) != len(t):
        raise ValueError("source and target files have different line counts")
    d = Path(out_root) / f"{ENG}-{lang}"
    if append and (d / f"train.{ENG}").exists():
        s = read_lines(d / f"train.{ENG}") + s
        t = read_lines(d / f"train.{lang}") + t
    return write_parallel(out_root, ENG, lang, zip(s, t))


def import_mono(file: str, lang: str, mono_dir: str | Path,
                max_lines: int | None = None, seed: int = 1) -> int:
    lines = [l.strip() for l in read_lines(file) if l.strip()]
    lines = list(dict.fromkeys(lines))
    if max_lines and len(lines) > max_lines:
        random.Random(seed).shuffle(lines)
        lines = lines[:max_lines]
    write_lines(Path(mono_dir) / f"{lang}.txt", lines)
    return len(lines)


def holdout_dev(root: str | Path, lang: str, n: int, seed: int = 1) -> int:
    from ..io_utils import read_parallel
    pairs = read_parallel(root, ENG, lang)
    rng = random.Random(seed)
    idx = set(rng.sample(range(len(pairs)), min(n, len(pairs) // 10)))
    dev   = [p for i, p in enumerate(pairs) if i in idx]
    train = [p for i, p in enumerate(pairs) if i not in idx]
    write_parallel(root, ENG, lang, train, "train")
    write_parallel(root, ENG, lang, dev,   "dev")
    return len(dev)
