"""Reading and writing parallel corpora in the IndicTrans2 directory layout.

    <root>/eng_Latn-hin_Deva/train.eng_Latn
    <root>/eng_Latn-hin_Deva/train.hin_Deva
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator

Pair = tuple[str, str]


def pair_dir(root: str | Path, src: str, tgt: str) -> Path:
    return Path(root) / f"{src}-{tgt}"


def read_lines(path: str | Path) -> list[str]:
    with open(path, encoding="utf-8") as f:
        return [l.rstrip("\n") for l in f]


def write_lines(path: str | Path, lines: Iterable[str]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for l in lines:
            f.write(l.replace("\n", " ") + "\n")


def read_parallel(root: str | Path, src: str, tgt: str, split: str = "train") -> list[Pair]:
    d = pair_dir(root, src, tgt)
    a, b = read_lines(d / f"{split}.{src}"), read_lines(d / f"{split}.{tgt}")
    if len(a) != len(b):
        raise ValueError(f"{d}: {len(a)} vs {len(b)} lines in {split}")
    return list(zip(a, b))


def write_parallel(root: str | Path, src: str, tgt: str, pairs: Iterable[Pair], split: str = "train") -> int:
    pairs = list(pairs)
    d = pair_dir(root, src, tgt)
    write_lines(d / f"{split}.{src}", (p[0] for p in pairs))
    write_lines(d / f"{split}.{tgt}", (p[1] for p in pairs))
    return len(pairs)


def iter_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n
