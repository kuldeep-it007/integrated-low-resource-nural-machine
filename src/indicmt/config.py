"""Load configs/default.yaml and merge an experiment override (configs/experiments.yaml)."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]


class Cfg(dict):
    """dict with attribute access: cfg.train.stage1.lr"""

    def __getattr__(self, k: str) -> Any:
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Cfg(v) if isinstance(v, dict) else v

    def __setattr__(self, k: str, v: Any) -> None:
        self[k] = v


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(exp: str | None = None, default: str | Path = ROOT / "configs/default.yaml",
                experiments: str | Path = ROOT / "configs/experiments.yaml", profile: str | None = None,
                **overrides) -> Cfg:
    cfg = yaml.safe_load(Path(default).read_text(encoding="utf-8"))
    if exp:
        exps = yaml.safe_load(Path(experiments).read_text(encoding="utf-8"))
        if exp not in exps:
            raise KeyError(f"unknown experiment {exp!r}; choose from {sorted(exps)}")
        cfg = deep_merge(cfg, exps[exp])
        cfg["exp"] = exp
    if profile:                                   # e.g. configs/profiles/t4.yaml
        cfg = deep_merge(cfg, yaml.safe_load((ROOT / "configs/profiles" / f"{profile}.yaml").read_text(encoding="utf-8")))
        cfg["profile"] = profile
    cfg = deep_merge(cfg, overrides)
    return Cfg(cfg)


def save_config(cfg: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
