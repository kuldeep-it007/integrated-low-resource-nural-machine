"""Command-line entry point:  python -m indicmt <command> [options]

  data      download-eval | download-bpcc | import-bpcc | import-parallel | import-mono
  prepare   clean                      -> data/clean, Table 7.2 statistics, tiers
  run       run --exp C2|C3|...|S4     -> trains (if needed) and translates all test sets
  bt        backtranslate --lang L     -> synthetic data for C4/C6/C7
  results   evaluate | tables | significance | human-sheets
  app       serve | ui | translate
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from .config import load_config, save_config
from .io_utils import read_lines, read_parallel, write_lines, write_parallel
from .langs import ENG

log = logging.getLogger("indicmt")


# ---------------------------------------------------------------- helpers
def eval_sentences(cfg, lang):
    """All dev/test sentences, used to remove overlap from training data (Algorithm 5.1, line 12)."""
    out = set()
    for d in (Path(cfg.project.data_dir) / "eval").glob(f"*/{ENG}-{lang}"):
        for f in d.glob("test.*"):
            out.update(read_lines(f))
    return out


def translate_testsets(cfg, translator, langs, out_dir, directions=("en_indic", "indic_en")):
    data = Path(cfg.project.data_dir) / "eval"
    for ts in cfg.data.eval_sets:
        for lang in langs:
            d = data / ts / f"{ENG}-{lang}"
            if not (d / f"test.{lang}").exists():
                continue
            for direction in directions:
                s, t = (ENG, lang) if direction == "en_indic" else (lang, ENG)
                hyps = translator.translate(read_lines(d / f"test.{s}"), s, t, num_beams=cfg.model.num_beams)
                write_lines(Path(out_dir) / "outputs" / ts / f"{s}-{t}.txt", hyps)
                log.info("translated %s %s-%s", ts, s, t)


def tiers(cfg):
    p = Path(cfg.project.data_dir) / "clean" / "tiers.json"
    return json.loads(p.read_text()) if p.exists() else {}


# ---------------------------------------------------------------- commands
def cmd_download_eval(cfg, a):
    from .data.download import download_flores, download_in22
    out = Path(cfg.project.data_dir) / "eval"
    download_in22(cfg.languages, out)
    download_flores(cfg.languages, out)


def cmd_download_bpcc(cfg, a):
    from .data.download import download_bpcc
    print(download_bpcc(cfg.languages, a.cache, tuple(a.subsets)))


def cmd_import_bpcc(cfg, a):
    from .data.download import import_bpcc
    print(import_bpcc(a.raw, cfg.languages, cfg.data.bpcc_local_dir))


def cmd_import_parallel(cfg, a):
    from .data.download import import_parallel
    print(import_parallel(a.src_file, a.tgt_file, a.lang, cfg.data.bpcc_local_dir))


def cmd_import_mono(cfg, a):
    from .data.download import import_mono
    print(import_mono(a.file, a.lang, cfg.data.mono_dir, cfg.backtranslation.max_mono_sentences))


def cmd_clean(cfg, a):
    from .data.clean import LabseScorer, clean_pairs, estimate_ratio_bounds, tier_of
    from .data.download import holdout_dev

    data = Path(cfg.project.data_dir)
    labse = LabseScorer() if cfg.cleaning.use_labse and not a.no_labse else None
    stats, tier_map = {}, {}
    for lang in a.langs or cfg.languages:
        raw = read_parallel(cfg.data.bpcc_local_dir, ENG, lang)
        dev_dir = data / "eval" / "flores_dev"
        ref = read_parallel(dev_dir, ENG, lang, "test") if (dev_dir / f"{ENG}-{lang}" / f"test.{lang}").exists() \
            else read_parallel(data / "eval" / "in22_conv", ENG, lang, "test")
        bounds = estimate_ratio_bounds(ref)
        thr = cfg.cleaning.labse_threshold
        if len(raw) < cfg.tiers.medium_min:
            thr = cfg.cleaning.labse_threshold_low
        kept, rep = clean_pairs(raw, ENG, lang, max_len=cfg.cleaning.max_len_chars, min_len=cfg.cleaning.min_len_chars,
                                script_min=cfg.cleaning.script_ratio_min, ratio_bounds=bounds,
                                eval_sentences=eval_sentences(cfg, lang), labse=labse, labse_threshold=thr)
        write_parallel(data / "clean", ENG, lang, kept)
        if not (dev_dir / f"{ENG}-{lang}").exists():
            holdout_dev(data / "clean", lang, cfg.data.dev_holdout_pairs, cfg.project.seed)
        tier_map[lang] = tier_of(rep.kept, cfg.tiers.high_min, cfg.tiers.medium_min)
        stats[lang] = {**rep.as_row(), "ratio_bounds": [round(x, 3) for x in bounds], "labse_threshold": thr,
                       "tier": tier_map[lang]}
        mono = Path(cfg.data.mono_dir) / f"{lang}.txt"
        stats[lang]["monolingual"] = len(read_lines(mono)) if mono.exists() else 0
    (data / "clean").mkdir(parents=True, exist_ok=True)
    (data / "clean" / "tiers.json").write_text(json.dumps(tier_map, indent=2))
    (data / "clean" / "table_7_2_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))


def cmd_run(cfg, a):
    run_dir = Path(cfg.project.runs_dir) / a.exp     # one folder per configuration (C0-C7, S1-S4)
    save_config(cfg, run_dir / "config.json")
    langs = a.langs or cfg.languages
    kind = cfg.kind
    if kind == "zeroshot":                                       # C2
        from .models.translator import from_config
        translate_testsets(cfg, from_config(cfg), langs, run_dir)
    elif kind == "scratch":                                      # C0, C1, S1-S4
        from .train.scratch import train_scratch
        print(train_scratch(cfg, langs, run_dir))
    elif kind == "finetune":                                     # C3-C7
        from .models.translator import Translator
        from .train.finetune import run_staged
        tmap = tiers(cfg)
        stage2 = a.stage2 or [l for l in langs if tmap.get(l, "Low") != "High"]
        ckpt = {d: run_staged(cfg, langs, d, run_dir, stage2) for d in a.directions}
        (run_dir / "checkpoints.json").write_text(json.dumps(ckpt, indent=2))
        for lang in langs:
            en = ckpt.get("en_indic", {}).get(lang) or ckpt.get("en_indic", {}).get("stage1")
            ie = ckpt.get("indic_en", {}).get(lang) or ckpt.get("indic_en", {}).get("stage1")
            translate_testsets(cfg, Translator(en or cfg.model.en_indic, ie or cfg.model.indic_en), [lang], run_dir,
                               directions=a.directions)
    else:
        raise ValueError(kind)


def cmd_backtranslate(cfg, a):
    from .bt.backtranslate import backtranslate
    from .models.translator import from_config
    tag = "unfiltered" if cfg.get("exp") == "C7" else "filtered"
    for lang in a.langs or cfg.languages:
        print(backtranslate(cfg, lang, from_config(cfg), tag, a.reverse_model, a.forward_model))


def cmd_evaluate(cfg, a):
    from .eval.report import evaluate_runs, make_tables
    df = evaluate_runs(cfg, cfg.project.runs_dir, use_comet=not a.no_comet)
    print(make_tables(df, Path(cfg.project.runs_dir) / "tables", a.testset, tiers(cfg)))


def cmd_significance(cfg, a):
    from .eval.metrics import paired_bootstrap
    runs = Path(cfg.project.runs_dir)
    lang = a.direction.split("-")[1] if a.direction.startswith(ENG) else a.direction.split("-")[0]
    s, t = a.direction.split("-")
    ref = read_lines(Path(cfg.project.data_dir) / "eval" / a.testset / f"{ENG}-{lang}" / f"test.{t}")
    A = read_lines(runs / a.base / "outputs" / a.testset / f"{a.direction}.txt")
    B = read_lines(runs / a.system / "outputs" / a.testset / f"{a.direction}.txt")
    print(paired_bootstrap(A, B, ref, t, a.metric, cfg.eval.bootstrap_samples))


def cmd_human_sheets(cfg, a):
    from .eval.human import make_sheets
    runs = Path(cfg.project.runs_dir)
    s, t = a.direction.split("-")
    lang = t if s == ENG else s
    srcs = read_lines(Path(cfg.project.data_dir) / "eval" / "in22_gen" / f"{ENG}-{lang}" / f"test.{s}")
    systems = {c: read_lines(runs / c / "outputs" / "in22_gen" / f"{a.direction}.txt") for c in a.systems}
    print(make_sheets(srcs, systems, runs / "human_eval", a.direction, cfg.eval.human_sample, cfg.project.seed))


def cmd_translate(cfg, a):
    from .models.translator import Translator
    tr = Translator(a.en_indic or cfg.model.en_indic, a.indic_en or cfg.model.indic_en)
    for line in tr.translate(a.text, a.src, a.tgt):
        print(line)


def cmd_serve(cfg, a):
    import os

    import uvicorn
    if a.en_indic:
        os.environ["MODEL_EN_INDIC"] = a.en_indic
    if a.indic_en:
        os.environ["MODEL_INDIC_EN"] = a.indic_en
    uvicorn.run("indicmt.app.api:app", host=a.host, port=a.port)


def cmd_ui(cfg, a):
    from .app.ui import launch
    launch(a.en_indic or cfg.model.en_indic, a.indic_en or cfg.model.indic_en, a.share, a.port)


# ---------------------------------------------------------------- parser
def main(argv=None):
    p = argparse.ArgumentParser(prog="indicmt")
    p.add_argument("--exp", help="experiment id from configs/experiments.yaml (e.g. C3)")
    p.add_argument("--profile", help="hardware profile from configs/profiles (e.g. t4)")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)
    langs = dict(nargs="*", default=None, help="language codes (default: all in config)")

    sub.add_parser("download-eval").set_defaults(fn=cmd_download_eval)
    s = sub.add_parser("download-bpcc"); s.add_argument("--cache", default="data/raw/bpcc_hf")
    s.add_argument("--subsets", nargs="+", default=["bpcc-seed-latest"]); s.set_defaults(fn=cmd_download_bpcc)
    s = sub.add_parser("import-bpcc"); s.add_argument("--raw", default="data/raw/bpcc_hf"); s.set_defaults(fn=cmd_import_bpcc)
    s = sub.add_parser("import-parallel"); s.add_argument("--src-file", required=True); s.add_argument("--tgt-file", required=True)
    s.add_argument("--lang", required=True); s.set_defaults(fn=cmd_import_parallel)
    s = sub.add_parser("import-mono"); s.add_argument("--file", required=True); s.add_argument("--lang", required=True)
    s.set_defaults(fn=cmd_import_mono)
    s = sub.add_parser("clean"); s.add_argument("--langs", **langs); s.add_argument("--no-labse", action="store_true")
    s.set_defaults(fn=cmd_clean)
    s = sub.add_parser("run"); s.add_argument("--langs", **langs); s.add_argument("--stage2", nargs="*")
    s.add_argument("--directions", nargs="+", default=["en_indic", "indic_en"]); s.set_defaults(fn=cmd_run)
    s = sub.add_parser("backtranslate"); s.add_argument("--langs", **langs); s.add_argument("--reverse-model")
    s.add_argument("--forward-model"); s.set_defaults(fn=cmd_backtranslate)
    s = sub.add_parser("evaluate"); s.add_argument("--testset", default="in22_gen"); s.add_argument("--no-comet", action="store_true")
    s.set_defaults(fn=cmd_evaluate)
    s = sub.add_parser("significance"); s.add_argument("--base", default="C3"); s.add_argument("--system", default="C6")
    s.add_argument("--direction", required=True, help="e.g. eng_Latn-brx_Deva"); s.add_argument("--testset", default="in22_gen")
    s.add_argument("--metric", default="chrf++", choices=["chrf++", "bleu"]); s.set_defaults(fn=cmd_significance)
    s = sub.add_parser("human-sheets"); s.add_argument("--direction", required=True)
    s.add_argument("--systems", nargs="+", default=["C0", "C3", "C6"]); s.set_defaults(fn=cmd_human_sheets)
    s = sub.add_parser("translate"); s.add_argument("text", nargs="+"); s.add_argument("--src", default=ENG)
    s.add_argument("--tgt", required=True); s.add_argument("--en-indic"); s.add_argument("--indic-en"); s.set_defaults(fn=cmd_translate)
    s = sub.add_parser("serve"); s.add_argument("--host", default="0.0.0.0"); s.add_argument("--port", type=int, default=8000)
    s.add_argument("--en-indic"); s.add_argument("--indic-en"); s.set_defaults(fn=cmd_serve)
    s = sub.add_parser("ui"); s.add_argument("--en-indic"); s.add_argument("--indic-en"); s.add_argument("--share", action="store_true")
    s.add_argument("--port", type=int, default=7860); s.set_defaults(fn=cmd_ui)

    a = p.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if a.cmd == "run" and not a.exp:
        p.error("run needs --exp (e.g. --exp C2)")
    a.fn(load_config(a.exp, profile=a.profile), a)


if __name__ == "__main__":
    main()
