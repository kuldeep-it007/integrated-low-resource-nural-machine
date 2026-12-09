"""Staged fine-tuning of IndicTrans2 - Algorithm 5.2 (configurations C3-C7).

Stage 1: one multilingual run over all selected languages (temperature sampling, Eq. 4.17)
Stage 2: one run per language starting from Stage 1, with a small share of related-language data.
Each direction (en_indic / indic_en) uses its own pretrained model, as in IndicTrans2.
"""
from __future__ import annotations

import logging
import random
from pathlib import Path

from ..data.augment import augment, load_entities
from ..data.sampler import mix
from ..io_utils import pair_dir, read_parallel
from ..langs import ENG, LANGS
from ..ling.script import can_transliterate, transliterate

log = logging.getLogger(__name__)
Example = tuple[str, str, str, str]          # (src_text, tgt_text, src_lang, tgt_lang)


# ---------------------------------------------------------------- data assembly
def related_langs(lang: str, langs: list[str]) -> list[str]:
    fam, scr = LANGS[lang][1], LANGS[lang][2]
    rel = [l for l in langs if l != lang and (LANGS[l][1] == fam or LANGS[l][2] == scr)]
    return rel or [l for l in langs if l != lang]


def lang_pairs(cfg, lang: str) -> list[tuple[str, str]]:
    """English-Indic training pairs for one language, including the enabled components."""
    data = Path(cfg.project.data_dir)
    pairs = read_parallel(data / "clean", ENG, lang)
    if cfg.data.max_train_pairs_per_lang and len(pairs) > cfg.data.max_train_pairs_per_lang:
        pairs = random.Random(cfg.project.seed).sample(pairs, cfg.data.max_train_pairs_per_lang)
    if cfg.linguistic.enabled:
        ents = load_entities(cfg.linguistic.entity_lists, lang)
        pairs, stats = augment(pairs, ents, cfg.linguistic.rare_form_threshold, cfg.linguistic.rare_oversample,
                               cfg.linguistic.aug_cap_fraction, cfg.project.seed)
        log.info("%s augmentation: %s", lang, stats)
    return pairs


def synthetic_pairs(cfg, lang: str) -> list[tuple[str, str]]:
    """Back-translated (tagged English source, real Indic target) pairs from bt/backtranslate.py."""
    root = Path(cfg.project.data_dir) / "synthetic" / cfg.get("bt_tag", "filtered")
    if not (pair_dir(root, ENG, lang) / f"train.{lang}").exists():
        log.warning("no synthetic data for %s at %s - run `indicmt backtranslate` first", lang, root)
        return []
    return read_parallel(root, ENG, lang)


def to_examples(pairs, lang: str, direction: str, translit_to: str | None = None) -> list[Example]:
    tgt_lang = lang
    if translit_to and can_transliterate(lang, translit_to):        # Route B / script-sharing test
        pairs = [(e, transliterate(i, lang, translit_to)) for e, i in pairs]
        tgt_lang = translit_to
    if direction == "en_indic":
        return [(e, i, ENG, tgt_lang) for e, i in pairs]
    return [(i, e, tgt_lang, ENG) for e, i in pairs]


def build_direction_data(cfg, langs: list[str], direction: str) -> dict[str, list[Example]]:
    out = {}
    for lang in langs:
        ex = to_examples(lang_pairs(cfg, lang), lang, direction, cfg.linguistic.transliterate_to if cfg.linguistic.enabled else None)
        if cfg.backtranslation.enabled and direction == "en_indic":
            ex += to_examples(synthetic_pairs(cfg, lang), lang, direction)
        out[lang] = ex
        log.info("%s %s: %d training examples", direction, lang, len(ex))
    return out


def dev_examples(cfg, lang: str, direction: str) -> list[Example]:
    data = Path(cfg.project.data_dir)
    flores = data / "eval" / "flores_dev"
    if (pair_dir(flores, ENG, lang) / f"test.{lang}").exists():
        pairs = read_parallel(flores, ENG, lang, "test")
    else:                                                     # Bodo: held-out BPCC sample
        pairs = read_parallel(data / "clean", ENG, lang, "dev")
    return to_examples(pairs, lang, direction)


# ---------------------------------------------------------------- tokenisation
def tokenize(examples: list[Example], tok, ip, max_len: int):
    """IndicProcessor pre-processing + tokenisation, grouped by language pair."""
    from collections import defaultdict
    groups = defaultdict(list)
    for k, (s, t, sl, tl) in enumerate(examples):
        groups[(sl, tl)].append(k)
    input_ids, attn, labels = [None] * len(examples), [None] * len(examples), [None] * len(examples)
    for (sl, tl), idx in groups.items():
        src = ip.preprocess_batch([examples[i][0] for i in idx], src_lang=sl, tgt_lang=tl)
        try:      # recent IndicTransToolkit: targets are normalised without language tags
            tgt = ip.preprocess_batch([examples[i][1] for i in idx], src_lang=tl, tgt_lang=sl, is_target=True)
        except TypeError:
            tgt = [examples[i][1] for i in idx]
        enc = tok(src, truncation=True, max_length=max_len)
        if hasattr(tok, "as_target_tokenizer"):
            with tok.as_target_tokenizer():
                lab = tok(tgt, truncation=True, max_length=max_len)
        else:
            lab = tok(text_target=tgt, truncation=True, max_length=max_len)
        for j, i in enumerate(idx):
            input_ids[i], attn[i], labels[i] = enc["input_ids"][j], enc["attention_mask"][j], lab["input_ids"][j]
    from datasets import Dataset
    return Dataset.from_dict({"input_ids": input_ids, "attention_mask": attn, "labels": labels})


# ---------------------------------------------------------------- model loading
def load_for_training(path: str, cfg, base_name: str):
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    p = Path(path)
    is_adapter = (p / "adapter_config.json").exists()
    tok = AutoTokenizer.from_pretrained(base_name, trust_remote_code=True)   # tokenizer never changes
    model = AutoModelForSeq2SeqLM.from_pretrained(base_name if is_adapter else path, trust_remote_code=True,
                                                  torch_dtype=torch.float32)
    if hasattr(model.config, "dropout"):
        model.config.dropout = cfg.train.dropout
    if cfg.train.lora.enabled:
        from peft import LoraConfig, PeftModel, TaskType, get_peft_model
        if is_adapter:
            model = PeftModel.from_pretrained(model, path, is_trainable=True)
        else:
            names = {n.split(".")[-1] for n, _ in model.named_modules()}
            targets = [t for t in cfg.train.lora.target_modules if t in names]
            if not targets:
                raise ValueError(f"LoRA target modules {cfg.train.lora.target_modules} not found; "
                                 f"linear layer names include {sorted(n for n in names if 'proj' in n or 'fc' in n)}")
            model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_2_SEQ_LM, r=cfg.train.lora.rank,
                                                     lora_alpha=cfg.train.lora.alpha, lora_dropout=cfg.train.lora.dropout,
                                                     target_modules=targets))
        model.print_trainable_parameters()
    return tok, model


# ---------------------------------------------------------------- one training stage
def train_stage(cfg, init: str, base_name: str, train_ex: list[Example], dev_ex: list[Example], out_dir: str | Path,
                lr: float, max_steps: int) -> str:
    from sacrebleu.metrics import CHRF
    from transformers import (DataCollatorForSeq2Seq, EarlyStoppingCallback, Seq2SeqTrainer,
                              Seq2SeqTrainingArguments)

    from ..models.translator import get_processor

    ip = get_processor(inference=False)
    tok, model = load_for_training(init, cfg, base_name)
    train_ds = tokenize(train_ex, tok, ip, cfg.model.max_length)
    dev_ds = tokenize(dev_ex, tok, ip, cfg.model.max_length)
    refs = [e[1] for e in dev_ex]
    dev_tgt = [e[3] for e in dev_ex]
    ip_inf = get_processor(inference=True)
    chrf = CHRF(word_order=2)

    def compute_metrics(eval_pred):
        import numpy as np
        preds = eval_pred.predictions[0] if isinstance(eval_pred.predictions, tuple) else eval_pred.predictions
        preds = np.where(preds < 0, tok.pad_token_id, preds)
        dec = tok.batch_decode(preds, skip_special_tokens=True, clean_up_tokenization_spaces=True)
        hyps = [None] * len(dec)
        for lang in set(dev_tgt):
            idx = [i for i, l in enumerate(dev_tgt) if l == lang]
            for i, h in zip(idx, ip_inf.postprocess_batch([dec[i] for i in idx], lang=lang)):
                hyps[i] = h
        return {"chrf": chrf.corpus_score(hyps, [refs]).score}

    args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir), learning_rate=lr, max_steps=max_steps, warmup_steps=cfg.train.warmup_steps,
        lr_scheduler_type="inverse_sqrt", per_device_train_batch_size=cfg.train.per_device_batch,
        per_device_eval_batch_size=cfg.train.per_device_batch * 2, gradient_accumulation_steps=cfg.train.grad_accum,
        label_smoothing_factor=cfg.train.label_smoothing, weight_decay=0.0, fp16=cfg.train.fp16,
        eval_strategy="steps", eval_steps=cfg.train.eval_every, save_strategy="steps", save_steps=cfg.train.eval_every,
        save_total_limit=1, load_best_model_at_end=True, metric_for_best_model="chrf", greater_is_better=True,
        predict_with_generate=True, generation_max_length=cfg.model.max_length, generation_num_beams=1,
        logging_steps=100, report_to="none", seed=cfg.project.seed, dataloader_num_workers=2)
    trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=train_ds, eval_dataset=dev_ds,
                             data_collator=DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100),
                             compute_metrics=compute_metrics,
                             callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg.train.patience)])
    trainer.train()
    best = Path(out_dir) / "best"
    trainer.save_model(str(best))
    (best / "base_model.txt").write_text(base_name, encoding="utf-8")
    log.info("best checkpoint saved to %s (dev chrF++ %.2f)", best, trainer.state.best_metric or float("nan"))
    return str(best)


# ---------------------------------------------------------------- Algorithm 5.2
def run_staged(cfg, langs: list[str], direction: str, run_dir: str | Path, stage2_langs: list[str] | None = None) -> dict:
    base = cfg.model.en_indic if direction == "en_indic" else cfg.model.indic_en
    data = build_direction_data(cfg, langs, direction)
    # Stage 1: multilingual with temperature sampling
    total = cfg.train.stage1.max_steps * cfg.train.per_device_batch * cfg.train.grad_accum
    total = min(total, sum(len(v) for v in data.values()) * 3)
    mixed = [ex for _, ex in mix(data, cfg.train.stage1.temperature, total, cfg.project.seed)]
    dev = [e for l in langs for e in dev_examples(cfg, l, direction)[:300]]
    s1 = train_stage(cfg, base, base, mixed, dev, Path(run_dir) / direction / "stage1",
                     cfg.train.stage1.lr, cfg.train.stage1.max_steps)
    out = {"stage1": s1}
    # Stage 2: per language (by default the medium and low tiers)
    rng = random.Random(cfg.project.seed)
    for lang in stage2_langs or []:
        own = data[lang]
        rel = [e for r in related_langs(lang, langs) for e in data[r]]
        extra = rng.sample(rel, min(len(rel), int(cfg.train.stage2.related_ratio * len(own))))
        out[lang] = train_stage(cfg, s1, base, own + extra, dev_examples(cfg, lang, direction),
                                Path(run_dir) / direction / f"stage2_{lang}", cfg.train.stage2.lr,
                                cfg.train.stage2.max_steps)
    return out
