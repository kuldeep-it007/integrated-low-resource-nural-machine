"""IndicTrans2 inference wrapper used by evaluation, back-translation and the app.

Follows the usage on the model cards of ai4bharat/indictrans2-*-dist-200M:
IndicProcessor.preprocess_batch -> tokenizer -> model.generate -> batch_decode ->
IndicProcessor.postprocess_batch. Works with the original checkpoints, with fully
fine-tuned checkpoints, and with LoRA adapter folders produced by train/finetune.py.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from ..langs import ENG

log = logging.getLogger(__name__)


def get_processor(inference: bool = True):
    try:                                    # path used on the current model cards
        from IndicTransToolkit.processor import IndicProcessor
    except ImportError:                     # path used by some package versions
        from IndicTransToolkit import IndicProcessor
    return IndicProcessor(inference=inference)


def _best_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    # XPU is integrated (shares system RAM); CPU is more reliable for inference
    return "cpu"


def load_model(name_or_path: str, device: str | None = None, fp16: bool = True):
    """Load tokenizer + model. A folder with adapter_config.json is treated as a LoRA adapter."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    device = device or _best_device()
    # XPU shared memory works more reliably with float32 for inference;
    # use fp16 only on CUDA where it's well-tested
    dtype = torch.float16 if (fp16 and device == "cuda") else torch.float32
    p = Path(name_or_path)
    if (p / "adapter_config.json").exists():
        from peft import PeftModel
        base = json.loads((p / "adapter_config.json").read_text())["base_model_name_or_path"]
        tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(base, trust_remote_code=True, torch_dtype=dtype)
        model = PeftModel.from_pretrained(model, str(p)).merge_and_unload()
    else:
        base = (p / "base_model.txt").read_text().strip() if (p / "base_model.txt").exists() else name_or_path
        tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(name_or_path, trust_remote_code=True, torch_dtype=dtype)
    return tok, model.to(device).eval(), device


class Translator:
    """translate(['Hello'], 'eng_Latn', 'hin_Deva') -> ['नमस्ते']"""

    def __init__(self, en_indic: str | None = None, indic_en: str | None = None, device: str | None = None,
                 fp16: bool = True, max_length: int = 256):
        self.paths = {"en_indic": en_indic, "indic_en": indic_en}
        self.device, self.fp16, self.max_length = device, fp16, max_length
        self._loaded: dict[str, tuple] = {}
        self.ip = get_processor(inference=True)

    def _get(self, which: str):
        if which not in self._loaded:
            if not self.paths[which]:
                raise ValueError(f"no model configured for {which}")
            log.info("loading %s from %s", which, self.paths[which])
            self._loaded[which] = load_model(self.paths[which], self.device, self.fp16)
        return self._loaded[which]

    def translate(self, sentences: list[str], src: str, tgt: str, batch_size: int = 16, num_beams: int = 4,
                  do_sample: bool = False, length_penalty: float = 1.0) -> list[str]:
        if src != ENG and tgt != ENG:                          # Indic -> Indic via English pivot
            mid = self.translate(sentences, src, ENG, batch_size, num_beams, do_sample, length_penalty)
            return self.translate(mid, ENG, tgt, batch_size, num_beams, do_sample, length_penalty)
        import torch

        tok, model, device = self._get("en_indic" if src == ENG else "indic_en")
        order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))   # less padding
        out: list[str | None] = [None] * len(sentences)
        for k in range(0, len(order), batch_size):
            idx = order[k:k + batch_size]
            batch = self.ip.preprocess_batch([sentences[i] for i in idx], src_lang=src, tgt_lang=tgt)
            enc = tok(batch, truncation=True, padding="longest", max_length=self.max_length,
                      return_tensors="pt", return_attention_mask=True).to(device)
            with torch.no_grad():
                gen = model.generate(**enc, use_cache=True, min_length=0, max_length=self.max_length,
                                     num_beams=1 if do_sample else num_beams, do_sample=do_sample,
                                     top_k=10 if do_sample else None, length_penalty=length_penalty,
                                     num_return_sequences=1)
            dec = tok.batch_decode(gen, skip_special_tokens=True, clean_up_tokenization_spaces=True)
            for i, t in zip(idx, self.ip.postprocess_batch(dec, lang=tgt)):
                out[i] = t
            # free XPU/CUDA memory between batches
            del enc, gen
            if device == "xpu":
                torch.xpu.empty_cache()
            elif device == "cuda":
                torch.cuda.empty_cache()
        return out  # type: ignore[return-value]


def from_config(cfg, en_indic: str | None = None, indic_en: str | None = None) -> Translator:
    return Translator(en_indic or cfg.model.en_indic, indic_en or cfg.model.indic_en,
                      max_length=cfg.model.max_length)
