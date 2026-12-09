"""Subword segmentation for the controlled experiments S1-S4 (Section 5.8.2).

S1 bpe | S2 unigram | S3 unigram_sampling | S4 morfessor_unigram
For S4, words are first split into morph-like units with Morfessor 2.0 and every
non-initial morph is prefixed with " ##" (khelta -> "khel ##ta"); a unigram
SentencePiece model is trained on that text and the marker is removed on decoding.
"""
from __future__ import annotations

import logging
from pathlib import Path

log = logging.getLogger(__name__)
MORPH_MARK = " ##"   # survives SentencePiece NFKC normalisation; removed on decode


class MorfessorSegmenter:
    def __init__(self, model_path: str | Path | None = None):
        import morfessor
        self.io = morfessor.MorfessorIO()
        self.model = self.io.read_binary_model_file(str(model_path)) if model_path else None

    def train(self, lines: list[str], out_path: str | Path, count_modifier=lambda x: 1):
        import morfessor
        words = [w for l in lines for w in l.split()]
        self.model = morfessor.BaselineModel()
        self.model.load_data([(1, w) for w in set(words)], count_modifier=count_modifier)
        self.model.train_batch()
        self.io.write_binary_model_file(str(out_path), self.model)
        return self

    def segment_line(self, line: str) -> str:
        out = []
        for w in line.split():
            morphs = self.model.viterbi_segment(w)[0]
            out.append(MORPH_MARK.join(morphs))
        return " ".join(out)


def train_spm(lines_file: str | Path, prefix: str | Path, vocab_size: int, model_type: str,
              user_symbols: list[str] | None = None) -> str:
    import sentencepiece as spm
    spm.SentencePieceTrainer.train(
        input=str(lines_file), model_prefix=str(prefix), vocab_size=vocab_size,
        model_type=model_type, character_coverage=1.0, input_sentence_size=5_000_000,
        shuffle_input_sentence=True, pad_id=0, unk_id=1, bos_id=2, eos_id=3,
        user_defined_symbols=user_symbols or [], hard_vocab_limit=False)
    return f"{prefix}.model"


class Segmenter:
    """Unified encode/decode wrapper used by the from-scratch Transformer."""

    def __init__(self, spm_model: str, method: str, morfessor_model: str | None = None,
                 alpha: float = 0.1):
        import sentencepiece as spm
        self.sp = spm.SentencePieceProcessor(model_file=spm_model)
        self.method = method
        self.alpha = alpha
        self.morf = MorfessorSegmenter(morfessor_model) if method == "morfessor_unigram" else None

    def encode(self, text: str, training: bool = False) -> list[int]:
        if self.morf:
            text = self.morf.segment_line(text)
        sample = training and self.method == "unigram_sampling"
        return self.sp.encode(text, out_type=int, enable_sampling=sample, alpha=self.alpha, nbest_size=-1)

    def decode(self, ids: list[int]) -> str:
        return self.sp.decode(ids).replace(MORPH_MARK, "")

    @property
    def vocab_size(self) -> int:
        return self.sp.get_piece_size()


def spm_type(method: str) -> str:
    return "bpe" if method == "bpe" else "unigram"
