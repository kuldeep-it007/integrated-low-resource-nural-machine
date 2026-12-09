"""Script normalisation and transliteration (Section 5.8.1).

Brahmi-derived scripts (Devanagari, Bengali-Assamese, Tamil ...) are converted by rule
with the IndicNLP library. Ol Chiki and Meitei Mayek are NOT Brahmi-derived and are
left unchanged unless you add your own mapping table.
"""
from __future__ import annotations

from ..langs import LANGS

_BRAHMI = {"Deva": "hi", "Beng": "bn", "Taml": "ta", "Gujr": "gu", "Guru": "pa", "Orya": "or",
           "Telu": "te", "Knda": "kn", "Mlym": "ml"}


def can_transliterate(src_code: str, tgt_code: str) -> bool:
    return src_code.split("_")[1] in _BRAHMI and tgt_code.split("_")[1] in _BRAHMI


def transliterate(text: str, src_code: str, tgt_code: str) -> str:
    """Rule-based conversion between Brahmi-derived scripts, e.g. asm_Beng -> hin_Deva."""
    if src_code.split("_")[1] == tgt_code.split("_")[1]:
        return text
    if not can_transliterate(src_code, tgt_code):
        raise ValueError(f"no rule-based mapping between {src_code} and {tgt_code}")
    from indicnlp.transliterate.unicode_transliterate import UnicodeIndicTransliterator

    return UnicodeIndicTransliterator.transliterate(text, _BRAHMI[src_code.split("_")[1]],
                                                    _BRAHMI[tgt_code.split("_")[1]])


def round_trip_ok(text: str, src_code: str, via_code: str) -> bool:
    """Check that converting to another script and back is lossless (Section 5.8.1)."""
    return transliterate(transliterate(text, src_code, via_code), via_code, src_code) == text


def family(code: str) -> str:
    return LANGS[code][1]
