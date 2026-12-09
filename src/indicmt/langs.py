"""Language metadata used across the pipeline (Table 5.1 of the dissertation)."""
from __future__ import annotations

ENG = "eng_Latn"

LANGS = {
    #  code        name        family           script         IndicNLP code  short
    "hin_Deva": ("Hindi", "Indo-Aryan", "Devanagari", "hi", "Hi"),
    "tam_Taml": ("Tamil", "Dravidian", "Tamil", "ta", "Ta"),
    "asm_Beng": ("Assamese", "Indo-Aryan", "Bengali-Assamese", "as", "As"),
    "mni_Mtei": ("Manipuri", "Tibeto-Burman", "Meitei Mayek", None, "Mni"),
    "mni_Beng": ("Manipuri", "Tibeto-Burman", "Bengali", "bn", "Mni"),
    "brx_Deva": ("Bodo", "Tibeto-Burman", "Devanagari", "hi", "Brx"),
    "sat_Olck": ("Santali", "Austroasiatic", "Ol Chiki", None, "Sat"),
    "eng_Latn": ("English", "Indo-European", "Latin", None, "En"),
}

# Unicode blocks used for the script check in cleaning (Algorithm 5.1, line 6)
SCRIPT_RANGES = {
    "Deva": [(0x0900, 0x097F), (0xA8E0, 0xA8FF)],
    "Beng": [(0x0980, 0x09FF)],
    "Taml": [(0x0B80, 0x0BFF)],
    "Mtei": [(0xABC0, 0xABFF), (0xAAE0, 0xAAFF)],
    "Olck": [(0x1C50, 0x1C7F)],
    "Latn": [(0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F)],
}

# FLORES-200 does not contain Bodo; Manipuri there is in Bengali script.
FLORES_CODE = {"mni_Mtei": "mni_Beng", "brx_Deva": None}


def script_of(code: str) -> str:
    return code.split("_")[1]


def name(code: str) -> str:
    return LANGS[code][0]


def short(code: str) -> str:
    return LANGS[code][4]


def direction_label(src: str, tgt: str) -> str:
    """e.g. 'En→Hi' as used in Tables 7.4-7.6."""
    return f"{short(src)}→{short(tgt)}"
