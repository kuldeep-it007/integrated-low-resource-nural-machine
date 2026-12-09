"""Tests for the parts of the pipeline that do not need a GPU or model downloads."""
import random

import pandas as pd
import pytest

from indicmt.config import deep_merge, load_config
from indicmt.data.augment import augment, entity_substitution, rare_oversampling
from indicmt.data.clean import clean_pairs, estimate_ratio_bounds, script_ratio, tier_of
from indicmt.data.sampler import mix, temperature_probs
from indicmt.eval.human import quadratic_kappa
from indicmt.eval.report import interaction_term, make_tables
from indicmt.io_utils import read_parallel, write_parallel
from indicmt.langs import direction_label


# ---------------------------------------------------------------- config
def test_experiment_overrides():
    c4 = load_config("C4")
    assert c4.kind == "finetune" and c4.backtranslation.enabled and not c4.linguistic.enabled
    c7 = load_config("C7")
    assert c7.backtranslation.labse_threshold == -1.0 and c7.bt_tag == "unfiltered"
    assert load_config("S4").scratch.segmentation == "morfessor_unigram"
    with pytest.raises(KeyError):
        load_config("C99")


def test_t4_profile_overrides_budget():
    c = load_config("C3", profile="t4")
    assert c.train.stage1.max_steps == 4000 and c.train.stage1.lr == 3.0e-5 and c.train.lora.enabled


def test_deep_merge_keeps_unrelated_keys():
    assert deep_merge({"a": {"x": 1, "y": 2}}, {"a": {"y": 3}}) == {"a": {"x": 1, "y": 3}}


# ---------------------------------------------------------------- sampler (Eq. 4.17)
def test_temperature_matches_dissertation_figure_4_4():
    sizes = [8_000_000, 2_000_000, 300_000, 50_000]
    t1 = temperature_probs(sizes, 1)
    t5 = temperature_probs(sizes, 5)
    assert round(t1[-1] * 100, 2) == 0.48           # smallest pair < 1 % at T = 1
    assert round(t5[-1] * 100, 1) == 13.7           # about 14 % at T = 5
    assert round(t5[0] * 100, 1) == 37.9
    assert abs(sum(t5) - 1) < 1e-9


def test_mix_oversamples_small_corpora():
    data = {"big": list(range(1000)), "small": list(range(10))}
    out = mix(data, T=100, total=200, seed=1)       # near-uniform
    counts = pd.Series([l for l, _ in out]).value_counts()
    expected = round(temperature_probs([1000, 10], 100)[1] * 200)
    assert counts["small"] == expected and expected > 10 * 9   # small corpus repeated ~10x
    assert len(out) == 200


# ---------------------------------------------------------------- cleaning (Algorithm 5.1)
def test_script_ratio():
    assert script_ratio("नमस्ते दुनिया", "hin_Deva") == 1.0
    assert script_ratio("hello world", "hin_Deva") == 0.0
    assert script_ratio("ᱥᱟᱱᱛᱟᱲᱤ", "sat_Olck") == 1.0


def test_clean_pairs_removes_each_problem():
    pairs = [
        ("This is a good sentence.", "यह एक अच्छा वाक्य है।"),
        ("This is a good sentence.", "यह एक अच्छा वाक्य है।"),        # duplicate
        ("Hi", ""),                                                      # empty
        ("A wrong script example here.", "this is english text"),       # wrong script
        ("Short.", "यह बहुत ही लंबा वाक्य है जो अनुपात की जाँच में असफल होगा।"),  # length ratio
        ("Test set sentence.", "परीक्षण वाक्य।"),                          # overlaps evaluation data
    ]
    kept, rep = clean_pairs(pairs, "eng_Latn", "hin_Deva", ratio_bounds=(0.5, 2.0),
                            eval_sentences={"Test set sentence."})
    assert kept == [("This is a good sentence.", "यह एक अच्छा वाक्य है।")]
    assert rep.removed == {"duplicate": 1, "empty_or_long": 1, "wrong_script": 1, "length_ratio": 1, "eval_overlap": 1}
    assert rep.as_row()["removed_pct"] == 83.3


def test_ratio_bounds_and_tiers():
    lo, hi = estimate_ratio_bounds([("a" * 10, "b" * k) for k in range(8, 13)] * 10)
    assert lo < 0.8 and hi > 1.2
    assert tier_of(2_000_000) == "High" and tier_of(200_000) == "Medium" and tier_of(5_000) == "Low"


# ---------------------------------------------------------------- augmentation (Algorithm 5.4)
def test_entity_substitution_replaces_both_sides():
    ents = {"PER": [("Ravi", "रवि"), ("Sita", "सीता")]}
    out = entity_substitution([("Ravi went home.", "रवि घर गया।")], ents, random.Random(0))
    assert out == [("Sita went home.", "सीता घर गया।")]


def test_augment_is_capped():
    pairs = [(f"s{i}", f"t{i} rare{i}") for i in range(10)]          # every target has a rare word
    assert len(rare_oversampling(pairs, 3, 2)) == 20
    allp, stats = augment(pairs, {}, 3, 2, cap_fraction=0.5)
    assert len(allp) == 15 and stats["kept"] == 5


# ---------------------------------------------------------------- io
def test_parallel_roundtrip(tmp_path):
    write_parallel(tmp_path, "eng_Latn", "brx_Deva", [("a", "अ"), ("b", "ब")])
    assert read_parallel(tmp_path, "eng_Latn", "brx_Deva") == [("a", "अ"), ("b", "ब")]


# ---------------------------------------------------------------- reporting
def test_tables_and_interaction(tmp_path):
    rows = []
    for cfg_, base in (("C0", 20), ("C3", 30), ("C4", 33), ("C5", 31), ("C6", 33.5)):
        for lang, tier, off in (("hin_Deva", "High", 20), ("brx_Deva", "Low", 0)):
            rows.append({"config": cfg_, "testset": "in22_gen", "src": "eng_Latn", "tgt": lang,
                         "direction": direction_label("eng_Latn", lang), "bleu": base, "chrf++": base + off,
                         "comet": 0.5})
    df = pd.DataFrame(rows)
    files = make_tables(df, tmp_path, tiers={"hin_Deva": "High", "brx_Deva": "Low"})
    assert "En→Brx" in files["table_7_5_chrf"].read_text()
    I = interaction_term(tmp_path / "table_7_7_tiers.csv")
    assert I == {"High": -0.5, "Low": -0.5}                          # 3.5 - (3 + 1)


def test_quadratic_kappa():
    assert quadratic_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == 1.0
    assert quadratic_kappa([1, 1, 5, 5], [5, 5, 1, 1]) < 0
