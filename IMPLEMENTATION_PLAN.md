# Implementation Plan

**Project:** Integrated Low-Resource Neural Machine Translation for Indian Regional Languages using Transfer Learning, Multilingual Pretraining, and Linguistic Augmentation
**Student:** Kuldeep Saini (20255120) · **Guide:** Mr. Shivendra Varshney · **Submission:** December 2026

This plan turns Chapters 5–7 of the dissertation into working software and real results. Each phase lists what to run, what it produces, and which dissertation table or figure it fills.

---

## 1. Time available and priorities

Submission is in December 2026, so there are roughly three weeks. The plan therefore ranks the work. Complete the **Must** items first, because they already give a defensible results chapter. Then add **Should** and **Could** items as time allows. Anything not run must be removed from the dissertation tables (or stated as not run), never estimated.

| Priority | Experiments | Fills | Est. GPU time on one T4* |
|---|---|---|---|
| **Must** | C2 (pretrained, zero-shot), C3 (staged fine-tuning, LoRA), automatic metrics, significance | Tables 7.1, 7.2, 7.4–7.6 (C2, C3 columns), 7.3 | 8–15 h |
| **Must** | C4 back-translation for the 4 low/medium languages (En→Indic) | Tables 7.4–7.7 (C4), 7.9 (two ratios only) | 8–12 h |
| **Should** | C0 bilingual baseline for the low tier; C5 and C6 | Tables 7.4–7.7 complete, Eq. 8.1 | 8–12 h |
| **Should** | Human evaluation, 1–3 directions × 100 sentences | Table 7.10, §8.6 error analysis | — (people) |
| **Could** | C7, C1, S1–S4 segmentation, full ratio sweep, iterative BT | Tables 7.8, 7.9, D.1–D.3 | 10–20 h |

\*Rough planning estimates for the 200M distilled models with the `t4` profile. Actual times depend on sentence lengths and data sizes. Record the real numbers in Table 7.11.

**Compute:** free Google Colab (T4) and Kaggle (2×T4, about 30 GPU hours per week) are enough for the Must and Should rows. Use both platforms in parallel, one direction each.

---

## 2. Week-by-week schedule

| Days | Phase | Actions | Output → dissertation |
|---|---|---|---|
| **Day 1** (today) | 0. Access & setup | Request access on Hugging Face to: both IndicTrans2 dist-200M models, IN22-Gen, IN22-Conv, flores_plus, BPCC (all gated; approval can take time, so do this first). Ask 2 bilingual evaluators per language for Hindi/Assamese/Bodo. Run `pytest`. | — |
| Day 1–2 | 1. First real results | `notebooks/colab_quickstart.ipynb` → `download-eval`, `run --exp C2`, `evaluate` | Tables 7.1, 7.4–7.6 column C2 |
| Day 2–4 | 2. Data | `download-bpcc --subsets bpcc-seed-latest daily` (+ a mined subset for hin/tam, capped at 300k pairs), `import-bpcc`, collect monolingual text, `import-mono`, `clean` | Table 7.2 (from `data/clean/table_7_2_stats.json`), tiers |
| Day 4–8 | 3. Transfer learning | `--exp C3 run` (Stage 1 both directions, then Stage 2 for medium/low languages) | Tables 7.4–7.6 column C3; Table 7.3 actual values |
| Day 8–11 | 4. Back-translation | `--exp C4 backtranslate` using the C3 Indic→En model as reverse model; `--exp C4 run --directions en_indic`; 2 ratios (1:1, 2:1) | Column C4; Table 7.9 |
| Day 11–14 | 5. Linguistic + full | `--exp C0 run --langs <low>`, `--exp C5 run`, `--exp C6 run`; send human-evaluation sheets | Columns C0, C5, C6; Table 7.7; Eq. 8.1 |
| Day 14–17 | 6. Evaluation | `evaluate` (with COMET), `significance`, collect human ratings, annotate ~50 outputs per direction with the error taxonomy (Figure 8.1) | Tables 7.10, 7.11, 8.1, 8.3; Figures 7.2–7.3 |
| Day 17–21 | 7. Write-up & submission | Fill every [TBF]/[TO BE FILLED]; delete rows or columns for experiments not run; update Abstract and §9.4.2/§10.1; university plagiarism check; guide approval; print and bind | Final dissertation |

---

## 3. Architecture (as in Figure 6.1)

```
configs/ default.yaml · experiments.yaml (C0–C7, S1–S4) · profiles/t4.yaml
src/indicmt/
  data/      download.py   IN22, FLORES+, BPCC import, monolingual import
             clean.py      Algorithm 5.1 (normalise, script, length ratio, overlap, dedupe, LaBSE)
             sampler.py    Eq. 4.17 temperature sampling
             augment.py    Algorithm 5.4 (entity substitution, rare-form oversampling)
  ling/      script.py     transliteration between Brahmi scripts (IndicNLP)
             segment.py    BPE / unigram / sampling / Morfessor + unigram (S1–S4)
  models/    translator.py IndicTrans2 inference (IndicProcessor → generate → postprocess), LoRA aware
  train/     finetune.py   Algorithm 5.2 staged fine-tuning (C3–C7), LoRA
             scratch.py    PyTorch Transformer from scratch (C0, C1, S1–S4)
  bt/        backtranslate.py  Algorithm 5.3 (beam, LaBSE, round-trip chrF, <BT> tag, ratio)
  eval/      metrics.py    BLEU, chrF++, COMET, paired bootstrap (Koehn 2004)
             report.py     Tables 7.4–7.7 as CSV/Markdown, Eq. 8.1 interaction term
             human.py      blind rating sheets (Appendix C), means, weighted kappa
  app/       api.py        FastAPI REST service   ·  ui.py  Gradio web demo
  __main__.py              CLI: python -m indicmt …
```

Data layout follows IndicTrans2: `data/<stage>/eng_Latn-<lang>/<split>.<lang>`. Every run writes `runs/<EXP>/config.json`, checkpoints, and `outputs/<testset>/<src>-<tgt>.txt`, so each number in Chapter 7 can be traced to the run that produced it (§6.12).

---

## 4. Phase details

### Phase 1: first real results (C2)
Translating 1,024 + 1,503 + 1,012 sentences × 12 directions with beam 5 gives genuine scores the same day. These scores are also the reference point the framework must beat.

### Phase 2: data
* **Parallel:** BPCC is organised in folders (`bpcc-seed-latest`, `daily`, `samanantar_v0.3_filtered`, `nllb_filtered`, `comparable`, …). Start with the human-translated seed folders. `import-bpcc` collects every `*.eng_Latn` / `*.<lang>` file pair under any `eng_Latn-<lang>` folder. If the layout differs, use `import-parallel` on the two text files directly. The WMT 2023/24 Indic MT data for Assamese and Manipuri can be added the same way.
* **Monolingual (for back-translation):** you need one clean sentence per line for Assamese, Manipuri (Meitei Mayek), Bodo and Santali. Candidate public sources include AI4Bharat's IndicCorp v2 and Sangraha collections and the WMT Indic MT monolingual data. Check each source's language coverage and licence, and record the source and size in Table 7.2.
* **Do not** use the BPCC back-translated subset (BPCC-BT) as real data (§5.4).
* `clean` writes the counts for Table 7.2 and assigns tiers (Table 3.1) automatically.

### Phase 3: transfer learning (C3)
* Stage 1 is a multilingual run per direction with T = 5. Stage 2 runs per language for the medium and low tiers, with 20% related-language data.
* With `--profile t4`, LoRA (rank 16) is used. Full fine-tuning of the 200M model also fits on a T4 if you prefer; set `train.lora.enabled: false`.
* Watch dev chrF++ in the logs. If Stage 2 lowers it for a language, keep the Stage 1 model for that language and report this honestly (§8.3.1).

### Phase 4: back-translation (C4)
* Use the **C3** Indic→En model as the reverse model, because a better reverse model gives better synthetic data.
* For the low tier, the round-trip chrF filter calls the forward model too. Inspect `data/synthetic/filtered/_inspect/` before training.
* Back-translation applies to the En→Indic direction (synthetic English source, real Indic target). For Indic→En, C4 equals C3 unless you also back-translate English monolingual text. State this in §7.6.

### Phase 5: linguistic processing (C5, C6)
* Fill `data/entities.tsv` (columns: type, English, language, native form) with a few hundred person, place and organisation names per language, for example from the IN22 sources' named entities or Wikipedia titles.
* For S1–S4, run `--exp S1 run` … `--exp S4 run`. These use the from-scratch model, so they are cheap on the small low-resource corpora.

### Phase 6: evaluation
```
python -m indicmt --profile t4 evaluate                       # all runs → runs/all_scores.csv, runs/tables/*.md
python -m indicmt significance --base C3 --system C6 --direction eng_Latn-brx_Deva
python -m indicmt human-sheets --direction eng_Latn-brx_Deva --systems C0 C3 C6
```
`evaluate` records SacreBLEU signatures. Quote them in §5.10.1. Use the `table_7_7_tiers.csv` output with `indicmt.eval.report.interaction_term` for Eq. 8.1.

---

## 5. The application

| Mode | Command | Use |
|---|---|---|
| CLI | `python -m indicmt translate "Good morning" --tgt brx_Deva` | quick checks |
| Web UI | `python -m indicmt ui --en-indic runs/C6/en_indic/stage1/best --share` | viva demo (public link from Colab) |
| REST API | `python -m indicmt serve --en-indic … --indic-en …` → `POST /translate` | integration; `/docs` gives Swagger UI |
| Docker | `docker build -t indicmt .` then `docker run -p 8000:8000 -v $PWD/runs:/models -e MODEL_EN_INDIC=/models/C6/en_indic/stage1/best indicmt` | deployment |

Indic↔Indic requests are pivoted through English. The API rejects unsupported codes and very long inputs.

---

## 6. Risks and mitigations

| Risk | Mitigation |
|---|---|
| Gated-access approval is slow | Request every repository on Day 1. Meanwhile run tests and prepare monolingual data. |
| Colab disconnects or quota ends | Keep `runs/` on Google Drive (the notebook does this). Every stage saves its best checkpoint. Use Kaggle as a second GPU. |
| Out of GPU memory | Keep LoRA on, lower `per_device_batch` to 8 and raise `grad_accum`, keep `fp16`. |
| Too little monolingual text for Santali or Bodo | Run BT with whatever is available, report the size in Table 7.2, and discuss it in §8.3.2 and §9.2.1. |
| LaBSE scores unreliable for Ol Chiki or Meitei | Use the lower threshold (0.65) already set, and inspect samples. |
| Library API differences (IndicTransToolkit, transformers) | Pinned minimums are in `requirements.txt`. The code handles the two known IndicProcessor import paths and the target-tokenizer change. If a call fails, check the model card example. |
| Not enough time | Drop the Could rows, then C7, then C5. Remove their columns from the tables. Never fill them with estimates. |

---

## 7. Definition of done

- [ ] Every value in Tables 7.2–7.11 comes from `runs/` or `data/clean/` files you can show your guide
- [ ] Table 7.3 shows the values actually used (including `--profile t4` changes)
- [ ] SacreBLEU signatures quoted; significance reported for C3 vs C6 (or the best pair available)
- [ ] Rows or columns for experiments not run are removed, and this is stated in §7.1
- [ ] Figures 7.2 and 7.3 drawn from the real tables
- [ ] App demo works from the saved best checkpoints
- [ ] Code and `runs/*/config.json` archived (e.g. a private GitHub repo) and the link added to Appendix B
