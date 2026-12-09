# indicmt: Low-Resource NMT for Indian Languages

Code for the M.Tech. dissertation *Integrated Low-Resource Neural Machine Translation for Indian Regional Languages using Transfer Learning, Multilingual Pretraining, and Linguistic Augmentation* (Kuldeep Saini, Mangalayatan University, 2026).

It implements the framework of Chapters 5–6:
- **Transfer learning:** staged fine-tuning of IndicTrans2 with temperature sampling and optional LoRA.
- **Back-translation:** filtered and tagged synthetic data.
- **Linguistic processing:** script handling, morphology-aware segmentation and controlled augmentation.

It also includes the evaluation used in Chapters 7–8 and a translation **application** (REST API and web UI).

Languages: English ↔ Hindi, Tamil, Assamese, Manipuri (Meitei Mayek), Bodo, Santali (Ol Chiki).

See **[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)** for the schedule, priorities and the mapping to dissertation tables.

## Install

```bash
python -m venv .venv && source .venv/bin/activate      # Python 3.10+
pip install -r requirements.txt && pip install -e .
huggingface-cli login                                  # models and datasets are gated: accept terms on each page first
pytest                                                 # 13 tests, no GPU needed
```

On Colab, open `notebooks/colab_quickstart.ipynb` (T4 GPU), which gets the first real results (configuration C2) in one sitting.

## Pipeline

```bash
python -m indicmt download-eval                         # IN22-Gen, IN22-Conv, FLORES-200 → data/eval
python -m indicmt download-bpcc --subsets bpcc-seed-latest daily
python -m indicmt import-bpcc                           # → data/raw/bpcc/eng_Latn-<lang>/train.*
python -m indicmt import-mono --file brx.txt --lang brx_Deva
python -m indicmt --profile t4 clean                    # Algorithm 5.1 → data/clean + Table 7.2 stats

python -m indicmt --profile t4 --exp C2 run             # pretrained, no fine-tuning
python -m indicmt --profile t4 --exp C3 run             # staged fine-tuning (Algorithm 5.2)
python -m indicmt --profile t4 --exp C4 backtranslate --langs brx_Deva \
        --reverse-model runs/C3/indic_en/stage2_brx_Deva/best
python -m indicmt --profile t4 --exp C4 run --directions en_indic
python -m indicmt --profile t4 --exp C6 run --directions en_indic

python -m indicmt evaluate                              # → runs/all_scores.csv, runs/tables/table_7_*.md
python -m indicmt significance --base C3 --system C6 --direction eng_Latn-brx_Deva
python -m indicmt human-sheets --direction eng_Latn-brx_Deva --systems C0 C3 C6
```

`scripts/run_all.sh` lists the full sequence. Experiments are defined in `configs/experiments.yaml`:

| ID | Configuration | ID | Configuration |
|---|---|---|---|
| C0 | bilingual Transformer from scratch | C5 | C3 + linguistic processing |
| C1 | multilingual Transformer from scratch | C6 | full framework |
| C2 | IndicTrans2, no fine-tuning | C7 | full framework, unfiltered BT |
| C3 | staged fine-tuning | S1–S4 | BPE / unigram / unigram+sampling / Morfessor+unigram |
| C4 | C3 + back-translation | | |

## The application

```bash
python -m indicmt translate "The hospital opens at nine." --tgt sat_Olck
python -m indicmt ui --en-indic runs/C6/en_indic/stage1/best --share          # Gradio web app
python -m indicmt serve --en-indic runs/C6/en_indic/stage1/best               # FastAPI on :8000, docs at /docs
curl -X POST localhost:8000/translate -H 'Content-Type: application/json' \
     -d '{"text": ["Good morning"], "src": "eng_Latn", "tgt": "brx_Deva"}'
```

Without `--en-indic`/`--indic-en`, the original AI4Bharat checkpoints are used. A `Dockerfile` is included for deployment.

## Notes

- **Tested here:** the configuration, cleaning, sampling, augmentation, reporting and human-evaluation code has unit tests (`pytest`). The GPU parts (training, generation, COMET) follow the official IndicTrans2 model-card usage but have not been run in this environment. Expect to fix small version-specific issues on first use. The code already handles the two known `IndicProcessor` import paths and the target-tokenizer change across `transformers` versions.
- **IN22 and FLORES-200 differ for Manipuri:** IN22 uses Meitei Mayek and FLORES-200 uses Bengali script. Bodo is not in FLORES-200. Scores are only comparable within one benchmark.
- **Report only what you run.** If an experiment is not run, remove it from the dissertation tables.
- **Licences:** IndicTrans2 models are MIT. Check each dataset's licence (BPCC, IN22, FLORES+) before redistributing data or models.
