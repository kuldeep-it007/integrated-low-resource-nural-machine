#!/usr/bin/env bash
# Full experimental pipeline (Chapter 7). Run step by step the first time; every step
# writes to data/ or runs/<EXP>/ so it can be resumed. Add/remove --profile t4 as needed.
set -euo pipefail
P="--profile ${PROFILE:-t4}"
LOW="asm_Beng mni_Mtei brx_Deva sat_Olck"

# 1. data -----------------------------------------------------------------
python -m indicmt download-eval
python -m indicmt download-bpcc --subsets bpcc-seed-latest daily        # human-translated seed data
# for Hindi/Tamil you may add mined folders, e.g. --subsets samanantar_v0.3_filtered (large)
python -m indicmt import-bpcc --raw data/raw/bpcc_hf
# monolingual text for back-translation (one sentence per line), for each low-resource language:
#   python -m indicmt import-mono --file /path/to/brx_mono.txt --lang brx_Deva
python -m indicmt $P clean                                               # Table 7.2

# 2. baselines and transfer learning --------------------------------------------
python -m indicmt $P --exp C2 run                                        # pretrained, no fine-tuning
python -m indicmt $P --exp C3 run                                        # staged fine-tuning
python -m indicmt $P --exp C0 run --langs $LOW                           # bilingual from scratch (low tier)

# 3. back-translation with the C3 Indic->En model as the reverse model ----------------
for L in $LOW; do
  python -m indicmt $P --exp C4 backtranslate --langs $L \
    --reverse-model runs/C3/indic_en/stage2_$L/best --forward-model runs/C3/en_indic/stage2_$L/best
done
python -m indicmt $P --exp C4 run --directions en_indic

# 4. linguistic processing and the full framework --------------------------------
python -m indicmt $P --exp C5 run
python -m indicmt $P --exp C6 run --directions en_indic
# optional: C7 (needs `--exp C7 backtranslate` first), C1, S1-S4

# 5. evaluation ----------------------------------------------------------------
python -m indicmt $P evaluate                                            # Tables 7.4-7.7
for L in $LOW; do python -m indicmt $P significance --base C3 --system C6 --direction eng_Latn-$L; done
python -m indicmt $P human-sheets --direction eng_Latn-brx_Deva --systems C0 C3 C6
