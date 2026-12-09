"""Transformer trained from scratch - baselines C0 (bilingual), C1 (multilingual) and the
controlled segmentation experiments S1-S4. Plain PyTorch so that only the segmentation
changes between S1-S4 (Section 5.8.2).
"""
from __future__ import annotations

import logging
import math
import random
from pathlib import Path

from ..io_utils import read_parallel, write_lines
from ..langs import ENG

log = logging.getLogger(__name__)
PAD, UNK, BOS, EOS = 0, 1, 2, 3


def tag(lang: str) -> str:
    return f"<2{lang}>"


def build_model(vocab: int, c):
    import torch
    import torch.nn as nn

    class PosEnc(nn.Module):
        def __init__(self, d, max_len=1024):
            super().__init__()
            pe = torch.zeros(max_len, d)
            pos = torch.arange(max_len).unsqueeze(1)
            div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))   # Eqs. 4.11-4.12
            pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
            self.register_buffer("pe", pe)

        def forward(self, x):
            return x + self.pe[: x.size(1)]

    class NMT(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(vocab, c.d_model, padding_idx=PAD)        # shared src/tgt vocabulary
            self.pos = PosEnc(c.d_model)
            self.drop = nn.Dropout(c.dropout)
            self.tf = nn.Transformer(c.d_model, c.heads, c.layers, c.layers, c.ff, c.dropout,
                                     batch_first=True, norm_first=True)
            self.out = nn.Linear(c.d_model, vocab, bias=False)
            self.out.weight = self.emb.weight                                  # tied output projection
            self.scale = math.sqrt(c.d_model)

        def embed(self, x):
            return self.drop(self.pos(self.emb(x) * self.scale))

        def encode(self, src):
            return self.tf.encoder(self.embed(src), src_key_padding_mask=src.eq(PAD))

        def decode(self, mem, src, tgt_in):
            T = tgt_in.size(1)
            causal = torch.triu(torch.full((T, T), float("-inf"), device=tgt_in.device), 1)
            h = self.tf.decoder(self.embed(tgt_in), mem, tgt_mask=causal, tgt_key_padding_mask=tgt_in.eq(PAD),
                                memory_key_padding_mask=src.eq(PAD))
            return self.out(h)

        def forward(self, src, tgt_in):
            return self.decode(self.encode(src), src, tgt_in)

    return NMT()


def batches(examples, max_tokens: int, shuffle: bool, rng: random.Random):
    """Token-based batching; examples are (src_ids, tgt_ids)."""
    order = sorted(range(len(examples)), key=lambda i: len(examples[i][0]))
    out, cur, longest = [], [], 0
    for i in order:
        L = max(len(examples[i][0]), len(examples[i][1])) + 2
        if cur and max(longest, L) * (len(cur) + 1) > max_tokens:
            out.append(cur)
            cur, longest = [], 0
        cur.append(i)
        longest = max(longest, L)
    if cur:
        out.append(cur)
    if shuffle:
        rng.shuffle(out)
    return out


def pad(seqs, device):
    import torch
    n = max(len(s) for s in seqs)
    return torch.tensor([s + [PAD] * (n - len(s)) for s in seqs], device=device)


def beam_search(model, src_ids: list[int], device, beam: int = 5, max_len: int = 200, alpha: float = 1.0):
    import torch
    src = torch.tensor([src_ids], device=device)
    mem = model.encode(src)
    hyps = [([BOS], 0.0)]
    done = []
    for _ in range(max_len):
        cand = []
        for seq, score in hyps:
            tgt = torch.tensor([seq], device=device)
            logp = model.decode(mem, src, tgt)[0, -1].log_softmax(-1)
            top = logp.topk(beam)
            for lp, tok in zip(top.values.tolist(), top.indices.tolist()):
                cand.append((seq + [tok], score + lp))
        cand.sort(key=lambda x: x[1], reverse=True)
        hyps = []
        for seq, score in cand[:beam]:
            (done if seq[-1] == EOS else hyps).append((seq, score))
        if len(done) >= beam or not hyps:
            break
    done = done or hyps
    best = max(done, key=lambda x: x[1] / (len(x[0]) ** alpha))                # Eq. 4.13
    return [t for t in best[0][1:] if t not in (EOS, PAD)]


def train_scratch(cfg, langs: list[str], run_dir: str | Path, direction_filter: str | None = None) -> dict:
    """Train one model (multilingual if cfg.scratch.multilingual else one per language) and
    write test translations for every direction to run_dir/outputs/."""
    import torch
    from sacrebleu.metrics import CHRF

    from ..ling.segment import MorfessorSegmenter, Segmenter, spm_type, train_spm

    c = cfg.scratch
    run_dir = Path(run_dir)
    data = Path(cfg.project.data_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    groups = [langs] if c.get("multilingual") else [[l] for l in langs]
    results = {}
    for group in groups:
        gdir = run_dir / ("multi" if len(group) > 1 else group[0])
        gdir.mkdir(parents=True, exist_ok=True)
        train = {l: read_parallel(data / "clean", ENG, l) for l in group}
        # ---- segmentation model
        text = [s for l in group for p in train[l] for s in p]
        morf = None
        if c.segmentation == "morfessor_unigram":
            morf = MorfessorSegmenter().train(text[:2_000_000], gdir / "morfessor.bin")
            text = [morf.segment_line(t) for t in text]
        write_lines(gdir / "spm_train.txt", text)
        tags = [tag(l) for l in group + [ENG]]
        model_file = train_spm(gdir / "spm_train.txt", gdir / "spm", c.vocab_size, spm_type(c.segmentation), tags)
        seg = Segmenter(model_file, c.segmentation, str(gdir / "morfessor.bin") if morf else None)
        tag_id = {t: seg.sp.piece_to_id(t) for t in tags}

        def make(pairs, src_l, tgt_l, training):
            return [([tag_id[tag(tgt_l)]] + seg.encode(s, training)[:250], seg.encode(t, training)[:250] + [EOS])
                    for s, t in pairs]

        directions = [(ENG, l) for l in group] + [(l, ENG) for l in group]
        if direction_filter:
            directions = [d for d in directions if (d[0] == ENG) == (direction_filter == "en_indic")]
        train_ex, dev = [], {}
        for s_l, t_l in directions:
            pairs = train[t_l if s_l == ENG else s_l]
            pairs = pairs if s_l == ENG else [(b, a) for a, b in pairs]
            train_ex += make(pairs, s_l, t_l, training=False)
            dev_pairs = _dev_pairs(cfg, t_l if s_l == ENG else s_l)
            dev[(s_l, t_l)] = dev_pairs if s_l == ENG else [(b, a) for a, b in dev_pairs]
        # ---- model and optimisation (Eq. 4.22 schedule)
        model = build_model(seg.vocab_size, c).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=c.lr, betas=(0.9, 0.98), eps=1e-9)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / c.warmup, math.sqrt(c.warmup / (s + 1))))
        lossf = torch.nn.CrossEntropyLoss(ignore_index=PAD, label_smoothing=cfg.train.label_smoothing)
        rng, chrf = random.Random(cfg.project.seed), CHRF(word_order=2)
        best, bad, best_path = -1.0, 0, gdir / "best.pt"
        for epoch in range(c.max_epochs):
            model.train()
            ex = train_ex
            if c.segmentation == "unigram_sampling":           # re-sample segmentations every epoch (S3)
                ex = []
                for s_l, t_l in directions:
                    pairs = train[t_l if s_l == ENG else s_l]
                    pairs = pairs if s_l == ENG else [(b, a) for a, b in pairs]
                    ex += make(pairs, s_l, t_l, training=True)
            for b in batches(ex, c.max_tokens_per_batch, True, rng):
                src = pad([ex[i][0] for i in b], device)
                tgt = pad([[BOS] + ex[i][1] for i in b], device)
                logits = model(src, tgt[:, :-1])
                loss = lossf(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
            # ---- early stopping on mean dev chrF++ (greedy = beam 1 for speed)
            model.eval()
            scores = []
            with torch.no_grad():
                for (s_l, t_l), pairs in dev.items():
                    hyps = [seg.decode(beam_search(model, [tag_id[tag(t_l)]] + seg.encode(s), device, beam=1))
                            for s, _ in pairs[:200]]
                    scores.append(chrf.corpus_score(hyps, [[t for _, t in pairs[:200]]]).score)
            dev_score = sum(scores) / len(scores)
            log.info("%s epoch %d loss %.3f dev chrF++ %.2f", gdir.name, epoch, loss.item(), dev_score)
            if dev_score > best:
                best, bad = dev_score, 0
                torch.save(model.state_dict(), best_path)
            else:
                bad += 1
                if bad >= c.patience:
                    break
        model.load_state_dict(torch.load(best_path, map_location=device))
        model.eval()
        # ---- translate every test set with beam 5
        for name in cfg.data.eval_sets:
            for s_l, t_l in directions:
                lang = t_l if s_l == ENG else s_l
                tdir = data / "eval" / name / f"{ENG}-{lang}"
                if not (tdir / f"test.{lang}").exists():
                    continue
                src_lines = [l.rstrip("\n") for l in open(tdir / f"test.{s_l}", encoding="utf-8")]
                with torch.no_grad():
                    hyps = [seg.decode(beam_search(model, [tag_id[tag(t_l)]] + seg.encode(s), device,
                                                   beam=cfg.model.num_beams)) for s in src_lines]
                write_lines(run_dir / "outputs" / name / f"{s_l}-{t_l}.txt", hyps)
        results[gdir.name] = best
    return results


def _dev_pairs(cfg, lang):
    data = Path(cfg.project.data_dir)
    try:
        return read_parallel(data / "eval" / "flores_dev", ENG, lang, "test")
    except FileNotFoundError:
        return read_parallel(data / "clean", ENG, lang, "dev")
