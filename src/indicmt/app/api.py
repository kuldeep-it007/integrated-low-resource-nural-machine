"""REST API for the translation system (application layer, Figure 6.1).

Run:  MODEL_EN_INDIC=runs/C6/en_indic/stage1/best MODEL_INDIC_EN=runs/C6/indic_en/stage1/best \
      uvicorn indicmt.app.api:app --host 0.0.0.0 --port 8000
Defaults to the original IndicTrans2 distilled models when no env vars are set.
"""
from __future__ import annotations

import os
import time
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ..langs import ENG, LANGS

SUPPORTED = [c for c in LANGS if c != "mni_Beng"]
app = FastAPI(title="Low-Resource Indic NMT", version="0.1.0",
              description="English ↔ Hindi, Tamil, Assamese, Manipuri, Bodo, Santali (IndicTrans2-based framework)")


class TranslateIn(BaseModel):
    text: list[str] = Field(..., min_length=1, max_length=64, description="sentences to translate")
    src: str = Field(ENG, examples=["eng_Latn"])
    tgt: str = Field(..., examples=["brx_Deva"])
    num_beams: int = Field(5, ge=1, le=8)


class TranslateOut(BaseModel):
    translations: list[str]
    src: str
    tgt: str
    model: str
    seconds: float


@lru_cache(maxsize=1)
def translator():
    from ..models.translator import Translator
    return Translator(os.getenv("MODEL_EN_INDIC", "ai4bharat/indictrans2-en-indic-dist-200M"),
                      os.getenv("MODEL_INDIC_EN", "ai4bharat/indictrans2-indic-en-dist-200M"))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/languages")
def languages():
    return [{"code": c, "name": LANGS[c][0], "family": LANGS[c][1], "script": LANGS[c][2]} for c in SUPPORTED]


@app.post("/translate", response_model=TranslateOut)
def translate(req: TranslateIn):
    for code in (req.src, req.tgt):
        if code not in SUPPORTED:
            raise HTTPException(422, f"unsupported language {code}; see /languages")
    if req.src == req.tgt:
        raise HTTPException(422, "source and target languages are the same")
    if any(len(t) > 2000 for t in req.text):
        raise HTTPException(413, "each sentence must be at most 2,000 characters")
    t0 = time.time()
    tr = translator()
    out = tr.translate(req.text, req.src, req.tgt, num_beams=req.num_beams)
    which = "en_indic" if req.src == ENG else "indic_en"
    return TranslateOut(translations=out, src=req.src, tgt=req.tgt, model=str(tr.paths[which]),
                        seconds=round(time.time() - t0, 3))
