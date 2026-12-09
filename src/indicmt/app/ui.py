"""Web interface (Gradio) for demonstrating the system in the viva.

Run:  python -m indicmt ui                       # original IndicTrans2 models
      python -m indicmt ui --en-indic runs/C6/en_indic/stage1/best --indic-en runs/C6/indic_en/stage1/best
"""
from __future__ import annotations

from ..langs import ENG, LANGS

CHOICES = {f"{LANGS[c][0]} ({LANGS[c][2]})": c for c in LANGS if c != "mni_Beng"}
EXAMPLES = [["The hospital is open from nine in the morning.", "English (Latin)", "Bodo (Devanagari)"],
            ["Please submit the form before Friday.", "English (Latin)", "Santali (Ol Chiki)"],
            ["Farmers can apply online for the scheme.", "English (Latin)", "Assamese (Bengali-Assamese)"]]


def build(translator):
    import gradio as gr

    def run(text, src_name, tgt_name, beams):
        src, tgt = CHOICES[src_name], CHOICES[tgt_name]
        if src == tgt:
            return "Choose two different languages."
        lines = [l.strip() for l in (text or "").split("\n") if l.strip()]
        if not lines:
            return ""
        return "\n".join(translator.translate(lines, src, tgt, num_beams=int(beams)))

    with gr.Blocks(title="Low-Resource Indic NMT") as demo:
        gr.Markdown("## Low-Resource Neural Machine Translation for Indian Languages\n"
                    "M.Tech. dissertation demo · one sentence per line · Indic↔Indic is pivoted through English")
        with gr.Row():
            src = gr.Dropdown(list(CHOICES), value="English (Latin)", label="From")
            tgt = gr.Dropdown(list(CHOICES), value="Hindi (Devanagari)", label="To")
            beams = gr.Slider(1, 8, value=5, step=1, label="Beam size")
        with gr.Row():
            inp = gr.Textbox(lines=8, label="Input")
            out = gr.Textbox(lines=8, label="Translation")
        gr.Button("Translate", variant="primary").click(run, [inp, src, tgt, beams], out)
        gr.Examples(EXAMPLES, [inp, src, tgt])
    return demo


def launch(en_indic: str, indic_en: str, share: bool = False, port: int = 7860):
    from ..models.translator import Translator
    build(Translator(en_indic, indic_en)).launch(share=share, server_port=port)
