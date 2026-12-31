"""Transcribe the Javanese negation set with two other models: python second_models.py"""
from pathlib import Path
import pandas as pd
import torch
from transformers import AutoProcessor, Wav2Vec2ForCTC, WhisperForConditionalGeneration, WhisperProcessor
from run import load

device = "mps" if torch.backends.mps.is_available() else "cpu"
items = pd.read_csv("results/negation_annotations.csv").path


def mms():
    name = "facebook/mms-1b-all"                      # license CC-BY-NC 4.0
    proc = AutoProcessor.from_pretrained(name)
    model = Wav2Vec2ForCTC.from_pretrained(name)
    proc.tokenizer.set_target_lang("jav")
    model.load_adapter("jav")
    model.to(device).eval()

    def run(x):
        inp = proc(x, sampling_rate=16000, return_tensors="pt").to(device)
        with torch.no_grad():
            ids = model(**inp).logits.argmax(-1)
        return proc.batch_decode(ids)[0]
    return run


def whisper_jv():
    name = "mainbreach1992/whisper-java-SLR41-SLR35"                       # whisper-small fine-tuned on Javanese
    try:
        proc = WhisperProcessor.from_pretrained(name)
    except Exception:
        proc = WhisperProcessor.from_pretrained("openai/whisper-small")
    model = WhisperForConditionalGeneration.from_pretrained(name).to(device).eval()

    def run(x):
        f = proc(x, sampling_rate=16000, return_tensors="pt").input_features.to(device)
        with torch.no_grad():
            try:
                ids = model.generate(f, language="javanese", task="transcribe")
            except ValueError:                        # older generation config
                ids = model.generate(f)
        return proc.batch_decode(ids, skip_special_tokens=True)[0]
    return run


for key, make in (("mms", mms), ("whisper_jv", whisper_jv)):
    out = Path(f"results/model_{key}.csv")
    if out.exists():
        print("skip", out)
        continue
    run, rows = make(), []
    for i, p in enumerate(items, 1):
        rows.append({"path": p, "hyp": run(load(Path("data") / p))})
        print(f"{key} {i}/{len(items)}", end="\r", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("\nsaved", out)
