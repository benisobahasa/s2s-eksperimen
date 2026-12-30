"""Step 1: degrade audio -> ASR -> claims -> features.csv
python run.py --manifest data/manifest.csv --model small --out out"""
import argparse, hashlib, json, os, platform, zlib
from pathlib import Path
import numpy as np, pandas as pd, soundfile as sf
from scipy.signal import resample_poly
from audio import SR, CONDITIONS, degrade, signal_features
from claims import claims


def load(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    return x if sr == SR else resample_poly(x, SR, sr).astype(np.float32)


class Whisper:
    def __init__(self, name):
        from faster_whisper import WhisperModel
        self.m = WhisperModel(name, device="cpu", compute_type="int8")

    def __call__(self, x, lang, ref):
        segs, _ = self.m.transcribe(x, language=lang, beam_size=5,
                                    word_timestamps=True, condition_on_previous_text=False)
        segs = list(segs)
        words = [w for s in segs for w in (s.words or [])]
        probs = [w.probability for w in words] or [0.0]
        cp = [w.probability for w in words if claims(w.word)] or probs
        text = " ".join(s.text.strip() for s in segs)
        return text, {
            "mod_logprob": float(np.mean([s.avg_logprob for s in segs])) if segs else -10.0,
            "mod_nospeech": float(np.mean([s.no_speech_prob for s in segs])) if segs else 1.0,
            "mod_compress": float(np.mean([s.compression_ratio for s in segs])) if segs else 0.0,
            "mod_minword": float(min(probs)),
            "mod_claimprob": float(np.mean(cp)),
        }


class Mock:
    """Pipeline check ONLY. The numbers have no scientific meaning."""
    def __call__(self, x, lang, ref):
        r = np.random.default_rng(zlib.crc32(x.tobytes()))
        snr = signal_features(x)["sig_snr"]
        bad = r.random() < 1 / (1 + np.exp((snr - 15) / 6))
        conf = float(np.clip(r.normal(0.6 if bad else 0.75, 0.15), 0, 1))
        return ("tidak ada" if bad else ref), {
            "mod_logprob": float(np.log(conf + 1e-3)), "mod_nospeech": 1 - conf,
            "mod_compress": 1.5, "mod_minword": conf * 0.8, "mod_claimprob": conf}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--model", default="small")
    ap.add_argument("--out", default="out")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    man = pd.read_csv(a.manifest, dtype={"id": str})
    man = man[man.text.map(lambda t: bool(claims(str(t))))]   # keep only utterances with claims
    if a.limit:
        man = man.sample(min(a.limit, len(man)), random_state=0)
    if man.empty:
        raise SystemExit("No utterance contains a number or negation.")
    asr = Mock() if a.mock else Whisper(a.model)
    root, out = Path(a.manifest).parent, Path(a.out)
    out.mkdir(exist_ok=True)
    rows = []
    for i, r in enumerate(man.itertuples(), 1):
        path = root / r.path
        x = load(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        for cond in os.getenv("CONDS", ",".join(CONDITIONS)).split(","):
            y = degrade(x, cond, zlib.crc32(f"{r.path}|{cond}".encode()))
            hyp, mod = asr(y, r.lang, r.text)
            rows.append({"id": r.id, "path": r.path, "lang": r.lang, "cond": cond,
                         "sha256": digest, "ref": r.text, "hyp": hyp,
                         "wrong": int(claims(hyp) != claims(r.text)),
                         **mod, **signal_features(y)})
        print(f"{i}/{len(man)}", end="\r", flush=True)
        if i % 10 == 0 or i == len(man):
            pd.DataFrame(rows).to_csv(out / "features.csv", index=False)
    meta = {"model": "mock" if a.mock else a.model, "python": platform.python_version(),
            "machine": platform.machine(), "numpy": np.__version__,
            "manifest_sha256": hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest()}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nDone: {len(rows)} rows -> {out/'features.csv'}")


if __name__ == "__main__":
    main()
