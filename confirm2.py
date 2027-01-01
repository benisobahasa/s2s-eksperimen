"""Second confirmation study (PREREGISTRATION2.md).
python confirm2.py prepare | second | form | analyze
Label files go in labels2/1, labels2/2, labels2/3 (one folder per annotator, any file names)."""
import base64, json, re, sys, tarfile
from collections import Counter
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from claims import claims

MODEL = "mainbreach1992/whisper-java-SLR41-SLR35"
MANIFEST, FEATURES, SECOND = "data/manifest_c2.csv", "out-c2/features.csv", "results/c2_second.csv"
N, PART = 150, 50
SETS = {"neg": {"ora", "dudu", "ojo", "aja", "durung", "boten", "mboten"},
        "asp": {"wis", "uwis", "sampun", "durung", "dereng", "lagi", "arep", "bakal", "isih", "tau"}}
BIN = ["preserved", "broken"]


def items(dim, text):
    if dim == "num":
        return Counter(v for k, v in claims(str(text)) if k == "NUM")
    return Counter(w for w in re.findall(r"[^\W\d_]+", str(text).lower()) if w in SETS[dim])


def prepare():
    from huggingface_hub import hf_hub_download
    get = lambda f: hf_hub_download("google/fleurs", f"data/jv_id/{f}", repo_type="dataset")
    seen = set()
    for split in ("test", "dev"):
        for line in Path(get(f"{split}.tsv")).read_text(encoding="utf-8").splitlines():
            c = line.split("\t")
            if len(c) > 2:
                seen.add(c[2].strip())
    rows = []
    for line in Path(get("train.tsv")).read_text(encoding="utf-8").splitlines():
        c = line.split("\t")
        if len(c) > 2 and items("neg", c[2]) and c[2].strip() not in seen:
            rows.append({"id": c[0], "name": c[1], "text": c[2], "lang": "jw"})
    d = pd.DataFrame(rows).drop_duplicates("id").drop_duplicates("text")
    d = d.sample(min(N, len(d)), random_state=0).reset_index(drop=True)
    want, dest, found = set(d["name"]), Path("data/c2"), {}
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(get("audio/train.tar.gz")) as t:
        for m in t:
            name = Path(m.name).name
            if name in want and m.isfile():
                (dest / name).write_bytes(t.extractfile(m).read())
                found[name] = f"c2/{name}"
    d["path"] = d["name"].map(found)
    d = d.dropna(subset=["path"])
    d[["id", "path", "text", "lang"]].to_csv(MANIFEST, index=False)
    print(len(d), "sentences selected")


def second():
    import torch
    from transformers import WhisperForConditionalGeneration, WhisperProcessor
    from run import load
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    try:
        proc = WhisperProcessor.from_pretrained(MODEL)
    except Exception:
        proc = WhisperProcessor.from_pretrained("openai/whisper-small")
    model = WhisperForConditionalGeneration.from_pretrained(MODEL).to(device).eval()
    rows, paths = [], pd.read_csv(MANIFEST).path
    for i, p in enumerate(paths, 1):
        f = proc(load(Path("data") / p), sampling_rate=16000, return_tensors="pt").input_features.to(device)
        with torch.no_grad():
            try:
                ids = model.generate(f, language="javanese", task="transcribe")
            except ValueError:
                ids = model.generate(f)
        rows.append({"path": p, "hyp": proc.batch_decode(ids, skip_special_tokens=True)[0]})
        print(f"{i}/{len(paths)}", end="\r", flush=True)
    Path("results").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(SECOND, index=False)
    print("\nsaved", SECOND)


PAGE = """<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Penilaian bagian __P__</title>
<style>body{font:17px/1.5 system-ui;max-width:700px;margin:auto;padding:16px}
div.i{border-top:1px solid #999;padding:16px 0}label{display:inline-block;margin:4px 14px 0 0}
audio{width:100%}button{font:inherit;padding:8px 16px}</style>
<h2>Bagian __P__</h2>
<p>Kalau hanya membaca ASR, apakah makna di REF masih tersampaikan? Nilai hanya hal yang ditanyakan.
<br><b>Selamat</b>: sama, beda ejaan, atau semakna. <b>Rusak</b>: hilang atau berubah makna.
<b>Bukan</b>: kata itu di sini tidak bermakna negasi / angka / waktu.</p>
<div id="list"></div><p id="count"></p><button id="dl">Unduh hasil (CSV)</button>
<script>
const D=__DATA__,KEY="c2-part-__P__",Q={neg:"Negasi",num:"Angka",asp:"Penanda waktu"};let S={};
try{S=JSON.parse(localStorage.getItem(KEY))||{}}catch(e){}
const esc=s=>s.replace(/&/g,"&amp;").replace(/</g,"&lt;");
const total=D.reduce((a,x)=>a+x.q.length,0);
const count=()=>document.getElementById("count").textContent="Terisi "+Object.keys(S).length+" / "+total;
D.forEach((x,n)=>{const e=document.createElement("div");e.className="i";
e.innerHTML="<b>"+(n+1)+".</b> REF: "+esc(x.ref)+"<br>ASR: "+esc(x.hyp)+
'<audio controls preload="none" src="data:audio/wav;base64,'+x.audio+'"></audio>'+
x.q.map(d=>"<div><b>"+Q[d]+":</b> "+[["preserved","Selamat"],["broken","Rusak"],["none","Bukan"]].map(([v,t])=>
'<label><input type="radio" name="'+d+n+'" data-k="'+x.path+'|'+d+'" value="'+v+'"'+
(S[x.path+"|"+d]==v?" checked":"")+"> "+t+"</label>").join("")+"</div>").join("");
e.addEventListener("change",ev=>{const k=ev.target.dataset.k;if(k){S[k]=ev.target.value;
try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){}count()}});
document.getElementById("list").appendChild(e)});count();
document.getElementById("dl").onclick=()=>{
if(Object.keys(S).length<total&&!document.getElementById("dl").dataset.ok){
document.getElementById("count").textContent="Belum lengkap: "+Object.keys(S).length+" / "+total+". Klik sekali lagi untuk tetap mengunduh.";
document.getElementById("dl").dataset.ok=1;return}
const a=document.createElement("a");
a.href=URL.createObjectURL(new Blob(["path,neg,num,asp\\n"+D.map(x=>[x.path,...["neg","num","asp"].map(d=>S[x.path+"|"+d]||"")].join(",")).join("\\n")],{type:"text/csv"}));
a.download="labels_part__P__.csv";a.click()};
</script>"""


def form():
    d = pd.read_csv(FEATURES)
    for p, start in enumerate(range(0, len(d), PART), 1):
        data = [{"path": r.path, "ref": r.ref, "hyp": str(r.hyp),
                 "q": [k for k in ("neg", "num", "asp") if items(k, r.ref)],
                 "audio": base64.b64encode((Path("data") / r.path).read_bytes()).decode()}
                for r in d.iloc[start:start + PART].itertuples()]
        html = PAGE.replace("__P__", str(p)).replace("__DATA__", json.dumps(data).replace("</", "<\\/"))
        Path(f"c2_form_{p}.html").write_text(html, encoding="utf-8")
        print(f"c2_form_{p}.html: {len(data)} sentences")
    for a in (1, 2, 3):
        Path(f"labels2/{a}").mkdir(parents=True, exist_ok=True)


def analyze(features=FEATURES, second_csv=SECOND, folder="labels2"):
    from sklearn.metrics import cohen_kappa_score, roc_auc_score
    d = pd.read_csv(features)[["path", "ref", "hyp", "mod_logprob"]]
    d = d.merge(pd.read_csv(second_csv).rename(columns={"hyp": "other"}), on="path")
    raters = []
    for a in (1, 2, 3):
        files = sorted(Path(folder, str(a)).glob("*.csv*"))
        if not files:
            raise SystemExit(f"No label files in {folder}/{a}")
        r = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates("path", keep="last").set_index("path")
        missing = d.path[~d.path.isin(r.index)]
        if len(missing):
            raise SystemExit(f"Annotator {a} is missing {len(missing)} sentences (a part not added?).")
        raters.append(r.reindex(d.path))
    out = []
    for dim, title in (("neg", "NEGATION (primary)"), ("num", "numbers (exploratory)"), ("asp", "time markers (exploratory)")):
        votes = [r[dim].fillna("").to_numpy() for r in raters]
        lab = np.array([next((v for v in BIN if [x[i] for x in votes].count(v) >= 2), "") for i in range(len(d))])
        d[f"label_{dim}"] = lab
        keep = lab != ""
        y = (lab[keep] == "broken").astype(int)
        out.append(f"\n{title}: n={len(y)}, broken={y.sum()}")
        for i, j in combinations(range(3), 2):
            ok = np.isin(votes[i], BIN) & np.isin(votes[j], BIN)
            if ok.sum() and len(set(votes[i][ok]) | set(votes[j][ok])) > 1:
                out.append(f"  kappa {i+1}-{j+1}: {cohen_kappa_score(votes[i][ok], votes[j][ok]):.2f}")
        if min(y.sum(), len(y) - y.sum()) < 5:
            out.append("  too few sentences in one class to compare detectors")
            continue
        e = d[keep]
        base = -e.mod_logprob.to_numpy()
        mis = np.array([float(items(dim, a) != items(dim, b)) for a, b in zip(e.hyp, e.other)])
        rng = np.random.default_rng(0)
        diff = []
        for _ in range(4000):
            i = rng.integers(0, len(y), len(y))
            if 0 < y[i].sum() < len(y):
                diff.append(roc_auc_score(y[i], mis[i]) - roc_auc_score(y[i], base[i]))
        lo, hi = np.percentile(diff, [2.5, 97.5])
        out += [f"  AUROC confidence {roc_auc_score(y, base):.3f}",
                f"  AUROC mismatch {roc_auc_score(y, mis):.3f}",
                f"  difference CI95 [{lo:+.3f}, {hi:+.3f}]"]
        if dim == "neg":
            out.append(f"  Primary hypothesis: {'SUPPORTED' if lo > 0 else 'NOT SUPPORTED'}")
    d.drop(columns=["ref"]).to_csv("results/c2_labelled.csv", index=False)
    text = "\n".join(out).strip() + "\n"
    Path("results/c2_result.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    {"prepare": prepare, "second": second, "form": form, "analyze": analyze}[sys.argv[1]]()
