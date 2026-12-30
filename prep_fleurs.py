"""Download FLEURS (CC-BY-4.0) Indonesian + Javanese and build data/manifest.csv."""
import argparse, tarfile
from pathlib import Path
import pandas as pd
from huggingface_hub import hf_hub_download

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test", choices=["dev", "test"])
split = ap.parse_args().split
root = Path("data"); root.mkdir(exist_ok=True)
rows = []
for folder, lang in (("id_id", "id"), ("jv_id", "jw")):   # Whisper uses the code "jw"
    get = lambda f: hf_hub_download("google/fleurs", f"data/{folder}/{f}", repo_type="dataset")
    tsv, tar = get(f"{split}.tsv"), get(f"audio/{split}.tar.gz")
    dest = root / folder
    with tarfile.open(tar) as t:
        t.extractall(dest, filter="data")
    files = {p.name: p for p in dest.rglob("*.wav")}
    for line in Path(tsv).read_text(encoding="utf-8").splitlines():
        c = line.split("\t")
        if len(c) > 2 and c[1] in files:
            rows.append({"id": c[0], "path": str(files[c[1]].relative_to(root)),
                         "text": c[2], "lang": lang})
pd.DataFrame(rows).to_csv(root / "manifest.csv", index=False)
print(len(rows), "recordings -> data/manifest.csv")
