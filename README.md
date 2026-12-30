# s2s-eksperimen

Uji kecil untuk ide S2S-IR: apakah bukti kualitas sinyal membuat keputusan **abstain**
pada klaim hasil ASR lebih baik daripada confidence model saja?

Status: eksperimen awal. Hipotesis belum terbukti, lihat [RESULTS.md](RESULTS.md).

## Menjalankan
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python test_claims.py
    python prep_fleurs.py --split test
    python -c "import pandas as pd; d=pd.read_csv('data/manifest.csv',dtype={'id':str}); d[d.lang=='id'].to_csv('data/manifest_id.csv',index=False)"
    python run.py --manifest data/manifest_id.csv --model large-v3-turbo --limit 100 --out out-id
    python evaluate.py out-id/features.csv

Variabel `CONDS=clean` membatasi kondisi audio. `--mock` hanya untuk mengecek alur.

## Isi
- `run.py`: rusak audio, ASR, ekstrak klaim, simpan fitur
- `evaluate.py`: gate A/B/C, AURC, bootstrap per kalimat
- `audio.py`: degradasi dan fitur sinyal
- `claims.py`: ekstraksi angka dan negasi (Indonesia, Jawa)
- `prep_fleurs.py`: unduh FLEURS

## Batasan
- Satu model dan satu bahasa untuk hasil utama; noise, reverb, codec disimulasikan.
- Klaim hanya angka dan negasi; parser Jawa belum lengkap.

## Data dan lisensi
Audio tidak disertakan. Transkrip di `results/` berasal dari
[FLEURS](https://huggingface.co/datasets/google/fleurs) (Google, CC-BY-4.0).
Kode: MIT.
