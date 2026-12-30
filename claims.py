"""Deterministic claim extraction: numbers and negations (Indonesian and Javanese).
A claim error means the claims in the ASR output differ from those in the reference."""
import re

UNITS = {
    "nol": 0, "satu": 1, "dua": 2, "tiga": 3, "empat": 4, "lima": 5, "enam": 6,
    "tujuh": 7, "delapan": 8, "sembilan": 9,
    "siji": 1, "setunggal": 1, "loro": 2, "kalih": 2, "telu": 3, "tiga": 3, "papat": 4,
    "sekawan": 4, "gangsal": 5, "enem": 6, "pitu": 7, "wolu": 8, "sanga": 9, "songo": 9,
    "rong": 2, "telung": 3, "patang": 4, "limang": 5, "nem": 6, "pitung": 7,
    "wolung": 8, "sangang": 9,
}
FIXED = {
    "sepuluh": 10, "sedasa": 10, "sebelas": 11, "sewelas": 11, "rolas": 12, "telulas": 13,
    "patbelas": 14, "limalas": 15, "nembelas": 16, "pitulas": 17, "wolulas": 18,
    "songolas": 19, "sangalas": 19, "selikur": 21, "selawe": 25, "seket": 50, "sewidak": 60,
    "seratus": 100, "satus": 100, "seribu": 1000, "sewu": 1000, "sejuta": 1_000_000,
}
SCALES = {"puluh": 10, "ratus": 100, "atus": 100, "ribu": 1000, "ewu": 1000,
          "juta": 1_000_000, "yuta": 1_000_000, "miliar": 1_000_000_000}
NEGATIONS = {"tidak", "tak", "bukan", "jangan", "belum", "tanpa",
             "ora", "dudu", "ojo", "aja", "durung", "boten", "mboten"}
TOKEN = re.compile(r"\d+(?:[.,]\d+)*|[^\W\d_]+")


def _digit(tok):
    if re.fullmatch(r"\d{1,3}([.,]\d{3})+", tok):   # 1.000 / 1,000
        return float(re.sub(r"[.,]", "", tok))
    try:
        return float(tok.replace(",", "."))
    except ValueError:
        return float(re.sub(r"[.,]", "", tok))


def claims(text):
    out, total, cur, active = [], 0.0, 0.0, False

    def flush():
        nonlocal total, cur, active
        if active:
            out.append(("NUM", total + cur))
        total, cur, active = 0.0, 0.0, False

    for t in TOKEN.findall(text.lower()):
        if t[0].isdigit():
            flush(); cur, active = _digit(t), True
        elif t in UNITS:
            if active and cur % 10 != 0:
                flush()
            cur += UNITS[t]; active = True
        elif t in FIXED:
            v = FIXED[t]
            if v >= 1000:
                total += v
            else:
                cur += v
            active = True
        elif t in ("belas", "welas") and active:
            cur += 10
        elif t in SCALES and active:
            s = SCALES[t]
            if s >= 1000:
                total += (cur or 1) * s; cur = 0.0
            else:
                unit = cur % 10 or 1
                cur = cur - (cur % 10) + unit * s
        else:
            flush()
            if t in NEGATIONS:
                out.append(("NEG", t))
    flush()
    return out
