# s2s-eksperimen

A small test of one S2S-IR idea: does evidence about signal quality improve the decision to
**abstain** on claims extracted from speech, compared with model confidence alone?

**Status:** early experiment. Signal features have not been shown to help. A separate finding: Javanese negation is often broken.

## Results
Data: FLEURS test split. A claim is a number or a negation word.
Gates: A = raw `avg_logprob`, B = model features, C = model + signal features. AURC: lower is better.

### Run 1: pilot, 29 Dec 2026 (invalid, kept for the record)
Whisper `small`, mixed Indonesian and Javanese, 20 recordings, 8 conditions.
Error rate without abstention: 73.8%.

| Unseen conditions | AURC | risk@50% | risk@70% | risk@90% |
|---|---|---|---|---|
| A | 0.8728 | 0.950 | 0.714 | 0.708 |
| B | 0.4116 | 0.487 | 0.625 | 0.708 |
| C | 0.5732 | 0.525 | 0.643 | 0.722 |

CI95 of AURC C-B: [0.0830, 0.2039].

**Do not draw conclusions from this run.** Temperature was fixed at 0, which disabled Whisper's
fallback against repetition loops, and `small` failed on Javanese even on clean audio.

### Run 2: model check on clean audio, 30 Dec 2026
20 recordings, temperature fallback restored.

| Claim error rate | `small` | `large-v3-turbo` |
|---|---|---|
| Indonesian | 0% | 0% |
| Javanese | 100% | 100% |

`small` often produced other languages for Javanese. `turbo` output was recognisably Javanese,
but negations such as *ora* were lost or turned into other words (e.g. *orang*). Part of the
100% comes from the incomplete Javanese number parser, so it is not a measured ASR error rate.

### Run 3: main Indonesian run, 30 Dec 2026
`large-v3-turbo`, 100 recordings, 80 unique sentences, 800 rows.
Error rate without abstention: 12.5%.

| Gate | AURC seen | risk@50 / 70 / 90% | AURC unseen | risk@50 / 70 / 90% |
|---|---|---|---|---|
| A | 0.0323 | 0.025 / 0.037 / 0.065 | 0.0323 | 0.025 / 0.037 / 0.065 |
| B | 0.0363 | 0.025 / 0.021 / 0.071 | 0.0358 | 0.025 / 0.025 / 0.071 |
| C | 0.0281 | 0.025 / 0.032 / 0.068 | 0.0529 | 0.033 / 0.039 / 0.076 |

CI95 of AURC C-B: seen [-0.0293, 0.0028], unseen [-0.0169, 0.0410].

| Condition | clean | codec | noise15 | reverb04 | reverb09 | clip | noise5 | noise0 |
|---|---|---|---|---|---|---|---|---|
| Error | 2% | 2% | 4% | 5% | 5% | 7% | 24% | 51% |

**Conclusion: a benefit from signal features is not demonstrated.** Whisper's own confidence
already ranks errors well in this setup.

### Run 4: Javanese negation on clean audio, 30 Dec 2026
`large-v3-turbo`, 74 FLEURS sentences containing a negation word, no audio degradation.
One annotator (a native Javanese speaker, the author) labeled whether the negation survived in the
ASR output, without seeing confidence scores.

| Label | Sentences |
|---|---|
| Negation preserved | 36 |
| Negation broken | 28 |
| Unlabeled | 10 |

**Negation was broken in 28 of 64 labeled sentences (44%, CI95 about 32-56%).**

| Confidence signal | AUROC for broken negation | CI95 |
|---|---|---|
| Mean log-probability | 0.76 | 0.62-0.88 |
| Lowest word probability | 0.61 | 0.46-0.75 |
| Probability of number/negation words in the output | 0.54 | 0.40-0.69 |

Keeping only the most confident half still leaves 7 of 32 (22%) broken. Confidence helps,
but it is not a reliable safeguard here.

**Caveats**
- Single annotator, no inter-annotator agreement, no fixed written guideline yet.
- A first labeling pass judged whole sentences rather than negation; it was discarded and redone.
- The 10 unlabeled sentences were considered neutral by the annotator, although their references
  contain a negation word. Counting them, the rate lies between 38% and 51%.
- One ASR model, one dataset.

Reproduce: `python analyze_negation.py`

## Next steps
A second annotator, a written annotation guideline, and at least one more ASR model.

## Setup
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python test_claims.py
    python prep_fleurs.py --split test

## Reproduce the Indonesian run
    python -c "import pandas as pd; d=pd.read_csv('data/manifest.csv',dtype={'id':str}); d[d.lang=='id'].to_csv('data/manifest_id.csv',index=False)"
    python run.py --manifest data/manifest_id.csv --model large-v3-turbo --limit 100 --out out-id
    python evaluate.py out-id/features.csv

## Javanese negation study
    python negation_sheet.py manifest
    CONDS=clean python run.py --manifest data/manifest_jw_neg.csv --model large-v3-turbo --limit 100 --out out-jw
    python negation_sheet.py sheet

`CONDS` limits the audio conditions. `--mock` only checks the pipeline.

## Limitations
- One model and one language for the main result; noise, reverb and codec are simulated.
- Claims cover numbers and negations only; the Javanese number parser is incomplete.

## Data and license
Audio is not included. Transcripts in `results/` come from
[FLEURS](https://huggingface.co/datasets/google/fleurs) (Google, CC-BY-4.0). Code: MIT.
