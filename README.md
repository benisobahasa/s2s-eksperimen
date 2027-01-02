# s2s-eksperimen

A small test of one S2S-IR idea: does evidence about signal quality improve the decision to
**abstain** on claims extracted from speech, compared with model confidence alone?

**Status:** early experiment. Signal features have not been shown to help. A separate finding: Whisper `large-v3-turbo` often breaks Javanese negation; two other models drop negators far less often.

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

### Run 4: Javanese negation with Whisper large-v3-turbo, clean audio, 30 Dec 2026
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

### Run 5: three annotators and two more models, 31 Dec 2026
Two additional annotators (A, B) labeled the same 74 sentences with a form that hid the
first labels and all scores. Agreement on preserved/broken:

| Pair | n | Agreement | Cohen's kappa |
|---|---|---|---|
| author vs A | 62 | 89% | 0.77 |
| author vs B | 64 | 89% | 0.78 |
| A vs B | 69 | 97% | 0.94 |

**Majority label: turbo negation broken in 35 of 71 sentences (49%).**
Confidence AUROC 0.72; in the most confident half, 11 of 35 are still broken.

Model comparison (MMS-1b Javanese adapter, and `mainbreach1992/whisper-java-SLR41-SLR35`)
and disagreement detectors, scored against the majority labels:

```
Exact negator recall against the reference (automatic proxy, not human labels)
  turbo       40/84 = 47.6%
  mms         81/84 = 96.4%
  whisper_jv  76/84 = 90.5%

AUROC for broken turbo negation, n=71; difference is against confidence
  confidence (baseline)                0.725  diff CI95 [+0.000, +0.000]
  disagreement mms                     0.766  diff CI95 [-0.089, +0.165]
  negator mismatch mms                 0.888  diff CI95 [+0.014, +0.317]
  confidence + disagreement mms        0.775  diff CI95 [-0.025, +0.120]
  disagreement whisper_jv              0.827  diff CI95 [-0.024, +0.230]
  negator mismatch whisper_jv          0.873  diff CI95 [+0.018, +0.285]
  confidence + disagreement whisper_jv 0.817  diff CI95 [+0.018, +0.171]
```

**How to read this**
- Negator recall is exact string matching, not human judgement of the other models.
- The severe negator loss is specific to `large-v3-turbo` among the three models tested.
- Six detector signals were compared without correction. The planned primary signal is
  plain `disagreement`; a single marginal interval above zero is not evidence on its own.
- The annotation guide was written after the author's first labels.
- MMS training may include FLEURS training data, which could favour it here.

Reproduce: `python second_models.py && python report.py`

### Run 6
Confirmation study (preregistered in PREREGISTRATION.md), 1 Jan 2027.
36 new sentences (FLEURS jv_id dev), three annotators, pairwise kappa 0.89-0.94.

- Turbo negation broken: 20/36 (56%).
- AUROC: confidence 0.653, negator mismatch 0.838.
- Difference CI95 [-0.071, +0.444].
- **Primary hypothesis: NOT SUPPORTED.** Same direction as before, but not established.

### Run 7
Second preregistered confirmation (PREREGISTRATION2.md), 1 Jan 2027.
150 sentences (FLEURS jv_id train), three annotators, pairwise kappa 0.82-0.89.

- Turbo negation broken: 62/150 (41%).
- AUROC: confidence 0.555, negator mismatch 0.834; difference CI95 [+0.169, +0.389].
- **Primary hypothesis: SUPPORTED.**
- Exploratory, not established: numbers (n=30) and time markers (n=46).

Full report: [PDF](docs/javanese-negation-report.pdf)

## Next steps
Human labels for the other two models, more sentences, and recordings in the Pantura Rembang dialect.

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

## Report
[Negation Failures in Javanese Speech Recognition (PDF)](docs/javanese-negation-report.pdf)
