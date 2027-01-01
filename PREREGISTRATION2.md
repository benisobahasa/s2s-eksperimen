# Second confirmation study (written before transcribing the new data)

Data: FLEURS jv_id train split; sentences with a negator whose text is not in test or dev.
Random sample of 150 (seed 0), or all if fewer. Clean audio.
Target: Whisper large-v3-turbo. Second model: mainbreach1992/whisper-java-SLR41-SLR35.

Primary hypothesis (same measure as before): negator mismatch between the two models detects
broken turbo negation better than turbo's mean log-probability.
Test: difference in AUROC, 95% bootstrap CI over sentences (4000 resamples, seed 0).
Supported only if the whole interval is above 0.

Exploratory (no confirmatory claim): the same comparison for numbers and for time/aspect
markers (wis, uwis, sampun, durung, dereng, lagi, arep, bakal, isih, tau).
Speech level is not studied.

Labels: majority of three annotators, each rating all sentences, blind to model scores and to
the second model. The sample is not extended or cut after seeing labels.
This study is not pooled with the earlier one for the primary test.
