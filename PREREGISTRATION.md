# Confirmation study (written before transcribing the new data)

Data: FLEURS jv_id dev split, sentences containing a negator, clean audio.
Target model: Whisper large-v3-turbo. Second model: mainbreach1992/whisper-java-SLR41-SLR35.

Primary hypothesis: negator mismatch between the two models detects broken turbo
negation better than turbo's mean log-probability.

Test: difference in AUROC, 95% bootstrap CI (4000 resamples, seed 0).
Supported only if the whole interval is above 0.

Labels: majority of three annotators, following ANNOTATION_GUIDE.md, blind to model
scores and to the second model's output.

All other signals are exploratory. The result is reported whether or not it is positive.
