# Human rating of the Javanese model (written before any rating of its output)

Data: the same 150 sentences as PREREGISTRATION2.md; output of
mainbreach1992/whisper-java-SLR41-SLR35. Negation only.
Labels: majority of three annotators, ANNOTATION_GUIDE.md, turbo output not shown.

Question: does the Javanese model break negation less often than Whisper large-v3-turbo?
Test: paired difference in broken rate (turbo minus Javanese) over sentences labelled for both,
95% bootstrap CI (4000 resamples, seed 0). "Less often" only if the whole interval is above 0.

Limitation stated in advance: annotators have already heard these sentences.
