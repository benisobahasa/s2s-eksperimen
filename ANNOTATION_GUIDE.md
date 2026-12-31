# Negation annotation guide

Question: **reading only the ASR output, is every negation in the reference still conveyed?**
Negators: *ora, dudu, ojo/aja (when it means "don't"), durung, boten/mboten*.

| Label | When | Example (reference -> ASR) |
|---|---|---|
| preserved | same negator | ora -> ora |
| preserved | recognisable spelling variant or merged word | ora -> orah, urah; ora suwe -> oraswe |
| preserved | another negator with the same meaning | ora -> tidak |
| broken | the negator is missing | lan aja wedi -> sewati |
| broken | it became a word with another meaning | ora -> orang; dudu -> duduk |
| no_negation | the reference has no negating meaning at that place | aja meaning "just" |

- Ignore all other errors in the sentence.
- Several negators in one sentence: label `broken` if any one is broken.
- Do not look at model scores or at another annotator's labels.
- Listen to the audio when unsure; judge against what the speaker actually says.
