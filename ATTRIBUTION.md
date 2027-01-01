# Credits

## Training data

This model was trained from scratch on the recordings below. We thank their creators and the voice artists. All three corpora
are released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0,
https://creativecommons.org/licenses/by/4.0/legalcode.en).

| Corpus | Used for | Source |
|---|---|---|
| SYSPIN TTS corpus, Hindi, female speaker (Spk001) | all Hindi training audio and text | https://spiredatasets.ee.iisc.ac.in/ (in the corpus readme: https://spiredatasets.iisc.ac.in/syspinCorpus) |
| SPICOR TTS corpus, Indian English, female speaker (Spk001) | all English training audio and text | https://spiredatasets.ee.iisc.ac.in/ (in the corpus readme: https://spiredatasets.iisc.ac.in/spicortts10) |
| Svarah, Indian-accented English speech, many speakers (AI4Bharat) | used in training the decoder only | https://huggingface.co/datasets/ai4bharat/Svarah |

SYSPIN and SPICOR: created by the SPIRE Lab, Indian Institute of Science (IISc), Bengaluru. Copyright: Indian Institute of
Science, Bengaluru. Svarah: created by AI4Bharat.

Changes made to the recordings before training: resampled to 16 kHz, silence at the start and end trimmed, loudness set to a
common level, and used to train a neural network. The texts were cleaned (Unicode form, quotes, spaces). No recording is
contained in this package. The licensors offer their material as-is, without warranties (see the disclaimer of warranties in the
CC BY 4.0 licence).

Citations, as given by the corpus authors:

```
@misc{SYSPIN_S1.0 Corpus,
  Title = {SYSPIN_S1.0 Corpus - A TTS Corpus of 900+ hours in nine Indian Languages},
  Authors = {Abhayjeet Et al.}, Year = {2025} }

@misc{SPICOR TTS_1.0 Corpus,
  Title = {SPICOR TTS_1.0 Corpus - A 97+ hour domain-rich Indian English TTS Corpus},
  Authors = {Abhayjeet Et al.}, Year = {2025} }

Tahir Javed et al., "Svarah: Evaluating English ASR Systems on Indian Accents", INTERSPEECH 2023, pp. 5087-5091.
```

## The voice

The model speaks with one voice per language. Each voice is close to the voice artist who recorded the corpus for that
language. The corpus authors and the voice artists have not reviewed, sponsored or endorsed this model. The licences above cover
the recordings; they do not grant any personality, publicity or privacy rights of the voice artists. Do not use the voices to
impersonate anyone or to mislead, and label the output as AI-generated.

## What is not inside

No pretrained model is inside this package, and none was used to train it. A separate, offline speech recogniser was used
only to measure how many letters of the model's speech are heard correctly; it is not part of the package.
