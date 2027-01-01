# GenInt Moon

**A tiny Hindi + English text-to-voice model with ternary weights. It runs on an ordinary CPU, fully offline.**

> **The model weights are not in this GitHub repository.** Get the complete package (this code and the weights, about
> 13.5 MB) from Hugging Face: https://huggingface.co/Om-7387/genint-moon. A short form there asks who you are and what you
> will use the model for. If you cloned this repository, put `weights/speaker.npz` and `weights/decoder.npz` from Hugging Face
> into its `weights/` folder; the program checks both files against `SHA256SUMS` before it speaks.

GenInt Moon reads Hindi and English text aloud on your own computer: no graphics card, no internet, no account. Almost
every weight of the model is −1, 0 or +1, which is why the whole model fits into a few megabytes. It was trained from scratch
as a ternary model; it is not a compressed or converted copy of a larger model.

This is version 0.1, a first preview. It is small and it works, and it still makes mistakes (see "Known limits").

> The output is machine-made speech. Label it as AI-generated when you share it.

## At a glance

![GenInt Moon 0.1 at a glance: 11.8 MB of weights, 98.4 % ternary, 2.1 times faster than real time on a laptop CPU, 0 of 200 test sentences broken](assets/glance.png)

| | |
|---|---|
| Task | text → voice (reads text aloud) |
| Languages | Hindi (Devanagari text), Indian English |
| Voices | one studio voice per language (fixed; it cannot copy another voice) |
| Size on disk | 13.5 MB for everything in this folder: 11.8 MB of weights (speaking model 8.28 MB, decoder 3.55 MB), 1.3 MB of samples, the rest is code, text and the three charts of this page |
| Parameters | 43.6 million: speaking model 35.9 million, decoder 7.6 million |
| Weight format | ternary: −1, 0 or +1 and one scale per row, stored at 1.6 bits per weight |
| Speed | 2.1 seconds of speech per second of computing on a laptop CPU (Intel(R) Core(TM) Ultra 7 165H, 4 threads, no GPU): Hindi 2.2, English 2.1; measured on this package with 8 sentences, one take each. Loading the model takes about 2 s |
| Needs | a CPU and Python with PyTorch (CPU build), NumPy and soundfile |
| Works offline | yes; nothing is sent anywhere |
| Pretrained parts inside | none |
| Licence | Apache-2.0 (code and weights) |

## Listen

The folder `samples/` holds 8 sentences spoken by the model, 4 Hindi and 4 English. They are single takes with the default
settings and fixed seeds (`--seed 4100`, `4110`, `4120`, `4130`), not hand-picked.

## Quick start

1. Install Python (tested with 3.13; 3.10 or newer should work).
2. Install the three packages. In this folder:
   ```
   pip install -r requirements.txt
   ```
   The file asks for the CPU build of PyTorch (about 130 MB on Windows, 220 MB on Linux). No GPU is needed or used.
3. Speak:
   ```
   python moon_tts.py --lang hi --text "नया साल सबके लिए खुशियाँ, अच्छी सेहत और नई उम्मीदें लेकर आए।" --out hi.wav
   python moon_tts.py --lang en --text "May the new year bring happiness, good health and new hope to everyone." --out en.wav
   python moon_tts.py --lang en --file story.txt --out story.wav --best 4
   ```
   The third line reads a text file of your own (UTF-8): put its name in place of `story.txt`.

| Option | Meaning |
|---|---|
| `--lang hi` / `--lang en` | Hindi (Devanagari text) or English |
| `--text "..."` or `--file name.txt` | what to read |
| `--out name.wav` | output file, 16 kHz mono WAV (the name must end in `.wav`; an existing file is replaced) |
| `--best 4` | speak every sentence 4 times and keep the take the model itself reads back best: often fewer wrong words, at least 4 times slower |
| `--seed 7` | another reading of the same text (the same text, seed and settings give the same audio on the same machine) |
| `--threads 4` | CPU threads |

From Python:

```python
import moon_tts
voice = moon_tts.Voice()
wav, info = voice.speak("May the new year bring happiness to everyone.", "en")   # float samples at 16 kHz
moon_tts.save_wav("out.wav", wav)
```

## How small is it?

![Size of the weights on disk of open text-to-voice models that cover Hindi or Indian English; GenInt Moon is the smallest](assets/size.png)

The weights of GenInt Moon take **11.8 MB** for both languages together. For scale, these are the published sizes of some
well-known open text-to-voice models that cover Hindi or Indian English, read from their own pages on 1 January 2027:

| Model | Weights | Parameters | Number format | Licence of the weights |
|---|---|---|---|---|
| **GenInt Moon 0.1**, Hindi + English in one model | **11.8 MB** | 43.6 M | ternary, 1.6 bits | Apache-2.0 |
| [Piper](https://huggingface.co/rhasspy/piper-voices/tree/main/hi/hi_IN), one Hindi voice, medium quality | 63.5 MB | 15–20 M | not stated | differs per voice |
| [MMS-TTS Hindi](https://huggingface.co/facebook/mms-tts-hin), one language per model | 145 MB | 36.3 M | 32-bit float | CC BY-NC 4.0 |
| [MeloTTS-English](https://huggingface.co/myshell-ai/MeloTTS-English), no Hindi | 208 MB | not stated | not stated | MIT |
| [Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) v1.0 | 327 MB (a community 8-bit conversion: 92 MB) | 82 M | not stated | Apache-2.0 |
| [Supertonic 3](https://huggingface.co/Supertone/supertonic-3) | 398 MB (4 files) | about 99 M | not stated | OpenRAIL-M |
| [XTTS-v2](https://huggingface.co/coqui/XTTS-v2) | 1,868 MB | not stated | not stated | non-commercial |
| [Indic Parler-TTS](https://huggingface.co/ai4bharat/indic-parler-tts) | 3,751 MB | 938 M | 32-bit float | Apache-2.0 |

- The next smallest entry, a single Piper voice for one language, is about 5 times larger than GenInt Moon with both
  languages.
- GenInt Moon has more parameters than Piper or MMS-TTS and still needs far less space, because a ternary weight takes 1.6 bits
  instead of 32: on average 2.2 bits per parameter here, against 32 for MMS-TTS.

**This table compares size only.** We did not compare how the voices sound or how many words they get right, so it says
nothing about which model is better to listen to. Those models offer things this preview does not: more voices, more languages,
higher sample rates. Read the table as: this is how small a working voice model can be.

### Where GenInt Moon leads, and where it does not

| Question | Answer | How we know |
|---|---|---|
| Is it the smallest of the listed models? | **Yes**, by a wide margin, and that is with both languages in one model | published sizes, table above |
| Does it run on a CPU without a graphics card? | **Yes**, faster than real time on a laptop CPU. Several of the other models also run on a CPU; their speed was not compared | our measurement, "At a glance" |
| Does it sound better than the other models? | **Not measured.** No listening comparison was run | – |
| Does it get more words right than the other models? | **Not measured.** Against human recordings it is behind, clearly so in Hindi | our measurement, "Measured results" |
| Voices, languages, sound detail | **The others offer more**: this preview has one voice per language, two languages, 16 kHz sound | each model's page |

The one thing GenInt Moon is best at today is being small: a working Hindi + English voice in a file the size of a few photos.

## What "ternary" means here

- Every large weight matrix of the model is stored as `scale × T`. Each entry of `T` is −1, 0 or +1, and there is one scale
  number per row.
- On disk, five entries of `T` share one byte. That is 1.6 bits per weight (the smallest possible is 1.585 bits).
- 98.4 % of the 43.6 million parameters are ternary. The other 1.6 % (0.7 million: input and output layers, embeddings, norm gains) are 32-bit numbers; together with the row scales they take 3.2 MB of the 11.8 MB.
- The model was trained from scratch as a ternary model. Nothing was rounded or compressed after training, and no larger
  model stands behind it.
- Today the program computes with ordinary 32-bit numbers on the CPU, so the ternary format makes the files small but does not
  yet make the arithmetic faster. A runtime that only adds and subtracts is future work.

How it works: the text goes in letter by letter (digits are first written out as number words). The speaking model works on
three levels at once, frames of 20 ms, letters and words, and writes 8 small code numbers for every 20 ms of sound. A second
small ternary network, the decoder, turns the code numbers into the waveform.

## Measured results

![Letters a speech recogniser heard wrongly in GenInt Moon's speech and in human recordings of the same sentences](assets/accuracy.png)

All numbers below are our own measurements of this model (version 0.1), with one take per sentence unless a column says otherwise. "Letters wrong" is the share of letters that a separate speech recogniser heard wrongly; lower is better. The human recordings are scored by the same recogniser, so its own mistakes are visible beside the model's.

**Sentences in the style of the training text** (100 test sentences per language, never trained on)

| | Hindi | English |
|---|---|---|
| Letters wrong in the model's speech | 15.0 % | 4.9 % |
| Letters wrong in the human recordings of these datasets | 8.3 % | 1.8 % |
| Broken sentences, of 100 | 0 | 0 |
| Sentences with repeated sound, of 100 | 0 | 0 |
| Length against the human reading of the same sentence (median difference) | 10.3 % | 3.4 % |

**Text from other sources** (sentences from other public datasets that the model was not trained on)

| Sentences | Count | Model, one take | Model, best of 4 (`--best 4`) | Human recordings of the same sentences | Broken, one take |
|---|---|---|---|---|---|
| Hindi, read sentences from another public dataset (Kathbath) | 100 | 17.8 % | 13.5 % | 11.0 % | 1 |
| Hindi, encyclopedia-style sentences (FLEURS) * | 100 | 15.5 % | 15.5 % | 11.9 % | 1 |
| English, everyday sentences from many domains (Svarah) | 100 | 3.2 % | 2.8 % | 4.6 % | 0 |
| Hindi sentences with digits in the text * | 24 | 16.4 % | 14.6 % | 12.7 % | 0 |
| English sentences with digits in the text | 27 | 4.4 % | 6.4 % | 3.1 % | 0 |

\* The recogniser also has trouble with the human recordings of these sentences (other speakers and microphones), so part of the model's number here is the recogniser's own mistake.

The human recordings of these sentences come from many speakers and microphones, which the recogniser finds harder than one clear voice. A model number below the human number does not mean the model speaks better than people.

What this means, by the rule we wrote down before the test (how far the model's number on new text lies above its number on familiar text, and how many sentences break):

- **As good as on familiar text:** Hindi, read sentences from another public dataset (Kathbath); Hindi, encyclopedia-style sentences (FLEURS); English, everyday sentences from many domains (Svarah); Hindi sentences with digits in the text; English sentences with digits in the text.
- **With `--best 4` the reading changes** for: English sentences with digits in the text. There it is weaker than on familiar text (6.4 % letters wrong, 1 of 27 sentences broken; with one take 4.4 %, 0 broken).

How it was measured: a separate, offline speech recogniser listened to the model's speech and we counted the letters it heard
wrongly, next to the same count for human recordings of the same sentences. The recogniser is a measuring tool only. It was
never used in training and is not part of this package.

## Known limits

- **Some words are spoken wrongly**, more often words the model never saw in training, names, and abbreviations.
- **Single words and very short texts are often spoken badly.** The model learned from whole sentences of about 50 to 160
  letters. Give it full sentences.
- **English has a slight "double voice" character** that the Hindi voice mostly does not have. It comes from the decoder.
- **Numbers** are written out by a rule step before the model reads them (12 → "twelve" / "बारह"). Dates, ordinals (1st, 2nd),
  money signs, telephone numbers and a minus sign before a number are not handled yet; write them as words.
- **Long texts take time.** The file is written only when the whole text is spoken, and `--best N` takes about N times as
  long. One call reads at most 20,000 characters.
- **Abbreviations and signs:** a dot after an abbreviation (Dr., U.S.A.) is read as the end of a sentence. Signs such as
  = # * % ₹ $ are left out (the program tells you); + @ & / go to the model as they are and are often read badly. Write all
  of them as words.
- **Hindi text must be in Devanagari, English text in Latin letters.** Mixed-script sentences are not supported.
- **Hindi pacing is less exact than English.** The length of a Hindi sentence differs more from a human reading of the same
  sentence than we aimed for (the table above has the numbers).
- **`--best N` usually gives fewer wrong words, but not always.** On English sentences with digits it was worse than one
  take in our test (the table above has the numbers).
- Hindi questions often do not rise at the end the way a person's do.
- The voice has little control: no speed, emotion or speaker setting.
- It only reads text aloud. It does not listen, answer or hold a conversation.
- Built and tested on Windows 11 with Python 3.13 and PyTorch 2.11 and 2.16. Linux and macOS should work but were not tested.

## Use and misuse

Meant for: reading text aloud on your own machine, accessibility, learning, and experiments with small ternary models.

Not meant for: pretending to be a real person, deceiving anyone about who or what is speaking, harassment, or any use that
is against the law where you live. Do not present the output as a human recording. Every WAV file the program writes carries
the text label "AI-generated speech" inside the file.

## Files

| File | What |
|---|---|
| `moon_tts.py` | the program |
| `moon/` | the model's runtime: ternary layers, the speaking model, the decoder, text helpers |
| `weights/speaker.npz` | the speaking model: ternary weights packed 5 per byte, plus one scale per row |
| `weights/decoder.npz` | the decoder, packed the same way |
| `weights/vocab.json`, `config.json` | the letters the model knows; settings |
| `samples/` | example output (AI-generated) |
| `assets/` | the three charts of this page |
| `SHA256SUMS` | checksums of all files |
| `ATTRIBUTION.md` | credits for the training data |
| `LICENSE`, `NOTICE` | Apache-2.0 licence and notice |

This package holds what is needed to run the model. The training code is not part of it.

## About GenIntAI

GenInt Moon is made by **GenIntAI**, an AI research lab in Hyderabad, India, founded in 2025. The lab builds small ternary
models from scratch, so that capable AI fits on hardware people already own: less memory, lower power, no cloud needed.
Its rule for results is the one this page follows: nothing is claimed that was not measured.

- Website: https://genintai.in
- GitHub: https://github.com/GenIntAI-com
- Contact: contact@genintai.in

## Credits and licence

Training data: SYSPIN (Hindi) and SPICOR (Indian English) TTS corpora, SPIRE Lab, Indian Institute of Science, Bengaluru,
CC BY 4.0. Training the decoder also used Svarah (AI4Bharat, CC BY 4.0). See `ATTRIBUTION.md`.

GenInt Moon, its code and its weights are released under the Apache License 2.0 (see `LICENSE` and `NOTICE`). The model
speaks with voices close to the voice artists of the training corpora: do not use it to impersonate anyone.

Questions and problems: open an issue in the model's repository (https://github.com/GenIntAI-com/genint-moon) or write to
contact@genintai.in.
