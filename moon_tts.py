"""GenInt Moon: a small Hindi + English text-to-voice model with ternary weights. Runs on a CPU, no GPU needed.

    python moon_tts.py --lang hi --text "आज मौसम बहुत अच्छा है, चलिए बाहर घूमने चलते हैं।" --out hello.wav
    python moon_tts.py --lang en --file story.txt --out story.wav --best 4

Everything runs locally; nothing is sent anywhere. The output is machine-made speech: label it as AI-generated when you share it.

How it works: text (digits are first written out as number words) -> the speaking model writes 8 code numbers for every 20 ms ->
the decoder turns the code numbers into a 16 kHz waveform. --best N speaks every sentence N times, lets the model's own listening
side read each take back, and keeps the take in which it recognises the asked text best (slower, often fewer wrong words).

This file is the program. The folder moon/ beside it holds the model's runtime: the layers, the speaking model and the decoder.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import unicodedata

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from moon import short as carrier
from moon.decoder import Decoder, soft_limit
from moon.numbers import digits_to_words
from moon.speaker import Speaker
from moon.ternary import load_packed
from moon.text import Vocab

LANGS = ("hi", "en")
SR = 16000
MAX_TEXT = 20000       # characters per call
MAX_PIECE = 160        # the longest piece of text spoken in one go (the model learned sentences up to about this length)
MIN_PIECE = 40         # shorter sentences are joined with a neighbour
TAKE_SEED = 10 ** 6    # seed distance between the takes of one sentence
NAME = "GenInt Moon"
LABEL = "AI-generated speech (GenInt Moon text to voice). Not a recording of a person."


class PackageError(Exception):
    """A file of the package is missing, damaged or was changed: the model must not speak with it."""


# ------------------------------------------------------------------ text -> pieces the model can read
QUOTES = {"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-", "\u200b": ""}
DUAL = re.compile(r"\{[^{}]*\}\s*\{([^{}]*)\}")
SPACES = re.compile(r"\s+")


def clean_text(raw, lang):
    """The text form the model learned to read: NFC, plain quotes and dashes, one danda sign, single spaces."""
    t = unicodedata.normalize("NFC", raw)
    t = t.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    for a, b in QUOTES.items():
        t = t.replace(a, b)
    if lang == "hi":
        t = DUAL.sub(r"\1", t)
        t = t.replace("||", "।").replace("|", "।")
        t = SPACES.sub(" ", t)   # same result, and a very long run of spaces cannot slow the next line down
        t = re.sub(r"\s+([।,?!;])", r"\1", t)
    return SPACES.sub(" ", t).strip()


def split_text(text, max_len=MAX_PIECE, min_len=MIN_PIECE):
    """Sentences, long ones cut at commas, then at spaces; short ones joined while the sum fits. No character except spaces is lost."""
    parts = [p.strip() for p in re.findall(r"[^।॥.?!]+[।॥.?!]*[\"')]*|[।॥.?!]+", text) if p.strip()]
    small = []
    for p in parts:
        while len(p) > max_len:
            cut = max(p.rfind(c, 0, max_len) for c in ",;:")
            if cut < max_len // 3:
                cut = p.rfind(" ", 0, max_len)
            if cut <= 0:
                cut = max_len - 1
            small.append(p[:cut + 1].strip()); p = p[cut + 1:].strip()
        if p:
            small.append(p)
    out = []
    for p in small:
        if out and min(len(out[-1]), len(p)) < min_len and len(out[-1]) + 1 + len(p) <= max_len:
            out[-1] += " " + p
        else:
            out.append(p)
    return out


def prepare(text, lang, known):
    """-> (pieces, notes). What the model never learned to read is left out and reported, never dropped silently."""
    nums = []; lines = []
    for x in text.splitlines():  # digits -> number words first: the model learned numbers only as words
        x, n = digits_to_words(x, lang); nums += n; lines.append(clean_text(x, lang).replace("…", "..."))
    end = "।" if lang == "hi" else "."
    t = " ".join(x if x[-1] in "।॥.?!,;:-" else x + end for x in lines if x)  # a new line is a new sentence
    notes = []
    if nums:
        notes.append("Numbers are read as words: " + ", ".join(f"{a} = {b}" for a, b in nums[:6]) + (" ..." if len(nums) > 6 else ""))
    digits = sorted({c for c in t if c.isdigit()})
    if digits:
        notes.append("Numbers were left out (" + " ".join(digits) + "). The model never learned digits: write them as words.")
    odd = sorted({c for c in t if c not in known and not c.isdigit() and not c.isspace()})
    if odd:
        notes.append("These signs were left out, the model does not know them: " + " ".join(odd))
    t = re.sub(r"\s+", " ", "".join(c for c in t if c in known and not c.isdigit())).strip()
    latin, deva = len(re.findall(r"[A-Za-z]", t)), len(re.findall(r"[\u0905-\u0939]", t))
    if lang == "hi" and latin:
        notes.append("The text has English letters, but Hindi was trained on Devanagari only. Write those words in Devanagari.")
    if lang == "en" and deva:
        notes.append("The text has Hindi letters, but English is selected.")
    if lang == "hi":
        t = re.sub(r"\.(?=\s|$)", "।", t)
    pieces = [p for p in split_text(t) if any(c.isalpha() for c in p)]
    if lang == "en":  # the model reads English sentences without a final full stop
        pieces = [re.sub(r"\.+$", "", p) for p in pieces]
    if pieces and sum(map(len, pieces)) < MIN_PIECE:
        notes.append("Very short text. The model learned from full sentences (about 50 to 160 letters); single words are often spoken badly.")
    return pieces, notes


def loop_score(d):
    """Repeat detector: for lags of 2..150 frames, the share of frames whose 8 code numbers equal those of the frame that many frames
    earlier, averaged over every 50-frame window; the score is the largest such share."""
    d = np.asarray(d); T = len(d); best = 0.0
    for L in range(2, 151):
        if T - L < 50:
            break
        c = np.convolve((d[L:] == d[:-L]).all(1).astype(np.float64), np.ones(50) / 50, "valid")
        best = max(best, float(c.max()))
    return best


# ------------------------------------------------------------------ the voice
def check_files(folder):
    """The weights and the settings must be the files this package was built with: their SHA-256 is compared with SHA256SUMS.
    Edited or damaged weights can give wrong or very loud sound without any other sign. (No SHA256SUMS file = nothing to compare.)"""
    sums = os.path.join(folder, "SHA256SUMS")
    if not os.path.exists(sums):
        return
    with open(sums, encoding="utf-8") as f:
        want = dict(reversed(line.rstrip("\n").split("  ", 1)) for line in f if "  " in line)
    for rel in sorted(k for k in want if k == "config.json" or k.startswith("weights/")):
        p = os.path.join(folder, *rel.split("/"))
        if not os.path.exists(p):
            raise PackageError(f"{rel} is missing")
        with open(p, "rb") as f:
            if hashlib.sha256(f.read()).hexdigest() != want[rel]:
                raise PackageError(f"{rel} is not the file this package was built with (damaged or changed)")


class Voice:
    def __init__(self, folder=HERE, threads=4):
        torch.set_num_threads(threads)
        check_files(folder)
        try:
            with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
                self.cfg = cfg = json.load(f)
            self.vocab = Vocab.load(os.path.join(folder, "weights", "vocab.json"))
            self.speaker = load_packed(Speaker(len(self.vocab.tts), len(self.vocab.ctc), **cfg["speaker"]), os.path.join(folder, "weights", "speaker.npz"))
            dc = cfg["decoder"]
            self.decoder = load_packed(Decoder(dc["d"], dc["n_blocks"], dc["mult"], dc["n_fft"], dc["hop"]),
                                       os.path.join(folder, "weights", "decoder.npz"), prefix="decoder.")
            short = cfg.get("carrier_short", [])
            if not (isinstance(short, list) and set(short) <= set(LANGS)):
                raise PackageError("config.json: carrier_short must be a list of languages")
            if carrier.HOP != dc["hop"]:
                raise PackageError("moon/short.py and the decoder disagree on the length of a code frame")
            if not (set(LANGS) <= set(cfg["tau"]) and cfg["dur"] in ("mean", "sample") and 0 <= int(dc["delay"]) <= 4 * int(dc["n_fft"])):
                raise PackageError("config.json holds a setting this program does not know")
        except PackageError:
            raise
        except Exception as e:  # noqa: BLE001  (a missing file, a cut-off download, a tensor of the wrong size, ...)
            raise PackageError(f"{type(e).__name__}: {e}") from e

    def plan(self, piece, lang):
        """-> (the text that is spoken, the letters [first, end) of it that are kept, or None = all of it). A short input (a single
        word, a greeting) is spoken inside a fixed sentence and cut out, for the languages the package's config lists under
        "carrier_short" (no entry = off: every piece is spoken as it is)."""
        if lang in self.cfg.get("carrier_short", ()) and carrier.is_short(piece):
            text, first, end = carrier.carrier_text(piece, lang)
            return text, (first, end)
        return piece, None

    def spoken(self, text, lang, tau, seed):
        """-> (code numbers [T, 8], frames per letter of the text)."""
        d, durs = self.speaker.speak(text, self.vocab, LANGS.index(lang), tau, torch.Generator().manual_seed(seed), dur=self.cfg["dur"])
        return d, [int(q) for q in durs]

    def digits(self, piece, lang, tau, seed):
        return self.spoken(piece, lang, tau, seed)[0]

    def wav(self, digits):
        """code numbers [T, 8] -> float32 samples at 16 kHz (the decoder's delay removed, its output limiter applied)."""
        dc = self.cfg["decoder"]
        with torch.no_grad():
            y = self.decoder(digits.long())
            if dc.get("out_limit_db") is not None:
                y = soft_limit(y, float(dc["out_limit_db"]))
        y = y[dc["delay"]:].float().numpy()
        if not np.isfinite(y).all():   # np.clip would let NaN through, and a player turns it into full-scale noise
            raise PackageError("the decoder gave numbers that are not finite")
        return np.clip(y, -1, 1).astype(np.float32)

    def judge(self, digits, piece, lang):
        """-> (repeats itself, -log p(text | this take) per letter by the model's own listening side). Lower is better."""
        lp = self.speaker.listen(digits, LANGS.index(lang)).float(); y = torch.tensor(self.vocab.enc_ctc(piece, lang))
        nll = torch.nn.functional.ctc_loss(lp[:, None], y[None], torch.tensor([len(lp)]), torch.tensor([len(y)]), reduction="none")[0]
        return loop_score(digits.numpy()) > self.cfg["loop_limit"], min(float(nll) / max(len(y), 1), 999.0)

    def speak(self, text, lang, best=1, seed=0, tau=None, on_piece=None):
        """-> (float32 wav at 16 kHz, info). `best` = takes per sentence (1 = fastest). The same text, seed and settings give the same audio."""
        if lang not in LANGS:
            raise ValueError(f"lang must be one of {LANGS}")
        if len(text) > MAX_TEXT:
            raise ValueError(f"The text is longer than {MAX_TEXT} characters; split it.")
        pieces, notes = prepare(text, lang, set(self.vocab.t2i))
        if not pieces:
            raise ValueError("There is no readable text left. Write words in the selected language.")
        if sum(map(len, pieces)) > MAX_TEXT:   # digits grow when they are written as words
            raise ValueError(f"With its numbers written as words the text is longer than {MAX_TEXT} characters; split it.")
        tau = float(self.cfg["tau"][lang]) if tau is None else float(tau)
        if not 0.3 <= tau <= 1.2:
            raise ValueError("tau must be between 0.3 and 1.2")
        wavs, picked, said = [], [], []
        if all(self.plan(p, lang)[1] is not None for p in pieces):   # the short-input path speaks it inside a sentence
            notes = [n for n in notes if not n.startswith("Very short text")]
        for k, p in enumerate(pieces):
            if on_piece:
                on_piece(k, len(pieces), p)
            say, keep = self.plan(p, lang); said.append(say); j = 0
            takes = [self.spoken(say, lang, tau, seed + k + t * TAKE_SEED) for t in range(max(best, 1))]
            if best > 1:   # with the short-input path the whole helper sentence is judged
                marks = [self.judge(d, say, lang) for d, _ in takes]
                j = min(range(best), key=lambda t: marks[t]); picked.append(j + 1)
            y = self.wav(takes[j][0])
            wavs.append(y if keep is None else carrier.cut_wav(y, *carrier.cut_frames(takes[j][1], *keep)))
        return np.concatenate(wavs), {"pieces": pieces, "spoken": said, "notes": notes, "tau": tau, "seed": seed, "best": best, "picked": picked}


def save_wav(path, x, software=NAME):
    """16 kHz mono 16-bit WAV with a text label inside the file that says the audio is AI-generated."""
    import soundfile as sf
    part = str(path) + ".part"   # written beside the target and renamed at the end: a failed write leaves no half file
    try:
        with sf.SoundFile(part, "w", samplerate=SR, channels=1, subtype="PCM_16", format="WAV") as f:
            f.comment = LABEL; f.software = software
            f.write(x)
        os.replace(part, path)
    finally:
        if os.path.exists(part):
            os.remove(part)


def main(argv=None):
    ap = argparse.ArgumentParser(description="GenInt Moon text to voice (Hindi / English), CPU only. The output is AI-generated speech.")
    ap.add_argument("--lang", required=True, choices=LANGS, help="hi = Hindi (Devanagari text), en = English")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--text", help="the text to speak")
    g.add_argument("--file", help="a UTF-8 text file to speak")
    ap.add_argument("--out", default="out.wav", help="output file, 16 kHz mono WAV (default out.wav)")
    ap.add_argument("--best", type=int, default=1, help="takes per sentence; the model keeps the one it reads back best (default 1; 4 = often fewer wrong words, at least 4 x slower)")
    ap.add_argument("--seed", type=int, default=0, help="another seed gives another reading of the same text")
    ap.add_argument("--tau", type=float, default=None, help="sampling temperature, 0.3 to 1.2 (default: the value in config.json)")
    ap.add_argument("--threads", type=int, default=4, help="CPU threads (default 4)")
    a = ap.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass

    def stop(msg):   # one plain line instead of a Python traceback; nothing is spoken
        print("error: " + msg, file=sys.stderr); raise SystemExit(2)
    # everything that can be wrong is checked BEFORE the model speaks (a long text with --best 4 takes minutes)
    if a.tau is not None and not 0.3 <= a.tau <= 1.2:
        stop("--tau must be between 0.3 and 1.2")
    if not 1 <= a.threads <= 64 or a.best < 1 or a.best > 16:
        stop("--threads must be between 1 and 64 and --best between 1 and 16")
    if not -2 ** 62 < a.seed < 2 ** 62:
        stop("--seed is too large")
    if not a.out.strip() or not a.out.lower().endswith(".wav"):
        stop("--out must be a file name that ends in .wav")
    if a.file is not None and os.path.exists(a.file) and os.path.realpath(a.file) == os.path.realpath(a.out):
        stop("--out is the same file as --file: the text would be overwritten")
    try:
        import soundfile  # noqa: F401
    except Exception as e:  # noqa: BLE001
        stop(f"the package 'soundfile' is missing or broken ({e}). Run: pip install -r requirements.txt")
    try:
        if a.text is not None:
            text = a.text
        else:
            with open(a.file, encoding="utf-8-sig") as f:
                text = f.read(MAX_TEXT + 1)
    except (OSError, UnicodeDecodeError) as e:
        stop(f"cannot read {a.file} as UTF-8 text: {e}")
    if not text.strip():
        stop("the text is empty")
    if len(text) > MAX_TEXT:
        stop(f"the text is longer than {MAX_TEXT} characters; split it")
    folder = os.path.dirname(os.path.abspath(a.out))
    if not os.path.isdir(folder):
        stop(f"the folder of --out does not exist: {folder}")
    try:
        if os.path.exists(a.out):
            open(a.out, "ab").close()   # e.g. the file is open in a player
        open(a.out + ".part", "wb").close(); os.remove(a.out + ".part")   # a name the system refuses is found now, not after the speaking
    except OSError as e:
        stop(f"cannot write {a.out}: {e}")
    t0 = time.time()
    try:
        v = Voice(threads=a.threads)
    except PackageError as e:
        stop(f"the package is damaged or incomplete ({e}). Download it again.")
    t1 = time.time()
    try:
        x, info = v.speak(text, a.lang, best=a.best, seed=a.seed, tau=a.tau,
                          on_piece=lambda k, n, p: print(f"  [{k + 1}/{n}] {p}", flush=True))
    except ValueError as e:
        stop(str(e))
    except PackageError as e:
        stop(f"the package is damaged or incomplete ({e}). Download it again.")
    t2 = time.time()
    try:
        save_wav(a.out, x, f"{NAME} {v.cfg['version']}")
    except (OSError, RuntimeError) as e:
        stop(f"cannot write {a.out}: {e}")
    for n in info["notes"]:   # a sign that cannot be shown is named by its number
        print("note:", "".join(c if c.isprintable() else f"U+{ord(c):04X}" for c in n))
    print(f"wrote {a.out}: {len(x) / SR:.1f} s of speech, made in {t2 - t1:.1f} s (model loaded in {t1 - t0:.1f} s). AI-generated voice.")


if __name__ == "__main__":
    main()
