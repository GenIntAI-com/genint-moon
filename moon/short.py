"""Short inputs (a single word, a greeting).

The model learned to read whole sentences, so a lone word is unusual for it. A short input can instead be spoken inside a
fixed helper sentence, between two commas, and cut out again: the model gives every letter its own number of 20 ms frames, so
the frames of the inner part are known exactly. This costs one extra sentence of compute and no extra weights. Which languages
use it is set in config.json ("carrier_short")."""
from __future__ import annotations

import unicodedata

import numpy as np

from .text import tts_text

CARRIER = {"hi": ("इस शब्द को, ", ", कहते हैं।"), "en": ("The word, ", ", is here")}
SHORT_LETTERS = 30     # inputs with fewer letters than this are "short"
HOP = 320              # samples per code frame (20 ms at 16 kHz)
FADE = 160             # 10 ms raised-cosine fade at both cuts
END_MARKS = "।॥.?!,;:"


def core(piece: str) -> str:
    """The piece without sentence-end marks and outer spaces (the carrier brings its own commas)."""
    return tts_text(piece).strip(END_MARKS + " ").strip()


def is_short(piece: str) -> bool:
    """Under 30 letters and made of letters, spaces, ' and - only. A piece with any mark inside (comma, sentence end,
    quote ...) stays on the normal path."""
    c = core(piece)
    return 0 < len(c) < SHORT_LETTERS and all(ch.isalpha() or unicodedata.category(ch)[0] == "M" or ch in " '-" for ch in c)


def carrier_text(piece: str, lang: str):
    """-> (the sentence to speak, first letter index of the cut, end index of the cut). The cut holds the space before the inner
    part, the part itself and the comma after it: the frames of that comma are the pause in which the last sound dies away."""
    pre, post = CARRIER[lang]; c = core(piece); text = pre + c + post
    assert tts_text(text) == text and text[len(pre) - 1] == " " and text[len(pre) + len(c)] == ",", "the carrier must survive the text cleaning unchanged"
    return text, len(pre) - 1, len(pre) + len(c) + 1


def cut_frames(durs, first: int, end: int):
    """Letter durations (frames per letter of the whole sentence) -> code frames [a, b) of letters first .. end - 1."""
    d = np.asarray(durs, dtype=np.int64)
    assert 0 <= first < end <= len(d), (first, end, len(d))
    return int(d[:first].sum()), int(d[:end].sum())


def cut_wav(wav: np.ndarray, a: int, b: int) -> np.ndarray:
    """Samples of frames [a, b) with a 10 ms fade in and out (float32). The decoder's delay must already be removed."""
    y = np.array(wav[a * HOP:b * HOP], dtype=np.float32)
    n = min(FADE, len(y) // 2)
    if n:
        w = (0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n)).astype(np.float32)
        y[:n] *= w; y[len(y) - n:] *= w[::-1]
    return y
