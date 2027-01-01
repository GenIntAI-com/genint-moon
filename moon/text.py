"""Text helpers: the form of the text the model reads, the letters it knows, and the value of a code number."""
import json
import re
import unicodedata

import numpy as np


def tts_text(t):
    """The text as the model reads it aloud: Unicode NFC and single spaces. Case and punctuation are kept."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", t)).strip()


def plain_text(t, lang):
    """The form the model's listening side writes: lower case for English, no punctuation."""
    t = unicodedata.normalize("NFC", t)
    t = t.lower() if lang == "en" else t
    t = re.sub(r"[\u0964\u0965.,!?;:\"'“”‘’()\[\]{}\-–—/\\…]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


class Vocab:
    """The letters the model knows. `tts`: every character it can read aloud (0 = padding, 1 = unknown). `ctc`: the
    characters its listening side can write (0 = blank)."""

    def __init__(self, tts_chars, ctc_chars):
        self.tts = ["<pad>", "<unk>"] + list(tts_chars)
        self.ctc = ["<blank>"] + list(ctc_chars)
        self.t2i = {c: i for i, c in enumerate(self.tts)}
        self.c2i = {c: i for i, c in enumerate(self.ctc)}

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            v = json.load(f)
        return cls(v["tts"], v["ctc"])

    def enc_tts(self, s):
        return [self.t2i.get(c, 1) for c in tts_text(s)]

    def enc_ctc(self, s, lang):
        return [self.c2i[c] for c in plain_text(s, lang) if c in self.c2i]


def word_index(chars):
    """Word number of every character of a tts_text string. A word is its letters plus the punctuation and spaces that
    follow it, so the pause after a word belongs to that word."""
    w, out, seen_space = 0, [], False
    for c in chars:
        if seen_space and c != " " and not unicodedata.category(c).startswith("P"):
            w += 1
            seen_space = False
        out.append(w)
        if c == " ":
            seen_space = True
    return np.array(out, dtype=np.int64)


def digit_values(d):
    """Code numbers 0..7 -> the values the networks read: -1, -0.75, ... 0.75."""
    return (d.float() - 4) / 4
