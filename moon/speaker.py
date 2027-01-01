"""The speaking model of GenInt Moon (inference only).

It works on three levels at once: frames of 20 ms, letters, and words. For every letter it first decides how many frames
the letter lasts, then writes those frames one after the other. A frame is 8 code numbers, each 0..7; the decoder
(decoder.py) turns the frames into sound. The same network can also listen: given code frames it writes the letters it
hears, which is used to pick the clearest of several takes.

All large weight matrices are ternary (ternary.py). 32-bit floats are used only for small parts: the input and output
layers, the embeddings and the norm gains.
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ternary import RMSNorm, TernaryConv, TernaryLinear
from .text import digit_values, tts_text, word_index

MAX_DUR = 40     # a letter lasts 1..40 frames
HEAD = 64        # width of one attention head
D_TEXT = 384     # width of the letter level


class DWConv(TernaryConv):
    """Depthwise ternary convolution over time on [batch, time, channels]: causal, or centred (text encoder)."""

    def __init__(self, d, kernel, causal=True):
        super().__init__(d, d, kernel, groups=d)
        self.causal = causal

    def forward(self, x):
        pad = (self.left, 0) if self.causal else (self.left // 2, self.left - self.left // 2)
        return F.conv1d(F.pad(x.transpose(1, 2), pad), self.weight, None, 1, 0, 1, self.groups).transpose(1, 2)


def rope_cs(n, width, device, base=10000.0):
    """Cosine and sine tables of the rotary position encoding for positions 0 .. n - 1."""
    inv = base ** (-torch.arange(0, width // 2, device=device, dtype=torch.float32) / (width // 2))
    a = torch.arange(n, device=device, dtype=torch.float32)[:, None] * inv[None]
    return a.cos(), a.sin()


def rope(x, cs):
    c, s = cs
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    c, s = c.to(x.dtype), s.to(x.dtype)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1)


class Mixer(nn.Module):
    """How a block looks at its neighbours. kind:
    conv   causal depthwise convolution (8 frames) + a linear layer
    cconv  centred depthwise convolution (5 letters), text encoder only
    local  causal attention over the last 64 frames, rotary positions
    item   causal attention over all earlier letters or words"""

    def __init__(self, d, kind, window=64):
        super().__init__()
        self.kind, self.window = kind, window
        self.n1 = RMSNorm(d)
        if kind in ("conv", "cconv"):
            self.dw = DWConv(d, 8 if kind == "conv" else 5, causal=kind == "conv")
            self.n2 = RMSNorm(d)
            self.pw = TernaryLinear(d, d)
        else:
            self.h = d // HEAD
            self.qkv = TernaryLinear(d, 3 * d)
            self.qn, self.kn = RMSNorm(HEAD), RMSNorm(HEAD)
            self.n2 = RMSNorm(d)
            self.o = TernaryLinear(d, d)

    def forward(self, x, ctx):
        """A whole sequence [batch, time, d] at once."""
        if self.kind in ("conv", "cconv"):
            return self.pw(self.n2(self.dw(self.n1(x))))
        B, T, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, HEAD).permute(2, 0, 3, 1, 4)
        q, k = self.qn(q).to(v.dtype), self.kn(k).to(v.dtype)
        if self.kind == "local":
            q, k = rope(q, ctx["rope"]), rope(k, ctx["rope"])
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=ctx["local_mask"])
        else:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o(self.n2(a.transpose(1, 2).reshape(B, T, D)))

    def step(self, x, state, pos, cs):
        """One new position [batch, d]; `state` keeps what later positions need from the earlier ones."""
        if self.kind in ("conv", "cconv"):
            xn = self.n1(x)
            buf = torch.cat([state["buf"], xn[:, None]], 1) if "buf" in state else F.pad(xn[:, None], (0, 0, self.dw.left, 0))
            w = self.dw.weight[:, 0, :]
            out = (buf * w.t()[None]).sum(1)
            state["buf"] = buf[:, 1:]
            return self.pw(self.n2(out))
        B, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, 3, self.h, HEAD).unbind(1)
        q, k = self.qn(q), self.kn(k)
        if self.kind == "local":
            c, s = cs[0][pos:pos + 1], cs[1][pos:pos + 1]
            q, k = rope(q[:, :, None], (c, s))[:, :, 0], rope(k[:, :, None], (c, s))[:, :, 0]
        K = torch.cat([state["k"], k[:, :, None]], 2) if "k" in state else k[:, :, None]
        V = torch.cat([state["v"], v[:, :, None]], 2) if "v" in state else v[:, :, None]
        if self.kind == "local":
            K, V = K[:, :, -self.window:], V[:, :, -self.window:]
        state["k"], state["v"] = K, V
        a = F.scaled_dot_product_attention(q[:, :, None], K, V)[:, :, 0]
        return self.o(self.n2(a.reshape(B, D)))


class Block(nn.Module):
    """Mixer + a ternary feed-forward part (4 x wider, squared ReLU), each added to its input."""

    def __init__(self, d, kind):
        super().__init__()
        self.mix = Mixer(d, kind)
        self.n1, self.up, self.n2, self.down = RMSNorm(d), TernaryLinear(d, 4 * d), RMSNorm(4 * d), TernaryLinear(4 * d, d)

    def feed_forward(self, x):
        return self.down(self.n2(torch.relu(self.up(self.n1(x))).square()))

    def forward(self, x, ctx):
        x = x + self.mix(x, ctx)
        return x + self.feed_forward(x)

    def step(self, x, state, pos, cs):
        x = x + self.mix.step(x, state, pos, cs)
        return x + self.feed_forward(x)


class Stack(nn.Module):
    def __init__(self, d, kinds):
        super().__init__()
        self.blocks = nn.ModuleList(Block(d, k) for k in kinds)

    def forward(self, x, ctx):
        for b in self.blocks:
            x = b(x, ctx)
        return x

    def step(self, x, states, pos, cs):
        for b, st in zip(self.blocks, states):
            x = b.step(x, st, pos, cs)
        return x


class Proj(nn.Module):
    """Norm, then a ternary linear layer (a norm stands before every ternary layer)."""

    def __init__(self, n_in, n_out):
        super().__init__()
        self.n, self.w = RMSNorm(n_in), TernaryLinear(n_in, n_out)

    def forward(self, x):
        return self.w(self.n(x))


class DigitHeads(nn.Module):
    """Writes the 8 code numbers of a frame. The numbers form two groups of four; inside a group every number also sees
    the numbers already written before it."""
    PAIRS = [(k, m) for k in range(8) for m in range(8) if m // 4 == k // 4 and m < k]

    def __init__(self, d, dh=128):
        super().__init__()
        self.dh = dh
        self.proj = Proj(d, 8 * dh)
        self.prev = nn.Embedding(len(self.PAIRS) * 8, dh)
        self.n = RMSNorm(dh)
        self.out_w = nn.Parameter(torch.zeros(8, dh, 8))
        self.out_b = nn.Parameter(torch.zeros(8, 8))
        self.register_buffer("pk", torch.tensor([k for k, _ in self.PAIRS]), persistent=False)
        self.register_buffer("pm", torch.tensor([m for _, m in self.PAIRS]), persistent=False)

    def base(self, h):
        return self.proj(h).unflatten(-1, (8, self.dh))

    def cond(self, digits):
        idx = torch.arange(len(self.PAIRS), device=digits.device) * 8 + digits[..., self.pm]
        e = self.prev(idx)
        out = torch.zeros(digits.shape + (self.dh,), device=digits.device, dtype=e.dtype)
        return out.index_add(-2, self.pk, e)

    def logits(self, b, c, which):
        z = self.n(torch.relu(b.to(self.out_w.dtype) + c.to(self.out_w.dtype)).square())
        return torch.einsum("...kd,kdo->...ko", z[..., which, :], self.out_w[which]) + self.out_b[which]


class CharEncoder(nn.Module):
    """Reads the whole text once: every letter sees two letters to its left and right in each of its blocks."""

    def __init__(self, n_chars, d=D_TEXT, n_blocks=4):
        super().__init__()
        self.emb = nn.Embedding(n_chars, d, padding_idx=0)
        self.lang = nn.Embedding(2, d)
        self.stack = Stack(d, ["cconv"] * n_blocks)
        self.n = RMSNorm(d)

    def forward(self, chars, lang):
        return self.n(self.stack(self.emb(chars) + self.lang(lang)[:, None], None))


# ------------------------------------------------------------------ listening: frames -> letters -> words
def gather(x, idx):
    """x [B, N, D], idx [B, M] -> [B, M, D]."""
    return torch.gather(x, 1, idx.clamp(0, x.shape[1] - 1)[..., None].expand(-1, -1, x.shape[-1]))


def boundaries(logit, n_frames, max_len=MAX_DUR):
    """Where the listening side starts a new letter and a new word: logit [B, T, 2] > 0, and a letter is closed after
    `max_len` frames at the latest. -> (letter starts [B, T], word starts [B, T])."""
    B, T, _ = logit.shape
    tt = torch.arange(T, device=logit.device)[None].expand(B, T)
    p = logit[..., 0] > math.log(0.5 / (1 - 0.5))
    p[:, 0] = True
    last = torch.cummax(torch.where(p, tt, torch.zeros_like(tt)), 1).values
    gap = tt - last
    s = p | ((gap > 0) & (gap % max_len == 0))
    w = s & (logit[..., 1] > math.log(0.5 / (1 - 0.5)))
    w[:, 0] = True
    return s, w


def structure(sflag, wflag, flen):
    """Letter starts and word starts per frame -> the index tables that connect frames, letters and words:
    cof [B, T] letter of a frame · start [B, U] first frame of a letter · woc [B, U] word of a letter · wfirst [B, W] first
    letter of a word · done / left [B, T] frames since the letter started / still to come in it."""
    B, T = sflag.shape
    dev = sflag.device
    tt = torch.arange(T, device=dev)[None].expand(B, T)
    fmask = tt < flen[:, None]
    sflag = sflag & fmask
    sflag[:, 0] = True
    wflag = wflag & sflag
    wflag[:, 0] = True
    cof = sflag.long().cumsum(1) - 1
    U = sflag.sum(1)
    Um = int(U.max())
    start = torch.zeros(B, Um + 1, dtype=torch.long, device=dev)
    start.scatter_(1, torch.where(sflag, cof, torch.full_like(cof, Um)), tt)
    start = start[:, :Um]
    ii = torch.arange(Um, device=dev)[None]
    cmask = ii < U[:, None]
    nxt = torch.cat([start[:, 1:], torch.zeros(B, 1, dtype=torch.long, device=dev)], 1)
    end = torch.where(ii + 1 < U[:, None], nxt, flen[:, None].expand(B, Um))
    dur = (end - start).clamp_min(1) * cmask
    wc = torch.gather(wflag, 1, start) & cmask
    woc = (wc.long().cumsum(1) - 1).clamp_min(0)
    W = wc.sum(1)
    Wm = int(W.max())
    wfirst = torch.zeros(B, Wm + 1, dtype=torch.long, device=dev)
    wfirst.scatter_(1, torch.where(wc, woc, torch.full_like(woc, Wm)), ii.expand(B, Um))
    wfirst = wfirst[:, :Wm]
    done = tt - torch.gather(start, 1, cof)
    left = torch.gather(dur, 1, cof) - done - 1
    return {"cof": cof, "start": start, "woc": woc, "wfirst": wfirst, "done": done, "left": left}


def pos_features(st, speaking):
    """Where a frame stands inside its letter -> 4 numbers per frame."""
    d, l = st["done"].float(), st["left"].float().clamp_min(0)
    t = speaking[:, None].float().expand_as(d)
    return torch.stack([torch.log1p(d) / 4, t * torch.log1p(l) / 4, t * d / (d + l + 1), t], -1)


def expected_duration(logits, tau, carry):
    """Length of a letter in frames = the expected value under softmax(logits / tau), rounded. `carry` hands the rounding
    rest to the next letter, so the whole sentence keeps its expected length. -> (frames, new carry)."""
    p = F.softmax(logits.double() / tau, -1)
    e = float((p * torch.arange(1, p.shape[-1] + 1, dtype=torch.float64, device=p.device)).sum())
    d = max(1, int(np.floor(e + carry + 0.5)))
    return d, carry + e - d


# ------------------------------------------------------------------ the model
class Speaker(nn.Module):
    def __init__(self, n_tts, n_ctc, d0=512, d2=384, blocks1=1, blocks2=2, dec0=("conv", "local", "conv", "local", "local")):
        """d0: width of the frame level · d2: width of the word level · blocks1 / blocks2: blocks of the letter level (in
        and out, each) and of the word level · dec0: the blocks that write the frames."""
        super().__init__()
        self.w_in = nn.Linear(8, d0)
        self.start_vec = nn.Parameter(torch.zeros(d0))
        self.lang0 = nn.Embedding(2, d0)
        self.enc0 = Stack(d0, ["conv", "conv", "local"])
        self.bnd = nn.Sequential(RMSNorm(d0), nn.Linear(d0, 2))
        self.char = CharEncoder(n_tts)
        self.null_text = nn.Parameter(torch.zeros(D_TEXT))
        self.pos = nn.Linear(4, d0)
        self.in1 = Proj(d0, D_TEXT)
        self.lang1 = nn.Embedding(2, D_TEXT)
        self.enc1 = Stack(D_TEXT, ["item"] * blocks1)
        self.in2 = Proj(D_TEXT, d2)
        self.top = Stack(d2, ["item"] * blocks2)
        self.out21 = Proj(d2, D_TEXT)
        self.dec1 = Stack(D_TEXT, ["item"] * blocks1)
        self.out10 = Proj(D_TEXT, d0)
        self.dec0 = Stack(d0, list(dec0))
        self.dur_in = Proj(D_TEXT, 256)
        self.dur_out = nn.Linear(256, MAX_DUR)
        self.norm = RMSNorm(d0)
        self.ctc = nn.Linear(d0, n_ctc)
        self.digits = DigitHeads(d0)
        self.cs = rope_cs(4000, HEAD, "cpu")

    @torch.no_grad()
    def speak(self, text, vocab, lang, tau=0.8, gen=None, dur="mean"):
        """Text -> (code numbers [T, 8], frames per letter). lang: 0 = Hindi, 1 = English. tau: sampling temperature.
        gen: a torch.Generator (the same seed gives the same frames). dur: "mean" = every letter gets its expected
        length; "sample" = the length is drawn at random."""
        assert dur in ("sample", "mean"), dur
        dev = self.start_vec.device
        chars = torch.tensor([vocab.enc_tts(text)], device=dev)
        U = chars.shape[1]
        if self.cs[0].shape[0] < MAX_DUR * U + 1:                    # the longest speech this text can become
            self.cs = rope_cs(MAX_DUR * U + 1, HEAD, dev)
        cs = self.cs
        lg = torch.tensor([lang], device=dev)
        e = self.char(chars, lg)[0]                                  # [U, 384]: every letter in its context
        w = word_index(tts_text(text))
        wfirst = np.concatenate([[True], w[1:] != w[:-1]])           # letter i starts a word
        S = {name: [{} for _ in getattr(self, name).blocks] for name in ("enc0", "enc1", "top", "dec1", "dec0")}
        t = 0; wi = 0; carry = 0.0
        out, durs = [], []
        prev = None; u = None
        for i in range(U):
            f = 0; d_i = None
            while d_i is None or f < d_i:
                x = self.start_vec[None] if prev is None else self.w_in(digit_values(prev)[None].to(self.w_in.weight.dtype))
                x = x + self.lang0(lg)
                h = self.enc0.step(x, S["enc0"], t, cs)              # frame level: what has been said so far
                if f == 0:                                           # first frame of letter i: letter and word level
                    a1 = self.enc1.step(self.in1(h) + e[i][None] + self.lang1(lg), S["enc1"], i, cs)
                    if wfirst[i]:
                        u = self.top.step(self.in2(a1), S["top"], wi, cs); wi += 1
                    s_i = self.dec1.step(a1 + self.out21(u), S["dec1"], i, cs)
                    add = self.out10(s_i)
                    dl = self.dur_out(torch.relu(self.dur_in(s_i)).square())[0]
                    if dur == "mean":
                        d_i, carry = expected_duration(dl, tau, carry)
                    else:
                        d_i = int(torch.multinomial(F.softmax(dl / tau, -1), 1, generator=gen)) + 1
                    durs.append(d_i)
                st = {"done": torch.tensor([[f]], device=dev), "left": torch.tensor([[d_i - f - 1]], device=dev)}
                pos = self.pos(pos_features(st, torch.tensor([True], device=dev)).to(self.pos.weight.dtype))[0]
                hd = self.dec0.step(h + add + pos, S["dec0"], t, cs)
                base = self.digits.base(self.norm(hd))[0]            # [8, 128]
                dig = torch.zeros(8, dtype=torch.long, device=dev)
                for k in range(4):                                   # the two groups in parallel, 4 steps
                    lgt = self.digits.logits(base, self.digits.cond(dig), which=[k, k + 4])
                    dig[[k, k + 4]] = torch.multinomial(F.softmax(lgt / tau, -1), 1, generator=gen)[:, 0]
                out.append(dig); prev = dig; f += 1; t += 1
        return torch.stack(out), durs

    @torch.no_grad()
    def listen(self, digits, lang):
        """Code numbers [T, 8] -> log-probabilities of the letters the model hears, per frame [T, letters]."""
        dev = digits.device
        T = digits.shape[0]
        lg = torch.tensor([lang], device=dev)
        flen = torch.tensor([T], device=dev)
        i = torch.arange(T, device=dev)
        ctx = {"rope": rope_cs(T, HEAD, dev), "local_mask": (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] < 64)}
        v = self.w_in(digit_values(digits[None]).to(self.w_in.weight.dtype))
        v = torch.cat([self.start_vec.expand(v.shape[0], 1, -1), v[:, :-1]], 1)   # frame t reads frame t - 1
        h = self.enc0(v + self.lang0(lg)[:, None], ctx)
        st = structure(*boundaries(self.bnd(h), flen), flen)
        n_letters = st["start"].shape[1]
        pos = self.pos(pos_features(st, torch.tensor([False], device=dev)).to(self.pos.weight.dtype))
        x1 = self.in1(gather(h, st["start"])) + self.null_text.expand(1, n_letters, -1) + self.lang1(lg)[:, None]
        a1 = self.enc1(x1, ctx)
        a2 = self.top(self.in2(gather(a1, st["wfirst"])), ctx)
        s = self.dec1(a1 + self.out21(gather(a2, st["woc"])), ctx)
        hd = self.dec0(h + gather(self.out10(s), st["cof"]) + pos, ctx)
        return F.log_softmax(self.ctc(self.norm(hd)), -1)[0]
