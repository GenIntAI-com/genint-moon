"""The decoder of GenInt Moon: code numbers -> sound (inference only).

Every 20 ms frame of 8 code numbers passes a stack of ternary blocks at 50 frames per second. An output layer writes a
loudness and a phase for each frequency of the frame, and overlapping frames are added into a 16 kHz waveform. Every block
looks only at earlier frames, so the sound can be produced while the speaking model is still writing.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ternary import RMSNorm, TernaryConv, TernaryLinear


class Block(nn.Module):
    """Causal depthwise ternary convolution over 7 frames + a ternary feed-forward part (squared ReLU), added to the input."""

    def __init__(self, d, mult, kernel=7):
        super().__init__()
        self.n1 = RMSNorm(d)
        self.dw = TernaryConv(d, d, kernel, groups=d)
        self.n2 = RMSNorm(d)
        self.up = TernaryLinear(d, mult * d)
        self.n3 = RMSNorm(mult * d)
        self.down = TernaryLinear(mult * d, d)

    def forward(self, x):   # [batch, frames, d]
        h = self.dw(self.n1(x).transpose(1, 2)).transpose(1, 2)
        return x + self.down(self.n3(torch.relu(self.up(self.n2(h))).square()))


class Decoder(nn.Module):
    def __init__(self, d=384, n_blocks=8, mult=3, n_fft=1280, hop=320):
        super().__init__()
        assert n_fft % hop == 0
        self.n_fft, self.hop = n_fft, hop
        self.inp = nn.Linear(8, d)
        self.blocks = nn.ModuleList(Block(d, mult) for _ in range(n_blocks))
        self.norm = RMSNorm(d)
        self.head = nn.Linear(d, 2 * (n_fft // 2 + 1))
        w = torch.hann_window(n_fft, periodic=True, dtype=torch.float64)
        self.register_buffer("window", w, persistent=False)
        self.gain = float(w.pow(2).reshape(n_fft // hop, hop).sum(0).mean())   # sum of the squared overlapping windows

    @torch.no_grad()
    def forward(self, digits):
        """Code numbers [frames, 8] (each 0..7) -> waveform [frames * hop]. The sound of a frame starts at sample
        frame * hop and is complete n_fft - hop samples later."""
        h = self.inp(((digits.float() - 4) / 4)[None].to(self.inp.weight.dtype))
        for b in self.blocks:
            h = b(h)
        m, p = self.head(self.norm(h)).float().chunk(2, dim=-1)    # log-loudness and phase per frequency
        frames = torch.fft.irfft(torch.polar(torch.exp(m.clamp(max=6.0)), p), n=self.n_fft, dim=-1)
        frames = frames * self.window.to(device=frames.device, dtype=frames.dtype)
        B, n, N = frames.shape
        y = F.fold(frames.transpose(1, 2), output_size=(1, (n - 1) * self.hop + N), kernel_size=(1, N),
                   stride=(1, self.hop)).reshape(B, -1)
        return (y[:, :n * self.hop] / self.gain)[0]


def soft_limit(y, db=-1.0, ceil=0.98):
    """Output limiter: samples below `db` dBFS pass unchanged; louder ones are bent smoothly so that |output| < `ceil`."""
    t = 10 ** (db / 20)
    a = y.abs()
    return torch.where(a > t, torch.sign(y) * (t + (ceil - t) * torch.tanh((a - t) / (ceil - t))), y)
