"""Ternary layers as they are stored and run.

A ternary weight matrix is  scale * T,  where every entry of T is -1, 0 or +1 and there is one 32-bit scale per output row.
On disk the entries of T are packed five to a byte (3^5 = 243 fits into 256), which is 1.6 bits per weight. The scales and the
few tensors that are not ternary are stored as 32-bit floats.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

TRITS, SCALE = ".__trits", ".__scale"
_POW3 = torch.tensor([1, 3, 9, 27, 81], dtype=torch.int32)


class TernaryLinear(nn.Linear):
    """A linear layer without bias whose weight is scale * T."""

    def __init__(self, n_in, n_out):
        super().__init__(n_in, n_out, bias=False)


class TernaryConv(nn.Conv1d):
    """A causal 1-D convolution over [batch, channels, time] whose weight is scale * T. It pads on the left only, so an
    output never depends on a later input."""

    def __init__(self, c_in, c_out, kernel, groups=1):
        super().__init__(c_in, c_out, kernel, groups=groups, bias=False)
        self.left = kernel - 1

    def forward(self, x):
        return F.conv1d(F.pad(x, (self.left, 0)), self.weight, None, 1, 0, 1, self.groups)


class RMSNorm(nn.Module):
    """Divides by the root mean square over the last dimension and multiplies by a learned gain."""

    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.g = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.g


def unpack_trits(packed, n):
    """uint8 [ceil(n / 5)] -> the first n entries of T, each -1, 0 or +1."""
    if packed.numel() != (n + 4) // 5 or (packed.numel() and int(packed.max()) > 242):
        raise ValueError("a packed weight tensor has the wrong length or holds a byte above 242")
    v = packed.to(torch.int32).unsqueeze(1)
    return ((v // _POW3) % 3).reshape(-1)[:n] - 1


def load_packed(model, path, prefix=""):
    """Fill `model` from a packed .npz file and switch it to evaluation mode. A tensor stored as <name>.__trits and
    <name>.__scale is ternary; every other tensor is stored as it is. `prefix` is put before the model's tensor names."""
    new = {}
    with np.load(path, allow_pickle=False) as z:
        for k, v in model.state_dict().items():
            name = prefix + k
            if name + TRITS in z.files:
                T = unpack_trits(torch.from_numpy(z[name + TRITS]), v.numel()).reshape(v.shape).to(v.dtype)
                new[k] = torch.from_numpy(z[name + SCALE]) * T
            else:
                new[k] = torch.from_numpy(np.asarray(z[name])).to(v.dtype).reshape(v.shape)
    model.load_state_dict(new)
    return model.eval()
