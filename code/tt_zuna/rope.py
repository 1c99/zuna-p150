"""4D RoPE in the form the device uses.

Upstream rotates interleaved pairs (2j, 2j+1) of each 64-wide head, pair j taking the angle pos[axis(j)] * freq(j)
with axis(j) = j // 8 over {x, y, z, t_coarse} and freq(j) = theta^(-2 (j % 8) / 16). The device rotates halves
instead (x * cos + rotate_half(x) * sin, rotate_half(x) = [-x2, x1]): the q and k projection rows of every head are
permuted so that pair j's two elements land at j and j + 32. q and k get the same permutation, so q . k and the
attention are unchanged; the per-head RMS norm weights are permuted with them (its mean is order-free). v and the
output projection are not touched.
"""

from __future__ import annotations

import torch

HEAD_DIM = 64
AXES = 4


def head_perm(hd: int = HEAD_DIM) -> torch.Tensor:
    """new index i <- old index perm[i]: first the even (real) elements of all pairs, then the odd ones."""
    return torch.cat([torch.arange(0, hd, 2), torch.arange(1, hd, 2)])


def permute_qk_rows(w: torch.Tensor, n_heads: int, hd: int = HEAD_DIM) -> torch.Tensor:
    """w [n_heads * hd, in] (torch Linear weight of wq or wk) with every head's rows in the half-split order."""
    p = head_perm(hd)
    return w.reshape(n_heads, hd, -1)[:, p].reshape(n_heads * hd, -1)


def angles(tok_idx: torch.Tensor, theta: float = 10000.0, hd: int = HEAD_DIM) -> torch.Tensor:
    """tok_idx [S, 4] -> [S, hd / 2] angle of every pair (fp32), the same numbers as precompute_freqs_cis."""
    per = hd // AXES
    freqs = 1.0 / (theta ** (torch.arange(0, per, 2)[: per // 2].float() / per))  # [8]
    return torch.cat([torch.outer(tok_idx[:, a].float(), freqs) for a in range(AXES)], dim=1)


def cos_sin(tok_idx: torch.Tensor, theta: float = 10000.0, hd: int = HEAD_DIM):
    """[S, hd] cos and sin tables of the half-split form."""
    ang = angles(tok_idx, theta, hd)
    c, s = ang.cos(), ang.sin()
    return torch.cat([c, c], dim=1), torch.cat([s, s], dim=1)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], dim=-1)


def apply_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [..., S, hd] in the half-split order."""
    return x * cos + rotate_half(x) * sin
