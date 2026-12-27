"""Spherical-spline interpolation (Perrin et al. 1989): this port's version of the baseline ZUNA's paper compares with.

Adapted from MNE-Python's `_calc_g` and `_make_interpolation_matrix` (mne/channels/interpolation.py; BSD-3-Clause,
Copyright the MNE-Python authors; the licence is quoted in NOTICE): the same stiffness m = 4, the same 1e-5 ridge on the
diagonal and the constant term solved with the weights. Changed: 7 Legendre terms where MNE's default is 50, the cosines
clipped to [-1, 1], and `interpolate`, which replaces the dropped channels. MNE itself is not used: it was not installed
on the test PC when this was written.
The positions are projected on the unit sphere about the origin (the montage of `data.montage_1010` is a sphere about
it).
"""

from __future__ import annotations

import numpy as np
from numpy.polynomial import legendre


def _calc_g(cosang: np.ndarray, stiffness: int = 4, n_terms: int = 7) -> np.ndarray:
    n = np.arange(1, n_terms + 1)
    coef = np.concatenate([[0.0], (2 * n + 1) / (n * (n + 1)) ** stiffness / (4 * np.pi)])
    return legendre.legval(cosang, coef)


def interpolation_matrix(pos_from: np.ndarray, pos_to: np.ndarray, alpha: float = 1e-5) -> np.ndarray:
    """[n_to, n_from] weights: values at pos_to = W @ values at pos_from."""
    a = pos_from / np.linalg.norm(pos_from, axis=1, keepdims=True)
    b = pos_to / np.linalg.norm(pos_to, axis=1, keepdims=True)
    g_from = _calc_g(np.clip(a @ a.T, -1, 1))
    g_to = _calc_g(np.clip(b @ a.T, -1, 1))
    g_from.flat[:: len(a) + 1] += alpha
    n = len(a)
    C = np.block([[g_from, np.ones((n, 1))], [np.ones((1, n)), np.zeros((1, 1))]])
    c_inv = np.linalg.pinv(C)
    return np.hstack([g_to, np.ones((len(b), 1))]) @ c_inv[:, :-1]


def interpolate(signal: np.ndarray, pos: np.ndarray, drop: list[int]) -> np.ndarray:
    """signal [C, T]: the dropped channels replaced by the spline of the kept ones."""
    keep = [i for i in range(len(pos)) if i not in set(drop)]
    out = signal.copy()
    out[drop] = interpolation_matrix(pos[keep], pos[drop]) @ signal[keep]
    return out
