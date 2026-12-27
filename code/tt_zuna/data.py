"""EEG input of ZUNA1.1: EDF reading, electrode positions, the upstream preprocessing and the token layout.

What follows upstream (Zyphra/zuna c7b01952, EEGDataset_v4 + config_infer_fif.yaml + eeg_eval.make_batch_iterator):
- resample to 256 Hz, 0.5 Hz high-pass (FIR), per segment: average reference, z-score per channel, divide by
  data_norm = 10, clip to +/-1;
- 32-sample tokens (0.125 s), "A" order (all channels of coarse time 0, then of coarse time 1, ...);
- positions discretised into 100 bins over [-0.12, 0.12] m per axis ("twelves"); tok_idx = {x, y, z, t_coarse};
- tokens to reconstruct are zeroed in the encoder input.

What differs, because MNE was not installed on the test PC when this was written (MNE-Python 1.13.2 was
installed there on 2026-12-25; this code does not use it):
- EDF is read by `read_edf` below, not by MNE.
- Resampling is scipy's FFT resampling of the whole run (MNE's default method is also FFT-based); the high-pass is a
  scipy FIR with MNE's default design for l_freq = 0.5 Hz (Hamming window, 0.5 Hz transition band, cutoff 0.25 Hz,
  length 3.3 / 0.5 s), applied once with its delay removed.
- Electrode positions come from `montage_1010`, an idealised spherical 10-10 layout (BESA-style: Cz on top, the
  Fpz-T7-Oz-T8 ring on the equator, radius 0.095 m, MNE's default head radius), not from MNE's standard_1005
  template head. The model is position-conditioned, so this changes its input; it does not change any device-vs-CPU
  comparison (both see the same tensors).
"""

from __future__ import annotations

import numpy as np
import torch

SFREQ = 256
TF = 32               # samples per token
DATA_NORM = 10.0
DATA_CLIP = 1.0
NUM_BINS = 100
XYZ_EXTREME = 0.12
HEAD_RADIUS = 0.095


# ---- EDF ---------------------------------------------------------------------------------------------------------------
def read_edf(path) -> tuple[list[str], float, np.ndarray]:
    """Minimal EDF/EDF+ reader: (labels, sfreq, data [C, N] in physical units). Annotation signals are skipped; all
    kept signals must share one sampling rate."""
    with open(path, "rb") as f:
        head = f.read(256)
        n_rec = int(head[236:244])
        rec_dur = float(head[244:252])
        ns = int(head[252:256])
        h = f.read(256 * ns)
        raw = np.frombuffer(f.read(), dtype="<i2")

    def field(off: int, width: int) -> list[str]:
        """Per-signal header field: all signals' values stored one after another from byte off * ns."""
        base = off * ns
        return [h[base + i * width: base + (i + 1) * width].decode("latin-1").strip() for i in range(ns)]

    labels = field(0, 16)
    pmin, pmax, dmin, dmax = (np.array([float(v) for v in field(off, 8)]) for off in (104, 112, 120, 128))
    nsamp = np.array([int(v) for v in field(216, 8)])
    rec = int(nsamp.sum())
    n_rec = min(n_rec, raw.size // rec) if n_rec > 0 else raw.size // rec
    raw = raw[: n_rec * rec].reshape(n_rec, rec)
    keep = [i for i, lab in enumerate(labels) if "annotation" not in lab.lower()]
    if len({int(nsamp[i]) for i in keep}) != 1:
        raise ValueError(f"{path}: mixed sampling rates")
    starts = np.concatenate([[0], np.cumsum(nsamp)])
    out = np.empty((len(keep), n_rec * int(nsamp[keep[0]])), dtype=np.float64)
    for j, i in enumerate(keep):
        d = raw[:, starts[i]:starts[i + 1]].reshape(-1).astype(np.float64)
        gain = (pmax[i] - pmin[i]) / (dmax[i] - dmin[i])
        out[j] = (d - dmin[i]) * gain + pmin[i]
    return [labels[i] for i in keep], float(nsamp[keep[0]]) / rec_dur, out


def clean_label(lab: str) -> str:
    """EEGMMIDB labels carry trailing dots ('Fc5.', 'Cz..'); return the 10-10 name in upper case."""
    return lab.strip().rstrip(".").upper()


# ---- positions -----------------------------------------------------------------------------------------------------------
def _sph(az_deg: float, el_deg: float, r: float = HEAD_RADIUS) -> np.ndarray:
    a, e = np.radians(az_deg), np.radians(el_deg)
    return r * np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])


def _arc(a: np.ndarray, b: np.ndarray, frac: float) -> np.ndarray:
    """Point at `frac` of the way from a to b along the circle through a, b and the mirror of a (a row of the 10-10
    system: the circle where the plane through the left end, the midline point and the right end cuts the sphere).
    With a and its mirror symmetric about the midline plane, that plane holds a, b and mirror(a)."""
    m = a * np.array([-1.0, 1.0, 1.0])
    n = np.cross(b - a, m - a)
    n /= np.linalg.norm(n)
    c = n * float(n @ a)  # the circle's centre: the sphere centre projected on the plane
    v, w = a - c, b - c
    phi = np.arccos(np.clip(v @ w / (np.linalg.norm(v) * np.linalg.norm(w)), -1.0, 1.0))
    if phi < 1e-9:
        return a.copy()
    return c + (np.sin((1 - frac) * phi) * v + np.sin(frac * phi) * w) / np.sin(phi)


# 10% ring on the equator: azimuth (deg, x right, y front) of the left-hemisphere ring points; right = 180 - az
_RING_LEFT = {"FP1": 108, "AF7": 126, "F7": 144, "FT7": 162, "T7": 180, "TP7": 198, "P7": 216, "PO7": 234, "O1": 252}
# rows: (row prefix, its left ring point, elevation of its midline point, front (+1) or back (-1))
_ROWS = {"AF": ("AF7", 22.5, 1), "F": ("F7", 45.0, 1), "FC": ("FT7", 67.5, 1), "C": ("T7", 90.0, 1),
         "CP": ("TP7", 67.5, -1), "P": ("P7", 45.0, -1), "PO": ("PO7", 22.5, -1)}
_FRAC = {"5": 0.25, "3": 0.5, "1": 0.75, "2": 0.75, "4": 0.5, "6": 0.25}


def _midline(el: float, sign: int) -> np.ndarray:
    return _sph(90.0 if sign > 0 else 270.0, el) if el < 90 else _sph(0.0, 90.0)


def position_1010(name: str) -> np.ndarray:
    """Idealised spherical position (m) of a 10-10 electrode name (upper case)."""
    n = name.upper()
    if n in _RING_LEFT:
        return _sph(_RING_LEFT[n], 0.0)
    right = {"FP2": "FP1", "AF8": "AF7", "F8": "F7", "FT8": "FT7", "T8": "T7", "TP8": "TP7", "P8": "P7",
             "PO8": "PO7", "O2": "O1"}
    if n in right:
        return _sph(180.0 - _RING_LEFT[right[n]], 0.0)
    fixed = {"FPZ": _sph(90.0, 0.0), "OZ": _sph(270.0, 0.0), "NZ": _sph(90.0, -22.5), "IZ": _sph(270.0, -22.5),
             "T9": _sph(180.0, -22.5), "T10": _sph(0.0, -22.5)}
    if n in fixed:
        return fixed[n]
    for prefix in sorted(_ROWS, key=len, reverse=True):
        if n.startswith(prefix):
            rest = n[len(prefix):]
            ring, el, sign = _ROWS[prefix]
            mid = _midline(el, sign)
            if rest == "Z":
                return mid
            if rest in _FRAC:
                left = _sph(_RING_LEFT[ring], 0.0)
                p = _arc(left, mid, _FRAC[rest])
                return p if int(rest) % 2 == 1 else p * np.array([-1.0, 1.0, 1.0])
            break
    raise KeyError(f"no 10-10 position for {name!r}")


def montage_1010(names: list[str]) -> np.ndarray:
    return np.stack([position_1010(n) for n in names]).astype(np.float32)


def discretize(pos: np.ndarray) -> np.ndarray:
    """eeg_data.discretize_chan_pos with the 'twelves' extremes and 100 bins."""
    norm = (torch.from_numpy(pos).float() + XYZ_EXTREME) / (2 * XYZ_EXTREME)
    return torch.clamp((norm * NUM_BINS).long(), 0, NUM_BINS - 1).numpy()


# ---- signal processing ---------------------------------------------------------------------------------------------------
def resample(x: np.ndarray, sfreq: float, target: int = SFREQ) -> np.ndarray:
    from scipy.signal import resample as fft_resample

    n = int(round(x.shape[1] * target / sfreq))
    return fft_resample(x, n, axis=1)


def highpass(x: np.ndarray, l_freq: float = 0.5, sfreq: int = SFREQ) -> np.ndarray:
    """MNE's default FIR high-pass design (firwin, Hamming, l_trans_bandwidth = min(max(0.25 l_freq, 2), l_freq),
    length 3.3 / transition s, odd), zero phase by removing the group delay; edges padded by reflection."""
    from scipy.signal import firwin, oaconvolve

    trans = min(max(0.25 * l_freq, 2.0), l_freq)
    n = int(round(3.3 / trans * sfreq))
    n += 1 - n % 2
    h = firwin(n, l_freq - trans / 2, pass_zero=False, window="hamming", fs=sfreq)
    pad = n // 2
    xp = np.pad(x, ((0, 0), (pad, pad)), mode="reflect")
    return oaconvolve(xp, h[None, :], mode="same", axes=1)[:, pad:-pad]


def normalize_segment(seg: np.ndarray) -> np.ndarray:
    """Average reference, z-score per channel, / data_norm, clip (upstream v4 + make_batch_iterator)."""
    s = seg.astype(np.float32)
    s = s - s.mean(axis=0, keepdims=True)
    s = (s - s.mean(axis=1, keepdims=True)) / (s.std(axis=1, keepdims=True) + 1e-6)
    return np.clip(s / DATA_NORM, -DATA_CLIP, DATA_CLIP)


# ---- tokens --------------------------------------------------------------------------------------------------------------
def tokenize(seg: np.ndarray, pos_discrete: np.ndarray):
    """seg [C, T] (T a multiple of 32) -> tokens [L, 32], tok_idx [L, 4], chan_id [L], t_coarse [L]; order "A":
    token l = (coarse time l // C, channel l % C)."""
    C, T = seg.shape
    tc = T // TF
    tokens = seg.reshape(C, tc, TF).transpose(1, 0, 2).reshape(C * tc, TF)
    chan = np.tile(np.arange(C), tc)
    tco = np.repeat(np.arange(tc), C)
    tok_idx = np.concatenate([pos_discrete[chan], tco[:, None]], axis=1)
    return (torch.from_numpy(np.ascontiguousarray(tokens)).float(), torch.from_numpy(tok_idx).long(),
            torch.from_numpy(chan).long(), torch.from_numpy(tco).long())


def untokenize(tokens: torch.Tensor, C: int) -> np.ndarray:
    """[L, 32] (order "A") -> [C, T]."""
    L = tokens.shape[-2]
    tc = L // C
    return tokens.reshape(tc, C, TF).permute(1, 0, 2).reshape(C, tc * TF).cpu().numpy()


def mask_channels(tokens: torch.Tensor, chan: torch.Tensor, drop: list[int]) -> torch.Tensor:
    """Encoder input: the tokens of the dropped channels zeroed (EEGProcessor.process)."""
    out = tokens.clone()
    out[torch.isin(chan, torch.tensor(drop, dtype=torch.long))] = 0.0
    return out
