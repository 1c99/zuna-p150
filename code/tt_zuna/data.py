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
- Electrode positions come from one of two layouts (`LAYOUTS`). The default, "template", is MNE's standard_1020 in the
  head frame, the positions Zyphra's code gives a recording without any: MNE's colin27_1020.elc (downloaded once, or
  given with --elc) divided by 1000 and moved by one fixed rotation and shift, `HEAD_TRANSFORM`, with numpy only.
  "idealised" is `montage_1010`, a spherical 10-10 layout (BESA-style: Cz on top, the Fpz-T7-Oz-T8 ring on the
  equator, radius 0.095 m, MNE's default head radius), the input of the v0.1.0 record and the frozen gate. The model is
  position-conditioned, so the layout changes its input; it does not change any device-vs-CPU comparison (both see the
  same tensors).
"""

from __future__ import annotations

import hashlib
import os
import tempfile
import urllib.request
from pathlib import Path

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


# ---- template layout (MNE standard_1020, head frame) ------------------------------------------------------------------------
ELC_URL = ("https://raw.githubusercontent.com/mne-tools/mne-python/bf67729b805865b5bb0f2f97621e416278efd1b2/"
           "mne/channels/data/montages/colin27_1020.elc")  # tag v1.13.2; MNE-Python is BSD-3-Clause
ELC_SHA256 = "9936aa407862cc85f060e9f0c741f01cfbbd7e9ff5c75541a0622d1cb0b4d97e"
ELC_DIR = Path.home() / "data/zuna-p150/mne"
# Way (b) of code/scripts/head_transform.py (record v020/head_transform.json): MNE 1.13.2's head frame from the three
# fsaverage points of fsaverage-fiducials.fif, kept in float32 as MNE reads them. It reproduces the 64 recorded
# positions bit for bit in float32.
HEAD_TRANSFORM = np.array([
    [0.9999936819076538, 0.003551873844116926, 0.00020204810425639153, -0.0017627249525299085],
    [-0.003557568648830056, 0.9983891248703003, 0.0566258579492569, 0.03109435042779479],
    [-5.947367753833532e-07, -0.05662621930241585, 0.9983954429626465, 0.039597249076132754],
])
# The spline's centre for the template: the sphere origin MNE's fit_sphere_to_headshape gave for this montage (the
# layout-check record, packaging/evidence, layout.origin_m). The port does not repeat that iterative fit.
ORIGIN_M = np.array([-0.0007834481371181373, 0.015072014135837317, 0.044550073491097714])


class ElcError(Exception):
    """colin27_1020.elc is missing, could not be downloaded, or is not the pinned file."""


def _checked(raw: bytes, path) -> bytes:
    got = hashlib.sha256(raw).hexdigest()
    if got != ELC_SHA256:
        raise ElcError(f"{path}: sha256 {got}, expected {ELC_SHA256}")
    return raw


def elc_bytes(elc=None) -> bytes:
    """The bytes of colin27_1020.elc with the pinned sha256. With `elc` the local copy is read and nothing is downloaded.
    Without it the file is ELC_DIR/colin27_1020.elc, downloaded once and never overwritten."""
    path = Path(elc) if elc is not None else ELC_DIR / "colin27_1020.elc"
    if path.exists():
        return _checked(path.read_bytes(), path)
    if elc is not None:
        raise ElcError(f"{path}: no such file")
    try:
        with urllib.request.urlopen(ELC_URL, timeout=60) as r:
            raw = r.read()
    except OSError as e:
        raise ElcError(f"cannot download {ELC_URL} (sha256 {ELC_SHA256}): {e}; give a local copy with --elc") from e
    _checked(raw, ELC_URL)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name, suffix=".partial", delete=False) as f:
        f.write(raw)
    os.chmod(f.name, 0o644)
    os.replace(f.name, path)
    return raw


def parse_elc(text: str) -> dict[str, np.ndarray]:
    """Label (upper case) -> position in the file's unit (mm) of an ASA .elc file."""
    lines = text.splitlines()
    a, b = lines.index("Positions"), lines.index("Labels")
    pos = [[float(v) for v in line.split()] for line in lines[a + 1:b]]
    labels = [line.strip().upper() for line in lines[b + 1:] if line.strip()]
    if len(labels) != len(pos) or len(set(labels)) != len(labels):
        raise ElcError(f"colin27_1020.elc: {len(pos)} positions, {len(labels)} labels, {len(set(labels))} distinct")
    return {k: np.array(v, dtype=np.float64) for k, v in zip(labels, pos)}


def template_positions(names, elc=None, transform=None) -> np.ndarray:
    """[C, 3] float32 m in MNE's head frame, matched by name without regard to case. Element-wise float64 arithmetic
    (no BLAS), then one cast. `transform` (3x4) is for head_transform.py; the default is HEAD_TRANSFORM."""
    table = parse_elc(elc_bytes(elc).decode("latin-1"))
    missing = [n for n in names if n.upper() not in table]
    if missing:
        raise KeyError(f"no template position for {missing[0]!r}; use layout=\"idealised\"")
    p = np.stack([table[n.upper()] for n in names]) / 1000.0
    m = np.asarray(HEAD_TRANSFORM if transform is None else transform, dtype=np.float64)
    x, y, z = p[:, 0], p[:, 1], p[:, 2]
    return np.stack([m[i, 0] * x + m[i, 1] * y + m[i, 2] * z + m[i, 3] for i in range(3)], axis=1).astype(np.float32)


def positions_sha256(pos: np.ndarray) -> str:
    """sha256 of the rows of `pos` as little-endian float32, in the order given (a window's EDF channel order)."""
    return hashlib.sha256(np.ascontiguousarray(pos, dtype="<f4").tobytes()).hexdigest()


# ---- layouts ------------------------------------------------------------------------------------------------------------
def _template(names, elc):
    pos = template_positions(names, elc)
    return pos, pos - ORIGIN_M  # float32 - float64 = float64, as layout_check.py computed the spline input


def _idealised(names, elc):
    pos = montage_1010(names)
    return pos, pos


LAYOUTS = {"template": _template, "idealised": _idealised}  # (names, elc) -> (pos, spline_pos)
DEFAULT_LAYOUT = "template"
LAYOUT_HELP = ("electrode positions. template (default) is MNE's standard_1020 in the head frame, the positions Zyphra's "
               "code gives a recording without any. It reads MNE's colin27_1020.elc, downloaded once, or the copy given "
               "with --elc. idealised is the v0.1.0 sphere, the input of the frozen gate.")


def layout_dir(folder, layout: str) -> Path:
    """Where the development cache of `layout` lives: `folder` for idealised, as v0.1.0 wrote it, else a subfolder, so
    one layout's tensors are never read or overwritten as another's."""
    return Path(folder) if layout == "idealised" else Path(folder) / layout


def add_layout_args(ap) -> None:
    ap.add_argument("--layout", choices=sorted(LAYOUTS), default=DEFAULT_LAYOUT, help=LAYOUT_HELP)
    ap.add_argument("--elc", help="local copy of colin27_1020.elc (the template layout; nothing is downloaded)")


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
