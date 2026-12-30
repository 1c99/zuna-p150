"""The fixed EEGMMIDB windows of this port (rule in docs/GATES.md section 2) and their model inputs."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import data

RUN = "R04"          # motor imagery, left / right fist
START_S = 30.0       # window start in the run, seconds
WINDOW_S = 5.0       # 40 coarse-time tokens per channel
N_DROP = 16          # channels to reconstruct, of 64
DEV_SUBJECTS = (1, 2, 3, 4)
GATE_SUBJECTS = (102, 103, 104, 105, 106, 107, 108, 109)  # rule of GATES.md 2.2, from the header survey


def root() -> Path:
    return Path(os.environ.get("ZUNA_EEGMMIDB") or Path.home() / "data/zuna-p150/eegmmidb")


@dataclass
class Window:
    subject: int
    names: list[str]
    signal: np.ndarray        # [64, 1280] normalised (model units)
    pos: np.ndarray           # [64, 3] m
    tokens: torch.Tensor      # [1, L, 32] clean
    enc_input: torch.Tensor   # [1, L, 32] dropped channels zeroed
    tok_idx: torch.Tensor     # [L, 4]
    chan: torch.Tensor        # [L]
    drop: list[int]
    noise: torch.Tensor       # [1, L, 32] initial sampler noise, already x 0.1
    layout: str               # key of data.LAYOUTS
    spline_pos: np.ndarray    # [64, 3] the input of spline.interpolate for this layout

    @property
    def key(self) -> str:
        return f"S{self.subject:03d}{RUN}@{START_S:g}s"


def drop_channels(subject: int) -> list[int]:
    return sorted(int(i) for i in np.random.default_rng(subject).choice(64, N_DROP, replace=False))


def noise_for(subject: int, L: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(1000 * subject + 1)
    return 0.1 * torch.randn(1, L, 32, generator=g)


def window(subject: int, base: Path | None = None, layout: str = data.DEFAULT_LAYOUT, elc=None) -> Window:
    p = (base or root()) / f"S{subject:03d}" / f"S{subject:03d}{RUN}.edf"
    labels, sfreq, x = data.read_edf(p)
    names = [data.clean_label(v) for v in labels]
    if len(names) != 64:
        raise ValueError(f"{p}: {len(names)} channels")
    x = data.highpass(data.resample(x, sfreq))
    a = int(round(START_S * data.SFREQ))
    seg = data.normalize_segment(x[:, a:a + int(WINDOW_S * data.SFREQ)])
    pos, spline_pos = data.LAYOUTS[layout](names, elc)
    tok, tok_idx, chan, _ = data.tokenize(seg, data.discretize(pos))
    drop = drop_channels(subject)
    enc = data.mask_channels(tok, chan, drop)
    return Window(subject, names, seg, pos, tok[None], enc[None], tok_idx, chan, drop,
                  noise_for(subject, tok.shape[0]), layout, spline_pos)


def nmse(truth: np.ndarray, pred: np.ndarray) -> float:
    """eeg_eval.compute_nmse: mean squared error over mean square of the truth."""
    return float(np.mean((truth - pred) ** 2) / np.mean(truth ** 2))
