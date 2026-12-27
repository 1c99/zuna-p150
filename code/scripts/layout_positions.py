"""Electrode positions for the layout check (docs/PREREG_LAYOUT.md), made with MNE. No EEG is read and no model runs.

Positions: what Zyphra's loader gives the model for a recording without positions, i.e. set_montage("standard_1020")
and ch["loc"][:3] (MNE head frame, metres). The 50-term spline matrix of each window is MNE's own interpolate_bads
(all defaults, origin "auto") applied to an identity signal, so that data[dropped] = matrix @ data[kept].

Needs mne and numpy only (run with a Python that has MNE; the model is run by layout_check.py)."""
import argparse
import hashlib
import json
from pathlib import Path

import mne
import numpy as np

MONTAGE = "standard_1020"
NAMES = ("FC5 FC3 FC1 FCZ FC2 FC4 FC6 C5 C3 C1 CZ C2 C4 C6 CP5 CP3 CP1 CPZ CP2 CP4 CP6 FP1 FPZ FP2 AF7 AF3 AFZ AF4 "
         "AF8 F7 F5 F3 F1 FZ F2 F4 F6 F8 FT7 FT8 T7 T8 T9 T10 TP7 TP8 P7 P5 P3 P1 PZ P2 P4 P6 P8 PO7 PO3 POZ PO4 PO8 "
         "O1 OZ O2 IZ").split()   # the 64 EEGMMIDB channels in file order (layout_check.py asserts it)
SUBJECTS = (1, 2, 3, 4, 102, 103, 104, 105, 106, 107, 108, 109)


def raw_with_montage(data: np.ndarray) -> "mne.io.RawArray":
    raw = mne.io.RawArray(data, mne.create_info(NAMES, 256.0, "eeg"), verbose="ERROR")
    raw.set_montage(MONTAGE, on_missing="raise", match_case=False, verbose="ERROR")
    return raw


ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a = ap.parse_args()
pos = np.array([c["loc"][:3] for c in raw_with_montage(np.zeros((64, 1))).info["chs"]])
assert np.isfinite(pos).all()
matrices = {}
for s in SUBJECTS:
    drop = sorted(int(i) for i in np.random.default_rng(s).choice(64, 16, replace=False))
    keep = [i for i in range(64) if i not in drop]
    raw = raw_with_montage(np.eye(64))
    raw.info["bads"] = [NAMES[i] for i in drop]
    raw.interpolate_bads(reset_bads=False, verbose="ERROR")
    out = raw.get_data()
    assert np.array_equal(out[keep], np.eye(64)[keep])
    matrices[str(s)] = {"drop": drop, "matrix": out[np.ix_(drop, keep)].tolist()}
_, origin, _ = mne.bem.fit_sphere_to_headshape(raw_with_montage(np.zeros((64, 1))).info, units="m", verbose="ERROR")
elc = Path(mne.__file__).parent / "channels/data/montages/colin27_1020.elc"
outside = [NAMES[i] for i in range(64) if (np.abs(pos[i]) > 0.12).any()]
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
Path(a.out).write_text(json.dumps({
    "montage": MONTAGE, "coord_frame": "head", "mne": mne.__version__, "numpy": np.__version__,
    "montage_file": elc.name, "montage_file_sha256": hashlib.sha256(elc.read_bytes()).hexdigest(),
    "names": NAMES, "positions_m": pos.tolist(), "origin_m": np.asarray(origin).tolist(),
    "outside_0.12m": outside, "spline50": matrices}))
print(json.dumps({"mne": mne.__version__, "origin_m": np.round(origin, 5).tolist(), "outside_0.12m": outside,
                  "sha256": hashlib.sha256(Path(a.out).read_bytes()).hexdigest()}))
