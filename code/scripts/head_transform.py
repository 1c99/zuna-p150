"""The 3x4 head transform of the template layout (data.HEAD_TRANSFORM), computed both ways and checked against the
positions the layout check recorded. Reads no EEG and runs no model.

(a) fitted: the least-squares rotation and shift (Kabsch, scale 1) of the file positions / 1000 onto the recorded ones.
(b) built: MNE's head frame, `get_ras_to_neuromag_trans` (mne/transforms.py, the function `compute_native_head_t`
    calls for a montage in MRI coordinates) on the three fsaverage points of mne/data/fsaverage/fsaverage-fiducials.fif,
    which `_mgh_or_standard` (mne/channels/_standard_montage_utils.py) puts into colin27 montages. The points stay
    float32 as read, as in MNE. `--mne-python` names a Python with MNE; this script's own needs none.

Run with `--elc` of the MNE install that made the record, so nothing is downloaded."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from tt_zuna import data

MNE_SNIPPET = r"""
import hashlib, json, pathlib, mne, numpy as np
from mne.transforms import get_ras_to_neuromag_trans
fif = pathlib.Path(mne.__file__).parent / "data/fsaverage/fsaverage-fiducials.fif"
fids, frame = mne.io.read_fiducials(fif, verbose="ERROR")
by = {int(f["ident"]): np.asarray(f["r"]) for f in fids}   # 1 LPA, 2 nasion, 3 RPA
lpa, nasion, rpa = by[1], by[2], by[3]
trans = get_ras_to_neuromag_trans(nasion, lpa, rpa)
own = mne.channels.compute_native_head_t(mne.channels.make_standard_montage("standard_1020"))["trans"]
print(json.dumps({"mne": mne.__version__, "numpy": np.__version__, "fif_sha256": hashlib.sha256(fif.read_bytes()).hexdigest(),
                  "dtype": str(lpa.dtype), "lpa": [float(v) for v in lpa], "nasion": [float(v) for v in nasion],
                  "rpa": [float(v) for v in rpa], "trans": np.asarray(trans, np.float64).tolist(),
                  "equals_compute_native_head_t": bool(np.array_equal(trans, own))}))
"""


def fitted(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    a, b = src - src.mean(0), dst - dst.mean(0)
    u, _, vt = np.linalg.svd(a.T @ b)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return np.column_stack([r, dst.mean(0) - r @ src.mean(0)])


def score(m: np.ndarray, names, elc, rec: np.ndarray) -> dict:
    pos = data.template_positions(names, elc, transform=m)
    ref = rec.astype(np.float32)
    bins, ref_bins = data.discretize(pos), data.discretize(ref)
    return {"transform": [[repr(float(v)) for v in row] for row in m],
            "positions_equal_float32": int((pos == ref).all(axis=1).sum()), "positions_total": len(names),
            "bins_equal": int((bins == ref_bins).sum()), "bins_total": int(bins.size),
            "max_abs_difference_m": float(np.abs(pos.astype(np.float64) - rec).max()),
            "positions_sha256": data.positions_sha256(pos)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--elc", required=True)
    ap.add_argument("--positions", required=True, help="the recorded positions file (layout_positions.py)")
    ap.add_argument("--mne-python", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rec_file = Path(a.positions).read_bytes()
    rec = json.loads(rec_file)
    names, ref = rec["names"], np.array(rec["positions_m"])
    table = data.parse_elc(data.elc_bytes(a.elc).decode("latin-1"))
    src = np.stack([table[n] for n in names]) / 1000.0
    built = json.loads(subprocess.check_output([a.mne_python, "-I", "-c", MNE_SNIPPET], text=True))
    ways = {"a_fitted": fitted(src, ref), "b_built": np.array(built.pop("trans"))[:3, :]}
    res = {"elc_sha256": data.ELC_SHA256, "positions_file_sha256": hashlib.sha256(rec_file).hexdigest(),
           "mne_points": built, "ways": {k: score(m, names, a.elc, ref) for k, m in ways.items()}}
    passed = {k: v["positions_equal_float32"] == v["positions_total"] and v["bins_equal"] == v["bins_total"]
              for k, v in res["ways"].items()}
    res["control1_pass"] = passed
    res["shipped"] = "b_built" if passed["b_built"] else "a_fitted" if passed["a_fitted"] else None
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"shipped": res["shipped"], "control1_pass": passed, **{
        k: [v["positions_equal_float32"], v["bins_equal"], v["max_abs_difference_m"]] for k, v in res["ways"].items()}}))


if __name__ == "__main__":
    main()
