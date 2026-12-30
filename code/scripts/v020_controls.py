"""The two controls of docs/PREREG_V020_DEVICE.md section 2.7, on the CPU before any reference is made. No model runs.

Control 1: the template inputs of the 12 windows are the layout check's. Control 2: the inputs of the 8 gate windows
with the idealised layout are the v0.1.0 record's. Inputs are compared bit for bit, the spline NMSE within 1e-12.
Writes a JSON with every difference and exits 1 unless both controls pass."""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

from tt_zuna import data, samples, spline

REPO = Path(__file__).resolve().parents[2]
PREREG = REPO / "docs/PREREG_V020_DEVICE.md"
EV = REPO / "packaging/evidence/p150/wavefive-r7-9700x/"
NMSE_TOL = 1e-12


def constants(prereg: Path = PREREG) -> dict:
    return json.loads(re.search(r"### 2\.10.*?```json\n(.*?)```", prereg.read_text(), re.S).group(1))


def spline_nmse(w) -> float:
    return samples.nmse(w.signal[w.drop], spline.interpolate(w.signal, w.spline_pos, w.drop)[w.drop])


def _bins_equal(w, ref: np.ndarray) -> dict:
    """The position bins of every token against those of `ref` (64 x 3 positions, the window's channel order)."""
    want = data.discretize(ref)[w.chan.numpy()]
    got = w.tok_idx[:, :3].numpy()
    first = len(w.names)  # order "A": the first coarse time holds each channel once
    return {"bins_equal": int((got[:first] == want[:first]).sum()), "bins_total": int(want[:first].size),
            "all_tokens_equal": bool(np.array_equal(got, want))}


def control1(w, positions: dict, record: dict, positions_sha256: str) -> dict:
    """One template window against the recorded positions file and the layout-check record."""
    ref = np.array(positions["positions_m"], dtype=np.float32)
    origin = np.array(positions["origin_m"], dtype=np.float64)
    nmse = spline_nmse(w)
    want = next(r for r in record["windows"] if r["window"] == w.key)["spline7"]["nmse_dropped"]
    spline_want = ref.astype(np.float64) - origin
    out = {"window": w.key,
           "names_equal": [n.upper() for n in w.names] == [n.upper() for n in positions["names"]],
           "positions_equal_float32": int((w.pos == ref).all(axis=1).sum()),
           "positions_bitwise": bool(w.pos.dtype == np.float32 and w.pos.tobytes() == ref.tobytes()),
           **_bins_equal(w, ref),
           "spline_pos_bitwise": bool(w.spline_pos.dtype == np.float64
                                      and w.spline_pos.tobytes() == spline_want.tobytes()),
           "positions_sha256": data.positions_sha256(w.pos),
           "spline_nmse": nmse, "spline_nmse_record": want, "spline_nmse_difference": nmse - want}
    out["passed"] = bool(out["names_equal"] and out["positions_bitwise"] and out["all_tokens_equal"]
                         and out["spline_pos_bitwise"] and out["positions_sha256"] == positions_sha256
                         and abs(nmse - want) <= NMSE_TOL)
    return out


def control2(w, record: dict) -> dict:
    """One idealised window against montage_1010 and the recorded spline NMSE of m3_gate.json."""
    ref = data.montage_1010(w.names)
    nmse = spline_nmse(w)
    want = record["recon"][w.key]["spline"]
    out = {"window": w.key,
           "positions_bitwise": bool(w.pos.dtype == np.float32 and w.pos.tobytes() == ref.tobytes()),
           **_bins_equal(w, ref),
           "spline_nmse": nmse, "spline_nmse_record": want, "spline_nmse_difference": nmse - want}
    out["passed"] = bool(out["positions_bitwise"] and out["all_tokens_equal"] and abs(nmse - want) <= NMSE_TOL)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--elc", help="local copy of colin27_1020.elc; nothing is downloaded")
    ap.add_argument("--positions", required=True, help="the recorded positions file of the layout check")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    c = constants()
    raw = Path(a.positions).read_bytes()
    got = hashlib.sha256(raw).hexdigest()
    res = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "positions_file_sha256": got,
           "positions_file_ok": got == c["positions_file_sha256"], "control1": [], "control2": []}
    if res["positions_file_ok"]:
        positions = json.loads(raw)
        layout = json.loads((EV / "m1/layout_check.json").read_text())
        gate_record = json.loads((EV / "m3/m3_gate.json").read_text())
        for s in c["subjects"]:
            w = samples.window(s, layout="template", elc=a.elc)
            res["control1"].append(control1(w, positions, layout, c["positions_sha256"]))
        for s in samples.GATE_SUBJECTS:
            res["control2"].append(control2(samples.window(s, layout="idealised"), gate_record))
    n1, n2 = (sum(r["passed"] for r in res[k]) for k in ("control1", "control2"))
    res["control1_passed"], res["control2_passed"] = f"{n1}/{len(c['subjects'])}", f"{n2}/{len(samples.GATE_SUBJECTS)}"
    res["both_controls_passed"] = n1 == len(c["subjects"]) and n2 == len(samples.GATE_SUBJECTS)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "x") as f:
        f.write(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: res[k] for k in ("positions_file_ok", "control1_passed", "control2_passed",
                                          "both_controls_passed")}))
    return 0 if res["both_controls_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
