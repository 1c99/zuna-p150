"""The two controls of code/scripts/v020_controls.py on synthetic windows and records: they pass on matching inputs and
each difference fails them. No EEG, no real .elc."""

import runpy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tt_zuna import data

REPO = Path(__file__).resolve().parents[3]
C = runpy.run_path(str(REPO / "code/scripts/v020_controls.py"))
NAMES = "FC5 FC3 FC1 FCZ FC2 FC4 FC6 C5 C3 C1 CZ C2 C4 C6 CP5 CP3".split()
DROP = [1, 4, 9]
ORIGIN = [-0.001, 0.015, 0.045]


def _window(pos, spline_pos):
    rng = np.random.default_rng(0)
    signal = rng.standard_normal((len(NAMES), 64)).astype(np.float32)
    tok, tok_idx, chan, _ = data.tokenize(signal, data.discretize(pos))
    return SimpleNamespace(key="S001R04@30s", names=NAMES, pos=pos, spline_pos=spline_pos, signal=signal, drop=DROP,
                           tok_idx=tok_idx, chan=chan)


def _template():
    ref = data.montage_1010(NAMES) * np.float32(0.9)
    positions = {"names": NAMES, "positions_m": ref.astype(np.float64).tolist(), "origin_m": ORIGIN}
    w = _window(ref, ref - np.array(ORIGIN))
    record = {"windows": [{"window": w.key, "spline7": {"nmse_dropped": C["spline_nmse"](w)}}]}
    return w, positions, record, data.positions_sha256(ref)


def test_control1_passes_on_matching_inputs():
    w, positions, record, sha = _template()
    got = C["control1"](w, positions, record, sha)
    assert got["passed"] and got["positions_equal_float32"] == len(NAMES)
    assert got["bins_equal"] == got["bins_total"] == 3 * len(NAMES)


@pytest.mark.parametrize("change", ["one_ulp", "bins", "names", "spline_dtype", "nmse", "sha"])
def test_control1_fails_on_each_difference(change):
    w, positions, record, sha = _template()
    if change == "one_ulp":
        pos = w.pos.copy()
        pos[0, 0] = np.nextafter(pos[0, 0], np.float32(1))
        w.pos = pos
        sha = data.positions_sha256(pos)
    elif change == "bins":
        w.tok_idx = w.tok_idx.clone()
        w.tok_idx[-1, 0] = (w.tok_idx[-1, 0] + 1) % data.NUM_BINS
    elif change == "names":
        positions["names"] = NAMES[::-1]
    elif change == "spline_dtype":
        w.spline_pos = w.spline_pos.astype(np.float32)
    elif change == "nmse":
        record["windows"][0]["spline7"]["nmse_dropped"] += 1e-9
    else:
        sha = "0" * 64
    assert not C["control1"](w, positions, record, sha)["passed"]


def test_control2_passes_and_fails():
    pos = data.montage_1010(NAMES)
    w = _window(pos, pos)
    record = {"recon": {w.key: {"spline": C["spline_nmse"](w)}}}
    assert C["control2"](w, record)["passed"]
    assert not C["control2"](w, {"recon": {w.key: {"spline": record["recon"][w.key]["spline"] + 1e-9}}})["passed"]
    w.tok_idx = w.tok_idx.clone()
    w.tok_idx[0, 0] = (w.tok_idx[0, 0] + 1) % data.NUM_BINS
    assert not C["control2"](w, record)["passed"]
    w2 = _window(pos * np.float32(0.99), pos)
    assert not C["control2"](w2, record)["passed"]


def test_main_scores_nothing_with_another_positions_file(tmp_path):  # no window is built, so no EEG is read
    wrong = tmp_path / "positions.json"
    wrong.write_text("{}")
    out = tmp_path / "out.json"
    assert C["main"](["--positions", str(wrong), "--out", str(out)]) == 1
    assert '"both_controls_passed": false' in out.read_text()
    with pytest.raises(FileExistsError):
        C["main"](["--positions", str(wrong), "--out", str(out)])
