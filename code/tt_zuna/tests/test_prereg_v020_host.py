"""The constants of docs/PREREG_V020_DEVICE.md (section 2.10) equal the code and the records they name."""

import json
import re
from pathlib import Path

import numpy as np

from tt_zuna import data, gate, samples
from tt_zuna._vendor.tt_med_common import gates_v2, refmanifest
from tt_zuna.tt.profiles import PROFILES

REPO = Path(__file__).resolve().parents[3]
DOC = REPO / "docs/PREREG_V020_DEVICE.md"
TRANSFORM = json.loads((REPO / "v020/head_transform.json").read_text())


def _consts():
    return json.loads(re.search(r"### 2\.10.*?```json\n(.*?)```", DOC.read_text(), re.S).group(1))


def test_windows_and_pools():
    c = _consts()
    assert c["subjects"] == list(samples.DEV_SUBJECTS + samples.GATE_SUBJECTS)
    assert c["gated_pool"] == "all 12"
    assert c["reported_pools"] == {"held-out 8": list(samples.GATE_SUBJECTS), "development 4": list(samples.DEV_SUBJECTS)}
    assert (c["run"], c["start_s"], c["window_s"], c["n_drop"], c["steps"]) == (
        samples.RUN, samples.START_S, samples.WINDOW_S, samples.N_DROP, gate.STEPS)
    assert (c["check"], c["kind"]) == ("v020-template-device", "fresh check, windows seen before; not a held-out gate")


def test_the_layout_file_and_positions():
    c = _consts()
    assert c["layout"] == data.DEFAULT_LAYOUT == "template"
    e = c["elc"]
    assert data.ELC_URL == ("https://raw.githubusercontent.com/mne-tools/mne-python/"
                            f"{e['mne_commit']}/{e['path']}")
    assert e["sha256"] == data.ELC_SHA256 == TRANSFORM["elc_sha256"]
    assert e["mne_tag"] == f"v{TRANSFORM['mne_points']['mne']}"
    assert e["bytes"] == 2896
    assert c["head_transform"] == "b" and TRANSFORM["shipped"] == "b_built"
    way = TRANSFORM["ways"]["b_built"]
    assert np.array_equal(data.HEAD_TRANSFORM, np.array(way["transform"], dtype=np.float64))
    assert c["positions_sha256"] == way["positions_sha256"]
    assert c["origin_m"] == list(data.ORIGIN_M)
    assert c["positions_file_sha256"] == TRANSFORM["positions_file_sha256"]
    layout = json.loads((REPO / "packaging/evidence/p150/wavefive-r7-9700x/m1/layout_check.json").read_text())
    assert c["positions_file_sha256"] == layout["inputs_sha256"]["positions"]
    assert c["origin_m"] == layout["layout"]["origin_m"]


def test_the_rule_and_the_rows():
    c = _consts()
    assert c["K"] == gate.K == gates_v2.K == 1.5
    assert c["floors"] == {k: gates_v2.FLOORS[k] for k in ("similarity", "relative_error")}
    assert c["rows"] == list(gate.ROWS)
    assert c["velocity_t"] == gate.VELOCITY_T
    assert c["verdict"] == "gates_v2.port_verdict"
    assert gate.verdict.__code__.co_names == ("gates_v2", "port_verdict")
    assert c["distance"] == {"similarity": "max(0, 1 - s)", "relative_error": "v"}
    assert (gates_v2._DISTANCE["similarity"](0.75), gates_v2._DISTANCE["similarity"](1.5),
            gates_v2._DISTANCE["relative_error"](0.25)) == (0.25, 0.0, 0.25)
    assert c["manifest_entries"] == len(c["subjects"]) * len(refmanifest.ROLES) * len(gate.OUTPUTS) == 96


def test_profile_and_tt_metal():
    c = _consts()
    assert c["profile"] in PROFILES
    src = (REPO / "code/scripts/m3_device.py").read_text()
    assert f'"--profile", default="{c["profile"]}"' in src
    assert c["tt_metal"] == "18b718f8cc9c9f15ecec754e28489d1dc915dd81"
    assert c["tt_metal"] in (REPO / "NOTICE").read_text()

