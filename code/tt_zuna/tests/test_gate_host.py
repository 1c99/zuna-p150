"""The gate constants equal the pre-registration (docs/GATES.md section 7); the row logic on synthetic outputs."""

import json
import re
from pathlib import Path

import torch

from tt_zuna import gate, samples
from tt_zuna._vendor.tt_med_common import gates_v2

DOC = Path(__file__).resolve().parents[3] / "docs/GATES.md"


def _consts():
    block = re.search(r"## 7\..*?```json\n(.*?)```", DOC.read_text(), re.S).group(1)
    return json.loads(block)


def test_constants_match_gates_md():
    c = _consts()
    assert c["K"] == gate.K == 1.5
    assert c["floors"]["similarity"] == gates_v2.FLOORS["similarity"]
    assert c["floors"]["relative_error"] == gates_v2.FLOORS["relative_error"]
    assert c["rows"] == list(gate.ROWS)
    assert c["gate_subjects"] == list(samples.GATE_SUBJECTS)
    assert c["dev_subjects"] == list(samples.DEV_SUBJECTS)
    assert not set(samples.GATE_SUBJECTS) & set(samples.DEV_SUBJECTS)
    assert (c["run"], c["start_s"], c["window_s"], c["n_drop"], c["steps"]) == (
        samples.RUN, samples.START_S, samples.WINDOW_S, samples.N_DROP, gate.STEPS)
    assert c["velocity_t"] == gate.VELOCITY_T
    assert [gates_v2.metric_type(r) for r in gate.ROWS] == ["similarity", "relative_error"] * 4


def test_drop_and_noise_rules():
    d = samples.drop_channels(102)
    assert len(d) == 16 and d == sorted(set(d)) and all(0 <= i < 64 for i in d)
    assert d == samples.drop_channels(102) and d != samples.drop_channels(103)
    n = samples.noise_for(102, 2560)
    assert n.shape == (1, 2560, 32) and torch.equal(n, samples.noise_for(102, 2560))
    assert abs(float(n.std()) - 0.1) < 0.002


def _outs(scale, seed):
    g = torch.Generator().manual_seed(seed)
    base = torch.Generator().manual_seed(0)
    return [{o: torch.randn(100, generator=base) + scale * torch.randn(100, generator=g) for o in gate.OUTPUTS}
            for _ in range(2)]


def test_rows_pass_and_fail():
    ref = _outs(0.0, 1)
    bf = _outs(0.01, 2)
    good = _outs(0.012, 3)
    bad = _outs(0.05, 4)
    assert gate.verdict(gate.rows(ref, bf, good)) == "PASS"
    r = gate.rows(ref, bf, bad)
    assert gate.verdict(r) == "FAIL" and all(x.verdict == "FAIL" for x in r)
    missing = gate.rows(ref, bf, [{} for _ in ref])
    assert all(x.verdict == "FAIL" for x in missing)
