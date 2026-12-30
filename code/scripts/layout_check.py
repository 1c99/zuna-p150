"""The electrode-layout check of docs/PREREG_LAYOUT.md: the 12 scored windows again, fp32 CPU, 50 steps, with the
positions of MNE's standard_1020 montage instead of the idealised sphere. Nothing else changes: the same signal,
dropped channels and noise. Spline baselines on the same positions, both about MNE's fitted sphere origin: this port's
spline.py (7 Legendre terms) and MNE's interpolate_bads (50 terms, matrix from layout_positions.py).

First the control: the S001 window with the idealised sphere must give the M1 record's number; else it stops."""
import argparse
import hashlib
import json
import os
import resource
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from tt_zuna import data, samples, spline
from tt_zuna.reference import load

EV = Path(__file__).resolve().parents[2] / "packaging/evidence/p150" / "wavefive-r7-9700x"
CONTROL_TOL = 1e-4


def sha(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sample(model, w, tok_idx) -> np.ndarray:
    with torch.no_grad():
        z, _, _ = model.sample(w.enc_input, tok_idx, w.noise, steps=50)
    return data.untokenize(z[0], 64)


def score(truth, rec, drop, keep) -> dict:
    return {"nmse_dropped": samples.nmse(truth[drop], rec[drop]), "nmse_kept": samples.nmse(truth[keep], rec[keep]),
            "pcc_dropped": float(np.corrcoef(truth[drop].ravel(), rec[drop].ravel())[0, 1])}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.expanduser("~/data/zuna-p150/raw/zuna11/model-00001-of-00001.safetensors"))
    ap.add_argument("--config", default=os.path.expanduser("~/data/zuna-p150/raw/zuna11/config.json"))
    ap.add_argument("--positions", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    p = json.loads(Path(a.positions).read_text())
    pos = np.array(p["positions_m"], dtype=np.float32)
    origin = np.array(p["origin_m"])
    m1 = json.loads((EV / "m1/m1_reference.json").read_text())
    m3 = json.loads((EV / "m3/m3_gate.json").read_text())
    old = {r["window"]: {"zuna": r["nmse_zuna_dropped"], "spline7": r["nmse_spline_dropped"]} for r in m1["windows"]}
    old.update({k: {"zuna": v["fp32"], "spline7": v["spline"]} for k, v in m3["recon"].items()})
    res = {"date": time.strftime("%Y-%m-%d %H:%M:%S"),
           "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
           "code_dirty": bool(subprocess.check_output(["git", "status", "--porcelain", "code", "docs"], text=True).strip()),
           "capability": torch.backends.cpu.get_cpu_capability(), "threads": torch.get_num_threads(),
           "torch": torch.__version__, "numpy": np.__version__,
           "layout": {k: p[k] for k in ("montage", "coord_frame", "mne", "montage_file", "montage_file_sha256",
                                        "origin_m", "outside_0.12m")},
           "inputs_sha256": {"weights": sha(a.weights), "config": sha(a.config), "positions": sha(a.positions)},
           "windows": []}
    model = load(a.weights, a.config, torch.float32)

    w = samples.window(1, layout="idealised")
    t0 = time.time()
    got = score(w.signal, sample(model, w, w.tok_idx), w.drop, [i for i in range(64) if i not in w.drop])
    res["control"] = {"window": w.key, "layout": "idealised sphere", "m1_nmse_dropped": old[w.key]["zuna"],
                      "nmse_dropped": got["nmse_dropped"], "seconds": round(time.time() - t0, 1)}
    print(json.dumps(res["control"]), flush=True)
    if abs(got["nmse_dropped"] - old[w.key]["zuna"]) > CONTROL_TOL:
        raise SystemExit("control failed: the M1 number is not reproduced; nothing scored")

    for s in samples.DEV_SUBJECTS + samples.GATE_SUBJECTS:
        w = samples.window(s, layout="idealised")
        assert [n.upper() for n in w.names] == p["names"], "channel order"
        tok, tok_idx, chan, _ = data.tokenize(w.signal, data.discretize(pos))
        assert torch.equal(tok[None], w.tokens) and torch.equal(chan, w.chan)
        assert torch.equal(data.mask_channels(tok, chan, w.drop)[None], w.enc_input)
        assert torch.equal(tok_idx[:, 3], w.tok_idx[:, 3])
        drop, keep = w.drop, [i for i in range(64) if i not in w.drop]
        t0 = time.time()
        rec = sample(model, w, tok_idx)
        seconds = round(time.time() - t0, 1)
        m = p["spline50"][str(s)]
        assert m["drop"] == drop
        s50 = w.signal.copy()
        s50[drop] = np.array(m["matrix"]) @ w.signal[keep]
        s7 = spline.interpolate(w.signal, pos - origin, drop)
        row = {"window": w.key, "set": "development" if s in samples.DEV_SUBJECTS else "held-out", "drop": drop,
               "zuna": score(w.signal, rec, drop, keep), "spline7": score(w.signal, s7, drop, keep),
               "spline50": score(w.signal, s50, drop, keep), "idealised_sphere": old[w.key], "seconds": seconds,
               "edf_sha256": sha(samples.root() / f"S{s:03d}" / f"S{s:03d}{samples.RUN}.edf"),
               "max_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2)}
        res["windows"].append(row)
        print(json.dumps({k: v for k, v in row.items() if k != "drop"}), flush=True)
        Path(a.out).write_text(json.dumps(res, indent=1) + "\n")

    means = {}
    for name in ("held-out", "development", "all"):
        rows = [r for r in res["windows"] if name in ("all", r["set"])]
        means[name] = {"windows": len(rows)}
        for k in ("zuna", "spline7", "spline50"):
            means[name][k] = float(np.mean([r[k]["nmse_dropped"] for r in rows]))
        for k in ("spline7", "spline50"):
            means[name][f"zuna_lower_than_{k}"] = sum(r["zuna"]["nmse_dropped"] < r[k]["nmse_dropped"] for r in rows)
        for k in ("zuna", "spline7"):
            means[name][f"idealised_{k}"] = float(np.mean([r["idealised_sphere"][k] for r in rows]))
    res["means_nmse_dropped"] = means
    res["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(means), flush=True)


if __name__ == "__main__":
    main()
