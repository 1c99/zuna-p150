"""Diagnostic on development windows only: ZUNA vs spline NMSE of dropped channels under a changed dropout fraction
or electrode layout (radius, vertical shift of the sphere). Not a gate input; the gate's windows are fixed."""
import argparse
import json
import os
import sys

import numpy as np

from tt_zuna import data, samples, spline
from tt_zuna.reference import load

ap = argparse.ArgumentParser()
ap.add_argument("--subject", type=int, default=1)
ap.add_argument("--n-drop", type=int, default=16)
ap.add_argument("--radius", type=float, default=data.HEAD_RADIUS)
ap.add_argument("--zshift", type=float, default=0.0)
ap.add_argument("--steps", type=int, default=50)
ap.add_argument("--layout", choices=["ideal", "upstream"], default="ideal",
                help="upstream: the rough table in Zyphra's code; its 3 missing channels (T9, T10, Iz) from the ideal sphere "
                     "scaled to r 0.09 and raised 0.01 m")
a = ap.parse_args()
assert a.subject in samples.DEV_SUBJECTS
W = os.path.expanduser("~/data/zuna-p150/raw/zuna11/")
model = load(W + "model-00001-of-00001.safetensors", W + "config.json")
w = samples.window(a.subject, layout="idealised")
pos = w.pos / data.HEAD_RADIUS * a.radius + np.array([0, 0, a.zshift], dtype=np.float32)
if a.layout == "upstream":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from upstream_std_xyz import UPSTREAM_STD_XYZ as T

    names = [n.lower() for n in w.names]
    fall = w.pos / data.HEAD_RADIUS * 0.09 + np.array([0, 0, 0.01], dtype=np.float32)
    pos = np.array([T[n] if n in T else fall[i] for i, n in enumerate(names)], dtype=np.float32) + \
        np.array([0, 0, a.zshift], dtype=np.float32)
    print("upstream layout; missing:", [n for n in names if n not in T], flush=True)
tok, tok_idx, chan, _ = data.tokenize(w.signal, data.discretize(pos))
drop = sorted(int(i) for i in np.random.default_rng(a.subject).choice(64, a.n_drop, replace=False))
enc = data.mask_channels(tok, chan, drop)[None]
z, _, _ = model.sample(enc, tok_idx, w.noise, steps=a.steps)
rec = data.untokenize(z[0], 64)
spl = spline.interpolate(w.signal, pos, drop)  # same layout as the model
print(json.dumps({**vars(a), "nmse_zuna": samples.nmse(w.signal[drop], rec[drop]),
                  "nmse_spline": samples.nmse(w.signal[drop], spl[drop]),
                  "pcc_zuna": float(np.corrcoef(w.signal[drop].ravel(), rec[drop].ravel())[0, 1])}), flush=True)
