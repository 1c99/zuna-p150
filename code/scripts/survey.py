"""EEGMMIDB header survey: per subject, run R04 (motor imagery, left/right fist): channels, rate, duration, and
whether the 64 labels are the expected 10-10 set. Prints JSON lines; reads headers and data only."""
import argparse
import json
from pathlib import Path

from tt_zuna import data

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=str(Path.home() / "data/zuna-p150/eegmmidb"))
ap.add_argument("--run", default="R04")
a = ap.parse_args()
for s in range(1, 110):
    p = Path(a.root) / f"S{s:03d}" / f"S{s:03d}{a.run}.edf"
    if not p.exists():
        print(json.dumps({"subject": s, "missing": True}))
        continue
    labels, sfreq, x = data.read_edf(p)
    names = [data.clean_label(v) for v in labels]
    try:
        data.montage_1010(names)
        pos_ok = True
    except KeyError:
        pos_ok = False
    print(json.dumps({"subject": s, "n_ch": len(labels), "sfreq": sfreq, "seconds": round(x.shape[1] / sfreq, 3),
                      "positions": pos_ok}))
