"""Writes a tiny fake DESED tree (synthetic tones in noise, same layout and tsv formats) for offline smoke tests of E11.

usage: python make_fake_desed.py <dir>   then   E11_DESED_DIR=<dir>
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
CLASSES = ["Alarm_bell_ringing", "Blender", "Cat", "Dishes", "Dog", "Electric_shaver_toothbrush", "Frying",
           "Running_water", "Speech", "Vacuum_cleaner"]

root = Path(sys.argv[1])
sr = 44100
rng = np.random.default_rng(0)


def clip(n_ev):
    t = np.arange(10 * sr) / sr
    x = 0.01 * rng.standard_normal(len(t))
    ev = []
    for c in rng.choice(len(CLASSES), n_ev, replace=False):
        on = rng.uniform(0, 8)
        d = rng.uniform(0.3, 2.0)
        m = (t > on) & (t < on + d)
        x[m] += 0.3 * np.sin(2 * np.pi * (300 + 250 * c) * t[m])
        ev.append((CLASSES[c], round(on, 3), round(min(on + d, 10.0), 3)))
    return x.astype(np.float32), ev


for split, n, sub in (("weak", 64, "train/weak"), ("validation", 24, "validation/validation")):
    (root / "audio" / sub).mkdir(parents=True, exist_ok=True)
    (root / "metadata" / sub.split("/")[0]).mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n):
        x, ev = clip(int(rng.integers(1, 3)))
        fn = f"Y{split}{i:04d}_0.000_10.000.wav"
        sf.write(root / "audio" / sub / fn, x, sr)
        rows.append((fn, ev))
    if split == "weak":
        lines = ["filename\tevent_labels"] + [f"{fn}\t{','.join(sorted({e[0] for e in ev}))}" for fn, ev in rows]
        (root / "metadata" / "train" / "weak.tsv").write_text("\n".join(lines) + "\n")
    else:
        lines = ["filename\tonset\toffset\tevent_label"] + [f"{fn}\t{o}\t{f}\t{c}" for fn, ev in rows for c, o, f in ev]
        (root / "metadata" / "validation" / "validation.tsv").write_text("\n".join(lines) + "\n")
        dl = ["filename\tduration"] + [f"{fn}\t10.0" for fn, _ in rows]
        (root / "metadata" / "validation" / "validation_durations.tsv").write_text("\n".join(dl) + "\n")
print("fake DESED at", root)
