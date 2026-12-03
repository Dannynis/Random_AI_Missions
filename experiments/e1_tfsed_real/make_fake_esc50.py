"""Writes a tiny fake ESC-50 tree (synthetic tones/noise, same layout) for offline smoke tests of E1.

usage: python make_fake_esc50.py <dir>   then   E1_ESC50_DIR=<dir>/ESC-50-master
"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))
from e1_scenes import BACKGROUNDS, TARGETS  # noqa: E402

root = Path(sys.argv[1]) / "ESC-50-master"
(root / "audio").mkdir(parents=True, exist_ok=True)
(root / "meta").mkdir(exist_ok=True)
rng = np.random.default_rng(0)
sr, rows = 44100, ["filename,fold,target,category,esc10,src_file,take"]
cats = TARGETS + BACKGROUNDS + ["frog", "footsteps"]
for ci, c in enumerate(cats):
    for fold in range(1, 6):
        t = np.arange(5 * sr) / sr
        x = np.zeros_like(t)
        if c in BACKGROUNDS:
            x = 0.1 * rng.standard_normal(len(t))
        else:
            on, d = rng.uniform(0, 3), rng.uniform(0.3, 1.5)
            m = (t > on) & (t < on + d)
            x[m] = 0.3 * np.sin(2 * np.pi * (200 + 150 * ci) * t[m])
        fn = f"{fold}-{ci}-A-{ci}.wav"
        sf.write(root / "audio" / fn, x.astype(np.float32), sr)
        rows.append(f"{fn},{fold},{ci},{c},False,{ci},A")
(root / "meta" / "esc50.csv").write_text("\n".join(rows) + "\n")
print("fake ESC-50 with", len(rows) - 1, "clips")
