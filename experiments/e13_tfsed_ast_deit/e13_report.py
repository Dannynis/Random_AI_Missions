"""Score E13 (AST architecture from ImageNet DeiT, no audio training). Same rules as E12: pass each summary as
<mode>@<offset>=<path>; the alpha with the largest mean weak-IoU gain over frozen on set 0 is selected and tested on set 100.

usage: python e13_report.py frozen@0=<..> ft@0=<..> sp0@0=<..> ... frozen@100=<..> ft@100=<..> ...
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "e12_tfsed_mae_ssl"))
from e12_report import main  # noqa: E402

if __name__ == "__main__":
    main()
