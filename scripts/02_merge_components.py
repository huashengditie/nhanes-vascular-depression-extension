"""Step 02 - merge all components by SEQN within each cycle and stack the four cycles. [reconstructed]

Writes outputs/interim/merged.csv (raw NHANES variables used downstream, one row per participant).
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
from _common import ROOT, parse

from nhanes_vadep.assemble import merge_all
from nhanes_vadep.data import interim

cfg = parse(__doc__, needs_config=False)
m = merge_all(cfg, ROOT / cfg["paths"]["raw_dir"])
assert m.SEQN.is_unique, "SEQN must be unique across cycles"
m.to_csv(interim(cfg) / "merged.csv", index=False)
print(f"merged: {m.shape[0]} participants x {m.shape[1]} columns; by cycle {m.sfx.value_counts().sort_index().to_dict()}")
