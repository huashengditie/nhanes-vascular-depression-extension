"""Step 01 - download NHANES 2011-2018 XPT files from CDC/NCHS.  [reconstructed]

Writes data/raw/<COMP>_<cycle>.xpt (git-ignored) and outputs/interim/download_log.csv.
Files already present are not downloaded again.
"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))  # noqa: E401,E702
from _common import ROOT, parse

from nhanes_vadep.data import interim
from nhanes_vadep.download import download_all

cfg = parse(__doc__, needs_config=False)
log = download_all(cfg, ROOT / cfg["paths"]["raw_dir"])
log.to_csv(interim(cfg) / "download_log.csv", index=False)
fail = log[log.status.str.startswith("FAIL")]
print(log.status.value_counts().to_string())
if len(fail):
    raise SystemExit(f"{len(fail)} downloads failed; re-run to retry:\n{fail.to_string()}")
