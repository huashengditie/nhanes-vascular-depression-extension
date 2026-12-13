#!/usr/bin/env python3
"""Run the complete NHANES vascular-depression pipeline. [reconstructed]

  python run_pipeline.py                          # data stages + both configurations + comparison
  python run_pipeline.py --configs replication    # one configuration
  python run_pipeline.py --from 07 --to 10        # a range of steps (data stages are 01-04)
  python run_pipeline.py --skip-data              # assume outputs/interim already exists
  python run_pipeline.py --config-file configs/positive_control_diabetes.yaml   # positive control

Each step is a separate process (scripts/NN_*.py), so any step can also be run on its own.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SCRIPTS = sorted(p for p in (ROOT / "scripts").glob("[0-9][0-9]*_*.py"))
DATA_STEPS = {"01", "02", "03", "04"}


def run(script: Path, extra: list[str]) -> None:
    t0 = time.time()
    print(f"\n=== {script.name} {' '.join(extra)}", flush=True)
    r = subprocess.run([sys.executable, str(script), *extra], cwd=ROOT)
    if r.returncode:
        raise SystemExit(f"{script.name} failed with exit code {r.returncode}")
    print(f"=== {script.name} done in {time.time() - t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", nargs="+", default=["replication", "corrected"],
                    choices=["replication", "corrected"])
    ap.add_argument("--from", dest="start", default="01")
    ap.add_argument("--to", dest="stop", default="15")
    ap.add_argument("--skip-data", action="store_true")
    ap.add_argument("--no-compare", action="store_true", help="skip compare_results.py")
    ap.add_argument("--config-file", default=None,
                    help="outcome profile YAML (default configs/analysis_config.yaml = depression)")
    a = ap.parse_args()
    sys.path.insert(0, str(ROOT / "src"))
    from nhanes_vadep.config import load_config
    conf = load_config(a.config_file)
    skip = set(conf.get("skip_steps", []))
    cf = ["--config-file", a.config_file] if a.config_file else []
    steps = [s for s in SCRIPTS if a.start <= s.name[:2] <= a.stop and s.name[:2] not in skip]
    for s in steps:
        if s.name[:2] in DATA_STEPS and not a.skip_data:
            run(s, cf)
    for cfg in a.configs:
        for s in steps:
            if s.name[:2] not in DATA_STEPS:
                run(s, ["--config", cfg, *cf])
    if not a.no_compare and conf["paths"].get("reference_tables"):
        run(ROOT / "compare_results.py", [])


if __name__ == "__main__":
    main()
