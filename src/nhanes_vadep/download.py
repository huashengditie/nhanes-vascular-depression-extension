"""Download NHANES public-use XPT files from CDC/NCHS. [reconstructed]

The URL template and component list are documented in the original README / download_log.csv.
"""
from __future__ import annotations

import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

XPT_MAGIC = b"HEADER RECORD*******LIBRARY HEADER RECORD"


def component_url(cfg: dict, component: str, suffix: str) -> str:
    year = cfg["download"]["cycles"][suffix]["year"]
    return cfg["download"]["url_template"].format(year=year, component=component, suffix=suffix)


def fetch(url: str, dest: Path, timeout: int = 120, retries: int = 3) -> str:
    """Download one file; returns a status string. Non-XPT payloads (CDC serves an HTML page for
    files that do not exist) are rejected rather than saved."""
    if dest.exists() and dest.stat().st_size > 0 and dest.read_bytes()[:41] == XPT_MAGIC:
        return "cached"
    last = ""
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "nhanes-vadep-pipeline"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                payload = r.read()
            if not payload.startswith(XPT_MAGIC):
                return "MISS not-xpt"
            dest.write_bytes(payload)
            return "ok"
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return "MISS 404"
            last = f"HTTP {e.code}"
        except Exception as e:  # network hiccup: retry
            last = type(e).__name__
        time.sleep(2 * (attempt + 1))
    return f"FAIL {last}"


def download_all(cfg: dict, raw_dir: Path, include_unused: bool | None = None) -> pd.DataFrame:
    raw_dir.mkdir(parents=True, exist_ok=True)
    comps = list(cfg["download"]["components"])
    if include_unused if include_unused is not None else cfg["download"].get("download_unused"):
        comps += cfg["download"]["unused_components"]
    rows = []
    for sfx in cfg["download"]["cycles"]:
        for comp in comps:
            url = component_url(cfg, comp, sfx)
            dest = raw_dir / f"{comp}_{sfx}.xpt"
            status = fetch(url, dest, cfg["download"]["timeout_s"], cfg["download"]["retries"])
            shape = ""
            if status in ("ok", "cached"):
                df = pd.read_sas(dest, format="xport")
                shape = f"{df.shape}"
            rows.append({"comp": comp, "cycle": sfx, "status": status, "shape": shape, "url": url})
            print(f"{comp}_{sfx}: {status} {shape}", flush=True)
    return pd.DataFrame(rows)


def read_xpt(raw_dir: Path, comp: str, sfx: str) -> pd.DataFrame | None:
    p = raw_dir / f"{comp}_{sfx}.xpt"
    if not p.exists():
        return None
    df = pd.read_sas(p, format="xport")
    # SAS XPORT stores exact zero as a denormal (~5e-79); snap those to 0.
    num = df.select_dtypes("number").columns
    df[num] = df[num].mask(df[num].abs() < 1e-10, 0.0)
    return df
