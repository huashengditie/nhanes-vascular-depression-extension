"""Merge NHANES components by SEQN, harmonise across cycles and derive analysis variables.

[reconstructed] Variable names match the published analytic dataset (data/nhanes_vadep_analytic.csv).
Each derivation below was checked against that dataset by SEQN; agreement rates are written by
scripts/03_construct_phenotype.py to outputs/<config>/verification/variable_agreement.csv.

Questionnaire skip patterns [documented: 'skip patterns resolved']:
  * BPQ050A (taking BP medication now) is asked only if BPQ040A (told to take BP medication) = 1.
    A respondent who was never told to take medication is a structural 0, not missing.
  * BPQ100D (taking cholesterol medication now) is asked only if BPQ090D = 1: structural 0 likewise.
  * DIQ050 (insulin) is asked of everyone; DIQ010 = 3 (borderline) is coded as not diabetic.
  * SMQ040 (smoke now) is asked only if SMQ020 = 1 (100+ cigarettes): SMQ020 = 2 -> Never.
  * ALQ: 2011-2016 ALQ101/ALQ110 gate the frequency items; 2017-2018 uses ALQ111/ALQ121.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .download import read_xpt
from .phenotype import PHQ9_ITEMS, egfr_ckd_epi_2021, phq9, vascular_components, yes

# Columns kept from each component. A column absent in a cycle is created as missing.
KEEP = {
    "DEMO": ["RIDAGEYR", "RIAGENDR", "RIDRETH3", "DMDEDUC2", "DMDMARTL", "INDFMPIR", "WTINT2YR",
             "WTMEC2YR", "SDMVSTRA", "SDMVPSU"],
    "DPQ": PHQ9_ITEMS,
    "BPQ": ["BPQ020", "BPQ040A", "BPQ050A", "BPQ080", "BPQ090D", "BPQ100D"],
    "BPX": ["BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4", "BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"],
    "DIQ": ["DIQ010", "DIQ050", "DIQ070"],
    "MCQ": ["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E", "MCQ160F", "MCQ220", "MCQ300C"],
    "KIQ_U": ["KIQ022"],
    "SMQ": ["SMQ020", "SMQ040"],
    "ALQ": ["ALQ101", "ALQ110", "ALQ111", "ALQ120Q", "ALQ120U", "ALQ121", "ALQ130"],
    "PAQ": ["PAQ605", "PAQ620", "PAQ635", "PAQ650", "PAQ665"],
    "SLQ": ["SLD010H", "SLD012", "SLQ050"],
    "BMX": ["BMXBMI", "BMXWAIST"],
    "HDL": ["LBDHDD"],
    "TCHOL": ["LBXTC"],
    "TRIGLY": ["LBXTR", "LBDLDL", "WTSAF2YR"],
    "GHB": ["LBXGH"],
    "BIOPRO": ["LBXSGL", "LBXSCR", "LBXSAL", "LBXSUA"],
    "CBC": ["LBXWBCSI", "LBXNEPCT", "LBXLYPCT", "LBXPLTSI", "LBXRDW", "LBXHGB", "LBDNENO", "LBDLYMNO"],
    "HSCRP": ["LBXHSCRP"],
    "ALB_CR": ["URDACT"],
    "CFQ": ["CFDCST1", "CFDCST2", "CFDCST3", "CFDCSR", "CFDAST", "CFDDS"],
}


def merge_cycle(raw_dir: Path, sfx: str, label: str) -> pd.DataFrame:
    demo = read_xpt(raw_dir, "DEMO", sfx)
    if demo is None:
        raise FileNotFoundError(f"DEMO_{sfx}.xpt missing; run scripts/01_download_nhanes.py")
    out = demo[["SEQN"] + [c for c in KEEP["DEMO"] if c in demo]].copy()
    for comp, cols in KEEP.items():
        if comp == "DEMO":
            continue
        df = read_xpt(raw_dir, comp, sfx)
        if df is None:
            df = pd.DataFrame({"SEQN": out.SEQN})
        df = df[["SEQN"] + [c for c in cols if c in df]]
        out = out.merge(df, on="SEQN", how="left")
    for cols in KEEP.values():
        for c in cols:
            if c not in out:
                out[c] = np.nan
    out.insert(1, "cycle", label)
    out.insert(2, "sfx", sfx)
    return out


def merge_all(cfg: dict, raw_dir: Path) -> pd.DataFrame:
    frames = [merge_cycle(raw_dir, sfx, c["label"]) for sfx, c in cfg["download"]["cycles"].items()]
    return pd.concat(frames, ignore_index=True)


def _mean_reading(df: pd.DataFrame, cols: list[str], drop_zero: bool) -> pd.Series:
    x = df[cols].astype(float)
    if drop_zero:  # a diastolic reading of 0 mmHg is a measurement artefact in NHANES
        x = x.mask(x == 0)
    return x.mean(axis=1)


def derive(m: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Derive the analysis variables (pre-imputation, pre-encoding)."""
    d = pd.DataFrame({"SEQN": m.SEQN, "cycle": m.cycle, "sfx": m.sfx})
    # --- survey design [documented: WTMEC2YR, 8-year weight, SDMVSTRA, SDMVPSU] ---
    d["WTMEC2YR"] = m.WTMEC2YR
    d["wt8yr"] = m.WTMEC2YR / len(cfg["download"]["cycles"])  # NCHS: divide 2-yr weight by n cycles
    d["WTSAF8YR"] = m.WTSAF2YR / len(cfg["download"]["cycles"])
    d["SDMVSTRA"] = m.SDMVSTRA
    d["SDMVPSU"] = m.SDMVPSU
    # --- PHQ-9 ---
    p = phq9(m)
    d = pd.concat([d, p], axis=1)
    d["depressed"] = (d.phq9_total >= cfg["phenotype"]["phq9_cutoff"]).astype(float)
    d.loc[~d.phq9_complete, "depressed"] = np.nan
    # --- demographics ---
    d["age"] = m.RIDAGEYR
    d["income_pir"] = m.INDFMPIR
    d["sex"] = m.RIAGENDR.map({1: "Male", 2: "Female"})
    d["race_eth"] = m.RIDRETH3.map({1: "MexicanAmerican", 2: "OtherHispanic", 3: "NHWhite",
                                    4: "NHBlack", 6: "NHAsian", 7: "Other"})
    d["education"] = m.DMDEDUC2.map({1: "<9th", 2: "9-11th", 3: "HSgrad", 4: "SomeCollege",
                                     5: "CollegeGrad"})
    d["marital"] = m.DMDMARTL.map({1: "Married", 2: "Widowed", 3: "Divorced", 4: "Separated",
                                   5: "NeverMarried", 6: "Partnered"})
    # --- lifestyle ---
    # any vigorous/moderate work or recreational activity. Walking/cycling for transport (PAQ635)
    # is NOT counted: verified against the published dataset (PAQ635 = 1 occurs with phys_active 0).
    pa = m[["PAQ605", "PAQ620", "PAQ650", "PAQ665"]]
    anyyes = (pa == 1).any(axis=1)
    answered = pa.notna().any(axis=1)   # 'don't know' (9) on an item counts as not active
    d["phys_active"] = np.where(anyyes, 1.0, np.where(answered, 0.0, np.nan))
    sleep = m.SLD010H.where(m.sfx.isin(["G", "H"]), m.SLD012)   # instrument change I/J
    d["sleep_hours"] = sleep.where(sleep < 77)
    d["trouble_sleep"] = yes(m.SLQ050)
    d["bmi"] = m.BMXBMI
    d["waist"] = m.BMXWAIST
    smk = pd.Series(np.nan, index=m.index, dtype=object)
    smk[m.SMQ020 == 2] = "Never"
    smk[(m.SMQ020 == 1) & (m.SMQ040 == 3)] = "Former"
    smk[(m.SMQ020 == 1) & m.SMQ040.isin([1, 2])] = "Current"
    d["smoke_status"] = smk
    # alcohol (documented as dropped for > 20% missingness)
    # The original dropped current_drinker for > 20% missingness. That only happens if the
    # frequency item is used WITHOUT resolving its skip pattern (lifetime abstainers skip it), so
    # the replication keeps that definition; `current_drinker_resolved` is the skip-resolved
    # version (missing for < 1%), reported in the audit but not used by either configuration.
    freq_q = m.ALQ120Q.where(m.ALQ120Q < 777)
    freq_j = m.ALQ121.where(m.ALQ121 < 77)
    freq = np.where(m.sfx == "J", freq_j, freq_q)
    d["current_drinker"] = np.where(pd.isna(freq), np.nan, (np.nan_to_num(freq) > 0).astype(float))
    ever12 = m.ALQ101.where(m.sfx.isin(["G", "H", "I"]), m.ALQ111)
    d["current_drinker_resolved"] = np.where(ever12 == 2, 0.0, np.where(
        (m.ALQ110 == 2), 0.0, d["current_drinker"]))
    d["drinks_per_day"] = m.ALQ130.where(m.ALQ130 < 777)
    # --- medical history (vascular block) ---
    d["hx_chf"] = yes(m.MCQ160B)
    d["hx_chd"] = yes(m.MCQ160C)
    d["hx_angina"] = yes(m.MCQ160D)
    d["hx_mi"] = yes(m.MCQ160E)
    d["hx_stroke"] = yes(m.MCQ160F)
    d["hx_cancer"] = yes(m.MCQ220)
    d["dx_htn"] = yes(m.BPQ020)
    # med_bp = 'ever told to take prescribed medicine for high BP' (BPQ040A), NOT 'taking it now'
    # (BPQ050A). Verified against the published dataset: BPQ040A = 1 with BPQ050A = 2 is coded 1.
    # Skip pattern: BPQ040A is asked only if BPQ020 = 1, so never-told-hypertensive -> structural 0.
    d["med_bp"] = np.where(m.BPQ020 == 2, 0.0, yes(m.BPQ040A))
    d["dx_dm"] = m.DIQ010.map({1: 1.0, 2: 0.0, 3: 0.0})
    d["med_insulin"] = yes(m.DIQ050)
    d["med_oral_dm"] = yes(m.DIQ070)            # diabetic pills (positive-control profile only)
    d["fam_hx_dm"] = yes(m.MCQ300C)             # close relative with diabetes (ADA benchmark only)
    d["dx_hichol"] = yes(m.BPQ080)
    # med_chol = 'ever told to take prescribed medicine for cholesterol' (BPQ090D), not 'taking now'
    # (BPQ100D); verified against the published dataset. BPQ090D is skipped when cholesterol was
    # never checked; with BPQ080 = 2 that skip is a structural 0.
    told_chol_med = yes(m.BPQ090D)
    d["med_chol"] = np.where(told_chol_med.notna(), told_chol_med,
                             np.where(m.BPQ080 == 2, 0.0, np.nan))
    d["dx_kidney"] = yes(m.KIQ022)
    d["sbp"] = _mean_reading(m, ["BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4"], drop_zero=False)
    d["dbp"] = _mean_reading(m, ["BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"], drop_zero=False)
    d["pulse_pressure"] = d.sbp - d.dbp
    # --- laboratory ---
    d["hba1c"] = m.LBXGH
    d["glucose"] = m.LBXSGL
    d["chol_total"] = m.LBXTC
    d["chol_hdl"] = m.LBDHDD
    d["chol_ldl"] = m.LBDLDL
    d["triglycerides"] = m.LBXTR
    d["creatinine"] = m.LBXSCR
    d["egfr"] = egfr_ckd_epi_2021(m.LBXSCR, m.RIDAGEYR, m.RIAGENDR == 1)
    d["acr"] = m.URDACT
    d["albumin_serum"] = m.LBXSAL
    d["uric_acid"] = m.LBXSUA
    d["wbc"] = m.LBXWBCSI
    d["neut_pct"] = m.LBXNEPCT
    d["lymph_pct"] = m.LBXLYPCT
    d["nlr"] = m.LBXNEPCT / m.LBXLYPCT
    d["platelets"] = m.LBXPLTSI
    d["sii"] = m.LBXPLTSI * m.LBDNENO / m.LBDLYMNO
    d["rdw"] = m.LBXRDW
    d["hemoglobin"] = m.LBXHGB
    d["hscrp"] = m.LBXHSCRP
    # --- cognition (2011-2014 only) ---
    d["cerad_total"] = m[["CFDCST1", "CFDCST2", "CFDCST3"]].sum(axis=1, min_count=3)
    d["cerad_recall"] = m.CFDCSR
    d["animal_fluency"] = m.CFDAST
    d["dsst"] = m.CFDDS
    # --- vascular burden ---
    comps = vascular_components(d, cfg)
    d = pd.concat([d, comps], axis=1)
    d["vascular_stratum"] = (d.vb_count >= cfg["phenotype"]["vascular_stratum_min_components"]).astype(int)
    # unique PSU across cycles: strata are numbered uniquely by NCHS, PSUs (1,2,[3]) are not
    d["psu_id"] = d.SDMVSTRA * 10 + d.SDMVPSU
    return d


def select_cohort(d: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the documented inclusion criteria; return (cohort, flow table)."""
    c = cfg["cohort"]
    flow = [("NHANES 2011-2018 participants", len(d))]
    x = d[d.age >= c["min_age"]]
    flow.append((f"aged >= {c['min_age']}", len(x)))
    if c["require_positive_mec_weight"]:
        x = x[x.WTMEC2YR > 0]
        flow.append(("positive MEC examination weight", len(x)))
    if c["require_complete_phq9"]:
        x = x[x.phq9_complete]
        flow.append(("complete PHQ-9", len(x)))
    flow.append(("vascular stratum (>= 2 components)", int(x.vascular_stratum.sum())))
    flow.append(("  of whom PHQ-9 >= 10", int(x.loc[x.vascular_stratum == 1, "depressed"].sum())))
    return x.reset_index(drop=True), pd.DataFrame(flow, columns=["step", "n"])
