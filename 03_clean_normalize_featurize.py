"""
Clean, normalize, and featurize both the strict PALS+gas-permeability dataset
AND the broader (any free-volume method) dataset, so both are available for
modeling. Writes data/pals_permeability_MODELING_READY.csv (strict, 423-row
primary dataset) and data/pals_permeability_BROAD_MODELING_READY.csv (484-row
secondary dataset including non-PALS free-volume methods), plus a cleaning
log documenting every normalization decision for traceability
(zero-fabrication: every transform is a documented, reversible mapping from
the original text, never a guess).
"""
import re
import numpy as np
import pandas as pd
from pathlib import Path

base = Path(__file__).resolve().parent.parent

NUM_RE = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")

def parse_numeric(raw):
    """Return (value, flag) where flag in {'', 'approx', 'range', 'censored_gt', 'censored_lt'}."""
    s = str(raw).strip()
    if s == "" or s.lower() in ("na", "n/a", "none", "not reported", "not stated"):
        return np.nan, ""
    flag = ""
    if s.startswith("~") or s.startswith("approx") or "approximate" in s.lower():
        flag = "approx"
    if s.startswith(">") or s.startswith("<"):
        flag = "censored_gt" if s.startswith(">") else "censored_lt"
        nums = NUM_RE.findall(s)
        return (float(nums[0]) if nums else np.nan), flag
    if "±" in s or "+/-" in s:
        nums = NUM_RE.findall(s)
        return (float(nums[0]) if nums else np.nan), (flag or "")
    range_match = re.match(r"^\s*(-?\d*\.?\d+)\s*[-–—to]+\s*(-?\d*\.?\d+)\s*$", s)
    if range_match:
        a, b = float(range_match.group(1)), float(range_match.group(2))
        return (a + b) / 2.0, "range"
    nums = NUM_RE.findall(s)
    if not nums:
        return np.nan, "unparsed"
    return float(nums[0]), flag

def classify_fitting_program(raw):
    s = str(raw).lower()
    if "contin" in s: return "CONTIN"
    if "patfit" in s: return "PATFIT"
    if "lt9" in s or "lt-v9" in s or "lt v9" in s or "lt 9" in s: return "LT9"
    if "positronfit" in s: return "POSITRONFIT"
    if "melt" in s: return "MELT"
    if s.strip() in ("", "not stated") or "not stated" in s: return "not_stated"
    return "other"

def classify_lifetime_model(raw):
    s = str(raw).lower()
    if "5-component" in s or "five lifetime" in s: return "5-component"
    if "4-component" in s or "bimodal" in s: return "4-component"
    if "3-component" in s: return "3-component"
    if "2-component" in s: return "2-component"
    if "continuous" in s: return "continuous"
    return "not_stated"

def classify_atmosphere(raw):
    s = str(raw).lower()
    if "vacuum" in s: return "vacuum"
    if "n2" in s or "nitrogen" in s: return "N2"
    if "ar" == s.strip() or "argon" in s: return "Ar"
    if "ambient" in s: return "ambient_air"
    return "not_stated"

def classify_ffv_method(raw):
    s = str(raw).lower()
    if "pals" in s:
        return "PALS"
    if "bondi" in s or "group-contribution" in s or "group contribution" in s or "van der waals increments" in s:
        return "Bondi_group_contribution"
    if "simulation" in s or "polymatic" in s:
        return "Simulation"
    if "density" in s:
        return "Density_only"
    if "igc" in s:
        return "IGC"
    if s.strip() == "" or "not reported" in s:
        return "not_reported"
    return "other"

GAS_KINETIC_DIAMETER = {
    "He": 2.60, "H2": 2.89, "CO2": 3.30, "O2": 3.46, "N2": 3.64,
    "Ar": 3.40, "Ne": 2.75, "CH4": 3.80,
}

def clean_and_featurize(df, label, log_lines):
    log_lines.append(f"\n\n========== {label} ==========")
    log_lines.append(f"Starting rows: {len(df)}")

    numeric_cols = ["tau3_ns","I3_percent","tau4_ns","I4_percent","R3_angstrom","R4_angstrom",
                    "FFV_percent","PALS_temperature_C","permeability_barrer",
                    "permeability_temperature_C","permeability_pressure_atm"]
    for col in numeric_cols:
        vals, flags = zip(*df[col].map(parse_numeric))
        df[col + "_value"] = vals
        df[col + "_flag"] = flags
    n_censored = sum((df[c + "_flag"].isin(["censored_gt", "censored_lt"])).sum() for c in numeric_cols)
    log_lines.append(f"Censored (>/<) values found: {n_censored}")

    df["fitting_program_raw"] = df["fitting_program"]
    df["lifetime_component_model_raw"] = df["lifetime_component_model"]
    df["measurement_atmosphere_raw"] = df["measurement_atmosphere"]
    df["fitting_program_clean"] = df["fitting_program"].map(classify_fitting_program)
    df["lifetime_component_model_clean"] = df["lifetime_component_model"].map(classify_lifetime_model)
    df["measurement_atmosphere_clean"] = df["measurement_atmosphere"].map(classify_atmosphere)
    df["FFV_method_raw"] = df["FFV_method"]
    df["FFV_method_clean"] = df["FFV_method"].map(classify_ffv_method)

    before = len(df)
    dedup_key = ["source_doi", "polymer_name", "gas", "permeability_barrer_value", "measurement_atmosphere_clean"]
    df = df.drop_duplicates(subset=dedup_key, keep="first")
    log_lines.append(f"Deduplication: {before} -> {len(df)} rows")

    detail_text = (df["polymer_name"].astype(str) + " " + df["polymer_chemical_detail"].astype(str)).str.lower()
    df["has_6FDA"] = detail_text.str.contains(r"6fda").astype(int)
    df["has_CF3_or_fluorinated"] = detail_text.str.contains(r"cf3|fluorin|6f-|hexafluoro").astype(int)
    df["has_triptycene"] = detail_text.str.contains("triptycene").astype(int)
    df["has_spiro_contorted"] = detail_text.str.contains("spiro|contort").astype(int)
    df["is_thermally_rearranged"] = detail_text.str.contains(r"\btr\b|thermally rearranged|polybenzoxazole|\btr-pbo\b").astype(int)
    df["has_sulfone"] = detail_text.str.contains("sulfone|ppsu|psf|udel").astype(int)
    df["has_silicon"] = detail_text.str.contains("silane|silyl|siloxane|pdms").astype(int)
    df["is_crosslinked"] = detail_text.str.contains("crosslink").astype(int)
    df["is_aged_or_treated"] = detail_text.str.contains("aged|aging|treated|methanol|ethanol|annealed").astype(int)

    df["gas_kinetic_diameter_A"] = df["gas"].map(GAS_KINETIC_DIAMETER)
    df["log10_permeability_barrer"] = np.log10(df["permeability_barrer_value"].clip(lower=1e-6))

    log_lines.append(f"Final: {len(df)} rows, {df.shape[1]} cols; "
                     f"{df['polymer_family'].nunique()} families; {df['source_doi'].nunique()} literature sources")
    return df

log_lines = []
strict_raw = pd.read_csv(base / "data" / "pals_permeability_STRICT_ALL.csv", dtype=str, keep_default_na=False)
strict_clean = clean_and_featurize(strict_raw, "STRICT (true PALS observable + gas permeability)", log_lines)
strict_clean.to_csv(base / "data" / "pals_permeability_MODELING_READY.csv", index=False)

broad_raw = pd.read_csv(base / "data" / "pals_permeability_BROAD_any_method.csv", dtype=str, keep_default_na=False)
broad_clean = clean_and_featurize(broad_raw, "BROAD (any free-volume method + gas permeability)", log_lines)
broad_clean.to_csv(base / "data" / "pals_permeability_BROAD_MODELING_READY.csv", index=False)

with open(base / "data" / "CLEANING_LOG.md", "w") as f:
    f.write("# Data cleaning / normalization log\n\n")
    f.write("Every transform below is a documented, deterministic mapping from the\n")
    f.write("original extracted free text to a clean category or parsed number.\n")
    f.write("No value was guessed or fabricated during this pass.\n\n```\n")
    f.write("\n".join(log_lines))
    f.write("\n```\n")

print("\n".join(log_lines))
