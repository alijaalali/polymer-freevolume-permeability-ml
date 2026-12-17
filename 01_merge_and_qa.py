import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent / "data" / "session"
base = BASE
files = {
    "A_polyimide": base / "batchA_polyimides.csv",
    "B_pim": base / "batchB_pims.csv",
    "C_other": base / "batchC_other.csv",
}

dfs = []
for tag, f in files.items():
    d = pd.read_csv(f, dtype=str, keep_default_na=False)
    d["batch"] = tag
    dfs.append(d)
    print(f"{tag}: {len(d)} rows from {f.name}")

merged = pd.concat(dfs, ignore_index=True)
merged.to_csv(base.parent / "pals_permeability_raw_merged.csv", index=False)
print(f"\nTotal raw rows merged: {len(merged)}")

def nonblank(col):
    return merged[col].astype(str).str.strip().ne("")

has_pals_num = nonblank("tau3_ns") | nonblank("R3_angstrom") | nonblank("FFV_percent")
has_perm = nonblank("permeability_barrer")
has_both = has_pals_num & has_perm
has_pals_method_pals = merged["FFV_method"].astype(str).str.contains("PALS", case=False) | (nonblank("tau3_ns"))

print(f"\nRows with any numeric PALS-ish value (tau3/R3/FFV): {has_pals_num.sum()}")
print(f"Rows with a numeric permeability value: {has_perm.sum()}")
print(f"Rows with BOTH a numeric PALS value and a numeric permeability value: {has_both.sum()}")

print("\n--- Breakdown of FFV_method among rows with a permeability value ---")
print(merged.loc[has_perm, "FFV_method"].value_counts(dropna=False))

print("\n--- Polymer family counts, rows with BOTH PALS-numeric and permeability ---")
print(merged.loc[has_both, "polymer_family"].value_counts(dropna=False))

print("\n--- Gas distribution among rows with BOTH ---")
print(merged.loc[has_both, "gas"].value_counts(dropna=False))

print("\n--- Source DOI counts, rows with BOTH (i.e. how many distinct literature sources actually contributed real paired data) ---")
src_counts = merged.loc[has_both, "source_doi"].value_counts(dropna=False)
print(src_counts)
print(f"\nDistinct literature sources contributing >=1 fully-paired row: {src_counts.shape[0]}")

# Save the "strict" fully-paired subset separately for transparency
strict = merged.loc[has_both].copy()
strict.to_csv(base.parent / "pals_permeability_STRICT_paired_subset.csv", index=False)
print(f"\nWrote strict paired subset ({len(strict)} rows) to pals_permeability_STRICT_paired_subset.csv")
