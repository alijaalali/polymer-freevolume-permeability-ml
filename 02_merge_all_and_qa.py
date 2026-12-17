import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent / "data" / "session"
base = BASE
files = {
    "A_polyimide": base / "batchA_polyimides.csv",
    "B_pim": base / "batchB_pims.csv",
    "C_other": base / "batchC_other.csv",
    "D_bas_shantarovich": base / "batchD_bas_shantarovich.csv",
    "E_polyimide_pdfs": base / "batchE_polyimide_pdfs.csv",
    "F_pim_other_pdfs": base / "batchF_pim_other_pdfs.csv",
}

dfs = []
for tag, f in files.items():
    d = pd.read_csv(f, dtype=str, keep_default_na=False)
    d["batch"] = tag
    dfs.append(d)
    print(f"{tag}: {len(d)} rows from {f.name}")

merged = pd.concat(dfs, ignore_index=True)
out_dir = base.parent
merged.to_csv(out_dir / "pals_permeability_ALL_raw_merged.csv", index=False)
print(f"\nTotal raw rows merged (all 6 batches): {len(merged)}")

def nb(col): return merged[col].astype(str).str.strip().ne("")

true_pals = nb("tau3_ns") | nb("R3_angstrom")
has_perm = nb("permeability_barrer")
is_gas = ~merged["gas"].astype(str).str.contains("H2O", case=False, na=False)

strict = true_pals & has_perm & is_gas
print(f"\nRows with a TRUE PALS observable (tau3 or R3) + real GAS permeability: {strict.sum()}")

print("\n--- Polymer family breakdown ---")
print(merged.loc[strict, "polymer_family"].value_counts())

print("\n--- Gas distribution ---")
print(merged.loc[strict, "gas"].value_counts())

print("\n--- Source literature breakdown ---")
src = merged.loc[strict, ["source_doi","source_citation"]].drop_duplicates()
print(src.to_string(index=False))
print(f"\nDistinct literature sources contributing >=1 strict row: {src.shape[0]}")

uniq_poly = merged.loc[strict].drop_duplicates(subset=["polymer_name","source_doi","measurement_atmosphere"])
print(f"\nDistinct (polymer, source, atmosphere) combinations: {uniq_poly.shape[0]}")

print("\n--- fitting_program breakdown (strict subset) ---")
print(merged.loc[strict, "fitting_program"].value_counts())
print("\n--- lifetime_component_model breakdown (strict subset) ---")
print(merged.loc[strict, "lifetime_component_model"].value_counts())
print("\n--- measurement_atmosphere breakdown (strict subset) ---")
print(merged.loc[strict, "measurement_atmosphere"].value_counts())

merged.loc[strict].to_csv(out_dir / "pals_permeability_STRICT_ALL.csv", index=False)
print(f"\nWrote strict subset ({strict.sum()} rows) to pals_permeability_STRICT_ALL.csv")

# Secondary (broader) subset: any free-volume descriptor (PALS, Bondi, BET, simulation) + permeability
any_fv = nb("FFV_percent") | true_pals
broad = any_fv & has_perm & is_gas
print(f"\n[Secondary/broader subset, any FFV method + permeability]: {broad.sum()} rows")
print(merged.loc[broad, "FFV_method"].value_counts())
merged.loc[broad].to_csv(out_dir / "pals_permeability_BROAD_any_method.csv", index=False)
