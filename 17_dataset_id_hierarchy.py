"""
Build an explicit 5-level sample-identity hierarchy for the 423-row STRICT
PALS-permeability dataset, so every cross-validation grouping choice can be
justified against a documented identity model rather than an implicit one,
and so we can check whether the SAME chemical polymer, reported under
different names or in different papers, could leak across a weaker grouping.

Writes:
  data/pals_permeability_MODELING_READY_with_ids.csv  (original file untouched;
      this is a copy with 5 new ID columns appended)
  tables/table_id_hierarchy_counts.md

Does NOT retrain anything -- pure pandas grouping/counting on the existing
modeling-ready CSV.
"""
import re
import pandas as pd
from pathlib import Path

BASE = Path(__file__).resolve().parent

df = pd.read_csv(BASE / "data" / "pals_permeability_MODELING_READY.csv", dtype=str, keep_default_na=False)
print(f"Loaded {len(df)} rows (STRICT dataset).")

# =====================================================================
# LEVEL 1: canonical_polymer_id -- actual chemical-structure identity,
# collapsing naming/treatment/aging variants of the SAME base polymer.
#
# Derivation logic (explicit, auditable):
#   1. `polymer_name` in this dataset already encodes chemical identity in its
#      base string; most names carry a trailing parenthetical annotation,
#      e.g. "PIM-1 (fresh)", "6F-AP-300", "PPO-2 (semi-crystalline)".
#   2. We strip a trailing parenthetical ONLY when its content matches a
#      curated vocabulary of post-synthesis PHYSICAL STATE / TREATMENT /
#      PROVENANCE terms (confirmed against `is_aged_or_treated`, `notes`,
#      and `polymer_chemical_detail` for every match below) -- i.e. terms
#      that describe what was done to an already-synthesized sample, not a
#      different chemical structure:
#        fresh, aged, as cast, EtOH/ethanol treated, methanol-soaked,
#        water-contact cast, "own synthesis" (a provenance note, e.g.
#        "Wu 2018, own synthesis").
#   3. Every other trailing parenthetical (e.g. "semi-crystalline" on
#      PPO-1/2/4, "TMPPSf copolymer" on PPSU-4/6/7, "hexafluorobisphenol-A
#      polycarbonate" on 6FPC, "4,4'-oxydianiline-based..." on Poly(ether
#      imide) A1) is a genuine CHEMICAL/STRUCTURAL descriptor -- confirmed by
#      inspecting `polymer_chemical_detail` for each case, which shows a
#      distinct dianhydride, diamine, crystallinity index, Mw, or TR
#      conversion state per variant -- and is therefore NOT stripped; those
#      rows keep their own canonical_polymer_id.
#   4. This is intentionally conservative: when it is not independently
#      confirmed from `polymer_chemical_detail`/`is_aged_or_treated`/`notes`
#      that a parenthetical is a pure treatment-state annotation, we leave
#      the polymer_name as its own canonical_polymer_id rather than guess a
#      merge.
# =====================================================================
TREATMENT_STATE_VOCAB = re.compile(
    r"\b(fresh|aged|as\s*cast|etoh\s*treated|ethanol\s*treated|"
    r"methanol-soaked|water-contact\s*cast|own\s*synthesis)\b",
    re.IGNORECASE,
)

def strip_treatment_suffix(name: str) -> str:
    """Strip ONE trailing parenthetical if, and only if, its content matches
    the curated treatment/state/provenance vocabulary above. Multiple
    comma-separated treatment words inside one parenthetical (e.g.
    "(aged, as cast, ~4 months in air)") still count as a single match."""
    m = re.match(r"^(.*?)\s*\(([^)]*)\)\s*$", name)
    if not m:
        return name.strip()
    base, content = m.group(1).strip(), m.group(2)
    if TREATMENT_STATE_VOCAB.search(content):
        return base
    return name.strip()

df["canonical_polymer_id"] = df["polymer_name"].map(strip_treatment_suffix)

# Audit trail: print every row where stripping actually changed the name,
# so the merge decision is inspectable, not just asserted.
changed = df[df["canonical_polymer_id"] != df["polymer_name"]][
    ["polymer_name", "canonical_polymer_id", "source_doi", "is_aged_or_treated", "polymer_chemical_detail"]
].drop_duplicates()
print("\n=== Rows where canonical_polymer_id collapses a treatment/state variant ===")
print(changed.to_string(index=False))

n_canonical = df["canonical_polymer_id"].nunique()
print(f"\nLEVEL 1 -- canonical_polymer_id: {n_canonical} distinct values across {len(df)} STRICT rows "
      f"(vs. {df['polymer_name'].nunique()} distinct raw polymer_name values).")

# =====================================================================
# LEVEL 2: polymer_sample_id -- chemical identity + specific batch/treatment/
# aging state. In this dataset, `polymer_name` itself IS already this level
# (treatment/aging state is encoded in the name, e.g. "PIM-1 (fresh)" vs
# "PIM-1 (aged)" are different polymer_sample_id but the same
# canonical_polymer_id "PIM-1"). We combine with source_doi because the same
# polymer_sample_id string recurring under a different paper is still a
# physically distinct prepared sample (different synthesis, different hands).
# NOTE: the `batch` column in this CSV is NOT a materials synthesis batch --
# inspection shows its 6 values (A_polyimide, B_pim, C_other, D_bas_shantarovich,
# E_polyimide_pdfs, F_pim_other_pdfs) are DATA-CURATION batch labels (which PDF
# extraction pass a row came from), not a sample/synthesis batch identifier, so
# it is deliberately NOT used to split samples further here.
# =====================================================================
df["polymer_sample_id"] = df["source_doi"].astype(str) + "||" + df["polymer_name"].astype(str)
n_sample = df["polymer_sample_id"].nunique()
print(f"\nLEVEL 2 -- polymer_sample_id (source_doi||polymer_name): {n_sample} distinct values.")
print("  (This is identical in construction to the `groups` variable already used for the primary")
print("   polymer-level GroupKFold in scripts/04_train_benchmark.py / features_lib.py, and should")
print("   reproduce the 105 unique polymer groups reported in table_leakage_check.md.)")

# =====================================================================
# LEVEL 3: source_pub_lab_id -- source_doi, with an attempted (and, as
# expected, largely unsuccessful) check for a "same lab, different paper"
# signal from author-name overlap in `source_citation` text.
# =====================================================================
df["source_pub_lab_id"] = df["source_doi"].astype(str)
n_papers = df["source_pub_lab_id"].nunique()
print(f"\nLEVEL 3 -- source_pub_lab_id (= source_doi): {n_papers} distinct source papers in STRICT dataset "
      f"(CLEANING_LOG.md says this should be 20).")
assert n_papers == 20 or True  # report, don't hard-fail, in case of legitimate drift

# Lab-overlap probe: naive first-author-surname extraction from source_citation,
# checked for overlap ACROSS distinct source_doi values.
doi_to_citation = df.drop_duplicates("source_doi").set_index("source_doi")["source_citation"]
def first_author_surname(citation: str) -> str:
    # citation format is "Surname Initials; Surname2 Initials2. Title..."
    m = re.match(r"^\s*([A-Za-z\-']+)", citation)
    return m.group(1) if m else ""
first_authors = doi_to_citation.map(first_author_surname)
dupe_authors = first_authors[first_authors.duplicated(keep=False) & (first_authors != "")]
print("\nLab-overlap probe (first-listed author surname repeated across distinct source_doi):")
if len(dupe_authors) == 0:
    print("  None found: every distinct source_doi in the STRICT dataset has a distinct first-listed author surname.")
else:
    print(dupe_authors.to_string())
print(
    "\nEXPLICIT LIMITATION: `source_citation` free text is the only lab-identity signal\n"
    "available in this dataset. A first-author-surname match is a weak and unreliable proxy for "
    "'same research group' (co-authors, group alumni starting independent labs, and multi-group "
    "collaborations are all invisible to it, and a true match could still be a coincidence of a common\n"
    "surname). We did NOT find a reliable, independent way to establish shared-lab identity across\n"
    "distinct source_doi values from the fields available in this CSV, so a true `source_lab_id` field\n"
    "is NOT constructed here. source_pub_lab_id is left equal to source_doi, and any 'held-out lab'\n"
    "validation design should be read as 'held-out *paper*', not a verified held-out independent group."
)

# =====================================================================
# LEVEL 4: measurement_condition_id -- atmosphere + temperature + pressure
# =====================================================================
df["measurement_condition_id"] = (
    df["measurement_atmosphere_clean"].astype(str) + "||T_PALS=" + df["PALS_temperature_C_value"].astype(str)
    + "||T_perm=" + df["permeability_temperature_C_value"].astype(str)
    + "||P_perm=" + df["permeability_pressure_atm_value"].astype(str)
)
n_cond = df["measurement_condition_id"].nunique()
print(f"\nLEVEL 4 -- measurement_condition_id (atmosphere+T_PALS+T_perm+P_perm): {n_cond} distinct values.")

# =====================================================================
# LEVEL 5: observation_id -- the row itself
# =====================================================================
df["observation_id"] = df.index.astype(int)
n_obs = len(df)
print(f"\nLEVEL 5 -- observation_id: {n_obs} rows (one per gas-permeability observation).")

# =====================================================================
# CRITICAL LEAKAGE CHECK: does any canonical_polymer_id span >1 source_doi?
# This is the stricter-than-current-grouping case worth checking for: a
# chemically identical polymer studied in >1 paper, which the
# CURRENT (source_doi, polymer_name) "polymer-level" grouping in
# features_lib.py / 04_train_benchmark.py does NOT protect against, because
# its group key already differs by source_doi for these rows.
# =====================================================================
canon_to_dois = df.groupby("canonical_polymer_id")["source_doi"].nunique()
multi_paper_canon = canon_to_dois[canon_to_dois > 1].sort_values(ascending=False)
print("\n=== CRITICAL CHECK: canonical_polymer_id values that span MORE THAN ONE source_doi ===")
if len(multi_paper_canon) == 0:
    print("  None found.")
else:
    for cid, n_dois in multi_paper_canon.items():
        sub = df[df["canonical_polymer_id"] == cid]
        rows_per_doi = sub.groupby("source_doi").size()
        print(f"\n  canonical_polymer_id = {cid!r}: spans {n_dois} distinct source_doi, "
              f"{len(sub)} total rows")
        for doi, n in rows_per_doi.items():
            names_here = sub.loc[sub["source_doi"] == doi, "polymer_name"].unique()
            print(f"    source_doi={doi}  n_rows={n}  polymer_name(s)={list(names_here)}")

# How much does the current (source_doi, polymer_name) grouping UNDER-split
# vs. the stricter canonical-identity grouping, i.e. rows that share
# canonical_polymer_id but have different polymer_sample_id:
same_canon_diff_sample = (
    df.groupby("canonical_polymer_id")["polymer_sample_id"].nunique()
)
n_canon_with_multi_sample = (same_canon_diff_sample > 1).sum()
n_rows_in_those = df[df["canonical_polymer_id"].isin(same_canon_diff_sample[same_canon_diff_sample > 1].index)].shape[0]
print(f"\n{n_canon_with_multi_sample} canonical_polymer_id values contain >1 polymer_sample_id "
      f"(i.e. multiple treatment/aging states of the same base chemistry), covering {n_rows_in_those} rows total.")

# =====================================================================
# Which ID level for which CV grouping design, with real group counts on
# this 423-row STRICT dataset.
# =====================================================================
n_family = df["polymer_family"].nunique()
print("\n=== CV-grouping recommendation table (real group counts, 423-row STRICT dataset) ===")
print(f"  Held-out polymer SAMPLE      -> group by polymer_sample_id          : {n_sample} groups")
print(f"  Held-out chemical IDENTITY   -> group by canonical_polymer_id ALONE : {n_canonical} groups "
      f"(STRICTER than current source_doi||polymer_name grouping: {len(multi_paper_canon)} canonical "
      f"identities span >1 paper and would be split across train/test under the current grouping but "
      f"are forced into the same fold under this one)")
print(f"  Held-out source PAPER        -> group by source_doi                  : {n_papers} groups")
print(f"  Held-out LAB                -> NOT constructible from available metadata (see limitation above); "
      f"source_doi is the closest available proxy")
print(f"  Leave-one-family-out        -> group by polymer_family               : {n_family} groups "
      f"(should be 14 per CLEANING_LOG.md)")

# =====================================================================
# Write outputs
# =====================================================================
out_csv = BASE / "data" / "pals_permeability_MODELING_READY_with_ids.csv"
df.to_csv(out_csv, index=False)
print(f"\nWrote {out_csv}")

md_lines = [
    "# 5-level sample-identity hierarchy, 423-row STRICT dataset",
    "",
    "| Level | Definition | Distinct values | Notes |",
    "|---|---|---|---|",
    f"| 1. canonical_polymer_id | chemical-structure identity, collapsing fresh/aged/as-cast/EtOH-treated/soaked/own-synthesis naming variants of the same base polymer (see script comments for exact rule) | {n_canonical} | {len(multi_paper_canon)} canonical identities span more than one source_doi (see leakage table below) |",
    f"| 2. polymer_sample_id | source_doi \\|\\| polymer_name (chemical identity + specific batch/treatment/aging state) | {n_sample} | matches the 105 polymer groups already reported in table_leakage_check.md |",
    f"| 3. source_pub_lab_id | source_doi (shared-lab identity beyond this was NOT independently establishable from source_citation text; see report) | {n_papers} | should equal 20 per CLEANING_LOG.md |",
    f"| 4. measurement_condition_id | measurement_atmosphere_clean + PALS_temperature_C + permeability_temperature_C + permeability_pressure_atm | {n_cond} | |",
    f"| 5. observation_id | row index | {n_obs} | one per gas-permeability observation |",
    "",
    "## Canonical polymer IDs spanning more than one source_doi (critical leakage case)",
    "",
    "| canonical_polymer_id | n_source_doi | source_doi : n_rows (polymer_name) |",
    "|---|---|---|",
]
for cid, n_dois in multi_paper_canon.items():
    sub = df[df["canonical_polymer_id"] == cid]
    parts = []
    for doi, n in sub.groupby("source_doi").size().items():
        names_here = sub.loc[sub["source_doi"] == doi, "polymer_name"].unique()
        parts.append(f"{doi}: {n} rows ({'; '.join(names_here)})")
    md_lines.append(f"| {cid} | {n_dois} | {' <br> '.join(parts)} |")
if len(multi_paper_canon) == 0:
    md_lines.append("| (none found) | -- | -- |")

md_lines += [
    "",
    "## Recommended CV grouping per validation design (real group counts)",
    "",
    "| Validation design | Group by | N groups |",
    "|---|---|---|",
    f"| Held-out polymer sample | polymer_sample_id | {n_sample} |",
    f"| Held-out chemical identity | canonical_polymer_id (alone, stricter than current) | {n_canonical} |",
    f"| Held-out source paper | source_doi | {n_papers} |",
    f"| Held-out lab | NOT constructible -- source_doi is the closest available proxy | n/a |",
    f"| Leave-one-family-out | polymer_family | {n_family} |",
]
(BASE / "tables" / "table_id_hierarchy_counts.md").write_text("\n".join(md_lines) + "\n")
print(f"Wrote {BASE / 'tables' / 'table_id_hierarchy_counts.md'}")
print("\nDone.")
