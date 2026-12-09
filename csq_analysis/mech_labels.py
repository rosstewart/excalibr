"""Mechanism labels for P/LP controls (plan 2026-12-09, Step 1i): is each P/LP pathogenic through the mechanism the
assay measures?

Per P/LP row of a dataset whose gene has phenotypes with distinct mechanisms, the ClinVar conditions of that variant
(variant_summary PhenotypeList, P/LP records; matched by c. change, else by protein change) are mapped to mechanisms
through the Step 0 phenotype -> mechanism map (`annotations/phenotype_mechanism_map_20261209.csv`, regex patterns).

  matched    at least one condition maps to a mechanism the assay measures (MEASURED below, from Step 0's
             `measured_mechanism`)
  unmatched  conditions map only to mechanisms the assay does not measure
  unknown    no condition maps (e.g. only "not provided")

ClinVar release for conditions: variant_summary 2025-11 (the 2025 release available locally; the 2025 labels
themselves come from the master dataframe). Datasets of the 2018 genes are not in MEASURED: TP53 / PTEN / MSH2 have
one mechanism class across their phenotypes here.

Usage: python -m csq_analysis.mech_labels
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

ANN = Path("/data/ross/assay_calibration/consequence_paper/annotations")
VS = Path("/data/haneen/rmc/rmc_2025/variant_summary_2025-11.txt.gz")
MAP = ANN / "phenotype_mechanism_map_20261209.csv"
OUT = ANN / "plp_mechanism_labels_20261210.csv"
MASTER = Path("/data/ross/assay_calibration/dataframe/integrated_variant_effect_dataset_pp_final.tsv.gz")
HGVS = re.compile(r"_((?:NM|NR|XM|ENST)[\w.]*:c\..+)$")
NAME = re.compile(r"\):(c\.[^ ]+)(?: \((p\.[^)]+)\))?")

# Mechanisms each assay measures (Step 0 `measured_mechanism`; bidirectional assays and inverted counter-screens
# are left out: every mechanism is measured, or none is a disease readout)
MEASURED = {
    "CARD11_Meitlis_2020_SGE_Ibrutinib_GoF": {"GoF"},
    "CARD11_Meitlis_2020_SGE_LoF": {"LoF", "DN"},
    "SCN5A_Ma_2024": {"LoF"},
    "KCNH2_Jiang_2022": {"LoF"},
    "KCNH2_Kozek_Glazer_2020": {"LoF"},
    "KCNH2_O_Neill_2024_surface_expression": {"LoF"},
    "KCNE1_Muhammad_2024_potassium_flux": {"LoF"},
    "KCNE1_Muhammad_2024_trafficking": {"LoF"},
    "KCNE1_Muhammad_2024_trafficking_WT_background_DN": {"LoF"},
    "GCK_Gersing_2024_abundance": {"LoF"},
    "RHO_Wan_2019": {"DN", "LoF"},
    "CRX_Shepherdson_2024": {"LoF+DN"},
    "VHL_Buckley_2024": {"LoF"},
    "PAX6_McDonnell_2024_BLX_geneticin": {"LoF"},
    "PAX6_McDonnell_2024_LE9_geneticin": {"LoF"},
    "F9_Popp_2025_carboxy_F9_specific": {"LoF"},
    "F9_Popp_2025_carboxy_gla_motif": {"LoF"},
    "F9_Popp_2025_heavy_chain": {"LoF"},
    "F9_Popp_2025_light_chain": {"LoF"},
    "F9_Popp_2025_strep_2": {"LoF"},
}


def _gene(ds):
    return ds.split("_")[0]


def clinvar_conditions(genes):
    """{gene: ({c.: set(conditions)}, {p.: set(conditions)})} over P/LP records (GRCh38 rows; conflicting excluded)."""
    cols = ["Name", "GeneSymbol", "ClinicalSignificance", "PhenotypeList", "Assembly"]
    out = {g: ({}, {}) for g in genes}
    for ch in pd.read_csv(VS, sep="\t", usecols=cols, chunksize=500_000, low_memory=False):
        ch = ch[ch.GeneSymbol.isin(genes) & ch.Assembly.eq("GRCh38")]
        sig = ch.ClinicalSignificance.astype(str)
        ch = ch[sig.str.contains("athogenic") & ~sig.str.contains("onflicting")]
        for name, g, ph in zip(ch.Name, ch.GeneSymbol, ch.PhenotypeList.astype(str)):
            m = NAME.search(str(name))
            if not m:
                continue
            conds = {x.strip() for x in re.split(r"[|;]", ph) if x.strip()}
            out[g][0].setdefault(m.group(1), set()).update(conds)
            if m.group(2):
                out[g][1].setdefault(m.group(2), set()).update(conds)
    return out


def mechanisms(conds, pats):
    """Mechanisms of a set of condition names under one gene's (pattern, mechanism) list."""
    return {mech for c in conds for pat, mech in pats if re.search(pat, c.lower())}


def main():
    from csq_analysis.annotate import load_rows
    mp = pd.read_csv(MAP)
    pats = {g: list(zip(t.phenotype_pattern, t.mechanism)) for g, t in mp.groupby("gene")}
    genes = sorted({_gene(d) for d in MEASURED})
    cv = clinvar_conditions(genes)
    master = pd.read_csv(MASTER, sep="\t", usecols=["Dataset", "hgvs_c", "hgvs_p"], low_memory=False)
    master = master[master.Dataset.isin(MEASURED)].drop_duplicates(["Dataset", "hgvs_c"])
    rows = load_rows()
    rows = rows[rows.dataset.isin(MEASURED) & rows.plp & ~rows.blb]
    out = []
    for ds, r in rows.groupby("dataset"):
        g = _gene(ds)
        hp = master[master.Dataset == ds].set_index("hgvs_c").hgvs_p
        hc = r.variant_id.str.extract(HGVS)[0]
        cdot = hc.str.split(":").str[-1]
        pdot = hc.map(hp).astype(str).str.split(":").str[-1]
        for vid, c, p, csq in zip(r.variant_id, cdot, pdot, r.csq):
            conds, via = cv[g][0].get(c), "c"
            if not conds:
                conds, via = cv[g][1].get(p), "p"
            conds = conds or set()
            mech = mechanisms(conds, pats.get(g, []))
            lab = ("matched" if mech & MEASURED[ds] else "unmatched" if mech else "unknown")
            out.append(dict(dataset=ds, variant_id=vid, csq=csq, hgvs_c=c, hgvs_p=p, match_via=via if conds else "",
                            conditions="|".join(sorted(conds)), mechanisms=",".join(sorted(mech)), label=lab))
    t = pd.DataFrame(out)
    t.to_csv(OUT, index=False)
    s = t.pivot_table(index="dataset", columns="label", values="variant_id", aggfunc="count", fill_value=0)
    s["matched_share_known"] = s.get("matched", 0) / (s.get("matched", 0) + s.get("unmatched", 0)).replace(0, np.nan)
    print(s.round(2).to_string())
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
