"""predNMD (Su & Brenner 2026) on the NMD-relevant assayed PTVs.

NMD-relevant = PTV rows of nmd_50nt_<tag>.csv in assays that read the endogenous transcript
(context == endogenous or detects_nmd == Yes), stop_gained or frameshift.

Subcommands:
  make-vcf  one VCF record per unique allele (hg38, Ensembl-style contig names, ID = chrom-pos-ref-alt key),
            plus a sidecar map key -> (dataset, variant_id) for every row.
  collect   join predNMD predictions (row for our MANE transcript) back to the rows and nmd_50nt; write
            consequence_paper/annotations/prednmd_<tag>.csv.

predNMD itself runs in Docker (brennerlab/prednmd:v1.0.0); work dir /data/ross/predNMD/.

Run:  nice -n 19 python -m csq_analysis.prednmd_run make-vcf [--nmd-tag 20261208]
      nice -n 19 python -m csq_analysis.prednmd_run collect --pred <with_predictions.txt> --features <features.txt>
      nice -n 19 python -m csq_analysis.prednmd_run checks [--tag 20261209]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from csq_analysis import config as C
from csq_analysis.nmd_50nt import ID_RE, MASTER, SUFFIX

WORK = Path("/data/ross/predNMD")
CONTIG_LEN = {  # GRCh38 primary assembly
    "1": 248956422, "2": 242193529, "3": 198295559, "4": 190214555, "5": 181538259, "6": 170805979,
    "7": 159345973, "8": 145138636, "9": 138394717, "10": 133797422, "11": 135086622, "12": 133275309,
    "13": 114364328, "14": 107043718, "15": 101991189, "16": 90338345, "17": 83257441, "18": 80373285,
    "19": 58617616, "20": 64444167, "21": 46709983, "22": 50818468, "X": 156040895, "Y": 57227415,
}


def nmd_rows(nmd_tag):
    r = pd.read_csv(C.ANNOT / f"nmd_50nt_{nmd_tag}.csv")
    r = r[((r.context == "endogenous") | (r.detects_nmd == "Yes")) & r.kind.isin(["stop_gained", "frameshift"])].copy()
    m = r.variant_id.str.extract(ID_RE)
    r["Chrom"] = m.chrom
    r["ds_master"] = r.dataset.str.replace(SUFFIX, "", regex=False)
    return r


def load_alleles(rows):
    cols = ["Dataset", "Gene", "Chrom", "hgvs_c", "hg38_start", "ref_allele", "alt_allele", "Ensembl Transcript ID"]
    parts = []
    for ch in pd.read_csv(MASTER, sep="\t", usecols=cols, chunksize=200_000, low_memory=False, dtype=str):
        parts.append(ch[ch.Dataset.isin(set(rows.ds_master))])
    m = pd.concat(parts).drop_duplicates(["Dataset", "Gene", "Chrom", "hgvs_c"])
    m = m.rename(columns={"Dataset": "ds_master", "Ensembl Transcript ID": "tx"})
    out = rows.merge(m, on=["ds_master", "Gene", "Chrom", "hgvs_c"], how="left")
    assert len(out) == len(rows)
    return out


def allele_kind(ref, alt, kind):
    if len(ref) == 1 and len(alt) == 1:
        v = "SNV"
    elif len(ref) == len(alt):
        v = "MNV"
    else:
        v = "indel" if ref[0] == alt[0] else "complex_indel"
    return f"{v}_{'stop' if kind == 'stop_gained' else 'fs'}"


def make_vcf(nmd_tag):
    r = load_alleles(nmd_rows(nmd_tag))
    miss = r.hg38_start.isna() | r.ref_allele.isna() | r.alt_allele.isna()
    print(f"rows {len(r)}, without hg38 allele {int(miss.sum())}")
    r = r[~miss].copy()
    r["pos"] = r.hg38_start.astype(int)
    r["key"] = r.Chrom + "-" + r.pos.astype(str) + "-" + r.ref_allele + "-" + r.alt_allele
    r["allele_kind"] = [allele_kind(a, b, k) for a, b, k in zip(r.ref_allele, r.alt_allele, r.kind)]
    (WORK / "input").mkdir(parents=True, exist_ok=True)
    side = r[["key", "dataset", "variant_id", "Gene", "hgvs_c", "tx", "kind", "allele_kind"]]
    side.to_csv(WORK / "input" / f"ptv_rows_{nmd_tag}.csv", index=False)
    u = r.drop_duplicates("key")
    print(f"unique alleles {len(u)}, genes {u.Gene.nunique()}, datasets {r.dataset.nunique()}")
    print(u.allele_kind.value_counts().to_string())
    order = {c: i for i, c in enumerate(CONTIG_LEN)}
    u = u.assign(o=u.Chrom.map(order)).sort_values(["o", "pos", "ref_allele", "alt_allele"])
    path = WORK / "input" / f"ptv_{nmd_tag}.vcf"
    with open(path, "w") as f:
        f.write("##fileformat=VCFv4.2\n")
        for c in sorted(set(u.Chrom), key=order.get):
            f.write(f"##contig=<ID={c},length={CONTIG_LEN[c]},assembly=GRCh38>\n")
        f.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
        for x in u.itertuples():
            f.write(f"{x.Chrom}\t{x.pos}\t{x.key}\t{x.ref_allele}\t{x.alt_allele}\t.\t.\t.\n")
    print(f"wrote {path}")


def _read_tsv(path):
    """predNMD tables open with '# predNMD version' / '# Command' lines before the header."""
    with open(path) as fh:
        skip = 0
        for line in fh:
            if not line.startswith("#"):
                break
            skip += 1
    return pd.read_csv(path, sep="\t", skiprows=skip, dtype={"CHR": str})


def read_pred(pred, features, input_keys):
    """predNMD keeps the VCF POS / REF but writes ALT as the VEP allele (anchor base trimmed), so an SNV G>A and an
    insertion G>GA at one position collide on (POS, REF, ALT). The features table is row-aligned with the predictions
    and its variant_id (chr:pos:vepref>vepalt) tells them apart; the input key is rebuilt from it."""
    p, f = _read_tsv(pred), _read_tsv(features)
    k = ["CHR", "POS", "REF_ALLELE", "ALT_ALLELE", "transcript_id"]
    assert len(p) == len(f) and (p[k].fillna("").astype(str).values == f[k].fillna("").astype(str).values).all()
    keys = []
    for r in f.itertuples():
        vr, va = r.variant_id.split(":", 2)[2].split(">")
        va = "" if pd.isna(va) else va
        cands = ([va] if vr == r.REF_ALLELE else []) + [r.REF_ALLELE[0] + va, va]
        hit = [c for c in cands if f"{r.CHR}-{r.POS}-{r.REF_ALLELE}-{c}" in input_keys]
        keys.append(f"{r.CHR}-{r.POS}-{r.REF_ALLELE}-{hit[0]}" if hit else None)
    f = f[[c for c in f.columns if c not in p.columns]]
    p = pd.concat([p, f], axis=1)
    p["key"] = keys
    assert p.key.notna().all(), p[p.key.isna()].head()
    return p


def collect(pred, nmd_tag, tag, features, pred_af=None, features_af=None):
    side = pd.read_csv(WORK / "input" / f"ptv_rows_{nmd_tag}.csv")
    p = read_pred(pred, features, set(side.key))
    if pred_af:  # sensitivity: missing AF set to the training median instead of predNMD's 1e-6 sentinel
        a = read_pred(pred_af, features_af, set(side.key))
        a = a[["key", "transcript_id", "nmd_trigger_probability"]].rename(
            columns={"nmd_trigger_probability": "nmd_trigger_probability_af_median"})
        p = p.merge(a, on=["key", "transcript_id"], how="left")
    p["txk"] = p.transcript_id.astype(str).str.split(".").str[0]
    side["txk"] = side.tx.astype(str).str.split(".").str[0]
    j = side.merge(p.drop(columns=["CHR", "POS", "REF_ALLELE", "ALT_ALLELE"]), on=["key", "txk"], how="left",
                   suffixes=("", "_pred"))
    assert len(j) == len(side), "duplicate predictions per allele x transcript"
    j["prednmd_status"] = np.where(j.nmd_trigger_probability.notna(), "predicted", "not_predicted")
    # why an allele has no prediction on our transcript, from the run's intermediate VCFs (IDs = our keys)
    run, sample = Path(pred).parent, Path(pred).name.split(".")[0]

    def vcf_ids(path):
        import gzip
        op = gzip.open if str(path).endswith(".gz") else open
        with op(path, "rt") as fh:
            return {l.split("\t", 3)[2] for l in fh if not l.startswith("#")}
    pc = vcf_ids(run / f"{sample}.protein_coding.vcf.gz")
    ptc = vcf_ids(run / f"{sample}.protein_coding.vcf.gz.stop_gained_frameshift.vcf")
    other_tx = set(p.key) - set(j.loc[j.prednmd_status == "predicted", "key"])
    j["prednmd_reason"] = np.select(
        [j.prednmd_status == "predicted", ~j.key.isin(pc), ~j.key.isin(ptc), j.key.isin(other_tx)],
        ["", "protein_coding_filter", "vep_not_stop_or_fs", "no_ptc_on_our_tx_fallback_tx"], "no_ptc_found")
    nmd = pd.read_csv(C.ANNOT / f"nmd_50nt_{nmd_tag}.csv")
    j = j.merge(nmd.drop(columns=["Gene", "hgvs_c", "kind"]), on=["dataset", "variant_id"], how="left")
    from analysis.plot_common import display_name
    j.insert(1, "dataset_display", j.dataset.map(display_name))  # `dataset` stays the join key with nmd_50nt
    out = C.ANNOT / f"prednmd_{tag}.csv"
    j.drop(columns=["txk"]).to_csv(out, index=False)
    print(f"wrote {out}: {len(j)} rows, predicted {int((j.prednmd_status == 'predicted').sum())}")
    print(j.groupby("allele_kind").prednmd_status.value_counts().unstack(fill_value=0).to_string())
    print(j.drop_duplicates("key").prednmd_reason.value_counts().to_string())


def _auc(y, s):
    from sklearn.metrics import roc_auc_score
    ok = pd.notna(y) & pd.notna(s)
    y, s = np.asarray(y[ok], dtype=int), np.asarray(s[ok], dtype=float)
    return (roc_auc_score(y, s), int(ok.sum()), int(y.sum())) if 0 < y.sum() < len(y) else (np.nan, int(ok.sum()), int(y.sum()))


def checks(tag, findlay_csv):
    from scipy.stats import pearsonr, spearmanr
    j = pd.read_csv(C.ANNOT / f"prednmd_{tag}.csv")
    L = [f"predNMD checks, prednmd_{tag}.csv ({len(j)} rows, {j.key.nunique()} unique alleles)", ""]
    u = j.drop_duplicates("key")
    L += ["Unique alleles by type x status:", u.groupby("allele_kind").prednmd_status.value_counts().unstack(fill_value=0)
          .to_string(), ""]
    pr = u[u.prednmd_status == "predicted"].copy()
    L += ["NMD-trigger calls (probability >= 0.5) by type, unique alleles:",
          pr.groupby("allele_kind").nmd_trigger_probability.agg(n="size", frac_trigger=lambda x: (x >= 0.5).mean(),
                                                               median="median").round(3).to_string(), ""]
    if "50nt_rule" in pr.columns:
        theirs = pr["50nt_rule"].astype(str).str.lower().map({"true": 1.0, "false": 0.0})
        both = theirs.notna() & pr.escape_50.notna()
        pr["agree50"] = np.where(both, theirs == pr.escape_50, np.nan)
        L += ["predNMD 50nt_rule vs our escape_50 (agreement, n):",
              pr[both].groupby("allele_kind").agree50.agg(["mean", "size"]).round(4).to_string()]
        if "CDS_position" in pr.columns:
            d = pd.to_numeric(pr.CDS_position, errors="coerce") - pr.ptc_cds
            pr["cds_diff"] = d
            L += ["", "PTC CDS position, predNMD minus ours (counts of differences):",
                  pr.groupby("allele_kind").cds_diff.apply(lambda x: x.value_counts().head(5).to_dict()).to_string()]
        dis = pr[both & (pr.agree50 == 0)]
        L += ["", f"50-nt disagreements: {len(dis)} (first 30)",
              dis[["key", "Gene", "hgvs_c", "allele_kind", "escape_50", "50nt_rule", "dist_last_ejj", "ptc_cds"]
                  + (["CDS_position"] if "CDS_position" in dis.columns else [])].head(30).to_string(), ""]
    if "AF" in pr.columns:
        af = pd.to_numeric(pr.AF, errors="coerce")
        L += [f"AF missing (imputed by predNMD as 1e-6): {int(af.isna().sum())} of {len(pr)}; AF > 0: {int((af > 0).sum())}"]
    if "nmd_trigger_probability_af_median" in pr.columns:
        a, b0 = pr.nmd_trigger_probability_af_median, pr.nmd_trigger_probability
        cross = (a >= 0.5) != (b0 >= 0.5)
        L += [f"AF sensitivity (missing AF = training median 6.57e-6): calls crossing 0.5: {int(cross.sum())} of {len(pr)} "
              f"(to escape {int(((b0 >= 0.5) & (a < 0.5)).sum())}, to trigger {int(((b0 < 0.5) & (a >= 0.5)).sum())}); "
              f"median |change| {np.nanmedian(np.abs(a - b0)):.4f}, max {np.nanmax(np.abs(a - b0)):.4f}",
              pr.assign(cross=cross).groupby("allele_kind").cross.sum().to_string()]
    L += [""]
    # BRCA1 Findlay reproduction (Su & Brenner Fig. 4: n = 130, Pearson -0.60, Spearman -0.64, 87 >= 0.5,
    # AUC 0.92 on PTCs >= 50 nt upstream of the last junction; truth = RNA score < -1)
    f = pd.read_csv(findlay_csv)
    f["c"] = f.hgvs_nt.str.split(":").str[1]
    b = j[j.dataset.str.startswith("BRCA1_Findlay") & (j.allele_kind == "SNV_stop")].copy()
    b["c"] = b.hgvs_c.str.split(":").str[1]
    b = b.merge(f[["c", "score_rna"]], on="c").dropna(subset=["score_rna", "nmd_trigger_probability"])
    p = b.nmd_trigger_probability
    y = (b.score_rna < -1).astype(int)
    early = b.escape_50 == 0
    a_all, a_early = _auc(y, p), _auc(y[early], p[early])
    a50 = _auc(y, 1 - b.escape_50)
    L += ["BRCA1 Findlay reproduction (stop-gain SNVs with RNA score):",
          f"  n {len(b)} (paper 130); probability >= 0.5: {int((p >= 0.5).sum())} (paper 87)",
          f"  Pearson {pearsonr(p, b.score_rna)[0]:.2f} (paper -0.60); Spearman {spearmanr(p, b.score_rna)[0]:.2f} (paper -0.64)",
          f"  AUC all {a_all[0]:.3f} (n {a_all[1]}, NMD {a_all[2]}); AUC PTC >= 50 nt upstream of last junction "
          f"{a_early[0]:.3f} (n {a_early[1]}, NMD {a_early[2]}; paper 0.92); 50-nt rule AUC all {a50[0]:.3f}"]
    if "nmd_trigger_probability_af_median" in b.columns:
        q = b.nmd_trigger_probability_af_median
        L += [f"  with missing AF = training median: >= 0.5 {int((q >= 0.5).sum())}; Pearson {pearsonr(q, b.score_rna)[0]:.2f}; "
              f"AUC all {_auc(y, q)[0]:.3f} (paper 0.81); early {_auc(y[early], q[early])[0]:.3f} (paper 0.92)"]
    L += [""]
    out = C.ANNOT / f"prednmd_{tag}_checks.txt"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("make-vcf")
    a.add_argument("--nmd-tag", default="20261208")
    b = sub.add_parser("collect")
    b.add_argument("--pred", required=True)
    b.add_argument("--nmd-tag", default="20261208")
    b.add_argument("--features", required=True, help="predNMD <sample>.features.txt (from --output-features)")
    b.add_argument("--pred-af-median", help="with_predictions.txt of the AF = training-median rerun")
    b.add_argument("--features-af-median", help="features.txt of the AF = training-median rerun")
    b.add_argument("--tag", default=pd.Timestamp.today().strftime("%Y%m%d"))
    c = sub.add_parser("checks")
    c.add_argument("--tag", default=pd.Timestamp.today().strftime("%Y%m%d"))
    c.add_argument("--findlay", default=str(WORK / "validation/mavedb/findlay_00000097-0-2_scores.csv"))
    args = ap.parse_args()
    if args.cmd == "make-vcf":
        make_vcf(args.nmd_tag)
    elif args.cmd == "collect":
        collect(args.pred, args.nmd_tag, args.tag, args.features, args.pred_af_median, args.features_af_median)
    else:
        checks(args.tag, args.findlay)


if __name__ == "__main__":
    main()
