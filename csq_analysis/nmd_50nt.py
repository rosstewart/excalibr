"""50-nt NMD rule for every assayed stop-gained and frameshift variant.

A premature termination codon (PTC) is predicted to escape nonsense-mediated decay (NMD) when it lies in the last
exon, or in the last 50 nt (sensitivity: 55 nt) of the penultimate exon. The rule is applied to the PTC, not the
variant: for a frameshift the new stop is found by applying the cDNA change to the transcript sequence and translating
to the first stop. The protein HGVS (p.XxxNNNYyyfsTerM) from the master dataframe gives the same stop independently,
and the two are compared.

Inputs (all local; the master dataframe has transcript, cDNA and protein changes but no exon structure):
  rows.pkl (consequence-paper rows), master dataframe (hgvs_p, Ensembl transcript),
  MANE v1.3 Ensembl GTF (GENCODE v46 fallback) for exons and CDS, Ensembl cDNA FASTA for transcript sequence.

status: seq (stop from the transcript sequence), hgvs_p (cDNA change not parseable, e.g. intronic; stop from the protein
HGVS), no_stop (no stop before the transcript end: escapes the junction rule), transcript_mismatch (the cDNA change's
reference base or stop disagrees with the model transcript; not called), unresolved, no_model, not_applicable
(start_lost / stop_lost).

Outputs in consequence_paper/annotations/: nmd_50nt_<tag>.csv (one row per PTV row) and
nmd_50nt_<tag>_by_dataset.csv.

Run:  nice -n 19 python -m csq_analysis.nmd_50nt [--tag 20261208]
"""
from __future__ import annotations

import argparse
import gzip
import re
from collections import defaultdict

import numpy as np
import pandas as pd

from csq_analysis import config as C

MASTER = "/data/ross/assay_calibration/dataframe/integrated_variant_effect_dataset_pp_final.tsv.gz"
MANE_GTF = "/data/dbs/mane/MANE.GRCh38.v1.3.ensembl_genomic.gtf.gz"
GENCODE_GTF = "/data/dbs/gencode/gencode.v46.annotation.gtf.gz"
CDNA = "/data/dbs/vep_data/fasta/Homo_sapiens.GRCh38.cdna.all.fa.bgz"
SUFFIX = "_clinvar_2018"
STOPS = {"TAA", "TAG", "TGA"}

ID_RE = re.compile(r"_(?P<gene>[^_]+)_(?P<chrom>[^_]+)_(?P<hgvs>(?:NM|NR|XM|XR|ENST)[\w.]*:c\..+)$")
P_FS = re.compile(r"p\.\(?[A-Z][a-z]{2}(\d+)(?:[A-Z][a-z]{2})?fs(?:Ter|\*)(\d+|\?)")
P_STOP = re.compile(r"p\.\(?[A-Z][a-z]{2}(\d+)(?:_[A-Z][a-z]{2}\d+)?(?:delins)?(?:Ter|\*)")
C_EDIT = re.compile(r"c\.(\d+)(?:_(\d+))?(del[ACGT]*ins[ACGT]+|delins[ACGT]+|del[ACGT]*|dup[ACGT]*|ins[ACGT]+|[ACGT]>[ACGT])$")


def strip(tx):
    return str(tx).split(".")[0]


def load_rows():
    r = pd.read_pickle(C.ANNOT / "rows.pkl")
    r = r[r.csq == "PTV"].copy()
    m = r.variant_id.str.extract(ID_RE)
    r["Gene"], r["Chrom"], r["hgvs_c"] = m.gene, m.chrom, m.hgvs
    r["kind"] = np.where(r.simplified_consequence.str.startswith("stop_gained"), "stop_gained",
                         np.where(r.simplified_consequence.str.startswith("frameshift"), "frameshift", "other_ptv"))
    return r


def load_master(datasets):
    cols = ["Dataset", "Gene", "Chrom", "hgvs_c", "hgvs_p", "Ensembl Transcript ID", "Strand", "hg38_start"]
    parts = []
    for ch in pd.read_csv(MASTER, sep="\t", usecols=cols, chunksize=200_000, low_memory=False, dtype=str):
        parts.append(ch[ch.Dataset.isin(datasets)])
    m = pd.concat(parts).rename(columns={"Ensembl Transcript ID": "tx"})
    return m.drop_duplicates(["Dataset", "Gene", "Chrom", "hgvs_c"])


def load_models(txs):
    """exons (transcript order, genomic start/end), strand, CDS genomic span and source per transcript (version-free)."""
    want = set(txs)
    out = {}
    for path, src in ((MANE_GTF, "MANE"), (GENCODE_GTF, "GENCODE")):
        need = want - set(out)
        if not need:
            break
        ex, cds, strand, ver = defaultdict(list), defaultdict(list), {}, {}
        with gzip.open(path, "rt") as fh:
            for line in fh:
                if line[0] == "#":
                    continue
                f = line.split("\t", 8)
                if f[2] not in ("exon", "CDS", "stop_codon"):
                    continue
                t = re.search(r'transcript_id "([^"]+)"', f[8]).group(1)
                k = strip(t)
                if k not in need:
                    continue
                ver[k], strand[k] = t, f[6]
                s, e = int(f[3]), int(f[4])
                if f[2] == "exon":
                    n = int(re.search(r"exon_number (\d+)", f[8]).group(1))
                    ex[k].append((n, s, e))
                else:
                    cds[k].append((s, e))
        for k in ex:
            out[k] = dict(tx=ver[k], src=src, strand=strand[k], exons=[(s, e) for _, s, e in sorted(ex[k])],
                          cds=(min(s for s, _ in cds[k]), max(e for _, e in cds[k])) if cds[k] else None)
    return out


def tx_pos(model, g):
    """1-based transcript coordinate of genomic position g (None if intronic)."""
    acc = 0
    for s, e in model["exons"]:
        if s <= g <= e:
            return acc + (g - s + 1 if model["strand"] == "+" else e - g + 1)
        acc += e - s + 1
    return None


def load_cdna(models):
    want = {strip(m["tx"]) for m in models.values()}
    seqs, cur, buf = {}, None, []
    with gzip.open(CDNA, "rt") as fh:
        for line in fh:
            if line[0] == ">":
                if cur:
                    seqs[cur[0]] = (cur[1], "".join(buf))
                t = line[1:].split()[0]
                cur = (strip(t), t) if strip(t) in want else None
                buf = []
            elif cur:
                buf.append(line.strip())
    if cur:
        seqs[cur[0]] = (cur[1], "".join(buf))
    return seqs


def annotate_models(models, seqs):
    """Add cds_start (tx coord of c.1), junctions (tx coord of last nt of each non-last exon), seq, checks."""
    for k, m in models.items():
        lens = [e - s + 1 for s, e in m["exons"]]
        m["junctions"] = list(np.cumsum(lens)[:-1])
        m["exon_ends"] = list(np.cumsum(lens))
        m["tx_len"] = int(sum(lens))
        a, b = m["cds"]
        first = a if m["strand"] == "+" else b
        m["cds_start"] = tx_pos(m, first)
        ver, seq = seqs.get(k, (None, None))
        m["cdna_tx"], m["seq"] = ver, seq
        m["seq_ok"] = bool(seq) and len(seq) == m["tx_len"] and seq[m["cds_start"] - 1:m["cds_start"] + 2] == "ATG"
    return models


def apply_edit(cds_seq, hgvs):
    """mutant CDS+3'UTR, wt start of the edit (CDS coord), length change, ref-check flag; None if not parseable."""
    m = C_EDIT.search(hgvs)
    if not m:
        return None
    a = int(m.group(1))
    b = int(m.group(2)) if m.group(2) else a
    op = m.group(3)
    i, j = a - 1, b
    if j > len(cds_seq):
        return None
    if ">" in op:
        ref, alt = op[0], op[2]
        return cds_seq[:i] + alt + cds_seq[j:], a, 0, cds_seq[i] == ref
    if op.startswith("dup"):
        ref = op[3:]
        return cds_seq[:j] + cds_seq[i:j] + cds_seq[j:], b + 1, j - i, (not ref) or cds_seq[i:j] == ref
    if op.startswith("ins"):
        ins = op[3:]
        return cds_seq[:a] + ins + cds_seq[a:], a + 1, len(ins), b == a + 1
    if "ins" in op:  # delins / delXXXinsYYY
        ins = op.split("ins")[1]
        ref = op[3:].split("ins")[0]
        return cds_seq[:i] + ins + cds_seq[j:], a, len(ins) - (j - i), (not ref) or cds_seq[i:j] == ref
    ref = op[3:]
    return cds_seq[:i] + cds_seq[j:], a, -(j - i), (not ref) or cds_seq[i:j] == ref


def first_stop(seq):
    for c in range(0, len(seq) - 2, 3):
        if seq[c:c + 3] in STOPS:
            return c // 3 + 1
    return None


def protein_stop(hgvs_p, kind):
    if not isinstance(hgvs_p, str):
        return None, "no_hgvs_p"
    if kind == "frameshift":
        m = P_FS.search(hgvs_p)
        if not m:
            return None, "unparsed"
        if m.group(2) == "?":
            return None, "no_stop"
        return int(m.group(1)) + int(m.group(2)) - 1, "ok"
    m = P_STOP.search(hgvs_p)
    return (int(m.group(1)), "ok") if m else (None, "unparsed")


def classify(model, codon, edit_start, delta):
    """PTC position relative to exon junctions in the mutant mRNA."""
    cs = model["cds_start"]
    ptc_mut = cs + 3 * (codon - 1)  # tx coord (mutant) of first nt of the PTC
    edit_tx = cs + edit_start - 1
    shift = lambda x: x + delta if (delta and x >= edit_tx) else x
    ends = [shift(x) for x in model["exon_ends"]]
    exon = next((n for n, e in enumerate(ends, 1) if ptc_mut <= e), len(ends))
    n_ex = len(ends)
    if n_ex == 1:
        dist = np.nan
    else:
        dist = ends[-2] - ptc_mut + 1  # nt from PTC first nt to the last junction (<=0: last exon)
    ex_len = ends[exon - 1] - (ends[exon - 2] if exon > 1 else 0)
    return dict(ptc_cds=3 * (codon - 1) + 1, ptc_exon=exon, n_exons=n_ex, dist_last_ejj=dist,
                ptc_exon_len=ex_len)


def run(tag):
    rows = load_rows()
    nmd = pd.read_csv(C.ASSAY_CONTEXT)
    rows = rows.merge(nmd[["dataset", "context", "detects_nmd"]], on="dataset", how="left")
    rows["ds_master"] = rows.dataset.str.replace(SUFFIX, "", regex=False)
    mast = load_master(set(rows.ds_master))
    rows = rows.merge(mast, left_on=["ds_master", "Gene", "Chrom", "hgvs_c"],
                      right_on=["Dataset", "Gene", "Chrom", "hgvs_c"], how="left")
    rows["txk"] = rows.tx.map(lambda t: strip(t) if isinstance(t, str) else None)
    models = load_models(set(rows.txk.dropna()))
    models = {k: m for k, m in models.items() if m["cds"]}
    models = annotate_models(models, load_cdna(models))

    recs = []
    for r in rows.itertuples():
        out = dict(status="", stop_seq=None, stop_p=None, p_status=None, ref_ok=None, model_src=None, model_tx=None)
        m = models.get(r.txk) if r.txk else None
        if r.kind == "other_ptv":
            out["status"] = "not_applicable"
        elif m is None:
            out["status"] = "no_model"
        else:
            out["model_src"], out["model_tx"] = m["src"], m["tx"]
            out["stop_p"], out["p_status"] = protein_stop(r.hgvs_p, r.kind)
            ed = apply_edit(m["seq"][m["cds_start"] - 1:], r.hgvs_c) if m["seq_ok"] and isinstance(r.hgvs_c, str) else None
            delta, edit_start = 0, None
            if ed is not None:
                mut, edit_start, delta, out["ref_ok"] = ed
                out["stop_seq"] = first_stop(mut)
            # the sequence and the protein HGVS must agree when both exist; a reference mismatch or a disagreement
            # means the cDNA change is on a different transcript than the model (e.g. PAX6 NM_001368894.2)
            agree = out["stop_p"] is None or out["stop_seq"] == out["stop_p"]
            if ed is not None and (not out["ref_ok"] or (out["stop_seq"] is not None and not agree)):
                codon, out["status"] = None, "transcript_mismatch"
            elif out["stop_seq"] is not None:
                codon, out["status"] = out["stop_seq"], "seq"
            elif out["stop_p"] is not None:
                codon, out["status"] = out["stop_p"], "hgvs_p"
                if edit_start is None:  # position of the change from hgvs_c for the junction shift
                    mm = re.search(r"c\.(\d+)", str(r.hgvs_c))
                    edit_start = int(mm.group(1)) if mm else 1
            else:
                codon = None
                out["status"] = "no_stop" if out["p_status"] == "no_stop" or (ed is not None and out["stop_seq"] is None) \
                    else "unresolved"
            if codon is not None:
                out.update(classify(m, codon, edit_start, delta if out["status"] == "seq" else _delta(r.hgvs_c)))
        recs.append(out)
    res = pd.concat([rows.reset_index(drop=True), pd.DataFrame(recs)], axis=1)
    d = res.dist_last_ejj
    last = (res.ptc_exon == res.n_exons) | (res.n_exons == 1)
    for nt in (50, 55):
        res[f"escape_{nt}"] = np.where(res.ptc_exon.isna(), np.nan, (last | (d <= nt)).astype(float))
    res.loc[res.status == "no_stop", ["escape_50", "escape_55"]] = 1.0  # no stop in the transcript: no EJC rule
    res["start_proximal_150"] = np.where(res.ptc_cds.isna(), np.nan, (res.ptc_cds <= 150).astype(float))
    res["long_exon_407"] = np.where(res.ptc_exon_len.isna(), np.nan, (res.ptc_exon_len > 407).astype(float))
    res["seq_vs_p_agree"] = np.where(res.stop_seq.notna() & res.stop_p.notna(), (res.stop_seq == res.stop_p).astype(float),
                                     np.nan)
    keep = ["dataset", "variant_id", "Gene", "hgvs_c", "hgvs_p", "kind", "score", "plp", "blb", "vus", "pop",
            "context", "detects_nmd", "model_src", "model_tx", "status", "stop_seq", "stop_p", "seq_vs_p_agree",
            "ref_ok", "ptc_cds", "ptc_exon", "n_exons", "dist_last_ejj", "ptc_exon_len", "escape_50", "escape_55",
            "start_proximal_150", "long_exon_407"]
    res = res[keep]
    res.to_csv(C.ANNOT / f"nmd_50nt_{tag}.csv", index=False)

    s = res[res.kind != "other_ptv"]
    g = []
    for ds, x in s.groupby("dataset"):
        p = x[x.plp.astype(bool)]
        row = dict(dataset=ds, context=x.context.iloc[0], detects_nmd=x.detects_nmd.iloc[0],
                   n_ptv=len(x), n_resolved=int(x.escape_50.notna().sum()),
                   n_plp_ptv=len(p), n_plp_stop=int((p.kind == "stop_gained").sum()),
                   n_plp_fs=int((p.kind == "frameshift").sum()),
                   n_plp_escape50=int(p.escape_50.eq(1).sum()), n_plp_escape55=int(p.escape_55.eq(1).sum()),
                   n_plp_unresolved=int(p.escape_50.isna().sum()),
                   n_escape50=int(x.escape_50.eq(1).sum()))
        e, n = x[x.escape_50 == 1].score, x[x.escape_50 == 0].score
        row.update(med_score_escape=e.median() if len(e) else np.nan, med_score_nmd=n.median() if len(n) else np.nan)
        g.append(row)
    by = pd.DataFrame(g).sort_values(["detects_nmd", "n_plp_ptv"], ascending=[False, False])
    by.to_csv(C.ANNOT / f"nmd_50nt_{tag}_by_dataset.csv", index=False)
    print(res.status.value_counts().to_string())
    print("seq vs hgvs_p agreement:", res.seq_vs_p_agree.mean(), "n", res.seq_vs_p_agree.notna().sum())
    print(by[by.detects_nmd == "Yes"].to_string())
    return res, by


def _delta(hgvs):
    """length change of a cDNA edit (for hgvs_p-derived stops)."""
    m = C_EDIT.search(str(hgvs))
    if not m:
        return 0
    a = int(m.group(1))
    b = int(m.group(2)) if m.group(2) else a
    op = m.group(3)
    if ">" in op:
        return 0
    if op.startswith("dup"):
        return b - a + 1
    if op.startswith("ins"):
        return len(op[3:])
    if "ins" in op:
        return len(op.split("ins")[1]) - (b - a + 1)
    return -(b - a + 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="20261208")
    run(ap.parse_args().tag)
