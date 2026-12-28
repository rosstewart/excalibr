"""
Single definition of how the integrated variant dataframe becomes calibration input.

Two things live here so that no caller has to restate them:

* the row rules (curator ``Flag``, splice consequences, SpliceAI, which genes use
  ClinVar 2018), used by ``Scoreset`` and by every analysis that reports or
  repeats its filtering;
* the named *ingestion profiles*. A profile fixes the dataframe and the label
  rules together, because one without the other is not a dataset we have ever
  meant to analyse.

``v2_pp``       Default. September dataframe; stop/start/frameshift variants in
                cDNA assays are kept, LDLR uptake residues 107-233 are flagged.
``v3_pp``       ExCALIBR paper from 2026-12-28. The curators flagged start-loss,
                stop-loss, stop-gain and frameshift variants in cDNA assays and
                unflagged LDLR uptake residues 107-233. In assays that do not
                measure splicing, a synonymous variant classified P/LP loses its
                P/LP label only (it stays a synonymous / gnomAD member).
``v2_pp_ldlr``  Consequence paper, once it switches. September dataframe with only
                the LDLR uptake correction; labels as in ``v2_pp``.
"""
import hashlib
import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

GENES_2018 = frozenset({"BRCA1", "MSH2", "PTEN", "TP53"})
SPLICE_CONSEQUENCES = ("splice region", "splice_site_variant", "splice_acceptor_variant", "splice_donor_variant")
SPLICEAI_COLS = ("spliceAI_DS_AG", "spliceAI_DS_AL", "spliceAI_DS_DG", "spliceAI_DS_DL")
SPLICEAI_THRESHOLD = 0.2
FLAG_VALUE = "*"

_DATA = "/data/ross/assay_calibration"


@dataclass(frozen=True)
class IngestionProfile:
    name: str
    dataframe: str
    strip_plp_synonymous: bool = False

    def scoreset_kwargs(self) -> dict:
        """Extra ``Scoreset`` arguments this profile needs ({} for the default)."""
        return {"strip_plp_synonymous": True} if self.strip_plp_synonymous else {}


DEFAULT_PROFILE = "v2_pp"
PROFILES = {p.name: p for p in (
    IngestionProfile("v2_pp", f"{_DATA}/dataframe/integrated_variant_effect_dataset_pp_final.tsv.gz"),
    IngestionProfile("v3_pp", f"{_DATA}/dataframe/integrated_variant_effect_dataset_122826_cDNA_flagged.tsv.gz",
                     strip_plp_synonymous=True),
    IngestionProfile("v2_pp_ldlr", f"{_DATA}/v3_pp/data/integrated_variant_effect_dataset_pp_final_ldlr_uptake.tsv.gz"),
)}


def get_profile(name: Optional[str] = None) -> IngestionProfile:
    name = name or DEFAULT_PROFILE
    if name not in PROFILES:
        raise ValueError(f"Unknown ingestion profile {name!r}; choose from {sorted(PROFILES)}")
    return PROFILES[name]


def profile_for_path(dataframe: Optional[str]) -> IngestionProfile:
    """The profile that owns this file; the default for any other file."""
    if dataframe:
        real = os.path.realpath(dataframe)
        for p in PROFILES.values():
            if os.path.realpath(p.dataframe) == real:
                return p
    return get_profile()


def resolve_profile(name: Optional[str], dataframe: Optional[str]) -> "tuple[IngestionProfile, str]":
    """(profile, dataframe path) for a command line that may give either or both.

    With only a file, the profile is the one that owns it (v2_pp for any other
    file). Raises when an explicit profile and file disagree.
    """
    profile = get_profile(name) if name else profile_for_path(dataframe)
    if not dataframe:
        return profile, profile.dataframe
    real = os.path.realpath(dataframe)
    owner = next((p for p in PROFILES.values() if os.path.realpath(p.dataframe) == real), None)
    if owner is not None and owner.name != profile.name:
        raise ValueError(f"{dataframe} belongs to ingestion profile {owner.name!r}, but the profile in use is "
                         f"{profile.name!r}. Pass --ingestion-profile {owner.name}.")
    if owner is None and profile.name != DEFAULT_PROFILE:
        raise ValueError(f"Ingestion profile {profile.name!r} reads {profile.dataframe}, not {dataframe}.")
    return profile, dataframe


# ---------------------------------------------------------------------------
# Row rules
# ---------------------------------------------------------------------------

def uses_clinvar_2018(gene: str) -> bool:
    return gene in GENES_2018


def flagged_mask(df: pd.DataFrame) -> pd.Series:
    """Rows the curators excluded (``Flag == '*'``)."""
    if "Flag" not in df.columns:
        return pd.Series(False, index=df.index)
    return df["Flag"].eq(FLAG_VALUE)


def splice_consequence_mask(df: pd.DataFrame) -> pd.Series:
    """Rows with a splice-site / splice-region consequence."""
    return df["simplified_consequence"].str.lower().isin(SPLICE_CONSEQUENCES)


def spliceai_mask(df: pd.DataFrame, threshold: float = SPLICEAI_THRESHOLD) -> pd.Series:
    """Rows with any SpliceAI delta score >= threshold. Missing scores do not count."""
    cols = df[list(SPLICEAI_COLS)]
    return ~(cols.lt(threshold) | cols.isna()).all(axis=1)


def excluded_mask(df: pd.DataFrame, vep_splice_filter: bool = True,
                  spliceai_threshold: Optional[float] = SPLICEAI_THRESHOLD) -> pd.Series:
    """Rows ``Scoreset`` drops for the flag or splicing. Works on one or many datasets.

    (``Scoreset`` also drops rows without a numeric score.)
    """
    out = flagged_mask(df)
    no_splice = df["splice_measure"].ne("Yes")
    if vep_splice_filter:
        out = out | (no_splice & splice_consequence_mask(df))
    if spliceai_threshold is not None:
        out = out | (no_splice & spliceai_mask(df, spliceai_threshold))
    return out


# ---------------------------------------------------------------------------
# Proof that fits and calibration used the same input
# ---------------------------------------------------------------------------

def fit_input_sha256(scoreset) -> str:
    """Hash of exactly what is fitted: scores and sample memberships, in order."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(scoreset.scores, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(scoreset._sample_assignments, dtype=bool).tobytes())
    return h.hexdigest()


@lru_cache(maxsize=None)
def file_sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") \
            else hashlib.sha256(f.read()).hexdigest()


def fit_input_record(scoreset, profile_name: str, dataframe: str, dataframe_sha256: str) -> dict:
    return {
        "fit_input_sha256": fit_input_sha256(scoreset),
        "n_variants": int(scoreset.n_variants),
        "sample_counts": dict(zip(scoreset.sample_names, (int(c) for c in scoreset.sample_counts))),
        "ingestion_profile": profile_name,
        "dataframe": os.path.basename(dataframe),
        "dataframe_sha256": dataframe_sha256,
    }


def fit_inputs_path(fits_file) -> Path:
    """Where the input records of an aggregated fits file live."""
    p = Path(fits_file)
    return p.with_name(p.name.removesuffix(".gz").removesuffix(".json") + ".inputs.json")


def load_fit_inputs(fits_file) -> Optional[dict]:
    p = fit_inputs_path(fits_file)
    return json.loads(p.read_text()) if p.exists() else None


def check_fit_inputs(records: Optional[dict], hashes: dict, profile_name: str) -> list:
    """Problems found comparing each dataset's current input hash with its fits' record."""
    if records is None:
        if profile_name == DEFAULT_PROFILE:
            return []          # fits made before records existed
        return [f"no input records beside the fits, required for ingestion profile {profile_name!r}"]
    out = []
    for name, sha in hashes.items():
        if name not in records:
            out.append(f"{name}: no input record beside the fits")
        elif records[name]["fit_input_sha256"] != sha:
            out.append(f"{name}: fitted on different input (fits: profile "
                       f"{records[name].get('ingestion_profile')}, {records[name].get('sample_counts')})")
    return out
