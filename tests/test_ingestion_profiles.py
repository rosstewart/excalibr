"""Shared ingestion rules and named profiles (data_utils/ingestion.py)."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import run_igvf_batch as rib  # noqa: E402
from src.assay_calibration.data_utils import ingestion as ing  # noqa: E402
from src.assay_calibration.data_utils.dataset import Scoreset  # noqa: E402
from src.assay_calibration.pipeline.config import PipelineConfig  # noqa: E402

STAR1 = "criteria provided, single submitter"


def _row(i, cons, sig=np.nan, gnomad=np.nan, flag="", splice="No", sai=0.0):
    return {"Gene": "G", "Dataset": "G_X", "ID": f"v{i}", "mavedb_variant_urn": f"urn:{i}", "Chrom": "1",
            "hg38_start": 100 + i, "aa_ref": "A", "aa_pos": float(i + 1), "aa_alt": "T", "hgvs_p": f"p.A{i + 1}T",
            "auth_reported_score": i / 10, "clinvar_sig_2025": sig, "clinvar_star_2025": STAR1,
            "clinvar_sig_2018": sig, "clinvar_star_2018": STAR1, "gnomad_MAF": gnomad,
            "simplified_consequence": cons, "ref_allele": "A", "alt_allele": "G", "Flag": flag,
            "splice_measure": splice, "spliceAI_DS_AG": sai, "spliceAI_DS_AL": np.nan,
            "spliceAI_DS_DG": 0.0, "spliceAI_DS_DL": 0.0}


def _df(splice="No"):
    return pd.DataFrame([
        _row(0, "missense_variant", "Pathogenic", splice=splice),
        _row(1, "synonymous_variant", "Pathogenic", splice=splice),               # P/LP synonymous
        _row(2, "synonymous_variant", "Pathogenic", gnomad=1e-4, splice=splice),  # ... also in gnomAD
        _row(3, "synonymous_variant", "Benign", splice=splice),
        _row(4, "missense_variant", "Benign", splice=splice),
        _row(5, "stop_gained", "Pathogenic", flag="*", splice=splice),
        _row(6, "missense_variant", "Pathogenic", sai=0.2, splice=splice),
        _row(7, "splice_donor_variant", "Pathogenic", splice=splice),
        _row(8, "missense_variant", gnomad=1e-4, splice=splice),
    ])


def _ss(df, **kw):
    return Scoreset(df, clinvar_release="2025", min_clinvar_star=1, **kw)


def test_strip_removes_only_the_plp_label_in_non_splicing_assays():
    off, on = _ss(_df()), _ss(_df(), strip_plp_synonymous=True)
    assert on._ids == off._ids and np.array_equal(on.scores, off.scores)      # rows and order unchanged
    diff = np.argwhere(on._sample_assignments != off._sample_assignments)
    assert diff.tolist() == [[1, 0], [2, 0]]                                  # P/LP column of the two rows
    assert on.sample_counts.tolist() == [1, 2, 2, 3]
    assert on.fit_input_sha256() != off.fit_input_sha256()


def test_strip_does_nothing_when_the_assay_detects_splicing():
    off, on = _ss(_df("Yes")), _ss(_df("Yes"), strip_plp_synonymous=True)
    assert on.fit_input_sha256() == off.fit_input_sha256()


@pytest.mark.parametrize("splice", ["No", "Yes"])
def test_excluded_mask_matches_scoreset(splice):
    df = _df(splice)
    kept = [v.ID for v in _ss(df).variants]
    assert df.ID[~ing.excluded_mask(df)].tolist() == kept
    assert kept == (["v0", "v1", "v2", "v3", "v4", "v8"] if splice == "No"
                    else ["v0", "v1", "v2", "v3", "v4", "v6", "v7", "v8"])


def test_default_profile_is_the_old_behaviour():
    assert ing.get_profile().name == "v2_pp" and ing.get_profile().scoreset_kwargs() == {}
    assert PipelineConfig(dataset_csv="", dataset_name="x", output_dir="/tmp").ingestion_profile == "v2_pp"


def test_profile_follows_the_file_and_conflicts_stop():
    v3 = ing.PROFILES["v3_pp"].dataframe
    assert PipelineConfig(dataset_csv=v3, dataset_name="x", output_dir="/tmp").ingestion_profile == "v3_pp"
    assert ing.resolve_profile(None, v3)[0].name == "v3_pp"
    assert ing.resolve_profile("v3_pp", None)[1] == v3
    for name, path in (("v2_pp", v3), ("v3_pp", ing.PROFILES["v2_pp"].dataframe), ("v3_pp", "/tmp/other.tsv")):
        with pytest.raises(ValueError):
            ing.resolve_profile(name, path)


def test_fit_input_check(tmp_path):
    ss = _ss(_df())
    rec = {"G_X": ing.fit_input_record(ss, "v2_pp", "/x/a.tsv.gz", "0")}
    good = {"G_X": ss.fit_input_sha256()}
    bad = {"G_X": _ss(_df(), strip_plp_synonymous=True).fit_input_sha256()}
    assert ing.check_fit_inputs(rec, good, "v3_pp") == []
    assert len(ing.check_fit_inputs(rec, bad, "v3_pp")) == 1
    assert len(ing.check_fit_inputs(rec, {"new": "h"}, "v3_pp")) == 1
    assert ing.check_fit_inputs(None, good, "v2_pp") == []          # fits older than the records
    assert len(ing.check_fit_inputs(None, good, "v3_pp")) == 1
    fits = tmp_path / "bootstrap_results.json.gz"
    ing.fit_inputs_path(fits).write_text(json.dumps(rec))
    assert ing.fit_inputs_path(fits).name == "bootstrap_results.inputs.json"
    assert ing.load_fit_inputs(fits) == rec


def test_every_fitted_component_count_is_used():
    boot = {"0": {"2c": 1, "3c": 1}, "1": {"2c": 1, "3c": None, "4c": 1, "10c": None}}
    assert rib.fitted_component_keys(boot) == ["2c", "3c", "4c"]
