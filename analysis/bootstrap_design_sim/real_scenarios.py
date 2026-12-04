"""Bootstrap-design simulation, Arm B: real-dataset scenarios.

Each simulated dataset is a real MV dataset (its production rows, readout
patterns, strata and sample memberships) with new scores drawn from a known
truth. The truth favours neither MV model: per class, each readout's scores
follow a Gaussian-kernel density fitted to that dataset's labelled controls,
and readouts are joined by a Gaussian copula with the class's own
between-readout correlation. The true density of any observed sub-vector x_S
is then closed form,
    f(x_S) = phi_{R_SS}(z_S) / prod_j phi(z_j) * prod_j f_j(x_j),
    z_j = Phi^-1(F_j(x_j)),
so every row's true log LR is exact.

Classes (from the real labels; rows labelled both P/LP and B/LB are left out
of the fit):
  P missense   P/LP, missense, no splice flag
  P null       other P/LP (PTV, splice-flagged, other); scored like LOF
  B            B/LB (all consequences); synonymous rows added if B/LB < 10
A P class with < MIN_CLASS rows borrows the pooled P/LP rows. Datasets whose
pooled P/LP or benign reference still has < MIN_CLASS rows are skipped (no
sign-safe way to borrow another dataset's scores).

Simulated rows:
  P/LP rows       their consequence class
  B/LB rows       benign
  rows in both    pathogenic with probability 0.5 (auxiliary; never evaluated)
  synonymous      benign (setting "synmis": 5% drawn as P null)
  gnomAD rows     hidden class, pathogenic with probability pi overall; with
                  coupling beta = 1 the probability follows the row's readout
                  pattern (P/LP share among labelled rows of that pattern,
                  shrunk to the average), as real coverage tracks domains
The oracle LR of a row is its consequence's P class vs B.

Overlap (settings main / ovl_mid / ovl_high): how far the classes overlap in
the population is not identifiable from the real data. ClinVar controls are
ascertained (labels often used the functional or predictor evidence itself),
so they are the clearest variants, and the gnomAD rows are a mixture whose
pathogenic share and overlap trade off against each other. The simulation
therefore spans overlap levels, each equally consistent with the observed
data: labelled rows are always drawn from the control kernels (so simulated
controls match the real ones), while each unlabelled (gnomAD-only or
synonymous-only) row looks like the other class with probability eps_P
(pathogenic rows drawn from the benign kernel: mechanism not captured by the
readouts) or eps_B (benign rows drawn from the pathogenic kernel). The true
class densities in the population are then
    f_P = (1 - eps_P) k_P + eps_P k_B,   f_B = (1 - eps_B) k_B + eps_B k_P,
and the oracle LR is f_P / f_B, still exact. eps = 0 is the earlier "main"
truth, bit for bit.

Workflow (paths are arguments; nothing here submits anything):
  1. dump: MV_SIM_DUMP=<dir> python hpc/prepare.py mv_all ... writes each
     dataset's real rows (hook in prepare._generate_bootstrap_fit_jobs).
  2. python -m analysis.bootstrap_design_sim.real_scenarios simulate <dump dir> <out dir> --reps 10
  3. bundles: MV_SIM_SCORES=<out dir>/<setting>/rep_<r> for prepare (scores
     swapped in before jobs are built) and for scoring (the same hook in the
     ms rebuild), so fitting and scoring are the production code.
"""
from __future__ import annotations

import argparse
import json
import pickle
import re
import os
import zlib
from pathlib import Path

import numpy as np
from scipy.special import expit, logit
from scipy.stats import norm

MIN_CLASS = 10
SETTINGS = {"main": dict(pi=0.25, beta=1.0, syn_path=0.0, eps_P=0.0, eps_B=0.0),
            "ovl_mid": dict(pi=0.25, beta=1.0, syn_path=0.0, eps_P=0.10, eps_B=0.05),
            "ovl_high": dict(pi=0.25, beta=1.0, syn_path=0.0, eps_P=0.25, eps_B=0.10),
            "pi10": dict(pi=0.10, beta=1.0, syn_path=0.0, eps_P=0.0, eps_B=0.0),
            "indep": dict(pi=0.25, beta=0.0, syn_path=0.0, eps_P=0.0, eps_B=0.0),
            "synmis": dict(pi=0.25, beta=1.0, syn_path=0.05, eps_P=0.0, eps_B=0.0),
            # pattern-weight simulation (2026-12-03): class densities differ
            # between the rows of a sparse readout's "domain" and the rest
            "subset": dict(pi=0.25, beta=1.0, syn_path=0.0, eps_P=0.0, eps_B=0.0, subset=True),
            # the subset truth with ovl_mid's class contamination (Ross
            # 2026-12-04): caps the true evidence near +4 / -3 points, so
            # overstatement can show (TP53's clean truths sit at +-8)
            "subset_ovl_mid": dict(pi=0.25, beta=1.0, syn_path=0.0, eps_P=0.10, eps_B=0.05, subset=True)}
# The "subset" truth (pattern-specific sample weights, Ross 2026-12-03). In
# "main", a class looks the same whichever readouts a variant was measured
# on. Here each class has a domain part and a core part with their own
# densities, both fitted to the real rows of that part: the domain is the
# rows measured on a sparse readout (TP53 KawOligo: tetramerisation-domain
# variants, WT-like on transactivation but monomeric) or the rows missing a
# readout (PTEN: measured on Mighell but not Matreyek). The true LR of a row
# is its part's P vs B. {dataset label prefix: (readout, domain = measured?)}
SUBSET_SPLIT = {"TP53_tp53_mv": ("KawOligo", True), "PTEN_mv": ("PTEN_Matreyek_2018", False)}
# Domain benign rows on a readout with (almost) no real benign rows there:
# drawn from the reference rows above a threshold, i.e. benign variants are
# WT-like on it (PTEN: 1 B/LB on Mighell; the alternative, the reference rows'
# full distribution with its low tail, is what "main" does).
SUBSET_B_CLEAN = {"PTEN_mv": ("PTEN_Mighell_2018", -1.0)}
OVERLAP_SETTINGS = ("main", "ovl_mid", "ovl_high")
ROLE = dict(P=0, B=1, g=2, s=3)


# ── hook used by hpc/prepare.py and the scoring rebuild ──────────────────

def _sample_matrix(ms):
    """(N, 4) bool over P/LP, B/LB, gnomAD, synonymous from the ms's named
    samples, read as hpc/prepare.sample_roles reads them. Auxiliary pathogenic
    samples (TP53 RPV, phenotype groups) count as P/LP here: their rows are
    drawn from the pathogenic class; sample memberships themselves are kept."""
    SA = np.asarray(ms.sample_assignments, bool)
    out = np.zeros((SA.shape[0], 4), bool)
    for j, name in enumerate(ms.sample_names):
        n = str(name).lower()
        k = (2 if ("population" in n or "gnomad" in n) else 3 if "synonymous" in n else
             1 if (n == "b/lb" or "benign" in n) else 0)
        out[:, k] |= SA[:, j]
    return out


def apply_hook(ms, dataset_label, annotations=None):
    """MV_SIM_DUMP=<dir>: write the real rows of `ms` (annotations: callable
    returning strata.row_annotations' DataFrame). MV_SIM_SCORES=<dir>: replace
    the scores with <dir>/<dataset_label>.npz's X (same rows; cells may only
    turn missing); returns None when the dataset was not simulated. Applied
    once per ms (cluster splits inherit it)."""
    if getattr(ms, "_sim_applied", False):
        return ms
    dump, sim = os.environ.get("MV_SIM_DUMP"), os.environ.get("MV_SIM_SCORES")
    if dump:
        ann = annotations() if annotations is not None else None
        X = np.asarray(ms.scores, float)
        np.savez_compressed(
            Path(dump) / f"{dataset_label}.npz", X=X, S=_sample_matrix(ms),
            consequence=np.asarray(ann["consequence"].astype(str) if ann is not None else ["missense"] * len(X), dtype=str),
            splice=np.asarray(ann["splice"].astype(bool) if ann is not None else np.zeros(len(X), bool)),
            dims=np.asarray([str(d) for d in ms.dataset_names]),
            keys=np.asarray([str(k) for k in ms.kept_variants], dtype=str))
    if sim:
        f = Path(sim) / f"{dataset_label}.npz"
        if not f.exists():  # dataset not simulated (a class with < MIN_CLASS rows): no jobs
            print(f"  {dataset_label}: not simulated, skipped")
            return None
        Xs = np.load(f)["X"]
        X0 = np.asarray(ms.scores, float)
        if Xs.shape != X0.shape or (np.isnan(X0) & ~np.isnan(Xs)).any():
            raise ValueError(f"{dataset_label}: simulated scores do not match the real rows ({Xs.shape} vs {X0.shape})")
        ms._scores = Xs
        if getattr(ms, "_scores_matrix", None) is not None and np.shape(ms._scores_matrix) == Xs.shape:
            ms._scores_matrix = Xs
    ms._sim_applied = True
    return ms


def apply_hook_by_match(ms):
    """Scoring side (mv_analysis.config): the rebuilt ms has no dataset label,
    so find its simulated file in MV_SIM_SCORES by readout names and shape."""
    if getattr(ms, "_sim_applied", False):
        return ms
    sim = Path(os.environ["MV_SIM_SCORES"])
    dims = tuple(str(d) for d in ms.dataset_names)
    shape = np.shape(ms.scores)
    hits = []
    for f in sorted(sim.glob("*.npz")):
        z = np.load(f)
        if tuple(z["dims"]) == dims and z["X"].shape == shape:
            hits.append(f.stem)
    if len(hits) != 1:
        raise ValueError(f"MV_SIM_SCORES: {len(hits)} simulated files match dims {dims} and shape {shape}: {hits}")
    os.environ.pop("MV_SIM_DUMP", None)
    return apply_hook(ms, hits[0])


# ── truth: KDE marginals + Gaussian copula per class ─────────────────────

KERNEL_DF = 4  # Student-t kernel: polynomial tails, so no class is ever ruled out absolutely
BANDWIDTHS = (1.0, 1.5, 2.0, 3.0)  # multipliers of Silverman's bandwidth tried per dataset
MAX_LEVELS = 6  # a readout with this many distinct values or fewer is treated as categorical


class Marginal:
    """Student-t kernel density (bandwidth = mult x Silverman) with exact pdf
    and cdf; the quantile is found by bisection on the exact cdf."""

    def __init__(self, x, mult=1.0):
        from scipy.stats import t as _t
        self._t = _t
        x = np.asarray(x, float)
        self.x = x
        sd = np.std(x, ddof=1) if len(x) > 1 else 1.0
        iqr = np.subtract(*np.percentile(x, [75, 25])) / 1.349 if len(x) > 1 else sd
        s = min(sd, iqr) if iqr > 0 else sd
        if not s > 0:  # (near) constant readout in this class: borrow a unit scale
            s = max(np.abs(x).mean() * 0.05, 1e-3)
        self.h = 0.9 * s * len(x) ** -0.2 * mult

    def _chunks(self, v, f):
        v = np.asarray(v, float)
        out = np.empty(len(v))
        step = max(1, 2_000_000 // max(len(self.x), 1))
        for i in range(0, len(v), step):
            out[i:i + step] = f(v[i:i + step])
        return out

    def logpdf(self, v):
        return self._chunks(v, lambda w: np.logaddexp.reduce(
            self._t.logpdf((w[:, None] - self.x[None, :]) / self.h, KERNEL_DF), axis=1)
            - np.log(len(self.x) * self.h))

    def cdf(self, v):
        return self._chunks(v, lambda w: self._t.cdf((w[:, None] - self.x[None, :]) / self.h, KERNEL_DF).mean(axis=1))

    def ppf(self, u):
        """Inverse cdf, interpolated on a grid that is dense (h/4 steps) around
        every data point and reaches far into the t tails."""
        if getattr(self, "_grid", None) is None:
            far = self.h * np.array([5e3, 1e3, 300, 100, 50, 20])
            g = np.unique(np.concatenate([
                (self.x[:, None] + self.h * np.linspace(-12, 12, 97)[None, :]).ravel(),
                self.x.min() - far, self.x.max() + far]))
            self._grid, self._gcdf = g, np.maximum.accumulate(self.cdf(g))
        return np.interp(np.asarray(u, float), self._gcdf, self._grid)


class Categorical:
    """A readout with few distinct values (e.g. TP53 oligomerisation state):
    class frequencies, smoothed toward the readout's overall frequencies."""

    def __init__(self, x, levels, overall):
        x = np.asarray(x, float)
        cnt = np.array([(x == v).sum() for v in levels], float)
        p = cnt + 2.0 * overall
        self.levels, self.p = np.asarray(levels, float), p / p.sum()

    def logpdf(self, v):
        v = np.asarray(v, float)
        idx = np.searchsorted(self.levels, v)
        idx = np.clip(idx, 0, len(self.levels) - 1)
        return np.log(self.p[idx])

    def sample(self, rng, n):
        return rng.choice(self.levels, size=n, p=self.p)


def _nearest_corr(R, shrink=0.05, floor=0.02):
    """Positive-definite correlation matrix, shrunk 5% toward the identity with
    eigenvalues floored, so near-collinear readouts (e.g. F9 combined, r up to
    0.96) do not make the copula density, and hence the true LR, explode."""
    R = (1 - shrink) * R + shrink * np.eye(len(R))
    w, V = np.linalg.eigh((R + R.T) / 2)
    R = (V * np.clip(w, floor, None)) @ V.T
    d = np.sqrt(np.diag(R))
    return R / np.outer(d, d)


def categorical_levels(X):
    """{readout: sorted levels} for readouts with <= MAX_LEVELS distinct values."""
    out = {}
    for j in range(X.shape[1]):
        v = np.unique(X[:, j][~np.isnan(X[:, j])])
        if 1 < len(v) <= MAX_LEVELS:
            out[j] = v
    return out


class ClassDensity:
    """Continuous readouts: t-kernel marginals joined by a Gaussian copula with
    the class's own correlation. Categorical readouts: independent of the
    rest given the class. The density of any observed sub-vector is exact."""

    def __init__(self, X, fallback_X, ref_X, mult=1.0, levels=None):
        D = X.shape[1]
        self.levels = levels or {}
        self.cont = [j for j in range(D) if j not in self.levels]
        self.m = {}
        for j in range(D):
            for src in (X, fallback_X, ref_X):
                v = src[:, j][~np.isnan(src[:, j])]
                if len(v) >= 5:
                    break
            if j in self.levels:
                allv = ref_X[:, j][~np.isnan(ref_X[:, j])]
                overall = np.array([(allv == lv).sum() + 1.0 for lv in self.levels[j]])
                self.m[j] = Categorical(v, self.levels[j], overall / overall.sum())
            else:
                self.m[j] = Marginal(v, mult)
        Z, Zr = self._z(X), self._z(ref_X)
        C = len(self.cont)
        R = np.eye(C)
        for a in range(C):
            for b in range(a + 1, C):
                for ZZ in (Z, Zr):
                    ok = ~np.isnan(ZZ[:, a]) & ~np.isnan(ZZ[:, b])
                    if ok.sum() >= 10:
                        R[a, b] = R[b, a] = np.corrcoef(ZZ[ok, a], ZZ[ok, b])[0, 1]
                        break
        self.R = _nearest_corr(np.nan_to_num(R))

    def _z(self, X):
        """Normal scores of the continuous readouts, (n, len(cont))."""
        Z = np.full((len(X), len(self.cont)), np.nan)
        for k, j in enumerate(self.cont):
            o = ~np.isnan(X[:, j])
            Z[o, k] = norm.ppf(np.clip(self.m[j].cdf(X[o, j]), 1e-12, 1 - 1e-12))
        return Z

    def sample(self, rng, n, R=None):
        R = self.R if R is None else R
        X = np.full((n, len(self.m)), np.nan)
        if self.cont:
            u = norm.cdf(rng.multivariate_normal(np.zeros(len(self.cont)), R, size=n))
            for k, j in enumerate(self.cont):
                X[:, j] = self.m[j].ppf(u[:, k])
        for j in self.levels:
            X[:, j] = self.m[j].sample(rng, n)
        return X

    def logpdf(self, X, R=None):
        """Log density of each row's observed sub-vector (NaN if none observed)."""
        R = self.R if R is None else R
        obs = ~np.isnan(X)
        lm = np.zeros(len(X))
        for j, m in self.m.items():
            o = obs[:, j]
            lm[o] += m.logpdf(X[o, j])
        out = np.where(obs.any(axis=1), lm, np.nan)
        if not self.cont:
            return out
        Z = self._z(X)
        oc = ~np.isnan(Z)
        keys = {}
        for i, o in enumerate(oc):
            if o.sum() > 1:
                keys.setdefault(o.tobytes(), []).append(i)
        for k, idx in keys.items():
            d = np.flatnonzero(oc[idx[0]])
            z = Z[np.ix_(idx, d)]
            Rs = R[np.ix_(d, d)]
            _, logdet = np.linalg.slogdet(Rs)
            q = np.einsum("ij,jk,ik->i", z, np.linalg.inv(Rs), z)
            out[idx] += -0.5 * (logdet + q - (z ** 2).sum(axis=1))
        return out


def load_dump(f):
    d = np.load(f, allow_pickle=True)  # our own dumps; early ones stored consequence as an object array
    return dict(X=d["X"], S=d["S"], consequence=np.asarray(d["consequence"], dtype=str),
                splice=np.asarray(d["splice"], bool), dims=np.asarray(d["dims"], dtype=str),
                keys=np.asarray(d["keys"], dtype=str) if "keys" in d.files else None)


def classes(dd):
    S, csq, spl = dd["S"], dd["consequence"], dd["splice"]
    P, B = S[:, 0] & ~S[:, 1], S[:, 1] & ~S[:, 0]
    mis = (csq == "missense") & ~spl
    return dict(P_missense=P & mis, P_null=P & ~mis, B=B, both=S[:, 0] & S[:, 1])


def fit_truth(dd, mult=1.0):
    X = dd["X"]
    c = classes(dd)
    Pall = c["P_missense"] | c["P_null"]
    ben = c["B"]
    if ben.sum() < MIN_CLASS:
        ben = ben | (dd["S"][:, 3] & ~dd["S"][:, 0])
    if Pall.sum() < MIN_CLASS or ben.sum() < MIN_CLASS:
        return None, dict(n_P=int(Pall.sum()), n_B=int(ben.sum()))
    ref = X[dd["S"][:, 2] | dd["S"][:, 3]] if (dd["S"][:, 2] | dd["S"][:, 3]).sum() >= 20 else X
    lv = categorical_levels(X)
    out = {"B": ClassDensity(X[ben], X[ben], ref, mult, lv)}
    for k in ("P_missense", "P_null"):
        rows = c[k] if c[k].sum() >= MIN_CLASS else Pall
        out[k] = ClassDensity(X[rows], X[Pall], ref, mult, lv)
    info = {k: int(v.sum()) for k, v in c.items()}
    info["P_missense_borrowed"] = bool(c["P_missense"].sum() < MIN_CLASS)
    info["P_null_borrowed"] = bool(c["P_null"].sum() < MIN_CLASS)
    info["benign_with_synonymous"] = bool(c["B"].sum() < MIN_CLASS)
    info["categorical_readouts"] = [str(dd["dims"][j]) for j in lv]
    return out, info


def _subset_spec(ds, table):
    return next((v for k, v in table.items() if ds.startswith(k)), None)


def domain_rows(dims, X, spec):
    """Rows in the domain: measured on (spec[1] True) or missing (False) the readout."""
    j = list(map(str, dims)).index(spec[0])
    m = ~np.isnan(X[:, j])
    return m if spec[1] else ~m


def fit_truth_subset(dd, ds, mult):
    """The "subset" truth: per class, a core and a domain ClassDensity (see
    SUBSET_SPLIT). A part with < 5 rows of a class falls back to the class
    as a whole (per readout, ClassDensity's own fallbacks still apply)."""
    spec = _subset_spec(ds, SUBSET_SPLIT)
    if spec is None:
        return None, {"subset": "no split readout for this dataset"}
    X, c = dd["X"], classes(dd)
    dom = domain_rows(dd["dims"], X, spec)
    Pall = c["P_missense"] | c["P_null"]
    ben = c["B"] if c["B"].sum() >= MIN_CLASS else c["B"] | (dd["S"][:, 3] & ~dd["S"][:, 0])
    if Pall.sum() < MIN_CLASS or ben.sum() < MIN_CLASS:
        return None, dict(n_P=int(Pall.sum()), n_B=int(ben.sum()))
    refm = dd["S"][:, 2] | dd["S"][:, 3]
    lv = categorical_levels(X)
    out, info = {"_domain": spec, "_dims": [str(d) for d in dd["dims"]]}, {"split": list(spec)}
    for part, pm in (("", ~dom), ("@dom", dom)):
        ref = X[refm & pm] if (refm & pm).sum() >= 20 else X[refm] if refm.sum() >= 20 else X
        def rows_for(r, fb):
            return r & pm if (r & pm).sum() >= 5 else (fb & pm if (fb & pm).sum() >= 5 else r)
        bX = X[rows_for(ben, ben)]
        clean = _subset_spec(ds, SUBSET_B_CLEAN) if part == "@dom" else None
        if clean is not None:
            jj = list(map(str, dd["dims"])).index(clean[0])
            nb = (~np.isnan(X[ben & pm, jj])).sum()
            if nb < 5:  # too few real benign rows on it: WT-like reference rows instead
                keep = refm & pm & (X[:, jj] > clean[1])
                extra = np.full((int(keep.sum()), X.shape[1]), np.nan)
                extra[:, jj] = X[keep, jj]
                bX = np.vstack([bX, extra])
                info["B@dom_clean"] = dict(readout=clean[0], above=clean[1], n_ref=int(keep.sum()), n_benign=int(nb))
        out["B" + part] = ClassDensity(bX, X[ben], ref, mult, lv)
        for k in ("P_missense", "P_null"):
            r = c[k] if c[k].sum() >= MIN_CLASS else Pall
            out[k + part] = ClassDensity(X[rows_for(r, Pall)], X[Pall], ref, mult, lv)
        info.update({f"n_P{part}": int((Pall & pm).sum()), f"n_B{part}": int((ben & pm).sum())})
    return out, info


def choose_bandwidth(dd, ds):
    """Bandwidth multiplier whose simulated gnomAD rows best match the real
    gnomAD rows (mean two-sample KS distance over continuous readouts, at
    pi = 0.25). The labelled controls are the clearest variants, so kernels
    fitted to them alone leave the classes too separated; the unlabelled
    population says how much the classes really overlap."""
    from scipy.stats import ks_2samp
    best = None
    for mult in BANDWIDTHS:
        truth, info = fit_truth(dd, mult)
        if truth is None:
            return None, info, None
        sm = simulate_one(truth, dd, ds, "main", 999_999)  # a draw used only to choose the bandwidth
        g = sm["gnomad"]
        ks = []
        for j in truth["B"].cont:
            a, b = dd["X"][g, j], sm["X"][g, j]
            a, b = a[~np.isnan(a)], b[~np.isnan(b)]
            if len(a) >= 20:
                ks.append(ks_2samp(a, b).statistic)
        score = float(np.mean(ks)) if ks else 0.0
        if best is None or score < best[0] - 1e-9:
            best = (score, mult, truth, info)
    score, mult, truth, info = best
    info = dict(info, bandwidth_multiplier=mult, gnomad_ks=round(score, 3))
    return truth, info, mult


def rng_for(dataset, setting, rep):
    return np.random.default_rng([zlib.crc32(dataset.encode()), zlib.crc32(setting.encode()), int(rep)])


def _gnomad_probs(dd, pi, beta, m=10.0):
    """Pathogenic probability per gnomAD row: pi on average, tilted by the
    P/LP share among labelled rows with the same readout pattern."""
    obs = ~np.isnan(dd["X"])
    pat = np.array([o.tobytes() for o in obs])
    c = classes(dd)
    P, B = c["P_missense"] | c["P_null"], c["B"]
    sbar = P.sum() / max(P.sum() + B.sum(), 1)
    sp = {}
    for k in set(pat):
        r = pat == k
        sp[k] = (P[r].sum() + m * sbar) / (P[r].sum() + B[r].sum() + m)
    t = np.array([logit(np.clip(sp[k], 1e-4, 1 - 1e-4)) - logit(sbar) for k in pat]) * beta
    g = dd["S"][:, 2] & ~dd["S"][:, 0] & ~dd["S"][:, 1]
    lo, hi = -20.0, 20.0
    for _ in range(80):
        a = (lo + hi) / 2
        if expit(a + t[g]).mean() < pi:
            lo = a
        else:
            hi = a
    return expit(a + t), g


def true_log_lr(truth, X, mis, eps_P=0.0, eps_B=0.0):
    """Exact population log LR of each row's observed readouts (see the
    module docstring for the overlap mixture; a "subset" truth uses the
    row's own part, domain or core)."""
    kp = np.where(mis, truth["P_missense"].logpdf(X), truth["P_null"].logpdf(X))
    kb = truth["B"].logpdf(X)
    if "_domain" in truth:
        dom = domain_rows(truth["_dims"], X, truth["_domain"])
        if dom.any():
            Xd = X[dom]
            kp[dom] = np.where(mis[dom], truth["P_missense@dom"].logpdf(Xd), truth["P_null@dom"].logpdf(Xd))
            kb[dom] = truth["B@dom"].logpdf(Xd)
    if eps_P == 0 and eps_B == 0:
        return kp - kb
    with np.errstate(divide="ignore"):
        fp = np.logaddexp(np.log1p(-eps_P) + kp, np.log(eps_P) + kb)
        fb = np.logaddexp(np.log1p(-eps_B) + kb, np.log(eps_B) + kp)
    return fp - fb


def simulate_one(truth, dd, dataset, setting, rep):
    cfg = SETTINGS[setting]
    rng = rng_for(dataset, setting, rep)
    X0 = dd["X"]
    n = len(X0)
    c = classes(dd)
    mis = (dd["consequence"] == "missense") & ~dd["splice"]
    pg, g = _gnomad_probs(dd, cfg["pi"], cfg["beta"])
    path = np.zeros(n, bool)
    path[c["P_missense"] | c["P_null"]] = True
    path[c["both"]] = rng.random(c["both"].sum()) < 0.5
    path[g] = rng.random(g.sum()) < pg[g]
    syn = dd["S"][:, 3] & ~dd["S"][:, 0] & ~dd["S"][:, 1] & ~g
    path[syn] = rng.random(syn.sum()) < cfg["syn_path"]
    # Which kernel each row's scores come from: its class, except that an
    # unlabelled row looks like the other class with probability eps (no
    # draws when eps = 0, so the main setting's stream is unchanged).
    look = path.copy()
    unl = ~(dd["S"][:, 0] | dd["S"][:, 1])
    for cls_is_p, eps in ((True, cfg.get("eps_P", 0.0)), (False, cfg.get("eps_B", 0.0))):
        if eps > 0:
            r = unl & (path == cls_is_p)
            look[r] = np.where(rng.random(r.sum()) < eps, not cls_is_p, cls_is_p)
    X = np.full(X0.shape, np.nan)
    parts = [("", np.ones(n, bool))]
    if "_domain" in truth:  # "subset" truth: domain rows from the domain densities
        dom = domain_rows(dd["dims"], X0, truth["_domain"])
        parts = [("", ~dom), ("@dom", dom)]
    for part, pm in parts:
        for key, rows in (("B", ~look & pm), ("P_missense", look & mis & pm), ("P_null", look & ~mis & pm)):
            if rows.any():
                X[rows] = truth[key + part].sample(rng, int(rows.sum()))
    X[np.isnan(X0)] = np.nan
    true_llr = true_log_lr(truth, X, mis, cfg.get("eps_P", 0.0), cfg.get("eps_B", 0.0))
    evaluated = (c["P_missense"] | c["P_null"] | c["B"])
    return dict(X=X, true_class=path.astype(np.int8), true_log_lr=true_llr, gnomad=g,
                evaluated=evaluated, prior=np.float64(cfg["pi"]), dims=dd["dims"], keys=dd["keys"],
                missense=mis, eps_P=np.float64(cfg.get("eps_P", 0.0)),
                eps_B=np.float64(cfg.get("eps_B", 0.0)), looks_pathogenic=look.astype(np.int8))


def _simulate_dataset(f, out_dir, reps, settings):
    ds = f.stem
    dd = load_dump(f)
    truth, info, mult = choose_bandwidth(dd, ds)
    if truth is None:
        print(f"{ds}: skipped (P/LP {info['n_P']}, benign {info['n_B']} < {MIN_CLASS})", flush=True)
        return ds, info
    if any(SETTINGS[s].get("subset") for s in settings):
        # one truth per output dir (oracle_for reads <out>/truth): simulate
        # "subset" into its own directory
        if not all(SETTINGS[s].get("subset") for s in settings):
            raise ValueError("simulate the subset setting into its own output directory")
        truth, sinfo = fit_truth_subset(dd, ds, mult)
        if truth is None:
            print(f"{ds}: skipped for subset ({sinfo})", flush=True)
            return ds, sinfo
        info = dict(info, **sinfo)
    (out_dir / "truth").mkdir(parents=True, exist_ok=True)
    with open(out_dir / "truth" / f"{ds}.pkl", "wb") as fh:
        pickle.dump(truth, fh)
    for s in settings:
        for r in range(reps):
            od = out_dir / s / f"rep_{r}"
            od.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(od / f"{ds}.npz", **simulate_one(truth, dd, ds, s, r))
    print(f"{ds}: {len(settings)} settings x {reps} replicates; {info}", flush=True)
    return ds, info


def simulate(dump_dir, out_dir, reps, settings=("main",), workers=8):
    from concurrent.futures import ProcessPoolExecutor
    dump_dir, out_dir = Path(dump_dir), Path(out_dir)
    files = sorted(dump_dir.glob("*.npz"))
    with ProcessPoolExecutor(workers) as ex:
        log = dict(ex.map(_simulate_dataset, files, [out_dir] * len(files), [reps] * len(files),
                          [tuple(settings)] * len(files)))
    with open(out_dir / "truth_log.json", "w") as fh:
        json.dump(log, fh, indent=1)


def oracle_for(dataset_name, ms, rep_dir):
    """Truth for each row of a scoring-time ms (possibly one calibration
    cluster of the dataset): true class and the true log LR of the readouts
    this ms has. rep_dir = MV_SIM_SCORES (<sim>/<setting>/rep_<r>); the truth
    densities sit in <sim>/truth/."""
    import pandas as pd
    label = re.sub(r"_cluster\d+", "", dataset_name)
    rep_dir = Path(rep_dir)
    sm = np.load(rep_dir / f"{label}.npz", allow_pickle=True)
    with open(rep_dir.parents[1] / "truth" / f"{label}.pkl", "rb") as fh:
        truth = pickle.load(fh)
    full_dims = [str(d) for d in sm["dims"]]
    cols = [full_dims.index(str(d)) for d in ms.dataset_names]
    Xr = np.asarray(ms.scores, float)
    # Rows are matched on their simulated scores over this ms's readouts (draws
    # from continuous densities, so unique); kept_variants labels are not stable
    # across processes for multi-SNV rows. Ties (e.g. a row seen only on a
    # categorical readout) are assigned in order; their truth is identical.
    def _key(r):
        return tuple(np.round(np.where(np.isnan(r), np.inf, r), 9))
    pool = {}
    for i, r in enumerate(np.asarray(sm["X"], float)[:, cols]):
        if not np.isnan(r).all():
            pool.setdefault(_key(r), []).append(i)
    empty = np.isnan(Xr).all(axis=1)  # no readout in this cluster: no truth (never scored)
    idx = np.array([-1 if e else (pool[_key(r)].pop(0) if pool.get(_key(r)) else -2) for r, e in zip(Xr, empty)])
    if (idx == -2).any():
        raise ValueError(f"{dataset_name}: {(idx == -2).sum()} rows not in the simulated dataset")
    j = np.where(idx >= 0, idx, 0)
    Xf = np.full((len(idx), len(full_dims)), np.nan)
    Xf[:, cols] = Xr
    mis = np.asarray(sm["missense"], bool)[j]
    eps = [float(sm[k]) if k in sm.files else 0.0 for k in ("eps_P", "eps_B")]
    llr = true_log_lr(truth, Xf, mis, *eps)
    ok = idx >= 0
    return pd.DataFrame({"true_class": np.where(ok, np.asarray(sm["true_class"])[j], -1),
                         "true_log_lr": np.where(ok, llr, np.nan),
                         "true_prior": float(sm["prior"]), "gnomad": ok & np.asarray(sm["gnomad"], bool)[j]})


def _pts(lo, hi, lc):
    """Production rule: +pv when p5 >= pv/8 log c, -pv when p95 <= -pv/8 log c."""
    pts = np.zeros(len(lo), int)
    for pv in range(1, 9):
        pts[lo >= pv / 8 * lc] = pv
    for pv in range(1, 9):
        pts[hi <= -pv / 8 * lc] = -pv
    return pts


def evaluate(root):
    """Score a simulation bundle's bootscheme_oob.csv files (written by
    mv_analysis.bootscheme_compare score with MV_SIM_SCORES set) against the
    oracle. Conditions are <root>/<candidate>/<setting>/rep_<r>/<subrun>.

    Points are taken two ways: as in production (each variant's estimated
    prior) and at the true prior (isolating the LR and its bootstrap spread).
    Per candidate x dataset x replicate:
      gnomAD rows (unlabelled, true class known): oracle recall (share of
        oracle-determinate rows given same-direction points), wrong direction,
        overstatement (more points than the oracle, same direction), band
        coverage (p5 <= true log LR <= p95), median log-LR bias;
      controls: MCC, determinate share, errors;
      prior bias (median estimated prior - true prior).
    Writes sim_eval.csv (rows) and sim_eval_summary.csv (mean over datasets
    and replicates, per candidate)."""
    import pandas as pd
    from src.assay_calibration.fit_utils.evidence_thresholds import get_tavtigian_constant
    root = Path(root)
    out = []
    for f in sorted(root.glob("*/*/rep_*/*/tau_0.1/bootscheme_oob.csv")):
        cand, setting, rep = f.parts[-6], f.parts[-5], int(f.parts[-4].split("_")[1])
        d = pd.read_csv(f)
        if "true_log_lr" not in d.columns:
            continue
        for (ds, cfg), g in d.groupby(["dataset", "config"]):
            lc_true = float(np.log(get_tavtigian_constant(round(float(g.true_prior.iat[0]), 4))))
            orc = _pts(g.true_log_lr.to_numpy(), g.true_log_lr.to_numpy(), lc_true)
            pt_true = _pts(g.p5.to_numpy(), g.p95.to_numpy(), lc_true)
            rec = dict(candidate=cand, setting=setting, rep=rep, dataset=ds, config=cfg,
                       prior_bias=float(np.median(g.prior_est - g.true_prior)))
            for tag, pts in (("", g.points.to_numpy()), ("_trueprior", pt_true)):
                gm = g.gnomad.to_numpy(bool)
                det = gm & (orc != 0)
                same = np.sign(pts) == np.sign(orc)
                tc = np.where(g.true_class.to_numpy() == 1, 1, -1)
                wrong = (pts != 0) & np.where(orc != 0, ~same, np.sign(pts) != tc)
                rec.update({
                    f"oracle_recall{tag}": float((same & (pts != 0))[det].mean()) if det.any() else np.nan,
                    f"wrong_direction{tag}": float(wrong[gm].mean()) if gm.any() else np.nan,
                    f"overstatement{tag}": float(((np.abs(pts) > np.abs(orc)) & same & (pts != 0))[gm].mean())
                    if gm.any() else np.nan,
                    f"determinate_gnomad{tag}": float((pts[gm] != 0).mean()) if gm.any() else np.nan})
                lab = g.label.to_numpy()
                ctl = lab >= 0
                tp = int(((pts > 0) & (lab == 1))[ctl].sum()); tn = int(((pts < 0) & (lab == 0))[ctl].sum())
                fp = int(((pts > 0) & (lab == 0))[ctl].sum()); fn = int(((pts < 0) & (lab == 1))[ctl].sum())
                den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
                rec.update({f"mcc{tag}": (tp * tn - fp * fn) / den if den else np.nan,
                            f"errors{tag}": fp + fn,
                            f"determinate_controls{tag}": float((pts[ctl] != 0).mean()) if ctl.any() else np.nan})
            lab = g.label.to_numpy()
            ctl = lab >= 0
            tp = int(((orc > 0) & (lab == 1))[ctl].sum()); tn = int(((orc < 0) & (lab == 0))[ctl].sum())
            fp = int(((orc > 0) & (lab == 0))[ctl].sum()); fn = int(((orc < 0) & (lab == 1))[ctl].sum())
            den = np.sqrt(float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
            rec.update(mcc_oracle=(tp * tn - fp * fn) / den if den else np.nan, errors_oracle=fp + fn)
            gm = g.gnomad.to_numpy(bool)
            rec.update(oracle_determinate=float((orc[gm] != 0).mean()) if gm.any() else np.nan,
                       band_coverage=float(((g.p5 <= g.true_log_lr) & (g.true_log_lr <= g.p95))[gm].mean())
                       if gm.any() else np.nan,
                       lr_bias=float(np.nanmedian((g.med_log_lr - g.true_log_lr)[gm])) if gm.any() else np.nan,
                       n_gnomad=int(gm.sum()), n_controls=int((g.label >= 0).sum()))
            out.append(rec)
    E = pd.DataFrame(out)
    E.to_csv(root / "sim_eval.csv", index=False)
    S = E.groupby(["setting", "candidate"]).mean(numeric_only=True).drop(columns=["rep"]).round(3)
    S.to_csv(root / "sim_eval_summary.csv")
    return E, S


def check(dump_dir, sim_dir, settings=None, rep=0):
    """Simulated vs real, per setting and dataset: each class's per-readout
    distribution (median, IQR, two-sample KS distance), its between-readout
    correlation, the gnomAD-only rows' per-readout KS distance (mean over
    readouts), and the oracle (share of gnomAD rows whose true LR reaches +-1
    point at the true prior, median true log LR by class). Settings default
    to every setting directory present. Writes sim_check.csv."""
    from scipy.stats import ks_2samp
    import pandas as pd
    from src.assay_calibration.fit_utils.evidence_thresholds import get_tavtigian_constant
    rows = []
    if settings is None:
        settings = [k for k in SETTINGS if (Path(sim_dir) / k / f"rep_{rep}").is_dir()]
    for setting, f in ((st, f) for st in settings for f in sorted(Path(dump_dir).glob("*.npz"))):
        g = Path(sim_dir) / setting / f"rep_{rep}" / f.name
        if not g.exists():
            continue
        dd, sm = load_dump(f), np.load(g)
        c = classes(dd)
        lc = float(np.log(get_tavtigian_constant(round(float(sm["prior"]), 4))))
        for cls in ("P_missense", "P_null", "B"):
            r = c[cls]
            if r.sum() < 5:
                continue
            for j, dim in enumerate(dd["dims"]):
                a, b = dd["X"][r, j], sm["X"][r, j]
                a, b = a[~np.isnan(a)], b[~np.isnan(b)]
                if len(a) < 5:
                    continue
                rows.append(dict(setting=setting, dataset=f.stem, cls=cls, readout=str(dim), n=len(a),
                                 real_median=np.median(a), sim_median=np.median(b),
                                 real_iqr=np.subtract(*np.percentile(a, [75, 25])),
                                 sim_iqr=np.subtract(*np.percentile(b, [75, 25])),
                                 ks=ks_2samp(a, b).statistic))
            if dd["X"].shape[1] > 1:
                cr = pd.DataFrame(dd["X"][r]).corr(min_periods=10).to_numpy()
                cs = pd.DataFrame(sm["X"][r]).corr(min_periods=10).to_numpy()
                iu = np.triu_indices_from(cr, 1)
                ok = np.isfinite(cr[iu]) & np.isfinite(cs[iu])
                if ok.any():
                    rows.append(dict(setting=setting, dataset=f.stem, cls=cls, readout="(correlation)", n=int(ok.sum()),
                                     real_median=np.median(cr[iu][ok]), sim_median=np.median(cs[iu][ok]),
                                     ks=np.median(np.abs(cr[iu][ok] - cs[iu][ok]))))
        llr, tc, gm = sm["true_log_lr"], sm["true_class"], sm["gnomad"]
        ks_g = []
        for j in range(dd["X"].shape[1]):
            a, b = dd["X"][gm, j], sm["X"][gm, j]
            a, b = a[~np.isnan(a)], b[~np.isnan(b)]
            if len(a) >= 20 and len(np.unique(a)) > MAX_LEVELS:
                ks_g.append(ks_2samp(a, b).statistic)
        rows.append(dict(setting=setting, dataset=f.stem, cls="oracle", readout="gnomAD rows", n=int(gm.sum()),
                         ks=float(np.mean(ks_g)) if ks_g else np.nan,
                         oracle_determinate=float((np.abs(llr[gm]) >= lc / 8).mean()),
                         pathogenic_share=float(tc[gm].mean()),
                         llr_pathogenic_median=float(np.nanmedian(llr[gm & (tc == 1)])),
                         llr_benign_median=float(np.nanmedian(llr[gm & (tc == 0)]))))
    out = pd.DataFrame(rows)
    out.to_csv(Path(sim_dir) / "sim_check.csv", index=False)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["simulate", "check", "evaluate"])
    ap.add_argument("dump_dir", help="dump dir (simulate, check) or bundle root (evaluate)")
    ap.add_argument("out_dir", nargs="?")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--settings", nargs="+", default=["main"], choices=list(SETTINGS))
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    # Call through the package so pickled truth objects are importable by the scorer.
    from analysis.bootstrap_design_sim import real_scenarios as _rs
    if a.cmd == "simulate":
        _rs.simulate(a.dump_dir, a.out_dir, a.reps, a.settings, a.workers)
    elif a.cmd == "check":
        check(a.dump_dir, a.out_dir)  # every setting simulated
    else:
        print(evaluate(a.dump_dir)[1].to_string())
