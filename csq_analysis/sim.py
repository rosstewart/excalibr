"""Paper simulation (Phase 4): the consequence-aware strata model and the standard refits against exact truth.

Data come from the consequence-cell generative model (analysis/consequence_cells_sim/generate.py; Gaussian score
classes, exact per-consequence priors and LRs) with exact sample counts and one paper-only option, blb_mis_shift (truly
benign missense score at -delta instead of 0, as when benign missense are mildly hypomorphic but tolerated; CanVIG
Box 2D). Every replicate goes through the paper's own pipeline:

    strata fit      csq_analysis.strata_uni strata + csq_analysis.fits.fit_records (config per cell, default S1_m5),
                    Gaussian components, then every paper arm (csq_analysis.calibrate.calibrate_arm) under both mappings
    criteria        csq_analysis.criteria on the strata fits (gamma_c, d_gamma, tv_D, tv_B, provisional flags)
    standard refits std_pool and std_misctl (missense P/LP and B/LB; gnomAD missense prior) plus std_misctl_bref (same
                    fits, B/LB-only benign reference), as run_igvf_batch calibrates them; first STD_REPS replicates
                    only (they cost ~4x the strata fit per bootstrap)
Each calibration is scored on 10k held-out population draws of the consequence it calibrates (pooled arms on every
consequence): prior error, |log LR| error, posterior overstatement, points vs truth points under the same mapping, and
label-level rates (pathogenic with benign evidence, pathogenic with pathogenic evidence, benign with pathogenic evidence,
benign with benign evidence). Truth also gives the true gamma_c, d_gamma and tv_D (mech_overlap.sim_truth) for the
criteria.

Experiments (design(); frozen with the git hash in bundle.json):
    SA  pooling cost vs true d_gamma / tv_D, both directions: missense detected share x PTV LoF share x PTV location
    SB  benign reference: benign-missense shift x number of missense B/LB
    SC  PTV prior: gnomAD PTV count x true PTV prior
    SD  bootstrap scheme / min stratum x dataset size (strata fit config per cell)
    SF  minimum n: missense P/LP x missense B/LB counts
    SG  (opt-in, not in EXPERIMENTS) severity direction: PTVs LESS severe than missense (ptv_loc < 1, e.g. dominant-
        negative missense), the direction where pooling can overstate missense pathogenic evidence; SA has only > 1
    SM  (opt-in) misspecification: the fitted K below the true class count (mild / moderate intermediate pathogenic
        classes, PTV LoF at its own location), next to the correctly specified fit and one K + 1 fit; every other
        experiment fits K = the true class count
    SX  (opt-in) crossed design for LR- and posterior-level targets: true missense prior 0.03-0.6 (every other
        experiment has 0.097) x detection, PTV severity and benign-missense shift (each in both directions), plus a
        seeded space-filling block over all generative factors incl. skew-normal classes (fit with skew-normal
        components), label noise, assay type, control mix and size
    SL  (opt-in) selection noise in the B/LB missense labels (blb_sel_shift: only the labelled sample shifted) vs a
        real population shift (blb_mis_shift), x B/LB missense n x assay; see _design_sl
    ST  (opt-in) a hypomorphic TAIL of truly benign missense (blb_mis_tail: a share of benign missense score in the
        intermediate class, population and truth included) instead of a shift of the whole class, x B/LB missense n x
        assay; see _design_st
    SK  (opt-in) clean ablation of consequence-specific components: the pooled strata fit at the true pooled K and at
        K - 1 (underspecified) vs per-consequence fits (missense, PTV) at their own true K and own K + 1, for PTV
        location shifts small to large and a missense-only hypomorphic class; missense AND PTV scored against the
        exact LR; held-out log-likelihood recorded for choosing the per-consequence K; see _design_sk / run_cell_sk

    python -m csq_analysis.sim make <out_dir> [--reps 20] [--B 50] [--R 8] [--experiments SA,SB,...]
                                    [--arms pool,mis_Ball] [--mappings tavtigian] [--no-std] [--variants]
    python -m csq_analysis.sim run <out_dir> --index 0 --per-index 8 --workers 16      (hpc/submit_csq.sh, MODULE)
    python -m csq_analysis.sim collect <out_dir>
    python -m csq_analysis.sim smoke [--B 4 --R 2]
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
import os
import subprocess
import time
import warnings
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
MAPPINGS = ("tavtigian", "lp_anchored")
B_DEFAULT, R_DEFAULT, REPS = 50, 8, 20
STRATA_ARMS = ("pool", "mis", "mis_Ball", "mis_Bmis_syn", "mis_gall", "ptv_poolprior", "ptv_gptv", "ptv_gmisptv",
               "ptv_gall")
STD_ARMS = ("std_pool", "std_misctl", "std_misctl_bref")
STD_REPS = 10
EXPERIMENTS = ("SA", "SB", "SC", "SD", "SF")


def _eval_csqs(arm):
    arm = arm.split("@")[0]                      # "<arm>@<src>": arm's composition at the prior of arm src
    if arm in ("pool", "std_pool"):
        return ("missense", "PTV", "synonymous")
    if arm.startswith("syn_"):                   # SY synonymous calibrations (2026-12-09)
        return ("synonymous",)
    return ("PTV",) if arm.startswith("ptv") else ("missense",)


# ── design ───────────────────────────────────────────────────────────────────────────────────────────────────────

def _mis_mech(g):
    """Missense mechanism shares with measured share g in a fitness assay (stability:activity kept at 0.53:0.47)."""
    st = round(g * 0.53, 4)
    return dict(stability=st, activity=round(g - st, 4), other=round(1 - g, 4))


def _cell(exp, size="mid", **over):
    from analysis.consequence_cells_sim import generate as G
    over.setdefault("assay", "fitness")          # SN / SR set it per cell; cell_id never includes assay
    return G.make_cell(exp, size, "realistic", **over)


def _blb(n_mis, n_syn=55):
    return dict(n_blb=n_syn + n_mis, blb_mix=dict(synonymous=n_syn / (n_syn + n_mis), missense=n_mis / (n_syn + n_mis),
                                                  PTV=0.0))


SX_PRIORS = (0.02, 0.09, 0.2, 0.3, 0.45, 0.6)      # protein-pathogenic missense share (true prior adds splicing)
SX_DETECTION = {"mis_less": (0.5, 0.95), "mis_mild_less": (0.8, 0.95), "similar": (0.95, 0.95),
                "mis_more": (0.95, 0.5)}           # (missense measured share g, PTV LoF share tau)
SX_LHS_N, SX_LHS_SEED = 150, 20261203


def _design_sx():
    """SX (opt-in): crossed design over the true missense prior, for LR- and posterior-level targets. Every earlier
    experiment has a true missense prior of 0.097; here it varies 0.03-0.6, crossed with detection (both directions),
    PTV severity (both directions) and the benign-missense shift (both directions), plus a seeded space-filling block
    over every generative factor (prior, detection, severity, shift, kappa, size, label noise, skew-normal classes,
    assay type, control mix, hypomorphs, B/LB-missense count)."""
    out = []
    pp = lambda p: dict(missense=p)                                             # noqa: E731
    # 1. prior x detection x size
    for p, (g, tau), size in itertools.product(SX_PRIORS, SX_DETECTION.values(), ("mid", "large")):
        out.append(_cell("SX", size, kappa=3.5, pi_prot=pp(p), mis_mech=_mis_mech(g), tau_ptv=tau))
    # 2. prior x PTV severity (PTVs less severe 0.5 / 0.75, more severe 1.5)
    for p, loc in itertools.product(SX_PRIORS, (0.5, 0.75, 1.5)):
        out.append(_cell("SX", "mid", kappa=3.5, pi_prot=pp(p), mis_mech=_mis_mech(0.8), ptv_loc=loc))
    # 3. prior x benign-missense shift (toward abnormal > 0, toward normal < 0), 30 missense B/LB
    for p, dl in itertools.product(SX_PRIORS, (-0.6, -0.3, 0.0, 0.3, 0.6)):
        out.append(_cell("SX", "mid", kappa=3.5, pi_prot=pp(p), mis_mech=_mis_mech(0.8), blb_mis_shift=dl,
                         **_blb(30)))
    # 4. space-filling block (Latin hypercube on the continuous factors, seeded draws on the discrete ones)
    rng = np.random.default_rng(SX_LHS_SEED)
    n = SX_LHS_N
    lhs = (np.argsort(rng.random((4, n)), axis=1) + rng.random((4, n))) / n
    pri = np.exp(np.log(0.02) + lhs[0] * (np.log(0.6) - np.log(0.02)))          # log-uniform prior
    g_ = 0.4 + 0.6 * lhs[1]
    tau = 0.5 + 0.5 * lhs[2]
    shift = np.where(rng.random(n) < 0.4, 0.0, -0.6 + 1.2 * lhs[3])
    for i in range(n):
        size = rng.choice(["small", "mid", "large"], p=[0.35, 0.5, 0.15])
        over = dict(kappa=float(rng.choice([2.0, 3.5, 5.0])), pi_prot=pp(round(float(pri[i]), 3)),
                    mis_mech=_mis_mech(round(float(g_[i]), 2)), tau_ptv=round(float(tau[i]), 2),
                    assay=str(rng.choice(["fitness", "abundance"], p=[0.6, 0.4])))
        loc = float(rng.choice([0.5, 0.75, 1.0, 1.0, 1.0, 1.25, 1.5, 2.0]))
        if loc != 1.0:
            over["ptv_loc"] = loc
        if shift[i] != 0:
            over["blb_mis_shift"] = round(float(shift[i]), 2)
        eb = float(rng.choice([0.0, 0.0, 0.05, 0.15]))
        if eb:
            over["eta_b"] = eb
        if rng.random() < 0.4:
            over["shape"] = "skew"
        if rng.random() < 0.15:
            over["hypomorph"] = True
        nb = int(rng.choice([0, 0, 10, 30]))                 # 0: the mix's own B/LB-missense share
        mix = str(rng.choice(["balanced", "realistic", "extreme"], p=[0.25, 0.5, 0.25]))
        if nb:
            from analysis.consequence_cells_sim.generate import MIXES, SIZES
            over.update(_blb(nb, n_syn=max(5, round(SIZES[str(size)][1] * MIXES[mix][0]))))
        c = _make_cell_mix("SX", str(size), mix, **over)
        c["sx_block"] = "lhs"
        out.append(c)
    for c in out:
        c.setdefault("sx_block", "crossed")
    # 5. missense P/LP n x detection x prior (20 PTV P/LP fixed): separates the sample-size artifact (small-n bias
    #    of the missense arm's median, its bound width) from the true consequence shift
    for nm, det, p in itertools.product((5, 10, 20, 40, 80), ("mis_less", "similar", "mis_more"), (0.09, 0.3)):
        g, tau = SX_DETECTION[det]
        out.append(dict(_cell("SX", "mid", kappa=3.5, pi_prot=pp(p), mis_mech=_mis_mech(g), tau_ptv=tau,
                              n_plp=nm + 20, plp_mix=dict(synonymous=0.0, missense=nm / (nm + 20), PTV=20 / (nm + 20))),
                         sx_block="n_x_detection"))
    # 6. benign reference: splice-disrupting synonymous variants (d_hi synonymous 0 / default 0.146 / 0.3) x
    #    splice-blind synonymous B/LB labels (rho_syn_blb 0 = clean, 1 = default): their abnormal mass in the
    #    'avg' benign reference caps pathogenic LRs
    for p, dh, rho in itertools.product((0.09, 0.3), (0.0, 0.146, 0.3), (0.0, 1.0)):
        out.append(dict(_cell("SX", "mid", kappa=3.5, pi_prot=pp(p), mis_mech=_mis_mech(0.8),
                              d_hi=dict(synonymous=dh), rho_syn_blb=rho), sx_block="benign_ref_splice"))
    return out


SM_HYPO_NU, SM_INT_LOC, SM_PTV_LOC = (0.2, 0.4), (0.25, 0.5), (0.5, 0.75, 1.5)


def _design_sm():
    """SM (opt-in, Ross 2026-12-04): fits with too few components for mild or moderate shifts, as seen in some real
    assays; the fit-based (real-data) simulation cannot test this because its truth is itself a K-component fit.
    Crossed with size (mid, large) and true missense prior (0.09, 0.3); kappa 3.5, fitness assay. Blocks (sx_block):
        misspec_hypo      intermediate pathogenic class (hypomorph share nu 0.2 / 0.4 of protein-pathogenic missense,
                          and the PTV partial share) at -int_loc kappa, mild 0.25 / moderate 0.5; fit K 2 (one too
                          few) vs 3 (true)
        misspec_ptvloc    PTV LoF at -ptv_loc kappa (0.5 / 0.75 less severe, 1.5 more severe than abnormal missense);
                          fit K 2 vs 3 (true)
        misspec_hypo_det  the moderate hypomorph (nu 0.3) with missense detected less (g 0.5) or PTVs detected less
                          (tau 0.5); fit K 2 vs 3
        overfit           no intermediate class (true K 2), missense detected less (g 0.5), similar (0.8) or more
                          (PTV tau 0.5), fit at K 2 (true) vs 3 vs 4
        overfit_k3        true K 3 fit at K 4: moderate hypomorph nu 0.4 (pairs with misspec_hypo K 3) and PTV LoF at
                          1.5x (pairs with misspec_ptvloc K 3)
        n_ptv             missense P/LP n 5 / 10 / 20 / 40 x PTV P/LP n 0 / 5 / 20 / 80 x detection (similar, missense
                          detected less, more), true prior 0.09, mid size, K = true: separates what extra (PTV) P/LP
                          add to the shared component shapes (missense arm; PTV n 0 = missense-only shapes) from what
                          they add to the pooled P/LP count (pooled arm), at matched missense n (Ross 2026-12-04);
                          detection also mildly less (g 0.8) / PTVs mildly less (tau 0.8) for moderate shifts
        n_blb             the benign-side mirror: missense B/LB n 5 / 10 / 20 / 40 x synonymous B/LB n 0 / 5 / 20 / 80
                          x benign-missense shift (-0.6 / -0.3 more normal, 0, +0.3 / +0.6 toward abnormal; truly benign missense
                          in every sample) at the default mid P/LP, prior 0.09, K = true. Compare mis (missense B/LB
                          only) with mis_Ball (all B/LB) and mis_Bmis_syn; synonymous B/LB n 0 = missense-only shapes
                          on the benign side (Ross 2026-12-04)
    fit_K is set on every SM cell (in its cell_id); seed_id (the cell_id without fit_K) makes the fits of one truth at
    different K use identical data and bootstrap draws, so the K comparisons are paired."""
    out = []
    for size, p in itertools.product(("mid", "large"), (0.09, 0.3)):
        base = dict(kappa=3.5, pi_prot=dict(missense=p), mis_mech=_mis_mech(0.8))
        add = (lambda blk, **o: out.append(dict(_cell("SM", size, **base | o), sx_block=blk)))   # noqa: E731
        for nu, il, k in itertools.product(SM_HYPO_NU, SM_INT_LOC, (2, 3)):
            add("misspec_hypo", hypomorph=True, nu=nu, int_loc=il, fit_K=k)
        for loc, k in itertools.product(SM_PTV_LOC, (2, 3)):
            add("misspec_ptvloc", ptv_loc=loc, fit_K=k)
        for (g, tau), k in itertools.product(((0.5, 0.95), (0.95, 0.5)), (2, 3)):
            add("misspec_hypo_det", hypomorph=True, nu=0.3, mis_mech=_mis_mech(g), tau_ptv=tau, fit_K=k)
        for (g, tau), k in itertools.product(((0.5, 0.95), (0.8, 0.95), (0.95, 0.5)), (2, 3, 4)):
            add("overfit", mis_mech=_mis_mech(g), tau_ptv=tau, fit_K=k)
        add("overfit_k3", hypomorph=True, nu=0.4, int_loc=0.5, fit_K=4)
        add("overfit_k3", ptv_loc=1.5, fit_K=4)
    det_sm = dict(SX_DETECTION, mis_mild_more=(0.95, 0.8))     # + mild PTVs-detected-less (missense detected more)
    for nm, npt, det in itertools.product((5, 10, 20, 40), (0, 5, 20, 80),
                                          ("similar", "mis_less", "mis_mild_less", "mis_more", "mis_mild_more")):
        g, tau = det_sm[det]
        out.append(dict(_cell("SM", "mid", kappa=3.5, pi_prot=dict(missense=0.09), mis_mech=_mis_mech(g), tau_ptv=tau,
                              n_plp=nm + npt, plp_mix=dict(synonymous=0.0, missense=nm / (nm + npt), PTV=npt / (nm + npt)),
                              fit_K=2), sx_block="n_ptv"))
    for nb, ns, dl in itertools.product((5, 10, 20, 40), (0, 5, 20, 80), (-0.6, -0.3, 0.0, 0.3, 0.6)):
        over = dict(kappa=3.5, pi_prot=dict(missense=0.09), mis_mech=_mis_mech(0.8), fit_K=2,
                    n_blb=nb + ns, blb_mix=dict(synonymous=ns / (nb + ns), missense=nb / (nb + ns), PTV=0.0))
        if dl:
            over["blb_mis_shift"] = dl
        out.append(dict(_cell("SM", "mid", **over), sx_block="n_blb"))
    for c in out:                      # the same truth at every fitted K draws identical data (paired comparisons)
        c["seed_id"] = c["cell_id"].replace(f"_fit_K{c['fit_K']}", "")
    return out


SN_N = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 30, 40)
SN_SLICE_N = (2, 4, 6, 10, 20)
SN_FIXED_OTHER = {"missense": 20, "PTV": 40}   # P/LP n of the other consequence (the one not being swept)
SN_DETECTION = {"similar": (0.95, 0.95), "mis_less": (0.5, 0.95), "mis_more": (0.95, 0.5)}
SN_HARMFUL = {"missense": "mis_less", "PTV": "mis_more"}     # the detection gap that makes pooling cost this consequence
SN_SLICES = {"kappa2": dict(kappa=2.0), "kappa5": dict(kappa=5.0), "prior03": dict(pi_prot=dict(missense=0.3)),
             "skew": dict(shape="skew"), "blb_noise": dict(eta_b=0.1), "abundance": dict(assay="abundance"),
             "hypomorph": dict(hypomorph=True, nu=0.3), "ptv_loc075": dict(ptv_loc=0.75),
             "ptv_loc15": dict(ptv_loc=1.5), "small": dict(_size="small"), "large": dict(_size="large"),
             "few_blb": dict(n_blb=15)}


def _sn_plp(csq, n):
    """P/LP counts for the n sweep: `n` of `csq`, the other consequence fixed (SN_FIXED_OTHER), no synonymous."""
    other = "PTV" if csq == "missense" else "missense"
    nm, npt = (n, SN_FIXED_OTHER[other]) if csq == "missense" else (SN_FIXED_OTHER[other], n)
    return dict(n_plp=nm + npt, plp_mix=dict(synonymous=0.0, missense=nm / (nm + npt), PTV=npt / (nm + npt)))


def _design_sn():
    """SN (opt-in, Ross 2026-12-07): minimum P/LP n for routing a consequence to its own arm (decided n >= 4 for
    missense and PTV, from his labels; to be backed by simulation). The routed arm's P/LP n is swept densely, the
    other consequence's P/LP fixed (missense sweep: 20 PTV; PTV sweep: 40 missense); every routed / pooled comparison
    is at the pooled arm's prior (arms "<arm>@pool", ptv_poolprior), so only the LR differs, as in the real-data
    review. Blocks (sx_block):
        n_core    n 1-8, 10, 12, 15, 20, 30, 40 x consequence swept (missense, PTV) x detection (similar, missense
                  detected less, missense detected more = PTVs detected less); kappa 3.5, prior 0.09, mid, fitness
        n_slice   one factor changed at a time (calibration-quality / prior-sim style sensitivity) at n 2, 4, 6, 10, 20
                  x consequence x detection (similar and the gap that makes pooling cost that consequence): kappa 2 / 5,
                  true missense prior 0.3, skew-normal classes (skew-normal fit), B/LB label noise 10%, abundance
                  assay, hypomorph class, PTVs less (0.75x) / more (1.5x) severe, small / large controls, few B/LB"""
    out = []
    base = dict(kappa=3.5, pi_prot=dict(missense=0.09))
    for csq, det, n in itertools.product(("missense", "PTV"), SN_DETECTION, SN_N):
        g, tau = SN_DETECTION[det]
        c = _cell("SN", "mid", **base, mis_mech=_mis_mech(g), tau_ptv=tau, sn_csq=csq, **_sn_plp(csq, n))
        out.append(dict(c, sx_block="n_core", sn_det=det, sn_n=n))
    for csq, sl, n in itertools.product(("missense", "PTV"), SN_SLICES, SN_SLICE_N):
        for det in ("similar", SN_HARMFUL[csq]):
            g, tau = SN_DETECTION[det]
            over = dict(base, mis_mech=_mis_mech(g), tau_ptv=tau, sn_csq=csq, **_sn_plp(csq, n))
            o = dict(SN_SLICES[sl])
            size = o.pop("_size", "mid")
            over.update(o)
            c = _cell("SN", size, **over)
            out.append(dict(c, sx_block="n_slice", sn_slice=sl, sn_det=det, sn_n=n))
    return out


SR_SHIFT = (-0.6, -0.3, 0.0, 0.3, 0.6)
SR_NBLB = (3, 5, 10, 20, 40)
SR_SLICES = {"splice_leak": dict(d_lo=0.02), "syn_blb_clean": dict(rho_syn_blb=0.0), "blb_noise": dict(eta_b=0.1),
             "prior03": dict(pi_prot=dict(missense=0.3)), "kappa2": dict(kappa=2.0), "few_syn": dict(n_syn=30),
             "skew": dict(shape="skew")}


def _design_sr():
    """SR (opt-in, Ross 2026-12-07): the benign reference for missense calibrations, his four options, each at the
    pooled arm's prior (prior held constant): B/LB missense only (mis@pool), all B/LB (mis_Ball_b@pool), average of
    all B/LB and the synonymous sample (mis_Ball_syn@pool), synonymous sample only (mis_syn@pool); synonymous sample =
    assayed synonymous minus P/LP and, in splice-detecting (fitness) assays, SpliceAI-flagged ones. Truly benign
    missense score at -shift (shift > 0 toward abnormal, as mildly hypomorphic tolerated missense; < 0 more normal).
    Blocks (sx_block):
        sr_core   benign-missense shift -0.6 / -0.3 / 0 / 0.3 / 0.6 x B/LB missense n 3 / 5 / 10 / 20 / 40 (55
                  B/LB synonymous) x assay (fitness = splice-detecting, abundance)
        sr_slice  one factor at a time at shift -0.3 / 0 / 0.3 x B/LB missense n 5 / 20 (fitness): splice disruption
                  the SpliceAI filter misses (d_lo 0.02), clean B/LB synonymous labels (rho_syn_blb 0; default 1 =
                  splice-blind labels, so all-B/LB carries splice-disrupting synonymous), B/LB label noise 10%, true
                  missense prior 0.3, kappa 2, small synonymous sample (30), skew-normal classes"""
    out = []
    for dl, nb, assay in itertools.product(SR_SHIFT, SR_NBLB, ("fitness", "abundance")):
        over = dict(kappa=3.5, pi_prot=dict(missense=0.09), mis_mech=_mis_mech(0.8), assay=assay, **_blb(nb))
        if dl:
            over["blb_mis_shift"] = dl
        out.append(dict(_cell("SR", "mid", **over), sx_block="sr_core", sr_shift=dl, sr_nblb=nb))
    for sl, dl, nb in itertools.product(SR_SLICES, (-0.3, 0.0, 0.3), (5, 20)):
        over = dict(kappa=3.5, pi_prot=dict(missense=0.09), mis_mech=_mis_mech(0.8), **_blb(nb))
        over.update(SR_SLICES[sl])
        if dl:
            over["blb_mis_shift"] = dl
        out.append(dict(_cell("SR", "mid", **over), sx_block="sr_slice", sr_slice=sl, sr_shift=dl, sr_nblb=nb))
    return out


SL_SHIFT = (-0.6, -0.3, 0.0, 0.3, 0.6)
SL_NBLB = (3, 5, 8, 10, 20, 40)


def _design_sl():
    """SL (opt-in, Ross 2026-12-11): selection noise in the B/LB missense labels vs a real population shift. In
    blb_sel_shift cells only the LABELLED B/LB missense sample is shifted (by -shift; > 0 more abnormal, < 0 more
    normal), as when variants are labelled benign partly because they score normal (circularity / ascertainment):
    the truly benign missense population, the gnomAD-like sample and the evaluation draws are unchanged, so the true
    LR is the unshifted one. For Gaussian benign scores, keeping each benign missense with probability ~exp(-l x)
    (exponential-tilt selection) gives exactly such a shifted normal. blb_mis_shift cells (as SR: the whole benign
    missense population shifted, truth included) give the contrast at the same counts. Shift 0 is one shared cell.
    Grid: shift -0.6 / -0.3 / 0 / 0.3 / 0.6 x mechanism (selection, population) x B/LB missense n 3 / 5 / 8 / 10 /
    20 / 40 (55 B/LB synonymous) x assay (fitness = splice-detecting, abundance); SR's settings otherwise."""
    out = []
    for dl, nb, assay, mech in itertools.product(SL_SHIFT, SL_NBLB, ("fitness", "abundance"), ("sel", "pop")):
        if dl == 0 and mech == "pop":
            continue
        over = dict(kappa=3.5, pi_prot=dict(missense=0.09), mis_mech=_mis_mech(0.8), assay=assay, **_blb(nb))
        if dl:
            over["blb_sel_shift" if mech == "sel" else "blb_mis_shift"] = dl
        out.append(dict(_cell("SL", "mid", **over), sx_block="sl_core", sl_shift=dl, sl_nblb=nb,
                        sl_mech=mech if dl else "none"))
    return out


ST_TAIL = (0.1, 0.2, 0.4)
ST_LOC = (0.3, 0.5)
ST_NBLB = (3, 5, 8, 10, 20, 40)
ST_FITK = (2, 3)


def _design_st():
    """ST (opt-in, Ross 2026-12-13): benign missense with a hypomorphic TAIL (a subpopulation of tolerated variants
    scoring intermediate) rather than a shift of the whole class, the shape Ross sees in real tilted datasets and the
    one shared components can represent. blb_mis_tail = share of truly benign missense in the intermediate class at
    -int_loc * kappa (population, B/LB, gnomAD-like sample, evaluation draws and truth). Grid: tail 0.1 / 0.2 / 0.4 x
    int_loc 0.3 / 0.5 x B/LB missense n 3 / 5 / 8 / 10 / 20 / 40 (55 B/LB synonymous) x assay (fitness, abundance),
    plus tail 0 per n x assay; each fitted with K = 2 (the class count without the tail, as production K often is)
    and K = 3 (one component free for the intermediate class); SL's settings otherwise (kappa 3.5, missense prior
    0.09, missense detected 0.8)."""
    out = []
    for tail, loc, nb, assay, fk in itertools.product((0.0,) + ST_TAIL, ST_LOC, ST_NBLB, ("fitness", "abundance"),
                                                      ST_FITK):
        if tail == 0 and loc != ST_LOC[0]:
            continue
        over = dict(kappa=3.5, pi_prot=dict(missense=0.09), mis_mech=_mis_mech(0.8), assay=assay, fit_K=fk, **_blb(nb))
        if tail:
            over.update(blb_mis_tail=tail, int_loc=loc)
        out.append(dict(_cell("ST", "mid", **over), sx_block="st_core", st_tail=tail, st_loc=loc if tail else 0.0,
                        st_nblb=nb, st_fitk=fk))
    return out


SV_NPLP = (20, 80, 300)
SV_NBLB = (5, 10, 30, 100)


def _design_sv():
    """SV (opt-in, Ross 2026-12-07): does the strata model change the bootstrap spread of the LR, at identical data
    (OTC Lo 2023: same median LR as ExCALIBR at normal scores, but benign-side p95 LR 0.29 vs 0.41, so -1 vs none)?
    Each data cell is fit three ways on the same draws (shared seed_id): strata with stratum resampling (S1_m5), strata
    with composite (ExCALIBR-equivalent) resampling (S0_m5), and the standard model (std_*; on the S1 cell, every
    replicate). Factors: P/LP n 20 / 80 / 300 (31% PTV) x B/LB n 5 / 10 / 30 / 100 (all missense) x B/LB also in the
    population sample (0 / all; as all 7 OTC B/LB) x benign reference (B/LB only with no synonymous sample, as OTC;
    avg of B/LB and 150 synonymous). Population 250. Read with the *_llr_width, *_cov_ben / *_cov_path (one-sided
    coverage of the true log LR by the evidence-setting bound; nominal 0.95) and *_pts_over_path / *_pts_over_ben."""
    out = []
    for npl, nb, ov, ref in itertools.product(SV_NPLP, SV_NBLB, (0.0, 1.0), ("benign", "avg")):
        over = dict(kappa=3.5, pi_prot=dict(missense=0.09), mis_mech=_mis_mech(0.8), n_plp=npl, n_pop=250,
                    n_blb=nb, blb_mix=dict(synonymous=0.0, missense=1.0, PTV=0.0), benign_method=ref,
                    n_syn=0 if ref == "benign" else 150, std_reps=10 ** 6)
        if ov:
            over["blb_pop_overlap"] = ov
        sid = _cell("SV", "mid", **over)["cell_id"]
        for cfg in ("S1_m5", "S0_m5"):
            c = _cell("SV", "mid", fit_config=cfg, **over)
            out.append(dict(c, seed_id=sid, std=cfg == "S1_m5", sv_nplp=npl, sv_nblb=nb, sv_overlap=ov,
                            sv_bref=ref))
    return out


SY_W_NBLB = (3, 5, 10, 20, 40, 80)
SY_W_NSYN = (0, 10, 30, 100, 300)
SY_W_TRUTH = {"clean": dict(), "clean_abundance": dict(assay="abundance"), "blb_noise": dict(eta_b=0.1),
              "blb_mis_shift": dict(blb_mis_shift=0.3), "syn_leak": dict(d_lo=0.05)}
SY_W_ARMS = ("pool", "mis@pool", "mis_Ball_b@pool", "mis_Ball_syn@pool", "mis_syn@pool", "mis_X25@pool",
             "mis_X75@pool", "mis_W2@pool", "mis_W2d@pool", "mis_W4@pool", "mis_Bclean@pool")
SY_RM_N = (3, 5, 10, 20, 40)
SY_RM_DIV = {"none": dict(mis_mech=_mis_mech(0.95), tau_ptv=0.95), "path_side": dict(mis_mech=_mis_mech(0.5)),
             "benign_side": dict(mis_mech=_mis_mech(0.95), tau_ptv=0.95, blb_mis_shift=0.3)}
SY_RM_ARMS = ("pool", "pool_gmis", "mis_Ball", "mis", "pool_gmis_Bmis", "mis_lamP25", "mis_lamP50", "mis_lamP75",
              "mis_lamB25", "mis_lamB50", "mis_lamB75")
SY_RS_ARMS = ("pool", "syn_Bsyn", "syn_S", "syn_C", "syn_lamB25", "syn_lamB50", "syn_lamB75")
SY_RP_ARMS = ("pool", "ptv_gall", "ptv_lamP25", "ptv_lamP50", "ptv_lamP75")
SY_P_ARMS = ("pool", "pool_gmis", "mis_Ball", "mis_Ball_gassayed", "ptv_gall", "ptv_gptv", "ptv_gassayed", "ptv_fix10")
SY_M_ARMS = ("mis_Ball", "mech_matched", "mis_Ball_pm")


# SQ (plan 1j, rebuilt 2026-12-10 to Ross's design): per task, three fits of the same replicate: S1_m5 (current
# strata model, labeled samples), S1_m5_U (+ every unlabeled assayed variant, all consequences in one standard
# fit: the all-assayed pilot's model), Mmis (per-consequence all-assayed fit: the strata model on missense rows only
# using all assayed, i.e. unlabeled missense + P/LP / B/LB / gnomAD missense, every sample's weights estimated
# throughout; Ross 2026-12-10, replacing
# the staged Pmis fit = components from all missense with pooled weights, then frozen; Pmis stays available as a
# fit config). Arms on S1_m5 / S1_m5_U: mis (missense P/LP vs B/LB missense), mis_Ball (vs the default reference:
# all B/LB + synonymous), pool (pooled P/LP); on Mmis only mis (no other consequence or reference rows in the fit).
# Two-model fallbacks (calibrate.calibrate_hybrid) per consequence fit: hybB = missense P/LP + gnomAD missense from
# it, benign reference from S1_m5 (too few B/LB missense); hybP = pooled P/LP from S1_m5, B/LB missense + gnomAD
# missense from it (too few P/LP missense).
SQ_FITS = ("S1_m5", "S1_m5_U", "Mmis")
SQ_ARMS = ("mis", "mis_Ball", "pool")
SQ_HYB = {
    "hybB": ({0: ("{P}", "mis_Ball"), 2: ("{P}", "mis_Ball"), 1: ("S1_m5", "mis_Ball"), 3: ("S1_m5", "mis_Ball")},
             "mis_Ball"),
    "hybP": ({0: ("S1_m5", "pool"), 1: ("{P}", "mis"), 2: ("{P}", "mis")}, "mis"),
}


def _design_sq():
    """SQ (opt-in, plan 1j; redesigned 2026-12-10 to Ross's specification): consequence-specific components (the
    standard fit on the consequence's own variants only, all assayed: labeled and unlabeled), with fallback to the strata model's
    pooled densities on a side with too few labels. Which missense calibration is closest to the exact missense LR, by the
    PTV-vs-missense truth (PTV loss of function at the missense abnormal location / 1.5x / 0.6x), the unlabeled
    assayed n (300 / 1,000 / 3,000; 73% missense), missense P/LP n (3 / 10 / 40; + 30 PTV P/LP in the pooled
    sample) and B/LB missense n (5 / 30; + 55 synonymous)? One task fits all of SQ_FITS (so the two-model fallbacks
    pair fits of the same data); the cell's fit_config is unused."""
    out = []
    base = dict(kappa=3.5, pi_prot=dict(missense=0.09), mis_mech=_mis_mech(0.8),
                pop_share=dict(synonymous=0.22, missense=0.73, PTV=0.05))
    truths = {"similar": dict(), "ptv_far": dict(ptv_loc=1.5), "ptv_close": dict(ptv_loc=0.6)}
    for (tn, tr), na, npm, nb in itertools.product(truths.items(), (300, 1000, 3000), (3, 10, 40), (5, 30)):
        over = dict(base, n_plp=npm + 30, plp_mix=dict(synonymous=0.0, missense=npm / (npm + 30), PTV=30 / (npm + 30)),
                    n_assayed=na, **_blb(nb), **tr)
        c = _cell("SQ", "mid", **over)
        c["cell_id"] = f"SQ__{tn}_na{na}_p{npm}_b{nb}"      # the generic id exceeds the 255-byte file-name limit
        out.append(dict(c, std=False, sq_fits=",".join(SQ_FITS), sx_block="sq_pool", sq_truth=tn, sq_nassayed=na,
                        sy_nplp=npm, sq_nblb=nb))
    return out


# SU (Ross 2026-12-16, O2): can unlabelled assayed variants help the strata fit where the evidence so far couldn't
# test it, i.e. few P/LP and a population sample that is scarce or depleted of pathogenic variants? Every earlier
# all-assayed test (real pilot, SQ, SK) had >= 10 missense P/LP and a normal-sized, unselected population sample.
# Per task the same replicate is fitted three ways (run_cell_sq): S1_m5 (labelled + gnomAD-like rows), S1_m5_U (+ every
# unlabelled assayed variant, full weight) and S1_m5_Ucg50 (unlabelled capped at half the clinical + gnomAD pull);
# arms mis / mis_Ball / pool on each, missense scored against the exact LR (LR error does not depend on the prior).
SU_FITS = ("S1_m5", "S1_m5_U", "S1_m5_Ucg50")
SU_TRUTHS = {"similar": dict(), "ptv_far": dict(ptv_loc=1.5)}
SU_NPLP_MIS = (3, 5, 10, 20)
SU_NPLP_PTV = (3, 15)
SU_NPOP = (20, 250)
SU_KEEP = (1.0, 0.2)
SU_NASSAYED = (500, 3000)


def _design_su():
    """SU cells: truth x missense P/LP n x PTV P/LP n x population n x pathogenic retention in the population sample
    (purifying selection / gnomAD depletion) x unlabelled assayed n; 5 B/LB missense + 55 synonymous; fitness assay."""
    out = []
    base = dict(kappa=3.5, pi_prot=dict(missense=0.09), mis_mech=_mis_mech(0.8),
                pop_share=dict(synonymous=0.22, missense=0.73, PTV=0.05))
    for (tn, tr), npm, npt, npop, keep, na in itertools.product(SU_TRUTHS.items(), SU_NPLP_MIS, SU_NPLP_PTV, SU_NPOP,
                                                                SU_KEEP, SU_NASSAYED):
        over = dict(base, n_plp=npm + npt, plp_mix=dict(synonymous=0.0, missense=npm / (npm + npt),
                                                        PTV=npt / (npm + npt)),
                    n_pop=npop, pop_keep_path=keep, n_assayed=na, **_blb(5), **tr)
        c = _cell("SU", "mid", **over)
        c["cell_id"] = f"SU__{tn}_pm{npm}_pt{npt}_pop{npop}_k{int(keep * 100)}_na{na}"
        out.append(dict(c, std=False, sq_fits=",".join(SU_FITS), sx_block="su", su_truth=tn, su_nplp_mis=npm,
                        su_nplp_ptv=npt, su_npop=npop, su_keep=keep, su_nassayed=na))
    return out


# SK (Ross 2026-12-13): SQ gave the per-consequence fit the POOLED K (one empty component when PTVs score elsewhere),
# always fitted the strata model at the true K, and scored missense only. SK separates those: truths where the pooled
# data have one more score class than either consequence alone (PTV LoF at its own location, small to large shifts;
# or a missense-only hypomorphic class), the strata model at the true pooled K and at K - 1, the per-consequence fits
# at their own true K and own K + 1, missense and PTV both scored against the exact LR. PTV calibrations use the TRUE
# PTV prior (manual prior), so PTV points differ by the LR only.
SK_TRUTHS = {"similar": dict(), "ptv0.75": dict(ptv_loc=0.75), "ptv0.9": dict(ptv_loc=0.9), "ptv1.1": dict(ptv_loc=1.1),
             "ptv1.25": dict(ptv_loc=1.25), "ptv1.5": dict(ptv_loc=1.5),
             "mis_hypo": dict(hypomorph=True, nu=0.4, int_loc=0.5, tau_ptv=1.0)}   # PTVs all LoF: hypomorph missense-only
SK_NPLP_MIS = (10, 40)
SK_NPLP_PTV = (10, 30)
SK_NBLB = (5, 30)
SK_NASSAYED = 2000


def _design_sk():
    """SK cells: truth x missense P/LP n x PTV P/LP n x B/LB missense n (+ 55 synonymous), 2,000 unlabelled assayed,
    abundance assay (in fitness assays splice-disrupted PTVs add an abnormal class, so a PTV-only fit would have as many
    classes as the pooled data)."""
    out = []
    base = dict(kappa=3.5, pi_prot=dict(missense=0.09), mis_mech=_mis_mech(0.8),
                pop_share=dict(synonymous=0.22, missense=0.73, PTV=0.05))
    for (tn, tr), npm, npt, nb in itertools.product(SK_TRUTHS.items(), SK_NPLP_MIS, SK_NPLP_PTV, SK_NBLB):
        over = dict(base, n_plp=npm + npt, plp_mix=dict(synonymous=0.0, missense=npm / (npm + npt),
                                                        PTV=npt / (npm + npt)),
                    n_assayed=SK_NASSAYED, **_blb(nb), **tr)
        c = _cell("SK", "mid", assay="abundance", **over)      # no splicing: PTV-only and missense-only fits each
        c["cell_id"] = f"SK__{tn}_pm{npm}_pt{npt}_b{nb}"         # have one class fewer than the pooled data
        out.append(dict(c, std=False, sk_block=True, sx_block="sk", sk_truth=tn, sk_nplp_mis=npm, sk_nplp_ptv=npt,
                        sk_nblb=nb))
    return out


def sk_classes(c, csq, tol=1e-3):
    """True score classes of one consequence (share > tol among its pathogenic or benign kept states)."""
    from analysis.consequence_cells_sim import generate as G
    t = G.truth(c, csq)
    return {k for k in G.CLASSES if t["P"].get(k, 0.0) > tol or t["B"].get(k, 0.0) > tol}


def sk_heldout(us, recs, K, csq):
    """Per bootstrap: mean log density of the consequence's unlabelled out-of-bag rows under the fit's 'assayed|<csq>'
    stratum mixture (as csq_analysis.csq_components.heldout_ll)."""
    import scipy.stats as sps
    names = list(us.names)
    if f"assayed|{csq}" not in names:
        return {}
    j = names.index(f"assayed|{csq}")
    x_fit = us.rows.score.to_numpy(float)[np.flatnonzero(us.fitted)]
    in_st = np.asarray(us.onehot)[:, j].astype(bool)
    out = {}
    for s, rec in recs.items():
        r = (rec or {}).get(f"{K}c") or {}
        if "fit" not in r:
            continue
        val = np.asarray(r.get("val_variant_indices") or [], int)
        val = val[in_st[val]] if len(val) else val
        if not len(val):
            continue
        w = np.asarray(r["fit"]["weights"], float)[j]
        dens = np.zeros(len(val))
        for k, p in enumerate(r["fit"]["component_params"]):
            a, loc, scale = (p if len(p) == 3 else (0.0, p[0], p[1]))
            dens += w[k] * sps.skewnorm.pdf(x_fit[val], a, loc, scale)
        out[int(s)] = float(np.mean(np.log(np.clip(dens, 1e-300, None))))
    return out


def sk_models_blob(plan, fits):
    """Every SK fit (all K) as pickled bytes in a uint8 array, for the variants npz: {label: {K, cfg, strata, recs}}
    with recs = {seed: {"<K>c": record}} minus the out-of-bag row lists (regenerable from the seed). Read with
    pickle.loads(np.load(f)["sk_models_pkl"].tobytes())."""
    import pickle
    out = {}
    for lab, cfg, _ in plan:
        us, recs, Kc = fits[lab]
        out[lab] = dict(K=Kc, cfg=cfg, strata=list(us.names),
                        recs={s: ({k: {kk: vv for kk, vv in r.items() if kk != "val_variant_indices"}
                                   for k, r in rr.items()} if "error" not in rr else rr) for s, rr in recs.items()})
    return np.frombuffer(pickle.dumps(out, protocol=4), np.uint8)


def run_cell_sk(c, rep, B, R, mappings, variants=None):
    """One SK replicate. Fits on the same data and bootstrap seeds: S (strata, true pooled K), Sm1 (strata, K - 1;
    skipped when K - 1 < 2), Mmis / Mmis_p1 (missense-only at its own true K / + 1), Mptv / Mptv_p1 (PTV-only, same).
    Missense calibrations: <arm>_<S|Sm1> for mis / mis_Ball / pool; mis_<Mmis*>; two-model fallbacks hybB / hybP of each
    Mmis fit with each strata fit (<hyb>_<M>_<S>). PTV calibrations at the true PTV prior: ptv_<S> (PTV P/LP, default
    reference), poolptv_<S> (pooled P/LP), ptvB_<Mptv*>_<S> (PTV P/LP from the PTV-only fit, default reference from
    the strata fit). Held-out log-likelihood per per-consequence fit (hll_<fit>, median over bootstraps) and the share
    of bootstraps where own K + 1 beats own K (hllwin_<csq>)."""
    from analysis.consequence_cells_sim import generate as G
    from csq_analysis.calibrate import calibrate_arm, calibrate_hybrid
    from csq_analysis.fits import FIT_CONFIGS, fit_records, layout_rows
    t0 = time.time()
    row = {k: (v if not isinstance(v, dict) else json.dumps(v, sort_keys=True)) for k, v in c.items()}
    row.update(rep=int(rep), B=B, R=R, **truth_row(c))
    cls = {q: sk_classes(c, q) for q in G.CONSEQUENCES}
    Kpool = len(set().union(*cls.values()))
    Kmis, Kptv = len(cls["missense"]), len(cls["PTV"])
    row.update(true_K=Kpool, fit_K=Kpool, true_K_mis=Kmis, true_K_ptv=Kptv,
               true_classes=json.dumps({q: sorted(v) for q, v in cls.items()}))
    plan = [("S", "S1_m5", Kpool)] + ([("Sm1", "S1_m5", Kpool - 1)] if Kpool - 1 >= 2 else []) + \
           [("Mmis", "Mmis", Kmis), ("Mmis_p1", "Mmis", Kmis + 1), ("Mptv", "Mptv", Kptv), ("Mptv_p1", "Mptv", Kptv + 1)]
    try:
        d = make_data(c, rep)
        ev = d["eval"]
        rows = to_rows(d, c)
        mis, ptv = rows.csq.eq("missense"), rows.csq.eq("PTV")
        row.update(n_plp_mis=int((rows.plp & mis).sum()), n_plp_ptv=int((rows.plp & ptv).sum()),
                   n_blb_mis=int((rows.blb & mis).sum()), n_pop_mis=int((rows["pop"] & mis).sum()),
                   n_pop_ptv=int((rows["pop"] & ptv).sum()), n_mis_all=int(mis.sum()), n_ptv_all=int(ptv.sum()))
        fits = {}
        for lab, cfg, Kc in plan:
            tf = time.time()
            us, kw = layout_rows("sim", rows, FIT_CONFIGS[cfg])
            if c.get("shape") != "skew":
                kw = dict(kw, force_gaussian=True)
            recs = fit_records(us, kw, Kc, list(range(B)), R, "sim", cfg)
            row[f"fit_{lab}_K"] = Kc
            row[f"fit_{lab}_n_fits"] = sum(1 for r in recs.values() if f"{Kc}c" in r)
            row[f"fit_{lab}_seconds"] = round(time.time() - tf, 1)
            fits[lab] = (us, recs, Kc)
        if variants is not None:        # every K's fitted models kept (Ross 2026-12-14); nothing selects K here
            variants["sk_models_pkl"] = sk_models_blob(plan, fits)
        for q, a, b in (("missense", "Mmis", "Mmis_p1"), ("PTV", "Mptv", "Mptv_p1")):
            ha, hb = (sk_heldout(*fits[x], q) for x in (a, b))
            row[f"hll_{a}"] = float(np.median(list(ha.values()))) if ha else np.nan
            row[f"hll_{b}"] = float(np.median(list(hb.values()))) if hb else np.nan
            com = sorted(set(ha) & set(hb))
            row[f"hllwin_{q}"] = float(np.mean([hb[s] > ha[s] for s in com])) if com else np.nan
        pi_ptv = float(G.truth(c, "PTV")["pi"])
        stb = dict(benign_method=c.get("benign_method", "avg"), liberal_monotonicity=True, clinvar_release="2025")
        S_labs = [x for x in ("S", "Sm1") if x in fits]

        def record(name, mapping, csq, cal, res):
            row[f"{name}__{mapping}_ok"] = res is not None
            if res is None:
                row[f"{name}__{mapping}_status"] = str(cal.get("status"))[:200]
                return
            evaluate(row, f"{name}__{mapping}__{csq}", csq, res, ev, c, mapping)
            if variants is not None and mapping == mappings[0]:    # LR-level records are mapping-free; points for
                save_variants(variants, name, mapping, csq, res, ev, c)   # every mapping are in the results row

        def single(lab, arm, mapping, manual_prior=None):
            us, recs, Kc = fits[lab]
            try:
                return calibrate_arm(us, recs, arm, mapping, dict(stb, K=Kc), manual_prior=manual_prior, n_jobs=1,
                                     return_res=True)
            except Exception as e:
                return dict(status=f"error: {repr(e)[:200]}"), None

        def hybrid(ra, mapping, bm_arm, name, manual_prior=None):
            try:
                return calibrate_hybrid({k: fits[k] for k in sorted({v[0] for v in ra.values()})}, ra, mapping, stb,
                                        bm_arm, manual_prior=manual_prior, name=name)
            except Exception as e:
                return dict(status=f"error: {repr(e)[:200]}"), None

        for mapping in mappings:
            for S in S_labs:                                       # strata model
                for arm in ("mis", "mis_Ball", "pool"):
                    record(f"{arm}_{S}", mapping, "missense", *single(S, arm, mapping))
                record(f"ptv_{S}", mapping, "PTV", *single(S, "ptv_gall", mapping, pi_ptv))
                record(f"poolptv_{S}", mapping, "PTV", *single(S, "pool", mapping, pi_ptv))
            for M in ("Mmis", "Mmis_p1"):                           # missense-only fits
                record(f"mis_{M}", mapping, "missense", *single(M, "mis", mapping))
                for S in S_labs:
                    hb = {0: (M, "mis_Ball"), 2: (M, "mis_Ball"), 1: (S, "mis_Ball"), 3: (S, "mis_Ball")}
                    record(f"hybB_{M}_{S}", mapping, "missense", *hybrid(hb, mapping, "mis_Ball", f"hybB_{M}_{S}"))
                    hp = {0: (S, "pool"), 1: (M, "mis"), 2: (M, "mis")}
                    record(f"hybP_{M}_{S}", mapping, "missense", *hybrid(hp, mapping, "mis", f"hybP_{M}_{S}"))
            for M in ("Mptv", "Mptv_p1"):                           # PTV-only fits (no benign rows: two-model only)
                for S in S_labs:
                    name = f"ptvB_{M}_{S}"
                    ra = {0: (M, "ptv_gall"), 2: (M, "ptv_gall"), 1: (S, "pool"), 3: (S, "pool")}
                    cal, res = hybrid(ra, mapping, "pool", name, pi_ptv)
                    if res is None and "population" in str(cal.get("status")):     # too few gnomAD PTVs in the fit
                        ra = {**ra, 2: (S, "pool")}
                        cal, res = hybrid(ra, mapping, "pool", name, pi_ptv)
                        row[f"{name}__{mapping}_pop_from_strata"] = True
                    record(name, mapping, "PTV", cal, res)
        row["status"] = "ok"
    except Exception as e:  # recorded, not raised
        import traceback
        row["status"] = f"error: {type(e).__name__}: {e} | {traceback.format_exc()[-400:]}"[:700]
    row["seconds"] = round(time.time() - t0, 1)
    return row


def run_cell_sq(c, rep, B, R, mappings):
    """One SQ replicate (see SQ_FITS): every fit of SQ_FITS on the same data, SQ_ARMS on each ("<arm>_<fit>"), and
    the SQ_HYB two-model fallbacks per Pmis fit ("<hyb>_<fit>"); missense evaluated against the exact LR."""
    from analysis.consequence_cells_sim import generate as G
    from csq_analysis.calibrate import calibrate_arm, calibrate_hybrid
    from csq_analysis.fits import FIT_CONFIGS, fit_records, layout_rows
    t0 = time.time()
    row = {k: (v if not isinstance(v, dict) else json.dumps(v, sort_keys=True)) for k, v in c.items()}
    row.update(rep=int(rep), B=B, R=R, **truth_row(c))
    K = int(c.get("fit_K") or G.n_components(c))
    row.update(true_K=G.n_components(c), fit_K=K)
    try:
        d = make_data(c, rep)
        ev = d["eval"]
        rows = to_rows(d, c)
        mis = rows.csq.eq("missense")
        row.update(n_plp_mis=int((rows.plp & mis).sum()), n_blb_mis=int((rows.blb & mis).sum()),
                   n_blb=int(rows.blb.sum()), n_pop_mis=int((rows["pop"] & mis).sum()), n_mis_all=int(mis.sum()))
        fits = {}
        for cfg in c["sq_fits"].split(","):
            tf = time.time()
            Kc = K + int(FIT_CONFIGS[cfg].get("k_plus", 0))
            us, kw = layout_rows("sim", rows, FIT_CONFIGS[cfg])
            if c.get("shape") != "skew":
                kw = dict(kw, force_gaussian=True)
            recs = fit_records(us, kw, Kc, list(range(B)), R, "sim", cfg)
            row[f"fit_{cfg}_n_fits"] = sum(1 for r in recs.values() if f"{Kc}c" in r)
            row[f"fit_{cfg}_seconds"] = round(time.time() - tf, 1)
            fits[cfg] = (us, recs, Kc)
        stb = dict(benign_method=c.get("benign_method", "avg"), liberal_monotonicity=True, clinvar_release="2025")
        for mapping in mappings:
            for cfg, (us, recs, Kc) in fits.items():
                for arm in (("mis",) if cfg.startswith(("M", "P")) else SQ_ARMS):
                    name = f"{arm}_{cfg}"
                    try:
                        cal, res = calibrate_arm(us, recs, arm, mapping, dict(stb, K=Kc), n_jobs=1, return_res=True)
                    except Exception as e:
                        cal, res = dict(status=f"error: {repr(e)[:200]}"), None
                    row[f"{name}__{mapping}_ok"] = res is not None
                    if res is not None:
                        evaluate(row, f"{name}__{mapping}__missense", "missense", res, ev, c, mapping)
            for P in [f for f in fits if f.startswith(("M", "P"))]:
                if "S1_m5" not in fits:
                    break
                for hn, (ra, bm_arm) in SQ_HYB.items():
                    name = f"{hn}_{P}"
                    ra = {r: (src.replace("{P}", P), arm) for r, (src, arm) in ra.items()}
                    try:
                        cal, res = calibrate_hybrid({k: fits[k] for k in sorted({v[0] for v in ra.values()})}, ra,
                                                    mapping, stb, bm_arm, name=name)
                    except Exception as e:
                        cal, res = dict(status=f"error: {repr(e)[:200]}"), None
                    row[f"{name}__{mapping}_ok"] = res is not None
                    if res is None:
                        row[f"{name}__{mapping}_status"] = str(cal.get("status"))[:200]
                        continue
                    evaluate(row, f"{name}__{mapping}__missense", "missense", res, ev, c, mapping)
        row["status"] = "ok"
    except Exception as e:  # recorded, not raised
        import traceback
        row["status"] = f"error: {type(e).__name__}: {e} | {traceback.format_exc()[-400:]}"[:700]
    row["seconds"] = round(time.time() - t0, 1)
    return row


def _design_sy():
    """SY (opt-in, plan 2026-12-09): benign reference framework and consequence-specific routing. No generator change;
    new data options are applied in make_data (pop_keep_path, n_assayed, mechanism labels). Each cell carries its own
    arm list (sy_arms) and skips the standard refits. Blocks (sx_block):
        sy_weight     all-B/LB n 3-80 (20% missense) x synonymous-sample n 0-300 x truth (clean in a splice-
                      detecting and a protein-only assay; B/LB label noise 10%; benign missense shifted 0.3;
                      synonymous splice disruption the SpliceAI filter misses, d_lo 0.05) x reference weightings,
                      all at the pooled prior
        sy_route_mis  missense P/LP n x B/LB missense n (3-40 each) x true divergence (none / pathogenic side:
                      missense detected 0.5 / benign side: benign missense shifted 0.3) x hard routes and soft
                      shrinkage of each side (lambda 0.25 / 0.5 / 0.75); hard thresholds are applied offline
        sy_route_syn  B/LB synonymous n 0-100 x unflagged synonymous splice effect (d_lo 0 / 0.05) x assay; synonymous
                      calibrated against B/LB synonymous only, the synonymous sample, the default C, shrinkage
        sy_route_ptv  PTV P/LP n 2-20 x PTV divergence (similar / PTVs detected 0.5 / PTVs at 1.5 kappa); PTV P/LP vs
                      pooled vs shrinkage
        sy_prior      gnomAD depletion (pathogenic population rows kept with prob 1 / 0.5 / 0.2) x true missense prior
                      x population n; prior from gnomAD of the consequence, pooled, all measured (3,000 unlabelled
                      assayed variants), fixed (PTV)
        sy_mech       measured missense share g 0.1-1 x missense P/LP n 5-100 x mechanism-label error 0 / 10% x B/LB n;
                      M0 all P/LP, M1 matched P/LP only (both sides), M2 matched for pathogenic + all for benign
                      evidence (from M1 and M0), M3 production unmixing (subtraction_grid)
        sy_mech_sep   as sy_mech (B/LB 60, no label error, P/LP 10 / 40) x separation kappa 2 / 3.5 / 5 x truth (clean,
                      B/LB label noise 10%, hypomorphic intermediate class): how well unmixing (no labels) stands in
                      for curated matched controls, incl. M3-vs-M2 agreement and each side's prior
        sy_mech_ref   all-B/LB reference only (benign_method "benign"), n 3 / 6 / 20: the small-reference grid branch of
                      subtraction_grid (< 10) vs subtraction"""
    out = []
    base = dict(kappa=3.5, pi_prot=dict(missense=0.09))
    for nb, ns, (tn, tr) in itertools.product(SY_W_NBLB, SY_W_NSYN, SY_W_TRUTH.items()):
        over = dict(base, mis_mech=_mis_mech(0.8), n_blb=nb, blb_mix=dict(synonymous=0.8, missense=0.2, PTV=0.0),
                    n_syn=ns, **tr)
        out.append(dict(_cell("SY", "mid", **over), std=False, sy_arms=",".join(SY_W_ARMS), sx_block="sy_weight", sy_nblb=nb, sy_nsyn=ns, sy_truth=tn))
    for npm, nbm, (dv, tr) in itertools.product(SY_RM_N, SY_RM_N, SY_RM_DIV.items()):
        over = dict(base, n_plp=npm + 20, plp_mix=dict(synonymous=0.0, missense=npm / (npm + 20), PTV=20 / (npm + 20)),
                    **_blb(nbm), **tr)
        out.append(dict(_cell("SY", "mid", **over), std=False, sy_arms=",".join(SY_RM_ARMS), sx_block="sy_route_mis", sy_nplp=npm, sy_nblb=nbm, sy_div=dv))
    for nbs, dlo, assay in itertools.product((0, 3, 10, 30, 100), (0.0, 0.05), ("fitness", "abundance")):
        over = dict(base, mis_mech=_mis_mech(0.8), n_blb=nbs + 10,
                    blb_mix=dict(synonymous=nbs / (nbs + 10), missense=10 / (nbs + 10), PTV=0.0), n_syn=150,
                    assay=assay)
        if dlo:
            over["d_lo"] = dlo
        out.append(dict(_cell("SY", "mid", **over), std=False, sy_arms=",".join(SY_RS_ARMS), sx_block="sy_route_syn", sy_nblb=nbs, sy_dlo=dlo))
    ptv_div = {"similar": dict(tau_ptv=0.95), "ptv_less": dict(tau_ptv=0.5), "ptv_far": dict(tau_ptv=0.95, ptv_loc=1.5)}
    for npt, (dv, tr) in itertools.product((2, 4, 8, 20), ptv_div.items()):
        over = dict(base, mis_mech=_mis_mech(0.95), n_plp=40 + npt,
                    plp_mix=dict(synonymous=0.0, missense=40 / (40 + npt), PTV=npt / (40 + npt)),
                    **tr)
        out.append(dict(_cell("SY", "mid", **over), std=False, sy_arms=",".join(SY_RP_ARMS), sx_block="sy_route_ptv", sy_nplp=npt, sy_div=dv))
    for keep, pim, npop in itertools.product((1.0, 0.5, 0.2), (0.09, 0.3), (100, 500)):
        over = dict(base, mis_mech=_mis_mech(0.8), pi_prot=dict(missense=pim), n_pop=npop, n_assayed=3000,
                    pop_share=dict(synonymous=0.22, missense=0.73, PTV=0.05))
        if keep < 1:
            over["pop_keep_path"] = keep
        out.append(dict(_cell("SY", "mid", **over), std=False, sy_arms=",".join(SY_P_ARMS), sx_block="sy_prior", sy_keep=keep, sy_pi=pim, sy_npop=npop))
    for g, npm, err, nb in itertools.product((0.1, 0.3, 0.5, 0.8, 1.0), (5, 10, 20, 40, 100), (0.0, 0.1), (10, 60)):
        over = dict(base, mis_mech=_mis_mech(g), n_plp=npm + 20,
                    plp_mix=dict(synonymous=0.0, missense=npm / (npm + 20), PTV=20 / (npm + 20)),
                    sy_mech=True, **_blb(nb))
        if err:
            over["mech_label_err"] = err
        out.append(dict(_cell("SY", "mid", **over), std=False, sy_arms=",".join(SY_M_ARMS), sx_block="sy_mech", sy_g=g, sy_nplp=npm, sy_err=err, sy_nblb=nb))
    # unmixing (M3) as a proxy for curated matched controls (Ross 2026-12-09): where subtraction is known to be weak
    # (poor separation) and where the small-reference grid branch is used (benign_method "benign", < 10 B/LB)
    # truths where unmixing can go wrong: B/LB label noise (abnormal mass in the reference that subtraction removes
    # from the P/LP), and a hypomorphic intermediate class (K = 3; intermediate P/LP count as matched)
    sep_truth = {"clean": dict(), "blb_noise": dict(eta_b=0.1), "hypomorph": dict(hypomorph=True, nu=0.3)}
    for kap, (tn, tr), g, npm in itertools.product((2.0, 3.5, 5.0), sep_truth.items(), (0.1, 0.3, 0.5, 1.0),
                                                   (10, 40)):
        if kap == 3.5 and tn == "clean":
            continue                                   # = sy_mech (B/LB 60, no label error)
        over = dict(base, kappa=kap, mis_mech=_mis_mech(g), n_plp=npm + 20,
                    plp_mix=dict(synonymous=0.0, missense=npm / (npm + 20), PTV=20 / (npm + 20)), sy_mech=True,
                    **_blb(60), **tr)
        out.append(dict(_cell("SY", "mid", **over), std=False, sy_arms=",".join(SY_M_ARMS), sx_block="sy_mech_sep",
                        sy_g=g, sy_nplp=npm, sy_err=0.0, sy_nblb=60, sy_kappa=kap, sy_truth=tn))
    for nb, g, npm in itertools.product((3, 6, 20), (0.3, 0.5, 1.0), (10, 40)):
        over = dict(base, mis_mech=_mis_mech(g), n_plp=npm + 20,
                    plp_mix=dict(synonymous=0.0, missense=npm / (npm + 20), PTV=20 / (npm + 20)), sy_mech=True,
                    n_blb=nb, blb_mix=dict(synonymous=0.0, missense=1.0, PTV=0.0), benign_method="benign")
        out.append(dict(_cell("SY", "mid", **over), std=False, sy_arms=",".join(SY_M_ARMS), sx_block="sy_mech_ref",
                        sy_g=g, sy_nplp=npm, sy_err=0.0, sy_nblb=nb))
    return out


def _make_cell_mix(exp, size, mix, **over):
    from analysis.consequence_cells_sim import generate as G
    return G.make_cell(exp, size, mix, **over)


def design(experiments=EXPERIMENTS):
    cells = []
    if "SA" in experiments:
        for size, g, tau, loc in itertools.product(("mid", "large"), (0.4, 0.6, 0.8, 0.95), (0.5, 0.8, 0.95), (1.0, 1.5)):
            cells.append(_cell("SA", size, kappa=3.5, mis_mech=_mis_mech(g), tau_ptv=tau, ptv_loc=loc))
        for g, tau in itertools.product((0.4, 0.6, 0.8, 0.95), (0.5, 0.8, 0.95)):          # weaker separation
            cells.append(_cell("SA", "mid", kappa=2.0, mis_mech=_mis_mech(g), tau_ptv=tau))
        for size, g in itertools.product(("mid", "large"), (0.6, 0.95)):                   # small PTV shift
            cells.append(_cell("SA", size, kappa=3.5, mis_mech=_mis_mech(g), tau_ptv=0.95, ptv_loc=1.25))
    if "SB" in experiments:
        for d, nb, g in itertools.product((0.0, 0.3, 0.6), (3, 10, 30), (0.6, 0.95)):
            cells.append(_cell("SB", "mid", mis_mech=_mis_mech(g), blb_mis_shift=d, **_blb(nb)))
    if "SC" in experiments:
        for npt, pi in itertools.product((5, 20, 80), (0.5, 0.9)):
            cells.append(_cell("SC", "mid", mis_mech=_mis_mech(0.8), pi_prot=dict(PTV=pi),
                               pop_share=dict(synonymous=0.22, PTV=npt / 500, missense=0.78 - npt / 500)))
    if "SD" in experiments:
        for size, g, cfg in itertools.product(("small", "mid", "large"), (0.6, 0.95),
                                              ("S1_m5", "S0_m5", "S2n5_m1", "S1_m1")):
            cells.append(_cell("SD", size, mis_mech=_mis_mech(g), fit_config=cfg, std=cfg == "S1_m5"))
    if "SG" in experiments:
        for size, g, tau, loc in itertools.product(("mid", "large"), (0.6, 0.95), (0.8, 0.95), (0.5, 0.75)):
            cells.append(_cell("SG", size, kappa=3.5, mis_mech=_mis_mech(g), tau_ptv=tau, ptv_loc=loc))
    if "SF" in experiments:
        for nm, nb, g in itertools.product((3, 5, 10, 20, 40), (3, 10, 30), (0.6, 0.95)):
            cells.append(_cell("SF", "mid", mis_mech=_mis_mech(g), n_plp=nm + 20,
                               plp_mix=dict(synonymous=0.0, missense=nm / (nm + 20), PTV=20 / (nm + 20)), **_blb(nb)))
    if "SX" in experiments:
        cells += _design_sx()
    if "SM" in experiments:
        cells += _design_sm()
    if "SN" in experiments:
        cells += _design_sn()
    if "SR" in experiments:
        cells += _design_sr()
    if "SV" in experiments:
        cells += _design_sv()
    if "SL" in experiments:
        cells += _design_sl()
    if "ST" in experiments:
        cells += _design_st()
    if "SY" in experiments:
        cells += _design_sy()
    if "SQ" in experiments:
        cells += _design_sq()
    if "SK" in experiments:
        cells += _design_sk()
    if "SU" in experiments:
        cells += _design_su()
    seen, out = set(), []
    for c in cells:
        if c["cell_id"] not in seen:
            seen.add(c["cell_id"]); out.append(c)
    return out


# ── data ─────────────────────────────────────────────────────────────────────────────────────────────────────────

def _split_exact(rng, n, mix):
    """Deterministic consequence counts (largest remainder), replacing generate._split's multinomial draw."""
    from analysis.consequence_cells_sim.generate import CONSEQUENCES
    ks = [k for k in CONSEQUENCES if mix.get(k, 0) > 0]
    p = np.array([mix[k] for k in ks], float)
    p = p / p.sum()
    raw = n * p
    cnt = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - cnt))[:int(n - cnt.sum())]:
        cnt[i] += 1
    return dict(zip(ks, cnt))


def make_data(c, rep):
    """generate.make_data with exact sample counts, plus the benign-missense shift (rows and evaluation draws)."""
    from analysis.consequence_cells_sim import generate as G
    orig, orig_draw = G._split, G._draw
    calls = []

    def _draw_rec(*a, **k):                     # records each draw's true score class (SY mechanism labels)
        out = orig_draw(*a, **k)
        calls.append(out[3])
        return out
    G._split = _split_exact
    G._draw = _draw_rec
    try:
        d = G.make_data(G.rng_for(c, rep), c)
    finally:
        G._split, G._draw = orig, orig_draw
    ev_cls = dict(zip(G.CONSEQUENCES, calls[-len(G.CONSEQUENCES):])) if len(calls) >= len(G.CONSEQUENCES) else {}
    n0 = len(d["score"])
    cls = np.concatenate(calls)[:n0] if calls else np.zeros(n0, "<U3")
    assert len(cls) == n0
    d["cls"] = cls
    d = _sy_data(d, c, rep)
    ov = float(c.get("blb_pop_overlap", 0.0))
    if ov:
        # SV (2026-12-07): a share of the B/LB rows are also population (gnomAD) rows, as in real data (e.g. all 7 OTC
        # B/LB); n_pop is kept by dropping as many population-only, non-pathogenic rows of the same consequences
        rng = np.random.default_rng([zlib.crc32(c.get("seed_id", c["cell_id"]).encode()), int(rep), 7])
        m = d["mask"]
        blb = np.flatnonzero(m[:, 1] & ~m[:, 2])
        k = int(round(ov * len(blb)))
        take = rng.choice(blb, k, replace=False) if k else np.array([], int)
        drop = []
        for csq in np.unique(d["csq"][take]):
            pool = np.flatnonzero(m[:, 2] & ~m[:, 0] & ~m[:, 1] & ~m[:, 3] & ~d["path"] & (d["csq"] == csq))
            n = int((d["csq"][take] == csq).sum())
            drop += list(rng.choice(pool, min(n, len(pool)), replace=False))
        m[take, 2] = True
        keep = np.ones(len(d["score"]), bool)
        keep[np.asarray(drop, int)] = False
        for key in ("score", "hi", "path", "csq", "mask", "cls"):
            d[key] = d[key][keep]
    dl = float(c.get("blb_mis_shift", 0.0))
    if dl:
        sel = (d["csq"] == "missense") & ~d["path"]
        d["score"] = np.where(sel, d["score"] - dl, d["score"])
        e = d["eval"]["missense"]
        e["x"] = np.where(~e["is_path"], e["x"] - dl, e["x"])
    sl = float(c.get("blb_sel_shift", 0.0))
    if sl:
        # SL selection noise: only the labelled B/LB missense rows move; population, evaluation and truth unchanged
        sel = d["mask"][:, 1] & (d["csq"] == "missense") & ~d["path"]
        d["score"] = np.where(sel, d["score"] - sl, d["score"])
    tail = float(c.get("blb_mis_tail", 0.0))
    if tail:
        # ST (2026-12-13): a share `tail` of truly benign missense (every sample and the evaluation draws) score in the
        # intermediate class (-int_loc * kappa) instead of their own class; truth: B_missense = (1 - tail) B + tail int
        from analysis.consequence_cells_sim import generate as G
        locs = G.class_locs(c)
        rng = np.random.default_rng([zlib.crc32(c["cell_id"].encode()), int(rep), 13])
        sel = (d["csq"] == "missense") & ~d["path"] & (rng.random(len(d["score"])) < tail)
        own = np.array([locs.get(k, 0.0) for k in d["cls"]])
        d["score"] = np.where(sel, d["score"] - own + locs["int"], d["score"])
        e = d["eval"]["missense"]
        ecls = ev_cls.get("missense")
        assert ecls is not None and len(ecls) == len(e["x"])
        esel = ~e["is_path"] & (rng.random(len(e["x"])) < tail)
        eown = np.array([locs.get(k, 0.0) for k in ecls])
        e["x"] = np.where(esel, e["x"] - eown + locs["int"], e["x"])
    return d


def _sy_data(d, c, rep):
    """SY data options (opt-in; no-ops when absent): pop_keep_path (pathogenic population-only rows kept with this
    probability: purifying selection / gnomAD depletion), n_assayed (unlabelled assayed rows, unselected, consequence
    shares as the population; in no sample), sy_mech (d["matched"]: P/LP whose true score class is abnormal, i.e. the
    assay measures its mechanism; mech_label_err flips that label for this share of P/LP missense)."""
    from analysis.consequence_cells_sim import generate as G
    rng = np.random.default_rng([zlib.crc32(c["cell_id"].encode()), int(rep), 11])
    keep_p = float(c.get("pop_keep_path", 1.0))
    if keep_p < 1:
        m = d["mask"]
        pop_only = m[:, 2] & ~m[:, 0] & ~m[:, 1] & ~m[:, 3]
        drop = pop_only & d["path"] & (rng.random(len(d["score"])) > keep_p)
        for key in ("score", "hi", "path", "csq", "mask", "cls"):
            d[key] = d[key][~drop]
    na = int(c.get("n_assayed", 0))
    if na:
        parts = {k: [] for k in ("score", "hi", "path", "csq", "cls")}
        for csq, n in _split_exact(rng, na, c["pop_share"]).items():
            sc, hi, pth, cl = G._draw(rng, c, csq, n)
            for k, v in (("score", sc), ("hi", hi), ("path", pth), ("csq", np.full(n, csq)), ("cls", cl)):
                parts[k].append(v)
        for k, v in parts.items():
            d[k] = np.concatenate([d[k]] + v)
        d["mask"] = np.vstack([d["mask"], np.zeros((na, 4), bool)])
    if c.get("sy_mech"):
        mt = d["mask"][:, 0] & (d["csq"] == "missense") & (d["cls"] != "nor")
        err = float(c.get("mech_label_err", 0.0))
        if err:
            pl = d["mask"][:, 0] & (d["csq"] == "missense")
            flip = pl & (rng.random(len(mt)) < err)
            mt = np.where(flip, ~mt & pl, mt)
        d["matched"] = mt
    return d


def to_rows(d, c, ds="sim"):
    """Replicate rows in csq_analysis.annotate format (one row per variant; strata keys use plp/blb/pop/syn, csq,
    the SpliceAI flag in splice-measuring assays, and no AF proxy)."""
    m = d["mask"]
    n = len(d["score"])
    r = pd.DataFrame(dict(dataset=ds, variant_id=[f"v{i}" for i in range(n)], score=d["score"].astype(float),
                          csq=d["csq"], plp=m[:, 0], blb=m[:, 1], pop=m[:, 2], syn=m[:, 3], vus=False,
                          spliceai_max=np.where(d["hi"], 0.5, 0.0), gnomad_maf=0.0,
                          detects_splice=c["assay"] == "fitness", path=d["path"]))
    if "matched" in d:                           # SY mechanism block only: splits the P/LP missense strata
        r["matched"] = d["matched"]
    return r


def tilt_summary(us, recs, K, eps=1e-6):
    """Component tilt of the B/LB missense stratum (Ross 2026-12-08, benign-side routing criterion): per bootstrap,
    with composite weights w_P (P/LP missense), w_mis (B/LB missense) and w_ref (reference: B = all B/LB, arm
    mis_Ball_b; C = mean of all B/LB and the synonymous sample, arm mis_Ball_syn) and component loadings
    s_k = log(w_P,k / w_ref,k): tilt = (w_mis - w_ref) . s (> 0: B/LB missense lean toward the components P/LP
    favour); tilt_rel = tilt / ((w_P - w_ref) . s). Returns est_tilt_{B,C}_{pos,med,rel_med,rel_p5,rel_p95},
    plus the score-level tilt of the accepted rule (routed P/LP) as est_stilt_{B,C}_{pos,med,rel_med,pos_tol,pos_abs}
    (pos_abs: tilt > 1e-6, the real-data rule)."""
    from scipy.stats import skewnorm
    from src.assay_calibration.fit_utils.strata import compose_weights
    MA = np.asarray(us.composition("mis"))
    MPOOL = np.asarray(us.composition("pool"))
    MR = {"B": np.asarray(us.composition("mis_Ball_b")), "C": np.asarray(us.composition("mis_Ball_syn"))}
    acc = {r: ([], []) for r in MR}
    # score-level tilt (the accepted real-data rule, Ross 2026-12-09; csq_analysis.csq_routing): routed P/LP (missense
    # if >= 4 P/LP missense, else pooled), stilt = int (f_mis - f_ref) log(f_P / f_ref) dx
    p_mis = float(MA[0].sum()) >= 4
    sacc = {r: [] for r in MR}
    fits = [rec.get(f"{K}c") for rec in recs.values()]
    fits = [r for r in fits if r and "fit" in r]
    xg = None
    if fits:
        allp = np.array([np.asarray(r["fit"]["component_params"], float) for r in fits])
        xg = np.linspace(np.percentile(allp[:, :, 1] - 5 * allp[:, :, 2], 1),
                         np.percentile(allp[:, :, 1] + 5 * allp[:, :, 2], 99), 2000)
    for r in fits:
        W = np.asarray(r["fit"]["weights"], float)
        A = compose_weights(W, MA)
        wp, wm = A[0], A[1]
        if not (np.isfinite(wm).all() and wm.sum() > 0 and np.isfinite(wp).all() and wp.sum() > 0):
            continue
        wps = wp if p_mis else compose_weights(W, MPOOL)[0]
        phi = np.array([skewnorm.pdf(xg, a, loc, sc) for a, loc, sc in np.asarray(r["fit"]["component_params"], float)])
        for code, M in MR.items():
            R = compose_weights(W, M)
            okb = np.isfinite(R[1]).all() and R[1].sum() > 0
            oks = np.isfinite(R[3]).all() and R[3].sum() > 0
            if not (okb or oks):
                continue
            wr = (R[1] + R[3]) / 2 if code == "C" and okb and oks else (R[1] if okb else R[3])
            s = np.log(np.clip(wp, eps, None)) - np.log(np.clip(wr, eps, None))
            d, den = float((wm - wr) @ s), float((wp - wr) @ s)
            acc[code][0].append(d)
            acc[code][1].append(d / den if den > 0 else np.nan)
            if np.isfinite(wps).all() and wps.sum() > 0:
                fp, fm, fr = (wps / wps.sum()) @ phi, (wm / wm.sum()) @ phi, (wr / wr.sum()) @ phi
                L = np.log(np.maximum(fp, 1e-300)) - np.log(np.maximum(fr, 1e-300))
                m = (fp > 1e-12 * fp.max()) | (fr > 1e-12 * fr.max()) | (fm > 1e-12 * fm.max())
                ts = float(((fm - fr) * L)[m].sum() * (xg[1] - xg[0]))
                den = float(((fp - fr) * L)[m].sum() * (xg[1] - xg[0]))     # KL(P||ref) + KL(ref||P)
                sacc[code].append((ts, ts / den if den > 0 else np.nan))
    out = {}
    for code, t in sacc.items():
        if t:
            t, tr = np.array(t).T
            # relative tilt (share of the P/LP-vs-reference divergence): > 1e-3 separates real tilt from rounding
            # noise when B/LB missense and the reference coincide (tilt ~1e-12, whose sign is arbitrary)
            out.update({f"est_stilt_{code}_pos": float((t > 0).mean()), f"est_stilt_{code}_med": float(np.median(t)),
                        f"est_stilt_{code}_rel_med": float(np.nanmedian(tr)),
                        f"est_stilt_{code}_pos_tol": float(np.mean(np.nan_to_num(tr) > 1e-3)),
                        f"est_stilt_{code}_pos_abs": float(np.mean(t > 1e-6))})
    for code, (t, tr) in acc.items():
        if not t:
            continue
        t, tr = np.array(t), np.array(tr)
        out.update({f"est_tilt_{code}_pos": float((t > 0).mean()), f"est_tilt_{code}_med": float(np.median(t))})
        if np.isfinite(tr).any():
            out.update({f"est_tilt_{code}_rel_med": float(np.nanmedian(tr)),
                        f"est_tilt_{code}_rel_p5": float(np.nanpercentile(tr, 5)),
                        f"est_tilt_{code}_rel_p95": float(np.nanpercentile(tr, 95))})
    return out


# ── truth ────────────────────────────────────────────────────────────────────────────────────────────────────────

def true_log_lr(x, c, csq):
    """generate.true_log_lr, with benign missense at -blb_mis_shift and a share blb_mis_tail of them intermediate."""
    from analysis.consequence_cells_sim import generate as G
    dl = float(c.get("blb_mis_shift", 0.0))
    tail = float(c.get("blb_mis_tail", 0.0))
    if (not dl and not tail) or csq != "missense":
        return G.true_log_lr(x, c, csq)
    t = G.truth(c, csq)
    if tail:
        t = dict(t, B={k: (1 - tail) * v + (tail if k == "int" else 0.0) for k, v in t["B"].items()})
        if "int" not in t["B"]:
            t["B"]["int"] = tail

    def mix(shares, nor_loc):
        lc = G._comp_logpdf(x, c)
        lc["nor"] = G._comp_logpdf(x - nor_loc, c)["nor"]  # normal class shifted (Gaussian or skew-normal)
        terms = [np.log(v) + lc[k] for k, v in shares.items() if v > 0]
        return np.logaddexp.reduce(np.vstack(terms), axis=0)
    return mix(t["P"], 0.0) - mix(t["B"], -dl)


def truth_row(c):
    from scipy.stats import norm
    from analysis.consequence_cells_sim import generate as G
    from analysis.consequence_cells_sim.mech_overlap import sim_truth
    k = c["kappa"]
    grid = np.linspace(-k * max(c.get("ptv_loc", 1.0), 1.0) - 6, 6, 2001)
    r = {f"true_pi__{x}": G.truth(c, x)["pi"] for x in G.CONSEQUENCES} | sim_truth(c, grid)
    dl = float(c.get("blb_mis_shift", 0.0))
    r["true_tv_B"] = float(2 * norm.cdf(abs(dl) / 2) - 1)   # TV of N(-dl, 1) vs N(0, 1), either direction
    tail = float(c.get("blb_mis_tail", 0.0))
    if tail:                                              # TV of (1 - t) N(0, 1) + t N(-L, 1) vs N(0, 1)
        L = k * c.get("int_loc", 0.5)
        r["true_tv_B"] = float(tail * (2 * norm.cdf(L / 2) - 1))
    return r


# ── evaluation ───────────────────────────────────────────────────────────────────────────────────────────────────

def evaluate(row, p, csq, res, ev, c, mapping):
    from analysis.calibration_quality.run import (conservative_lr, lr_bounds, points_of, posterior, posterior_metrics,
                                                  truth_points)
    from analysis.consequence_cells_sim import generate as G
    pi = G.truth(c, csq)["pi"]
    x, is_path = ev[csq]["x"], ev[csq]["is_path"]
    tl = true_log_lr(x, c, csq)
    prior = float(res["prior"])
    row[f"{p}_prior"] = prior
    row[f"{p}_prior_err"] = prior - pi
    l5, l50, l95 = lr_bounds(res, x)
    err = np.abs(l50 - tl)
    row[f"{p}_llr_mae"] = float(np.nanmean(err))
    tail = np.abs(tl) > np.log(2)
    row[f"{p}_llr_mae_tail"] = float(np.nanmean(err[tail])) if tail.any() else np.nan
    lr_c = conservative_lr(l5, l95)
    pm = posterior_metrics(posterior(lr_c, prior), posterior(np.exp(tl), pi), lr_c)
    for k in ("post_mae", "post_over", "post_over_mean"):
        row[f"{p}_{k}"] = pm[k]
    est = points_of(res, x)
    tru = truth_points(tl, pi, mapping)
    row[f"{p}_pts_over"] = float(((est > np.maximum(tru, 0)) | (est < np.minimum(tru, 0))).mean())
    row[f"{p}_pts_wrong"] = float((((est > 0) & (tru < 0)) | ((est < 0) & (tru > 0))).mean())
    row[f"{p}_pts_det"] = float((est != 0).mean())
    row[f"{p}_truth_pts_det"] = float((tru != 0).mean())
    row[f"{p}_pts_mean_abs_err"] = float(np.abs(est - tru).mean())
    # SV (2026-12-07): bootstrap spread of log LR and one-sided coverage of the true log LR by the bound that sets
    # evidence (p95 on the benign side, p5 on the pathogenic side; nominal 0.95), prior-free; plus overstatement split
    # by direction (estimated points beyond truth toward pathogenic / toward benign)
    row[f"{p}_llr_width"] = float(np.nanmedian(l95 - l5))
    bs, ps = tl < 0, tl > 0
    row[f"{p}_cov_ben"] = float((tl[bs] <= l95[bs]).mean()) if bs.any() else np.nan
    row[f"{p}_cov_path"] = float((tl[ps] >= l5[ps]).mean()) if ps.any() else np.nan
    st_ = np.abs(tl) > np.log(2)                  # where the truth is at least a factor 2 from LR 1
    row[f"{p}_cov_ben_tail"] = float((tl[bs & st_] <= l95[bs & st_]).mean()) if (bs & st_).any() else np.nan
    row[f"{p}_cov_path_tail"] = float((tl[ps & st_] >= l5[ps & st_]).mean()) if (ps & st_).any() else np.nan
    row[f"{p}_pts_over_path"] = float((est > np.maximum(tru, 0)).mean())
    row[f"{p}_pts_over_ben"] = float((est < np.minimum(tru, 0)).mean())
    for lab, sel in (("path", is_path), ("ben", ~is_path)):
        row[f"{p}_{lab}_n"] = int(sel.sum())
        row[f"{p}_{lab}_benev"] = float((est[sel] < 0).mean()) if sel.any() else np.nan
        row[f"{p}_{lab}_pathev"] = float((est[sel] > 0).mean()) if sel.any() else np.nan


def true_log_lr_matched(x, c, csq="missense"):
    """Pathogenic-side target of mechanism-matched calibration: log f(x | pathogenic through a measured mechanism) -
    log f(x | not that) (benign, or pathogenic through an unmeasured mechanism, which scores normal), and its prior
    P(pathogenic, measured) = pi (1 - P_nor)."""
    from analysis.consequence_cells_sim import generate as G
    t = G.truth(c, csq)
    pi, P, B = t["pi"], t["P"], t["B"]
    pn = P.get("nor", 0.0)
    pm = {k: v / (1 - pn) for k, v in P.items() if k != "nor" and v > 0} if pn < 1 else {}
    neg = {k: (1 - pi) * B.get(k, 0.0) + (pi * pn if k == "nor" else 0.0) for k in G.CLASSES}
    tot = sum(neg.values())
    neg = {k: v / tot for k, v in neg.items()}
    if not pm:
        return np.zeros(len(x)), 0.0
    return G._mix_logpdf(x, c, pm) - G._mix_logpdf(x, c, neg), pi * (1 - pn)


def evaluate_mech(row, kept, mapping, c, rep, n_eval=10000):
    """SY mechanism block: M0 all P/LP (mis_Ball), M1 matched P/LP only (mech_matched), M2 = M1's pathogenic evidence
    + M0's benign evidence, M3 production unmixing (mis_Ball_pm). Held-out missense draws with their true score class:
    pathogenic-side log LR error vs the matched target (and its truth points under the matched prior), benign-side
    log LR error vs the standard target, and label rates: matched pathogenic with pathogenic evidence, unmatched
    pathogenic with benign evidence (what dropping unmatched P/LP costs), benign with pathogenic / benign evidence."""
    from analysis.calibration_quality.run import lr_bounds, points_of, truth_points
    from analysis.consequence_cells_sim import generate as G
    rng = np.random.default_rng([zlib.crc32(c["cell_id"].encode()), int(rep), 13])
    x, _, pth, cls = G._draw(rng, c, "missense", n_eval)
    matched = pth & (cls != "nor")
    tl_m, pi_m = true_log_lr_matched(x, c)
    tl_b, pi_b = G.true_log_lr(x, c, "missense"), G.truth(c, "missense")["pi"]
    tru_m = truth_points(tl_m, pi_m, mapping) if pi_m > 0 else np.zeros(len(x), int)
    tru_b = truth_points(tl_b, pi_b, mapping)
    r0, r1, r3 = (kept.get((mapping, a)) for a in ("mis_Ball", "mech_matched", "mis_Ball_pm"))
    pts = {}
    if r0 is not None:
        pts["M0"] = points_of(r0, x)
    if r1 is not None:
        pts["M1"] = points_of(r1, x)
    if r0 is not None and r1 is not None:
        pts["M2"] = np.where(pts["M1"] > 0, pts["M1"], np.where(pts["M0"] < 0, pts["M0"], 0))
    if r3 is not None:
        pts["M3"] = points_of(r3, x)
    lr = {}
    for k, r in (("M0", r0), ("M1", r1), ("M3", r3)):
        if r is not None:
            lr[k] = lr_bounds(r, x)[1]
    if r3 is not None and r3.get("log_lr_pathogenic") is not None:   # M3's pathogenic-direction (unmixed) curve
        lr["M3_path"] = lr_bounds(dict(r3, log_lr_plus=r3["log_lr_pathogenic"]), x)[1]
    if "M0" in lr and "M1" in lr:
        lr["M2_path"], lr["M2_ben"] = lr["M1"], lr["M0"]
    p = f"mech__{mapping}"
    row[f"{p}__true_pi_matched"] = pi_m
    for k, e in pts.items():
        q = f"{p}__{k}"
        row[f"{q}__matched_pathev"] = float((e[matched] > 0).mean()) if matched.any() else np.nan
        un = pth & ~matched
        row[f"{q}__unmatched_benev"] = float((e[un] < 0).mean()) if un.any() else np.nan
        row[f"{q}__benign_pathev"] = float((e[~pth] > 0).mean())
        row[f"{q}__benign_benev"] = float((e[~pth] < 0).mean())
        pos, neg = e > 0, e < 0
        row[f"{q}__path_pts_mae"] = float(np.abs(np.where(pos, e, 0) - np.maximum(tru_m, 0)).mean())
        row[f"{q}__ben_pts_mae"] = float(np.abs(np.where(neg, e, 0) - np.minimum(tru_b, 0)).mean())
        row[f"{q}__path_over"] = float((np.where(pos, e, 0) > np.maximum(tru_m, 0)).mean())
        row[f"{q}__ben_over"] = float((np.where(neg, e, 0) < np.minimum(tru_b, 0)).mean())
    # each side's log LR error over its own evidence region: pathogenic side where the matched target or the estimate
    # is > 0 (the region pathogenic evidence comes from), benign side where the standard target or the estimate is < 0
    def _mae(est, tgt, side):
        sel = (tgt > 0) | (est > 0) if side == "path" else (tgt < 0) | (est < 0)
        return float(np.nanmean(np.abs(est[sel] - tgt[sel]))) if sel.any() else np.nan
    curves = {"M0": ("M0", "M0"), "M1": ("M1", "M1"), "M2": ("M2_path", "M2_ben"), "M3": ("M3_path", "M3")}
    for k, (kp, kb) in curves.items():
        if kp in lr:
            row[f"{p}__{k}__llr_mae_path"] = _mae(lr[kp], tl_m, "path")
        if kb in lr:
            row[f"{p}__{k}__llr_mae_ben"] = _mae(lr[kb], tl_b, "ben")
    # priors behind each side's evidence: pathogenic side vs P(pathogenic, measured mechanism), benign side vs P(path)
    def _f(v):
        return float(v) if v is not None and np.isfinite(float(v)) else np.nan
    row[f"{p}__true_pi"] = float(pi_b)
    row[f"{p}__true_matched_share"] = float(matched.sum() / pth.sum()) if pth.any() else np.nan
    if r0 is not None:
        row[f"{p}__M0__prior"] = _f(r0.get("prior"))
    if r1 is not None:
        row[f"{p}__M1__prior_path"] = _f(r1.get("prior"))            # labels: matched P/LP vs the reference
    if r3 is not None:
        row[f"{p}__M3__prior"] = _f(r3.get("prior"))
        row[f"{p}__M3__prior_path"] = _f(r3.get("pathomechanism_prior"))
        row[f"{p}__M3__gamma_hat"] = _f(r3.get("PLP_frac_pathomechanism_measured"))
        row[f"{p}__M3__estimator"] = str(r3.get("pathomechanism_estimator_used"))
        row[f"{p}__M3__ref_n"] = _f(r3.get("pathomechanism_ref_n"))
    # how well unmixing (M3, no labels) proxies curated matched controls (M2), pathogenic side
    if "M3" in pts and "M2" in pts:
        a, b = np.maximum(pts["M3"], 0), np.maximum(pts["M2"], 0)
        row[f"{p}__M3vsM2__path_pts_same"] = float((a == b).mean())
        row[f"{p}__M3vsM2__path_pts_mad"] = float(np.abs(a - b).mean())
        row[f"{p}__M3vsM2__path_pts_above"] = float((a > b).mean())     # M3 gives more pathogenic points
        row[f"{p}__M3vsM2__path_pts_below"] = float((a < b).mean())
        row[f"{p}__M3vsM2__pathev_agree"] = float(((a > 0) == (b > 0)).mean())
    if "M3_path" in lr and "M2_path" in lr:
        sel = (lr["M3_path"] > 0) | (lr["M2_path"] > 0)
        if sel.any():
            d = lr["M3_path"][sel] - lr["M2_path"][sel]
            row[f"{p}__M3vsM2__llr_path_mad"] = float(np.nanmean(np.abs(d)))
            row[f"{p}__M3vsM2__llr_path_bias"] = float(np.nanmean(d))


# ── standard refits ──────────────────────────────────────────────────────────────────────────────────────────────

def _std_masks(d):
    """{arm: (fit mask, calibration mask, benign_method)}; the missense refits fit with gnomAD all and calibrate with
    gnomAD missense, as hpc/prepare.py + run_igvf_batch --population-type gnomAD_missense_nsSNV do."""
    m = d["mask"].astype(bool)
    mis = d["csq"] == "missense"
    fit_ctl = m.copy()
    fit_ctl[~mis, 0] = False
    fit_ctl[~mis, 1] = False
    cal_ctl = fit_ctl.copy()
    cal_ctl[~mis, 2] = False
    return {"std_pool": (m, m, "avg"), "std_misctl": (fit_ctl, cal_ctl, "avg"),
            "std_misctl_bref": (fit_ctl, cal_ctl, "benign")}


def _std_calibrate(ss, fits, seeds, K, mapping, bm):
    from src.assay_calibration.pipeline.config import PipelineConfig
    from src.assay_calibration.pipeline.visualize import process_component_fits
    import tempfile
    lg = logging.getLogger("csqsim")
    lg.setLevel(logging.ERROR)
    with tempfile.TemporaryDirectory() as tmp:
        cfg = PipelineConfig(dataset_csv="", dataset_name="sim", output_dir=tmp, components=[K], benign_method=bm,
                             use_median_prior=True, use_2c_equation=False, point_values=list(range(1, 9)), n_jobs=1,
                             acmg_mapping_method=mapping)
        try:
            return process_component_fits(fits=fits, scoreset=ss, config=cfg, n_c=K, logger=lg,
                                          bootstrap_seeds=np.asarray(seeds))
        except Exception:
            return None


# ── one replicate ────────────────────────────────────────────────────────────────────────────────────────────────

SAVE_PCTS = (2.5, 5, 50, 95, 97.5)


def save_variants(store, arm, mapping, csq, res, ev, c):
    """Per-variant record of one calibration on the held-out draws of `csq` (opt-in, for offline routing rules):
    estimated points, log lr+ at SAVE_PCTS across bootstraps, the prior; the draws, labels and truth once."""
    from analysis.calibration_quality.run import points_of, truth_points
    from analysis.consequence_cells_sim import generate as G
    x = ev[csq]["x"]
    if f"{csq}__x" not in store:
        tl = true_log_lr(x, c, csq)
        store[f"{csq}__x"] = x.astype(np.float32)
        store[f"{csq}__is_path"] = ev[csq]["is_path"].astype(bool)
        store[f"{csq}__true_llr"] = tl.astype(np.float32)
        store[f"{csq}__true_pi"] = np.float64(G.truth(c, csq)["pi"])
    if f"{csq}__truth_pts__{mapping}" not in store:
        store[f"{csq}__truth_pts__{mapping}"] = truth_points(store[f"{csq}__true_llr"].astype(float),
                                                             float(store[f"{csq}__true_pi"]), mapping).astype(np.int8)
    p = f"{csq}__{arm}__{mapping}"
    store[f"{p}__pts"] = points_of(res, x).astype(np.int8)
    sr, llr = np.asarray(res["score_range"], float), np.asarray(res["log_lr_plus"], float)
    at = np.vstack([np.interp(x, sr, r) for r in llr])
    store[f"{p}__llr"] = np.nanpercentile(at, SAVE_PCTS, axis=0).astype(np.float32)
    store[f"{p}__prior"] = np.float64(res["prior"])


def run_cell(c, rep, B=B_DEFAULT, R=R_DEFAULT, arms=STRATA_ARMS, mappings=MAPPINGS, std=True, variants=None,
             variant_csqs=("missense",)):
    """One replicate. `arms` / `mappings` / `std` narrow the run (defaults: the full paper design); a dict passed as
    `variants` is filled with per-variant records (save_variants) of each consequence in `variant_csqs` for every arm
    that calibrates it. An arm "<arm>@<src>" is <arm>'s composition at the prior arm <src> estimated in the same
    mapping (src must come earlier in `arms`); ptv_poolprior is ptv_gall@pool."""
    from analysis.consequence_cells_sim import generate as G
    from analysis.consequence_cells_sim.run import fit_arm, scoreset
    from csq_analysis import criteria as CR
    from csq_analysis.calibrate import calibrate_arm
    from csq_analysis.fits import FIT_CONFIGS, fit_records, layout_rows
    if c.get("sq_fits"):                                   # SQ cells: several fits per replicate (run_cell_sq)
        return run_cell_sq(c, rep, B, R, mappings)
    if c.get("sk_block"):                                  # SK cells: pooled and per-consequence fits at several K
        return run_cell_sk(c, rep, B, R, mappings, variants)
    t0 = time.time()
    if c.get("sy_arms"):                                   # SY cells carry their own arm list
        arms = tuple(c["sy_arms"].split(","))
    row = {k: (v if not isinstance(v, dict) else json.dumps(v, sort_keys=True)) for k, v in c.items()}
    row.update(rep=int(rep), B=B, R=R, **truth_row(c))
    K = int(c.get("fit_K") or G.n_components(c))           # fit_K (SM): fitted K differs from the true class count
    row.update(true_K=G.n_components(c), fit_K=K)
    cfgname = c.get("fit_config", "S1_m5")
    try:
        d = make_data(c, rep)
        ev = d["eval"]
        rows = to_rows(d, c)
        mis, ptv = rows.csq.eq("missense"), rows.csq.eq("PTV")
        row.update(n_plp_mis=int((rows.plp & mis).sum()), n_plp_ptv=int((rows.plp & ptv).sum()),
                   n_blb_mis=int((rows.blb & mis).sum()), n_blb=int(rows.blb.sum()),
                   n_pop_mis=int((rows["pop"] & mis).sum()), n_pop_ptv=int((rows["pop"] & ptv).sum()))
        # strata fit, criteria and paper arms
        if variants is not None:                                # labeled training scores, for empirical statistics
            lab = (rows.plp | rows.blb | rows.syn).to_numpy()
            variants["train__score"] = rows.score.to_numpy(np.float32)[lab]
            variants["train__csq"] = rows.csq.to_numpy().astype("U10")[lab]
            for k in ("plp", "blb", "syn"):
                variants[f"train__{k}"] = rows[k].to_numpy(bool)[lab]
        us, kw = layout_rows("sim", rows, FIT_CONFIGS[cfgname])
        if c.get("shape") != "skew":                        # Gaussian truth: Gaussian components; skew-normal
            kw = dict(kw, force_gaussian=True)              # truth (SX): production skew-normal components
        recs = fit_records(us, kw, K, list(range(B)), R, "sim", cfgname)
        row["strata_n_fits"] = sum(1 for r in recs.values() if f"{K}c" in r)
        try:
            row.update(tilt_summary(us, recs, K))
        except Exception as e:                              # diagnostic only; never fails the replicate
            row["est_tilt_error"] = repr(e)[:200]
        row["n_strata"] = len(us.names)
        S = CR.setup(us, "avg")
        per = [CR.one_fit(r[f"{K}c"]["fit"], S) for r in recs.values() if f"{K}c" in r]
        if per:
            cr = CR.summarise(per)
            row.update({f"est_{k}": v for k, v in cr.items()})
            row.update({f"est_{k}": v for k, v in CR.flags(cr).items()})
            row["est_estimator"] = S["method"]
            # the same criteria with each bootstrap's own in-bag P/LP scores (est_ib_*: bootstrap intervals that
            # include the labeled sample's resampling), plus the KS over score bootstraps with those gammas
            per_ib = [CR.one_fit(r[f"{K}c"]["fit"], S, CR.inbag_scores(us, kw, K, int(sd), S))
                      for sd, r in recs.items() if f"{K}c" in r]
            ci = CR.summarise(per_ib)
            row.update({f"est_ib_{k}": v for k, v in ci.items()})
            try:
                row.update({f"est_ib_{k}": v for k, v in CR.ks_criteria(S["ks"], per_ib, ci.get("gamma_missense_med", np.nan),
                                                                        ci.get("gamma_PTV_med", np.nan)).items()
                            if isinstance(v, (int, float, np.floating))})
            except Exception as e:                          # recorded, not raised
                row["est_ib_ks_error"] = repr(e)[:200]
        st = dict(K=K, benign_method=c.get("benign_method", "avg"), liberal_monotonicity=True, clinvar_release="2025")
        kept_res = {}
        for mapping in mappings:
            priors = {}                                 # arm -> its estimated prior in this mapping
            for arm in arms:
                base, _, src = arm.partition("@")       # "<arm>@<src>": prior fixed at arm src's (run src first)
                if arm == "ptv_poolprior":
                    src = "pool"
                mp = priors.get(src) if src else None
                if not src:                             # arms with a fixed prior in strata_uni.ARMS (e.g. ptv_fix10)
                    from csq_analysis.strata_uni import arm_options
                    mp = arm_options(base).get("manual_prior")   # (fix 2026-12-14: was ignored, prior estimated)
                if src and mp is None:
                    row[f"{arm}__{mapping}_ok"] = False
                    continue
                try:
                    cal, res = calibrate_arm(us, recs, base, mapping, st, manual_prior=mp, n_jobs=1, return_res=True)
                except Exception as e:
                    cal, res = dict(status=f"error: {repr(e)[:200]}"), None
                ok = res is not None
                row[f"{arm}__{mapping}_ok"] = ok
                if not ok:
                    continue
                priors[arm] = float(res["prior"])
                kept_res[(mapping, arm)] = res
                row[f"{arm}__{mapping}_bm"] = cal.get("benign_method")
                if cal.get("virtual_ctx"):
                    row.update({f"{arm}__ctx_{k}": v for k, v in cal["virtual_ctx"].items()})
                for csq in _eval_csqs(arm):
                    evaluate(row, f"{arm}__{mapping}__{csq}", csq, res, ev, c, mapping)
                if variants is not None:
                    for csq in variant_csqs:
                        if csq in _eval_csqs(arm):
                            save_variants(variants, arm, mapping, csq, res, ev, c)
        if c.get("sy_mech"):
            for mapping in mappings:
                evaluate_mech(row, kept_res, mapping, c, rep)
        # standard refits
        if std and c.get("std", True) and rep < c.get("std_reps", STD_REPS):
            sc = d["score"].astype(float)
            fitted = {}
            for arm, (mf, mc, bm) in _std_masks(d).items():
                if arm == "std_pool":
                    bm = c.get("benign_method", bm)
                key = mf.tobytes()
                if key not in fitted:
                    ss_f, keep = scoreset(sc, mf)
                    fitted[key] = (keep, *fit_arm(ss_f, K, B, R, True))
                keep, fits, seeds = fitted[key]
                row[f"{arm}_n_fits"] = len(fits)
                if not fits:
                    continue
                ss_c, keep_c = scoreset(sc, mc)
                for mapping in mappings:
                    res = _std_calibrate(ss_c, fits, seeds, K, mapping, bm)
                    row[f"{arm}__{mapping}_ok"] = res is not None
                    if res is None:
                        continue
                    for csq in _eval_csqs(arm):
                        evaluate(row, f"{arm}__{mapping}__{csq}", csq, res, ev, c, mapping)
        row["status"] = "ok"
    except Exception as e:  # recorded, not raised
        import traceback
        row["status"] = f"error: {type(e).__name__}: {e} | {traceback.format_exc()[-400:]}"[:700]
    row["seconds"] = round(time.time() - t0, 1)
    return row


# ── task files ───────────────────────────────────────────────────────────────────────────────────────────────────

def _task_id(t):
    return f"{t['cell']['cell_id']}__rep{t['rep']}"


def _git_hash():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              cwd=Path(__file__).resolve().parents[1]).stdout.strip()
    except Exception:
        return None


def make(out_dir, reps=REPS, B=B_DEFAULT, R=R_DEFAULT, experiments=EXPERIMENTS, arms=None, mappings=None, std=True,
         variants=False, variant_csqs=None):
    """Task file. The defaults are the full paper design; arms / mappings / std=False / variants=True narrow a rerun
    (same cells and seeds) and save per-variant records (missense, or `variant_csqs`) to <out_dir>/variants/<task>.npz."""
    cells = design(experiments)
    opts = dict(arms=list(arms or STRATA_ARMS), mappings=list(mappings or MAPPINGS), std=bool(std),
                variants=bool(variants))
    if variant_csqs:
        opts["variant_csqs"] = list(variant_csqs)
    tasks = [dict(cell=c, rep=r, B=B, R=R, opts=opts) for r in range(reps) for c in cells]   # rep-major
    out = Path(out_dir)
    (out / "runs").mkdir(parents=True, exist_ok=True)
    (out / "tasks.json").write_text(json.dumps(tasks))
    n = pd.Series([c["experiment"] for c in cells]).value_counts().to_dict()
    (out / "bundle.json").write_text(json.dumps(dict(module="csq_analysis.sim", git=_git_hash(), reps=reps, B=B, R=R,
                                                     experiments=list(experiments), cells_per_experiment=n, **opts,
                                                     made=time.strftime("%Y-%m-%d %H:%M")), indent=1))
    print(f"{len(tasks)} tasks ({len(cells)} cells x {reps} reps; {n}) -> {out / 'tasks.json'}")


def _run_one(out_dir, t):
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(v, "1")
    f = Path(out_dir) / "runs" / f"{_task_id(t)}.csv"
    if f.exists():
        return
    o = dict(t.get("opts", {}))
    store = {} if o.pop("variants", False) else None
    row = run_cell(t["cell"], t["rep"], t["B"], t["R"], arms=tuple(o.get("arms", STRATA_ARMS)),
                   mappings=tuple(o.get("mappings", MAPPINGS)), std=o.get("std", True), variants=store,
                   variant_csqs=tuple(o.get("variant_csqs", ("missense",))))
    if store:                                                   # written before the csv, which marks the task done
        v = Path(out_dir) / "variants" / f"{_task_id(t)}.npz"
        v.parent.mkdir(parents=True, exist_ok=True)
        tmpv = v.with_name(v.stem + ".tmp.npz")
        np.savez_compressed(tmpv, **store)
        tmpv.rename(v)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    pd.DataFrame([row]).to_csv(tmp, index=False)
    tmp.rename(f)


def run(out_dir, index, per_index, workers):
    from joblib import Parallel, delayed
    tasks = json.loads((Path(out_dir) / "tasks.json").read_text())
    mine = tasks[index * per_index:(index + 1) * per_index]
    from csq_analysis.fits import run_safely, report_run   # one failing task must not cancel the rest of the index
    res = Parallel(n_jobs=workers or 1, verbose=5)(delayed(run_safely)(_run_one, out_dir, t) for t in mine)
    report_run(res, mine)


def collect(out_dir):
    out = Path(out_dir)
    fs = sorted((out / "runs").glob("*.csv"))
    n = len(json.loads((out / "tasks.json").read_text()))
    print(f"{len(fs)} of {n} tasks finished")
    if fs:
        df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
        df.to_csv(out / "results.csv.gz", index=False)
        print(f"  {len(df)} rows ({int((df.status == 'ok').sum())} ok) -> {out / 'results.csv.gz'}")


def smoke(B=4, R=2, out=None):
    """One cell per experiment, one replicate, tiny budget: checks the whole pipeline end to end."""
    cells = {}
    for c in design():
        cells.setdefault(c["experiment"], c)
    rows = []
    for c in cells.values():
        r = run_cell(c, 0, B, R)
        print(f"{c['cell_id']}: {r['status'][:300]} ({r['seconds']} s)")
        rows.append(r)
    df = pd.DataFrame(rows)
    if out:
        df.to_csv(out, index=False)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("out_dir")
    m.add_argument("--reps", type=int, default=REPS)
    m.add_argument("--B", type=int, default=B_DEFAULT)
    m.add_argument("--R", type=int, default=R_DEFAULT)
    m.add_argument("--experiments", default=",".join(EXPERIMENTS))
    m.add_argument("--arms", default=None, help="comma list (default: all strata arms)")
    m.add_argument("--mappings", default=None, help="comma list (default: tavtigian,lp_anchored)")
    m.add_argument("--no-std", action="store_true", help="skip the standard refits")
    m.add_argument("--variants", action="store_true", help="save per-variant missense records")
    m.add_argument("--variant-csqs", default=None, help="comma list of consequences to save (default missense)")
    r = sub.add_parser("run")
    r.add_argument("out_dir")
    r.add_argument("--index", type=int, required=True)
    r.add_argument("--per-index", type=int, required=True)
    r.add_argument("--workers", type=int, default=16)
    c = sub.add_parser("collect")
    c.add_argument("out_dir")
    s = sub.add_parser("smoke")
    s.add_argument("--B", type=int, default=4)
    s.add_argument("--R", type=int, default=2)
    s.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cmd == "make":
        sp = (lambda v: v.split(",") if v else None)
        make(a.out_dir, a.reps, a.B, a.R, a.experiments.split(","), sp(a.arms), sp(a.mappings), not a.no_std,
             a.variants, sp(a.variant_csqs))
    elif a.cmd == "run":
        run(a.out_dir, a.index, a.per_index, a.workers)
    elif a.cmd == "collect":
        collect(a.out_dir)
    else:
        smoke(a.B, a.R, a.out)


if __name__ == "__main__":
    main()
