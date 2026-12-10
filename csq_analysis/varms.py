"""Virtual calibration arms (plan 2026-12-09): a base arm of csq_analysis.strata_uni.ARMS whose composite weights are
transformed per bootstrap fit before calibration. Used for benign-reference weightings and soft routing
(shrinkage), which are not unions of strata and so cannot be role predicates. csq_analysis.calibrate.calibrate_arm
accepts these names like any arm; nothing else changes.

Spec: base (arm), bm (benign_method used for the transformed composites), post(Wc, W, roles, ctx) -> Wc' (Wc = the
base arm's composite weights, rows in the order of `roles`, indices into strata_uni.ROLES: 0 P/LP, 1 B/LB,
2 population, 3 synonymous; W = the fit's stratum weights), prep(us, records, K, M, roles) -> ctx (once per
calibration), cfg (extra PipelineConfig fields).

Arms
  mis_X25 / mis_X75   missense P/LP; reference X * w_B + (1 - X) * w_S with X = 0.25 / 0.75 (0.5 = mis_Ball_syn, C)
  mis_W2              reference = count-weighted union of all B/LB and the synonymous sample (overlap rows once)
  mis_W2d             reference = (n_B w_B + n_S w_S) / (n_B + n_S) (overlap rows counted twice)
  mis_W4              reference = X* w_B + (1 - X*) w_S, X* = (v_S + d2) / (v_B + v_S + d2): v = summed bootstrap
                      variance of each composite's weights, d2 = max(0, |mean w_B - mean w_S|^2 - v_B - v_S)
                      (MSE-optimal if all B/LB is unbiased and the synonymous sample biased by d)
  mis_Bclean          reference = all B/LB with its max-canonical pathogenic-excess part removed (AlphaMax-style):
                      d = norm(max(0, w_P - (w_B + w_S) / 2)), eta = min_k w_B,k / d_k, w_B' = norm(w_B - eta d)
  mis_lamP<l>         P/LP side shrunk: l * w_P,missense + (1 - l) w_P,pooled; reference C
  mis_lamB<l>         missense P/LP; reference l * w_B,missense + (1 - l) * C
  syn_lamB<l>         pooled P/LP; reference l * w_B,synonymous + (1 - l) * C; synonymous prior
  ptv_lamP<l>         l * w_P,PTV + (1 - l) w_P,pooled; reference C
  mis_Ball_pm         mis_Ball with the production two-LR / two-prior pathomechanism correction (subtraction_grid)
"""
from __future__ import annotations

import numpy as np

LAMBDAS = (0.25, 0.5, 0.75)


def _norm(v):
    v = np.clip(np.nan_to_num(np.asarray(v, float)), 0, None)
    t = v.sum()
    return v / t if t > 0 else np.full(len(v), np.nan)


def _ok(v):
    return v is not None and np.isfinite(v).all() and v.sum() > 0


def _row(roles, r):
    return roles.index(r) if r in roles else None


def _mix_b(Wc, roles, X):
    """Row B <- X * B + (1 - X) * S (either alone if the other is empty)."""
    b, s = _row(roles, 1), _row(roles, 3)
    out = Wc.copy()
    B = Wc[b] if b is not None else None
    S = Wc[s] if s is not None else None
    if _ok(B) and _ok(S):
        out[b] = X * B + (1 - X) * S
    elif not _ok(B) and _ok(S) and b is not None:
        out[b] = S
    return out


def _x_post(X):
    return lambda Wc, W, roles, ctx: _mix_b(Wc, roles, X)


def _extra_M(us, arm, role):
    """Row-level count vector of `arm`'s role (index into ROLES) over strata."""
    return np.asarray(us.composition(arm), float)[role][None, :]


def _compose(W, M):
    from src.assay_calibration.fit_utils.strata import compose_weights
    return compose_weights(W, M)[0] if M.sum() > 0 else np.full(W.shape[1], np.nan)


def _prep_union(us, records, K, M, roles):
    from csq_analysis import strata_uni as U
    st = us.stratum
    f = us.rows.to_dict("records")
    inb = np.array([U._role_in("mis_Ball_syn", "B", x) or U._role_in("mis_Ball_syn", "s", x) for x in f], bool)
    m = inb & (st >= 0)
    return dict(M_union=np.bincount(st[m], minlength=len(us.names)).astype(float)[None, :])


def _post_union(Wc, W, roles, ctx):
    out = Wc.copy()
    b = _row(roles, 1)
    u = _compose(W, ctx["M_union"])
    if b is not None and _ok(u):
        out[b] = u
    return out


def _prep_counts(us, records, K, M, roles):
    b, s = _row(roles, 1), _row(roles, 3)
    return dict(nB=float(M[b].sum()) if b is not None else 0.0, nS=float(M[s].sum()) if s is not None else 0.0)


def _post_double(Wc, W, roles, ctx):
    t = ctx["nB"] + ctx["nS"]
    return _mix_b(Wc, roles, ctx["nB"] / t if t > 0 else 0.5)


def _prep_w4(us, records, K, M, roles):
    from src.assay_calibration.fit_utils.strata import compose_weights
    b, s = _row(roles, 1), _row(roles, 3)
    WB, WS = [], []
    for rec in records.values():
        r = rec.get(f"{K}c") if rec else None
        if not r or "fit" not in r or b is None or s is None:
            continue
        Wc = compose_weights(np.asarray(r["fit"]["weights"], float), M)
        if _ok(Wc[b]) and _ok(Wc[s]):
            WB.append(Wc[b]); WS.append(Wc[s])
    if len(WB) < 3:
        return dict(X=0.5)
    WB, WS = np.array(WB), np.array(WS)
    vB, vS = float(WB.var(0).sum()), float(WS.var(0).sum())
    d2 = max(0.0, float(((WB.mean(0) - WS.mean(0)) ** 2).sum()) - vB - vS)
    den = vB + vS + d2
    # both references fixed across bootstraps and agreeing (e.g. all mass on one component): X is 0/0, so average
    return dict(X=(vS + d2) / den if den > 1e-8 else 0.5, vB=vB, vS=vS, d2=d2)


def _post_w4(Wc, W, roles, ctx):
    return _mix_b(Wc, roles, ctx["X"])


def _post_clean(Wc, W, roles, ctx):
    out = Wc.copy()
    p, b, s = _row(roles, 0), _row(roles, 1), _row(roles, 3)
    if b is None or not _ok(Wc[b]) or p is None or not _ok(Wc[p]):
        return out
    ref = (Wc[b] + Wc[s]) / 2 if s is not None and _ok(Wc[s]) else Wc[b]
    d = _norm(np.maximum(0, Wc[p] - ref))
    if not _ok(d):
        return out
    k = d > 1e-9
    eta = float(min(1.0, np.min(Wc[b][k] / d[k])))
    if eta < 1:
        out[b] = _norm(Wc[b] - eta * d)
    return out


def _prep_shrink(us, records, K, M, roles, p_arm=None, b_arm=None):
    ctx = {}
    if p_arm:
        ctx["M_P"] = _extra_M(us, p_arm, 0)
    if b_arm:
        ctx["M_B"] = _extra_M(us, b_arm, 1)          # the c-specific B/LB
    ctx["M_Ball"] = _extra_M(us, "pool", 1)
    ctx["M_S"] = _extra_M(us, "pool", 3)
    return ctx


def _default_c(W, ctx):
    b, s = _compose(W, ctx["M_Ball"]), _compose(W, ctx["M_S"])
    if _ok(b) and _ok(s):
        return (b + s) / 2
    return b if _ok(b) else s


def _post_shrink(lam, side):
    def post(Wc, W, roles, ctx):
        out = Wc.copy()
        p, b = _row(roles, 0), _row(roles, 1)
        C = _default_c(W, ctx)
        if side == "P":
            pc = _compose(W, ctx["M_P"])              # the c-specific P/LP; Wc[p] is the pooled P/LP (base arm)
            if p is not None and _ok(pc) and _ok(Wc[p]):
                out[p] = lam * pc + (1 - lam) * Wc[p]
            if b is not None and _ok(C):
                out[b] = C
        else:
            bc = _compose(W, ctx["M_B"])
            if b is not None and _ok(C):
                out[b] = lam * bc + (1 - lam) * C if _ok(bc) else C
        return out
    return post


VIRTUAL = {
    "mis_X25": dict(base="mis_Ball_syn", bm="benign", post=_x_post(0.25)),
    "mis_X75": dict(base="mis_Ball_syn", bm="benign", post=_x_post(0.75)),
    "mis_W2": dict(base="mis_Ball_syn", bm="benign", post=_post_union, prep=_prep_union),
    "mis_W2d": dict(base="mis_Ball_syn", bm="benign", post=_post_double, prep=_prep_counts),
    "mis_W4": dict(base="mis_Ball_syn", bm="benign", post=_post_w4, prep=_prep_w4),
    "mis_Bclean": dict(base="mis_Ball_syn", bm="benign", post=_post_clean),
    "mis_Ball_pm": dict(base="mis_Ball", cfg=dict(pathomechanism_method="subtraction_grid")),
}
for _l in LAMBDAS:
    _t = f"{int(_l * 100)}"
    # P side: base arm with POOLED P/LP (and B/LB all + synonymous rows so the benign column exists), missense prior
    VIRTUAL[f"mis_lamP{_t}"] = dict(base="pool_gmis", bm="benign", post=_post_shrink(_l, "P"),
                                    prep=lambda us, rec, K, M, roles: _prep_shrink(us, rec, K, M, roles, p_arm="mis"))
    VIRTUAL[f"mis_lamB{_t}"] = dict(base="mis_Ball_syn", bm="benign", post=_post_shrink(_l, "B"),
                                    prep=lambda us, rec, K, M, roles: _prep_shrink(us, rec, K, M, roles, b_arm="mis"))
    VIRTUAL[f"syn_lamB{_t}"] = dict(base="syn_C", bm="benign", post=_post_shrink(_l, "B"),
                                    prep=lambda us, rec, K, M, roles: _prep_shrink(us, rec, K, M, roles,
                                                                                  b_arm="syn_Bsyn"))
    VIRTUAL[f"ptv_lamP{_t}"] = dict(base="pool", bm="benign", post=_post_shrink(_l, "P"),
                                    prep=lambda us, rec, K, M, roles: _prep_shrink(us, rec, K, M, roles,
                                                                                  p_arm="ptv_gall"))


def base_of(arm):
    return VIRTUAL[arm]["base"] if arm in VIRTUAL else arm
