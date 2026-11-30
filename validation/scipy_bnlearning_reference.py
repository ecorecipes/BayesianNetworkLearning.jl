#!/usr/bin/env python3
"""Independent numerical validation reference using Python numpy 2.0.2 / scipy 1.13.1.

Covers:
1. Exact EM on incomplete discrete BN (missing entries) & latent variable BN (MLE & MAP).
2. Linear-Gaussian BN induced joint MVN (mean, covariance) via (I - B)^-1 D (I - B)^-T.
3. Nonparametric Gaussian Copula BN (rank normal scores + latent Gaussian BN + correlation).
4. Imprecise Dirichlet Model (IDM) Credal BN intervals, extreme-point vertices, and exact
   strong-extension marginal/conditional probability bounds.
5. Fayyad & Irani (1993) supervised entropy-MDL discretisation.
"""

import itertools
import json
import math
import os
import platform
from datetime import datetime, timezone

import numpy as np
import scipy
from scipy import linalg, stats


def run_em_3node_chain(codes, r_dims, init_cpts, iss=0.0, max_iter=200, tol=1e-10):
    """Exact brute-force EM on 3-node chain A -> B -> C (codes in 0..r-1, -1 = missing)."""
    pA = init_cpts["A"].copy()
    pB = init_cpts["B"].copy()  # (rA, rB)
    pC = init_cpts["C"].copy()  # (rB, rC)
    rA, rB, rC = r_dims
    aA = iss / rA
    aB = iss / (rA * rB)
    aC = iss / (rB * rC)

    ll_hist = []
    obj_hist = []
    prev_obj = -np.inf
    n = codes.shape[0]

    for _ in range(max_iter):
        # Full joint P(A, B, C)
        joint = pA[:, None, None] * pB[:, :, None] * pC[None, :, :]
        cA = np.zeros(rA)
        cB = np.zeros((rA, rB))
        cC = np.zeros((rB, rC))
        ll = 0.0

        for i in range(n):
            a, b, c = codes[i]
            slA = slice(None) if a < 0 else slice(a, a + 1)
            slB = slice(None) if b < 0 else slice(b, b + 1)
            slC = slice(None) if c < 0 else slice(c, c + 1)
            sub = joint[slA, slB, slC]
            pe = float(np.sum(sub))
            ll += math.log(pe)
            post = np.zeros_like(joint)
            post[slA, slB, slC] = sub / pe
            cA += np.sum(post, axis=(1, 2))
            cB += np.sum(post, axis=2)
            cC += np.sum(post, axis=0)

        pen = 0.0
        if iss > 0.0:
            pen = float(
                np.sum(aA * np.log(pA))
                + np.sum(aB * np.log(pB))
                + np.sum(aC * np.log(pC))
            )
        obj = ll + pen
        ll_hist.append(ll)
        obj_hist.append(obj)
        if math.isfinite(prev_obj) and abs(obj - prev_obj) <= tol * (1.0 + abs(prev_obj)):
            break
        prev_obj = obj

        pA = (cA + aA) / np.sum(cA + aA)
        pB = (cB + aB) / np.sum(cB + aB, axis=1, keepdims=True)
        pC = (cC + aC) / np.sum(cC + aC, axis=1, keepdims=True)

    # Final log-likelihood at final parameters
    joint = pA[:, None, None] * pB[:, :, None] * pC[None, :, :]
    final_ll = 0.0
    for i in range(n):
        a, b, c = codes[i]
        slA = slice(None) if a < 0 else slice(a, a + 1)
        slB = slice(None) if b < 0 else slice(b, b + 1)
        slC = slice(None) if c < 0 else slice(c, c + 1)
        final_ll += math.log(float(np.sum(joint[slA, slB, slC])))

    return {
        "pA": pA.tolist(),
        "pB": pB.tolist(),
        "pC": pC.tolist(),
        "ll_history": ll_hist,
        "obj_history": obj_hist,
        "final_ll": final_ll,
    }


def fayyad_irani_mdl(x, y):
    """Exact Fayyad & Irani (1993) supervised entropy-MDL discretisation."""
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    ys = y[order]
    classes = sorted(set(ys.tolist()))
    n_cls = len(classes)
    cls_map = {c: i for i, c in enumerate(classes)}
    y_idx = np.array([cls_map[c] for c in ys], dtype=int)

    def entropy_bits(counts):
        tot = int(np.sum(counts))
        if tot == 0:
            return 0.0
        probs = counts[counts > 0] / tot
        return float(-np.sum(probs * np.log2(probs)))

    cuts = []

    def recurse(lo, hi):
        n = hi - lo
        if n < 2 or xs[lo] == xs[hi - 1]:
            return
        tot_counts = np.bincount(y_idx[lo:hi], minlength=n_cls)
        k_all = int(np.sum(tot_counts > 0))
        if k_all <= 1:
            return
        h_all = entropy_bits(tot_counts)
        best_gain = -np.inf
        best_pos = -1
        best_cut = None
        best_hl = best_hr = 0.0
        best_kl = best_kr = 0
        left = np.zeros(n_cls, dtype=int)
        right = tot_counts.copy()
        for i in range(lo, hi - 1):
            c = y_idx[i]
            left[c] += 1
            right[c] -= 1
            if xs[i] < xs[i + 1]:
                nl = i - lo + 1
                nr = hi - (i + 1)
                hl = entropy_bits(left)
                hr = entropy_bits(right)
                gain = h_all - (nl / n) * hl - (nr / n) * hr
                if gain > best_gain:
                    best_gain = gain
                    best_pos = i + 1
                    best_cut = 0.5 * (float(xs[i]) + float(xs[i + 1]))
                    best_hl, best_hr = hl, hr
                    best_kl = int(np.sum(left > 0))
                    best_kr = int(np.sum(right > 0))
        if best_pos < 0:
            return
        delta = math.log2(3**k_all - 2) - (
            k_all * h_all - best_kl * best_hl - best_kr * best_hr
        )
        thresh = (math.log2(n - 1) + delta) / n
        if best_gain > thresh:
            cuts.append(best_cut)
            recurse(lo, best_pos)
            recurse(best_pos, hi)

    recurse(0, len(xs))
    cuts.sort()
    return cuts


def idm_vertices(counts, s):
    """Exact IDM extreme points for a single probability vector with counts and s."""
    counts = np.asarray(counts, dtype=float)
    n_tot = float(np.sum(counts))
    r = len(counts)
    verts = []
    for m in range(r):
        v = counts.copy()
        v[m] += s
        verts.append((v / (n_tot + s)).tolist())
    return verts


def credal_bounds_3node(counts_A, counts_B, counts_C, s, ev_C=None):
    """Exact strong-extension marginal/conditional bounds for A -> B -> C (all binary)."""
    vA = idm_vertices(counts_A, s)
    vB0 = idm_vertices(counts_B[0], s)
    vB1 = idm_vertices(counts_B[1], s)
    vC0 = idm_vertices(counts_C[0], s)
    vC1 = idm_vertices(counts_C[1], s)

    lo_A = [np.inf, np.inf]
    hi_A = [-np.inf, -np.inf]
    lo_C = [np.inf, np.inf]
    hi_C = [-np.inf, -np.inf]

    for pA, pB0, pB1, pC0, pC1 in itertools.product(vA, vB0, vB1, vC0, vC1):
        P_A = np.array(pA)
        P_B = np.array([pB0, pB1])
        P_C = np.array([pC0, pC1])
        joint = P_A[:, None, None] * P_B[:, :, None] * P_C[None, :, :]
        mC = np.sum(joint, axis=(0, 1))
        for k in range(2):
            lo_C[k] = min(lo_C[k], float(mC[k]))
            hi_C[k] = max(hi_C[k], float(mC[k]))
        if ev_C is not None:
            sl = joint[:, :, ev_C]
            pe = float(np.sum(sl))
            if pe > 1e-15:
                postA = np.sum(sl, axis=1) / pe
                for k in range(2):
                    lo_A[k] = min(lo_A[k], float(postA[k]))
                    hi_A[k] = max(hi_A[k], float(postA[k]))

    return {
        "marginal_C_lower": lo_C,
        "marginal_C_upper": hi_C,
        "posterior_A_given_C_lower": lo_A,
        "posterior_A_given_C_upper": hi_A,
    }


def main():
    rng = np.random.default_rng(2026)

    # 1. Incomplete-data EM benchmark (A -> B -> C, N = 200, ~18% missing)
    true_pA = np.array([0.4, 0.6])
    true_pB = np.array([[0.8, 0.2], [0.25, 0.75]])
    true_pC = np.array([[0.85, 0.15], [0.1, 0.9]])
    N_em = 200
    A_s = rng.choice(2, size=N_em, p=true_pA)
    B_s = np.array([rng.choice(2, p=true_pB[a]) for a in A_s])
    C_s = np.array([rng.choice(2, p=true_pC[b]) for b in B_s])
    codes = np.column_stack([A_s, B_s, C_s]).astype(int)
    # Introduce deterministic missingness (~18% entries missing, at least 1 observed per row)
    mask = rng.random(codes.shape) < 0.18
    for i in range(N_em):
        if np.all(mask[i]):
            mask[i, 0] = False
    codes_miss = codes.copy()
    codes_miss[mask] = -1

    init_unif = {
        "A": np.array([0.5, 0.5]),
        "B": np.array([[0.5, 0.5], [0.5, 0.5]]),
        "C": np.array([[0.5, 0.5], [0.5, 0.5]]),
    }
    em_mle = run_em_3node_chain(codes_miss, (2, 2, 2), init_unif, iss=0.0)
    em_map = run_em_3node_chain(codes_miss, (2, 2, 2), init_unif, iss=2.0)

    # 2. Gaussian BN induced joint MVN
    beta0 = np.array([1.5, -0.8, 2.0, 0.5, 3.0])
    B_mat = np.array(
        [
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.7, 0.0, 0.0, 0.0, 0.0],
            [-0.4, 1.2, 0.0, 0.0, 0.0],
            [0.0, 0.6, 0.0, 0.0, 0.0],
            [0.3, 0.0, 0.8, -0.5, 0.0],
        ]
    )
    sds = np.array([1.2, 0.9, 0.7, 1.1, 0.6])
    ImB_inv = linalg.inv(np.eye(5) - B_mat)
    joint_mu = ImB_inv @ beta0
    joint_cov = ImB_inv @ np.diag(sds**2) @ ImB_inv.T

    # 3. Gaussian Copula BN benchmark (skewed ecological data, N = 250)
    N_cop = 250
    z_raw = rng.multivariate_normal(
        mean=[0.0, 0.0, 0.0],
        cov=[[1.0, 0.75, 0.45], [0.75, 1.0, 0.60], [0.45, 0.60, 1.0]],
        size=N_cop,
    )
    u_raw = stats.norm.cdf(z_raw)
    X_cop = np.column_stack(
        [
            stats.lognorm.ppf(u_raw[:, 0], s=0.8),
            stats.gamma.ppf(u_raw[:, 1], a=2.5, scale=1.5),
            stats.beta.ppf(u_raw[:, 2], a=2.0, b=5.0),
        ]
    )
    # Normal scores (van der Waerden: rank / (N + 1))
    Z_vdw = np.column_stack(
        [stats.norm.ppf(stats.rankdata(X_cop[:, j]) / (N_cop + 1.0)) for j in range(3)]
    )
    # Fit chain X1 -> X2 -> X3 on Z_vdw
    b0_1 = float(np.mean(Z_vdw[:, 0]))
    sd_1 = float(np.std(Z_vdw[:, 0], ddof=1))
    A2 = np.column_stack([np.ones(N_cop), Z_vdw[:, 0]])
    c2, _, _, _ = linalg.lstsq(A2, Z_vdw[:, 1])
    sd_2 = float(np.sqrt(np.sum((Z_vdw[:, 1] - A2 @ c2) ** 2) / (N_cop - 2)))
    A3 = np.column_stack([np.ones(N_cop), Z_vdw[:, 1]])
    c3, _, _, _ = linalg.lstsq(A3, Z_vdw[:, 2])
    sd_3 = float(np.sqrt(np.sum((Z_vdw[:, 2] - A3 @ c3) ** 2) / (N_cop - 2)))
    B_cop = np.array([[0.0, 0.0, 0.0], [c2[1], 0.0, 0.0], [0.0, c3[1], 0.0]])
    ImB_c = linalg.inv(np.eye(3) - B_cop)
    S_cop = ImB_c @ np.diag([sd_1**2, sd_2**2, sd_3**2]) @ ImB_c.T
    D_inv = np.diag(1.0 / np.sqrt(np.diag(S_cop)))
    R_cop = D_inv @ S_cop @ D_inv

    # 4. IDM Credal BN benchmark (small sample N = 20 on A -> B -> C)
    cA_small = [8, 12]
    cB_small = [[6, 2], [3, 9]]
    cC_small = [[7, 2], [2, 9]]
    # Materialise exact 20 rows matching those counts
    cred_rows = []
    # A=0, B=0: 6 rows; split into C=0 (5) and C=1 (1)
    # A=1, B=0: 3 rows; split into C=0 (2) and C=1 (1) -> total B=0: C=(7,2)
    # A=0, B=1: 2 rows; split into C=0 (0) and C=1 (2)
    # A=1, B=1: 9 rows; split into C=0 (2) and C=1 (7) -> total B=1: C=(2,9)
    cred_rows += [[0, 0, 0]] * 5 + [[0, 0, 1]] * 1
    cred_rows += [[1, 0, 0]] * 2 + [[1, 0, 1]] * 1
    cred_rows += [[0, 1, 1]] * 2
    cred_rows += [[1, 1, 0]] * 2 + [[1, 1, 1]] * 7
    assert len(cred_rows) == 20

    credal_s1 = credal_bounds_3node(cA_small, cB_small, cC_small, s=1.0, ev_C=1)
    credal_s2 = credal_bounds_3node(cA_small, cB_small, cC_small, s=2.0, ev_C=1)

    # 5. Fayyad & Irani (1993) supervised MDL benchmark
    x_mdl_2 = np.concatenate(
        [
            rng.normal(2.0, 0.3, 40),
            rng.normal(6.0, 0.3, 40),
        ]
    )
    y_mdl_2 = np.array([0] * 40 + [1] * 40)
    cuts_2 = fayyad_irani_mdl(x_mdl_2, y_mdl_2)

    x_mdl_3 = np.concatenate(
        [
            rng.normal(1.0, 0.25, 35),
            rng.normal(4.0, 0.25, 35),
            rng.normal(7.5, 0.25, 35),
        ]
    )
    y_mdl_3 = np.array([0] * 35 + [1] * 35 + [2] * 35)
    cuts_3 = fayyad_irani_mdl(x_mdl_3, y_mdl_3)

    payload = {
        "provenance": {
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "em_incomplete": {
            "codes_zero_based": codes_miss.tolist(),
            "mle": em_mle,
            "map_iss2": em_map,
        },
        "gaussian_joint": {
            "beta0": beta0.tolist(),
            "B": B_mat.tolist(),
            "sds": sds.tolist(),
            "mean": joint_mu.tolist(),
            "cov": joint_cov.tolist(),
        },
        "copula_bn": {
            "X": X_cop.tolist(),
            "Z_vdw": Z_vdw.tolist(),
            "chain_params": {
                "X1": {"intercept": b0_1, "sd": sd_1},
                "X2": {"intercept": float(c2[0]), "slope": float(c2[1]), "sd": sd_2},
                "X3": {"intercept": float(c3[0]), "slope": float(c3[1]), "sd": sd_3},
            },
            "copula_correlation": R_cop.tolist(),
        },
        "credal_idm": {
            "rows_zero_based": cred_rows,
            "s1": {
                "bounds": credal_s1,
                "vertices_A": idm_vertices(cA_small, 1.0),
                "vertices_B_given_A0": idm_vertices(cB_small[0], 1.0),
            },
            "s2": {
                "bounds": credal_s2,
                "vertices_A": idm_vertices(cA_small, 2.0),
                "vertices_B_given_A0": idm_vertices(cB_small[0], 2.0),
            },
        },
        "fayyad_irani_mdl": {
            "two_class": {
                "x": x_mdl_2.tolist(),
                "y": y_mdl_2.tolist(),
                "cuts": cuts_2,
            },
            "three_class": {
                "x": x_mdl_3.tolist(),
                "y": y_mdl_3.tolist(),
                "cuts": cuts_3,
            },
        },
    }

    out_dir = os.path.join("test", "fixtures", "validation")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "scipy_bnlearning_reference.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"Wrote Python scipy reference fixture to {out_path}")


if __name__ == "__main__":
    main()
