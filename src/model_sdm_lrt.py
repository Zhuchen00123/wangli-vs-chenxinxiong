"""Shared-Kappa Dirichlet-Multinomial (SDM) Plug-in Parametric Bootstrap LRT & Power Analysis.

Implements the negative-control-calibrated global mixture test (McLachlan 1987):
  - Exact box-constrained MLE (reg=0.0, shared kappa in [0.15, 25.0]) via analytic
    digamma gradients and IDENTICAL fitting protocol (same restarts + nested warm-start
    from H0 into H1) for observed data and every bootstrap replicate.
  - Undistorted Dirichlet simulation preserving exact (mu, kappa).
  - Full optimizer convergence, boundary-hit, negative-LRT, and Monte Carlo CI logging.
  - Multi-core ProcessPoolExecutor parallelization across bootstrap replicates & power sims
    (deterministic per-replicate seeds so output is 100% reproducible regardless of worker order).
  - Unified 5-fold cross-validation for SDM across all 9 benchmarks.
  - Finite-sample power analysis on observed Shen/Xian (-m and -p) family sizes.
  - Targeted Div-4 exclusion tests (descriptive edge concentration + family-level
    co-occurrence + family-size-controlled permutation test + data-filtering sensitivity).
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import beta as beta_dist, fisher_exact

from .config import OUTPUT_DIR
from .data_loader import build_families, load_guangyun, load_shuowen_xiesheng
from .datasets import build_standard_benchmarks, build_track_b_benchmarks
from .model_a import evaluate_k_grid, fit_sdm_array, sdm_val_and_grad

# Backward-compatible aliases for unit tests
_sdm_val_grad = sdm_val_and_grad
fit_sdm = fit_sdm_array


def _clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> Tuple[float, float]:
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return round(lo, 4), round(hi, 4)


def _simulate_sdm_corpus(
    rng: np.random.Generator,
    n_s: np.ndarray,
    pi: np.ndarray,
    kappa: float,
    mu: np.ndarray,
) -> np.ndarray:
    """Simulate synthetic family count matrix Xb from SDM(pi, kappa, mu) without distorting mu or kappa."""
    S = len(n_s)
    K, R = mu.shape
    z = rng.choice(K, size=S, p=pi / pi.sum())
    Xb = np.zeros((S, R), dtype=float)
    mu_safe = np.maximum(mu, 1e-9)
    mu_safe /= mu_safe.sum(axis=1, keepdims=True)
    for s in range(S):
        alpha = kappa * mu_safe[z[s]]
        g = rng.gamma(shape=alpha, scale=1.0)
        tot = float(g.sum())
        th = mu_safe[z[s]] if (tot <= 0.0 or not np.isfinite(tot)) else (g / tot)
        Xb[s] = rng.multinomial(int(n_s[s]), th)
    return Xb


def _boot_worker(args: tuple) -> Tuple[float, bool, bool, bool, bool]:
    """Deterministic single-replicate worker for ProcessPoolExecutor."""
    n_s, pi0, kappa0, mu0, k0, n_restarts, kappa_bounds, seed_sim, seed_fit0, seed_fit1 = args
    rng = np.random.default_rng(seed_sim)
    Xb = _simulate_sdm_corpus(rng, n_s, pi0, kappa0, mu0)
    b0 = fit_sdm_array(Xb, k0, n_restarts=n_restarts, kappa_bounds=kappa_bounds, reg=0.0, seed=seed_fit0)
    b1 = fit_sdm_array(
        Xb, k0 + 1, n_restarts=n_restarts, kappa_bounds=kappa_bounds, reg=0.0,
        seed=seed_fit1, warm_from_prev=b0,
    )
    raw_b = 2.0 * (b1["ll"] - b0["ll"])
    hit_b = bool(b0["kappa_at_lower"] or b0["kappa_at_upper"] or b1["kappa_at_lower"] or b1["kappa_at_upper"])
    return float(raw_b), bool(b0["best_success"]), bool(b1["best_success"]), hit_b, bool(raw_b < -1e-4)


def parametric_bootstrap_lrt(
    X: np.ndarray,
    k0: int,
    B: int = 200,
    n_restarts: int = 8,
    kappa_bounds: Tuple[float, float] = (0.15, 25.0),
    seed: int = 2026,
    warm_f0: Optional[dict] = None,
    pool: Optional[ProcessPoolExecutor] = None,
) -> Tuple[dict, dict]:
    """Plug-in Parametric Bootstrap LRT (McLachlan 1987) with IDENTICAL observed & bootstrap fitting.

    Returns `(report_dict, f1_fit)` so sequential tests (k0=1->2, 2->3, 3->4) can chain
    nested warm-starts cleanly without local-optimum regressions.
    """
    X = np.asarray(X, dtype=float)
    f0 = (
        warm_f0
        if (warm_f0 is not None and warm_f0["K"] == k0)
        else fit_sdm_array(X, k0, n_restarts=n_restarts, kappa_bounds=kappa_bounds, reg=0.0, seed=seed)
    )
    f1 = fit_sdm_array(
        X, k0 + 1, n_restarts=n_restarts, kappa_bounds=kappa_bounds, reg=0.0,
        seed=seed + 1, warm_from_prev=f0,
    )
    raw_obs_lrt = 2.0 * (f1["ll"] - f0["ll"])
    obs_lrt = max(0.0, raw_obs_lrt)

    n_s = X.sum(axis=1).astype(int)
    tasks = [
        (n_s, f0["pi"], f0["kappa"], f0["mu"], k0, n_restarts, kappa_bounds,
         seed + 50000 + b, seed + 10000 + b, seed + 20000 + b)
        for b in range(B)
    ]

    if pool is not None:
        res_list = list(pool.map(_boot_worker, tasks))
    else:
        res_list = [_boot_worker(t) for t in tasks]

    null_lrts = np.array([max(0.0, r[0]) for r in res_list], dtype=float)
    boot_conv_0 = sum(1 for r in res_list if r[1])
    boot_conv_1 = sum(1 for r in res_list if r[2])
    boot_bound_hits = sum(1 for r in res_list if r[3])
    raw_neg_count = sum(1 for r in res_list if r[4])

    exceedances = int(np.sum(null_lrts >= obs_lrt))
    pval = float((1 + exceedances) / (B + 1))
    mc_ci = _clopper_pearson_ci(exceedances, B)
    report = {
        "k0": k0,
        "k1": k0 + 1,
        "ll0": round(f0["ll"], 3),
        "ll1": round(f1["ll"], 3),
        "bic_s0": round(f0["bic_series"], 2),
        "bic_s1": round(f1["bic_series"], 2),
        "kappa0": round(f0["kappa"], 3),
        "kappa1": round(f1["kappa"], 3),
        "raw_obs_lrt": round(raw_obs_lrt, 4),
        "obs_lrt": round(obs_lrt, 3),
        "null_median": round(float(np.median(null_lrts)), 3),
        "null_q95": round(float(np.quantile(null_lrts, 0.95)), 3),
        "null_q99": round(float(np.quantile(null_lrts, 0.99)), 3),
        "exceedances": exceedances,
        "B": B,
        "p_value": round(pval, 4),
        "mc_p_ci95": list(mc_ci),
        "diagnostics": {
            "n_restarts": n_restarts,
            "seed": seed,
            "obs_best_success_0": f0["best_success"],
            "obs_best_success_1": f1["best_success"],
            "obs_kappa_boundary_0": f0["kappa_at_lower"] or f0["kappa_at_upper"],
            "obs_kappa_boundary_1": f1["kappa_at_lower"] or f1["kappa_at_upper"],
            "boot_conv_rate_0": round(boot_conv_0 / B, 4),
            "boot_conv_rate_1": round(boot_conv_1 / B, 4),
            "boot_raw_negative_lrt_count": raw_neg_count,
            "boot_kappa_boundary_hits": boot_bound_hits,
        },
    }
    return report, f1


def _power_worker(args: tuple) -> float:
    n_s, pi_vec, kappa, mu_mat, n_restarts, seed_sim, seed_fit2, seed_fit3 = args
    rng = np.random.default_rng(seed_sim)
    Xs = _simulate_sdm_corpus(rng, n_s, pi_vec, kappa, mu_mat)
    s2 = fit_sdm_array(Xs, 2, n_restarts=n_restarts, reg=0.0, seed=seed_fit2)
    s3 = fit_sdm_array(Xs, 3, n_restarts=n_restarts, reg=0.0, seed=seed_fit3, warm_from_prev=s2)
    return float(max(0.0, 2.0 * (s3["ll"] - s2["ll"])))


def run_power_analysis_k2_to_k3(
    ds,
    q95_threshold: float,
    n_sims: int = 100,
    n_restarts: int = 8,
    seed: int = 9001,
    pool: Optional[ProcessPoolExecutor] = None,
) -> dict:
    """Finite-sample power simulation for detecting a 3rd cluster (K=2 -> K=3) on exact observed n_s."""
    X = ds.counts_sr.astype(float)
    S, R = X.shape
    n_s = X.sum(axis=1).astype(int)
    f2 = fit_sdm_array(X, 2, n_restarts=n_restarts, reg=0.0, seed=seed)
    kappa = f2["kappa"]
    c0 = int(np.argmax(f2["mu"][:, 0]))
    mu_qin = f2["mu"][c0].copy()
    pi_qin = float(f2["pi"][c0])

    idx_tian = [3, 4, 5, 1]
    idx_tan = [2, 6, 7, 8]

    scenarios = [
        ("realistic_small_strong", 0.15, 0.90),
        ("moderate_share_strong", 0.25, 0.90),
        ("balanced_third_strong", 0.33, 0.95),
    ]
    out = {"S": S, "R": R, "fitted_kappa_k2": round(kappa, 3), "q95_crit": round(q95_threshold, 3), "scenarios": []}
    for sc_i, (label, pi3, sep) in enumerate(scenarios):
        pi_vec = np.array([pi_qin, max(0.05, 1.0 - pi_qin - pi3), pi3])
        pi_vec /= pi_vec.sum()
        mu_tan = np.full(R, (1.0 - sep) / (R - len(idx_tan)))
        for j in idx_tan:
            mu_tan[j] = sep / len(idx_tan)
        mu_tian = np.full(R, (1.0 - sep) / (R - len(idx_tian)))
        for j in idx_tian:
            mu_tian[j] = sep / len(idx_tian)
        mu_mat = np.vstack([mu_qin, mu_tan, mu_tian])
        mu_mat /= mu_mat.sum(axis=1, keepdims=True)

        tasks = [
            (n_s, pi_vec, kappa, mu_mat, n_restarts,
             seed + 1000 * sc_i + i, seed + 5000 + 1000 * sc_i + i, seed + 9000 + 1000 * sc_i + i)
            for i in range(n_sims)
        ]
        sim_lrts = list(pool.map(_power_worker, tasks)) if pool is not None else [_power_worker(t) for t in tasks]
        hits = sum(1 for v in sim_lrts if v >= q95_threshold)
        out["scenarios"].append({
            "scenario": label,
            "expected_fams_cluster3": round(pi3 * S, 1),
            "pi3": pi3,
            "separation": sep,
            "n_sims": n_sims,
            "power_at_alpha05": round(hits / n_sims, 3),
            "power_ci95": list(_clopper_pearson_ci(hits, n_sims)),
            "median_lrt": round(float(np.median(sim_lrts)), 2),
        })
    return out


def targeted_within_coda_exclusion_tests(gy, edges, n_perm: int = 10000, seed: int = 42) -> dict:
    """Audit Div-4 (添/帖) contact concentration, Xian-she family co-occurrence, and size-controlled permutation."""
    allowed = {"direct", "yisheng", "text_direct", "text_yisheng"}
    mp_nodes = {ch for ch, rds in gy.items() if any(r.she in {"深", "咸"} for r in rds)}
    mp_comps, mp_n2r, mp_filt = build_families(edges, allowed, restrict_nodes=mp_nodes)

    def test_pair(rimes_all, qin_rime, div4, grp_a, grp_b):
        mono = {}
        for ch, rds in gy.items():
            in_t = [r for r in rds if r.base_rime in rimes_all]
            if in_t and len({r.base_rime for r in in_t}) == 1:
                mono[ch] = in_t[0].base_rime

        e_a, e_b, e_tot = 0, 0, 0
        e_a_by_fam = Counter()
        e_b_by_fam = Counter()
        for e in mp_filt:
            rc, rp = mono.get(e.child), mono.get(e.parent)
            if not rc or not rp:
                continue
            if rc == div4 or rp == div4:
                e_tot += 1
                root = mp_n2r.get(e.child, e.child)
                other = rp if rc == div4 else rc
                if other in grp_a:
                    e_a += 1
                    e_a_by_fam[root] += 1
                if other in grp_b:
                    e_b += 1
                    e_b_by_fam[root] += 1

        root_to_rep = {}
        for root, mems in mp_comps.items():
            mset = set(mems)
            pdeg = Counter(e.parent for e in mp_filt if e.child in mset and e.parent in mset)
            root_to_rep[root] = pdeg.most_common(1)[0][0] if pdeg else root

        fams_ge2 = []
        for root, mems in mp_comps.items():
            ms = [m for m in mems if m in mono]
            if len(ms) >= 2:
                rc = Counter(mono[m] for m in ms)
                fams_ge2.append((root, root_to_rep[root], ms, rc))

        def fam_2x2(flist):
            a11 = sum(1 for _, _, _, rc in flist if div4 in rc and any(r in rc for r in grp_b))
            a10 = sum(1 for _, _, _, rc in flist if div4 in rc and not any(r in rc for r in grp_b))
            a01 = sum(1 for _, _, _, rc in flist if div4 not in rc and any(r in rc for r in grp_b))
            a00 = sum(1 for _, _, _, rc in flist if div4 not in rc and not any(r in rc for r in grp_b))
            _, p = fisher_exact([[a11, a10], [a01, a00]], alternative="less")
            return [[a11, a10], [a01, a00]], round(float(p), 5)

        tab_all, p_fam_all = fam_2x2(fams_ge2)
        fams_xian = [f for f in fams_ge2 if f[3].get(qin_rime, 0) / len(f[2]) < 0.5]
        tab_xian, p_fam_xian = fam_2x2(fams_xian)

        rng = np.random.default_rng(seed)
        sizes_x = [len(ms) for _, _, ms, _ in fams_xian]
        pool_arr = np.array([mono[m] for _, _, ms, _ in fams_xian for m in ms])
        is_d4 = (pool_arr == div4)
        is_gb = np.isin(pool_arr, list(grp_b))
        obs_co = tab_xian[0][0]
        splits = list(np.cumsum(sizes_x)[:-1]) + [len(pool_arr)]
        le_cnt = 0
        for _ in range(n_perm):
            perm = rng.permutation(len(pool_arr))
            d4_p = is_d4[perm]
            gb_p = is_gb[perm]
            co = 0
            start = 0
            for end in splits:
                if d4_p[start:end].any() and gb_p[start:end].any():
                    co += 1
                start = end
            if co <= obs_co:
                le_cnt += 1
        p_perm_size_ctrl = round(float((1 + le_cnt) / (n_perm + 1)), 5)

        _, p_edge_ab = fisher_exact(
            [[e_a, e_b], [sum(1 for r in mono.values() if r in grp_a), sum(1 for r in mono.values() if r in grp_b)]],
            alternative="greater",
        )
        return {
            "div4": div4,
            "grp_a": sorted(grp_a),
            "grp_b": sorted(grp_b),
            "div4_total_edges": e_tot,
            "edge_to_a": e_a,
            "edge_to_b": e_b,
            "edge_to_a_by_family": {root_to_rep[r]: c for r, c in e_a_by_fam.most_common()},
            "edge_to_b_by_family": {root_to_rep[r]: c for r, c in e_b_by_fam.most_common()},
            "p_edge_a_vs_b_fisher": round(float(p_edge_ab), 6),
            "families_ge2_total": len(fams_ge2),
            "families_with_div4": tab_all[0][0] + tab_all[0][1],
            "fam_2x2_all_div4_vs_grpb": tab_all,
            "p_fam_all_fisher": p_fam_all,
            "xian_families_total": len(fams_xian),
            "fam_2x2_xian_div4_vs_grpb": tab_xian,
            "p_fam_xian_fisher": p_fam_xian,
            "p_perm_xian_token_size_controlled": p_perm_size_ctrl,
            "n_perm": n_perm,
        }

    return {
        "tian_m": test_pair({"侵", "覃", "談", "鹽", "添", "咸", "銜", "嚴", "凡"}, "侵", "添", {"覃", "咸"}, {"談", "銜"}),
        "tie_p": test_pair({"緝", "合", "盍", "葉", "帖", "洽", "狎", "業", "乏"}, "緝", "帖", {"洽"}, {"盍", "狎"}),
    }


def main() -> None:
    t0 = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    gy = load_guangyun()
    edges, _ = load_shuowen_xiesheng(exclude_xinfu=True)
    benchmarks = build_standard_benchmarks(gy, edges)

    plan = [
        ("NEG_陽部(唐陽)", [1]),
        ("NEG_蒸部(登蒸)", [1]),
        ("NEG_纯魚部(共识)", [1]),
        ("NEG_纯東部(共识)", [1]),
        ("NEG_纯耕部(共识)", [1]),
        ("NEG_纯元部(共识)", [1]),
        ("POS_脂微(止蟹核心)", [1, 2]),
        ("CORE_深咸阳声(-m)", [1, 2, 3]),
        ("CORE_深咸入声(-p)", [1, 2, 3]),
    ]

    n_workers = min(12, max(1, (os.cpu_count() or 4) - 2))
    print(f"Using ProcessPoolExecutor with {n_workers} workers.", flush=True)

    lrt_results = {}
    sdm_cv_results = {}
    sensitivity = {}
    power = {}

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for name, k0s in plan:
            ds = benchmarks[name]
            X = ds.counts_sr.astype(float)
            print(f"=== SDM LRT + CV: {name} (S={ds.n_series}, N={ds.n_tokens}, R={ds.n_rimes}) ===", flush=True)
            rows = []
            prev_fit = None
            for k0 in k0s:
                r, f1 = parametric_bootstrap_lrt(X, k0, B=200, n_restarts=8, seed=2026, warm_f0=prev_fit, pool=pool)
                prev_fit = f1
                rows.append(r)
                print(
                    f"  H0: K={k0}->{k0+1}: 2dLL={r['obs_lrt']:6.2f}  q95={r['null_q95']:5.2f}  "
                    f"p={r['p_value']:.4f} {r['mc_p_ci95']}  BIC_S: {r['bic_s0']:.1f}->{r['bic_s1']:.1f}  "
                    f"kap: {r['kappa0']}->{r['kappa1']}  neg={r['diagnostics']['boot_raw_negative_lrt_count']}",
                    flush=True,
                )
            lrt_results[name] = {"S": ds.n_series, "N": ds.n_tokens, "R": ds.n_rimes, "tests": rows}

            k_grid = [1, 2, 3] if name.startswith("NEG_") else [1, 2, 3, 4]
            cv_rows = evaluate_k_grid(ds, model_kind="sdm", k_values=k_grid, n_folds=5, seed=42, n_restarts=8)
            sdm_cv_results[name] = [
                {
                    "K": c["K"],
                    "train_ll": c["train_ll"],
                    "cv_ll": c["cv_ll"],
                    "bic_series": c["bic_series"],
                    "bic_tokens": c["bic_tokens"],
                    "kappa": c["fit"].extra["kappa"][0],
                }
                for c in cv_rows
            ]

        print("\n=== Running Track B Data-Filtering Sensitivity (SDM Bootstrap LRT, B=200) ===", flush=True)
        for s_label, kwargs in [
            ("strict_single_coda", {"strict_target_coda_nodes": True}),
            ("unique_coarse_place", {"require_unique_place": True}),
            ("globally_monophonic", {"require_global_mono": True}),
        ]:
            tb = build_track_b_benchmarks(gy, edges, **kwargs)
            sensitivity[s_label] = {}
            for cname in ["CORE_深咸阳声(-m)", "CORE_深咸入声(-p)"]:
                ds_s = tb[cname]
                t12, f2 = parametric_bootstrap_lrt(ds_s.counts_sr, 1, B=200, n_restarts=8, seed=2026, pool=pool)
                t23, _ = parametric_bootstrap_lrt(ds_s.counts_sr, 2, B=200, n_restarts=8, seed=2026, warm_f0=f2, pool=pool)
                sensitivity[s_label][cname] = {"S": ds_s.n_series, "N": ds_s.n_tokens, "k1_to_2": t12, "k2_to_3": t23}
                print(
                    f"  [{s_label}] {cname} (S={ds_s.n_series}, N={ds_s.n_tokens}): "
                    f"p(1->2)={t12['p_value']:.4f}, p(2->3)={t23['p_value']:.4f}",
                    flush=True,
                )

        print("\n=== Running Finite-Sample Power Analysis (K=2 -> K=3, n_sims=100) ===", flush=True)
        for cname in ["CORE_深咸阳声(-m)", "CORE_深咸入声(-p)"]:
            q95_23 = lrt_results[cname]["tests"][1]["null_q95"]
            power[cname] = run_power_analysis_k2_to_k3(benchmarks[cname], q95_23, n_sims=100, n_restarts=8, seed=9001, pool=pool)
            print(f"  Power {cname}:", power[cname]["scenarios"], flush=True)

    targeted = targeted_within_coda_exclusion_tests(gy, edges, n_perm=10000, seed=42)

    elapsed = round(time.time() - t0, 1)
    out = {
        "bootstrap_lrt": lrt_results,
        "sdm_5fold_cv": sdm_cv_results,
        "sensitivity": sensitivity,
        "power_analysis_k2_to_k3": power,
        "targeted_exclusion": targeted,
        "elapsed_sec": elapsed,
        "n_workers": n_workers,
    }
    (OUTPUT_DIR / "sdm_bootstrap_lrt.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# Shared-$\\kappa$ Dirichlet-Multinomial 参数化自助似然比检验、5折CV与功效分析 ($B=200$)",
        "",
        f"总运行耗时：`{elapsed}s`（{n_workers} 核并行；观察数据与全部自助模拟使用完全一致的盒约束无惩罚 MLE 拟合规则：`n_restarts=8` + 嵌套热启动）。",
        "",
        "## 1. 全局混合模型自助似然比检验（Plug-in Parametric Bootstrap LRT）",
        "",
        "| 数据集 | $S/N/R$ | $H_0\\to H_1$ | $2\\Delta\\text{LL}$ | $q_{50}$ | $q_{95}$ | 超越次数 | **Boot. $p$ (95% MC CI)** | `BIC_S` | $\\hat{\\kappa}$ | 负LRT |",
        "|---|---|---|---:|---:|---:|---:|---|---|---|---:|",
    ]
    for name, block in lrt_results.items():
        for r in block["tests"]:
            md.append(
                f"| `{name}` | {block['S']}/{block['N']}/{block['R']} | $K={r['k0']}\\to{r['k1']}$ | "
                f"**{r['obs_lrt']:.2f}** | {r['null_median']:.2f} | {r['null_q95']:.2f} | "
                f"{r['exceedances']}/{r['B']} | **{r['p_value']:.4f}** {r['mc_p_ci95']} | "
                f"{r['bic_s0']:.1f}$\\to${r['bic_s1']:.1f} | {r['kappa0']}$\\to${r['kappa1']} | "
                f"{r['diagnostics']['boot_raw_negative_lrt_count']} |"
            )

    md += ["", "## 2. SDM 5折交叉验证（系列级留出 `CV_LL`）", ""]
    for name, rows in sdm_cv_results.items():
        s = ", ".join(f"K={r['K']}: {r['cv_ll']:.2f}" for r in rows)
        best_k = max(rows, key=lambda r: r["cv_ll"])["K"]
        md.append(f"- `{name}` -> 最优 $K_{{\\text{{CV}}}}={best_k}$ ({s})")

    md += ["", "## 3. 过滤口径敏感性复核（严格单韵尾图 / 唯一粗部位 / 全广韵单读）", ""]
    for slabel, block in sensitivity.items():
        for cname, info in block.items():
            md.append(
                f"- `{slabel}` | `{cname}` ($S={info['S']}, N={info['N']}$): "
                f"$K=1\\to 2$ $p={info['k1_to_2']['p_value']:.4f}$, "
                f"$K=2\\to 3$ $p={info['k2_to_3']['p_value']:.4f}$"
            )

    md += ["", "## 4. 有限样本统计功效模拟（$K=2\\to 3$，固定实测家族规模分布，$n=100$）", ""]
    for cname, pinfo in power.items():
        md.append(f"### `{cname}` ($S={pinfo['S']}, \\hat\\kappa={pinfo['fitted_kappa_k2']}, q_{{95}}={pinfo['q95_crit']}$)")
        for sc in pinfo["scenarios"]:
            md.append(
                f"- `{sc['scenario']}`（第3簇期望家族数 $\\approx {sc['expected_fams_cluster3']}$，分离度 {sc['separation']:.0%}）："
                f"功效 = **{sc['power_at_alpha05']*100:.1f}%** (95% CI {sc['power_ci95']}), 中位 LRT = {sc['median_lrt']}"
            )

    md += ["", "## 5. 定向四等排斥审计（边集中度 + 家族共现；严格整家族置换见 `confirmatory_scholars.md`）", ""]
    for key, t in targeted.items():
        md.append(
            f"- **`{t['div4']}` vs `{t['grp_a']}` / `{t['grp_b']}`**："
            f"直接边 `{t['edge_to_a']}`（按家族：`{t['edge_to_a_by_family']}`）vs `{t['edge_to_b']}`；"
            f"全家族 2×2=`{t['fam_2x2_all_div4_vs_grpb']}` ($p={t['p_fam_all_fisher']}$)；"
            f"咸摄非侵緝家族 2×2=`{t['fam_2x2_xian_div4_vs_grpb']}` ($p={t['p_fam_xian_fisher']}$)；"
            f"字级随机分配参考置换（不保族内过离散，$n={t['n_perm']}$）$p={t['p_perm_xian_token_size_controlled']}$"
        )
    (OUTPUT_DIR / "sdm_bootstrap_lrt.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\nDone in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
