"""Model B: Conditional Shijing Stanza Block Evaluation & Evidence-Weight Sensitivity Analysis.

Evaluates fixed candidate phonetic-family partitions Z = {z_s in 1..K} on Shijing stanza
rhyme co-occurrences via a properly normalized degree-corrected block likelihood over the
observed Shijing vocabulary V:
    P(w | c_t = k) = (1 - eps) * f_w / M_k        if z_w == k  (in-group rhyme)
                   = eps * f_w / (1 - M_k)        if z_w != k  (cross-group heyun penalty)
where sum_{w in V} P(w | c_t = k) == 1.0 identically for every k and every K >= 1, and
eps is constrained strictly to (1e-4, min_k(1 - M_k) - 1e-4) so in-group words ALWAYS
receive strictly higher probability than out-of-group words.

Crucial methodological transparency:
  - Partitions Z_K generated from Shuowen (Model A with AGHQ or SDM) are FROZEN before
    evaluating Shijing; thus lambda-curves are a weighted scoring sensitivity analysis
    combining two evidence scores on fixed Shuowen-induced candidate partitions (NOT a
    jointly re-optimized generative partition model).
  - For direct hypothesis adjudication, we ALSO evaluate explicit philologically
    documented scholar partitions (Wang Li K=2 vs. Chen Xinxiong K=3) in
    `src/confirmatory_scholars.py`.
  - Reports:
      1. Exact analytic linear intersection lambda* (no grid-midpoint rounding),
      2. Stanza-deduplicated unique-type sensitivity (removing repeated identical chars),
      3. Poem-level cluster bootstrap 95% CIs (B=1000 resampling whole Odes),
      4. Three Baxter-List Shijing annotation variants (noting explicitly that all three
         descend from the Baxter-List tradition and that -p strict/raw share identical multisets).
"""

from __future__ import annotations

import json
from collections import Counter
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from .config import OUTPUT_DIR
from .data_loader import (
    GuangyunReading,
    XieshengEdge,
    build_families,
    load_guangyun,
    load_shuowen_xiesheng,
)
from .datasets import build_track_b_benchmarks
from .model_a import FamilyDataset, FitResult, PLACE_TO_IDX, fit_model_a, fit_sdm_mixture
from .shijing_loader import load_shijing_rhyme_sets


def _build_shijing_stanzas_for_dataset(
    ds: FamilyDataset,
    gy: Dict[str, List[GuangyunReading]],
    edges: Sequence[XieshengEdge],
    same_she_set: Set[str],
    shijing_mode: str,
    dedup_within_stanza: bool = False,
) -> Tuple[List[Tuple[str, List[str]]], Dict[str, int], Dict[str, GuangyunReading]]:
    """Extract Shijing rhyme sets inside ds.rimes and map chars -> ds family index (-1 if singleton)."""
    allowed = {"direct", "yisheng", "text_direct", "text_yisheng"}
    restrict_nodes = {ch for ch, rds in gy.items() if any(r.she in same_she_set for r in rds)}
    _, n2r, _ = build_families(edges, allowed, restrict_nodes=restrict_nodes)

    root_to_fam_idx = {fid: i for i, fid in enumerate(ds.family_ids)}
    target_set = set(ds.rimes)

    mono: Dict[str, GuangyunReading] = {}
    for ch, rds in gy.items():
        in_t = [r for r in rds if r.base_rime in target_set]
        if in_t and len({r.base_rime for r in in_t}) == 1:
            mono[ch] = in_t[0]

    char_to_fam: Dict[str, int] = {}
    for ch in mono:
        root = n2r.get(ch)
        if root is not None and root in root_to_fam_idx:
            char_to_fam[ch] = root_to_fam_idx[root]
        else:
            char_to_fam[ch] = -1

    raw_sets = load_shijing_rhyme_sets(shijing_mode)
    stanzas: List[Tuple[str, List[str]]] = []
    for gid, chars in raw_sets:
        valid = [c for c in chars if c in mono]
        if dedup_within_stanza:
            # Preserve order while removing exact duplicate character tokens in the same stanza
            seen: Set[str] = set()
            valid = [c for c in valid if not (c in seen or seen.add(c))]
        if len(valid) >= 2:
            stanzas.append((gid, valid))
    return stanzas, char_to_fam, mono


def _assign_shijing_chars_from_fit(
    fit: FitResult,
    ds: FamilyDataset,
    stanzas: List[Tuple[str, List[str]]],
    char_to_fam: Dict[str, int],
    mono: Dict[str, GuangyunReading],
) -> Dict[str, int]:
    """Map every Shijing rhyme char to cluster k in 0..K-1 using fit (place-conditioned for Model A)."""
    fam_assign = np.argmax(fit.responsibilities, axis=1)
    rime_to_idx = {r: i for i, r in enumerate(ds.rimes)}
    probs_kpr = fit.extra.get("cluster_probs_by_place")
    probs_kpr_arr = np.asarray(probs_kpr, dtype=float) if probs_kpr is not None else None

    char_cluster: Dict[str, int] = {}
    for _, chars in stanzas:
        for ch in chars:
            if ch in char_cluster:
                continue
            fidx = char_to_fam.get(ch, -1)
            if fidx >= 0:
                char_cluster[ch] = int(fam_assign[fidx])
            else:
                rd = mono[ch]
                r_idx = rime_to_idx[rd.base_rime]
                if probs_kpr_arr is not None:
                    # Condition singleton MAP assignment on BOTH known initial place p_w and base rime r_w
                    p_idx = PLACE_TO_IDX[rd.coarse_place]
                    emiss = np.clip(probs_kpr_arr[:, p_idx, r_idx], 1e-12, 1.0)
                else:
                    emiss = np.clip(fit.cluster_probs[:, r_idx], 1e-12, 1.0)
                scores = np.log(np.clip(fit.pi, 1e-12, 1.0)) + np.log(emiss)
                char_cluster[ch] = int(np.argmax(scores))
    return char_cluster


def shijing_emission_matrix(
    freq: Dict[str, float],
    char_cluster: Dict[str, int],
    active: List[int],
    eps: float,
) -> np.ndarray:
    """Explicitly compute P(w | c_t = k) over all words w in V for verification and unit testing."""
    vocab = sorted(freq.keys())
    K_act = len(active)
    mat = np.zeros((K_act, len(vocab)), dtype=float)
    if K_act <= 1:
        for j, w in enumerate(vocab):
            mat[0, j] = freq[w]
        return mat
    mass = np.array([sum(f for w, f in freq.items() if char_cluster[w] == k) for k in active], dtype=float)
    for ki, k in enumerate(active):
        mk = mass[ki]
        for j, w in enumerate(vocab):
            if char_cluster[w] == k:
                mat[ki, j] = (1.0 - eps) * freq[w] / mk
            else:
                mat[ki, j] = eps * freq[w] / (1.0 - mk)
    return mat


def shijing_block_loglik(
    stanzas: List[Tuple[str, List[str]]],
    char_cluster: Dict[str, int],
    K: int,
) -> dict:
    """Degree-corrected stanza block model log-likelihood on observed Shijing tokens.

    For K=1: P(w | c_t=0) = f_w (empirical token share over observed Shijing vocab V).
    For K>=2: optimizes eps in (1e-4, min_k(1 - M_k) - 1e-4) via grid + bounded polish
              and stanza mixing weights rho via EM to full convergence (tol 1e-10).
    """
    tok_counts = Counter(ch for _, chars in stanzas for ch in chars)
    total_tokens = sum(tok_counts.values())
    n_stanzas = len(stanzas)
    if total_tokens == 0 or n_stanzas == 0:
        return {"ll": 0.0, "n_stanzas": 0, "n_tokens": 0, "eps": 0.0, "n_params": 0, "bic": 0.0, "stanza_lls": []}

    freq = {ch: cnt / total_tokens for ch, cnt in tok_counts.items()}
    stanza_base_ll = np.array([sum(np.log(freq[ch]) for ch in chars) for _, chars in stanzas], dtype=float)
    base_logf_sum = float(stanza_base_ll.sum())

    if K == 1:
        return {
            "ll": base_logf_sum,
            "ll_gain_over_k1": 0.0,
            "n_stanzas": n_stanzas,
            "n_tokens": total_tokens,
            "eps": 0.0,
            "n_params": 0,
            "bic": float(-2.0 * base_logf_sum),
            "stanza_purity": 1.0,
            "impure_stanza_count": 0,
            "impure_stanzas": [],
            "active_clusters_in_shijing": 1,
            "stanza_lls": stanza_base_ll.tolist(),
        }

    mass = np.zeros(K, dtype=float)
    for ch, f_w in freq.items():
        mass[char_cluster[ch]] += f_w

    active = [k for k in range(K) if mass[k] > 0.0]
    if len(active) <= 1:
        # Zero partition on Shijing tokens: 0 effective Shijing parameters (same likelihood as K=1)
        return {
            "ll": base_logf_sum,
            "ll_gain_over_k1": 0.0,
            "n_stanzas": n_stanzas,
            "n_tokens": total_tokens,
            "eps": 0.0,
            "n_params": 0,
            "nominal_k": K,
            "bic": float(-2.0 * base_logf_sum),
            "stanza_purity": 1.0,
            "impure_stanza_count": 0,
            "impure_stanzas": [],
            "active_clusters_in_shijing": len(active),
            "stanza_lls": stanza_base_ll.tolist(),
        }

    k_map = {old_k: new_k for new_k, old_k in enumerate(active)}
    K_act = len(active)
    M_act = np.array([mass[k] for k in active], dtype=float)
    stanza_counts = np.zeros((n_stanzas, K_act), dtype=float)
    for ti, (_, chars) in enumerate(stanzas):
        for ch in chars:
            stanza_counts[ti, k_map[char_cluster[ch]]] += 1.0
    m_t = stanza_counts.sum(axis=1)

    # Enforce strict in-group dominance: (1 - eps)/M_k > eps/(1 - M_k) <=> eps < 1 - M_k for all k
    eps_hi = min(0.49, float(np.min(1.0 - M_act)) - 1e-4)
    eps_lo = 1e-4
    if eps_hi <= eps_lo:
        eps_hi = eps_lo + 1e-4

    def eval_eps(eps: float) -> Tuple[float, np.ndarray, np.ndarray, np.ndarray]:
        rho = M_act.copy()
        log_in = np.log((1.0 - eps) / M_act)
        log_out = np.log(eps / np.maximum(1.0 - M_act, 1e-12))
        ll_tk = (
            stanza_base_ll[:, None]
            + stanza_counts * log_in[None, :]
            + (m_t[:, None] - stanza_counts) * log_out[None, :]
        )
        prev_ll = -np.inf
        for _ in range(200):
            log_joint = np.log(np.clip(rho, 1e-12, 1.0))[None, :] + ll_tk
            log_norm = logsumexp(log_joint, axis=1, keepdims=True)
            ll_cur = float(log_norm.sum())
            resp = np.exp(log_joint - log_norm)
            rho = (resp.sum(axis=0) + 1e-6) / (n_stanzas + K_act * 1e-6)
            if abs(ll_cur - prev_ll) < 1e-10:
                break
            prev_ll = ll_cur
        # Post-update exact evaluation so rho, resp, and stanza_lls are 100% consistent
        log_joint = np.log(np.clip(rho, 1e-12, 1.0))[None, :] + ll_tk
        log_norm = logsumexp(log_joint, axis=1, keepdims=True)
        resp = np.exp(log_joint - log_norm)
        stanza_lls = log_norm[:, 0]
        return float(stanza_lls.sum()), rho, resp, stanza_lls

    # Global coarse grid check + bounded refinement so we never miss a boundary/local optimum
    grid = np.linspace(eps_lo, eps_hi, 30)
    grid_vals = [eval_eps(float(e))[0] for e in grid]
    best_i = int(np.argmax(grid_vals))
    lo_b = float(grid[max(0, best_i - 1)])
    hi_b = float(grid[min(len(grid) - 1, best_i + 1)])
    res = minimize_scalar(lambda e: -eval_eps(e)[0], bounds=(lo_b, hi_b), method="bounded", options={"xatol": 1e-6})
    cand_eps = [eps_lo, float(grid[best_i]), float(res.x), eps_hi]
    best_eps = max(cand_eps, key=lambda e: eval_eps(e)[0])
    best_ll, best_rho, best_resp, stanza_lls = eval_eps(best_eps)

    impure = []
    pure_count = 0
    for ti, (gid, chars) in enumerate(stanzas):
        c_hat = int(np.argmax(best_resp[ti]))
        orig_k = active[c_hat]
        in_grp = sum(1 for ch in chars if char_cluster[ch] == orig_k)
        if in_grp == len(chars):
            pure_count += 1
        else:
            impure.append({
                "stanza": gid,
                "chars": [(ch, char_cluster[ch]) for ch in chars],
                "map_cluster": orig_k,
            })

    # Effective active Shijing parameters given fixed partition Z: (K_act - 1) stanza priors + 1 eps
    n_params = (K_act - 1) + 1
    bic = float(-2.0 * best_ll + n_params * np.log(max(n_stanzas, 1)))
    return {
        "ll": float(best_ll),
        "ll_gain_over_k1": float(best_ll - base_logf_sum),
        "n_stanzas": n_stanzas,
        "n_tokens": total_tokens,
        "eps": round(best_eps, 4),
        "eps_upper_bound": round(eps_hi, 4),
        "n_params": n_params,
        "nominal_k": K,
        "bic": bic,
        "stanza_purity": round(pure_count / n_stanzas, 4),
        "impure_stanza_count": len(impure),
        "impure_stanzas": impure,
        "active_clusters_in_shijing": K_act,
        "cluster_token_mass": {int(active[i]): round(float(M_act[i]), 4) for i in range(K_act)},
        "stanza_lls": stanza_lls.tolist(),
    }


def poem_bootstrap_delta_ll(
    stanzas: List[Tuple[str, List[str]]],
    stanza_lls_a: Sequence[float],
    stanza_lls_b: Sequence[float],
    B: int = 1000,
    seed: int = 42,
) -> dict:
    """Poem-level cluster bootstrap for Delta LL = LL(A) - LL(B) (resampling whole Odes)."""
    if len(stanzas) == 0:
        return {"n_poems": 0, "obs_delta_ll": 0.0, "ci95": [0.0, 0.0], "p_a_gt_b": 0.5}
    poem_diffs: Dict[str, float] = {}
    for (gid, _), la, lb in zip(stanzas, stanza_lls_a, stanza_lls_b):
        poem_id = gid.split(".")[0]
        poem_diffs[poem_id] = poem_diffs.get(poem_id, 0.0) + (float(la) - float(lb))
    arr = np.array(list(poem_diffs.values()), dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(B, len(arr)))
    boot = arr[idx].sum(axis=1)
    return {
        "n_poems": len(arr),
        "obs_delta_ll": round(float(arr.sum()), 4),
        "boot_ci95": [round(float(x), 3) for x in np.quantile(boot, [0.025, 0.975])],
        "prob_a_gt_b": round(float(np.mean(boot > 0.0)), 4),
    }


def _exact_linear_crossings(per_k: dict, k_values: Sequence[int], N_sw: int, N_sj: int) -> List[dict]:
    """Compute exact analytic piecewise-linear upper-envelope transitions of J_lambda(K) on [0, 1]."""
    # J_lambda(K) = a_K * lambda + b_K, where
    #   s_sw(K) = -0.5 * BIC_sw(K) / N_sw,  s_sj(K) = -0.5 * BIC_sj(K) / N_sj
    #   J_lambda(K) = s_sj(K) + lambda * (s_sw(K) - s_sj(K))
    lines = {}
    for K in k_values:
        pk = per_k[str(K)]
        s_sw = -0.5 * pk["sw_bic_series"] / max(N_sw, 1)
        s_sj = -0.5 * pk["sj_bic"] / max(N_sj, 1)
        lines[K] = (s_sw - s_sj, s_sj)  # (slope a_K, intercept b_K)

    # Find exact upper envelope breakpoints on [0, 1]
    events = {0.0, 1.0}
    ks = list(k_values)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            a1, b1 = lines[ks[i]]
            a2, b2 = lines[ks[j]]
            if abs(a1 - a2) > 1e-12:
                x = (b2 - b1) / (a1 - a2)
                if 0.0 < x < 1.0:
                    events.add(float(x))
    pts = sorted(events)
    transitions = []
    prev_k = None
    for idx in range(len(pts) - 1):
        mid = 0.5 * (pts[idx] + pts[idx + 1])
        best_k = max(ks, key=lambda k: lines[k][0] * mid + lines[k][1])
        if prev_k is not None and best_k != prev_k:
            transitions.append({
                "from_k": int(prev_k),
                "to_k": int(best_k),
                "lambda_star": round(float(pts[idx]), 5),
            })
        prev_k = best_k
    return transitions


def run_model_b_for_battle(
    battle_name: str,
    ds: FamilyDataset,
    same_she_set: Set[str],
    gy: Dict[str, List[GuangyunReading]],
    edges: Sequence[XieshengEdge],
    partition_source: str = "model_a",
    feature_names: Sequence[str] = ("kaihe", "div3", "div2"),
    k_values: Sequence[int] = (1, 2, 3, 4),
    shijing_modes: Sequence[str] = ("strict_primary", "inclusive_alt", "baxter1992_raw", "wangli1980_yundu"),
) -> dict:
    """Evaluate frozen Shuowen partitions (Model A AGHQ or SDM) on Shijing + exact lambda sensitivity."""
    fits_by_k: Dict[int, FitResult] = {}
    for K in k_values:
        if partition_source == "model_a":
            fits_by_k[K] = fit_model_a(
                ds, K, feature_names=feature_names, use_place_mask=True, n_restarts=8, seed=42, verify_quadrature=True
            )
        elif partition_source == "sdm":
            fits_by_k[K] = fit_sdm_mixture(ds, K, n_restarts=8, seed=42)
        else:
            raise ValueError(f"Unknown partition_source: {partition_source}")

    modes_out = {}
    lambdas = np.linspace(0.0, 1.0, 41)

    eval_specs = (
        [(m, False, m) for m in shijing_modes]
        + [
            ("strict_primary", True, "strict_primary_dedup_types"),
            ("wangli1980_yundu", True, "wangli1980_yundu_dedup"),
        ]
    )
    for smode, dedup, out_key in eval_specs:
        stanzas, char_to_fam, mono = _build_shijing_stanzas_for_dataset(
            ds, gy, edges, same_she_set, smode, dedup_within_stanza=dedup
        )
        per_k = {}
        stanza_lls_by_k = {}
        for K in k_values:
            fit = fits_by_k[K]
            char_cl = _assign_shijing_chars_from_fit(fit, ds, stanzas, char_to_fam, mono)
            sj = shijing_block_loglik(stanzas, char_cl, K)
            stanza_lls_by_k[K] = sj["stanza_lls"]
            raw_joint_bic = fit.bic_series + sj["bic"]
            per_k[str(K)] = {
                "K": K,
                "sw_ll": round(fit.train_ll, 3),
                "sw_bic_series": round(fit.bic_series, 3),
                "sw_bic_tokens": round(fit.bic_tokens, 3),
                "sw_aghq_err": fit.extra.get("aghq_err_nats"),
                "sw_n_series": ds.n_series,
                "sw_n_tokens": ds.n_tokens,
                "sj_ll": round(sj["ll"], 3),
                "sj_bic": round(sj["bic"], 3),
                "sj_n_stanzas": sj["n_stanzas"],
                "sj_n_tokens": sj["n_tokens"],
                "sj_eps": sj["eps"],
                "sj_purity": sj["stanza_purity"],
                "sj_impure_count": sj.get("impure_stanza_count", 0),
                "sj_impure_stanzas": sj.get("impure_stanzas", []),
                "sj_active_clusters": sj.get("active_clusters_in_shijing", K),
                "raw_joint_bic": round(raw_joint_bic, 3),
            }

        N_sw = max(ds.n_tokens, 1)
        N_sj = max(per_k["1"]["sj_n_tokens"], 1)
        curve = []
        for lam in lambdas:
            scores = {}
            for K in k_values:
                pk = per_k[str(K)]
                s_sw = -0.5 * pk["sw_bic_series"] / N_sw
                s_sj = -0.5 * pk["sj_bic"] / N_sj
                scores[K] = float(lam * s_sw + (1.0 - lam) * s_sj)
            best_k = int(max(scores, key=lambda k: scores[k]))
            curve.append({
                "lambda": round(float(lam), 4),
                "best_k": best_k,
                "scores": {str(k): round(v, 5) for k, v in scores.items()},
            })

        transitions = _exact_linear_crossings(per_k, k_values, N_sw, N_sj)
        poem_boot_2_vs_3 = (
            poem_bootstrap_delta_ll(stanzas, stanza_lls_by_k[2], stanza_lls_by_k[3], B=1000, seed=42)
            if (2 in stanza_lls_by_k and 3 in stanza_lls_by_k) else None
        )
        poem_boot_2_vs_1 = (
            poem_bootstrap_delta_ll(stanzas, stanza_lls_by_k[2], stanza_lls_by_k[1], B=1000, seed=42)
            if (2 in stanza_lls_by_k and 1 in stanza_lls_by_k) else None
        )

        modes_out[out_key] = {
            "per_k": per_k,
            "best_k_sw_only": int(min(k_values, key=lambda k: per_k[str(k)]["sw_bic_series"])),
            "best_k_sj_only": int(min(k_values, key=lambda k: per_k[str(k)]["sj_bic"])),
            "best_k_raw_joint": int(min(k_values, key=lambda k: per_k[str(k)]["raw_joint_bic"])),
            "transitions_exact": transitions,
            "poem_bootstrap_k2_minus_k3": poem_boot_2_vs_3,
            "poem_bootstrap_k2_minus_k1": poem_boot_2_vs_1,
            "curve": curve,
        }

    return {
        "battle": battle_name,
        "partition_source": partition_source,
        "S": ds.n_series,
        "N_sw": ds.n_tokens,
        "modes": modes_out,
    }


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    gy = load_guangyun()
    edges, _ = load_shuowen_xiesheng(exclude_xinfu=True)
    # Zero-leakage Track B ONLY (never calls load_audit_labels!)
    benchmarks = build_track_b_benchmarks(gy, edges)

    battles = [
        ("CORE_深咸阳声(-m)", {"深", "咸"}, (1, 2, 3, 4)),
        ("CORE_深咸入声(-p)", {"深", "咸"}, (1, 2, 3, 4)),
        ("POS_脂微(止蟹核心)", {"止", "蟹"}, (1, 2, 3)),
    ]

    all_out = {"model_a_partitions": {}, "sdm_partitions": {}}
    md = [
        "# Model B：固定《说文》候选分区的《诗经》条件评分与精确 $\\lambda$-敏感性报告",
        "",
        "说明：本模块对《说文》侧固定生成的候选分区 $Z_K$（分别测试高精度 AGHQ `Model A` 与 `SDM` 分区）计算《诗经》度校正韵段块模型评分，并求解精确线性交点 $\\lambda^*$。同步覆盖两大独立断韵传统：（1）Baxter–List `digling/shijing` 三口径及去重口径；（2）独立传统汉学断韵版王力（1980）《诗经韵读》纯粹韵字共现集（`wangli1980_yundu` 及去重口径 `wangli1980_yundu_dedup`，完全剥离王力韵部与拟音标签），并附诗篇级聚类自助法 ($B=1000$)。",
        "",
        "## 1. Model A (AGHQ) 候选分区的分源证据与精确交点 $\\lambda^*$",
        "",
        "| 战场 | 断韵口径 | 说文 $K^*$ | 诗经 $K^*$ | 原始相加 $K^*$ | 精确交点 $\\lambda^*$ | 诗篇级 $\\Delta\\text{LL}(K=2-K=3)$ (95% CI) |",
        "|---|---|---:|---:|---:|---|---|",
    ]

    for bname, she_set, kgrid in battles:
        res_ma = run_model_b_for_battle(bname, benchmarks[bname], she_set, gy, edges, partition_source="model_a", k_values=kgrid)
        res_sdm = run_model_b_for_battle(bname, benchmarks[bname], she_set, gy, edges, partition_source="sdm", k_values=kgrid)
        all_out["model_a_partitions"][bname] = res_ma
        all_out["sdm_partitions"][bname] = res_sdm

        for smode, mres in res_ma["modes"].items():
            trans = ", ".join(
                f"$K={t['from_k']}\\to{t['to_k']}$ @ $\\lambda^*={t['lambda_star']:.4f}$"
                for t in mres["transitions_exact"]
            ) or "无交点"
            pb = mres["poem_bootstrap_k2_minus_k3"]
            pb_str = f"{pb['obs_delta_ll']:+.2f} {pb['boot_ci95']}" if pb else "—"
            md.append(
                f"| `{bname}` | `{smode}` | **{mres['best_k_sw_only']}** | **{mres['best_k_sj_only']}** | "
                f"**{mres['best_k_raw_joint']}** | {trans} | {pb_str} |"
            )

    md += ["", "## 2. 各战场详细评分（Model A AGHQ 分区：Baxter–List 与王力 1980 独立断韵版）", ""]
    for bname, _, _ in battles:
        for sk in ["strict_primary", "strict_primary_dedup_types", "wangli1980_yundu", "wangli1980_yundu_dedup"]:
            mres = all_out["model_a_partitions"][bname]["modes"][sk]
            md += [
                f"### {bname} — `{sk}`",
                "",
                "| $K$ | 说文 LL (AGHQ err) | 说文 `BIC_S` | 诗经韵段/字 | 诗经 LL | 诗经 `BIC` | 纯度 | $\\hat\\epsilon$ | 原始相加 `BIC` |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for k_str, pk in mres["per_k"].items():
                md.append(
                    f"| {k_str} | {pk['sw_ll']:.2f} ({pk['sw_aghq_err']}) | {pk['sw_bic_series']:.2f} | "
                    f"{pk['sj_n_stanzas']}/{pk['sj_n_tokens']} | {pk['sj_ll']:.2f} | {pk['sj_bic']:.2f} | "
                    f"{pk['sj_purity']*100:.1f}% | {pk['sj_eps']:.3f} | {pk['raw_joint_bic']:.2f} |"
                )
            if sk in {"strict_primary", "wangli1980_yundu"}:
                k_check = "3" if "深咸" in bname else "2"
                imp = mres["per_k"][k_check]["sj_impure_stanzas"]
                md.append("")
                md.append(f"- $K={k_check}$ 下《诗经》跨组韵段共 `{len(imp)}` 段：")
                for item in imp[:10]:
                    md.append(f"  - `{item['stanza']}`: `{item['chars']}`")
            md.append("")

    md += ["## 3. SDM 候选分区在《诗经》上的表现（`strict_primary` 与 `wangli1980_yundu`）", ""]
    for bname, _, _ in battles:
        for sk in ["strict_primary", "wangli1980_yundu"]:
            mres = all_out["sdm_partitions"][bname]["modes"][sk]
            md.append(
                f"- `{bname}` [`{sk}`]: 说文 SDM $K^*={mres['best_k_sw_only']}$, 诗经 $K^*={mres['best_k_sj_only']}$, "
                f"交点 `{mres['transitions_exact']}` | 诗经 BIC: "
                + ", ".join(f"K={k}:{v['sj_bic']:.2f}" for k, v in mres["per_k"].items())
            )

    json_path = OUTPUT_DIR / "model_b_shijing_phase.json"
    md_path = OUTPUT_DIR / "model_b_shijing_phase.md"
    json_path.write_text(json.dumps(all_out, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved: {json_path} and {md_path}")
    print("\n" + md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
