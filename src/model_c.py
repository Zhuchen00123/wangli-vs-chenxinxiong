"""Model C: Old Chinese Initials Hypothesis Test (羣/云 vs 匣/見/溪).

Tests the classical 3-way Old Chinese initial controversy on Han-dynasty Shuowen
cross-Division-3 xiesheng contacts:
  - Huang Kan (黄侃):      羣 -> 溪, 云 -> 影
  - Chen Xinxiong (陈新雄): 羣 -> 匣, 云 -> 匣 (with *ɣ vs *ɣj divergence path)
  - Wang Li (王力):        羣 independent (*g-), 云 -> 匣 (*ɣ-)

Methodological rigor:
  1. Strictly directional fair cross-Div-3 track: `src_d3 == 1` (Div-3 source) paired
     exclusively with `tgt_d3 == 0` (Div-1/2/4 target), preventing bidirectional leakage
     and self-edge double-counting on voiced baselines (並, 澄).
  2. Strict 1-observation-per-family inference (ZERO family double-counting!):
     - Per-family net preference Delta_f = w_f(見) - w_f(匣) in [-1, 1],
     - Exact two-sample permutation test (B=10,000) & family bootstrap 95% CI (B=5,000)
       for Delta(羣) - Delta(云),
     - Mutually-exclusive family-majority 2x2 Fisher test (separately noting ties/mixed),
     - Exact Clopper-Pearson 95% CIs for zero-count cells.
  3. Dual background comparison: full Guangyun non-Div-3 shares AND eligible Shuowen
     phonetic-graph non-Div-3 endpoint shares.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Dict, List, Set, Tuple

import numpy as np
from scipy.stats import beta as beta_dist, binomtest, fisher_exact

from .config import OUTPUT_DIR
from .data_loader import (
    GuangyunReading,
    XieshengEdge,
    build_families,
    load_guangyun,
    load_shuowen_xiesheng,
)


GUTTURALS = ["匣", "見", "溪", "疑", "曉", "影"]
LABIALS = ["並", "幫", "滂", "明"]
ALVEOLARS = ["定", "端", "透", "泥"]


def _clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> List[float]:
    if n <= 0:
        return [0.0, 1.0]
    lo = 0.0 if k == 0 else float(beta_dist.ppf(alpha / 2.0, k, n - k + 1))
    hi = 1.0 if k == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k + 1, n - k))
    return [round(lo, 4), round(hi, 4)]


def _build_initial_map(
    gy: Dict[str, List[GuangyunReading]],
    mode: str = "mono",
) -> Dict[str, Tuple[str, int]]:
    """Map char -> (zimu, is_div3).

    mode='mono': unambiguous single zimu and single div3 status across all Guangyun readings.
    mode='primary': first (primary) Guangyun reading for every character (multi-reading sensitivity).
    """
    out: Dict[str, Tuple[str, int]] = {}
    for ch, rds in gy.items():
        if mode == "primary":
            r0 = rds[0]
            out[ch] = (r0.zimu, 1 if r0.deng == 3 else 0)
        elif mode == "mono":
            if len({r.zimu for r in rds}) == 1 and len({1 if r.deng == 3 else 0 for r in rds}) == 1:
                r0 = rds[0]
                out[ch] = (r0.zimu, 1 if r0.deng == 3 else 0)
        else:
            raise ValueError(f"Unknown mode: {mode}")
    return out


def _collect_family_contacts(
    source_zimu: str,
    targets: List[str],
    edges: List[XieshengEdge],
    comps: Dict[str, List[str]],
    node_to_root: Dict[str, str],
    init_map: Dict[str, Tuple[str, int]],
) -> dict:
    """Collect strictly Div-3 source contacts (same-Div-3: 3<->3; cross-Div-3: 3<->1/2/4)."""
    # Compute readable phonetic head (highest parent out-degree) per component
    comp_pdeg: Dict[str, Counter] = defaultdict(Counter)
    for e in edges:
        rc = node_to_root.get(e.child)
        rp = node_to_root.get(e.parent)
        if rc and rc == rp:
            comp_pdeg[rc][e.parent] += 1
    root_to_rep = {
        r: (comp_pdeg[r].most_common(1)[0][0] if comp_pdeg[r] else r)
        for r in comps
    }

    fam_cross: Dict[str, Counter] = defaultdict(Counter)
    fam_same: Dict[str, Counter] = defaultdict(Counter)
    fam_examples: Dict[str, List[str]] = defaultdict(list)

    all_d3_src_edges = Counter()
    same_d3_edges = Counter()
    cross_d3_edges = Counter()

    # Eligible Shuowen graph nodes for realistic graph-endpoint background
    sw_nodes: Set[str] = set()
    for e in edges:
        sw_nodes.add(e.child)
        sw_nodes.add(e.parent)

    for e in edges:
        ic, ip = init_map.get(e.child), init_map.get(e.parent)
        if not ic or not ip:
            continue
        zc, d3c = ic
        zp, d3p = ip
        root = node_to_root.get(e.child, e.child)
        ex_str = f"{e.child}({zc},d{3 if d3c else '124'})<-{e.parent}({zp},d{3 if d3p else '124'})"

        # Strictly require the source endpoint to be in Division 3 (`src_d3 == 1`)!
        # And never double-count a single undirected edge if both endpoints match source==target (e.g. 並<->並).
        matched_targets: List[Tuple[str, int]] = []
        if zc == source_zimu and d3c == 1 and zp in targets:
            matched_targets.append((zp, d3p))
        if zp == source_zimu and d3p == 1 and zc in targets:
            # Avoid double-counting symmetric same-zimu div3<->div3 edge
            if not (zc == source_zimu and d3c == 1 and zp == zc):
                matched_targets.append((zc, d3c))

        for tgt_z, tgt_d3 in matched_targets:
            all_d3_src_edges[tgt_z] += 1
            if tgt_d3 == 1:
                same_d3_edges[tgt_z] += 1
                fam_same[root][tgt_z] += 1
            else:
                cross_d3_edges[tgt_z] += 1
                fam_cross[root][tgt_z] += 1
                fam_examples[root].append(ex_str)

    # Background 1: Full Guangyun non-div3 character share across targets
    bg_gy = Counter(z for z, d3 in init_map.values() if d3 == 0 and z in targets)
    tot_bg_gy = sum(bg_gy.values())
    bg_gy_share = {z: bg_gy[z] / tot_bg_gy if tot_bg_gy else 0.0 for z in targets}

    # Background 2: Eligible Shuowen phonetic-graph non-div3 endpoint share across targets
    bg_sw = Counter(init_map[ch][0] for ch in sw_nodes if ch in init_map and init_map[ch][1] == 0 and init_map[ch][0] in targets)
    tot_bg_sw = sum(bg_sw.values())
    bg_sw_share = {z: bg_sw[z] / tot_bg_sw if tot_bg_sw else 0.0 for z in targets}

    # Family-level voting (each active family casts unit fractional vote summing to 1)
    active_fams = sorted(fam_cross.keys())
    fam_votes = Counter()
    fam_presence = Counter()
    fam_vote_by_root: Dict[str, Dict[str, float]] = {}
    for root in active_fams:
        tot_f = sum(fam_cross[root].values())
        fam_vote_by_root[root] = {z: fam_cross[root].get(z, 0) / tot_f for z in targets}
        for z, cnt in fam_cross[root].items():
            fam_votes[z] += cnt / tot_f
            fam_presence[z] += 1

    # Family-level cluster bootstrap (B=5000)
    rng = np.random.default_rng(42)
    B = 5000
    n_fams = len(active_fams)
    fam_mat = np.array([[fam_cross[r].get(z, 0) for z in targets] for r in active_fams], dtype=float) if n_fams else np.zeros((0, len(targets)))
    fam_vote_mat = fam_mat / np.maximum(fam_mat.sum(axis=1, keepdims=True), 1.0) if n_fams else np.zeros((0, len(targets)))

    boot_edge_shares = np.zeros((B, len(targets)))
    boot_fam_shares = np.zeros((B, len(targets)))
    if n_fams > 0:
        idx = rng.integers(0, n_fams, size=(B, n_fams))
        edge_sums = fam_mat[idx].sum(axis=1)
        boot_edge_shares = edge_sums / np.maximum(edge_sums.sum(axis=1, keepdims=True), 1.0)
        vote_sums = fam_vote_mat[idx].sum(axis=1)
        boot_fam_shares = vote_sums / np.maximum(vote_sums.sum(axis=1, keepdims=True), 1.0)

    tot_cross = sum(cross_d3_edges.values())
    tot_fam_votes = sum(fam_votes.values())

    by_target = {}
    for j, z in enumerate(targets):
        e_share = cross_d3_edges[z] / tot_cross if tot_cross else 0.0
        f_share = fam_votes[z] / tot_fam_votes if tot_fam_votes else 0.0
        exp_gy = bg_gy_share[z]
        exp_sw = bg_sw_share[z]
        e_ci = np.quantile(boot_edge_shares[:, j], [0.025, 0.975]).tolist() if n_fams else [0.0, 0.0]
        f_ci = np.quantile(boot_fam_shares[:, j], [0.025, 0.975]).tolist() if n_fams else [0.0, 0.0]
        p_edge_vs_bg = float(binomtest(cross_d3_edges[z], tot_cross, exp_gy).pvalue) if tot_cross > 0 and 0 < exp_gy < 1 else None
        p_edge_vs_sw = float(binomtest(cross_d3_edges[z], tot_cross, exp_sw).pvalue) if tot_cross > 0 and 0 < exp_sw < 1 else None
        by_target[z] = {
            "all_div3_src_edges": all_d3_src_edges[z],
            "same_div3_edges": same_d3_edges[z],
            "cross_div3_edges": cross_d3_edges[z],
            "cross_div3_families": fam_presence[z],
            "fam_fractional_votes": round(fam_votes[z], 3),
            "edge_share": round(e_share, 4),
            "edge_share_ci95": [round(x, 4) for x in e_ci],
            "edge_exact_cp_ci95": _clopper_pearson_ci(cross_d3_edges[z], tot_cross),
            "fam_vote_share": round(f_share, 4),
            "fam_vote_share_ci95": [round(x, 4) for x in f_ci],
            "fam_presence_exact_cp_ci95": _clopper_pearson_ci(fam_presence[z], n_fams),
            "bg_non_div3_share": round(exp_gy, 4),
            "bg_shuowen_non_div3_share": round(exp_sw, 4),
            "lift_edge": round(e_share / exp_gy, 2) if exp_gy > 0 else None,
            "lift_fam": round(f_share / exp_gy, 2) if exp_gy > 0 else None,
            "lift_fam_shuowen_bg": round(f_share / exp_sw, 2) if exp_sw > 0 else None,
            "p_edge_vs_bg": round(p_edge_vs_bg, 6) if p_edge_vs_bg is not None else None,
            "p_edge_vs_shuowen_bg": round(p_edge_vs_sw, 6) if p_edge_vs_sw is not None else None,
        }

    ledger = [
        {
            "component_id": r,
            "family_rep": root_to_rep.get(r, r),
            "counts": dict(fam_cross[r]),
            "votes": {k: round(v, 4) for k, v in fam_vote_by_root[r].items() if v > 0},
            "examples": fam_examples[r],
        }
        for r in sorted(active_fams, key=lambda x: (-sum(fam_cross[x].values()), root_to_rep.get(x, x)))
    ]

    return {
        "source": source_zimu,
        "n_active_cross_families": n_fams,
        "total_div3_src_edges": sum(all_d3_src_edges.values()),
        "total_same_div3_edges": sum(same_d3_edges.values()),
        "total_cross_div3_edges": tot_cross,
        "by_target": by_target,
        "family_ledger": ledger,
    }


def _direct_hypothesis_tests(qun_res: dict, yun_res: dict, seed: int = 2026) -> dict:
    """Strict 1-observation-per-family hypothesis tests (ZERO family double-counting!)."""
    q = qun_res["by_target"]
    y = yun_res["by_target"]

    # Per-family net preference vector: Delta_f = w_f(見) - w_f(匣) in [-1, 1]
    def net_pref_vec(res: dict) -> np.ndarray:
        vals = []
        for row in res["family_ledger"]:
            v = row["votes"]
            vals.append(float(v.get("見", 0.0) - v.get("匣", 0.0)))
        return np.array(vals, dtype=float)

    dq = net_pref_vec(qun_res)
    dy = net_pref_vec(yun_res)
    obs_mean_dq = float(np.mean(dq)) if len(dq) else 0.0
    obs_mean_dy = float(np.mean(dy)) if len(dy) else 0.0
    obs_diff = obs_mean_dq - obs_mean_dy

    rng = np.random.default_rng(seed)
    # 1. Exact two-sample permutation test (B=10,000) for Delta(羣) - Delta(云)
    n_perm = 10000
    pooled = np.concatenate([dq, dy])
    nq = len(dq)
    ge_two_sided = 0
    ge_one_sided = 0
    for _ in range(n_perm):
        perm = rng.permutation(pooled)
        d_sim = float(np.mean(perm[:nq]) - np.mean(perm[nq:]))
        if abs(d_sim) >= abs(obs_diff) - 1e-12:
            ge_two_sided += 1
        if d_sim >= obs_diff - 1e-12:
            ge_one_sided += 1
    p_perm_diff_2s = float((1 + ge_two_sided) / (n_perm + 1))
    p_perm_diff_1s = float((1 + ge_one_sided) / (n_perm + 1))

    # 2. One-sample sign-flip permutation test within 羣 for mean(w_f(見) - w_f(匣)) > 0
    #    (and bootstrap 95% CIs on Delta(羣), Delta(云), and Delta(羣) - Delta(云))
    signs = rng.choice([-1.0, 1.0], size=(n_perm, nq))
    flip_means = (signs * dq[None, :]).mean(axis=1)
    p_qun_signflip_1s = float((1 + np.sum(flip_means >= obs_mean_dq - 1e-12)) / (n_perm + 1))
    p_qun_signflip_2s = float((1 + np.sum(np.abs(flip_means) >= abs(obs_mean_dq) - 1e-12)) / (n_perm + 1))

    B_boot = 5000
    b_dq = dq[rng.integers(0, len(dq), size=(B_boot, len(dq)))].mean(axis=1) if len(dq) else np.zeros(B_boot)
    b_dy = dy[rng.integers(0, len(dy), size=(B_boot, len(dy)))].mean(axis=1) if len(dy) else np.zeros(B_boot)
    b_diff = b_dq - b_dy

    # 3. Mutually exclusive family-majority 2x2 Fisher test (ZERO double counting!)
    #    Each family touching 匣 or 見 is assigned strictly once to:
    #      - '匣-majority' (cnt_xia > cnt_jian),
    #      - '見-majority' (cnt_jian > cnt_xia), or
    #      - 'tied' (cnt_xia == cnt_jian > 0, excluded from 2x2 and reported explicitly).
    def exclusive_counts(res: dict) -> Tuple[int, int, int, List[str]]:
        c_x, c_j, c_t = 0, 0, 0
        mixed = []
        for row in res["family_ledger"]:
            cx = row["counts"].get("匣", 0)
            cj = row["counts"].get("見", 0)
            if cx == 0 and cj == 0:
                continue
            if cx > 0 and cj > 0:
                mixed.append(f"{row['family_rep']}(匣:{cx},見:{cj})")
            if cx > cj:
                c_x += 1
            elif cj > cx:
                c_j += 1
            else:
                c_t += 1
        return c_x, c_j, c_t, mixed

    qx, qj, qt, q_mix = exclusive_counts(qun_res)
    yx, yj, yt, y_mix = exclusive_counts(yun_res)
    fam_excl_table = [[qx, qj], [yx, yj]]
    or_f_excl, p_f_excl = fisher_exact(fam_excl_table, alternative="two-sided")

    # Conditional within-羣 exclusive family binomial test (見-majority vs 匣-majority)
    bg_x = q["匣"]["bg_non_div3_share"]
    bg_j = q["見"]["bg_non_div3_share"]
    p0_j = bg_j / (bg_x + bg_j) if (bg_x + bg_j) > 0 else 0.5
    p_qun_excl_fam_binom = (
        float(binomtest(qj, qx + qj, p0_j, alternative="greater").pvalue) if (qx + qj) > 0 else None
    )

    # Descriptive edge-level 2x2 Fisher (explicitly marked as clustered/non-independent edges!)
    edge_table = [
        [q["匣"]["cross_div3_edges"], q["見"]["cross_div3_edges"]],
        [y["匣"]["cross_div3_edges"], y["見"]["cross_div3_edges"]],
    ]
    or_e, p_e = fisher_exact(edge_table, alternative="two-sided")

    p_qun_xi_below_bg_edge = (
        float(binomtest(q["溪"]["cross_div3_edges"], qun_res["total_cross_div3_edges"], q["溪"]["bg_non_div3_share"], alternative="less").pvalue)
        if qun_res["total_cross_div3_edges"] > 0 else None
    )
    p_yun_xia_above_bg_edge = (
        float(binomtest(y["匣"]["cross_div3_edges"], yun_res["total_cross_div3_edges"], y["匣"]["bg_non_div3_share"], alternative="greater").pvalue)
        if yun_res["total_cross_div3_edges"] > 0 else None
    )

    return {
        "qun_mean_delta_jian_minus_xia": round(obs_mean_dq, 4),
        "qun_delta_boot_ci95": [round(float(x), 4) for x in np.quantile(b_dq, [0.025, 0.975])],
        "yun_mean_delta_jian_minus_xia": round(obs_mean_dy, 4),
        "yun_delta_boot_ci95": [round(float(x), 4) for x in np.quantile(b_dy, [0.025, 0.975])],
        "diff_in_diff_qun_minus_yun": round(obs_diff, 4),
        "diff_in_diff_boot_ci95": [round(float(x), 4) for x in np.quantile(b_diff, [0.025, 0.975])],
        "diff_in_diff_perm_p_two_sided": round(p_perm_diff_2s, 5),
        "diff_in_diff_perm_p_one_sided": round(p_perm_diff_1s, 5),
        "qun_within_signflip_p_one_sided": round(p_qun_signflip_1s, 5),
        "qun_within_signflip_p_two_sided": round(p_qun_signflip_2s, 5),
        "fam_exclusive_2x2_table_xia_vs_jian": fam_excl_table,
        "fam_exclusive_ties_qun_yun": [qt, yt],
        "fam_mixed_xia_and_jian": {"qun": q_mix, "yun": y_mix},
        "fam_exclusive_fisher_p": round(float(p_f_excl), 5),
        "fam_exclusive_fisher_or": round(float(or_f_excl), 4) if np.isfinite(or_f_excl) else None,
        "qun_exclusive_fam_jian_gt_xia_binom_p": round(p_qun_excl_fam_binom, 5) if p_qun_excl_fam_binom is not None else None,
        "edge_clustered_2x2_table": edge_table,
        "edge_clustered_fisher_p": round(float(p_e), 6),
        "edge_clustered_fisher_or": round(float(or_e), 4) if np.isfinite(or_e) else None,
        "qun_xi_below_bg_edge_p": round(p_qun_xi_below_bg_edge, 6) if p_qun_xi_below_bg_edge is not None else None,
        "yun_xia_above_bg_edge_p": round(p_yun_xia_above_bg_edge, 6) if p_yun_xia_above_bg_edge is not None else None,
    }


def run_model_c() -> dict:
    gy = load_guangyun()
    edges, _ = load_shuowen_xiesheng(exclude_xinfu=True)

    results = {}
    for tier_name, allowed in [
        ("direct_plus_yisheng", {"direct", "yisheng", "text_direct", "text_yisheng"}),
        ("direct_only", {"direct", "text_direct"}),
    ]:
        comps, n2r, filt = build_families(edges, allowed)
        for mode in ["mono", "primary"]:
            init_map = _build_initial_map(gy, mode=mode)
            qun = _collect_family_contacts("羣", GUTTURALS, filt, comps, n2r, init_map)
            yun = _collect_family_contacts("云", GUTTURALS, filt, comps, n2r, init_map)
            bing = _collect_family_contacts("並", LABIALS, filt, comps, n2r, init_map)
            cheng = _collect_family_contacts("澄", ALVEOLARS, filt, comps, n2r, init_map)
            tests = _direct_hypothesis_tests(qun, yun)
            results[f"{tier_name}__{mode}"] = {
                "qun": qun,
                "yun": yun,
                "baseline_bing": bing,
                "baseline_cheng": cheng,
                "hypothesis_tests": tests,
            }
    return results


def write_model_c_report(results: dict) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "model_c_initials.json"
    md_path = OUTPUT_DIR / "model_c_initials.md"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Model C：古声母跨三等公平赛道检验报告（严格 1家族=1观测，无重复计入）",
        "",
        "## 1. 核心家族级假设检验总览（$\\Delta_f = w_f(\\text{見}) - w_f(\\text{匣})$）",
        "",
        "| 口径 | $\\overline{\\Delta}(\\text{羣})$ (95% CI) | $\\overline{\\Delta}(\\text{云})$ (95% CI) | 差中差 $\\Delta(\\text{羣})-\\Delta(\\text{云})$ (95% CI) | 家族置换 $p$ (双侧/单侧) | 互斥家族 2×2 Fisher $p$ | 边级 2×2 Fisher $p$ (聚类) |",
        "|---|---|---|---|---|---|---|",
    ]
    for key in ["direct_plus_yisheng__mono", "direct_plus_yisheng__primary", "direct_only__mono", "direct_only__primary"]:
        t = results[key]["hypothesis_tests"]
        lines.append(
            f"| `{key}` | {t['qun_mean_delta_jian_minus_xia']:+.3f} {t['qun_delta_boot_ci95']} | "
            f"{t['yun_mean_delta_jian_minus_xia']:+.3f} {t['yun_delta_boot_ci95']} | "
            f"**{t['diff_in_diff_qun_minus_yun']:+.3f}** {t['diff_in_diff_boot_ci95']} | "
            f"**{t['diff_in_diff_perm_p_two_sided']}** / {t['diff_in_diff_perm_p_one_sided']} | "
            f"`{t['fam_exclusive_2x2_table_xia_vs_jian']}` ($p={t['fam_exclusive_fisher_p']}$) | "
            f"`{t['edge_clustered_2x2_table']}` ($p={t['edge_clustered_fisher_p']}$) |"
        )

    for key, label in [
        ("direct_plus_yisheng__mono", "主口径：严格单读声母（`direct_plus_yisheng__mono`）"),
        ("direct_plus_yisheng__primary", "敏感性复核：多读取首读（`direct_plus_yisheng__primary`）"),
    ]:
        block = results[key]
        lines += ["", f"## 2. {label}", ""]
        for src_key, title in [
            ("qun", "`羣` 母（三等 → 非三等）"),
            ("yun", "`云(為)` 母（三等 → 非三等）"),
            ("baseline_cheng", "全浊基线 `澄` 母（三等 → 非三等）"),
            ("baseline_bing", "全浊基线 `並` 母（严格三等 → 非三等）"),
        ]:
            d = block[src_key]
            lines += [
                f"### {title}（跨三等总边 `{d['total_cross_div3_edges']}`，独立家族 `{d['n_active_cross_families']}`）",
                "",
                "| 目标 | 同三等 | 跨三等边 | 家族数 | 边占比 | 家族占比 (Boot 95% CI) | 广韵背景 | 说文背景 | 家族Lift (广韵/说文) |",
                "|---|---:|---:|---:|---:|---|---:|---:|---|",
            ]
            for z, info in d["by_target"].items():
                ci = f"[{info['fam_vote_share_ci95'][0]*100:.1f}%, {info['fam_vote_share_ci95'][1]*100:.1f}%]"
                lines.append(
                    f"| `{z}` | {info['same_div3_edges']} | {info['cross_div3_edges']} | {info['cross_div3_families']} | "
                    f"{info['edge_share']*100:.1f}% | **{info['fam_vote_share']*100:.1f}%** {ci} | "
                    f"{info['bg_non_div3_share']*100:.1f}% | {info['bg_shuowen_non_div3_share']*100:.1f}% | "
                    f"{info['lift_fam']}x / {info['lift_fam_shuowen_bg']}x |"
                )
            lines.append("")

        if key == "direct_plus_yisheng__mono":
            lines += ["### `羣` 母跨三等完整家族账本（主口径）", ""]
            for row in block["qun"]["family_ledger"]:
                lines.append(f"- 代表声符 **{row['family_rep']}** (ID `{row['component_id']}`): `{row['counts']}` — {', '.join(row['examples'])}")
            lines += ["", "### `云(為)` 母跨三等完整家族账本（主口径）", ""]
            for row in block["yun"]["family_ledger"]:
                lines.append(f"- 代表声符 **{row['family_rep']}** (ID `{row['component_id']}`): `{row['counts']}` — {', '.join(row['examples'])}")

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved: {json_path} and {md_path}")
    print("\n" + md_path.read_text(encoding="utf-8"))


def main() -> None:
    res = run_model_c()
    write_model_c_report(res)


if __name__ == "__main__":
    main()
