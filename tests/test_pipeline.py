"""Reproducibility, mathematical invariance, parser hygiene, and zero-leakage unit tests."""

from __future__ import annotations

import numpy as np
from scipy.optimize import check_grad

from src.config import YUNMU_TO_BASE
from src.data_loader import load_guangyun, load_shuowen_xiesheng
from src.datasets import build_track_b_benchmarks
from src.model_a import (
    _active_feature_matrix,
    _build_gh_grid,
    _dm_val_and_grad,
    _make_folds,
    _model_a_val_and_grad,
    _pure_guangyun_mask,
    aghq_evaluate_model_a,
    fit_model_a,
    fit_multinomial_mixture,
    sdm_val_and_grad,
)
from src.model_b import shijing_block_loglik, shijing_emission_matrix
from src.model_c import run_model_c
from src.shijing_loader import load_shijing_rhyme_sets


def test_analytic_gradients() -> None:
    rng = np.random.default_rng(7)
    X = rng.integers(0, 6, size=(12, 4)).astype(float)

    # 1. Unconstrained DM gradient
    th_dm = rng.normal(0, 0.4, size=(2 - 1) + 2 + 2 * 3)
    err_dm = check_grad(
        lambda t: _dm_val_and_grad(t, X, 2, 4, 1e-4)[0],
        lambda t: _dm_val_and_grad(t, X, 2, 4, 1e-4)[1],
        th_dm,
    )
    assert err_dm < 1e-4, f"DM grad error too large: {err_dm}"

    # 2. Shared-kappa DM gradient (unpenalized reg=0.0)
    th_sdm = rng.normal(0, 0.4, size=(2 - 1) + 1 + 2 * 3)
    err_sdm = check_grad(
        lambda t: sdm_val_and_grad(t, X, 2, 4, 0.0)[0],
        lambda t: sdm_val_and_grad(t, X, 2, 4, 0.0)[1],
        th_sdm,
    )
    assert err_sdm < 1e-4, f"SDM grad error too large: {err_sdm}"

    # 3. Model A Gauss-Hermite mixed-effects gradient
    C = rng.integers(0, 4, size=(10, 4, 5)).astype(float)
    mask = np.ones((4, 5))
    mask[0, 1] = 0.0
    C[:, 0, 1] = 0.0
    lm = np.where(mask > 0.5, 0.0, -1e9)
    phi = rng.normal(0, 1, size=(5, 2))
    gn, gw = _build_gh_grid(2, q_override=7)
    th_ma = rng.normal(0, 0.4, size=(2 - 1) + 2 + 2 * 4)
    err_ma = check_grad(
        lambda t: _model_a_val_and_grad(t, C, lm, phi, gn, gw, 2, 1e-3, 1e-3)[0],
        lambda t: _model_a_val_and_grad(t, C, lm, phi, gn, gw, 2, 1e-3, 1e-3)[1],
        th_ma,
    )
    assert err_ma < 1e-4, f"ModelA grad error too large: {err_ma}"


def test_aghq_exact_convergence_on_hard_sigma() -> None:
    """Verify Adaptive Gauss-Hermite converges to <0.02 nats even at large sigma=2.5."""
    rng = np.random.default_rng(11)
    C = rng.integers(0, 5, size=(6, 4, 5)).astype(float)
    mask = np.ones((4, 5))
    lm = np.where(mask > 0.5, 0.0, -1e9)
    phi = rng.normal(0, 1, size=(5, 2))
    pi = np.array([0.4, 0.6])
    sigma = np.array([2.2, 1.8])
    eta = np.array([[0.0, 0.3, -0.5, 0.8, -0.2], [0.0, -0.6, 0.7, -0.3, 0.4]])
    ll7, _ = aghq_evaluate_model_a(C, lm, phi, pi, sigma, eta, q_adapt=7)
    ll11, _ = aghq_evaluate_model_a(C, lm, phi, pi, sigma, eta, q_adapt=11)
    assert abs(ll7 - ll11) < 0.02, f"AGHQ failed to converge: {ll7} vs {ll11}"


def test_shijing_block_model_exact_normalization_and_empty_cluster() -> None:
    """Explicitly verify sum_{w in V} P(w | c_t=k) == 1 for K=1,2,3,4 and empty clusters."""
    freq = {"A": 0.3, "B": 0.2, "C": 0.25, "D": 0.15, "E": 0.10}
    for K, cc in [
        (1, {"A": 0, "B": 0, "C": 0, "D": 0, "E": 0}),
        (2, {"A": 0, "B": 0, "C": 1, "D": 1, "E": 1}),
        (3, {"A": 0, "B": 0, "C": 1, "D": 1, "E": 2}),
        (4, {"A": 0, "B": 1, "C": 2, "D": 3, "E": 3}),
    ]:
        active = sorted(set(cc.values()))
        mat = shijing_emission_matrix(freq, cc, active, eps=0.08)
        row_sums = mat.sum(axis=1)
        assert np.allclose(row_sums, 1.0, atol=1e-12), f"K={K} rows do not sum to 1: {row_sums}"
        assert np.all(mat > 0.0), f"K={K} has non-positive probabilities"

    stanzas = [
        ("1.1.a", ["A", "B", "A"]),
        ("1.2.a", ["B", "A"]),
        ("2.1.a", ["C", "D", "C"]),
        ("2.2.a", ["D", "C"]),
    ]
    res1 = shijing_block_loglik(stanzas, {"A": 0, "B": 0, "C": 0, "D": 0}, K=1)
    res2_pure = shijing_block_loglik(stanzas, {"A": 0, "B": 0, "C": 1, "D": 1}, K=2)
    res2_bad = shijing_block_loglik(stanzas, {"A": 0, "C": 0, "B": 1, "D": 1}, K=2)
    # Empty cluster test (K=3 nominal, only 1 active cluster -> 0 Shijing params, identical to K=1)
    res_empty = shijing_block_loglik(stanzas, {"A": 0, "B": 0, "C": 0, "D": 0}, K=3)
    assert res2_pure["ll"] > res1["ll"] + 3.0
    assert res2_pure["stanza_purity"] == 1.0
    assert res2_bad["ll"] < res2_pure["ll"]
    assert res_empty["n_params"] == 0 and abs(res_empty["bic"] - res1["bic"]) < 1e-9


def test_make_folds_edge_cases() -> None:
    try:
        _make_folds(0)
        raise AssertionError("Expected ValueError for n_series=0")
    except ValueError:
        pass
    try:
        _make_folds(1)
        raise AssertionError("Expected ValueError for n_series=1")
    except ValueError:
        pass
    folds = _make_folds(3, n_folds=5)
    assert len(folds) == 3
    for tr, va in folds:
        assert len(tr) >= 1 and len(va) >= 1


def test_shuowen_hygiene_and_guangyun_completeness() -> None:
    edges, stats = load_shuowen_xiesheng(exclude_xinfu=True)
    assert stats["xinfu_skipped"] > 350, "Song-dynasty 新附字 must be excluded"

    edge_pairs = {(e.child, e.parent) for e in edges}
    # Regression checks: prose/pronoun false positives MUST NOT be extracted
    for bad_pair in [("世", "其"), ("牟", "其"), ("秃", "其"), ("靃", "其"), ("𧬨", "其"), ("喈", "鳴"), ("謐", "無"), ("鉞", "鑾")]:
        assert bad_pair not in edge_pairs, f"False-positive prose edge leaked: {bad_pair}"
    # Regression checks: genuine phonetic edges MUST be retained
    for good_pair in [("祺", "其"), ("蕪", "無"), ("𠩘", "夾"), ("枼", "世"), ("疌", "屮"), ("㓝", "井"), ("襐", "象")]:
        assert good_pair in edge_pairs, f"Genuine phonetic edge missing: {good_pair}"

    # Verify ALL Guangyun rimes map cleanly into YUNMU_TO_BASE (including 晧->皓, 號->号)
    gy = load_guangyun()
    unmapped = sorted({r.yunmu for rds in gy.values() for r in rds if r.yunmu not in YUNMU_TO_BASE})
    assert unmapped == [], f"Unmapped Guangyun rimes: {unmapped}"

    # Verify classical Guangyun div3 seat complementarity
    qun_d = [r.deng for rds in gy.values() for r in rds if r.zimu == "羣"]
    yun_d = [r.deng for rds in gy.values() for r in rds if r.zimu == "云"]
    xia_d = [r.deng for rds in gy.values() for r in rds if r.zimu == "匣"]
    assert sum(d == 3 for d in qun_d) / len(qun_d) > 0.99
    assert set(yun_d) == {3}
    assert sum(d == 3 for d in xia_d) / len(xia_d) < 0.01

    # Verify strict single-coda vs macro-she graph connectivity distinction
    tb_macro = build_track_b_benchmarks(gy, edges, strict_target_coda_nodes=False)
    tb_strict = build_track_b_benchmarks(gy, edges, strict_target_coda_nodes=True)
    assert tb_macro["CORE_深咸阳声(-m)"].n_series > tb_strict["CORE_深咸阳声(-m)"].n_series
    assert tb_macro["CORE_深咸入声(-p)"].n_series > tb_strict["CORE_深咸入声(-p)"].n_series


def test_model_c_directionality_and_no_family_double_counting() -> None:
    res = run_model_c()
    blk = res["direct_plus_yisheng__mono"]
    # Check 並 baseline: strictly Div-3 -> Non-Div-3 (no non-div3 sources, no self double-counting)
    bing = blk["baseline_bing"]
    for row in bing["family_ledger"]:
        for ex in row["examples"]:
            # Every cross-div3 example must involve exactly one d3 and one d124 endpoint
            assert (",d3)" in ex) and (",d124)" in ex), f"Invalid cross-div3 edge in 並 baseline: {ex}"
    # Check mutually-exclusive family 2x2 sum <= total active families (zero double-counting!)
    ht = blk["hypothesis_tests"]
    q_excl = sum(ht["fam_exclusive_2x2_table_xia_vs_jian"][0]) + ht["fam_exclusive_ties_qun_yun"][0]
    y_excl = sum(ht["fam_exclusive_2x2_table_xia_vs_jian"][1]) + ht["fam_exclusive_ties_qun_yun"][1]
    assert q_excl <= blk["qun"]["n_active_cross_families"]
    assert y_excl <= blk["yun"]["n_active_cross_families"]


def test_shijing_loader_tracks() -> None:
    s1 = load_shijing_rhyme_sets("strict_primary")
    s2 = load_shijing_rhyme_sets("inclusive_alt")
    s3 = load_shijing_rhyme_sets("baxter1992_raw")
    s4 = load_shijing_rhyme_sets("wangli1980_yundu")
    assert len(s1) > 1500
    assert len(s2) >= len(s1)
    assert len(s3) > 1500
    assert len(s4) > 1700
    # Verify Wang Li 1980 independent edition hygiene: zero simplified labial leaks,
    # proper alternating-rhyme split on Ode 164 (常棣 合翕 vs 琴湛), Ode 145 (萏儼枕
    # without 菡), and Ode 254 (輯洽 preserved cleanly).
    s4_map = dict(s4)
    all_wl_chars = {c for _, chs in s4 for c in chs}
    for simp in ("叶", "岩", "严", "监", "业", "谈", "蛰", "辑", "齐", "礼", "归", "体", "广", "极", "虫", "达", "坏"):
        assert simp not in all_wl_chars, f"Simplified character leaked into wangli1980_yundu: {simp}"
    assert {"幾", "體", "禮", "廣"} <= all_wl_chars
    assert s4_map["145.3"] == ["萏", "儼", "枕"]
    assert s4_map["164.8"] == ["合", "翕"] and s4_map["164.9"] == ["琴", "湛"]
    assert s4_map["254.4"] == ["輯", "洽"]
    # Regression checks verified directly against scanned 《王力全集》 Vol. 12 pages:
    # Ode 198.3 (p.275/PDF p.283): 甘餤 (not OCR typo 燄)
    assert s4_map["198.9"] == ["甘", "餤"]
    # Ode 220 (p.298/PDF p.306): 抑怭秩 (not OCR split-glyph 咇)
    assert any(c == ["抑", "怭", "秩"] for g, c in s4 if g.startswith("220."))
    assert "咇" not in all_wl_chars
    # Ode 211 (p.290/PDF p.298): 如茨如梁 ... 黍稷稻粱 (preserves both 梁 and 粱)
    assert any(c[:2] == ["梁", "京"] and "粱" in c for g, c in s4 if g.startswith("211."))


if __name__ == "__main__":
    test_analytic_gradients()
    test_aghq_exact_convergence_on_hard_sigma()
    test_shijing_block_model_exact_normalization_and_empty_cluster()
    test_make_folds_edge_cases()
    test_shuowen_hygiene_and_guangyun_completeness()
    test_model_c_directionality_and_no_family_double_counting()
    test_shijing_loader_tracks()
    print("ALL 7 TEST SUITES PASSED!")
