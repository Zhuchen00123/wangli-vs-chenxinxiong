"""Confirmatory Named-Hypothesis Test: Wang Li (K=2) vs. Chen Xinxiong (K=3).

Directly addresses the identifiability gap of unconstrained unsupervised mixtures:
instead of inferring school support from cluster count K alone, we encode the
explicit, source-documented phonetic-series AND Shijing character assignments from:
  - Wang Li (K=2): Academia Sinica `002 先秦_王力系統.xlsx` + `wl_sw` (侵/談, 緝/葉).
  - Chen Xinxiong (K=3): Chen (1999) 《古音研究》 Appendix pp. 268, 272-275 &
    Section 3.3 諧聲偏旁表 pp. 381-383 & Shijing Rhyme Tables pp. 357-358 (侵/添/談,
    緝/帖/盍), with explicit provenance ledgers and two sensitivity variants:
      * `chen_1999_ambig_to_tan`: moving Appendix cross-listed {兼, 臽, 僉} to 談;
      * `chen_2005_variant`: applying 《聲韻學》(2005, pp. 919-920) shifts
        (尋 -> 侵, 斬 -> 添, 氾 -> 談 on -m; 乏 -> 盍 on -p).

Evaluates BOTH fixed scholar partitions directly on:
  1. Shuowen x Guangyun ordered-sequence Supervised SDM (comparing Wang K=2 vs
     Chen K=3 via exact BIC_S, 5-fold CV, and a Monte Carlo whole-family
     within-Xian label-permutation test B_perm=1000 measuring non-random alignment
     between Chen's published table and Guangyun reflexes).
  2. Shijing stanza degree-corrected block likelihood using 100% documented
     primary-source scholar labels (ZERO model-inferred singletons!), tracking
     all tokens + within-stanza deduplicated unique types + poem-level cluster
     bootstrap (B=1000) + explicit annotation of Chen's documented 合韻 stanzas.
  3. Blind-vs-Scholar Alignment Audit (Adjusted Rand Index + exact confusion ledger
     between unsupervised Model A K=3 / SDM K=3 and Chen's documented 1999 table).
"""

from __future__ import annotations

import json
import time
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, gammaln, logsumexp
from scipy.stats import beta as beta_dist

from .config import OUTPUT_DIR
from .data_loader import load_audit_labels, load_guangyun, load_shuowen_xiesheng
from .datasets import build_track_b_benchmarks
from .model_a import FamilyDataset, _make_folds, fit_model_a, fit_sdm_mixture
from .model_b import (
    _build_shijing_stanzas_for_dataset,
    poem_bootstrap_delta_ll,
    shijing_block_loglik,
)


# ---------------------------------------------------------------------------
# Source-documented Chen Xinxiong (1999) 《古音研究》 phonetic-head assignments
# with per-head PDF page provenance and cross-listing/edition conflict notes.
# ---------------------------------------------------------------------------

CHEN_1999_M_HEADS: Dict[str, str] = {
    # 侵部 (28)
    "今": "侵", "冘": "侵", "林": "侵", "咸": "侵", "甚": "侵", "朁": "侵",
    "覃": "侵", "音": "侵", "任": "侵", "參": "侵", "𥥍": "侵", "㸒": "侵",
    "凡": "侵", "品": "侵", "彡": "侵", "𢆉": "侵", "𤎭": "侵", "審": "侵",
    "心": "侵", "朕": "侵", "酓": "侵", "陰": "侵",
    # 緝部对转 (-p heads whose -m derivatives enter our -m macro-she families)
    "執": "侵", "合": "侵",
    # 添部 (30): includes 毚 (p. 268) & 尋 (p. 274) & 氾 (p. 275)
    "占": "添", "兼": "添", "僉": "添", "臽": "添", "韱": "添", "奄": "添",
    "圅": "添", "乏": "添", "欠": "添", "氾": "添", "陝": "添", "夾": "添",
    "弇": "添", "染": "添", "毚": "添", "尋": "添",
    # 談部 (32)
    "炎": "談", "監": "談", "詹": "談", "厭": "談", "甘": "談", "斬": "談",
    "𣪏": "談",
}

CHEN_1999_M_PROVENANCE: Dict[str, str] = {
    "今": "1999 p.381 侵部偏旁表; 2005 p.919 侵",
    "冘": "1999 p.381 侵部偏旁表",
    "林": "1999 p.381 侵部偏旁表; 2005 p.919 侵",
    "咸": "1999 p.382 侵部偏旁表; 2005 p.919 侵 (p.920 添亦收咸諴)",
    "甚": "1999 p.381 侵部偏旁表; 2005 p.919 侵",
    "朁": "1999 p.381 侵部偏旁表 fn.6",
    "覃": "1999 p.382 侵部 (2005 p.919 覃/探/貪 in 侵)",
    "音": "1999 p.381 侵部偏旁表; 2005 p.919 侵",
    "任": "1999 p.381 侵部 (2005 p.919 壬任 in 侵)",
    "參": "1999 p.381 侵部偏旁表; 2005 p.919 侵",
    "𥥍": "1999 p.382 fn.1 深/突聲皆在侵部",
    "㸒": "1999 p.381 侵部偏旁表 (淫聲)",
    "凡": "1999 p.381 fn.4 凡聲在侵部 (cf. p.274 凡系歸添; 2005 p.919 凡帆梵 in 侵)",
    "品": "1999 p.382 fn.2 品聲在侵部; 2005 p.919 侵",
    "彡": "1999 p.381 侵部偏旁表",
    "𢆉": "1999 p.381 侵部偏旁表 南聲 (cross-listed p.275/p.382 添; 2005 p.919 南男 in 侵)",
    "𤎭": "1999 p.381 侵部韻字表 廩; 2005 p.919 稟 in 侵",
    "審": "2005 p.919 侵部 (審/瀋); Wang 侵",
    "心": "1999 p.381 侵部偏旁表; 2005 p.919 侵",
    "朕": "1999 p.381 侵; 2005 p.919 侵",
    "酓": "1999 p.382 飲聲在侵部",
    "陰": "1999 p.381 侵部韻字表; 2005 p.919 侵",
    "執": "1999 p.381 緝部偏旁表; 2005 p.919 緝 (mapped to homorganic -m 侵)",
    "合": "1999 p.381 緝部偏旁表; 2005 p.919 緝 (mapped to homorganic -m 侵)",
    "占": "1999 p.274 & p.382 添部偏旁表; 2005 p.920 添",
    "兼": "1999 p.382 添部偏旁表 & 2005 p.920 添 (CROSS-LISTED p.273 談 & p.274 添; tested in ambig_to_tan)",
    "僉": "1999 p.382 添部偏旁表 (CROSS-LISTED p.273 談 & p.274 添; tested in ambig_to_tan)",
    "臽": "1999 p.382 添部偏旁表 & 2005 p.920 添 (CROSS-LISTED p.273 談 & p.274 添; tested in ambig_to_tan)",
    "韱": "1999 p.382 添部 (織/韱聲) & 2005 p.920 添 (纖攕)",
    "奄": "1999 p.269 & p.382 添部; 2005 p.920 添 (淹奄)",
    "圅": "1999 p.269, p.274, p.382 添部 (函/圅聲); 2005 p.920 添",
    "乏": "1999 App. p.274 & Sec.3.3 p.382 帖部 (mapped to -m 添; note 1999 evol. p.540 & 2005 p.920 list 乏法 in 盍)",
    "欠": "1999 p.269, p.275, p.382 添部",
    "氾": "1999 App. p.275 添部 (氾*pjuem->pfjuem; note 1999 evol. p.538 lists 氾 in 侵 & 2005 p.920 lists 氾范範 in 談)",
    "陝": "1999 p.266 夾聲 (陝/峽); homorganic -m 添",
    "夾": "1999 p.274 & p.382 帖部 (mapped to homorganic -m 添)",
    "弇": "1999 p.270 添部對立例 (甘談 vs 弇覃/添)",
    "染": "1999 p.274 & p.382 添部偏旁表",
    "毚": "1999 p.268 明定毚聲歸添部 (短元音ɐ系); p.358 添部韻譜 涵讒",
    "尋": "1999 p.274 添部偏旁表 (尋聲); 2005 p.919 侵部 (侵心尋岑森)",
    "炎": "1999 p.273 & p.383 談部偏旁表; 2005 p.920 談",
    "監": "1999 p.268, p.273, p.383 談部偏旁表; 2005 p.920 談",
    "詹": "1999 p.273 & p.383 談部偏旁表; 2005 p.920 談",
    "厭": "1999 p.273 猒聲/厭聲 & p.383 fn.2 厭聲在談部; 2005 p.920 談",
    "甘": "1999 p.273 & p.383 談部偏旁表; 2005 p.920 談",
    "斬": "1999 p.269, p.273, p.383 談部偏旁表; 2005 p.920 添部例字 (攙摻斬)",
    "𣪏": "1999 p.273 & p.383 fn.5 嚴/敢聲在談部; 2005 p.920 談 (巖嚴)",
}

# Sensitivity variant 1: Shengyunxue (2005) pp. 919-920 shifts relative to 1999:
#   尋: 1999 添 (p.274) -> 2005 侵 (p.919)
#   斬: 1999 談 (p.269,273,383) -> 2005 添 (p.920)
#   氾: 1999 添 (p.275) -> 2005 談 (p.920)
CHEN_2005_VARIANT_M_OVERRIDES: Dict[str, str] = {"尋": "侵", "斬": "添", "氾": "談"}

# Sensitivity variant 2: Moving the 3 heads cross-listed under both 談(p.273) & 添(p.274) to 談
CHEN_1999_AMBIG_TO_TAN_OVERRIDES: Dict[str, str] = {"兼": "談", "臽": "談", "僉": "談"}

CHEN_1999_P_HEADS: Dict[str, str] = {
    # 緝部 (27)
    "合": "緝", "及": "緝", "咠": "緝", "執": "緝", "立": "緝", "沓": "緝",
    "習": "緝", "遝": "緝", "邑": "緝", "集": "緝", "入": "緝", "十": "緝",
    "咸": "緝", "音": "緝",
    # 帖部 (29): includes 劦 (p.272 劦(帖)聲, p.275 協/脅, 2005 p.920 協勰)
    "夾": "帖", "枼": "帖", "疌": "帖", "乏": "帖", "占": "帖", "聶": "帖",
    "燮": "帖", "臿": "帖", "弇": "帖", "𦔮": "帖", "劦": "帖",
    # 盍部 (31)
    "妾": "盍", "甲": "盍", "巤": "盍", "𦐇": "盍", "厭": "盍", "業": "盍",
}

CHEN_1999_P_PROVENANCE: Dict[str, str] = {
    "合": "1999 p.381 緝部偏旁表; 2005 p.919 緝",
    "及": "1999 p.381 緝部偏旁表; 2005 p.919 緝",
    "咠": "2005 p.919 緝部 (咠緝輯)",
    "執": "1999 p.381 緝部偏旁表; 2005 p.919 緝 (執蟄縶)",
    "立": "1999 p.381 緝部偏旁表; 2005 p.919 緝",
    "沓": "1999 p.381 緝部偏旁表; 2005 p.919 緝",
    "習": "1999 p.381 緝部偏旁表; 2005 p.919 緝",
    "遝": "1999 p.381 沓聲/緝部",
    "邑": "1999 p.381 緝部偏旁表; 2005 p.919 緝",
    "集": "1999 p.381 緝部偏旁表; 2005 p.919 緝",
    "入": "1999 p.381 緝部偏旁表; 2005 p.919 緝",
    "十": "1999 p.381 緝部偏旁表; 2005 p.919 緝",
    "咸": "1999 p.382 侵部 (mapped to homorganic -p 緝)",
    "音": "1999 p.381 侵部 (mapped to homorganic -p 緝)",
    "夾": "1999 p.274, p.275, p.382 帖部; 2005 p.919-920 帖",
    "枼": "1999 p.274, p.382 帖部 (葉/枼聲); 2005 p.920 帖",
    "疌": "1999 p.274, p.275, p.382 帖部 (疌/捷); 2005 p.920 帖",
    "乏": "1999 App. p.274, p.275 & Sec.3.3 p.382 帖部 (乏/法聲; note 1999 evol. p.540 & 2005 p.920 list 乏法 in 盍)",
    "占": "1999 p.382 fn.3 怗聲从占聲在帖部; 2005 p.920 帖 (帖坫)",
    "聶": "1999 p.274, p.382 帖部; 2005 p.920 帖 (聶躡懾)",
    "燮": "1999 p.275 帖部 (燮*siep); 2005 p.920 帖",
    "臿": "1999 p.274, p.275 帖部 (臿/插)",
    "弇": "1999 p.270 添部 (mapped to homorganic -p 帖)",
    "𦔮": "1999 p.274 耳聲/帖部; 2005 p.920 帖 (輒耴)",
    "劦": "1999 p.272 明標劦（帖）聲, p.275 協/脅 in 帖; 2005 p.920 協勰 in 帖",
    "妾": "1999 p.274, p.383 盍部; 2005 p.920 盍 (接楫妾)",
    "甲": "1999 p.274, p.275, p.383 盍部; 2005 p.920 盍",
    "巤": "1999 p.274, p.275 盍部 (獵聲); 2005 p.920 盍 (獵鬣蠟)",
    "𦐇": "1999 p.275 盍部 (蹋*dap); 2005 p.920 盍 (蹋)",
    "厭": "1999 p.383 fn.2 壓聲在盍部; 2005 p.920 盍 (壓魘) (note p.275 lists 厭*ʔjiɛp under 帖)",
    "業": "1999 p.274, p.275, p.383 盍部; 2005 p.920 盍",
}

CHEN_2005_VARIANT_P_OVERRIDES: Dict[str, str] = {"乏": "盍"}

# ---------------------------------------------------------------------------
# Primary-source Shijing singleton assignments for Chen Xinxiong (1999)
# Every single non-family Shijing character in {-m, -p} has a documented label
# directly from 《古音研究》(1999) pp. 274, 357-358, 381-383, 463-464 — ZERO
# model-inferred singletons!
# ---------------------------------------------------------------------------

CHEN_1999_SHIJING_SINGLETONS: Dict[str, Tuple[str, str]] = {
    # -m singletons (15 unique chars across all 3 Shijing modes)
    "三": ("侵", "1999 p.357 侵部韻譜 三今; p.381 侵部韻字表/三聲"),
    "寢": ("侵", "1999 p.357 侵部韻譜 寢興夢; p.381 侵部韻字表"),
    "琛": ("侵", "1999 p.358 侵部韻譜 林音琛金; p.381 侵部韻字表"),
    "琴": ("侵", "1999 p.357 侵部韻譜; p.381 侵部韻字表/琴聲"),
    "男": ("侵", "1999 p.357 侵部韻譜 音男; p.381 侵部韻字表/男聲"),
    "衿": ("侵", "1999 p.357 侵部韻譜 衿心音; p.381 侵部韻字表"),
    "駸": ("侵", "1999 p.357 侵部韻譜 駸諗; p.381 侵部韻字表"),
    "玷": ("添", "1999 p.358 添盍合韻 玷業貶 (占聲 p.274 添)"),
    "貶": ("添", "1999 p.274 添部 貶聲; p.358 添盍合韻 玷業貶"),
    "菡": ("添", "inherited via 函聲 (1999 pp.274, 382 添部; 菡从函聲)"),
    "擔": ("談", "1999 p.541 談部演變表 am->ɑm 擔; 2005 p.920 談部 擔"),
    "敢": ("談", "1999 p.358 談部韻譜 檻菼敢; p.383 談部韻字表/敢聲"),
    "菼": ("談", "1999 p.358 談部韻譜 檻菼敢 (炎聲 p.383 談)"),
    "萏": ("添", "1999 printed p.473/PDF p.488 侵添/添談旁轉 明標 萏(添)、儼(談); PDF p.264 載 臽聲 萏（徒感切，《廣韻》感韻）"),
    "餤": ("談", "1999 p.343/PDF p.358 談部韻譜 甘餤; p.383 談部韻字表"),
    # -p singletons (2 unique chars)
    "軜": ("緝", "1999 p.381 fn.2 軜在緝部"),
    "隰": ("緝", "1999 p.342/PDF p.357 緝部韻譜 隰及; p.381 fn.3 隰在緝部"),
}

# Stanzas explicitly listed by Chen Xinxiong (1999 printed pp. 342-343 / PDF pp. 357-358) as cross-group 合韻
# Verified directly against the scanned PDF pages (preserving Chen's printed graph 怗 for 帖 and 反白 characters).
CHEN_1999_DOCUMENTED_HEYUN: Dict[str, str] = {
    "145.3.a": "Chen 1999 p.343/PDF p.358 侵添談合韻 & p.473/PDF p.488: 萏(添) 儼(談) 枕(侵) [澤陂三章]",
    "145.3": "Chen 1999 p.343/PDF p.358 侵添談合韻 & p.473/PDF p.488: 萏(添) 儼(談) 枕(侵) [澤陂三章; 王力1980同不收菡]",
    "265.3.a": "Chen 1999 p.343/PDF p.358 添盍合韻: 玷(添) 業(盍) 貶(添) [召旻三章; -m filter retains 玷/貶]",
    "265.3": "Chen 1999 p.343/PDF p.358 添盍合韻: 玷(添) 業(盍) 貶(添) [召旻三章; -m filter retains 玷/貶]",
    "60.2.a": "Chen 1999 p.343/PDF p.358 怗盍合韻: 葉(帖) 韘(帖) 韘(帖) 甲(盍) [芄蘭二章; -p filter retains 葉/甲]",
    "60.3": "Chen 1999 p.343/PDF p.358 怗盍合韻: 葉(帖) 韘(帖) 韘(帖) 甲(盍) [芄蘭二章; 王力1980同 -> mono 葉/甲]",
    "167.4.c": "Chen 1999 p.343/PDF p.358 怗盍合韻: 業(盍) 捷(帖) [采薇四章]",
    "167.13": "Chen 1999 p.343/PDF p.358 怗盍合韻: 業(盍) 捷(帖) [采薇四章; 王力1980 業捷]",
    "260.7.a": "Chen 1999 p.342/PDF p.357 緝怗盍合韻: 業(盍) 捷(帖) 及(緝) [烝民七章]",
    "260.11": "Chen 1999 p.342/PDF p.357 緝怗盍合韻: 業(盍) 捷(帖) 及(緝) [烝民七章; 王力1980 業捷及]",
    "304.7.a": "Chen 1999 p.343/PDF p.358 怗盍合韻: 葉(帖) 業(盍) [長發七章]",
    "304.7": "Chen 1999 p.343/PDF p.358 怗盍合韻: 葉(帖) 業(盍) [長發七章; 王力1980 葉業 (盍部)]",
}


def _adjusted_rand_index(labels_true: Sequence[int], labels_pred: Sequence[int]) -> float:
    """Exact Adjusted Rand Index (Hubert & Arabie 1985) without external sklearn dependency."""
    n = len(labels_true)
    if n < 2:
        return 0.0
    t_vals = sorted(set(labels_true))
    p_vals = sorted(set(labels_pred))
    t_map = {v: i for i, v in enumerate(t_vals)}
    p_map = {v: i for i, v in enumerate(p_vals)}
    cont = np.zeros((len(t_vals), len(p_vals)), dtype=int)
    for lt, lp in zip(labels_true, labels_pred):
        cont[t_map[lt], p_map[lp]] += 1

    def comb2(arr):
        return np.sum(arr * (arr - 1) // 2)

    sum_comb_c = float(comb2(cont))
    sum_comb_a = float(comb2(cont.sum(axis=1)))
    sum_comb_b = float(comb2(cont.sum(axis=0)))
    total_comb = float(n * (n - 1) // 2)
    expected = (sum_comb_a * sum_comb_b) / total_comb if total_comb > 0 else 0.0
    max_idx = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_idx - expected
    return round(float((sum_comb_c - expected) / denom) if abs(denom) > 1e-12 else 0.0, 4)


def _supervised_sdm_fit(
    X: np.ndarray,
    z: np.ndarray,
    K: int,
    kappa_bounds: Tuple[float, float] = (0.15, 25.0),
) -> dict:
    """Exact box-constrained MLE for Supervised Shared-Kappa DM given FIXED labels z in 0..K-1.

    Evaluates exact ordered-sequence marginal log-likelihood sum_s log P(r_s | z_s; kappa, mu).
    Parameters: 1 shared kappa + K*(R-1) cluster rime profiles = K*(R-1) + 1 (labels z are fixed!).
    """
    X = np.asarray(X, dtype=float)
    z = np.asarray(z, dtype=int)
    S, R = X.shape
    n_s = X.sum(axis=1)
    lk_lo, lk_hi = float(np.log(kappa_bounds[0])), float(np.log(kappa_bounds[1]))

    def val_grad(theta: np.ndarray) -> Tuple[float, np.ndarray]:
        kappa = float(np.exp(theta[0]))
        mu_free = theta[1:].reshape(K, R - 1)
        mu_logits = np.concatenate([np.zeros((K, 1)), mu_free], axis=1)
        mu = np.exp(mu_logits - logsumexp(mu_logits, axis=1, keepdims=True))
        alpha = kappa * mu  # (K, R)
        a_s = alpha[z]      # (S, R)

        ll = float(
            np.sum(gammaln(kappa) - gammaln(n_s + kappa))
            + np.sum(gammaln(X + a_s) - gammaln(a_s))
        )
        d_a0 = digamma(kappa) - digamma(n_s + kappa)  # (S,)
        d_a_sr = d_a0[:, None] + digamma(X + a_s) - digamma(a_s)  # (S, R)
        g_alpha = np.zeros((K, R), dtype=float)
        for k in range(K):
            mask_k = (z == k)
            if mask_k.any():
                g_alpha[k] = d_a_sr[mask_k].sum(axis=0)
        g_k_per_c = np.sum(g_alpha * alpha, axis=1)
        g_log_kappa = np.array([float(g_k_per_c.sum())])
        g_mu_logits = alpha * g_alpha - mu * g_k_per_c[:, None]
        grad = np.concatenate([g_log_kappa, g_mu_logits[:, 1:].ravel()])
        return -ll, -grad

    init_mu = np.zeros((K, R), dtype=float)
    for k in range(K):
        mk = (z == k)
        cnt = X[mk].sum(axis=0) + 0.5 if mk.any() else np.ones(R)
        init_mu[k] = cnt / cnt.sum()
    lp = np.log(init_mu)
    mu0 = np.clip((lp[:, 1:] - lp[:, :1]).ravel(), -8.0, 8.0)

    bounds = [(lk_lo, lk_hi)] + [(-10.0, 10.0)] * (K * (R - 1))
    best_obj, best_th = np.inf, None
    for k_init in [0.5, 1.5, -0.5]:
        x0 = np.concatenate([[k_init], mu0])
        res = minimize(val_grad, x0, method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 300, "ftol": 1e-11})
        if np.isfinite(res.fun) and res.fun < best_obj:
            best_obj = float(res.fun)
            best_th = res.x.copy()

    kappa = float(np.exp(best_th[0]))
    mu_logits = np.concatenate([np.zeros((K, 1)), best_th[1:].reshape(K, R - 1)], axis=1)
    mu = np.exp(mu_logits - logsumexp(mu_logits, axis=1, keepdims=True))
    ll = -best_obj
    n_params = 1 + K * (R - 1)
    return {
        "K": K,
        "ll": ll,
        "n_params": n_params,
        "bic_series": float(-2.0 * ll + n_params * np.log(max(S, 1))),
        "bic_tokens": float(-2.0 * ll + n_params * np.log(max(int(X.sum()), 1))),
        "kappa": kappa,
        "mu": mu,
    }


def _supervised_sdm_score(fit: dict, X: np.ndarray, z: np.ndarray) -> float:
    X = np.asarray(X, dtype=float)
    z = np.asarray(z, dtype=int)
    n_s = X.sum(axis=1)
    kappa = fit["kappa"]
    a_s = kappa * fit["mu"][z]
    return float(
        np.sum(gammaln(kappa) - gammaln(n_s + kappa))
        + np.sum(gammaln(X + a_s) - gammaln(a_s))
    )


def _supervised_sdm_cv(X: np.ndarray, z: np.ndarray, K: int, n_folds: int = 5, seed: int = 42) -> float:
    folds = _make_folds(len(X), n_folds=n_folds, seed=seed)
    cv_ll = 0.0
    for tr, va in folds:
        f = _supervised_sdm_fit(X[tr], z[tr], K)
        cv_ll += _supervised_sdm_score(f, X[va], z[va])
    return float(cv_ll)


def _map_wangli_label(ch: str, coda: str, audit_labels: dict) -> Tuple[Optional[str], str]:
    g0, g1 = ("侵", "談") if coda == "-m" else ("緝", "葉")
    alias = {"緝": "侵", "葉": "談"} if coda == "-m" else {"侵": "緝", "談": "葉"}
    lab = audit_labels.get(ch, {})
    for src_key in ("wl_002", "wl_sw"):
        raw = lab.get(src_key) or ""
        parts = [p for p in raw.split("/") if p]
        mapped = [p if p in {g0, g1} else alias.get(p) for p in parts]
        mapped = [p for p in mapped if p in {g0, g1}]
        if mapped:
            return mapped[0], ("002_wangli" if src_key == "wl_002" else "wl_sw")
    return None, ""


def _get_wangli_family_labels(ds: FamilyDataset, coda: str, audit_labels: dict) -> Tuple[List[str], List[str]]:
    """Assign each family to Wang Li's 2-group system (侵/談 for -m; 緝/葉 for -p) from 002/wl_sw."""
    g0, g1 = ("侵", "談") if coda == "-m" else ("緝", "葉")
    labels = []
    notes = []
    for rep in ds.family_reps:
        m, _ = _map_wangli_label(rep, coda, audit_labels)
        if m is not None:
            labels.append(m)
        elif rep == "𣪏":  # 嚴 phonetic head -> 談部
            labels.append(g1)
            notes.append(f"{rep}: mapped to {g1} via descendant 嚴 (002: 嚴=談)")
        elif rep == "酓":  # 飲/酓 -> 侵部
            labels.append(g0)
            notes.append(f"{rep}: mapped to {g0} via descendant 飲 (002: 飲=侵)")
        else:
            raise ValueError(f"Unmapped Wang Li family head: {rep}")
    return labels, notes


def run_confirmatory_for_coda(
    battle_name: str,
    coda: str,
    ds: FamilyDataset,
    chen_head_map: Dict[str, str],
    chen_prov_map: Dict[str, str],
    gy,
    edges,
    audit_labels: dict,
    n_perm: int = 1000,
    seed: int = 2026,
    chen_overrides: Optional[Dict[str, str]] = None,
    singleton_overrides: Optional[Dict[str, str]] = None,
    run_blind_audit: bool = True,
) -> dict:
    X = ds.counts_sr.astype(float)
    S, R = X.shape
    cmap = dict(chen_head_map)
    if chen_overrides:
        cmap.update(chen_overrides)

    # 1. Explicit Wang Li (K=2) and Chen Xinxiong (K=3) family label vectors
    wl_names, wl_notes = _get_wangli_family_labels(ds, coda, audit_labels)
    wl_vocab = ["侵", "談"] if coda == "-m" else ["緝", "葉"]
    z_wl = np.array([wl_vocab.index(x) for x in wl_names], dtype=int)

    ch_vocab = ["侵", "添", "談"] if coda == "-m" else ["緝", "帖", "盍"]
    ch_names = []
    ch_missing = []
    for rep in ds.family_reps:
        if rep in cmap:
            ch_names.append(cmap[rep])
        else:
            ch_missing.append(rep)
    assert not ch_missing, f"Unmapped Chen heads in {battle_name}: {ch_missing}"
    z_ch = np.array([ch_vocab.index(x) for x in ch_names], dtype=int)

    # Nested 2-group merger of Chen's table (侵 vs [添+談], 緝 vs [帖+盍])
    z_ch_merged = np.where(z_ch == 0, 0, 1)

    # 2. Supervised SDM comparison on Shuowen x Guangyun
    fit_k1 = _supervised_sdm_fit(X, np.zeros(S, dtype=int), 1)
    fit_wl = _supervised_sdm_fit(X, z_wl, 2)
    fit_ch_merged = _supervised_sdm_fit(X, z_ch_merged, 2)
    fit_ch = _supervised_sdm_fit(X, z_ch, 3)

    cv_k1 = _supervised_sdm_cv(X, np.zeros(S, dtype=int), 1)
    cv_wl = _supervised_sdm_cv(X, z_wl, 2)
    cv_ch_merged = _supervised_sdm_cv(X, z_ch_merged, 2)
    cv_ch = _supervised_sdm_cv(X, z_ch, 3)

    # 3. Monte Carlo Within-Xian Whole-Family Label-Permutation LRT
    #    Measures non-random alignment between Chen's published table and Guangyun reflexes
    #    inside Xian-she while preserving 100% of within-family overdispersion.
    obs_lrt_chen_vs_merged = max(0.0, 2.0 * (fit_ch["ll"] - fit_ch_merged["ll"]))
    obs_lrt_chen_vs_wl = 2.0 * (fit_ch["ll"] - fit_wl["ll"])

    xian_idx = np.where(z_ch > 0)[0]
    xian_labels = z_ch[xian_idx].copy()
    rng = np.random.default_rng(seed)
    perm_lrts = np.zeros(n_perm, dtype=float)
    for b in range(n_perm):
        z_perm = z_ch.copy()
        z_perm[xian_idx] = rng.permutation(xian_labels)
        fb = _supervised_sdm_fit(X, z_perm, 3)
        perm_lrts[b] = max(0.0, 2.0 * (fb["ll"] - fit_ch_merged["ll"]))
    exc = int(np.sum(perm_lrts >= obs_lrt_chen_vs_merged - 1e-9))
    p_perm_chen = float((1 + exc) / (n_perm + 1))
    lo_ci = 0.0 if exc == 0 else float(beta_dist.ppf(0.025, exc, n_perm - exc + 1))
    hi_ci = 1.0 if exc == n_perm else float(beta_dist.ppf(0.975, exc + 1, n_perm - exc))

    # 4. Direct Evaluation on Shijing using 100% PRIMARY-SOURCE scholar labels
    #    (ZERO model-inferred singletons! Every family-linked char uses the scholar's
    #    family label; every singleton uses the scholar's documented character label.)
    sj_eval = {}
    singleton_ledger_global: Dict[str, dict] = {}
    for smode, dedup, skey in [
        ("strict_primary", False, "strict_primary"),
        ("strict_primary", True, "strict_primary_dedup_types"),
        ("inclusive_alt", False, "inclusive_alt"),
        ("baxter1992_raw", False, "baxter1992_raw"),
        ("wangli1980_yundu", False, "wangli1980_yundu"),
        ("wangli1980_yundu", True, "wangli1980_yundu_dedup"),
    ]:
        stanzas, char_to_fam, mono = _build_shijing_stanzas_for_dataset(
            ds, gy, edges, {"深", "咸"}, smode, dedup_within_stanza=dedup
        )

        def assign_chars_primary_source(
            scholar: str,
            z_fam: np.ndarray,
            vocab: Sequence[str],
            char_overrides: Optional[Dict[str, str]] = None,
        ) -> Tuple[Dict[str, int], int, int, int]:
            cc: Dict[str, int] = {}
            n_fam_tok = 0
            n_sing_doc_tok = 0
            n_sing_fallback = 0
            for _, chars in stanzas:
                for ch in chars:
                    fidx = char_to_fam.get(ch, -1)
                    if fidx >= 0:
                        n_fam_tok += 1
                        if char_overrides and ch in char_overrides:
                            cc[ch] = vocab.index(char_overrides[ch])
                        else:
                            cc[ch] = int(z_fam[fidx])
                    else:
                        n_sing_doc_tok += 1
                        if ch not in cc:
                            if scholar == "wang":
                                lab, wsrc = _map_wangli_label(ch, coda, audit_labels)
                                assert lab is not None, f"Missing Wang Li primary label for Shijing singleton {ch}"
                                cc[ch] = vocab.index(lab)
                                singleton_ledger_global.setdefault(ch, {})["wang_li"] = lab
                                singleton_ledger_global[ch]["wang_source"] = wsrc
                            elif scholar in {"chen", "chen_merged"}:
                                assert ch in CHEN_1999_SHIJING_SINGLETONS, f"Missing Chen 1999 primary label for Shijing singleton {ch}"
                                ch_lab, ch_src = CHEN_1999_SHIJING_SINGLETONS[ch]
                                if char_overrides and ch in char_overrides:
                                    ch_lab = char_overrides[ch]
                                elif singleton_overrides and ch in singleton_overrides:
                                    ch_lab = singleton_overrides[ch]
                                if scholar == "chen":
                                    cc[ch] = ch_vocab.index(ch_lab)
                                else:
                                    cc[ch] = 0 if ch_lab in {"侵", "緝"} else 1
                                singleton_ledger_global.setdefault(ch, {})["chen_1999"] = CHEN_1999_SHIJING_SINGLETONS[ch][0]
                                singleton_ledger_global[ch]["chen_source"] = ch_src
                                singleton_ledger_global[ch]["mc_rime"] = mono[ch].base_rime
                            else:
                                raise ValueError(scholar)
            return cc, n_fam_tok, n_sing_doc_tok, n_sing_fallback

        cc_k1 = {ch: 0 for _, chars in stanzas for ch in chars}
        cc_wl, n_ft_w, n_st_w, n_fb_w = assign_chars_primary_source("wang", z_wl, wl_vocab)
        cc_cm, _, _, _ = assign_chars_primary_source("chen_merged", z_ch_merged, ["侵/緝", "咸"])
        cc_ch, n_ft_c, n_st_c, n_fb_c = assign_chars_primary_source("chen", z_ch, ch_vocab)
        assert n_fb_w == 0 and n_fb_c == 0, "Expected zero model-imputed Shijing singletons!"

        sj_k1 = shijing_block_loglik(stanzas, cc_k1, 1)
        sj_wl = shijing_block_loglik(stanzas, cc_wl, 2)
        sj_cm = shijing_block_loglik(stanzas, cc_cm, 2)
        sj_ch = shijing_block_loglik(stanzas, cc_ch, 3)

        # Sensitivity for -m: moving 萏 (from 臽聲, p.264) to 談 alongside Appendix p.273
        # cross-listing of 臽 under 談 (primary Chen 1999 printed p.473/PDF p.488 explicitly
        # gives 萏=添 and 儼=談, fully consistent with 嚴聲=談 on pp.383 & 541).
        dan_override_info = None
        if coda == "-m":
            cc_ch_dan, _, _, _ = assign_chars_primary_source("chen", z_ch, ch_vocab, char_overrides={"萏": "談"})
            sj_ch_dan = shijing_block_loglik(stanzas, cc_ch_dan, 3)
            pb_wl_vs_ch_dan = poem_bootstrap_delta_ll(stanzas, sj_wl["stanza_lls"], sj_ch_dan["stanza_lls"], B=1000, seed=42)
            dan_override_info = {
                "override": {"萏": "談 (following Appendix p.273 cross-listing of 臽聲 under 談)"},
                "ll": round(sj_ch_dan["ll"], 4),
                "bic": round(sj_ch_dan["bic"], 4),
                "purity": sj_ch_dan["stanza_purity"],
                "eps": sj_ch_dan["eps"],
                "impure_count": sj_ch_dan["impure_stanza_count"],
                "poem_boot_wang_minus_chen": pb_wl_vs_ch_dan,
            }

        # Annotate Chen's impure stanzas with explicit Chen 1999 p.342-343/PDF p.357-358 合韻 documentation
        for item in sj_ch["impure_stanzas"]:
            item["chen_1999_heyun_note"] = CHEN_1999_DOCUMENTED_HEYUN.get(item["stanza"], "Not explicitly listed in pp.342-343/PDF pp.357-358 合韻譜")

        pb_wl_vs_ch = poem_bootstrap_delta_ll(stanzas, sj_wl["stanza_lls"], sj_ch["stanza_lls"], B=1000, seed=42)
        pb_cm_vs_ch = poem_bootstrap_delta_ll(stanzas, sj_cm["stanza_lls"], sj_ch["stanza_lls"], B=1000, seed=42)

        sj_eval[skey] = {
            "n_stanzas": sj_k1["n_stanzas"],
            "n_tokens": sj_k1["n_tokens"],
            "family_linked_tokens": n_ft_c,
            "documented_singleton_tokens": n_st_c,
            "model_imputed_singleton_tokens": 0,
            "k1_null": {"ll": round(sj_k1["ll"], 4), "bic": round(sj_k1["bic"], 4)},
            "wang_li_k2": {
                "ll": round(sj_wl["ll"], 4), "bic": round(sj_wl["bic"], 4),
                "purity": sj_wl["stanza_purity"], "eps": sj_wl["eps"],
                "impure_count": sj_wl["impure_stanza_count"], "impure_stanzas": sj_wl["impure_stanzas"],
            },
            "chen_merged_k2": {
                "ll": round(sj_cm["ll"], 4), "bic": round(sj_cm["bic"], 4),
                "purity": sj_cm["stanza_purity"], "eps": sj_cm["eps"],
                "impure_count": sj_cm["impure_stanza_count"],
            },
            "chen_xinxiong_k3": {
                "ll": round(sj_ch["ll"], 4), "bic": round(sj_ch["bic"], 4),
                "purity": sj_ch["stanza_purity"], "eps": sj_ch["eps"],
                "impure_count": sj_ch["impure_stanza_count"], "impure_stanzas": sj_ch["impure_stanzas"],
            },
            "chen_xinxiong_k3_dan_to_tan": dan_override_info,
            "poem_boot_wang_minus_chen": pb_wl_vs_ch,
            "poem_boot_chen_merged_minus_chen_k3": pb_cm_vs_ch,
        }

    # 5. Blind-vs-Scholar Alignment Audit (Model A K=3 & SDM K=3 vs Chen's exact 1999 table)
    alignment = None
    z_ma3 = None
    z_sdm3 = None
    if run_blind_audit:
        fit_ma3 = fit_model_a(ds, 3, feature_names=("kaihe", "div3", "div2"), use_place_mask=True, n_restarts=8, seed=42)
        fit_sdm3 = fit_sdm_mixture(ds, 3, n_restarts=8, seed=42)
        z_ma3 = np.argmax(fit_ma3.responsibilities, axis=1)
        z_sdm3 = np.argmax(fit_sdm3.responsibilities, axis=1)

        def confusion_dict(z_pred: np.ndarray) -> dict:
            tab = {}
            for ci, cname in enumerate(ch_vocab):
                row = {}
                for k in range(3):
                    members = [ds.family_reps[i] for i in range(S) if z_ch[i] == ci and z_pred[i] == k]
                    row[f"cluster_{k}"] = {"count": len(members), "heads": members}
                tab[cname] = row
            return tab

        alignment = {
            "model_a_k3_vs_chen_ari": _adjusted_rand_index(z_ch, z_ma3),
            "sdm_k3_vs_chen_ari": _adjusted_rand_index(z_ch, z_sdm3),
            "model_a_k3_vs_wang_k2_ari": _adjusted_rand_index(z_wl, z_ma3),
            "model_a_k3_confusion": confusion_dict(z_ma3),
            "sdm_k3_confusion": confusion_dict(z_sdm3),
        }

    family_table = [
        {
            "rep": ds.family_reps[i],
            "n_tokens": int(X[i].sum()),
            "wang_li_k2": wl_names[i],
            "chen_label": ch_names[i],
            "chen_provenance": chen_prov_map.get(ds.family_reps[i], ""),
            "override_applied": bool(chen_overrides and ds.family_reps[i] in chen_overrides),
            "blind_model_a_k3": int(z_ma3[i]) if z_ma3 is not None else None,
            "blind_sdm_k3": int(z_sdm3[i]) if z_sdm3 is not None else None,
            "rimes": {ds.rimes[r]: int(X[i, r]) for r in range(R) if X[i, r] > 0},
        }
        for i in range(S)
    ]

    return {
        "battle": battle_name,
        "S": S,
        "N": int(X.sum()),
        "group_counts_wang_k2": dict(Counter(wl_names)),
        "group_counts_chen_k3": dict(Counter(ch_names)),
        "wang_notes": wl_notes,
        "chen_overrides": chen_overrides or {},
        "shuowen_supervised_sdm": {
            "k1_null": {"ll": round(fit_k1["ll"], 3), "bic_s": round(fit_k1["bic_series"], 2), "cv_ll": round(cv_k1, 3), "kappa": round(fit_k1["kappa"], 3)},
            "wang_li_k2": {"ll": round(fit_wl["ll"], 3), "bic_s": round(fit_wl["bic_series"], 2), "cv_ll": round(cv_wl, 3), "kappa": round(fit_wl["kappa"], 3)},
            "chen_merged_k2": {"ll": round(fit_ch_merged["ll"], 3), "bic_s": round(fit_ch_merged["bic_series"], 2), "cv_ll": round(cv_ch_merged, 3), "kappa": round(fit_ch_merged["kappa"], 3)},
            "chen_xinxiong_k3": {"ll": round(fit_ch["ll"], 3), "bic_s": round(fit_ch["bic_series"], 2), "cv_ll": round(cv_ch, 3), "kappa": round(fit_ch["kappa"], 3)},
            "lrt_chen_k3_vs_chen_merged_k2": round(obs_lrt_chen_vs_merged, 3),
            "lrt_chen_k3_vs_wang_k2": round(obs_lrt_chen_vs_wl, 3),
            "perm_null_median": round(float(np.median(perm_lrts)), 3),
            "perm_null_q95": round(float(np.quantile(perm_lrts, 0.95)), 3),
            "perm_exceedances": exc,
            "n_perm": n_perm,
            "perm_p_value": round(p_perm_chen, 4),
            "perm_p_ci95": [round(lo_ci, 4), round(hi_ci, 4)],
        },
        "shijing_direct_evaluation": sj_eval,
        "shijing_singleton_provenance": singleton_ledger_global,
        "blind_vs_chen_alignment": alignment,
        "family_assignment_table": family_table,
    }


def main() -> None:
    t0 = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    gy = load_guangyun()
    edges, _ = load_shuowen_xiesheng(exclude_xinfu=True)
    audit_labels = load_audit_labels()
    tb = build_track_b_benchmarks(gy, edges)

    res_m = run_confirmatory_for_coda(
        "CORE_深咸阳声(-m) [Chen 1999 primary]", "-m", tb["CORE_深咸阳声(-m)"],
        CHEN_1999_M_HEADS, CHEN_1999_M_PROVENANCE, gy, edges, audit_labels,
        n_perm=1000, run_blind_audit=True,
    )
    res_m_2005 = run_confirmatory_for_coda(
        "CORE_深咸阳声(-m) [Shengyunxue 2005 variant: 尋->侵, 斬->添, 氾->談]", "-m", tb["CORE_深咸阳声(-m)"],
        CHEN_1999_M_HEADS, CHEN_1999_M_PROVENANCE, gy, edges, audit_labels,
        n_perm=500, chen_overrides=CHEN_2005_VARIANT_M_OVERRIDES, run_blind_audit=False,
    )
    res_m_ambig = run_confirmatory_for_coda(
        "CORE_深咸阳声(-m) [1999 Appendix cross-listed 兼/臽(含萏)/僉 -> 談]", "-m", tb["CORE_深咸阳声(-m)"],
        CHEN_1999_M_HEADS, CHEN_1999_M_PROVENANCE, gy, edges, audit_labels,
        n_perm=500, chen_overrides=CHEN_1999_AMBIG_TO_TAN_OVERRIDES, singleton_overrides={"萏": "談"}, run_blind_audit=False,
    )
    res_p = run_confirmatory_for_coda(
        "CORE_深咸入声(-p) [Chen 1999 primary]", "-p", tb["CORE_深咸入声(-p)"],
        CHEN_1999_P_HEADS, CHEN_1999_P_PROVENANCE, gy, edges, audit_labels,
        n_perm=1000, run_blind_audit=True,
    )
    res_p_2005 = run_confirmatory_for_coda(
        "CORE_深咸入声(-p) [Shengyunxue 2005 variant: 乏->盍]", "-p", tb["CORE_深咸入声(-p)"],
        CHEN_1999_P_HEADS, CHEN_1999_P_PROVENANCE, gy, edges, audit_labels,
        n_perm=500, chen_overrides=CHEN_2005_VARIANT_P_OVERRIDES, run_blind_audit=False,
    )

    out = {
        "m_chen1999": res_m,
        "m_chen2005_variant": res_m_2005,
        "m_chen1999_ambig_to_tan": res_m_ambig,
        "p_chen1999": res_p,
        "p_chen2005_variant": res_p_2005,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (OUTPUT_DIR / "confirmatory_scholars.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    md = [
        "# 验证性学派归字对比：王力 ($K=2$) vs. 陈新雄《古音研究》(1999, $K=3$)",
        "",
        "> **说明**：全部《说文》声首与《诗经》孤字均严格依据一手原典（王力 `002 先秦_王力系統.xlsx`；陈新雄 1999《古音研究》附录 PDF pp. 268, 272–275、第 3.3 节偏旁表 pp. 381–383、韵谱印刷 pp. 342–343 / PDF pp. 357–358、旁转印刷 p. 473 / PDF p. 488 及演变表 pp. 538–541，兼验 2005《聲韻學》pp. 919–920），**零模型推算孤字**。经原书扫描页核对，陈 1999 印刷 p. 473 / PDF p. 488 明确以**萏归添、儼归談**（与所核 PDF pp. 383、488、541 三处的 `嚴聲=談`、`儼=談` 归部完全一致，在此三处间无内部冲突；PDF p. 264 另载 `萏` 属 `臽聲`、`徒感切`、《廣韻》感韻）；并在敏感性规格中同步测试将附录跨列的 `兼/臽（含萏）/僉` 改归 `談` 的结果。咸摄内蒙特卡洛整家族置换检验（主规格 $B=1,000$，敏感性规格 $B=500$）衡量原表与《广韵》反射分布的非随机关联；《诗经》评分定位为**跨语料一致性检验**。",
        "",
        "## 1. 《说文》×《广韵》有监督 Shared-$\\kappa$ DM 检验（含咸摄内整家族蒙特卡洛置换：主表 $B=1,000$ / 敏感性 $B=500$）",
        "",
        "| 战场 | 方案 | 家族分配 | Supervised LL | `BIC_S` | 5-Fold `CV_LL` | $\\hat\\kappa$ | 咸摄内置换 $2\\Delta\\text{LL}$ ($q_{95}$, **$p$**) |",
        "|---|---|---|---:|---:|---:|---:|---|",
    ]
    for label, blk in [
        ("-m (陈1999主表)", res_m),
        ("-m (陈2005: 尋→侵,斬→添,氾→談)", res_m_2005),
        ("-m (1999跨列 兼臽僉→談)", res_m_ambig),
        ("-p (陈1999主表)", res_p),
        ("-p (陈2005: 乏→盍)", res_p_2005),
    ]:
        s = blk["shuowen_supervised_sdm"]
        if "主表" in label:
            md.append(f"| `{label}` | K=1 Null | all | {s['k1_null']['ll']:.2f} | {s['k1_null']['bic_s']:.2f} | {s['k1_null']['cv_ll']:.2f} | {s['k1_null']['kappa']} | — |")
            md.append(f"| `{label}` | 王力 K=2 | `{blk['group_counts_wang_k2']}` | {s['wang_li_k2']['ll']:.2f} | {s['wang_li_k2']['bic_s']:.2f} | {s['wang_li_k2']['cv_ll']:.2f} | {s['wang_li_k2']['kappa']} | — |")
        md.append(f"| `{label}` | 陈合并 K=2 | 侵/緝 vs 咸 | {s['chen_merged_k2']['ll']:.2f} | {s['chen_merged_k2']['bic_s']:.2f} | {s['chen_merged_k2']['cv_ll']:.2f} | {s['chen_merged_k2']['kappa']} | — |")
        md.append(
            f"| `{label}` | **陈新雄 K=3** | `{blk['group_counts_chen_k3']}` | **{s['chen_xinxiong_k3']['ll']:.2f}** | "
            f"**{s['chen_xinxiong_k3']['bic_s']:.2f}** | **{s['chen_xinxiong_k3']['cv_ll']:.2f}** | {s['chen_xinxiong_k3']['kappa']} | "
            f"**{s['lrt_chen_k3_vs_chen_merged_k2']:.2f}** ($q_{{95}}={s['perm_null_q95']:.2f}$, **$p={s['perm_p_value']:.4f}$**) |"
        )

    md += ["", "## 2. 《诗经》跨语料一致性直接对比（100% 原典归字，零模型补定孤字）", ""]
    for label, blk in [("-m (陈1999主表)", res_m), ("-m (陈2005异本)", res_m_2005), ("-m (1999跨列 兼臽僉→談)", res_m_ambig), ("-p (陈1999主表)", res_p), ("-p (陈2005: 乏→盍)", res_p_2005)]:
        md.append(f"### {label}")
        md.append("| 口径 | 韵段/字 (家族/原典孤字/推算) | 王力 K=2 LL / BIC (纯度) | 陈新雄 K=3 LL / BIC (纯度) | 诗篇级 $\\Delta\\text{LL}(\\text{王}-\\text{陈})$ (95% CI) |")
        md.append("|---|---|---|---|---|")
        for skey in ["strict_primary", "strict_primary_dedup_types", "inclusive_alt", "baxter1992_raw", "wangli1980_yundu", "wangli1980_yundu_dedup"]:
            d = blk["shijing_direct_evaluation"][skey]
            w = d["wang_li_k2"]
            c = d["chen_xinxiong_k3"]
            pb = d["poem_boot_wang_minus_chen"]
            w_bic = f"**{w['bic']:.2f}**" if w["bic"] <= c["bic"] else f"{w['bic']:.2f}"
            c_bic = f"**{c['bic']:.2f}**" if c["bic"] < w["bic"] else f"{c['bic']:.2f}"
            md.append(
                f"| `{skey}` | {d['n_stanzas']}/{d['n_tokens']} ({d['family_linked_tokens']}/{d['documented_singleton_tokens']}/{d['model_imputed_singleton_tokens']}) | "
                f"{w['ll']:.2f} / {w_bic} ({w['purity']*100:.1f}%) | "
                f"{c['ll']:.2f} / {c_bic} ({c['purity']*100:.1f}%) | "
                f"{pb['obs_delta_ll']:+.2f} {pb['boot_ci95']} |"
            )
            if d.get("chen_xinxiong_k3_dan_to_tan") and label == "-m (陈1999主表)":
                cd = d["chen_xinxiong_k3_dan_to_tan"]
                pbd = cd["poem_boot_wang_minus_chen"]
                wd_bic = f"**{w['bic']:.2f}**" if w["bic"] <= cd["bic"] else f"{w['bic']:.2f}"
                cd_bic = f"**{cd['bic']:.2f}**" if cd["bic"] < w["bic"] else f"{cd['bic']:.2f}"
                md.append(
                    f"| `{skey}` *(萏→談 依附录臽跨列)* | 同上 | {w['ll']:.2f} / {wd_bic} ({w['purity']*100:.1f}%) | "
                    f"{cd['ll']:.2f} / {cd_bic} ({cd['purity']*100:.1f}%) | "
                    f"{pbd['obs_delta_ll']:+.2f} {pbd['boot_ci95']} |"
                )
        md.append("")

    md += ["## 3. 盲聚类与陈新雄 1999 主表一致性核查（ARI 与混淆账本）", ""]
    for label, blk in [("-m (陈1999主表)", res_m), ("-p (陈1999主表)", res_p)]:
        al = blk["blind_vs_chen_alignment"]
        md.append(f"- `{label}`: Model A ($K=3$) vs 陈1999 ARI = **{al['model_a_k3_vs_chen_ari']}**, SDM ($K=3$) vs 陈1999 ARI = **{al['sdm_k3_vs_chen_ari']}**")
        for cname, row in al["model_a_k3_confusion"].items():
            parts = [f"{k}: {v['count']} ({'/'.join(v['heads'][:8])})" for k, v in row.items() if v["count"] > 0]
            md.append(f"  - 陈氏 `{cname}` -> Model A: " + " | ".join(parts))

    md += ["", "## 4. 《诗经》孤字原典归字账本（零模型补定）", "", "| 字 | 中古韵 | 王力 (002/wl_sw) | 陈新雄 1999 | 陈氏原典出处 |", "|---|---|---|---|---|"]
    for ch, info in sorted({**res_m["shijing_singleton_provenance"], **res_p["shijing_singleton_provenance"]}.items()):
        md.append(f"| {ch} | {info.get('mc_rime','')} | {info.get('wang_li','')} | {info.get('chen_1999','')} | {info.get('chen_source','')} |")

    md += ["", "## 5. 完整 78 声首归部与原典页码账本", ""]
    for label, blk in [("-m (47 家族)", res_m), ("-p (31 家族)", res_p)]:
        md.append(f"### {label}")
        md.append("| 声首 | 字数 | 王力 | 陈1999 | 原典出处与版本冲突说明 |")
        md.append("|---|---:|---|---|---|")
        for r in blk["family_assignment_table"]:
            md.append(f"| {r['rep']} | {r['n_tokens']} | {r['wang_li_k2']} | {r['chen_label']} | {r['chen_provenance']} |")
        md.append("")

    (OUTPUT_DIR / "confirmatory_scholars.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"Saved confirmatory_scholars.json & .md in {time.time() - t0:.1f}s")
    print("\n" + (OUTPUT_DIR / "confirmatory_scholars.md").read_text(encoding="utf-8")[:3500])


if __name__ == "__main__":
    main()
