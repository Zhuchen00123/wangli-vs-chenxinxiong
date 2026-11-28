"""Generate publication-quality vector PDF + 300-DPI PNG figures for the arXiv paper."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import matplotlib.pyplot as plt
import numpy as np

from .config import OUTPUT_DIR, PROJECT_ROOT
from .confirmatory_scholars import CHEN_1999_M_HEADS, CHEN_1999_P_HEADS
from .datasets import build_track_b_benchmarks

FIG_DIR = PROJECT_ROOT / "paper" / "figures"
FONT_DIR = PROJECT_ROOT / "data" / "external" / "fonts"


def _setup_style() -> None:
    # Register downloaded SIL OFL 1.1 static fonts if present so matplotlib PDFs are self-contained
    cjk_stack = []
    for fname in ("NotoSerifCJKtc-Regular.otf", "NotoSerifCJKtc-Bold.otf", "PlangothicP1-Regular.otf"):
        fp = FONT_DIR / fname
        if fp.exists():
            font_manager.fontManager.addfont(str(fp))
            if "Regular" in fname:
                prop = font_manager.FontProperties(fname=str(fp))
                cjk_stack.append(prop.get_name())
    cjk_stack += ["Noto Serif CJK TC", "Microsoft YaHei", "SimSun", "DejaVu Sans"]

    plt.rcParams.update({
        "font.sans-serif": cjk_stack,
        "font.serif": cjk_stack,
        "axes.unicode_minus": False,
        "pdf.fonttype": 3,
        "ps.fonttype": 3,
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def make_fig1_controls_and_lrt() -> None:
    """Figure 1: Negative-control gate failure of Vanilla MM vs SDM + Bootstrap LRT with 95% MC CIs."""
    ablation = json.loads((OUTPUT_DIR / "phase2_ablation.json").read_text(encoding="utf-8"))["datasets"]
    lrt_data = json.loads((OUTPUT_DIR / "sdm_bootstrap_lrt.json").read_text(encoding="utf-8"))["bootstrap_lrt"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.5), gridspec_kw={"width_ratios": [1.0, 1.38]})

    # Panel (a): Vanilla MM vs Shared-kappa DM (SDM) delta BIC_series across 4 representative negative controls
    neg_keys = [
        ("NEG_陽部(唐陽)", "Yang 陽 (R=2)", "#1f77b4"),
        ("NEG_纯魚部(共识)", "Yu 魚 (R=3)", "#2ca02c"),
        ("NEG_纯耕部(共识)", "Geng 耕 (R=4)", "#9467bd"),
        ("NEG_纯元部(共识)", "Yuan 元 (R=7)", "#d62728"),
    ]
    ks = [1, 2, 3]
    for key, label, col in neg_keys:
        mm_bics = [r["bic_series"] for r in ablation[key]["models"]["Multinomial"]["grid"]]
        sdm_bics = [r["bic_series"] for r in ablation[key]["models"]["SDM"]["grid"]]
        mm_delta = [b - mm_bics[0] for b in mm_bics]
        sdm_delta = [b - sdm_bics[0] for b in sdm_bics]
        ax1.plot(ks, mm_delta, "--o", color=col, alpha=0.55, linewidth=1.4, markersize=4.5, label=f"{label} MM")
        ax1.plot(ks, sdm_delta, "-s", color=col, linewidth=2.0, markersize=4.5, label=f"{label} SDM")

    ax1.axhline(0.0, color="#444444", linestyle=":", linewidth=1.0)
    ax1.set_xticks(ks)
    ax1.set_xlabel("Number of Latent Mixture Components $K$")
    ax1.set_ylabel(r"$\Delta \mathrm{BIC}_{\mathrm{series}}$ relative to $K=1$ (lower = better)")
    ax1.set_title("(a) Negative Controls: Vanilla MM vs. Shared-$\\kappa$ DM")
    ax1.legend(loc="lower left", ncol=2, frameon=True, framealpha=0.92, fontsize=7.0, columnspacing=0.8)
    ax1.grid(axis="y", alpha=0.25)

    # Panel (b): Shared-kappa DM Plug-in Parametric Bootstrap LRT (B=200) with 95% Clopper-Pearson MC CIs
    # Strictly neutral component labels (no post-hoc school naming!)
    entries = [
        ("NEG_陽部(唐陽)", 0, "NEG: Yang 陽 (1→2)", "#2b8cbe"),
        ("NEG_蒸部(登蒸)", 0, "NEG: Zheng 蒸 (1→2)", "#2b8cbe"),
        ("NEG_纯魚部(共识)", 0, "NEG: Yu 魚 (1→2)", "#2b8cbe"),
        ("NEG_纯東部(共识)", 0, "NEG: Dong 東 (1→2)", "#2b8cbe"),
        ("NEG_纯耕部(共识)", 0, "NEG: Geng 耕 (1→2)", "#2b8cbe"),
        ("NEG_纯元部(共识)", 0, "NEG*: Yuan 元 (1→2)", "#fdae6b"),
        ("POS_脂微(止蟹核心)", 0, "POS: Zhi/Wei 脂微 (1→2)", "#238b45"),
        ("POS_脂微(止蟹核心)", 1, "POS: Zhi/Wei 脂微 (2→3)", "#a1d99b"),
        ("CORE_深咸阳声(-m)", 0, "CORE -m: K=1→2", "#cb181d"),
        ("CORE_深咸阳声(-m)", 1, "CORE -m: K=2→3", "#fb6a4a"),
        ("CORE_深咸入声(-p)", 0, "CORE -p: K=1→2", "#cb181d"),
        ("CORE_深咸入声(-p)", 1, "CORE -p: K=2→3", "#fb6a4a"),
    ]
    labels = [e[2] for e in entries]
    pvals = np.array([lrt_data[e[0]]["tests"][e[1]]["p_value"] for e in entries])
    ci_lo = np.array([max(0.0, pvals[i] - lrt_data[e[0]]["tests"][e[1]]["mc_p_ci95"][0]) for i, e in enumerate(entries)])
    ci_hi = np.array([max(0.0, lrt_data[e[0]]["tests"][e[1]]["mc_p_ci95"][1] - pvals[i]) for i, e in enumerate(entries)])
    colors = [e[3] for e in entries]
    y_pos = np.arange(len(entries))[::-1]

    bars = ax2.barh(y_pos, pvals, color=colors, edgecolor="#333333", linewidth=0.55, height=0.70, alpha=0.9)
    ax2.errorbar(pvals, y_pos, xerr=[ci_lo, ci_hi], fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.2)
    ax2.axvline(0.05, color="#b2182b", linestyle="--", linewidth=1.3, label=r"$\alpha = 0.05$")
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels)
    ax2.set_xlim(0, 1.16)
    ax2.set_xlabel("Plug-in Parametric Bootstrap LRT $p$-value ($B=200$, 95% MC CI)")
    ax2.set_title("(b) Shared-$\\kappa$ DM Bootstrap LRT Calibration & Core Tests")
    for i, (bar, pv) in enumerate(zip(bars, pvals)):
        right_edge = pv + ci_hi[i]
        tx = max(right_edge + 0.018, 0.068 if pv < 0.055 else pv + 0.018)
        ax2.text(min(tx, 1.02), bar.get_y() + bar.get_height() / 2, f"{pv:.3f}", va="center", fontsize=7.8)
    ax2.legend(loc="lower right", frameon=True)
    ax2.grid(axis="x", alpha=0.25)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_controls_and_lrt.{ext}")
    plt.close(fig)


def make_fig2_shen_xian_heatmap() -> None:
    """Figure 2: Shen/Xian (-m and -p) family-by-rime heatmap ordered by Chen (1999) documented groups."""
    tb = build_track_b_benchmarks()
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.4))

    specs = [
        (
            "CORE_深咸阳声(-m)",
            "(a) Shen/Xian -m (Top 24 of 47 families; Chen 1999 order)",
            ["侵", "覃", "鹽", "添", "咸", "談", "銜", "嚴", "凡"],
            CHEN_1999_M_HEADS,
            ["侵", "添", "談"],
        ),
        (
            "CORE_深咸入声(-p)",
            "(b) Shen/Xian -p (Top 22 of 31 families; Chen 1999 order)",
            ["緝", "合", "葉", "帖", "洽", "盍", "狎", "業", "乏"],
            CHEN_1999_P_HEADS,
            ["緝", "帖", "盍"],
        ),
    ]

    extb_bmp = {"𣪏": "嚴*", "𦐇": "蹋*", "𥥍": "深*", "𢆉": "南*", "𤎭": "廩*", "𦔮": "攝*"}

    for ax, (ds_name, title, rime_order, chen_map, grp_order) in zip(axes, specs):
        ds = tb[ds_name]
        r_idx = [ds.rimes.index(r) for r in rime_order]
        X = ds.counts_sr[:, r_idx].astype(float)

        max_fams = 24 if "-m" in ds_name else 22
        keep = list(range(min(max_fams, ds.n_series)))
        grp_rank = {g: i for i, g in enumerate(grp_order)}
        keep.sort(key=lambda i: (grp_rank[chen_map[ds.family_reps[i]]], -int(X[i].sum()), ds.family_reps[i]))

        mat = X[keep]
        row_norm = mat / np.maximum(mat.sum(axis=1, keepdims=True), 1.0)
        cmap = plt.get_cmap("YlOrRd")
        n_rows, n_cols = mat.shape
        # Pure vector rectangles (zero rasterized bitmap objects in PDF output!)
        for i in range(n_rows):
            for j in range(n_cols):
                val = float(row_norm[i, j])
                ax.add_patch(
                    Rectangle((j - 0.5, i - 0.5), 1.0, 1.0, facecolor=cmap(val), edgecolor="none")
                )
                cnt = int(mat[i, j])
                if cnt > 0:
                    txt_col = "white" if val > 0.55 else "#111111"
                    ax.text(j, i, str(cnt), ha="center", va="center", fontsize=7.5, color=txt_col, fontweight="bold")
        ax.set_xlim(-0.5, n_cols - 0.5)
        ax.set_ylim(n_rows - 0.5, -0.5)
        for sp in ("top", "right", "bottom", "left"):
            ax.spines[sp].set_visible(True)
            ax.spines[sp].set_linewidth(0.7)

        # Draw horizontal group boundaries strictly following Chen (1999) documented assignments
        prev_g = chen_map[ds.family_reps[keep[0]]]
        grp_starts = [(0, prev_g)]
        for pos, idx in enumerate(keep):
            cur_g = chen_map[ds.family_reps[idx]]
            if cur_g != prev_g:
                ax.axhline(pos - 0.5, color="#08306b", linewidth=1.8, linestyle="--")
                grp_starts.append((pos, cur_g))
                prev_g = cur_g
        grp_starts.append((len(keep), None))

        # Right-side bracket labels for Chen (1999) groups
        for gi in range(len(grp_starts) - 1):
            y0 = grp_starts[gi][0]
            y1 = grp_starts[gi + 1][0] - 1
            ymid = 0.5 * (y0 + y1)
            ax.text(
                len(rime_order) - 0.38,
                ymid,
                f"Chen\n{grp_starts[gi][1]}",
                va="center",
                ha="left",
                fontsize=7.6,
                fontweight="bold",
                color="#08306b",
                clip_on=False,
            )

        ax.set_xticks(range(len(rime_order)))
        ax.set_xticklabels(rime_order, fontsize=9.2)
        ax.set_yticks(range(len(keep)))
        ax.set_yticklabels(
            [f"{extb_bmp.get(ds.family_reps[i], ds.family_reps[i])} ({int(X[i].sum())})" for i in keep],
            fontsize=8.3,
        )
        ax.set_title(title)
        ax.set_xlabel("Middle Chinese Guangyun Base Rime")

    plt.subplots_adjust(wspace=0.38, right=0.88)
    # Pure vector colorbar using 128 seamless vector rectangles (zero raster objects!)
    cbar_ax = fig.add_axes([0.92, 0.16, 0.018, 0.68])
    cmap = plt.get_cmap("YlOrRd")
    n_cb = 128
    dy = 1.0 / n_cb
    for k in range(n_cb):
        cbar_ax.add_patch(Rectangle((0.0, k * dy), 1.0, dy + 1e-3, facecolor=cmap((k + 0.5) / n_cb), edgecolor="none"))
    cbar_ax.set_xlim(0.0, 1.0)
    cbar_ax.set_ylim(0.0, 1.0)
    cbar_ax.set_xticks([])
    cbar_ax.yaxis.tick_right()
    cbar_ax.yaxis.set_label_position("right")
    cbar_ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    cbar_ax.set_ylabel("Within-Family Rime Proportion")
    for sp in ("top", "right", "bottom", "left"):
        cbar_ax.spines[sp].set_visible(True)
        cbar_ax.spines[sp].set_linewidth(0.7)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_shen_xian_heatmap.{ext}")
    plt.close(fig)


def make_fig3_confirmatory_and_sensitivity() -> None:
    """Figure 3: (a) Confirmatory Wang Li vs Chen 1999 scorecard; (b) Model B -p lambda sensitivity."""
    conf = json.loads((OUTPUT_DIR / "confirmatory_scholars.json").read_text(encoding="utf-8"))
    mb = json.loads((OUTPUT_DIR / "model_b_shijing_phase.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel (a): Direct confirmatory comparison (Chen K=3 minus Wang K=2 BIC delta; positive = Wang better)
    # Show Shuowen Supervised SDM ΔBIC_S, Shijing Direct ΔBIC_SJ (all tokens), Shijing Direct ΔBIC_SJ (dedup types)
    m_sw = conf["m_chen1999"]["shuowen_supervised_sdm"]
    p_sw = conf["p_chen1999"]["shuowen_supervised_sdm"]
    m_sj_all = conf["m_chen1999"]["shijing_direct_evaluation"]["strict_primary"]
    p_sj_all = conf["p_chen1999"]["shijing_direct_evaluation"]["strict_primary"]
    m_sj_ded = conf["m_chen1999"]["shijing_direct_evaluation"]["strict_primary_dedup_types"]
    p_sj_ded = conf["p_chen1999"]["shijing_direct_evaluation"]["strict_primary_dedup_types"]
    m_sj_wl = conf["m_chen1999"]["shijing_direct_evaluation"]["wangli1980_yundu"]
    p_sj_wl = conf["p_chen1999"]["shijing_direct_evaluation"]["wangli1980_yundu"]

    cats = [
        "Shuowen SDM\nΔBIC_S",
        "Shijing BL\n(all) ΔBIC",
        "Shijing BL\n(dedup) ΔBIC",
        "Shijing WL80\n(2nd ed.) ΔBIC",
    ]
    # Convention: ΔBIC = BIC(Chen K=3) - BIC(Wang K=2); > 0 favors Wang Li K=2 (parsimony)
    vals_m = [
        m_sw["chen_xinxiong_k3"]["bic_s"] - m_sw["wang_li_k2"]["bic_s"],
        m_sj_all["chen_xinxiong_k3"]["bic"] - m_sj_all["wang_li_k2"]["bic"],
        m_sj_ded["chen_xinxiong_k3"]["bic"] - m_sj_ded["wang_li_k2"]["bic"],
        m_sj_wl["chen_xinxiong_k3"]["bic"] - m_sj_wl["wang_li_k2"]["bic"],
    ]
    vals_p = [
        p_sw["chen_xinxiong_k3"]["bic_s"] - p_sw["wang_li_k2"]["bic_s"],
        p_sj_all["chen_xinxiong_k3"]["bic"] - p_sj_all["wang_li_k2"]["bic"],
        p_sj_ded["chen_xinxiong_k3"]["bic"] - p_sj_ded["wang_li_k2"]["bic"],
        p_sj_wl["chen_xinxiong_k3"]["bic"] - p_sj_wl["wang_li_k2"]["bic"],
    ]

    x = np.arange(len(cats))
    w = 0.35
    b1 = ax1.bar(x - w / 2, vals_m, width=w, color="#2171b5", edgecolor="#222222", linewidth=0.6, label="-m (侵/談 vs +添)")
    b2 = ax1.bar(x + w / 2, vals_p, width=w, color="#cb181d", edgecolor="#222222", linewidth=0.6, label="-p (緝/葉 vs +帖)")
    ax1.axhline(0.0, color="#222222", linewidth=1.0)
    for bi, bars in enumerate((b1, b2)):
        for j, bar in enumerate(bars):
            h = bar.get_height()
            suffix = "*" if (bi == 0 and j == 3) else ""
            if h >= 0:
                ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.45, f"+{h:.1f}{suffix}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
            else:
                ax1.text(bar.get_x() + bar.get_width() / 2, h - 0.55, f"{h:.1f}{suffix}", ha="center", va="top", fontsize=7.6, fontweight="bold", color="#08519c")

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.1)
    y_min_a = min(-1.2, min(min(vals_m), min(vals_p)) - 3.0)
    ax1.set_ylim(y_min_a, max(max(vals_m), max(vals_p)) + 8.8)
    ax1.set_ylabel(r"$\mathrm{BIC}(\mathrm{Chen}\;K\!=\!3) - \mathrm{BIC}(\mathrm{Wang}\;K\!=\!2)$  ($>0$: Wang favored)")
    ax1.set_title("(a) Confirmatory Scholar Comparison (Exact 1999 Tables)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, fontsize=7.8)
    ax1.grid(axis="y", alpha=0.25)
    # Inset note of within-Xian Monte Carlo permutation LRT + 臽(萏)->談 sensitivity
    m_sj_wl_dan = m_sj_wl["chen_xinxiong_k3_dan_to_tan"]["bic"] - m_sj_wl["wang_li_k2"]["bic"]
    note = (
        "Within-Xian MC perm. LRT:\n"
        f"  -m: 2ΔLL={m_sw['lrt_chen_k3_vs_chen_merged_k2']:.1f}, p={m_sw['perm_p_value']:.4f}\n"
        f"  -p: 2ΔLL={p_sw['lrt_chen_k3_vs_chen_merged_k2']:.1f}, p={p_sw['perm_p_value']:.4f}\n"
        f"*Cross-listed 臽(萏)→談 flips WL80 -m to {m_sj_wl_dan:+.1f}"
    )
    ax1.text(
        0.98, 0.97, note, transform=ax1.transAxes, fontsize=7.1,
        ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.33", facecolor="#f7f7f7", edgecolor="#bbbbbb"),
    )

    # Panel (b): Model B frozen-partition lambda sensitivity on CORE -p (Model A AGHQ, BL curves + WL80 crossings)
    mres = mb["model_a_partitions"]["CORE_深咸入声(-p)"]["modes"]["strict_primary"]
    mres_wl = mb["model_a_partitions"]["CORE_深咸入声(-p)"]["modes"]["wangli1980_yundu"]
    curve = mres["curve"]
    lams = np.array([c["lambda"] for c in curve])
    base_k2 = np.array([c["scores"]["2"] for c in curve])
    styles = {
        1: ("#7f7f7f", ":", "K=1 (BL curves)"),
        2: ("#1f77b4", "-", "K=2 (BL curves)"),
        3: ("#d62728", "-", "K=3 (BL curves)"),
        4: ("#9467bd", "--", "K=4 (BL curves)"),
    }
    for k in (1, 2, 3, 4):
        ys = np.array([c["scores"][str(k)] for c in curve]) - base_k2
        col, ls, lab = styles[k]
        lw = 2.3 if k in (2, 3) else 1.3
        ax2.plot(lams, ys, color=col, linestyle=ls, linewidth=lw, label=lab)

    ymin, ymax = ax2.get_ylim()
    new_ymax = ymax + 0.25 * (ymax - ymin)
    ax2.set_ylim(ymin, new_ymax)
    if mres["transitions_exact"]:
        lam_star = mres["transitions_exact"][0]["lambda_star"]
        lam_wl_12 = next((t["lambda_star"] for t in mres_wl["transitions_exact"] if t["from_k"] == 1 and t["to_k"] == 2), None)
        lam_wl_23 = next((t["lambda_star"] for t in mres_wl["transitions_exact"] if t["from_k"] == 2 and t["to_k"] == 3), None)
        ax2.axvline(lam_star, color="#222222", linestyle="--", linewidth=1.35)
        if lam_wl_12 is not None:
            ax2.axvline(lam_wl_12, color="#636363", linestyle=":", linewidth=1.15)
        if lam_wl_23 is not None:
            ax2.axvline(lam_wl_23, color="#636363", linestyle=":", linewidth=1.15)
        ax2.axvspan(0.0, lam_star, color="#deebf7", alpha=0.30, zorder=0)
        ax2.axvspan(lam_star, 1.0, color="#fee0d2", alpha=0.30, zorder=0)
        lam_lines = [f"$\\lambda^*_{{\\mathrm{{BL}}}}(2\\!\\to\\!3)={lam_star:.3f}$"]
        if lam_wl_12 is not None:
            lam_lines.append(f"$\\lambda^*_{{\\mathrm{{WL80}}}}(1\\!\\to\\!2)={lam_wl_12:.3f}$")
        if lam_wl_23 is not None:
            lam_lines.append(f"$\\lambda^*_{{\\mathrm{{WL80}}}}(2\\!\\to\\!3)={lam_wl_23:.3f}$")
        ax2.text(
            (lam_wl_23 if lam_wl_23 is not None else lam_star) + 0.03,
            ymin + 0.56 * (new_ymax - ymin),
            "\n".join(lam_lines),
            ha="left", va="center", fontsize=7.8, fontweight="bold", color="#222222",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.90, edgecolor="#cccccc", linewidth=0.6),
        )
        ax2.text(lam_star * 0.50, new_ymax - 0.05 * (new_ymax - ymin), "BL Shijing-weighted\n($K=2$ favored)",
                 ha="center", va="top", fontsize=8.0, color="#08519c", fontweight="bold")
        ax2.text(lam_star + (1 - lam_star) * 0.54, new_ymax - 0.05 * (new_ymax - ymin), "Model A-weighted\n($K=3$ favored)",
                 ha="center", va="top", fontsize=8.0, color="#a50f15", fontweight="bold")

    ax2.set_xlim(0.0, 1.0)
    ax2.set_xlabel(r"Evidence Weight $\lambda$  ($0$: Shijing score $\longleftrightarrow$ $1$: Model A score)")
    ax2.set_ylabel(r"$\Delta J_\lambda(K)$ relative to $K=2$ (higher = better)")
    ax2.set_title("(b) Frozen Model A -p Sensitivity (BL Curves; WL80 Refs)")
    ax2.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=7.6)
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_shijing_phase_transition.{ext}")
    plt.close(fig)


def make_fig4_initials_fair_track() -> None:
    """Figure 4: Model C Fair Directional Cross-Div3 Track comparing 羣 vs 云 with family-level DiD stats."""
    mc = json.loads((OUTPUT_DIR / "model_c_initials.json").read_text(encoding="utf-8"))
    targets = ["匣", "見", "溪", "疑", "曉", "影"]
    t_labels = ["匣 Xia\n(vd.)", "見 Jian\n(vl. unasp.)", "溪 Xi\n(vl. asp.)", "疑 Yi\n(nasal)", "曉 Xiao\n(vl. fric.)", "影 Ying\n(glottal)"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    panels = [
        ("direct_plus_yisheng__mono", "(a) Strict Monophonic Initials (10 羣 / 11 云 families)"),
        ("direct_plus_yisheng__primary", "(b) First-Reading Sensitivity (16 羣 / 12 云 families)"),
    ]

    x = np.arange(len(targets))
    w = 0.36

    for ax, (key, title) in zip(axes, panels):
        q_bt = mc[key]["qun"]["by_target"]
        y_bt = mc[key]["yun"]["by_target"]
        ht = mc[key]["hypothesis_tests"]
        bg_gy = np.array([q_bt[z]["bg_non_div3_share"] * 100.0 for z in targets])
        bg_sw = np.array([q_bt[z]["bg_shuowen_non_div3_share"] * 100.0 for z in targets])

        q_val = np.array([q_bt[z]["fam_vote_share"] * 100.0 for z in targets])
        q_lo = np.array([max(0.0, q_val[i] - q_bt[z]["fam_vote_share_ci95"][0] * 100.0) for i, z in enumerate(targets)])
        q_hi = np.array([max(0.0, q_bt[z]["fam_vote_share_ci95"][1] * 100.0 - q_val[i]) for i, z in enumerate(targets)])

        y_val = np.array([y_bt[z]["fam_vote_share"] * 100.0 for z in targets])
        y_lo = np.array([max(0.0, y_val[i] - y_bt[z]["fam_vote_share_ci95"][0] * 100.0) for i, z in enumerate(targets)])
        y_hi = np.array([max(0.0, y_bt[z]["fam_vote_share_ci95"][1] * 100.0 - y_val[i]) for i, z in enumerate(targets)])

        ax.bar(x - w / 2, q_val, width=w, yerr=[q_lo, q_hi], capsize=2.8, color="#d62728", alpha=0.86,
               edgecolor="#333333", linewidth=0.55, label="羣 Qun (div3 → non-div3)")
        ax.bar(x + w / 2, y_val, width=w, yerr=[y_lo, y_hi], capsize=2.8, color="#1f77b4", alpha=0.86,
               edgecolor="#333333", linewidth=0.55, label="云/為 Yun (div3 → non-div3)")
        ax.plot(x, bg_gy, "k--D", markersize=4.0, linewidth=1.1, label="Guangyun non-div3 BG")
        ax.plot(x, bg_sw, color="#555555", linestyle=":", marker="^", markersize=4.0, linewidth=1.1, label="Shuowen non-div3 BG")

        # Annotate exact Clopper-Pearson upper bound on zero-count 羣->溪
        if q_bt["溪"]["cross_div3_edges"] == 0:
            ub = q_bt["溪"]["fam_presence_exact_cp_ci95"][1] * 100.0
            ax.plot([2 - w / 2, 2 - w / 2], [0, ub], color="#888888", linestyle=":", linewidth=1.2)
            ax.text(2 - w / 2, ub + 1.5, f"CP≤{ub:.0f}%", ha="center", va="bottom", fontsize=6.8, color="#555555")

        did_txt = (
            f"Family DiD Δ(羣)−Δ(云):\n"
            f"  {ht['diff_in_diff_qun_minus_yun']:+.3f} "
            f"[{ht['diff_in_diff_boot_ci95'][0]:+.2f}, {ht['diff_in_diff_boot_ci95'][1]:+.2f}]\n"
            f"  perm p = {ht['diff_in_diff_perm_p_two_sided']:.3f} (2s)"
        )
        ax.text(
            0.50, 0.96, did_txt, transform=ax.transAxes, ha="left", va="top", fontsize=7.4,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#f7f7f7", edgecolor="#bbbbbb"),
        )

        ax.set_xticks(x)
        ax.set_xticklabels(t_labels, fontsize=8.2)
        ax.set_ylim(0, 102)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)

    axes[0].set_ylabel("Family-Weighted Cross-Div3 Contact Share (%)")
    axes[0].legend(loc="upper right", bbox_to_anchor=(0.99, 0.72), frameon=True, framealpha=0.92, fontsize=7.2)
    plt.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig4_initials_fair_track.{ext}")
    plt.close(fig)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _setup_style()
    make_fig1_controls_and_lrt()
    make_fig2_shen_xian_heatmap()
    make_fig3_confirmatory_and_sensitivity()
    make_fig4_initials_fair_track()
    print(f"Generated all 4 figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
