"""Phase 2 Runner: Unified Model Ablation across ALL 6 Negative Controls, Positive Control, and Core Battles.

Parallelizes at (dataset, model, K) granularity across CPU cores via ProcessPoolExecutor
so the complete 9-dataset ablation (with AGHQ quadrature verification) completes in ~2-3 minutes.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

import numpy as np

from .config import OUTPUT_DIR
from .data_loader import load_audit_labels
from .datasets import build_standard_benchmarks
from .model_a import FamilyDataset, evaluate_k_grid


def _best_k(rows: List[dict], key: str, higher_is_better: bool) -> int:
    if higher_is_better:
        return int(max(rows, key=lambda r: r[key])["K"])
    return int(min(rows, key=lambda r: r[key])["K"])


def _cluster_summary(ds: FamilyDataset, fit, audit_labels: dict) -> List[dict]:
    K = fit.K
    assign = np.argmax(fit.responsibilities, axis=1)
    out = []
    for k in range(K):
        idx = [i for i in range(ds.n_series) if assign[i] == k]
        reps = [ds.family_reps[i] for i in idx]
        probs = {ds.rimes[r]: round(float(fit.cluster_probs[k, r]), 3) for r in range(ds.n_rimes)}
        top_probs = sorted(probs.items(), key=lambda x: -x[1])[:5]
        wl_cnt = Counter(audit_labels.get(rep, {}).get("wl_sw") or "?" for rep in reps)
        hk_cnt = Counter(audit_labels.get(rep, {}).get("hk_sw") or "?" for rep in reps)
        out.append({
            "cluster": k,
            "n_families": len(idx),
            "weight": round(float(fit.pi[k]), 3),
            "top_rimes": top_probs,
            "sample_reps": reps[:12],
            "posthoc_wl": wl_cnt.most_common(4),
            "posthoc_hk": hk_cnt.most_common(4),
        })
    return out


def _single_k_worker(args: tuple) -> Tuple[str, str, int, dict, List[dict], float]:
    ds_name, ds, K, mlabel, mkind, feats, use_mask, audit_labels = args
    t_m = time.time()
    grid_out = evaluate_k_grid(
        ds,
        model_kind=mkind,
        k_values=[K],
        n_folds=5,
        seed=42,
        feature_names=feats,
        use_place_mask=use_mask,
        n_restarts=6 if mkind == "model_a" else 8,
    )
    r = grid_out[0]
    fit = r["fit"]
    row = {
        "K": r["K"],
        "train_ll": r["train_ll"],
        "cv_ll": r["cv_ll"],
        "bic_series": r["bic_series"],
        "bic_tokens": r["bic_tokens"],
        "aic": r["aic"],
        "n_params": r["n_params"],
        "used_features": fit.extra.get("used_features"),
        "sigma": fit.extra.get("sigma"),
        "kappa": fit.extra.get("kappa"),
        "aghq_err_nats": fit.extra.get("aghq_err_nats"),
        "best_success": fit.extra.get("best_success"),
    }
    cl = _cluster_summary(ds, fit, audit_labels)
    return ds_name, mlabel, K, row, cl, round(time.time() - t_m, 1)


def main() -> None:
    t0 = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    benchmarks = build_standard_benchmarks()
    audit_labels = load_audit_labels()

    model_specs = [
        ("Multinomial", "multinomial", (), False),
        ("DM-Mixture", "dm", (), False),
        ("SDM", "sdm", (), False),
        ("ModelA[kh+d3+d2]", "model_a", ("kaihe", "div3", "div2"), True),
        ("ModelA[kh+d3+d2+d4]", "model_a", ("kaihe", "div3", "div2", "div4"), True),
    ]

    dataset_k_grids = {
        "NEG_陽部(唐陽)": [1, 2, 3],
        "NEG_蒸部(登蒸)": [1, 2, 3],
        "NEG_纯魚部(共识)": [1, 2, 3],
        "NEG_纯東部(共识)": [1, 2, 3],
        "NEG_纯耕部(共识)": [1, 2, 3],
        "NEG_纯元部(共识)": [1, 2, 3],
        "POS_脂微(止蟹核心)": [1, 2, 3, 4],
        "CORE_深咸阳声(-m)": [1, 2, 3, 4],
        "CORE_深咸入声(-p)": [1, 2, 3, 4],
    }

    jobs = []
    # Submit heaviest jobs FIRST (4D and large-S Model A) so worker pool stays 100% balanced!
    for ds_name, k_grid in dataset_k_grids.items():
        ds = benchmarks[ds_name]
        for mlabel, mkind, feats, use_mask in model_specs:
            if mlabel == "ModelA[kh+d3+d2+d4]" and not ds_name.startswith("CORE_"):
                continue
            for K in k_grid:
                jobs.append((ds_name, ds, K, mlabel, mkind, feats, use_mask, audit_labels))

    # Sort descending by estimated cost (4D > 3D > SDM/DM > MM, larger K and S first)
    def est_cost(j):
        _, ds, K, mlabel, mkind, feats, _, _ = j
        dim_w = 1000 if len(feats) == 4 else (100 if mkind == "model_a" else 1)
        return -(dim_w * K * ds.n_series)

    jobs.sort(key=est_cost)

    n_workers = min(12, max(1, (os.cpu_count() or 4) - 2))
    print(f"Dispatching {len(jobs)} (dataset, model, K) jobs across {n_workers} workers...", flush=True)

    raw_collect: Dict[Tuple[str, str], List[Tuple[int, dict, List[dict]]]] = {}
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        for ds_name, mlabel, K, row, cl, dt in pool.map(_single_k_worker, jobs):
            raw_collect.setdefault((ds_name, mlabel), []).append((K, row, cl))
            if mlabel.startswith("ModelA"):
                print(
                    f"  done [{ds_name}] {mlabel} K={K}: BIC_S={row['bic_series']:.1f}, "
                    f"CV={row['cv_ll']:.1f}, aghq_err={row['aghq_err_nats']} ({dt:.1f}s)",
                    flush=True,
                )

    all_results: Dict[str, dict] = {}
    for ds_name in dataset_k_grids:
        ds = benchmarks[ds_name]
        ds_res = {"S": ds.n_series, "N": ds.n_tokens, "R": ds.n_rimes, "rimes": ds.rimes, "models": {}}
        for mlabel, _, _, _ in model_specs:
            if (ds_name, mlabel) not in raw_collect:
                continue
            items = sorted(raw_collect[(ds_name, mlabel)], key=lambda x: x[0])
            rows = [it[1] for it in items]
            clusters_by_k = {str(it[0]): it[2] for it in items}
            ds_res["models"][mlabel] = {
                "best_k_cv": _best_k(rows, "cv_ll", True),
                "best_k_bic_series": _best_k(rows, "bic_series", False),
                "best_k_bic_tokens": _best_k(rows, "bic_tokens", False),
                "grid": rows,
                "clusters_by_k": clusters_by_k,
            }
        all_results[ds_name] = ds_res

    md_lines: List[str] = [
        "# Phase 2 统一模型消融与门禁验收报告（含 AGHQ 误差审计）",
        "",
        "## 1. 数据集规模概览（全部 6 项阴性对照 + 1 项阳性对照 + 2 项核心争议）",
        "",
        "| 数据集 | 类型 | 韵目数 ($R$) | 家族数 ($S$) | 字数 ($N$) | 韵目列表 |",
        "|---|---|---:|---:|---:|---|",
    ]
    for ds_name in dataset_k_grids:
        ds = benchmarks[ds_name]
        dtype = "阴性对照 (传统共识单部)" if ds_name.startswith("NEG_") else ("阳性对照 (止蟹核心)" if ds_name.startswith("POS_") else "核心争议 (深咸摄)")
        md_lines.append(f"| `{ds_name}` | {dtype} | {ds.n_rimes} | {ds.n_series} | {ds.n_tokens} | {', '.join(ds.rimes)} |")

    md_lines += [
        "",
        "## 2. 统一门禁与核心战场总览（最优 $K$：`CV_LL` / `BIC_series` / `BIC_tokens`）",
        "",
        "| 数据集 | Multinomial | DM-Mixture | **SDM** | ModelA[kh+d3+d2] | ModelA[kh+d3+d2+d4] |",
        "|---|---|---|---|---|---|",
    ]
    for ds_name in dataset_k_grids:
        row_cells = [f"`{ds_name}`"]
        for mlabel, _, _, _ in model_specs:
            if mlabel in all_results[ds_name]["models"]:
                m = all_results[ds_name]["models"][mlabel]
                row_cells.append(f"**{m['best_k_cv']}** / {m['best_k_bic_series']} / {m['best_k_bic_tokens']}")
            else:
                row_cells.append("—")
        md_lines.append("| " + " | ".join(row_cells) + " |")

    md_lines += ["", "## 3. 逐数据集详细指标与 AGHQ 积分收敛核查", ""]
    for ds_name, ds_res in all_results.items():
        md_lines.append(f"### {ds_name} ($S={ds_res['S']}, N={ds_res['N']}, R={ds_res['R']}$)")
        md_lines.append("")
        md_lines.append("| 模型 | $K$ | Train LL | 5-Fold `CV_LL` | `BIC_series` | `BIC_tokens` | AGHQ误差 | 参数摘要 |")
        md_lines.append("|---|---:|---:|---:|---:|---:|---:|---|")
        for mlabel, _, _, _ in model_specs:
            if mlabel not in ds_res["models"]:
                continue
            for r in ds_res["models"][mlabel]["grid"]:
                ext = r["sigma"] if r["sigma"] is not None else (
                    [round(x, 2) for x in r["kappa"]] if r["kappa"] is not None else "—"
                )
                err_s = f"{r['aghq_err_nats']:.5f}" if r["aghq_err_nats"] is not None else "—"
                md_lines.append(
                    f"| `{mlabel}` | {r['K']} | {r['train_ll']:.2f} | {r['cv_ll']:.2f} | "
                    f"{r['bic_series']:.2f} | {r['bic_tokens']:.2f} | {err_s} | `{ext}` |"
                )
        md_lines.append("")

    elapsed_total = round(time.time() - t0, 1)
    json_path = OUTPUT_DIR / "phase2_ablation.json"
    md_path = OUTPUT_DIR / "phase2_ablation.md"
    json_path.write_text(json.dumps({"elapsed_sec": elapsed_total, "n_workers": n_workers, "datasets": all_results}, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nTotal elapsed: {elapsed_total:.1f}s")
    print(f"Saved: {json_path} and {md_path}")


if __name__ == "__main__":
    main()
