"""Phase 1 Rapid Diagnostic Audits (3 low-cost sanity checks before Phase 2).

Audit 1: Pilot 0 negative-control cross-group contamination & Guangyun initial-place structural zeros.
Audit 2: Shen/Xian (-m / -p) independent phonetic families, bridge edges, and direct/yisheng/shengsheng ablation.
Audit 3: Old Chinese initials (羣/云 vs 匣/見/溪) cross-div3 fair-track edge counts & labial/alveolar voiced baselines.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

from .config import CONSENSUS_SINGLE_GROUPS, OUTPUT_DIR
from .data_loader import (
    GuangyunReading,
    XieshengEdge,
    build_families,
    compute_rime_place_compatibility,
    find_bridges,
    load_audit_labels,
    load_guangyun,
    load_shuowen_xiesheng,
)


def _unique_reading_in_rimes(
    gy: Dict[str, List[GuangyunReading]],
    target_rimes: Set[str],
) -> Dict[str, GuangyunReading]:
    """Return characters that have a unique base_rime inside target_rimes (and no conflicting base_rime inside it)."""
    out: Dict[str, GuangyunReading] = {}
    for ch, rds in gy.items():
        in_t = [r for r in rds if r.base_rime in target_rimes]
        if not in_t:
            continue
        base_set = {r.base_rime for r in in_t}
        if len(base_set) == 1:
            # Prefer a reading whose kaihe/deng is also unambiguous; pick first deterministic
            out[ch] = in_t[0]
    return out


def run_audit1_contamination_and_zeros(
    gy: Dict[str, List[GuangyunReading]],
    edges: List[XieshengEdge],
    audit_labels: Dict[str, Dict[str, str | None]],
) -> dict:
    """Audit 1: Measure cross-group contamination in Pilot 0 Guangyun buckets + initial-place zeros."""
    tier_edges = [e for e in edges if e.edge_type in {"direct", "yisheng", "text_direct", "text_yisheng"}]
    sw_chars = set()
    for e in tier_edges:
        sw_chars.add(e.child)
        sw_chars.add(e.parent)

    buckets = {
        "陽部(唐陽)": {"唐", "陽"},
        "蒸部(登蒸)": {"登", "蒸"},
        "職部(德職)": {"德", "職"},
        "元部(寒桓刪山元仙先)": {"寒", "桓", "刪", "山", "元", "仙", "先"},
        "魚部(模魚麻)": {"模", "魚", "麻"},
        "東部(通攝東冬鍾)": {"東", "冬", "鍾"},
        "耕部(梗攝庚耕清青)": {"庚", "耕", "清", "青"},
    }

    contamination = {}
    for name, rimes in buckets.items():
        mono = _unique_reading_in_rimes(gy, rimes)
        chars_in_sw = sorted(set(mono) & sw_chars)
        wl_counts = Counter()
        hk_counts = Counter()
        by_rime_wl: Dict[str, Counter] = defaultdict(Counter)
        consensus_n = 0
        group_key = name.split("(")[0]
        target_wl, target_hk = CONSENSUS_SINGLE_GROUPS.get(group_key, (None, None))

        for ch in chars_in_sw:
            lab = audit_labels.get(ch, {})
            wl = lab.get("wl_sw") or lab.get("wl_002") or "UNKNOWN"
            hk = lab.get("hk_sw") or "UNKNOWN"
            wl_counts[wl] += 1
            hk_counts[hk] += 1
            by_rime_wl[mono[ch].base_rime][wl] += 1
            if target_wl and lab.get("wl_sw") == target_wl and lab.get("hk_sw") == target_hk:
                consensus_n += 1

        known_total = sum(v for k, v in wl_counts.items() if k != "UNKNOWN")
        top_wl = wl_counts.most_common(6)
        major_share = (wl_counts.get(target_wl, 0) / known_total) if (known_total and target_wl) else None
        contamination[name] = {
            "total_sw_mono_chars": len(chars_in_sw),
            "known_wl_chars": known_total,
            "target_wl_share": round(major_share, 4) if major_share is not None else None,
            "consensus_wl_hk_chars": consensus_n,
            "top_wl_distribution": top_wl,
            "by_rime_wl_top3": {r: cnt.most_common(3) for r, cnt in sorted(by_rime_wl.items())},
        }

    # Initial-place structural zeros across key rimes
    place_compat = compute_rime_place_compatibility(gy)
    key_rimes = [
        "侵", "覃", "談", "鹽", "添", "咸", "銜", "嚴", "凡",
        "緝", "合", "盍", "葉", "帖", "洽", "狎", "業", "乏",
        "寒", "桓", "刪", "山", "元", "仙", "先",
        "唐", "陽", "登", "蒸", "模", "魚", "麻",
    ]
    structural_zeros = {}
    for r in key_rimes:
        cnt = place_compat.get(r, {})
        tot = sum(cnt.values())
        structural_zeros[r] = {
            "total_gy_rows": tot,
            "places": {p: cnt.get(p, 0) for p in ["唇", "舌", "齿", "牙喉"]},
            "zero_places": [p for p in ["唇", "舌", "齿", "牙喉"] if cnt.get(p, 0) == 0],
        }

    return {"contamination": contamination, "structural_zeros": structural_zeros}


def run_audit2_shen_xian_families(
    gy: Dict[str, List[GuangyunReading]],
    edges: List[XieshengEdge],
    audit_labels: Dict[str, Dict[str, str | None]],
) -> dict:
    """Audit 2: Deep audit of Shen/Xian (-m / -p) families, bridges, and edge-tier ablation."""
    m_rimes = {"侵", "覃", "談", "鹽", "添", "咸", "銜", "嚴", "凡"}
    p_rimes = {"緝", "合", "盍", "葉", "帖", "洽", "狎", "業", "乏"}
    # Zero-leakage same-coda node sets (all Guangyun chars having any reading in 深/咸攝)
    all_mp_nodes = {ch for ch, rds in gy.items() if any(r.she in {"深", "咸"} for r in rds)}
    mono_m = _unique_reading_in_rimes(gy, m_rimes)
    mono_p = _unique_reading_in_rimes(gy, p_rimes)

    tiers = {
        "direct_only": {"direct", "text_direct"},
        "direct_plus_yisheng": {"direct", "yisheng", "text_direct", "text_yisheng"},
        "all_plus_shengsheng": {"direct", "yisheng", "shengsheng", "text_direct", "text_yisheng"},
    }

    tier_reports = {}
    for tname, allowed in tiers.items():
        comps, node_to_root, filtered = build_families(edges, allowed)
        # Same-coda restricted components (zero-leakage bridge decoupling: stops 枼<-世, 疌<-屮 glue!)
        mp_comps, mp_n2r, mp_filtered = build_families(edges, allowed, restrict_nodes=all_mp_nodes)

        # Cross-rime direct-edge checks for 添 vs (覃/咸) vs (談/銜), and 帖 vs 洽 vs (盍/狎)
        def edge_stats(four_rime: str, target_a: Set[str], target_b: Set[str], mono: Dict[str, GuangyunReading]):
            total_4 = 0
            cross_a = []
            cross_b = []
            fams_with_4 = set()
            for e in mp_filtered:
                rc, rp = mono.get(e.child), mono.get(e.parent)
                if not rc or not rp:
                    continue
                bc, bp = rc.base_rime, rp.base_rime
                if bc == four_rime or bp == four_rime:
                    total_4 += 1
                    fams_with_4.add(mp_n2r.get(e.child))
                    other = bp if bc == four_rime else bc
                    if other in target_a:
                        cross_a.append(f"{e.child}({bc})<-{e.parent}({bp})[{e.edge_type}]")
                    if other in target_b:
                        cross_b.append(f"{e.child}({bc})<-{e.parent}({bp})[{e.edge_type}]")
            cooccur_a_fams = []
            cooccur_b_fams = []
            for root in sorted(fams_with_4):
                if not root:
                    continue
                f_rimes = Counter(mono[m].base_rime for m in mp_comps[root] if m in mono)
                if any(r in f_rimes for r in target_a):
                    cooccur_a_fams.append((root, dict(f_rimes)))
                if any(r in f_rimes for r in target_b):
                    cooccur_b_fams.append((root, dict(f_rimes)))
            return {
                "edges_involving_div4": total_4,
                "independent_families_with_div4": len(fams_with_4),
                "cross_a_edge_count": len(cross_a),
                "cross_a_edges": cross_a,
                "cross_b_edge_count": len(cross_b),
                "cross_b_edges": cross_b,
                "cooccur_a_families": cooccur_a_fams,
                "cooccur_b_families": cooccur_b_fams,
            }

        tian_check = edge_stats("添", {"覃", "咸"}, {"談", "銜"}, mono_m)
        tie_check = edge_stats("帖", {"洽"}, {"盍", "狎"}, mono_p)

        # List all Shen/Xian same-coda families (>= 2 mono chars) for direct_plus_yisheng
        fam_list_m = []
        fam_list_p = []
        if tname == "direct_plus_yisheng":
            for root, members in mp_comps.items():
                ms_m = [m for m in members if m in mono_m]
                if len(ms_m) >= 2:
                    rcnt = Counter(mono_m[m].base_rime for m in ms_m)
                    places = Counter(mono_m[m].coarse_place for m in ms_m)
                    parent_deg = Counter(
                        e.parent for e in mp_filtered if e.child in members and e.parent in members
                    )
                    rep = parent_deg.most_common(1)[0][0] if parent_deg else root
                    fam_list_m.append({
                        "rep": rep,
                        "total_comp_size": len(members),
                        "mono_m_count": len(ms_m),
                        "rimes": dict(rcnt.most_common()),
                        "places": dict(places),
                        "has_tian": "添" in rcnt,
                        "has_tan_xian": ("談" in rcnt or "銜" in rcnt),
                        "sample_chars": ms_m[:10],
                    })
                ms_p = [m for m in members if m in mono_p]
                if len(ms_p) >= 2:
                    rcnt = Counter(mono_p[m].base_rime for m in ms_p)
                    parent_deg = Counter(
                        e.parent for e in mp_filtered if e.child in members and e.parent in members
                    )
                    rep = parent_deg.most_common(1)[0][0] if parent_deg else root
                    fam_list_p.append({
                        "rep": rep,
                        "total_comp_size": len(members),
                        "mono_p_count": len(ms_p),
                        "rimes": dict(rcnt.most_common()),
                        "has_tie": "帖" in rcnt,
                        "has_he_xia": ("盍" in rcnt or "狎" in rcnt),
                        "sample_chars": ms_p[:10],
                    })
            fam_list_m.sort(key=lambda x: (-x["mono_m_count"], x["rep"]))
            fam_list_p.sort(key=lambda x: (-x["mono_p_count"], x["rep"]))

        # Audit largest components & heavy bridges across the entire Shuowen graph
        comp_sizes = sorted([len(m) for m in comps.values()], reverse=True)
        bridges = find_bridges(edges, allowed)
        heavy_bridges = [
            {
                "u": u,
                "v": v,
                "min_side": mn,
                "max_side": mx,
                "edge_types": et,
                "u_wl": audit_labels.get(u, {}).get("wl_sw"),
                "v_wl": audit_labels.get(v, {}).get("wl_sw"),
            }
            for u, v, mn, mx, et in bridges
            if mn >= 4
        ]
        cross_wl_bridges = [b for b in heavy_bridges if b["u_wl"] and b["v_wl"] and b["u_wl"] != b["v_wl"]]

        tier_reports[tname] = {
            "total_edges": len(filtered),
            "num_components": len(comps),
            "top10_component_sizes": comp_sizes[:10],
            "heavy_bridges_min_side_ge_4": len(heavy_bridges),
            "cross_wl_heavy_bridges_count": len(cross_wl_bridges),
            "cross_wl_heavy_bridges_top15": cross_wl_bridges[:15],
            "tian_vs_tan_xian": tian_check,
            "tie_vs_he_xia": tie_check,
            "fam_count_m_ge2": len(fam_list_m) if tname == "direct_plus_yisheng" else None,
            "fam_count_p_ge2": len(fam_list_p) if tname == "direct_plus_yisheng" else None,
            "families_m": fam_list_m if tname == "direct_plus_yisheng" else None,
            "families_p": fam_list_p if tname == "direct_plus_yisheng" else None,
        }

    return tier_reports


def run_audit3_initials_cross_div3(
    gy: Dict[str, List[GuangyunReading]],
    edges: List[XieshengEdge],
) -> dict:
    """Audit 3: Old Chinese initials (羣/云 vs 匣/見/溪) on fair cross-div3 track + voiced baselines.

    Reports BOTH strict monophonic-initial characters AND all-Guangyun-readings (primary/all-pair
    sensitivity) so we verify whether multi-reading characters (e.g., 巨/共/其/求/奇) shift the ratio.
    """
    mono_init: Dict[str, Tuple[str, int, str]] = {}
    primary_init: Dict[str, Tuple[str, int, str]] = {}
    for ch, rds in gy.items():
        # Primary reading: first entry in Guangyun
        r0 = rds[0]
        primary_init[ch] = (r0.zimu, 1 if r0.deng == 3 else 0, r0.coarse_place)
        z_set = {r.zimu for r in rds}
        d3_set = {1 if r.deng == 3 else 0 for r in rds}
        if len(z_set) == 1 and len(d3_set) == 1:
            mono_init[ch] = (r0.zimu, 1 if r0.deng == 3 else 0, r0.coarse_place)

    allowed = {"direct", "yisheng", "text_direct", "text_yisheng"}
    comps, node_to_root, filtered = build_families(edges, allowed)

    seat_dist = defaultdict(Counter)
    for rds in gy.values():
        for r in rds:
            if r.zimu in {"羣", "云", "匣", "見", "溪", "疑", "曉", "影", "並", "幫", "滂", "定", "端", "透", "澄"}:
                seat_dist[r.zimu][r.deng] += 1

    def contact_profile(source_zimu: str, candidate_targets: List[str], init_map: Dict[str, Tuple[str, int, str]]):
        all_edges = Counter()
        same_d3_edges = Counter()
        cross_d3_edges = Counter()
        cross_d3_fams: Dict[str, Set[str]] = defaultdict(set)
        cross_d3_examples: Dict[str, List[str]] = defaultdict(list)

        for e in filtered:
            ic, ip = init_map.get(e.child), init_map.get(e.parent)
            if not ic or not ip:
                continue
            zc, d3c, _ = ic
            zp, d3p, _ = ip
            pairs = []
            # Strictly require the source endpoint to be in Division 3 (src_d3 == 1)
            if zc == source_zimu and d3c == 1 and zp in candidate_targets:
                pairs.append((zp, d3p, f"{e.child}({zc})<-{e.parent}({zp})"))
            if zp == source_zimu and d3p == 1 and zc in candidate_targets:
                if not (zc == source_zimu and d3c == 1 and zp == zc):
                    pairs.append((zc, d3c, f"{e.child}({zc})<-{e.parent}({zp})"))
            for tgt_z, tgt_d3, label in pairs:
                all_edges[tgt_z] += 1
                if tgt_d3 == 1:
                    same_d3_edges[tgt_z] += 1
                else:
                    cross_d3_edges[tgt_z] += 1
                    cross_d3_fams[tgt_z].add(node_to_root[e.child])
                    if len(cross_d3_examples[tgt_z]) < 8:
                        cross_d3_examples[tgt_z].append(label)

        bg_non_d3 = Counter()
        for ch, (z, d3, _) in init_map.items():
            if d3 == 0 and z in candidate_targets:
                bg_non_d3[z] += 1
        tot_cross = sum(cross_d3_edges.values())
        tot_bg = sum(bg_non_d3.values())

        lift = {}
        for z in candidate_targets:
            obs_share = cross_d3_edges[z] / tot_cross if tot_cross else 0.0
            exp_share = bg_non_d3[z] / tot_bg if tot_bg else 0.0
            lift[z] = {
                "all_edges": all_edges[z],
                "same_div3_edges": same_d3_edges[z],
                "cross_div3_edges": cross_d3_edges[z],
                "cross_div3_families": len(cross_d3_fams[z]),
                "obs_cross_share": round(obs_share, 4),
                "bg_non_d3_share": round(exp_share, 4),
                "obs_over_exp_lift": round(obs_share / exp_share, 2) if exp_share > 0 else None,
                "examples": cross_d3_examples[z][:5],
            }
        return {
            "total_all_edges": sum(all_edges.values()),
            "total_same_div3_edges": sum(same_d3_edges.values()),
            "total_cross_div3_edges": tot_cross,
            "by_target": lift,
        }

    guttural_targets = ["匣", "見", "溪", "疑", "曉", "影"]
    labial_targets = ["並", "幫", "滂", "明"]
    alveolar_targets = ["定", "端", "透", "泥"]

    return {
        "guangyun_seat_distribution": {k: dict(sorted(v.items())) for k, v in sorted(seat_dist.items())},
        "qun_to_gutturals": contact_profile("羣", guttural_targets, mono_init),
        "qun_to_gutturals_primary_all": contact_profile("羣", guttural_targets, primary_init),
        "yun_wei_to_gutturals": contact_profile("云", guttural_targets, mono_init),
        "yun_wei_to_gutturals_primary_all": contact_profile("云", guttural_targets, primary_init),
        "baseline_bing_div3_to_labials": contact_profile("並", labial_targets, mono_init),
        "baseline_cheng_div3_to_alveolars": contact_profile("澄", alveolar_targets, mono_init),
    }


def write_markdown_summary(report: dict, out_path: Path) -> None:
    lines: List[str] = [
        "# Phase 1 快速排雷诊断报告",
        "",
        "## 0. 数据抽取概览（零泄漏）",
        f"- 《说文》正文唯一字头数（已剔除宋代【新附字】 `{report['extraction']['xinfu_skipped']}` 条）：`{report['extraction']['unique_headwords']}`",
        f"- 抽取谐声边总数：`{report['extraction']['total_edges']}`",
        f"- 分级边统计：`{report['extraction']['edge_type_counts']}`",
        f"- 未解析含「聲」`shX` 条数：`{report['extraction']['unparsed_shx_count']}`",
        "",
        "## 1. Audit 1：Pilot 0 阴性对照跨部污染核查",
        "",
        "| 按中古《广韵》抓的筐 | 《说文》单读字数 | 有王力标签字数 | 王力目标部纯度 | 王∩黄共识单部字数 | 混入的真实分布 Top 4 |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for k, v in report["audit1"]["contamination"].items():
        pct = f"{v['target_wl_share']*100:.1f}%" if v["target_wl_share"] is not None else "—"
        top4 = ", ".join(f"{a}:{b}" for a, b in v["top_wl_distribution"][:4])
        lines.append(f"| `{k}` | {v['total_sw_mono_chars']} | {v['known_wl_chars']} | **{pct}** | {v['consensus_wl_hk_chars']} | {top4} |")

    lines += [
        "",
        "### 关键韵目声母准入结构性零值（纯《广韵》25,528 条统计）",
        "",
        "| 韵目 | 总条数 | 唇 | 舌 | 齿 | 牙喉 | 零值声母组 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for r in ["凡", "乏", "嚴", "業", "元", "添", "帖", "談", "盍", "鹽", "葉", "寒", "桓", "唐", "陽"]:
        info = report["audit1"]["structural_zeros"][r]
        p = info["places"]
        zs = ", ".join(info["zero_places"]) if info["zero_places"] else "无"
        lines.append(f"| `{r}` | {info['total_gy_rows']} | {p['唇']} | {p['舌']} | {p['齿']} | {p['牙喉']} | {zs} |")

    lines += [
        "",
        "## 2. Audit 2：深/咸摄独立家族、桥边审计与正声/亦声/省声消融",
        "",
        "| 边集层级 | 总边数 | 连通分量 | 最大 5 分量规模 | 跨部重桥(min≥4) | `添`独立家族 / 边(`添↔覃咸` vs `添↔談銜`) | `帖`独立家族 / 边(`帖↔洽` vs `帖↔盍狎`) |",
        "|---|---:|---:|---|---:|---|---|",
    ]
    for tname, tr in report["audit2"].items():
        t1 = tr["tian_vs_tan_xian"]
        t2 = tr["tie_vs_he_xia"]
        lines.append(
            f"| `{tname}` | {tr['total_edges']} | {tr['num_components']} | {tr['top10_component_sizes'][:5]} | "
            f"{tr['cross_wl_heavy_bridges_count']} | {t1['independent_families_with_div4']} 家族 / {t1['edges_involving_div4']} 边 "
            f"({t1['cross_a_edge_count']} vs **{t1['cross_b_edge_count']}**) | "
            f"{t2['independent_families_with_div4']} 家族 / {t2['edges_involving_div4']} 边 "
            f"({t2['cross_a_edge_count']} vs **{t2['cross_b_edge_count']}**) |"
        )

    lines += [
        "",
        "### 含 `添` 韵字的独立谐声家族明细（`direct_plus_yisheng`）",
        "",
    ]
    for fam in report["audit2"]["direct_plus_yisheng"]["families_m"]:
        if fam["has_tian"]:
            lines.append(
                f"- **{fam['rep']}**（系列总字 {fam['total_comp_size']}，`-m` 单读 {fam['mono_m_count']} 字）：`{fam['rimes']}`，声母 `{fam['places']}`"
            )

    lines += [
        "",
        "### 含 `帖` 韵字的独立谐声家族明细（`direct_plus_yisheng`）",
        "",
    ]
    for fam in report["audit2"]["direct_plus_yisheng"]["families_p"]:
        if fam["has_tie"]:
            lines.append(
                f"- **{fam['rep']}**（系列总字 {fam['total_comp_size']}，`-p` 单读 {fam['mono_p_count']} 字）：`{fam['rimes']}`"
            )

    lines += [
        "",
        "## 3. Audit 3：古声母 `羣(群) / 云(為)` 跨三等公平赛道摸底",
        "",
        "### 3.1 `羣` 母（仅三等）→ 喉牙六母：全边 vs 跨三等公平赛道",
        "",
        "| 目标声母 | 全边数 | 同三等边 | **跨三等边** | **跨三等独立家族** | 跨三等占比 | 非三等背景占比 | **提升度 (Obs/Exp)** | 例边 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for z, info in report["audit3"]["qun_to_gutturals"]["by_target"].items():
        ex = ", ".join(info["examples"][:3])
        lines.append(
            f"| `{z}` | {info['all_edges']} | {info['same_div3_edges']} | **{info['cross_div3_edges']}** | "
            f"**{info['cross_div3_families']}** | {info['obs_cross_share']*100:.1f}% | {info['bg_non_d3_share']*100:.1f}% | "
            f"**{info['obs_over_exp_lift']}x** | {ex} |"
        )

    lines += [
        "",
        "#### 敏感性复核（含多音字首读：`羣` / `云` 跨三等边与家族）",
        "",
        "| 源母 → 目标声母 | 跨三等边（含首读） | 跨三等独立家族 | 跨三等占比 | 提升度 (Obs/Exp) |",
        "|---|---:|---:|---:|---:|",
    ]
    for src_label, key in [("羣", "qun_to_gutturals_primary_all"), ("云(為)", "yun_wei_to_gutturals_primary_all")]:
        for z in ["匣", "見", "溪", "疑", "曉", "影"]:
            info = report["audit3"][key]["by_target"][z]
            lines.append(
                f"| `{src_label} → {z}` | {info['cross_div3_edges']} | {info['cross_div3_families']} | "
                f"{info['obs_cross_share']*100:.1f}% | {info['obs_over_exp_lift']}x |"
            )

    lines += [
        "",
        "### 3.2 `云(為)` 母（仅三等）→ 喉牙六母：全边 vs 跨三等公平赛道",
        "",
        "| 目标声母 | 全边数 | 同三等边 | **跨三等边** | **跨三等独立家族** | 跨三等占比 | 非三等背景占比 | **提升度 (Obs/Exp)** | 例边 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for z, info in report["audit3"]["yun_wei_to_gutturals"]["by_target"].items():
        ex = ", ".join(info["examples"][:3])
        lines.append(
            f"| `{z}` | {info['all_edges']} | {info['same_div3_edges']} | **{info['cross_div3_edges']}** | "
            f"**{info['cross_div3_families']}** | {info['obs_cross_share']*100:.1f}% | {info['bg_non_d3_share']*100:.1f}% | "
            f"**{info['obs_over_exp_lift']}x** | {ex} |"
        )

    lines += [
        "",
        "### 3.3 全浊基线对照：`澄` 母（舌上仅二三等）→ 舌头四母（跨三等）",
        "",
        "| 目标声母 | 跨三等边 | 跨三等独立家族 | 跨三等占比 | 非三等背景占比 | 提升度 (Obs/Exp) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for z, info in report["audit3"]["baseline_cheng_div3_to_alveolars"]["by_target"].items():
        lines.append(
            f"| `{z}` | {info['cross_div3_edges']} | {info['cross_div3_families']} | "
            f"{info['obs_cross_share']*100:.1f}% | {info['bg_non_d3_share']*100:.1f}% | {info['obs_over_exp_lift']}x |"
        )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    gy = load_guangyun()
    edges, ext_stats = load_shuowen_xiesheng()
    audit_labels = load_audit_labels()

    report = {
        "extraction": ext_stats,
        "audit1": run_audit1_contamination_and_zeros(gy, edges, audit_labels),
        "audit2": run_audit2_shen_xian_families(gy, edges, audit_labels),
        "audit3": run_audit3_initials_cross_div3(gy, edges),
    }

    json_path = OUTPUT_DIR / "phase1_diagnostics.json"
    md_path = OUTPUT_DIR / "phase1_diagnostics.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_summary(report, md_path)

    print(f"Saved: {json_path}")
    print(f"Saved: {md_path}")
    print("\n" + md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
