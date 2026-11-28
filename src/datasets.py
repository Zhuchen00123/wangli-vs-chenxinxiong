"""Zero-leakage dataset builders for Track A (Negative Controls) and Track B (Blind Tests).

Strict architectural separation:
  - `build_track_b_benchmarks()` NEVER calls `load_audit_labels()` and NEVER accesses
    any Old Chinese rhyme-group annotations (Wang Li, Huang Kan, or Chen Xinxiong).
  - `build_track_a_controls()` builds the 6 traditional consensus single-group controls:
      * Track A-1 (pure Guangyun, zero OC prior): 陽部 (唐陽), 蒸部 (登蒸)
      * Track A-2 (Wang Li ∩ Huang Kan consensus intersection to remove MC bucket
        contamination): 纯魚部, 纯東部, 纯耕部, 纯元部
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from .config import CONSENSUS_SINGLE_GROUPS
from .data_loader import (
    GuangyunReading,
    XieshengEdge,
    build_families,
    compute_rime_place_compatibility,
    load_audit_labels,
    load_guangyun,
    load_shuowen_xiesheng,
)
from .model_a import FamilyDataset, PLACE_TO_IDX, PLACES


def compute_pure_guangyun_rime_features(
    gy: Dict[str, List[GuangyunReading]],
    rimes: Sequence[str],
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Compute binary initial-place admissibility mask (P, R) and pure MC rime features.

    Strictly computed from full 25,528-row Guangyun (zero Old Chinese leakage).
    """
    R = len(rimes)
    P = len(PLACES)
    place_compat = compute_rime_place_compatibility(gy)
    mask = np.zeros((P, R), dtype=float)

    kh_he = np.zeros(R, dtype=float)
    d1 = np.zeros(R, dtype=float)
    d2 = np.zeros(R, dtype=float)
    d3 = np.zeros(R, dtype=float)
    d4 = np.zeros(R, dtype=float)
    d_lin = np.zeros(R, dtype=float)

    by_r = defaultdict(list)
    for rds in gy.values():
        for rd in rds:
            by_r[rd.base_rime].append(rd)

    for j, r in enumerate(rimes):
        pc = place_compat.get(r, {})
        for p_idx, p_name in enumerate(PLACES):
            if pc.get(p_name, 0) > 0:
                mask[p_idx, j] = 1.0

        rds = by_r.get(r, [])
        n = max(len(rds), 1)
        kh_he[j] = sum(1 for x in rds if x.kaihe == "合") / n
        d1[j] = sum(1 for x in rds if x.deng == 1) / n
        d2[j] = sum(1 for x in rds if x.deng == 2) / n
        d3[j] = sum(1 for x in rds if x.deng == 3) / n
        d4[j] = sum(1 for x in rds if x.deng == 4) / n
        d_lin[j] = sum(x.deng for x in rds) / n

    features = {
        "kaihe": kh_he,
        "div1": d1,
        "div2": d2,
        "div3": d3,
        "div4": d4,
        "div_linear": d_lin,
    }
    return mask, features


def build_family_dataset(
    name: str,
    target_rimes: Sequence[str],
    gy: Dict[str, List[GuangyunReading]],
    edges: Sequence[XieshengEdge],
    allowed_edge_types: Set[str] = frozenset({"direct", "yisheng", "text_direct", "text_yisheng"}),
    same_she_set: Optional[Set[str]] = None,
    strict_target_coda_nodes: bool = False,
    require_unique_place: bool = False,
    require_global_mono: bool = False,
    consensus_filter_chars: Optional[Set[str]] = None,
    min_family_size: int = 2,
) -> FamilyDataset:
    """Build a FamilyDataset for a set of pure Middle Chinese base rimes.

    Parameters
    ----------
    same_she_set : Optional[Set[str]]
        Restrict Union-Find edges to nodes appearing in these pure MC she (攝), e.g.
        {"深", "咸"} (homorganic labial-coda -m/-p macro-bucket, keeping 帖<-占, 墊<-執,
        泛<-乏 while blocking unrelated cross-place bridges like 枼<-世, 疌<-屮).
    strict_target_coda_nodes : bool
        If True, restrict Union-Find nodes strictly to characters with at least one
        reading inside `target_rimes` (single-coda subgraph sensitivity check).
    require_unique_place : bool
        If True, exclude characters that have >1 coarse initial place inside `target_rimes`.
    require_global_mono : bool
        If True, require a character to have only a single base_rime across ALL of Guangyun
        (not merely unique within `target_rimes`).
    consensus_filter_chars : Optional[Set[str]]
        Strictly for Track A-2 consensus negative control calibration ONLY!
        Must NEVER be passed for Track B blind positive controls or controversies.
    """
    rimes = list(target_rimes)
    rime_to_idx = {r: i for i, r in enumerate(rimes)}
    target_set = set(rimes)

    # Select characters with a unique base_rime inside target_rimes (plus optional stricter filters)
    mono: Dict[str, GuangyunReading] = {}
    for ch, rds in gy.items():
        if consensus_filter_chars is not None and ch not in consensus_filter_chars:
            continue
        in_t = [r for r in rds if r.base_rime in target_set]
        if not in_t:
            continue
        if len({r.base_rime for r in in_t}) != 1:
            continue
        if require_global_mono and len({r.base_rime for r in rds}) != 1:
            continue
        if require_unique_place and len({r.coarse_place for r in in_t}) != 1:
            continue
        mono[ch] = in_t[0]

    restrict_nodes: Optional[Set[str]] = None
    if strict_target_coda_nodes:
        restrict_nodes = {ch for ch, rds in gy.items() if any(r.base_rime in target_set for r in rds)}
    elif same_she_set is not None:
        restrict_nodes = {ch for ch, rds in gy.items() if any(r.she in same_she_set for r in rds)}

    if consensus_filter_chars is not None:
        restrict_nodes = (restrict_nodes & consensus_filter_chars) if restrict_nodes is not None else set(consensus_filter_chars)

    comps, _, filtered = build_families(edges, set(allowed_edge_types), restrict_nodes=restrict_nodes)

    family_ids: List[str] = []
    family_reps: List[str] = []
    rows_spr: List[np.ndarray] = []

    for root, members in sorted(comps.items()):
        m_valid = [m for m in members if m in mono]
        if len(m_valid) < min_family_size:
            continue
        mat = np.zeros((len(PLACES), len(rimes)), dtype=int)
        for ch in m_valid:
            rd = mono[ch]
            mat[PLACE_TO_IDX[rd.coarse_place], rime_to_idx[rd.base_rime]] += 1

        # Representative phonetic head = highest parent out-degree inside component
        mem_set = set(members)
        parent_deg = Counter(e.parent for e in filtered if e.child in mem_set and e.parent in mem_set)
        rep = parent_deg.most_common(1)[0][0] if parent_deg else root

        family_ids.append(root)
        family_reps.append(rep)
        rows_spr.append(mat)

    counts_spr = np.stack(rows_spr, axis=0) if rows_spr else np.zeros((0, len(PLACES), len(rimes)), dtype=int)
    place_mask, rime_features = compute_pure_guangyun_rime_features(gy, rimes)

    # Sort families deterministically by size desc, then rep
    order = sorted(range(len(family_ids)), key=lambda i: (-int(counts_spr[i].sum()), family_reps[i], family_ids[i]))
    return FamilyDataset(
        name=name,
        rimes=rimes,
        family_ids=[family_ids[i] for i in order],
        family_reps=[family_reps[i] for i in order],
        counts_spr=counts_spr[order],
        place_mask=place_mask,
        rime_features=rime_features,
    )


def build_track_b_benchmarks(
    gy: Optional[Dict[str, List[GuangyunReading]]] = None,
    edges: Optional[Sequence[XieshengEdge]] = None,
    allowed_edge_types: Set[str] = frozenset({"direct", "yisheng", "text_direct", "text_yisheng"}),
    strict_target_coda_nodes: bool = False,
    require_unique_place: bool = False,
    require_global_mono: bool = False,
) -> Dict[str, FamilyDataset]:
    """Construct Track B (Zero-Leakage Blind Evaluation) datasets ONLY.

    NEVER calls `load_audit_labels()` and NEVER touches any Old Chinese labels.
    """
    if gy is None:
        gy = load_guangyun()
    if edges is None:
        edges, _ = load_shuowen_xiesheng(exclude_xinfu=True)

    return {
        "POS_脂微(止蟹核心)": build_family_dataset(
            "POS_脂微(止蟹核心)", ["脂", "微", "皆", "灰", "齊"], gy, edges, allowed_edge_types,
            same_she_set={"止", "蟹"},
            strict_target_coda_nodes=strict_target_coda_nodes,
            require_unique_place=require_unique_place,
            require_global_mono=require_global_mono,
        ),
        "CORE_深咸阳声(-m)": build_family_dataset(
            "CORE_深咸阳声(-m)", ["侵", "覃", "談", "鹽", "添", "咸", "銜", "嚴", "凡"],
            gy, edges, allowed_edge_types,
            same_she_set={"深", "咸"},
            strict_target_coda_nodes=strict_target_coda_nodes,
            require_unique_place=require_unique_place,
            require_global_mono=require_global_mono,
        ),
        "CORE_深咸入声(-p)": build_family_dataset(
            "CORE_深咸入声(-p)", ["緝", "合", "盍", "葉", "帖", "洽", "狎", "業", "乏"],
            gy, edges, allowed_edge_types,
            same_she_set={"深", "咸"},
            strict_target_coda_nodes=strict_target_coda_nodes,
            require_unique_place=require_unique_place,
            require_global_mono=require_global_mono,
        ),
    }


def build_track_a_controls(
    gy: Optional[Dict[str, List[GuangyunReading]]] = None,
    edges: Optional[Sequence[XieshengEdge]] = None,
    allowed_edge_types: Set[str] = frozenset({"direct", "yisheng", "text_direct", "text_yisheng"}),
) -> Dict[str, FamilyDataset]:
    """Construct Track A (6 Traditional Consensus Single-Group Negative Controls)."""
    if gy is None:
        gy = load_guangyun()
    if edges is None:
        edges, _ = load_shuowen_xiesheng(exclude_xinfu=True)
    audit_labels = load_audit_labels()

    def consensus_chars(group_name: str) -> Set[str]:
        wl_t, hk_t = CONSENSUS_SINGLE_GROUPS[group_name]
        return {
            ch for ch, lab in audit_labels.items()
            if lab.get("wl_sw") == wl_t and lab.get("hk_sw") == hk_t
        }

    return {
        # Track A-1: Pure Guangyun zero-prior negative controls
        "NEG_陽部(唐陽)": build_family_dataset(
            "NEG_陽部(唐陽)", ["唐", "陽"], gy, edges, allowed_edge_types, same_she_set={"宕"}
        ),
        "NEG_蒸部(登蒸)": build_family_dataset(
            "NEG_蒸部(登蒸)", ["登", "蒸"], gy, edges, allowed_edge_types, same_she_set={"曾"}
        ),
        # Track A-2: Wang Li ∩ Huang Kan single-group consensus negative controls (contamination removed)
        "NEG_纯魚部(共识)": build_family_dataset(
            "NEG_纯魚部(共识)", ["模", "魚", "麻"], gy, edges, allowed_edge_types,
            same_she_set={"遇", "假"}, consensus_filter_chars=consensus_chars("魚部"),
        ),
        "NEG_纯東部(共识)": build_family_dataset(
            "NEG_纯東部(共识)", ["東", "鍾", "江"], gy, edges, allowed_edge_types,
            same_she_set={"通", "江"}, consensus_filter_chars=consensus_chars("東部"),
        ),
        "NEG_纯耕部(共识)": build_family_dataset(
            "NEG_纯耕部(共识)", ["庚", "耕", "清", "青"], gy, edges, allowed_edge_types,
            same_she_set={"梗"}, consensus_filter_chars=consensus_chars("耕部"),
        ),
        "NEG_纯元部(共识)": build_family_dataset(
            "NEG_纯元部(共识)", ["寒", "桓", "刪", "山", "元", "仙", "先"], gy, edges, allowed_edge_types,
            same_she_set={"山"}, consensus_filter_chars=consensus_chars("元部"),
        ),
    }


def build_standard_benchmarks(
    gy: Optional[Dict[str, List[GuangyunReading]]] = None,
    edges: Optional[Sequence[XieshengEdge]] = None,
    allowed_edge_types: Set[str] = frozenset({"direct", "yisheng", "text_direct", "text_yisheng"}),
) -> Dict[str, FamilyDataset]:
    """Construct the complete unified benchmark suite (6 Negative Controls + Positive Control + 2 Core Battles)."""
    if gy is None:
        gy = load_guangyun()
    if edges is None:
        edges, _ = load_shuowen_xiesheng(exclude_xinfu=True)
    out = build_track_a_controls(gy, edges, allowed_edge_types)
    out.update(build_track_b_benchmarks(gy, edges, allowed_edge_types))
    return out
