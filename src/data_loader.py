"""Zero-leakage data loaders for Guangyun and Shuowen xiesheng graphs.

Strict separation:
  - `load_guangyun()` and `load_shuowen_xiesheng()` NEVER read any Old Chinese
    rhyme-group labels (wlgy, hkgy, Wang Li 002).
  - `load_audit_labels()` is strictly isolated for Track A-2 consensus negative
    controls, Phase 1 contamination diagnostics, and post-hoc evaluation only.
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import openpyxl

from .config import (
    GUANGYUN_XLSX_IN_ZIP,
    SHUOWEN_ENTRIES_JSONL,
    SINICA_SHANGGU_ZIP,
    SINICA_YUNSHU_ZIP,
    WANGLI_OC_XLSX_IN_ZIP,
    YUNMU_NORMALIZE,
    YUNMU_TO_BASE,
    ZIMU_TO_COARSE_PLACE,
    ZIMU_TO_FINE_PLACE,
)


@dataclass(frozen=True)
class GuangyunReading:
    char: str
    she: str
    tone: str
    yunmu: str
    base_rime: str
    zimu: str
    coarse_place: str
    fine_place: str
    kaihe: str
    deng: int
    qingzhuo: str
    shangzi: Optional[str]
    xiazi: Optional[str]


@dataclass(frozen=True)
class XieshengEdge:
    child: str
    parent: str
    edge_type: str  # 'direct' | 'yisheng' | 'shengsheng' | 'text_direct' | 'text_yisheng'
    source_field: str  # 'shX' | 'shuowen_text'
    raw_text: str


class UnionFind:
    """Deterministic Union-Find keyed by character."""

    def __init__(self) -> None:
        self.parent: Dict[str, str] = {}

    def find(self, x: str) -> str:
        if x not in self.parent:
            self.parent[x] = x
            return x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if ra < rb:
            self.parent[rb] = ra
        else:
            self.parent[ra] = rb

    def components(self) -> Dict[str, List[str]]:
        groups: Dict[str, List[str]] = defaultdict(list)
        for node in sorted(self.parent):
            groups[self.find(node)].append(node)
        return dict(groups)


def load_guangyun() -> Dict[str, List[GuangyunReading]]:
    """Load pure Middle Chinese readings from 020 韻書_廣韻.xlsx ('01 廣韻')."""
    by_char: Dict[str, List[GuangyunReading]] = defaultdict(list)
    with zipfile.ZipFile(SINICA_YUNSHU_ZIP) as zf:
        wb = openpyxl.load_workbook(io.BytesIO(zf.read(GUANGYUN_XLSX_IN_ZIP)), read_only=True)
        ws = wb["01 廣韻"]
        for idx, row in enumerate(ws.iter_rows(values_only=True)):
            if idx == 0:
                continue
            ch = row[1]
            if not ch:
                continue
            ch = str(ch).strip()
            she = str(row[2]).strip()
            tone = str(row[3]).strip()
            raw_yun = str(row[4]).strip()
            yunmu = YUNMU_NORMALIZE.get(raw_yun, raw_yun)
            base_rime = YUNMU_TO_BASE.get(yunmu, yunmu)
            zimu = str(row[5]).strip()
            kaihe = str(row[6]).strip()
            deng = int(row[7])
            qingzhuo = str(row[8]).strip()
            by_char[ch].append(
                GuangyunReading(
                    char=ch,
                    she=she,
                    tone=tone,
                    yunmu=yunmu,
                    base_rime=base_rime,
                    zimu=zimu,
                    coarse_place=ZIMU_TO_COARSE_PLACE[zimu],
                    fine_place=ZIMU_TO_FINE_PLACE[zimu],
                    kaihe=kaihe,
                    deng=deng,
                    qingzhuo=qingzhuo,
                    shangzi=str(row[9]).strip() if row[9] else None,
                    xiazi=str(row[10]).strip() if row[10] else None,
                )
            )
        wb.close()
    return dict(by_char)


def compute_rime_place_compatibility(
    gy: Dict[str, List[GuangyunReading]],
) -> Dict[str, Dict[str, int]]:
    """Empirically tabulate coarse initial-place counts per Guangyun base_rime.

    Used to inspect structural zeros (e.g., 凡/乏 labial-only, 嚴/業 velar/laryngeal-only,
    元 lacking alveolar/dental) strictly from pure Middle Chinese data.
    """
    counts: Dict[str, Counter] = defaultdict(Counter)
    for readings in gy.values():
        for r in readings:
            counts[r.base_rime][r.coarse_place] += 1
    return {rime: dict(cnt) for rime, cnt in counts.items()}


# Strict regexes for extracting explicit Shuowen phonetic components (following Wang Ning's tiers)
# Exclude only punctuation/whitespace/digits/Latin and structural keyword '聲'/'省' so valid
# phonetic glyphs like 若, 又, 亦, 曰, 一, 从 are NEVER dropped.
_NON_GLYPH = r"\s，。、；：！？「」『』（）\(\)\[\]‖\.\,\dA-Za-z"
_GLYPH = rf"[^{_NON_GLYPH}省聲]"

_RE_SHENGSHENG = re.compile(rf"({_GLYPH})省聲")
_RE_YISHENG = re.compile(rf"({_GLYPH})亦聲")
_RE_DIRECT_SHX = re.compile(rf"({_GLYPH})聲")
# Patterns marking non-phonetic prose mentions of 聲 ('sound/voice') or classical quotations
# Careful: genuine phonetics like '从示其聲' or '从艸無聲' MUST NOT be excluded!
_RE_QUOTE_CLAUSE = re.compile(r"(?:詩|書|易|傳|禮|雅|令)曰")
_RE_PROSE_SOUND = re.compile(
    r"(?:取其聲|象其聲|其聲(?=[^‖；。])|象聲(?:气|上)|惡聲也|一曰[^‖；。]*(?:無聲|鳴聲|悲聲|痛聲|病聲))"
)
# In full shuowen_text, only trust phonetic statements anchored by '从...' or punctuation before X聲
# so definitions like '鳥聲也' / '其聲舒揚' are never misparsed as phonetic compounds.
_RE_TXT_YISHENG = re.compile(rf"(?:从[^。，、；]*?[，、]?|，)({_GLYPH})亦聲")
_RE_TXT_DIRECT = re.compile(rf"(?:从[^。，、；]{{1,8}}?[，、]?)({_GLYPH})聲(?=。|，|；|讀|一曰|$)")


def _parse_phonetic_from_shx(headword: str, shx: str) -> List[XieshengEdge]:
    edges: List[XieshengEdge] = []
    if not shx or "聲" not in shx:
        return edges
    segments = [seg.strip() for seg in re.split(r"[‖；。]", shx) if seg.strip()]
    seen: Set[Tuple[str, str]] = set()
    for seg in segments:
        if "聲" not in seg:
            continue
        if _RE_PROSE_SOUND.search(seg):
            continue
        if "象" in seg and "从" not in seg and not seg.endswith("聲"):
            continue
        is_quote = bool(_RE_QUOTE_CLAUSE.search(seg))
        # 1. 省聲 (note: '亦省聲' means phonetic glyph is 亦, abbreviated!)
        for m in _RE_SHENGSHENG.finditer(seg):
            p = m.group(1)
            if p != headword and (p, "shengsheng") not in seen:
                edges.append(XieshengEdge(headword, p, "shengsheng", "shX", shx))
                seen.add((p, "shengsheng"))
        seg_clean = _RE_SHENGSHENG.sub("", seg)
        # 2. 亦聲 (allowed even after a quote like 㓝: '易曰井法也井亦聲')
        for m in _RE_YISHENG.finditer(seg_clean):
            p = m.group(1)
            if p != headword and (p, "yisheng") not in seen:
                edges.append(XieshengEdge(headword, p, "yisheng", "shX", shx))
                seen.add((p, "yisheng"))
        seg_clean = _RE_YISHENG.sub("", seg_clean)
        # 3. Direct X聲 (never extract from quotation clauses like '詩曰有𧬨其聲' / '詩曰鑾聲鉞鉞')
        if is_quote:
            continue
        for m in _RE_DIRECT_SHX.finditer(seg_clean):
            p = m.group(1)
            if p in {"亦", "闕"}:
                continue
            if p != headword and (p, "direct") not in seen:
                edges.append(XieshengEdge(headword, p, "direct", "shX", shx))
                seen.add((p, "direct"))
    return edges


def _parse_phonetic_from_text_fallback(headword: str, txt: str) -> List[XieshengEdge]:
    edges: List[XieshengEdge] = []
    if not txt or "聲" not in txt or "从" not in txt:
        return edges
    # Restrict to clauses after the first '从' to avoid glosses like '鳥聲也。从鳥从口。'
    pos = txt.find("从")
    tail = txt[pos:]
    # Stop at '讀若' or '一曰' or '凡X之屬'
    tail = re.split(r"凡.之屬", tail)[0]
    seen: Set[Tuple[str, str]] = set()
    for m in _RE_SHENGSHENG.finditer(tail):
        p = m.group(1)
        if p != headword and (p, "shengsheng") not in seen:
            edges.append(XieshengEdge(headword, p, "shengsheng", "shuowen_text", txt[:60]))
            seen.add((p, "shengsheng"))
    tail_clean = _RE_SHENGSHENG.sub("", tail)
    for m in _RE_TXT_YISHENG.finditer(tail_clean):
        p = m.group(1)
        if p != headword and (p, "text_yisheng") not in seen:
            edges.append(XieshengEdge(headword, p, "text_yisheng", "shuowen_text", txt[:60]))
            seen.add((p, "text_yisheng"))
    tail_clean = _RE_TXT_YISHENG.sub("", tail_clean)
    for m in _RE_TXT_DIRECT.finditer(tail_clean):
        p = m.group(1)
        if p != headword and (p, "text_direct") not in seen:
            edges.append(XieshengEdge(headword, p, "text_direct", "shuowen_text", txt[:60]))
            seen.add((p, "text_direct"))
    return edges


def load_shuowen_xiesheng(exclude_xinfu: bool = True) -> Tuple[List[XieshengEdge], Dict[str, dict]]:
    """Extract tiered phonetic edges from Shuowen entries.jsonl (zero OC label access).

    By default excludes Song-dynasty 【新附字】 (Xu Xuan additions ~986 AD) so only
    genuine Han-dynasty Shuowen main entries enter Old Chinese hypothesis tests.
    """
    edges: List[XieshengEdge] = []
    seen_pairs: Set[Tuple[str, str, str]] = set()
    headwords: Set[str] = set()
    edge_counts = Counter()
    unparsed_shx: List[Tuple[str, str]] = []
    xinfu_skipped = 0

    with open(SHUOWEN_ENTRIES_JSONL, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx == 0:
                continue  # _meta header
            rec = json.loads(line)
            ident = rec["identity"]
            hw = (ident.get("entry_form_headword") or ident.get("dbkz") or "").strip()
            if not hw:
                continue
            sw_orig = rec["analysis_layers"]["shuowen_original"]
            shx = (sw_orig.get("shX") or "").strip()
            txt = (sw_orig.get("shuowen_text") or "").strip()
            if exclude_xinfu and ("新附" in txt or "新附" in shx):
                xinfu_skipped += 1
                continue
            headwords.add(hw)

            found = _parse_phonetic_from_shx(hw, shx)
            if not found and "聲" in shx:
                unparsed_shx.append((hw, shx))
            if not found and "聲" in txt:
                found = _parse_phonetic_from_text_fallback(hw, txt)

            for e in found:
                key = (e.child, e.parent, e.edge_type)
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    edges.append(e)
                    edge_counts[e.edge_type] += 1

    stats = {
        "unique_headwords": len(headwords),
        "xinfu_skipped": xinfu_skipped,
        "total_edges": len(edges),
        "edge_type_counts": dict(edge_counts),
        "unparsed_shx_count": len(unparsed_shx),
        "unparsed_shx_samples": unparsed_shx[:20],
    }
    return edges, stats


def build_families(
    edges: Sequence[XieshengEdge],
    allowed_types: Set[str],
    restrict_nodes: Optional[Set[str]] = None,
) -> Tuple[Dict[str, List[str]], Dict[str, str], List[XieshengEdge]]:
    """Build connected phonetic families (Union-Find) using specified edge tiers.

    If `restrict_nodes` is provided (e.g., pure Middle Chinese same-coda nodes like all
    深/咸摄 characters), only edges whose BOTH endpoints fall in `restrict_nodes` are
    used to merge components—preventing external cross-coda bridges (like 枼<-世 or 疌<-屮)
    from gluing unrelated phonetic families together (zero OC label leakage).
    """
    filtered = [
        e for e in edges
        if e.edge_type in allowed_types
        and (restrict_nodes is None or (e.child in restrict_nodes and e.parent in restrict_nodes))
    ]
    uf = UnionFind()
    for e in filtered:
        uf.union(e.child, e.parent)
    comps = uf.components()
    node_to_root = {node: root for root, members in comps.items() for node in members}
    return comps, node_to_root, filtered


def find_bridges(
    edges: Sequence[XieshengEdge],
    allowed_types: Optional[Set[str]] = None,
) -> List[Tuple[str, str, int, int, List[str]]]:
    """Tarjan bridge-finding on the undirected xiesheng graph.

    Returns bridges as (u, v, comp_size_u_side, comp_size_v_side, edge_types)
    for auditing 'single-link glue' between large subfamilies.
    """
    adj: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    for e in edges:
        if allowed_types is not None and e.edge_type not in allowed_types:
            continue
        if e.child == e.parent:
            continue
        adj[e.child][e.parent].append(e.edge_type)
        adj[e.parent][e.child].append(e.edge_type)

    # Iterative Tarjan to avoid recursion limits
    disc: Dict[str, int] = {}
    low: Dict[str, int] = {}
    parent: Dict[str, Optional[str]] = {}
    subsize: Dict[str, int] = {}
    comp_root: Dict[str, str] = {}
    comp_total: Dict[str, int] = {}
    timer = 0
    raw_bridges: List[Tuple[str, str]] = []

    for start in sorted(adj):
        if start in disc:
            continue
        parent[start] = None
        stack: List[Tuple[str, object]] = [(start, iter(sorted(adj[start])))]
        order: List[str] = []
        disc[start] = low[start] = timer
        timer += 1
        comp_root[start] = start
        order.append(start)

        while stack:
            u, it = stack[-1]
            try:
                v = next(it)
                if v not in disc:
                    parent[v] = u
                    comp_root[v] = start
                    disc[v] = low[v] = timer
                    timer += 1
                    order.append(v)
                    stack.append((v, iter(sorted(adj[v]))))
                elif v != parent[u]:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            except StopIteration:
                stack.pop()
                p = parent[u]
                if p is not None:
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if low[u] > disc[p]:
                        raw_bridges.append((p, u))

        # Compute subtree sizes bottom-up
        comp_total[start] = len(order)
        for u in reversed(order):
            s = 1
            for v in adj[u]:
                if parent.get(v) == u:
                    s += subsize[v]
            subsize[u] = s

    results = []
    for p, u in raw_bridges:
        tot = comp_total[comp_root[u]]
        su = subsize[u]
        sp = tot - su
        results.append((p, u, min(su, sp), max(su, sp), sorted(set(adj[p][u]))))
    results.sort(key=lambda x: (-x[2], -x[3], x[0], x[1]))
    return results


def load_audit_labels() -> Dict[str, Dict[str, Optional[str]]]:
    """AUDIT-ONLY loader for Wang Li (wlgy / 002) and Huang Kan (hkgy) Old Chinese groups.

    NEVER pass these labels into Track B blind clustering or inference!
    Strictly reserved for:
      1. Track A-2 consensus negative control calibration (Wang Li ∩ Huang Kan/Chen Xinxiong),
      2. Phase 1 contamination audit,
      3. Post-hoc evaluation after blind clustering completes.
    """
    labels: Dict[str, Dict[str, Optional[str]]] = defaultdict(
        lambda: {"wl_sw": None, "hk_sw": None, "wl_002": None}
    )

    with open(SHUOWEN_ENTRIES_JSONL, encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx == 0:
                continue
            rec = json.loads(line)
            ident = rec["identity"]
            hw = (ident.get("entry_form_headword") or ident.get("dbkz") or "").strip()
            if not hw:
                continue
            wl = ident.get("wlgy")
            hk = ident.get("hkgy")
            if wl and "#" in wl:
                labels[hw]["wl_sw"] = wl.split("#")[-1].strip()
            if hk and "#" in hk:
                labels[hw]["hk_sw"] = hk.split("#")[-1].strip()

    with zipfile.ZipFile(SINICA_SHANGGU_ZIP) as zf:
        wb = openpyxl.load_workbook(io.BytesIO(zf.read(WANGLI_OC_XLSX_IN_ZIP)), read_only=True)
        ws = wb[wb.sheetnames[0]]
        wl002_sets: Dict[str, Set[str]] = defaultdict(set)
        for idx, row in enumerate(ws.iter_rows(values_only=True)):
            if idx == 0:
                continue
            ch, yb = row[1], row[2]
            if ch and yb:
                wl002_sets[str(ch).strip()].add(str(yb).strip())
        wb.close()
        for ch, s in wl002_sets.items():
            if len(s) == 1:
                labels[ch]["wl_002"] = next(iter(s))
            else:
                labels[ch]["wl_002"] = "/".join(sorted(s))

    return dict(labels)
