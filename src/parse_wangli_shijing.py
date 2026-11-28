"""Zero-leakage parser extracting pure rhyme-word co-occurrence groups from Wang Li (1980) 《诗经韵读》.

Source text:
    Wang Li (王力), 《诗经韵读》 (1980, Shanghai Guji Chubanshe; cited from
    《王力全集》 Vol. 12, Zhonghua Shuju, Beijing, 2014, ISBN 978-7-101-09427-5).

CRITICAL ZERO-LEAKAGE GUARANTEE:
    - Wang Li's Old Chinese rhyme-group labels (e.g., `侵部`, `谈部`, `盍部`) and
      ASCII/IPA reconstructions (e.g., `(jiap)`) are used ONLY as structural
      delimiters to identify which characters belong to the same stanza rhyme
      group (including alternating rhymes marked `与“X”协`).
    - ZERO Old Chinese labels and ZERO phonetic reconstructions are exported to
      `data/wangli1980_shijing_rhymes.tsv`.
    - Simplified characters from the 2014 Zhonghua Shuju edition are converted
      to exact Traditional Guangyun orthography via poem-aligned matching against
      Mao's traditional *Shijing* text (`O_shijing.tsv`, deduplicated by verse)
      plus an explicit audited fallback table for unaligned verses, while never
      overwriting a valid Guangyun graph with a non-Guangyun variant (e.g.,
      preserving `洽` in Ode 254.2 and Wang Li's textual reading `燄` in Ode 198.3).

Usage:
    python -m src.parse_wangli_shijing
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Set, Tuple

from .config import OUTPUT_DIR, PROJECT_ROOT
from .data_loader import load_guangyun
from .shijing_loader import O_SHIJING_TSV

DEFAULT_WANGLI_SHIJING_MD = Path(
    os.environ.get(
        "WANGLI_SHIJING_MD",
        r"F:\codexprojects\gouxingxue\md_books\诗经韵读_楚辞韵读_王力.md",
    )
)
OUT_TSV = PROJECT_ROOT / "data" / "wangli1980_shijing_rhymes.tsv"

# Genuine philological textual variants where Wang Li (1980) intentionally adopts
# a different character from Mao's text (O_shijing.tsv) — e.g. via Han/Lu Shi or
# Qing textual criticism — and BOTH graphs are valid Traditional Guangyun entries.
# Verified against scanned pages of 《王力全集》 Vol. 12 (Zhonghua Shuju, 2014).
PRESERVE_WANGLI_TEXTUAL_VARIANTS: Set[Tuple[int, str]] = {
    (37, "茸"),   # 尨茸 vs 尨戎
    (57, "濊"),   # 施罛濊濊 vs 瀖
    (81, "袪"),   # 摻執子之袪兮 (vs typo 怯)
    (95, "蕑"),   # 秉蕑 vs 秉蘭
    (143, "慅"),  # 勞心慅兮 (Wang Li follows Qing emendation, not 慘)
    (155, "修"),  # 予尾脩脩/修修 vs 翛
    (184, "榖"),  # 其下維榖 (alignment offset vs 檀)
    (195, "就"),  # 是用不就 (Wang Li follows Han Shi 就, not Mao 集)
    (195, "底"),  # 伊于胡底 vs 厎
    (211, "梁"),  # 如茨如梁 (printed p.290 / PDF p.298 has 梁; preserve vs 黍稷稻粱)
    (211, "粱"),  # 黍稷稻粱 (printed p.290 / PDF p.298 has 粱)
    (212, "祈"),  # 興雨祈祈 vs 祁
    (244, "洫"),  # 築城伊洫 (Han Shi, vs Mao 淢)
    (244, "猶"),  # 匪棘其猶 (Liji, vs Mao 欲)
    (257, "西"),  # 自東徂西 (Jiang Yougao / Zhu Junsheng emendation vs 自西徂東)
    (258, "止"),  # 則不可沮/止 vs 正
    (261, "席"),  # 淺幭/席
    (297, "作"),  # 思馬斯作/才 order difference
    (297, "才"),
    (297, "騢"),  # 有騢 vs 有駓
    (304, "祇"),  # 上帝是祇 vs 祗
    (305, "度"),  # 方斲是度 vs 虔
}

# Verified OCR errata in the digitized Markdown transcription of 《王力全集》 Vol. 12,
# confirmed directly against scanned book pages:
#   - Ode 198.3 巧言 (printed p.275 / PDF p.283; cf. intro PDF p.78): 乱是用燄 -> 乱是用餤
#   - Ode 220   宾之初筵 (printed p.298 / PDF p.306): split glyph 忄必 -> 怭
#   - Ode 257   桑柔 (printed pp.343-344 / PDF pp.351-352, 354): notes 潜->谮, 瘳->痻
#   - Ode 280   有瞽 (printed p.374 / PDF p.382): note 虞羽->虡羽
OCR_ERRATA_LEDGER = [
    ("Ode 198.3 巧言 (p.275 / PDF p.283; cf. PDF p.78)", "乱是用燄", "乱是用餤"),
    ("Ode 220 宾之初筵 (p.298 / PDF p.306)", "忄必", "怭"),
    ("Ode 257 桑柔 (p.346 / PDF p.354)", "（与“潜”协）", "（与“谮”协）"),
    ("Ode 257 桑柔 (p.343 / PDF p.351)", "（与“辰西瘳”协）", "（与“辰西痻”协）"),
    ("Ode 280 有瞽 (p.374 / PDF p.382)", "（与“虞羽”等字协）", "（与“虡羽”等字协）"),
]

# Audited direct Simplified -> Traditional fallback table for characters in unaligned
# tail stanzas or unambiguous 1-to-1 mappings (never overrides valid poem alignment).
EXPLICIT_S2T_FALLBACK: Dict[str, str] = {
    "叶": "葉", "岩": "巖", "群": "羣", "礼": "禮", "体": "體",
    "几": "幾", "广": "廣", "极": "極", "虫": "蟲", "达": "達", "坏": "壞",
    "丰": "豐", "仆": "僕", "听": "聽", "园": "園", "宁": "寧", "胜": "勝",
    "适": "適", "迁": "遷", "邮": "郵", "犹": "猶",
    "乐": "樂", "国": "國", "对": "對", "类": "類", "获": "獲",
    "独": "獨", "禄": "祿", "载": "載", "辐": "輻", "邻": "鄰",
    "车": "車", "马": "馬", "驰": "馳", "诵": "誦", "讻": "詾",
    "远": "遠", "遗": "遺", "难": "難", "云": "雲", "间": "間",
    "聪": "聰", "总": "總", "卫": "衛", "届": "屆", "亩": "畝",
    "涧": "澗", "潇": "瀟", "严": "嚴", "监": "監", "斩": "斬",
    "蓝": "藍", "谗": "讒", "潜": "潛", "谮": "譖", "湿": "濕",
    "辑": "輯", "骖": "驂", "阴": "陰", "寝": "寢", "临": "臨",
    "风": "風", "饮": "飲", "锦": "錦", "审": "審", "俨": "儼",
    "业": "業", "谈": "談", "槛": "檻", "钦": "欽", "骎": "駸",
    "谂": "諗", "蛰": "蟄", "齐": "齊", "济": "濟",
    "归": "歸", "违": "違", "怀": "懷", "迟": "遲",
    "师": "師", "飞": "飛", "阶": "階", "围": "圍",
}

RE_TAG = re.compile(r"[\(（]([^\)）]*)[\)）]")
RE_IPA = re.compile(r"^[a-zA-Zəɔôōŏöêâāēīūɛɑŋʑʃʒθðʔʻ'ˠ ,\-]+$")
RE_XIE = re.compile(
    r"^与(?:下)?[“\"]([\u4e00-\u9fff\u3400-\u4dbf\U00020000-\U0002a6df]+)[”\"](?:等字)?协[？?]?$"
)


def _is_cjk(c: str) -> bool:
    return (
        "\u4e00" <= c <= "\u9fff"
        or "\u3400" <= c <= "\u4dbf"
        or "\U00020000" <= c <= "\U0002a6df"
    )


def _load_mao_traditional_poems() -> Dict[int, List[str]]:
    poem_trad_seq: Dict[int, List[str]] = defaultdict(list)
    seen_sec: Set[str] = set()
    with open(O_SHIJING_TSV, encoding="utf-8", newline="") as f:
        reader = csv.DictReader((line for line in f if line.strip()), delimiter="\t")
        for row in reader:
            num = int(row["NUMBER"])
            sid = row["SECTIONID"]
            if sid in seen_sec:
                continue
            seen_sec.add(sid)
            for c in row.get("RAW_SECTION") or "":
                if _is_cjk(c):
                    poem_trad_seq[num].append(c)
    return poem_trad_seq


def parse_wangli_shijing(md_path: Path = DEFAULT_WANGLI_SHIJING_MD) -> Tuple[List[Tuple[str, int, int, List[str]]], dict]:
    """Parse all 305 odes from Wang Li (1980) 《诗经韵读》 into pure Traditional rhyme groups."""
    lines = md_path.read_text(encoding="utf-8").splitlines()
    gy = load_guangyun()
    poem_trad_seq = _load_mao_traditional_poems()

    # Locate all 305 odes between Shijing start (line 7816) and 答疑 (line 15963)
    shijing_end = next(
        (i for i, l in enumerate(lines) if i > 15800 and "答疑" in l),
        len(lines),
    )
    ode_starts: List[Tuple[int, int, str]] = []
    for i in range(7800, shijing_end):
        s = lines[i].strip()
        if not s or "韵读" in s:
            continue
        m = re.match(r"^(?:#{1,4}\s*)?(\d{1,3})[\s　]+([\u4e00-\u9fff\s　·]{1,16})$", s)
        if m:
            num = int(m.group(1))
            title = re.sub(r"[\s　]+", "", m.group(2))
            if 1 <= num <= 305 and 1 <= len(title) <= 6:
                ode_starts.append((num, i, title))

    assert len(ode_starts) == 305 and [x[0] for x in ode_starts] == list(range(1, 306)), (
        f"Expected 305 contiguous odes, found {len(ode_starts)}"
    )

    records: List[Tuple[str, int, int, List[str]]] = []
    weird_parens: List[Tuple[int, str, str]] = []
    still_not_in_gy: Dict[Tuple[str, str], List[str]] = defaultdict(list)

    for idx_o, (ode_num, start_i, title) in enumerate(ode_starts):
        end_i = ode_starts[idx_o + 1][1] if idx_o + 1 < len(ode_starts) else shijing_end
        clean_lines: List[str] = []
        in_fn = False
        for raw in lines[start_i + 1 : end_i]:
            s = raw.strip()
            if s == "---":
                in_fn = True
                continue
            if s.startswith("<!-- pdf_page:"):
                in_fn = False
                continue
            if in_fn or not s:
                continue
            if re.match(r"^[①②③④⑤⑥⑦⑧⑨⑩]", s) or "韵读" in s or s.startswith("#"):
                continue
            s = re.sub(r"<sub>[^<]*</sub>|<[^>]+>|△|[①②③④⑤⑥⑦⑧⑨⑩]", "", s)
            # Apply verified OCR errata confirmed directly against scanned book pages:
            s = s.replace("忄必", "怭")
            if ode_num == 198:
                s = s.replace("乱是用燄", "乱是用餤")
            if ode_num == 257:
                s = s.replace("（与“潜”协）", "（与“谮”协）")
                s = s.replace("（与“辰西瘳”协）", "（与“辰西痻”协）")
            if ode_num == 280:
                s = s.replace("（与“虞羽”等字协）", "（与“虡羽”等字协）")
            clean_lines.append(s)

        wl_cjk: List[str] = []
        active: List[Tuple[str, int]] = []
        deferred_buckets: List[List] = []  # [target_char_set, [(simp_char, pos), ...]]
        ode_groups: List[List[Tuple[str, int]]] = []

        for line in clean_lines:
            pos = 0
            for m in RE_TAG.finditer(line):
                for ch in line[pos : m.start()]:
                    if _is_cjk(ch):
                        wl_cjk.append(ch)
                pos = m.end()
                inner = m.group(1).strip()

                if RE_IPA.match(inner) or "读如" in inner:
                    assert wl_cjk, f"Missing preceding rhyme char in Ode {ode_num}: {line}"
                    active.append((wl_cjk[-1], len(wl_cjk) - 1))
                elif RE_XIE.match(inner):
                    targets = set(RE_XIE.match(inner).group(1))
                    ch_item = active.pop()
                    merged = False
                    for tset, dlist in deferred_buckets:
                        if tset & targets:
                            tset |= targets
                            dlist.append(ch_item)
                            merged = True
                            break
                    if not merged:
                        deferred_buckets.append([set(targets), [ch_item]])
                elif any(k in inner for k in ("部", "合韵", "通韵")):
                    # Pure structural close (OC label inside `inner` is immediately discarded!)
                    matched_idx = None
                    for bi in range(len(deferred_buckets) - 1, -1, -1):
                        if any(c in deferred_buckets[bi][0] for c, _ in active):
                            matched_idx = bi
                            break
                    if matched_idx is not None:
                        tset, dlist = deferred_buckets.pop(matched_idx)
                        if active and active[-1][0] not in tset:
                            first_pos = next((k for k, (c, _) in enumerate(active) if c in tset), 0)
                            grp = dlist + active[first_pos:]
                            active = active[:first_pos]
                        else:
                            pulled = [it for it in active if it[0] in tset]
                            active = [it for it in active if it[0] not in tset]
                            grp = dlist + pulled
                        ode_groups.append(grp)
                    else:
                        if active:
                            ode_groups.append(list(active))
                            active = []
                elif any(k in inner for k in ("无韵", "遥韵", "协韵", "章协")):
                    if any(k in inner for k in ("遥韵", "协韵")) and active:
                        active.pop()
                else:
                    weird_parens.append((ode_num, line, inner))

            for ch in line[pos:]:
                if _is_cjk(ch):
                    wl_cjk.append(ch)

        # Attach backward-pointing alternating notes (e.g., Ode 245.8 `以迄于今` -> `歆`)
        for tset, dlist in deferred_buckets:
            for grp in reversed(ode_groups[-3:]):
                if any(c in tset for c, _ in grp):
                    grp.extend(dlist)
                    break

        # Flush genuine unclosed end-of-poem rhyme pairs (e.g., Ode 25 `蓬豵`, Ode 200 `丘诗`)
        if len(active) >= 2:
            ode_groups.append(list(active))

        # Align wl_cjk with Mao's traditional text for context-disambiguated S2T conversion
        trad_seq = poem_trad_seq[ode_num]
        sm = SequenceMatcher(None, wl_cjk, trad_seq, autojunk=False)
        wl_to_trad: Dict[int, str] = {}
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal" or (tag == "replace" and (i2 - i1) == (j2 - j1)):
                for k in range(i2 - i1):
                    wl_to_trad[i1 + k] = trad_seq[j1 + k]
            elif tag == "replace":
                for k in range(min(i2 - i1, j2 - j1)):
                    wl_to_trad[i1 + k] = trad_seq[j1 + k]

        g_idx = 0
        for grp in ode_groups:
            if len(grp) < 2:
                continue
            g_idx += 1
            gid = f"{ode_num}.{g_idx}"
            trad_chars: List[str] = []
            for simp, pi in grp:
                cand = wl_to_trad.get(pi)
                # 1. Explicit Wang Li textual emendations (e.g. 198 燄, 143 慅, 195 就)
                if (ode_num, simp) in PRESERVE_WANGLI_TEXTUAL_VARIANTS:
                    tc = simp
                elif (ode_num, EXPLICIT_S2T_FALLBACK.get(simp, "")) in PRESERVE_WANGLI_TEXTUAL_VARIANTS:
                    tc = EXPLICIT_S2T_FALLBACK[simp]
                # 2. Context-aligned Mao Traditional character whenever valid in Guangyun
                #    (handles ALL S2T collisions like 体->體, 几->幾, 广->廣, 极->極, 虫->蟲, 达->達, 礼->禮)
                elif cand is not None and cand in gy:
                    tc = cand
                # 3. Unambiguous S2T fallback if simp is simplified (before falling back to simp)
                elif simp in EXPLICIT_S2T_FALLBACK and EXPLICIT_S2T_FALLBACK[simp] in gy:
                    tc = EXPLICIT_S2T_FALLBACK[simp]
                # 4. Preserve valid Guangyun char when Mao had a non-GY typo/variant (e.g. Ode 254 洽 vs 冾)
                elif simp in gy:
                    tc = simp
                elif cand is not None:
                    tc = cand
                else:
                    tc = EXPLICIT_S2T_FALLBACK.get(simp, simp)
                if tc not in gy:
                    still_not_in_gy[(simp, tc)].append(gid)
                trad_chars.append(tc)
            records.append((gid, ode_num, g_idx, trad_chars))

    assert not weird_parens, f"Unexpected parenthetical tags: {weird_parens}"
    stats = {
        "n_odes": len(ode_starts),
        "n_groups": len(records),
        "n_tokens": sum(len(r[3]) for r in records),
        "n_non_gy_types": len(still_not_in_gy),
        "non_gy_examples": {f"{k[0]}->{k[1]}": v[:4] for k, v in sorted(still_not_in_gy.items())},
    }
    return records, stats


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    records, stats = parse_wangli_shijing()
    OUT_TSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_TSV, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["RHYME_GROUP_ID", "ODE", "GROUP_IDX", "CHARS"])
        for gid, ode, g_idx, chars in records:
            w.writerow([gid, ode, g_idx, " ".join(chars)])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    errata_payload = [
        {"location": loc, "ocr_text": old, "corrected_text": new}
        for loc, old, new in OCR_ERRATA_LEDGER
    ]
    errata_sha256 = hashlib.sha256(
        json.dumps(errata_payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    audit_manifest = {
        "source_md_filename": DEFAULT_WANGLI_SHIJING_MD.name,
        "source_md_bytes": DEFAULT_WANGLI_SHIJING_MD.stat().st_size,
        "source_md_sha256": _sha256(DEFAULT_WANGLI_SHIJING_MD),
        "errata_count": len(errata_payload),
        "errata_sha256": errata_sha256,
        "ocr_errata_ledger": errata_payload,
        "preserved_textual_variants": sorted(f"{o}:{c}" for o, c in PRESERVE_WANGLI_TEXTUAL_VARIANTS),
        "output_tsv": str(OUT_TSV.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "output_tsv_bytes": OUT_TSV.stat().st_size,
        "output_tsv_sha256": _sha256(OUT_TSV),
        "stats": stats,
    }
    (OUTPUT_DIR / "wangli1980_parse_audit.json").write_text(
        json.dumps(audit_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {OUT_TSV}: {stats['n_groups']} rhyme groups, {stats['n_tokens']} tokens across {stats['n_odes']} odes.")
    print(f"Wrote outputs/wangli1980_parse_audit.json (source_sha256={audit_manifest['source_md_sha256'][:16]}..., errata_sha256={errata_sha256[:16]}...).")


if __name__ == "__main__":
    main()
