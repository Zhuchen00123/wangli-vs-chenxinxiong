"""Zero-leakage loader for Shijing rhyme annotations across TWO independent traditions:

  A. Baxter-List lineage (`digling/shijing`, open-source):
     1. 'strict_primary': Only primary stanza rhyme groups from O_shijing.tsv (RHYME col).
     2. 'inclusive_alt':  Primary + alternative/disputed rhyme links (RHYME + ALTERNATIVE_RHYME).
     3. 'baxter1992_raw': Parsed directly from S_shijing_rhymes.txt (pre-List-2017 correction).

  B. Traditional Chinese philological lineage (independent of Baxter-List):
     4. 'wangli1980_yundu': Pure stanza rhyme-word groupings extracted from Wang Li (1980)
        《诗经韵读》 (`data/wangli1980_shijing_rhymes.tsv`, Traditional Chinese, with ALL
        Old Chinese rhyme-group labels and IPA reconstructions strictly stripped).

Zero Old Chinese rhyme-group labels (YUNBU / OCH / OCBS / 王力韵部) are ever read into the model!
Only (stanza_rhyme_id, rhyme_character) co-occurrence sets are extracted.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

from .config import PROJECT_ROOT

SHIJING_DIR = PROJECT_ROOT / "data" / "external" / "shijing"
O_SHIJING_TSV = SHIJING_DIR / "O_shijing.tsv"
RAW_RHYMES_TXT = SHIJING_DIR / "S_shijing_rhymes.txt"
CORR_RHYMES_TXT = SHIJING_DIR / "S_shijing_rhymes.corrected.txt"
WANGLI_1980_RHYMES_TSV = PROJECT_ROOT / "data" / "wangli1980_shijing_rhymes.tsv"


def load_shijing_rhyme_sets(mode: str = "strict_primary") -> List[Tuple[str, List[str]]]:
    """Return list of (rhyme_group_id, [char1, char2, ...]) stanza rhyme sets.

    Each rhyme set has >= 2 rhyming characters in the same stanza sharing a rhyme ID.
    Only reads stanza IDs, rhyme tags, and raw characters — zero Old Chinese labels!
    """
    if mode in {"strict_primary", "inclusive_alt"}:
        groups: Dict[str, List[str]] = defaultdict(list)
        with open(O_SHIJING_TSV, encoding="utf-8", newline="") as f:
            reader = csv.DictReader((line for line in f if line.strip()), delimiter="\t")
            for row in reader:
                ch = (row.get("CHARACTER") or "").strip()
                if not ch:
                    continue
                rhyme = (row.get("RHYME") or "").strip()
                alt = (row.get("ALTERNATIVE_RHYME") or "").strip()
                if rhyme:
                    for tag in re.split(r"[,\s/;]+", rhyme):
                        tag = tag.strip()
                        if tag:
                            groups[tag].append(ch)
                if mode == "inclusive_alt" and alt:
                    for tag in re.split(r"[,\s/;]+", alt):
                        tag = tag.strip()
                        if tag:
                            groups[tag].append(ch)
        return [(gid, chars) for gid, chars in sorted(groups.items()) if len(chars) >= 2]

    if mode in {"baxter1992_raw", "list2017_corrected_txt"}:
        path = RAW_RHYMES_TXT if mode == "baxter1992_raw" else CORR_RHYMES_TXT
        return _parse_annotated_shijing_txt(path)

    if mode == "wangli1980_yundu":
        out: List[Tuple[str, List[str]]] = []
        with open(WANGLI_1980_RHYMES_TSV, encoding="utf-8", newline="") as f:
            reader = csv.DictReader((line for line in f if line.strip()), delimiter="\t")
            for row in reader:
                gid = (row.get("RHYME_GROUP_ID") or "").strip()
                chars = [c for c in (row.get("CHARS") or "").split() if c]
                if gid and len(chars) >= 2:
                    out.append((gid, chars))
        return out

    raise ValueError(f"Unknown mode: {mode}")


# Pattern for marked rhyme letters like 'a鳩', 'b飛' inside S_shijing_rhymes.txt
_RE_MARK = re.compile(r"([a-z])([\u4e00-\u9fff\u3400-\u4dbf\U00020000-\U0002a6df])")
_RE_POEM = re.compile(r"^\s*(\d+)\.\s*(.+)$")


def _parse_annotated_shijing_txt(path: Path) -> List[Tuple[str, List[str]]]:
    """Parse poem-stanza rhyme groups directly from S_shijing_rhymes(.corrected).txt."""
    text = path.read_text(encoding="utf-8")
    poem_id = "0"
    stanza_idx = 0
    in_stanza = False
    cur_groups: Dict[str, List[str]] = defaultdict(list)
    all_sets: List[Tuple[str, List[str]]] = []

    def flush() -> None:
        nonlocal cur_groups
        for tag, chars in sorted(cur_groups.items()):
            if len(chars) >= 2:
                all_sets.append((f"{poem_id}.{stanza_idx}.{tag}", chars))
        cur_groups = defaultdict(list)

    for raw_line in text.splitlines():
        line = raw_line.strip()
        m_poem = _RE_POEM.match(line)
        if m_poem:
            flush()
            poem_id = m_poem.group(1)
            stanza_idx = 0
            in_stanza = False
            continue
        if not line:
            if in_stanza:
                flush()
                in_stanza = False
            continue
        if line in {"國風", "小雅", "大雅", "頌", "周頌", "魯頌", "商頌"} or len(line) <= 3:
            continue
        if not in_stanza:
            stanza_idx += 1
            in_stanza = True
        for tag, ch in _RE_MARK.findall(line):
            if tag == "x":
                continue  # 'x' marks unrhymed / excluded syllable in digling notation
            cur_groups[tag].append(ch)
    flush()
    return all_sets
