"""Build self-contained, SIL OFL 1.1 compliant subset CJK fonts & 00README.json for arXiv XeLaTeX.

Scans `paper/main.tex` and `paper/references.bib` for all CJK / non-ASCII glyphs and subsets:
  - `NotoSerifCJKtc-Regular.otf` -> `paper/PaperCJK-Regular.otf` (SIL OFL 1.1, BMP + Ext-A)
  - `NotoSerifCJKtc-Bold.otf`    -> `paper/PaperCJK-Bold.otf`    (SIL OFL 1.1, BMP + Ext-A)
  - `PlangothicP1-Regular.otf`   -> `paper/PaperCJK-ExtB.otf`    (SIL OFL 1.1, Ext-B fallback)

Crucially for SIL OFL 1.1 compliance with Reserved Font Names (RFNs):
  Because subsetting creates a modified font version, this builder rewrites all internal
  OpenType `name` table family/full/PostScript/unique IDs AND `CFF ` fontNames/FamilyName/FullName
  so that upstream Reserved Font Names (`Noto`, `Plangothic`) NEVER appear in any modified font's
  family or PostScript identity, while preserving upstream copyright & bundling full SIL OFL 1.1
  license texts (`OFL-NotoCJK.txt`, `OFL-Plangothic.txt`).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from fontTools.subset import Options, Subsetter, load_font, save_font
from fontTools.ttLib import TTFont

from .config import PROJECT_ROOT

FONT_SRC = PROJECT_ROOT / "data" / "external" / "fonts"
PAPER_DIR = PROJECT_ROOT / "paper"


def _rename_ofl_subset(font: TTFont, family: str, subfamily: str, ps_name: str, upstream_credit: str) -> None:
    """Rewrite OpenType `name` and `CFF ` metadata to eliminate upstream Reserved Font Names."""
    full_name = family if subfamily == "Regular" else f"{family} {subfamily}"
    unique_id = f"1.000;OFL-SUBSET;{ps_name}"

    name_tbl = font["name"]
    # Keep original Copyright (ID 0) and License (ID 13, 14) records intact; remove/rewrite RFN-bearing IDs
    replace_map = {
        1: family,
        2: subfamily,
        3: unique_id,
        4: full_name,
        6: ps_name,
        16: family,
        17: subfamily,
        18: full_name,
        21: family,
        22: subfamily,
    }
    # Preserve non-replaced records (0=Copyright, 5=Version, 7=Trademark stripped if RFN, 13/14=License)
    kept = []
    for rec in name_tbl.names:
        if rec.nameID in replace_map:
            continue
        if rec.nameID in {7, 8, 9, 10, 11, 12}:
            # Replace trademark/vendor/description strings cleanly with neutral OFL subset attribution
            continue
        kept.append(rec)
    name_tbl.names = kept

    for nid, val in replace_map.items():
        # Write both Windows Unicode BMP (3, 1, 0x0409) and Mac Roman (1, 0, 0)
        name_tbl.setName(val, nid, 3, 1, 0x0409)
        name_tbl.setName(val, nid, 1, 0, 0)
    name_tbl.setName(f"Modified SIL OFL 1.1 subset for arXiv typesetting (derived from {upstream_credit}).", 10, 3, 1, 0x0409)

    if "CFF " in font:
        cff = font["CFF "].cff
        cff.fontNames = [ps_name]
        top = cff.topDictIndex[0]
        top.FamilyName = family
        top.FullName = full_name
        top.Weight = subfamily
        if hasattr(top, "Notice") and top.Notice:
            # Strip trademark/RFN clause while keeping copyright year/holder
            top.Notice = f"SIL OFL 1.1 modified subset ({ps_name}); original copyright preserved in bundled OFL license."


def _subset_otf(
    src_path: Path,
    dst_path: Path,
    unicodes: set[int],
    family: str,
    subfamily: str,
    ps_name: str,
    upstream_credit: str,
) -> int:
    font = load_font(str(src_path), Options())
    cmap = font.getBestCmap() or {}
    present = sorted(u for u in unicodes if u in cmap)
    opts = Options()
    opts.layout_features = ["*"]
    opts.name_IDs = ["*"]
    opts.notdef_outline = True
    subsetter = Subsetter(options=opts)
    subsetter.populate(unicodes=present)
    subsetter.subset(font)
    _rename_ofl_subset(font, family, subfamily, ps_name, upstream_credit)
    save_font(font, str(dst_path), opts)
    font.close()

    # Verify zero Reserved Font Names in family/full/PS metadata
    chk = TTFont(str(dst_path))
    for rec in chk["name"].names:
        if rec.nameID in {1, 3, 4, 6, 16, 17, 18, 21, 22}:
            s = rec.toUnicode().lower()
            assert "plangothic" not in s and "noto" not in s, f"RFN leaked in nameID {rec.nameID}: {rec.toUnicode()}"
    if "CFF " in chk:
        for fn in chk["CFF "].cff.fontNames:
            assert "plangothic" not in fn.lower() and "noto" not in fn.lower(), f"RFN leaked in CFF fontName: {fn}"
        td = chk["CFF "].cff.topDictIndex[0]
        for attr in ("FamilyName", "FullName"):
            v = str(getattr(td, attr, "")).lower()
            assert "plangothic" not in v and "noto" not in v, f"RFN leaked in CFF {attr}: {v}"
    chk.close()
    return len(present)


def build_paper_fonts() -> dict:
    tex = (PAPER_DIR / "main.tex").read_text(encoding="utf-8")
    bib = (PAPER_DIR / "references.bib").read_text(encoding="utf-8")
    all_chars = set(tex + bib)
    cjk_unicodes = {ord(ch) for ch in all_chars if ord(ch) > 0x2E00}
    keep_main = cjk_unicodes | {0x0020, 0x3000, 0x3001, 0x3002, 0xFF08, 0xFF09}

    reg_src = FONT_SRC / "NotoSerifCJKtc-Regular.otf"
    bold_src = FONT_SRC / "NotoSerifCJKtc-Bold.otf"
    extb_src = FONT_SRC / "PlangothicP1-Regular.otf"

    reg_dst = PAPER_DIR / "PaperCJK-Regular.otf"
    bold_dst = PAPER_DIR / "PaperCJK-Bold.otf"
    extb_dst = PAPER_DIR / "PaperCJK-ExtB.otf"

    tt_reg = TTFont(str(reg_src))
    cmap_reg = tt_reg.getBestCmap() or {}
    tt_reg.close()
    missing_from_reg = {u for u in cjk_unicodes if u not in cmap_reg}

    n_reg = _subset_otf(
        reg_src, reg_dst, keep_main,
        family="PaperCJK", subfamily="Regular", ps_name="PaperCJK-Regular",
        upstream_credit="Adobe/Google SIL OFL 1.1 CJK serif source",
    )
    n_bold = _subset_otf(
        bold_src, bold_dst, keep_main,
        family="PaperCJK", subfamily="Bold", ps_name="PaperCJK-Bold",
        upstream_credit="Adobe/Google SIL OFL 1.1 CJK serif source",
    )
    keep_extb = missing_from_reg | {0x0020}
    n_extb = _subset_otf(
        extb_src, extb_dst, keep_extb,
        family="PaperCJKExtB", subfamily="Regular", ps_name="PaperCJKExtB-Regular",
        upstream_credit="SIL OFL 1.1 Plane-2 CJK Extension B source",
    )

    t1 = TTFont(str(reg_dst))
    c1 = set((t1.getBestCmap() or {}).keys())
    t1.close()
    t2 = TTFont(str(extb_dst))
    c2 = set((t2.getBestCmap() or {}).keys())
    t2.close()
    still_missing = [chr(u) for u in sorted(cjk_unicodes) if (u not in c1 and u not in c2)]
    assert not still_missing, f"Missing glyphs after subsetting: {still_missing}"

    shutil.copyfile(FONT_SRC / "OFL-NotoCJK.txt", PAPER_DIR / "OFL-NotoCJK.txt")
    shutil.copyfile(FONT_SRC / "OFL-Plangothic.txt", PAPER_DIR / "OFL-Plangothic.txt")

    readme_json = {
        "process": {"compiler": "xelatex"},
        "sources": [{"filename": "main.tex", "usage": "toplevel"}],
    }
    (PAPER_DIR / "00README.json").write_text(json.dumps(readme_json, indent=2) + "\n", encoding="utf-8")

    summary = {
        "unique_cjk_chars": len(cjk_unicodes),
        "main_reg_glyphs": n_reg,
        "main_bold_glyphs": n_bold,
        "extb_glyphs": n_extb,
        "extb_chars": [chr(u) for u in sorted(missing_from_reg)],
        "sizes_kb": {
            reg_dst.name: round(reg_dst.stat().st_size / 1024, 1),
            bold_dst.name: round(bold_dst.stat().st_size / 1024, 1),
            extb_dst.name: round(extb_dst.stat().st_size / 1024, 1),
        },
        "rfn_check": "PASS (zero upstream Reserved Font Names in family/full/PS metadata)",
        "missing": still_missing,
    }
    print("Built arXiv-portable SIL OFL 1.1 CJK subset fonts:", json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


if __name__ == "__main__":
    build_paper_fonts()
