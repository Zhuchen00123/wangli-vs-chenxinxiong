"""Single-command reproducible pipeline runner & input SHA-256 checksum auditor.

Usage:
    python -m src.reproduce_all             # Full replication (tests + all 6 stages + figures)
    python -m src.reproduce_all --fast      # Fast verification (tests + Phase 1 + Model C + checksums)
    python -m src.reproduce_all --checksums # Print SHA-256 checksums of input data snapshots only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

from .config import (
    OUTPUT_DIR,
    PROJECT_ROOT,
    SHUOWEN_ENTRIES_JSONL,
    SINICA_SHANGGU_ZIP,
    SINICA_YUNSHU_ZIP,
)
from .shijing_loader import (
    CORR_RHYMES_TXT,
    O_SHIJING_TSV,
    RAW_RHYMES_TXT,
    WANGLI_1980_RHYMES_TSV,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def audit_input_checksums() -> Dict[str, dict]:
    targets = {
        "shuowen_entries_jsonl": SHUOWEN_ENTRIES_JSONL,
        "sinica_yunshu_zip": SINICA_YUNSHU_ZIP,
        "sinica_shanggu_zip": SINICA_SHANGGU_ZIP,
        "shijing_O_tsv": O_SHIJING_TSV,
        "shijing_S_raw_txt": RAW_RHYMES_TXT,
        "shijing_S_corrected_txt": CORR_RHYMES_TXT,
        "shijing_wangli1980_tsv": WANGLI_1980_RHYMES_TSV,
    }
    out: Dict[str, dict] = {}
    for key, p in targets.items():
        if p.exists():
            out[key] = {
                "filename": p.name,
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
        else:
            out[key] = {"filename": p.name, "missing": True}
    return out


def run_stages(stages: List[Tuple[str, str]]) -> Dict[str, float]:
    timings: Dict[str, float] = {}
    for label, mod in stages:
        print(f"\n{'='*72}\n[STAGE] {label} ({mod})\n{'='*72}", flush=True)
        t0 = time.time()
        proc = subprocess.run([sys.executable, "-m", mod], cwd=str(PROJECT_ROOT))
        dt = round(time.time() - t0, 1)
        timings[mod] = dt
        if proc.returncode != 0:
            raise SystemExit(f"Stage {mod} failed with exit code {proc.returncode}")
        print(f"[DONE] {mod} completed in {dt:.1f}s", flush=True)
    return timings


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproduce Old Chinese phonology study end-to-end.")
    ap.add_argument("--fast", action="store_true", help="Run tests + fast deterministic stages only.")
    ap.add_argument("--checksums", action="store_true", help="Verify local input files against published outputs/input_checksums.json.")
    ap.add_argument("--write-checksums", action="store_true", help="Regenerate and overwrite outputs/input_checksums.json.")
    args = ap.parse_args()

    manifest_path = OUTPUT_DIR / "input_checksums.json"
    checksums = audit_input_checksums()

    if args.write_checksums:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(checksums, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("Wrote input SHA-256 manifest to outputs/input_checksums.json:")
        for k, v in checksums.items():
            print(f"  {k:26s}: {v.get('sha256', 'MISSING')[:16]}... ({v.get('bytes', 0):,} bytes)")
    else:
        if not manifest_path.exists():
            raise SystemExit(
                "Checksum verification FAILED: published manifest outputs/input_checksums.json is missing. "
                "Pass --write-checksums to generate a new manifest explicitly."
            )
        expected = json.loads(manifest_path.read_text(encoding="utf-8"))
        mismatches = []
        print("Verifying input SHA-256 checksums against outputs/input_checksums.json:")
        required_keys = list(checksums.keys())
        for k in required_keys:
            cur = checksums[k]
            if k not in expected:
                status = "MANIFEST_MISSING_KEY"
                mismatches.append(f"{k}: missing from outputs/input_checksums.json")
            elif cur.get("missing"):
                status = "MISSING"
                mismatches.append(f"{k}: local file missing")
            elif cur.get("sha256") == expected[k].get("sha256") and cur.get("bytes") == expected[k].get("bytes"):
                status = "PASS"
            else:
                status = "MISMATCH"
                mismatches.append(f"{k}: expected {expected[k].get('sha256','')[:16]}..., got {cur.get('sha256','')[:16]}...")
            print(f"  {k:26s}: [{status}] {cur.get('sha256', 'MISSING')[:16]}... ({cur.get('bytes', 0):,} bytes)")
        if mismatches:
            raise SystemExit("Checksum verification FAILED:\n  " + "\n  ".join(mismatches))
    if args.checksums or args.write_checksums:
        return
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.fast:
        stages = [
            ("Unit Tests", "tests.test_pipeline"),
            ("Phase 1 Diagnostics", "src.phase1_diagnostics"),
            ("Model C Initials", "src.model_c"),
        ]
    else:
        stages = [
            ("Unit Tests", "tests.test_pipeline"),
            ("Phase 1 Diagnostics", "src.phase1_diagnostics"),
            ("Phase 2 Unified Ablation (AGHQ)", "src.run_phase2"),
            ("SDM Bootstrap LRT + CV + Power", "src.model_sdm_lrt"),
            ("Confirmatory Wang Li vs Chen Xinxiong", "src.confirmatory_scholars"),
            ("Model B Shijing Conditional Sensitivity", "src.model_b"),
            ("Model C Initials Fair Cross-Div-3 Track", "src.model_c"),
            ("Generate Publication Figures", "src.generate_figures"),
        ]

    t0 = time.time()
    timings = run_stages(stages)
    total = round(time.time() - t0, 1)
    print(f"\nAll requested stages succeeded in {total:.1f}s: {timings}")


if __name__ == "__main__":
    main()
