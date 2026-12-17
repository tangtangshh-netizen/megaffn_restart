#!/usr/bin/env python3
"""Compare T=0 greedy outputs from official vs opti servers (must be identical)."""
import argparse
import json
import sys
from pathlib import Path

DEFAULT_RAW = Path("/home/s00910136/megaffn_opti/tp1_opti/reports/raw")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(DEFAULT_RAW))
    ap.add_argument("--out-report", default="")
    args = ap.parse_args()
    RAW = Path(args.raw_dir)
    off = json.load(open(RAW / "official_correctness.json"))
    opt = json.load(open(RAW / "opti_correctness.json"))
    assert len(off) == len(opt)
    lines = ["# T=0 greedy output consistency (official vs opti)", ""]
    ok = True
    for a, b in zip(off, opt):
        same = a["text"] == b["text"]
        ok = ok and same
        lines.append(f"- prompt[{a['index']}]: identical_text={same} "
                     f"official_tokens={a['usage'].get('completion_tokens')} "
                     f"opti_tokens={b['usage'].get('completion_tokens')}")
        if not same:
            lines.append(f"  - official: {a['text']!r}")
            lines.append(f"  - opti    : {b['text']!r}")
    lines += ["", f"RESULT: {'PASS - all outputs token-identical' if ok else 'FAIL - mismatch found'}"]
    out = Path(args.out_report) if args.out_report else (RAW.parent / "correctness_t0_report.md")
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
