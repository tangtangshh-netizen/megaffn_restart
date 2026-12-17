#!/usr/bin/env python3
"""Summarize official vs opti AISBench raw results into CSV + markdown tables."""
import argparse
import csv
import json
import os
import re
from pathlib import Path

OUT = Path("/home/s00910136/megaffn_opti/tp1_opti")
REPORTS = OUT / "reports"


def parse_csv(path):
    m = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            name = (row.get("Performance Parameters") or "").strip()
            avg = (row.get("Average") or "").strip()
            if name:
                mm = re.match(r"([-+0-9.eE]+)", avg)
                if mm:
                    m[name] = float(mm.group(1))
    return m


def load_arm(raw_dir, arm, case):
    d = {"arm": arm, "case": case}
    ap = raw_dir / f"{arm}_{case}_analysis.json"
    cp = raw_dir / f"{arm}_{case}_ais.csv"
    jp = raw_dir / f"{arm}_{case}_ais.json"
    if ap.exists():
        a = json.load(open(ap))
        act = a.get("actual") or {}
        d["hit_rate"] = act.get("global_hit_rate")
        d["theoretical_hit_rate"] = a.get("theoretical_hit_rate")
        sd = act.get("spec_decode") or {}
        d["mean_accept_rate"] = sd.get("global_draft_acceptance_rate")
        d["mean_accept_len"] = sd.get("global_mean_acceptance_length")
    if cp.exists():
        m = parse_csv(cp)
        d.update({
            "e2el_avg_ms": m.get("E2EL"),
            "ttft_avg_ms": m.get("TTFT"),
            "tpot_avg_ms": m.get("TPOT"),
            "itl_avg_ms": m.get("ITL"),
        })
    if jp.exists():
        j = json.load(open(jp))
        v = (j.get("Output Token Throughput") or {}).get("total")
        if isinstance(v, str):
            mm = re.match(r"([-+0-9.eE]+)", v)
            v = float(mm.group(1)) if mm else None
        d["output_tps"] = v
        d["total_requests"] = (j.get("Total Requests") or {}).get("total")
        d["failed_requests"] = (j.get("Failed Requests") or {}).get("total")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default=str(REPORTS / "raw"))
    ap.add_argument("--out-prefix", default="")
    ap.add_argument("--title", default="Official vs Opti AISBench 性能对比（Qwen3.8-27B，TP=1，DP=1，batch=1，30 prompts）")
    args = ap.parse_args()
    raw_dir = Path(args.raw_dir)
    arms = ["official", "opti"]
    cases = ["64k", "128k"]
    rows = []
    for case in cases:
        for arm in arms:
            rows.append(load_arm(raw_dir, arm, case))
    fields = ["case", "arm", "hit_rate", "theoretical_hit_rate", "output_tps",
              "ttft_avg_ms", "tpot_avg_ms", "itl_avg_ms", "e2el_avg_ms",
              "mean_accept_rate", "mean_accept_len", "total_requests", "failed_requests"]
    out_csv = REPORTS / f"{args.out_prefix}ab_compare_summary.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})
    print("wrote", out_csv)

    # Markdown report
    lines = [f"# {args.title}", ""]
    lines.append("| Case | Arm | hit_rate | Output tok/s | TTFT avg ms | TPOT avg ms | ITL avg ms | accept_rate | accept_len | failed |")
    lines.append("| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in rows:
        lines.append("| {case} | {arm} | {hit_rate:.4f} | {output_tps:.2f} | {ttft_avg_ms:.1f} | {tpot_avg_ms:.2f} | {itl_avg_ms:.2f} | {mean_accept_rate:.4f} | {mean_accept_len:.3f} | {failed_requests} |".format(
            case=r["case"], arm=r["arm"],
            hit_rate=r.get("hit_rate") or 0,
            output_tps=r.get("output_tps") or 0,
            ttft_avg_ms=r.get("ttft_avg_ms") or 0,
            tpot_avg_ms=r.get("tpot_avg_ms") or 0,
            itl_avg_ms=r.get("itl_avg_ms") or 0,
            mean_accept_rate=r.get("mean_accept_rate") or 0,
            mean_accept_len=r.get("mean_accept_len") or 0,
            failed_requests=r.get("failed_requests")))
    lines.append("")
    lines.append("## Deltas (opti vs official)")
    lines.append("| Case | ΔTPOT | ΔTPOT% | ΔITL | ΔITL% | ΔTTFT | ΔOutput% | Δaccept_len |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for case in cases:
        o = next(r for r in rows if r["case"] == case and r["arm"] == "official")
        p = next(r for r in rows if r["case"] == case and r["arm"] == "opti")
        def rel(a, b):
            if a is None or b in (None, 0):
                return 0.0
            return (a - b) / b * 100.0
        dtpot = (p.get("tpot_avg_ms") or 0) - (o.get("tpot_avg_ms") or 0)
        ditl = (p.get("itl_avg_ms") or 0) - (o.get("itl_avg_ms") or 0)
        dttft = (p.get("ttft_avg_ms") or 0) - (o.get("ttft_avg_ms") or 0)
        lines.append(
            f"| {case} | {dtpot:+.2f} ms | {rel(p.get('tpot_avg_ms'), o.get('tpot_avg_ms')):+.1f}% | "
            f"{ditl:+.2f} ms | {rel(p.get('itl_avg_ms'), o.get('itl_avg_ms')):+.1f}% | "
            f"{dttft:+.1f} ms | {rel(p.get('output_tps'), o.get('output_tps')):+.1f}% | "
            f"{(p.get('mean_accept_len') or 0)-(o.get('mean_accept_len') or 0):+.3f} |"
        )
    out_md = REPORTS / f"{args.out_prefix}ab_compare_tables.md"
    out_md.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
