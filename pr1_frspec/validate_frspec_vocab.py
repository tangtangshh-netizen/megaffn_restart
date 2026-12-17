#!/usr/bin/env python3
"""Validate FR-Spec shortlist artifacts and held-out token coverage.

Checks:
  - shortlist_ids: int64 1-D, sorted, unique, in range, preserves special ids
    and base ids [0, 256)
  - coverage over the held-out validation set (prompt + reference tokens)
  - threshold: V=32768 >= 96.5%, V=65536 >= 98.5%
  - optional --gen-jsonl with model-generated completions to also measure
    output-token coverage (schema: {"prompt":..., "generation":...} or
    {"prompt":..., "output":...}).
"""
import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer


def coverage(tok, ids_set, texts):
    total = hit = 0
    for t in texts:
        ids = tok(t, add_special_tokens=False)["input_ids"]
        total += len(ids)
        hit += sum(1 for x in ids if x in ids_set)
    return hit, total, (hit / total if total else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--vocab", nargs="+", required=True)
    ap.add_argument("--val-jsonl", required=True)
    ap.add_argument("--gen-jsonl", default="")
    ap.add_argument("--min-cov-32768", type=float, default=0.965)
    ap.add_argument("--min-cov-65536", type=float, default=0.985)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    vocab_size = int(getattr(tok, "vocab_size", len(tok)))
    recs = [json.loads(l) for l in open(args.val_jsonl, encoding="utf-8") if l.strip()]
    prompts = [r["prompt"] for r in recs]
    refs = [r.get("reference", "") for r in recs]
    combined = [p + "\n" + r for p, r in zip(prompts, refs)]
    gen_texts = []
    if args.gen_jsonl and Path(args.gen_jsonl).exists():
        for line in open(args.gen_jsonl, encoding="utf-8"):
            if not line.strip():
                continue
            o = json.loads(line)
            gen_texts.append(o.get("generation") or o.get("output") or o.get("text") or "")

    ok = True
    for vp in args.vocab:
        obj = torch.load(vp, map_location="cpu", weights_only=False)
        ids = obj["shortlist_ids"]
        sz = int(obj.get("sizes", ids.numel()))
        problems = []
        if ids.dtype != torch.int64:
            problems.append(f"dtype={ids.dtype}")
        if ids.dim() != 1 or ids.numel() != sz:
            problems.append(f"shape={tuple(ids.shape)} expected ({sz},)")
        if not bool((ids[1:] > ids[:-1]).all()):
            problems.append("not strictly sorted")
        if int(ids.min()) < 0 or int(ids.max()) >= vocab_size:
            problems.append("out of vocab range")
        specials = {int(x) for x in tok.all_special_ids if 0 <= int(x) < vocab_size}
        missing_special = sorted(specials - set(ids.tolist()))
        if missing_special:
            problems.append(f"missing special {missing_special[:8]}")
        missing_base = sorted(set(range(min(256, vocab_size))) - set(ids.tolist()))
        if missing_base:
            problems.append(f"missing base {missing_base[:8]}")
        ids_set = set(ids.tolist())
        hp, tp, cp = coverage(tok, ids_set, prompts)
        hr, tr, cr = coverage(tok, ids_set, refs)
        hc, tc, cc = coverage(tok, ids_set, combined)
        msg = (f"[{Path(vp).name}] V={sz} corpus_cov={obj.get('coverage', 0):.4%} "
               f"val_prompt_cov={cp:.4%} ({hp}/{tp}) val_ref_cov={cr:.4%} ({hr}/{tr}) "
               f"val_total_cov={cc:.4%} ({hc}/{tc})")
        if gen_texts:
            hg, tg, cg = coverage(tok, ids_set, gen_texts)
            msg += f" gen_output_cov={cg:.4%} ({hg}/{tg})"
        print(msg)
        if problems:
            print(f"  [FAIL] schema problems: {problems}")
            ok = False
        thresh = args.min_cov_32768 if sz <= 32768 else args.min_cov_65536
        if cc < thresh:
            print(f"  [FAIL] validation coverage {cc:.4%} < threshold {thresh:.2%}")
            ok = False
        else:
            print(f"  [PASS] validation coverage {cc:.4%} >= threshold {thresh:.2%}")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
