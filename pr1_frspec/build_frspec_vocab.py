#!/usr/bin/env python3
"""Build lossless BF16 FR-Spec vocabulary shortlists for Qwen3.8-27B Draft side.

Artifact schema (torch.save .pt):
  {
    "shortlist_ids": int64 tensor [V_short], sorted ascending, unique, in [0, vocab_size),
    "vocab_size": int,
    "coverage": float,       # token coverage on the statistics corpus
    "corpus_tokens": int,
    "sizes": int,
  }
Always keeps all special tokens and token ids [0, min(256, vocab_size)).
"""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer


def iter_texts(path: str):
    p = Path(path)
    if p.is_dir():
        for q in sorted(p.rglob("*")):
            if q.is_file() and q.suffix.lower() in (".txt", ".md", ".py", ".sh", ".jsonl", ".json", ".jinja", ".c", ".cpp", ".h", ".hpp"):
                yield from iter_texts(str(q))
        return
    suffix = p.suffix.lower()
    if suffix == ".jsonl":
        with open(p, encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    yield line
                    continue
                if not isinstance(obj, dict):
                    yield str(obj)
                    continue
                # Concatenate the common text-bearing fields.
                fields = []
                for k in ("prompt", "question", "text", "reference", "answer", "response", "content"):
                    v = obj.get(k)
                    if isinstance(v, str) and v:
                        fields.append(v)
                yield "\n".join(fields) if fields else str(obj)
    elif suffix in (".json",):
        try:
            obj = json.loads(p.read_text(encoding="utf-8", errors="ignore"))
            yield json.dumps(obj, ensure_ascii=False)
        except Exception:
            yield p.read_text(encoding="utf-8", errors="ignore")
    else:
        yield p.read_text(encoding="utf-8", errors="ignore")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--corpus", nargs="+", required=True,
                    help="Text / JSONL / directory corpus paths (mix zh/en/code/GSM8K/PC90)")
    ap.add_argument("--sizes", nargs="+", type=int, default=[32768, 65536])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--chunk-chars", type=int, default=1_000_000)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    vocab_size = int(getattr(tok, "vocab_size", len(tok)))
    cnt: Counter = Counter()
    total_tokens = 0

    for p in args.corpus:
        buf = []
        blen = 0
        for text in iter_texts(p):
            if not text:
                continue
            buf.append(text)
            blen += len(text)
            if blen >= args.chunk_chars:
                ids = tok("".join(buf), add_special_tokens=False)["input_ids"]
                cnt.update(ids)
                total_tokens += len(ids)
                buf, blen = [], 0
        if buf:
            ids = tok("".join(buf), add_special_tokens=False)["input_ids"]
            cnt.update(ids)
            total_tokens += len(ids)
        print(f"[corpus] {p} done: running unique={len(cnt)} tokens={total_tokens}", flush=True)

    # Mandatory keep set: special ids + base ASCII/byte tokens.
    must_keep = {int(x) for x in tok.all_special_ids if 0 <= int(x) < vocab_size}
    must_keep.update(range(min(256, vocab_size)))

    # Rank remaining tokens by frequency in corpus.
    ranked = [tid for tid, _ in cnt.most_common()
              if 0 <= tid < vocab_size and tid not in must_keep]
    seen = set(must_keep) | set(ranked)
    fallback = [i for i in range(vocab_size) if i not in seen]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for sz in args.sizes:
        if sz > vocab_size:
            raise ValueError(f"size {sz} > vocab_size {vocab_size}")
        selected = sorted(must_keep)
        need = sz - len(selected)
        selected.extend((ranked + fallback)[:need])
        selected = sorted(selected)
        assert len(selected) == sz, (len(selected), sz)
        assert len(set(selected)) == sz
        sel_set = set(selected)
        covered = sum(v for k, v in cnt.items() if k in sel_set)
        cov_ratio = covered / max(total_tokens, 1)
        t = torch.tensor(selected, dtype=torch.int64)
        out_path = out_dir / f"frspec_vocab_{sz}.pt"
        torch.save({
            "shortlist_ids": t,
            "vocab_size": vocab_size,
            "coverage": cov_ratio,
            "corpus_tokens": int(total_tokens),
            "sizes": int(sz),
        }, out_path)
        print(f"[OK] Saved {out_path} | size={sz} | corpus_tokens={total_tokens} | "
              f"coverage={cov_ratio:.4%}", flush=True)


if __name__ == "__main__":
    main()
