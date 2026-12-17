#!/usr/bin/env python3
"""Send deterministic T=0 prompts to a running server and save outputs.

Usage: run_correctness_check.py --base-url http://127.0.0.1:9098 --out out.json
"""
import argparse
import json
import time
import urllib.request

PROMPTS = [
    "请用一句话解释什么是前缀缓存。",
    "Write a Python function add(a, b) that returns the sum of two integers.",
    "Solve: A train travels 120 km in 2 hours. What is its average speed in km/h?",
    "What is the capital of France? Answer with one word.",
    "Write a bash command to count the number of lines containing ERROR in app.log.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:9098")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-tokens", type=int, default=128)
    args = ap.parse_args()
    url = args.base_url.rstrip("/") + "/v1/completions"
    recs = []
    for i, prompt in enumerate(PROMPTS):
        payload = {
            "model": "qwen3.8",
            "prompt": prompt,
            "max_tokens": args.max_tokens,
            "temperature": 0.0,
            "stream": False,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=300) as r:
            body = json.loads(r.read().decode())
        recs.append({
            "index": i,
            "prompt": prompt,
            "text": body["choices"][0]["text"],
            "usage": body.get("usage"),
            "wall_s": round(time.perf_counter() - t0, 3),
        })
        print(f"[correctness] prompt {i} done usage={body.get('usage')}", flush=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(recs, f, ensure_ascii=False, indent=2)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
