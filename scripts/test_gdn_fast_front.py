#!/usr/bin/env python3
"""PR-3B numeric + microbench test: official fused_gdn_gating vs fast kernel.

Run on NPU6:  ASCEND_RT_VISIBLE_DEVICES=6 python3 tp1_opti/scripts/test_gdn_fast_front.py
"""
import os
import sys
import time

import torch
import torch_npu  # noqa: F401

from vllm_ascend.ops.triton.fused_gdn_gating import fused_gdn_gating_patch
from vllm_ascend.ops.triton.triton_utils import init_device_properties_triton


def run(A_log, a, b, dt_bias, fast: bool):
    os.environ["VLLM_ASCEND_GDN_FAST_FRONT"] = "1" if fast else "0"
    return fused_gdn_gating_patch(A_log, a, b, dt_bias)


def main():
    torch.npu.set_device(0)
    init_device_properties_triton()
    dev = torch.device("npu:0")
    H = 48
    torch.manual_seed(0)
    A_log = (torch.randn(H, device=dev, dtype=torch.float32) * 0.1).contiguous()
    dt_bias = (torch.randn(H, device=dev, dtype=torch.float32) * 0.1).contiguous()
    ok = True
    for M in (1, 4, 6, 32, 4096, 16384):
        ba = torch.randn(M, 2 * H, device=dev, dtype=torch.bfloat16)
        b = ba[:, :H]       # strided view: stride(0)=96 (PR-3B input)
        a = ba[:, H:]
        ac, bc = a.contiguous(), b.contiguous()  # official path copies first
        # Official in real code always receives contiguous a/b (after .contiguous()).
        g0, beta0 = run(A_log, ac, bc, dt_bias, fast=False)
        # Fast path must match on both strided (real opti input) and contiguous.
        g1, beta1 = run(A_log, a, b, dt_bias, fast=True)
        g1c, beta1c = run(A_log, ac, bc, dt_bias, fast=True)
        torch.npu.synchronize()
        dg = (g0.float() - g1.float()).abs().max().item()
        beta_equal = torch.equal(beta0, beta1)
        dgc = (g0.float() - g1c.float()).abs().max().item()
        beta_eq_c = torch.equal(beta0, beta1c)
        status = "PASS" if (dg <= 1e-5 and beta_equal and dgc <= 1e-5 and beta_eq_c) else "FAIL"
        if status != "PASS":
            ok = False
        print(f"M={M:6d} fast_vs_official strided: max|dg|={dg:.3e} beta_eq={beta_equal} | "
              f"contig: max|dg|={dgc:.3e} beta_eq={beta_eq_c} -> {status}")

    # microbenchmark M=4 and M=6 strided
    for M in (4, 6):
        ba = torch.randn(M, 2 * H, device=dev, dtype=torch.bfloat16)
        b, a = ba[:, :H], ba[:, H:]
        b_contig, a_contig = b.contiguous(), a.contiguous()
        for fast in (False, True):
            aa, bb = (a, b) if fast else (a_contig, b_contig)
            for _ in range(30):
                run(A_log, aa, bb, dt_bias, fast=fast)
            torch.npu.synchronize()
            t0 = time.perf_counter()
            iters = 200
            for _ in range(iters):
                run(A_log, aa, bb, dt_bias, fast=fast)
            torch.npu.synchronize()
            us = (time.perf_counter() - t0) / iters * 1e6
            print(f"bench(host-loop) M={M} fast={int(fast)}: {us:.2f} us/call")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
