#!/usr/bin/env python3
"""
Validate equivalence + benchmark the three implementations:
  - reference   (NumPy/CuPy, ground truth)
  - baseline    (standard cuFFT pipeline)
  - fused       (single-kernel cuFFTDx)

Run with the environment wrapper (see run.sh), which puts libnvvm + libmathdx on the
path for numba/cuFFTDx:

    bash run.sh benchmark.py

Methodology: GPU warmup, INTERLEAVED measurement (A, B, A, B...) to cancel clock
drift, min over trials. A speedup you cannot reproduce cleanly is not a speedup.
"""
import sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import numpy as np
import cupy as cp
from cupy.cuda import cufft
from numba import cuda

import calibration as C
import reference as R
import baseline as B
import fused_cufftdx as F

APB = 1024   # A-lines per B-scan (for the per-B-scan figures)


def sync():
    cuda.synchronize(); cp.cuda.Stream.null.synchronize()


def timed_interleaved(variants, rounds=60, warmup=15):
    """Measure each variant with CUDA events (pure GPU time), interleaved round-robin
    so any clock drift hits them equally; keep the min. CUDA events (not wall-clock)
    are immune to CPU/host noise."""
    for fn in variants.values():
        for _ in range(warmup):
            fn()
    sync()
    best = {k: 1e18 for k in variants}
    for _ in range(rounds):
        for k, fn in variants.items():
            s, e = cp.cuda.Event(), cp.cuda.Event()
            s.record(); fn(); e.record(); e.synchronize()
            best[k] = min(best[k], cp.cuda.get_elapsed_time(s, e))
    return best


def main():
    baseIdx, coeff = C.lambda_to_k_tables()
    phasor = C.dispersion_phasor()

    # ---------- 1. equivalence ----------
    print("=" * 64)
    print("EQUIVALENCE (vs NumPy/CuPy reference, max relative error)")
    print("=" * 64)
    M = 512
    raw, depths = C.make_synthetic_frame(M, seed=3)
    ref = R.reconstruct(raw, baseIdx, coeff, phasor)

    # sanity: reflectors land at the injected depths
    peaks = sorted(np.argsort(ref.mean(0))[::-1][:6])
    print(f"injected reflector depths : {depths.astype(int).tolist()}")
    print(f"strongest reconstructed bins : {peaks}")

    bi = cp.asarray(baseIdx.astype(np.int32)); cf = cp.asarray(coeff.reshape(-1).astype(np.float32))
    ph_c = cp.asarray(phasor)
    raw_g = cp.asarray(raw.reshape(-1).astype(np.uint16))
    bkgd_g = cp.asarray((-np.mean(raw.astype(np.float32), axis=0)).astype(np.float32))

    pipe = B.CuFFTPipeline(M)
    base_out = cp.asnumpy(pipe.run(raw_g, bkgd_g, bi, cf, ph_c))
    fused_out = F.reconstruct(raw, baseIdx, coeff, phasor)

    def relerr(a):
        return float(np.abs(a - ref).max() / (np.abs(ref).max() + 1e-9))
    print(f"  baseline (cuFFT)   : {relerr(base_out):.2e}  {'MATCH' if relerr(base_out) < 1e-3 else 'FAIL'}")
    print(f"  fused (cuFFTDx)    : {relerr(fused_out):.2e}  {'MATCH' if relerr(fused_out) < 1e-3 else 'FAIL'}")

    # ---------- 2. benchmark (interleaved, warmed up) ----------
    # warmup the GPU hard to settle clocks
    _w = cp.empty((65536, C.N), cp.complex64); _p = cufft.Plan1d(C.N, cufft.CUFFT_C2C, 65536)
    for _ in range(50):
        _p.fft(_w, _w, cufft.CUFFT_FORWARD)
    sync(); del _w, _p; cp.get_default_memory_pool().free_all_blocks()

    print("\n" + "=" * 64)
    print("BENCHMARK  (ms per B-scan; lower = faster)")
    print("=" * 64)
    print(f"{'regime':14s}{'baseline':>11}{'fused':>11}{'speedup':>10}")
    print("-" * 46)
    for label, M in [("1 image", 1024), ("big batch", 65536)]:
        raw, _ = C.make_synthetic_frame(M, seed=1)
        bkgd = (-np.mean(raw.astype(np.float32), axis=0)).astype(np.float32)
        # baseline buffers
        raw_g = cp.asarray(raw.reshape(-1).astype(np.uint16)); bkgd_g = cp.asarray(bkgd)
        pipe = B.CuFFTPipeline(M)
        def base_run(): pipe.run(raw_g, bkgd_g, bi, cf, ph_c)
        # fused buffers
        d = F.to_device(raw, bkgd, baseIdx, coeff, phasor)
        def fused_run(): F.launch(*d, M)
        best = timed_interleaved({'baseline': base_run, 'fused': fused_run})
        nb = M / APB
        print(f"{label:14s}{best['baseline']/nb:>11.4f}{best['fused']/nb:>11.4f}"
              f"{best['baseline']/best['fused']:>9.2f}x")


if __name__ == '__main__':
    main()
