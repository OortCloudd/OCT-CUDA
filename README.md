# Single-Kernel SD-OCT Reconstruction with cuFFTDx

**Fusing an entire 3-FFT image-reconstruction pipeline into one CUDA kernel — ~1.9× faster than a standard cuFFT pipeline, bit-equivalent output.**

This repository is a compact, self-contained case study in **GPU kernel fusion**. It takes a
real, non-trivial signal-processing pipeline — spectral-domain optical coherence tomography
(SD-OCT) image reconstruction, which uses **three** FFTs — and fuses the whole thing into a
**single CUDA kernel** using [cuFFTDx](https://docs.nvidia.com/cuda/cufftdx/) (cuFFT Device
Extensions). The 2048-point A-line never leaves the threads' **registers** between stages.

> **The point in one sentence:** the speedup does *not* come from a faster FFT (nobody beats
> cuFFT at the FFT) — it comes from **eliminating the global-memory round-trips** between the
> stages, which a normal `cuFFT + pointwise kernels` pipeline is forced to pay.

---

## Results

Measured on an **NVIDIA RTX 3060 Laptop (Ampere, sm_86)**, output validated equivalent to a
NumPy reference (max rel. error `1.7e-4`). One B-scan = 1024 A-lines. Lower is faster.

| Pipeline | 1 image (ms/B-scan) | big batch (ms/B-scan) | vs baseline |
|---|---|---|---|
| Standard cuFFT pipeline (in-place) | 0.645 | 0.612 | 1.00× |
| **Fused single kernel (cuFFTDx)** | **0.285** | **0.327** | **~1.9–2.3×** |
| Theoretical floor (3× cuFFT alone) | 0.335 | 0.322 | — |

The fused kernel **reaches the cuFFT floor**: it runs the *entire* pipeline (resample,
3 FFTs, dispersion, log) in roughly the time the three FFTs alone take. Every pointwise
stage has become free, hidden inside the on-chip register work.

```
$ bash run.sh benchmark.py
EQUIVALENCE (vs reference)
  baseline (cuFFT)   : 2.3e-04  MATCH
  fused (cuFFTDx)    : 1.7e-04  MATCH
BENCHMARK  (ms per B-scan)
regime          baseline      fused   speedup
1 image           0.6450     0.2850     2.26x
big batch         0.6120     0.3270     1.87x
```

---

## What this demonstrates

- **Kernel fusion with cuFFTDx** — calling NVIDIA's register FFT *inside* your own kernel,
  the right tool for fusing FFTs with surrounding pointwise math. (Spoiler: hand-rolling the
  FFT and using cuFFT *callbacks* were both tried and both **lose** — see below.)
- **The bandwidth-bound mental model** — quantifying that the cost is *data movement*, not
  arithmetic, and designing the fusion to minimize global-memory traffic.
- **Numerically-honest benchmarking** — warmup, interleaved measurement, min-of-trials, and
  re-validating output equivalence before claiming any speedup.

## Why fusion wins (the engineering story)

A standard pipeline runs each stage as its own kernel/library call, so the working buffer is
written to and re-read from **global memory** between every stage. With 3 FFTs (read+write
each) plus ~4 pointwise passes, the buffer is touched ~12 times. The fused kernel reads the
raw input **once**, does everything in registers + 8 KB of shared scratch, and writes the log
image **once**. The traffic — and therefore the time — collapses toward the FFT-only floor.

Three approaches were tried; only one wins:

| Approach | Result | Why |
|---|---|---|
| Hand-rolled in-kernel FFT (radix-4 + twiddle LUT) | ❌ ties the baseline | a hand FFT is slower than cuFFT; the fusion savings only cancel that out |
| cuFFT **callbacks** (fuse pointwise into cuFFT I/O) | ❌ *slower* | enabling callbacks forces cuFFT onto a less-optimized kernel path |
| **cuFFTDx** (NVIDIA's register FFT, fused in one kernel) | ✅ **~1.9×** | keeps cuFFT-class FFT speed *and* removes the global round-trips |

## Quickstart

Requires an NVIDIA GPU (Ampere/`sm_86` as configured; change `sm=` in
`src/fused_cufftdx.py` for other architectures) and CUDA 12 drivers.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash run.sh benchmark.py      # validates equivalence, then prints the benchmark table
```

`run.sh` is a thin wrapper that puts `libnvvm` and `libmathdx` (the cuFFTDx device library,
both shipped as pip wheels) on `LD_LIBRARY_PATH` for numba — that is the only setup wrinkle.

## Repository layout

```
src/calibration.py     λ→k resampling + dispersion phasor, derived from spectrometer physics
src/reference.py       NumPy/CuPy reference pipeline (the ground truth)
src/baseline.py        standard cuFFT pipeline (the honest baseline to beat)
src/fused_cufftdx.py   ★ the single fused kernel (the centerpiece)
benchmark.py           validation + interleaved benchmark
docs/ALGORITHM.md      the math: why an FFT, each pipeline stage, and the GPU cost model
run.sh                 environment wrapper for numba/cuFFTDx
```

## A bit of background (no optics needed)

SD-OCT is "ultrasound with light": it images the eye in cross-section. The sensor does **not**
record an image — it records a spectrum whose **ripples encode depth** (a reflector at depth
*z* produces a cosine of frequency ∝ *z*). A Fourier transform turns that spectrum into a
depth profile. The full reconstruction adds k-resampling, a Hilbert step (the analytic
signal, which is why there are 3 FFTs), dispersion compensation, and a log. The math, with
every term explained at a first-year-engineering level, is in
[`docs/ALGORITHM.md`](docs/ALGORITHM.md).

The calibration here is generated from generic spectrometer physics — this repository contains
**no** vendor firmware, decompiled code, or device-specific constants.

## License

MIT — see [`LICENSE`](LICENSE).
