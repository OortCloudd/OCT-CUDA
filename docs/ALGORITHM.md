# The algorithm and the GPU cost model

A self-contained, first-principles explanation. No prior optics, signal-processing, or GPU
knowledge assumed. Every formula is followed by the meaning of each of its terms.

---

## 1. Why a Fourier transform?

A spectral-domain OCT shines broadband light on a sample and interferes the reflected light
with a reference beam. For a single reflector at depth `z`, the spectrometer measures

```
    I(k) = I0 * [ 1 + 2*sqrt(Rs*Rr) * cos(2*k*z) ]
```

- `k = 2π/λ` — the **wavenumber** (spatial frequency of light), `λ` the wavelength. It is the
  variable the spectrometer sweeps (one camera pixel ↔ one value of `k`).
- `z` — the **depth** of the reflector; the unknown we want.
- `I0` — the source intensity; the constant (DC) background, carries no depth information.
- `Rs, Rr` — sample/reference reflectivities; they set the fringe amplitude.
- `cos(2*k*z)` — **the fringe.** As a function of `k`, it is a cosine of frequency `2z`.

**Key fact:** the fringe is a cosine in `k` whose frequency is proportional to depth. With
several reflectors the signal is a *sum of cosines*, one per depth. **Frequency = depth.**

The Fourier transform answers "which frequencies, and how strong?", so applying it to the
spectrum yields the **depth profile** directly. The discrete version (what the computer runs,
and what the FFT computes fast) is

```
    X[f] = Σ_{n=0..N-1}  x[n] * exp(-2πi * f*n / N)
```

- `x[n]` — sample `n` of the (sampled) spectrum, `N = 2048` points per A-line.
- `X[f]` — amount of frequency `f` present = reflected intensity at depth-bin `f`.
- `exp(-2πi f n / N)` — a "test wave" of frequency `f`; the sum measures how much `x`
  correlates with it. `i` is the imaginary unit, so `X[f]` is complex (magnitude = strength).

An **A-scan** is one depth profile (one image column = one FFT). A **B-scan** is a 2-D image,
hundreds of A-scans stacked as the beam scans laterally.

---

## 2. The reconstruction pipeline (one A-line)

| # | Stage | Formula (with each term) |
|---|-------|--------------------------|
| 1 | **Background** | `x1[n] = x_raw[n] - mean_over_lines(x_raw)[n]`. The mean across A-lines is the DC / fixed pattern common to all of them; subtracting it keeps only the depth-bearing fringes. |
| 2 | **λ→k resample** | `x2[i] = Σ_{k=0..7} w[i,k] * x1[base[i]+k]`, with Lagrange weights `w[i,k] = Π_{j≠k} (p_i - j)/(k - j)`. The camera samples uniformly in `λ` but the FFT needs uniform `k=2π/λ`; `p_i` is the (fractional) source position for output bin `i`, and the weights are the unique degree-7 polynomial through the 8 neighbours evaluated at `p_i`. |
| 3–5 | **Analytic signal** | `x4 = IFFT( zero_negative_half( FFT(x2) ) )`. Zeroing the upper half of the spectrum is a Hilbert transform: it removes the complex-conjugate mirror image. After this, `x4` is complex (phase resolved). *This is why the pipeline has 3 FFTs.* |
| 6 | **Dispersion** | `x5[k] = x4[k] * exp(i*φ(k))`, `φ(k) = a2*(k-k0)²`. Optical dispersion is, to leading order, a quadratic phase error in `k`; multiplying by a quadratic phasor of opposite sign (`a2` = dispersion coefficient) cancels it. `exp(iφ)` is a unit complex number — a rotation by angle `φ`. |
| 7 | **FFT** | `X = FFT(x5)` → the depth profile. |
| 8 | **Log magnitude** | `A[d] = log10( Re(X[d])² + Im(X[d])² + ε )`. `|X[d]|² = Re²+Im²` is the intensity at depth `d`; `log10` compresses the ~10⁶ dynamic range so the eye sees both bright and faint; `ε=1e-8` avoids `log(0)`. |

All FFTs are **unnormalized** (the cuFFT convention): the forward and inverse apply no `1/N`.

---

## 3. The GPU cost model (why fusion wins)

On this workload **compute is cheap; moving data is expensive**. The time of a memory-bound
kernel is

```
    T ≈ Q / B
```

- `T` — execution time.
- `Q` — total bytes moved to/from **global** memory (the big, slow VRAM).
- `B` — memory bandwidth (e.g. ~360 GB/s on an RTX 3060, ~864 GB/s on an L40S).

The working buffer for a batch of `M` A-lines is `M·N` complex = `8·M·N` bytes. A standard
pipeline touches it once per pointwise pass and twice per FFT (read+write). With 3 FFTs and
~4 pointwise passes:

```
    Q_pipeline ≈ 12 · 8·M·N  =  96·M·N bytes
```

A fully **fused** kernel reads the raw input once and writes the image once; everything else
stays in registers:

```
    Q_fused ≈ 4·M·N (raw in)  +  4·1024·M (image out)   ≪  Q_pipeline
```

so the speedup is bounded by the traffic ratio, `S = T_baseline / T_fused`. Measured here:
`S ≈ 0.61/0.33 ≈ 1.9`.

**The GPU mental model.** Thousands of *threads*, grouped in *blocks*; each block has a fast
*shared-memory* scratchpad and each thread has even-faster *registers*; all share the slow
*global memory*. Speed: registers ≫ shared ≫ global. Optimizing = minimizing global traffic
`Q`. That is exactly what putting all 3 FFTs + the pointwise stages in one kernel achieves.

---

## 4. The cuFFTDx fusion, concretely

`cuFFTDx` provides a `__device__` FFT you call **inside** your kernel; the A-line lives in
registers across all three transforms. For size 2048, C2C, `sm_86`: 128 threads/block, 16
elements/thread, 8 KB shared scratch. The register↔bin mapping (verified empirically with
pure tones) is simply

```
    bin(thread t, element e) = t + e*128
```

because the FFT stride equals the block dimension (128) — no permutation. Knowing the bin per
register slot is what lets the kernel apply the per-frequency stages (zero-neg-freq,
dispersion, log) correctly. See `src/fused_cufftdx.py`.

---

## References (published, the basis for this clean-room implementation)

- M. Wojtkowski et al., *Full range complex spectral optical coherence tomography technique in
  eye imaging*, Opt. Lett. 27(16), 2002.
- R. Leitgeb, C. Hitzenberger, A. Fercher, *Performance of Fourier domain vs. time domain
  OCT*, Opt. Express 11(8), 2003.
- M. Wojtkowski et al., *Ultrahigh-resolution, high-speed, Fourier domain OCT and methods for
  dispersion compensation*, Opt. Express 12(11), 2004.
