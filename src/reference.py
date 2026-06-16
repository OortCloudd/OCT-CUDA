"""
Reference SD-OCT reconstruction (NumPy/CuPy) — the ground truth.

Implements the standard full-range, dispersion-compensated SD-OCT pipeline. This is
the slow-but-correct version every other implementation is validated against.

Pipeline (one A-line of N=2048 real samples -> one depth profile):
  1. background subtraction (remove the DC / fixed-pattern common to all A-lines)
  2. lambda->k resampling (8-tap Lagrange)
  3. FFT forward
  4. zero the negative-frequency half  -> analytic signal (Hilbert), removes the mirror
  5. FFT inverse (unnormalized)
  6. dispersion compensation (multiply by the quadratic phasor)
  7. FFT forward -> depth profile
  8. log10 of the squared magnitude, cropped to DEPTH bins

All FFTs are unnormalized C2C (cuFFT convention), so the reference uses cupy.fft with
matching norms; this makes it bit-comparable to the GPU implementations.
"""
import numpy as np
import cupy as cp

from calibration import N, dispersion_phasor

DEPTH = 1024


def reconstruct(raw_u16, baseIdx, coeff, phasor, depth=DEPTH):
    """raw_u16: (M, N) uint16. Returns (M, depth) float32 log-magnitude image."""
    raw = cp.asarray(raw_u16.astype(np.float32))
    # 1. background = -mean across A-lines (fixed-pattern / DC removal)
    bkgd = -cp.mean(raw, axis=0)
    sub = raw + bkgd[None, :]
    # 2. resample (8-tap Lagrange): out[i] = sum_k coeff[i,k] * sub[baseIdx[i]+k]
    bi = cp.asarray(baseIdx.astype(np.int64))
    gather = bi[:, None] + cp.arange(coeff.shape[1])[None, :]
    work = cp.sum(sub[:, gather] * cp.asarray(coeff)[None], axis=2).astype(cp.complex64)
    # 3. FFT forward
    work = cp.fft.fft(work, axis=1, norm='backward')
    # 4. zero negative-freq half
    work[:, N // 2:] = 0
    # 5. FFT inverse (unnormalized)
    work = cp.fft.ifft(work, axis=1, norm='forward')
    # 6. dispersion
    work = work * cp.asarray(phasor)[None, :]
    # 7. FFT forward -> depth
    work = cp.fft.fft(work, axis=1, norm='backward')
    # 8. log magnitude
    mag = cp.abs(work[:, :depth]) ** 2 + 1e-8
    return cp.asnumpy(cp.log10(mag))
