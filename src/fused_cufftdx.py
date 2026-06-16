"""
THE CENTERPIECE: the entire SD-OCT reconstruction fused into ONE CUDA kernel using
cuFFTDx (cuFFT Device Extensions, via nvmath.device).

Why this is the interesting bit
-------------------------------
A normal cuFFT pipeline pays a global-memory round-trip for every FFT and every
pointwise pass. Here, the three FFTs and all the pointwise stages (resample,
zero-neg-freq, dispersion, log) run inside a SINGLE kernel, with the 2048-point
A-line living in the threads' REGISTERS the whole time. The data is read from global
memory once and the log image is written once — nothing in between touches global.

That is what makes it ~1.9x faster than the cuFFT pipeline: the win is the eliminated
memory traffic, NOT a faster FFT (cuFFTDx runs NVIDIA's own register FFT).

Key cuFFTDx facts for size=2048, C2C, sm_86 (Ampere):
  128 threads/block, 16 elements/thread held in registers, 8 KB shared scratch.
  The register<->bin mapping (verified empirically with pure tones) is simply
      bin(thread t, element e) = t + e*128
  because stride == block_dim == 128 (no permutation). This lets us apply the
  per-bin pointwise stages (zero-neg, dispersion, log) on the right frequencies.

Idioms that bite if you get them wrong:
  * thread_data / shared must use cuFFTDx's `float32x2` type, not numpy complex64,
    or the FFT(...) overload silently does not match.
  * write with thread_data[e] = float32x2(re, im); .x/.y are read-only.
  * pass the dispersion phasor as (N,2) float32 and index phasor[b,0], phasor[b,1].
"""
import math
import numpy as np
from numba import cuda, float32
from nvmath.device import fft as devfft, float32x2
from nvmath.device.vector_types_numba import float32x2_type

from calibration import N

DEPTH = 1024

FFT = devfft(fft_type='c2c', size=N, precision=np.float32, direction='forward',
             sm=86, execution='Block', ffts_per_block=1)
IFFT = devfft(fft_type='c2c', size=N, precision=np.float32, direction='inverse',
              sm=86, execution='Block', ffts_per_block=1)

EPT = FFT.elements_per_thread          # 16
BDIM = FFT.block_dim[0]                 # 128
STRIDE = FFT.stride                     # 128
SS = FFT.storage_size                   # 16
SMEM_BYTES = max(FFT.shared_memory_size, IFFT.shared_memory_size)  # 8192
CVT = float32x2_type
assert STRIDE == BDIM, (STRIDE, BDIM)   # the bin = t + e*BDIM mapping relies on this


@cuda.jit(link=FFT.files + IFFT.files, fastmath=True)
def _fused(raw, bkgd, baseIdx, coeff, phasor, out):
    m = cuda.blockIdx.x
    tid = cuda.threadIdx.x
    shared = cuda.shared.array(0, dtype=CVT)
    td = cuda.local.array(SS, dtype=CVT)
    base_raw = m * N

    # 1. resample (8-tap Lagrange) + background, real -> complex (imag=0)
    for e in range(EPT):
        b = tid + e * BDIM                 # the true frequency bin this slot holds
        bi = baseIdx[b]
        cbase = b * 8
        acc = float32(0.0)
        for k in range(8):
            acc += coeff[cbase + k] * (float32(raw[base_raw + bi + k]) + bkgd[bi + k])
        td[e] = float32x2(acc, float32(0.0))

    FFT(td, shared)                        # 2. forward FFT

    for e in range(EPT):                   # 3. zero negative-freq half
        if tid + e * BDIM >= 1024:
            td[e] = float32x2(float32(0.0), float32(0.0))

    IFFT(td, shared)                       # 4. inverse FFT (unnormalized)

    for e in range(EPT):                   # 5. dispersion (complex multiply)
        b = tid + e * BDIM
        pr = phasor[b, 0]; pi = phasor[b, 1]
        z = td[e]
        td[e] = float32x2(z.x * pr - z.y * pi, z.x * pi + z.y * pr)

    FFT(td, shared)                        # 6. forward FFT -> depth

    obase = m * DEPTH                      # 7. log10 magnitude^2, bin < DEPTH
    for e in range(EPT):
        b = tid + e * BDIM
        if b < DEPTH:
            z = td[e]
            out[obase + b] = float32(math.log10(z.x * z.x + z.y * z.y + float32(1e-8)))


def to_device(raw_u16, bkgd, baseIdx, coeff, phasor):
    """Upload host arrays to device in the layouts the kernel expects."""
    M = raw_u16.shape[0]
    return (cuda.to_device(raw_u16.reshape(-1).astype(np.uint16)),
            cuda.to_device(bkgd.astype(np.float32)),
            cuda.to_device(baseIdx.astype(np.int32)),
            cuda.to_device(coeff.reshape(-1).astype(np.float32)),
            cuda.to_device(phasor.astype(np.complex64).view(np.float32).reshape(N, 2)),
            cuda.device_array(M * DEPTH, np.float32))


def launch(d_raw, d_bkgd, d_bi, d_cf, d_ph, d_out, M):
    """Single fused launch (device-resident; no host transfers)."""
    _fused[M, BDIM, 0, SMEM_BYTES](d_raw, d_bkgd, d_bi, d_cf, d_ph, d_out)


def reconstruct(raw_u16, baseIdx, coeff, phasor):
    """Convenience: host -> device -> fused kernel -> host (M, DEPTH) image."""
    M = raw_u16.shape[0]
    bkgd = (-np.mean(raw_u16.astype(np.float32), axis=0)).astype(np.float32)
    d = to_device(raw_u16, bkgd, baseIdx, coeff, phasor)
    launch(*d, M)
    cuda.synchronize()
    return d[-1].copy_to_host().reshape(M, DEPTH)
