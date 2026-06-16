"""
Baseline: a standard cuFFT-based SD-OCT pipeline.

This is what a competent engineer writes WITHOUT kernel fusion: tight pointwise
kernels + NVIDIA's cuFFT for the three transforms, all in-place (no per-call
allocation). It is fast and correct — and it is the honest reference our fused
kernel must beat.

The cost structure: the working buffer is read+written by each of the 3 cuFFT calls
AND by each pointwise pass. That global-memory traffic is what the fused kernel
(src/fused_cufftdx.py) eliminates.
"""
import numpy as np
import cupy as cp
from cupy.cuda import cufft

from calibration import N

DEPTH = 1024

_KERNELS = r'''
extern "C" {
// 8-tap Lagrange resample + background subtraction, real input -> complex (imag=0)
__global__ void resample(const unsigned short* __restrict__ raw, float2* __restrict__ out,
        const float* __restrict__ bkgd, const int* __restrict__ baseIdx,
        const float* __restrict__ coeff){
  int line = blockIdx.x;
  const unsigned short* r = raw + (size_t)line*2048;
  float2* o = out + (size_t)line*2048;
  for(int i=threadIdx.x;i<2048;i+=blockDim.x){
    int b=baseIdx[i]; const float* c=coeff+i*8; float acc=0.f;
    #pragma unroll
    for(int k=0;k<8;k++) acc += c[k]*((float)r[b+k]+bkgd[b+k]);
    o[i].x=acc; o[i].y=0.f;
  }
}
// zero the negative-frequency half [1024..2047]
__global__ void zeroneg(float2* d){
  int line=blockIdx.x; float2* o=d+(size_t)line*2048;
  for(int i=1024+threadIdx.x;i<2048;i+=blockDim.x){ o[i].x=0.f; o[i].y=0.f; }
}
// dispersion: complex multiply by phasor[bin]
__global__ void disp(float2* d, const float2* __restrict__ ph){
  int line=blockIdx.x; float2* o=d+(size_t)line*2048;
  for(int i=threadIdx.x;i<2048;i+=blockDim.x){
    float2 a=o[i], b=ph[i];
    o[i].x=a.x*b.x-a.y*b.y; o[i].y=a.x*b.y+a.y*b.x;
  }
}
// log10 magnitude^2 for bin<depth
__global__ void logmag(const float2* __restrict__ d, float* __restrict__ out, int depth){
  int line=blockIdx.x; const float2* in=d+(size_t)line*2048; float* o=out+(size_t)line*depth;
  for(int i=threadIdx.x;i<depth;i+=blockDim.x){
    float2 z=in[i]; o[i]=log10f(z.x*z.x+z.y*z.y+1e-8f);
  }
}
}'''
_mod = cp.RawModule(code=_KERNELS)
_resample = _mod.get_function('resample')
_zeroneg = _mod.get_function('zeroneg')
_disp = _mod.get_function('disp')
_log = _mod.get_function('logmag')


class CuFFTPipeline:
    """Reusable in-place cuFFT pipeline (plan + buffers cached for a given batch M)."""
    def __init__(self, M, depth=DEPTH):
        self.M, self.depth = M, depth
        self.plan = cufft.Plan1d(N, cufft.CUFFT_C2C, M)
        self.work = cp.empty((M, N), cp.complex64)
        self.out = cp.empty((M, depth), cp.float32)

    def run(self, raw_g, bkgd_g, bi, cf, ph):
        M = self.M
        _resample((M, 1, 1), (256, 1, 1), (raw_g, self.work, bkgd_g, bi, cf))
        self.plan.fft(self.work, self.work, cufft.CUFFT_FORWARD)
        _zeroneg((M, 1, 1), (256, 1, 1), (self.work,))
        self.plan.fft(self.work, self.work, cufft.CUFFT_INVERSE)   # unnormalized
        _disp((M, 1, 1), (256, 1, 1), (self.work, ph))
        self.plan.fft(self.work, self.work, cufft.CUFFT_FORWARD)
        _log((M, 1, 1), (256, 1, 1), (self.work, self.out, np.int32(self.depth)))
        return self.out
