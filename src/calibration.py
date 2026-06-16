"""
Generic SD-OCT calibration, derived from first-principles spectrometer physics.

This is a CLEAN-ROOM module: nothing here comes from any vendor's firmware. The two
calibration objects a spectral-domain OCT reconstruction needs are:

  1. the lambda->k resampling table (the camera samples uniformly in wavelength,
     but the FFT needs uniform wavenumber k = 2*pi/lambda, which is non-linear), and
  2. the dispersion-compensation phasor (a quadratic phase that undoes the material
     dispersion of the optics).

Both are standard, textbook SD-OCT (e.g. Wojtkowski et al., "Full range complex
spectral OCT", Opt. Lett. 2002; Wang & Rollins, dispersion compensation). We compute
the resampling positions directly from the spectrometer geometry, so the numbers are
physical, not fitted to any particular device.
"""
import numpy as np

N = 2048          # number of spectrometer pixels per A-line (line camera width)
N_TAPS = 8        # Lagrange interpolation support (8-point)


def lambda_to_k_tables(lambda0=840e-9, dlambda=50e-9, n_taps=N_TAPS):
    """Build the lambda->k resampling tables from spectrometer physics.

    Model: a line camera images a spectrum, so wavelength is (approximately) linear
    across the `N` pixels. The Fourier reconstruction, however, needs samples evenly
    spaced in wavenumber k = 2*pi/lambda. We therefore resample.

    For each uniform-k output bin `i` we find the (fractional) source pixel `src[i]`
    and precompute `n_taps` Lagrange weights so the kernel can evaluate
        out[i] = sum_k coeff[i, k] * in[baseIdx[i] + k].

    Parameters
    ----------
    lambda0 : float   central wavelength (m). 840 nm is a typical SD-OCT SLD source.
    dlambda : float   spectral width across the camera (m).

    Returns
    -------
    baseIdx : (N,) int32     index of the first of the n_taps neighbours.
    coeff   : (N, n_taps) f32 Lagrange weights.
    """
    px = np.arange(N)
    lam = lambda0 + (px / (N - 1) - 0.5) * dlambda      # wavelength, linear in pixel
    k = 2.0 * np.pi / lam                                # wavenumber, non-linear
    k_uniform = np.linspace(k.min(), k.max(), N)         # target grid: uniform in k

    # invert k(px): for each uniform-k sample, the source pixel position (fractional)
    src = np.interp(k_uniform, k[::-1], px[::-1].astype(float))

    half = n_taps // 2 - 1
    base = np.clip(np.floor(src).astype(np.int64) - half, 0, N - n_taps)
    frac = src - base                                    # position within the window

    # Lagrange weights: unique degree-(n_taps-1) polynomial through the nodes.
    coeff = np.ones((N, n_taps), dtype=np.float64)
    for a in range(n_taps):
        for b in range(n_taps):
            if a != b:
                coeff[:, a] *= (frac - b) / (a - b)
    return base.astype(np.int32), coeff.astype(np.float32)


def dispersion_phasor(a2=2.5e-6, k0=N // 2):
    """Second-order dispersion-compensation phasor: exp(i * a2 * (n - k0)^2).

    Material dispersion is, to leading order, a quadratic phase error in k. We undo
    it by multiplying each k-sample by a quadratic phasor of opposite sign. `a2` is
    the (device-specific) dispersion coefficient; here a generic value.
    """
    n = np.arange(N)
    return np.exp(1j * a2 * (n - k0) ** 2).astype(np.complex64)


def make_synthetic_frame(M, n_reflectors=3, seed=0):
    """A synthetic raw OCT frame: M A-lines of N uint16 spectra.

    Each A-line is a sum of cosines (one per reflector at a known depth) on a DC
    pedestal, with per-line random phase (speckle) so the across-line mean removes
    the DC but NOT the structure. Useful for validation and benchmarking.
    """
    rng = np.random.default_rng(seed)
    depths = np.linspace(0.08, 0.42, n_reflectors) * N
    amps = np.linspace(600, 250, n_reflectors)
    binv = np.arange(N)
    raw = np.full((M, N), 2000.0)
    for d, a in zip(depths, amps):
        ph = rng.uniform(0, 2 * np.pi, M)
        raw += a * np.cos(2 * np.pi * d * binv[None, :] / N + ph[:, None])
    raw += rng.normal(0, 10, (M, N))
    return np.clip(raw, 0, 65535).astype(np.uint16), depths
