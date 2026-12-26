"""
Faddeeva Function Implementation for MLX
=========================================

MLX-optimized implementation using pre-computed lookup tables with
bilinear interpolation for the Voigt profile computation.

For XPS fitting, z = (E - E₀ + iγ) / (σ√2) with typical:
- Im(z) = γ/(σ√2) ∈ [0.05, 0.8]  (γ ~ 0.1-0.5, σ ~ 0.5-1.5)
- Re(z) ∈ [-15, 15]  (energy range around peak)

Strategy:
- Pre-compute w(x + iy) for a 2D grid of (x, y) values
- Use bilinear interpolation for GPU-friendly evaluation
- Outside the grid, |z| exceeds 15 and the asymptotic series of w(z) is
  used instead (MLX); the NumPy lookup calls scipy there

Domain. The table covers ``|x| <= 15`` and ``0 <= y <= 16`` with
``x = (E - c)/(σ√2)`` and ``y = γ/(σ√2)``. Before this was extended the
table stopped at ``y ∈ [0.01, 1]`` (``0.707 <= σ/γ <= 70.7``) and the MLX
lookups returned the value at the edge for anything outside it.
"""

import numpy as np

try:
    import mlx.core as mx

    from ._mlx_support import mlx_usable as _mlx_usable
    HAS_MLX = _mlx_usable()  # installed AND the default device can execute work
except ImportError:
    HAS_MLX = False
    mx = None

# Constants
SQRT2 = np.sqrt(2.0)
SQRT2PI = np.sqrt(2.0 * np.pi)
SQRTPI = np.sqrt(np.pi)
INV_SQRTPI = 1.0 / SQRTPI

# ============================================================
# Lookup Table for Faddeeva Function
# ============================================================

# Coefficients a_k = (2k-1)!!/2^k of the asymptotic series
#     w(z) ~ (i/√π) Σ_k a_k z^-(2k+1),   Im z >= 0, |z| -> ∞
# (Abramowitz & Stegun 7.1.23, written for w). Seven terms: at |z| = 15 the
# first omitted term is 4e-14 relative to the leading one, far below float32.
_ASYMPTOTIC_COEFFS = (1.0, 0.5, 0.75, 1.875, 6.5625, 29.53125, 162.421875)


class FaddeevaTable:
    """
    Pre-computed lookup table for Faddeeva function.

    Grid specifications:
    - x: [-15, 15] with 1501 points (dx = 0.02)
    - y: a row at y = 0, then log-spaced rows from about 1e-3 to about 16.
      The rows inside ``y_range`` (default [0.01, 1.0], 100 points) are the
      original grid; the same ratio is continued below and above it.

    Interpolation is bilinear in x and, in y, linear in log y — except in the
    first interval (0 to the first positive row), where it is linear in y.
    Outside the table ``|z| > 15`` holds, and the MLX lookups switch to the
    asymptotic series (:func:`_asymptotic_w_mlx`).

    Accuracy: set by the x step. The interpolation error of Re w is at most
    about 1e-4 in absolute terms (near x = 0 for small y) and falls quickly
    with |x|.
    """

    def __init__(self, x_range=(-15, 15), x_points=1501,
                 y_range=(0.01, 1.0), y_points=100,
                 y_extent=(1.0e-3, 16.0)):
        """Initialize and compute lookup table.

        ``y_range`` and ``y_points`` define the core log-spaced rows;
        ``y_extent`` is how far the same spacing is continued on either side
        (to the first row at or beyond each end). A row at y = 0 is always
        added. ``y_extent[1]`` must be at least ``max(|x_range|)`` so that
        every point outside the table has ``|z|`` beyond it.
        """
        import scipy.special as sps

        self.x_min, self.x_max = x_range
        self.nx = x_points

        # Grid
        self.x_grid = np.linspace(self.x_min, self.x_max, self.nx)
        core = np.geomspace(y_range[0], y_range[1], y_points)  # Log-spaced
        log_ratio = np.log(core[1] / core[0])
        n_below = max(0, int(np.ceil(np.log(y_range[0] / y_extent[0]) / log_ratio - 1e-9)))
        # Above the core the rows are four times denser: w falls like 1/y
        # there, and the derivative formulas amplify the interpolation error
        # by 2|z|².
        log_ratio_above = log_ratio / 4.0
        n_above = max(
            0, int(np.ceil(np.log(y_extent[1] / y_range[1]) / log_ratio_above - 1e-9))
        )
        below = y_range[0] * np.exp(-log_ratio * np.arange(n_below, 0, -1))
        above = y_range[1] * np.exp(log_ratio_above * np.arange(1, n_above + 1))
        self.y_grid = np.concatenate([[0.0], below, core, above])
        self.ny = len(self.y_grid)
        self.y_min = 0.0
        self.y_max = float(self.y_grid[-1])
        if self.y_max < max(abs(self.x_min), abs(self.x_max)):
            raise ValueError("y_extent[1] must reach max(|x_range|)")

        self.dx = self.x_grid[1] - self.x_grid[0]

        # Compute w(x + iy) for all grid points
        X, Y = np.meshgrid(self.x_grid, self.y_grid, indexing='xy')
        Z = X + 1j * Y
        W = sps.wofz(Z)

        # Store real and imaginary parts separately
        self.w_real = W.real.astype(np.float32)  # (ny, nx)
        self.w_imag = W.imag.astype(np.float32)  # (ny, nx)

        # Derivative tables, formed in float64 before the cast. In float32
        # the identities lose their leading terms: dw/dz = -2zw + 2i/√π to a
        # part in 2|z|², and d(zw)/dz = w + z dw/dz to a part in 4|z|⁴.
        dW = -2.0 * Z * W + 2j / SQRTPI
        self.dw_real = dW.real.astype(np.float32)
        self.dw_imag = dW.imag.astype(np.float32)
        self.dzw_real = (W + Z * dW).real.astype(np.float32)   # Re d(zw)/dz
        self._deriv_mlx = None

        # MLX arrays (lazy initialization)
        self._w_real_mlx = None
        self._w_imag_mlx = None
        self._x_grid_mlx = None
        self._y_grid_mlx = None

    def y_index(self, y):
        """Row index and weight for y (NumPy; scalar or array).

        Returns ``(iy0, fy)`` with ``iy1 = iy0 + 1``: the value is
        ``(1 - fy) * row[iy0] + fy * row[iy1]``. ``y`` is limited to the
        table first; points beyond ``y_max`` are the caller's to replace
        (see :meth:`outside`).
        """
        y = np.clip(np.asarray(y, dtype=np.float64), self.y_min, self.y_max)
        iy0 = np.clip(np.searchsorted(self.y_grid, y, side="right") - 1, 0, self.ny - 2)
        y0 = self.y_grid[iy0]
        y1 = self.y_grid[iy0 + 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            f_log = (np.log(y) - np.log(y0)) / (np.log(y1) - np.log(y0))
        f_lin = (y - y0) / (y1 - y0)
        fy = np.clip(np.where(iy0 == 0, f_lin, f_log), 0.0, 1.0)
        return iy0, fy

    def beyond_x(self, x):
        """Whether any element of the MLX array ``x`` is beyond the x range
        (or not finite). Evaluates ``x``."""
        lo, hi = float(mx.min(x)), float(mx.max(x))
        return not (lo >= self.x_min and hi <= self.x_max)

    def outside(self, x, y):
        """True where ``x + iy`` is not covered by the table (NumPy or MLX)."""
        return (x < self.x_min) | (x > self.x_max) | (y > self.y_max)

    def _ensure_mlx(self):
        """Convert to MLX arrays if needed."""
        if HAS_MLX and self._w_real_mlx is None:
            self._w_real_mlx = mx.array(self.w_real)
            self._w_imag_mlx = mx.array(self.w_imag)
            self._x_grid_mlx = mx.array(self.x_grid.astype(np.float32))
            self._y_grid_mlx = mx.array(self.y_grid.astype(np.float32))

    def _ensure_deriv_mlx(self):
        """MLX copies of the derivative tables (dw_real, dw_imag, dzw_real)."""
        if self._deriv_mlx is None:
            self._deriv_mlx = (mx.array(self.dw_real), mx.array(self.dw_imag),
                               mx.array(self.dzw_real))
        return self._deriv_mlx

    def lookup_numpy(self, x, y):
        """
        Lookup w(x + iy) using bilinear interpolation (NumPy).

        Args:
            x: Real part (array)
            y: Imaginary part (scalar or array, must be same for all x in typical use)

        Returns:
            w: Complex Faddeeva function values. Points outside the table
            are computed with ``scipy.special.wofz``.
        """
        import scipy.special as sps

        x = np.asarray(x, dtype=np.float32)
        y = np.asarray(y, dtype=np.float32)

        out_of_range = self.outside(x, y) | np.zeros(x.shape, dtype=bool)
        x_clip = np.clip(x, self.x_min, self.x_max)

        # Find grid indices
        ix = (x_clip - self.x_min) / self.dx
        ix0 = np.clip(np.floor(ix).astype(int), 0, self.nx - 2)
        ix1 = ix0 + 1
        fx = ix - ix0

        iy0, fy = self.y_index(y)
        iy0 = np.broadcast_to(iy0, ix0.shape)
        iy1 = iy0 + 1
        fy = np.broadcast_to(fy, fx.shape)

        # Get corner values
        w00_r = self.w_real[iy0, ix0]
        w01_r = self.w_real[iy0, ix1]
        w10_r = self.w_real[iy1, ix0]
        w11_r = self.w_real[iy1, ix1]

        w00_i = self.w_imag[iy0, ix0]
        w01_i = self.w_imag[iy0, ix1]
        w10_i = self.w_imag[iy1, ix0]
        w11_i = self.w_imag[iy1, ix1]

        # Interpolate
        w_r = (1 - fx) * (1 - fy) * w00_r + fx * (1 - fy) * w01_r + \
              (1 - fx) * fy * w10_r + fx * fy * w11_r
        w_i = (1 - fx) * (1 - fy) * w00_i + fx * (1 - fy) * w01_i + \
              (1 - fx) * fy * w10_i + fx * fy * w11_i

        result = np.asarray(w_r + 1j * w_i)

        # Fix out-of-range with scipy
        if np.any(out_of_range):
            z_all = x + 1j * y
            result[out_of_range] = sps.wofz(z_all[out_of_range])

        return result

    def lookup_mlx_parts(self, x, y, imag=True, beyond_x=None):
        """Re w and Im w at ``x + iy`` for one scalar ``y`` (MLX).

        The shared lookup behind :meth:`lookup_mlx`,
        :meth:`lookup_mlx_batched` and the MLX spectra generator. Inside the
        table the value is interpolated; outside it (``|x|`` beyond the x
        range, or ``y`` beyond the last row) it comes from the asymptotic
        series, so nothing is held at the edge value.

        Args:
            x: Real part (MLX array, any shape)
            y: Imaginary part (scalar float, >= 0)
            imag: Also return the imaginary part.
            beyond_x: Whether any x lies beyond the x range, when the caller
                already knows; None finds out (one evaluation of ``x``).

        Returns:
            ``(w_r, w_i)``; ``w_i`` is None when ``imag`` is False.
        """
        self._ensure_mlx()
        y = float(y)
        if not y >= 0.0:
            raise ValueError(f"y = gamma/(sigma*sqrt(2)) must be >= 0, got {y}")

        if y > self.y_max:
            w_r, w_i = _asymptotic_w_mlx(x, y, derivative=False)[:2]
            return w_r, (w_i if imag else None)

        iy0, fy = self.y_index(y)
        iy0 = int(iy0)
        fy = float(fy)

        # Find x indices
        ix = (x - self.x_min) / self.dx
        ix0 = mx.floor(ix).astype(mx.int32)
        ix0 = mx.clip(ix0, 0, self.nx - 2)
        ix1 = ix0 + 1
        fx = ix - ix0.astype(mx.float32)
        fx = mx.clip(fx, 0.0, 1.0)

        one_minus_fx = 1.0 - fx
        one_minus_fy = 1.0 - fy

        def interpolate(tab):
            row0 = tab[iy0]  # (nx,)
            row1 = tab[iy0 + 1]
            return (one_minus_fx * one_minus_fy * mx.take(row0, ix0)
                    + fx * one_minus_fy * mx.take(row0, ix1)
                    + one_minus_fx * fy * mx.take(row1, ix0)
                    + fx * fy * mx.take(row1, ix1))

        w_r = interpolate(self._w_real_mlx)
        w_i = interpolate(self._w_imag_mlx) if imag else None

        # Beyond the x range: asymptotic series instead of the edge value.
        if beyond_x is None:
            beyond_x = self.beyond_x(x)
        if beyond_x:
            beyond = (x < self.x_min) | (x > self.x_max)
            a_r, a_i = _asymptotic_w_mlx(x, y, derivative=False, n_terms=4)[:2]
            w_r = mx.where(beyond, a_r, w_r)
            if imag:
                w_i = mx.where(beyond, a_i, w_i)

        return w_r, w_i

    def lookup_mlx(self, x, y):
        """
        Lookup w(x + iy) using bilinear interpolation (MLX).

        Optimized for GPU with batched operations.

        Args:
            x: Real part (MLX array, n_points)
            y: Imaginary part (scalar float)

        Returns:
            w: Complex Faddeeva function values (MLX array)
        """
        if not HAS_MLX:
            raise ImportError("MLX not available")

        # Ensure x is MLX array
        if not isinstance(x, mx.array):
            x = mx.array(x.astype(np.float32) if isinstance(x, np.ndarray) else np.array([x], dtype=np.float32))

        w_r, w_i = self.lookup_mlx_parts(x, y, imag=True)
        return w_r + 1j * w_i

    def lookup_mlx_batched(self, x, y):
        """
        Batched lookup for multiple y values (vectorized over energy and spectra).

        Handles 3D input: x.shape = (n_energy, n_comp, n_spectra), y.shape = (n_comp,)
        Each component has its own y value (from different sigma values).

        Args:
            x: Real part (MLX array, shape (n_energy, n_comp, n_spectra) or (n_energy, n_comp))
            y: Imaginary part (MLX array or numpy array, shape (n_comp,))

        Returns:
            w_real: Real part of Faddeeva function (same shape as x)
        """
        if not HAS_MLX:
            raise ImportError("MLX not available")

        # Ensure inputs are MLX arrays
        if not isinstance(x, mx.array):
            x = mx.array(np.asarray(x, dtype=np.float32))

        y = np.asarray(y, dtype=np.float32)

        # One lookup per component; the table work is vectorized over the
        # remaining axes (energy, and spectra when present).
        beyond_x = self.beyond_x(x)
        cols = [self.lookup_mlx_parts(x[:, j], float(y[j]), imag=False, beyond_x=beyond_x)[0]
                for j in range(len(y))]
        return mx.stack(cols, axis=1)


def _asymptotic_w_mlx(x, y, derivative=True, n_terms=len(_ASYMPTOTIC_COEFFS)):
    """w(z) and its derivatives at ``z = x + iy`` from the asymptotic series (MLX).

    With ``u = 1/z``, ``t = u²`` and ``a_k = (2k-1)!!/2^k``, for ``Im z >= 0``:

        w(z)       ~  (i/√π) u P(t),      P  = Σ_k a_k t^k
        dw/dz      ~ -(i/√π) t · 2 P1(t), P1 = Σ_k a_(k+1) t^k
        d(zw)/dz   ~ -(i/√π) u t G(t),    G  = 2 P2 - P1,  P2 = Σ_k a_(k+2) t^k

    One polynomial, P2, is evaluated; ``P1 = a_1 + t P2`` and ``P = 1 + t P1``.
    The derivatives are written this way because the leading terms of
    ``dw/dz = -2zw + 2i/√π`` and of ``d(zw)/dz = w + z dw/dz`` cancel — to a
    part in ``2|z|²`` and ``4|z|⁴`` — and here they are cancelled on paper
    (``2 a_(k+1) = (2k+1) a_k``) instead of in float32. ``d(zw)/dz`` is what
    the width derivative of a Voigt profile needs.

    Used outside the table, where ``|z| > 15``. For w alone four terms
    (``n_terms=4``) are enough there: the first omitted one is 3e-9 of the
    leading one. The derivatives need more — G loses its leading terms, and
    with four terms d(zw)/dz is off by 2e-4 at ``|z| = 15`` — so they are
    taken with all seven (4e-9, below float32 rounding). On the real axis the series gives Re w = 0
    where the true value is ``exp(-x²)``, below 1e-97 for ``|x| > 15``.

    ``x`` and ``y`` are MLX arrays or floats that broadcast. Elements with
    ``|z| < 1`` are evaluated at ``|z| = 1`` instead; callers do not use them.

    Returns ``(w_r, w_i, dw_r, dw_i, dzw_r)`` — real and imaginary parts of w
    and of dw/dz, and the real part of d(zw)/dz; the last three are None
    unless ``derivative``.
    """
    coeffs = _ASYMPTOTIC_COEFFS[:n_terms]
    r2 = mx.maximum(x * x + y * y, 1.0)
    u_r = x / r2            # u = 1/z
    u_i = -y / r2
    t_r = u_r * u_r - u_i * u_i   # t = u²
    t_i = 2.0 * u_r * u_i

    # P2 by Horner, then P1 = a_1 + t P2
    p2_r = coeffs[-1] + 0.0 * t_r
    p2_i = 0.0 * t_i
    for a_k in coeffs[-2:1:-1]:
        p2_r, p2_i = p2_r * t_r - p2_i * t_i + a_k, p2_r * t_i + p2_i * t_r
    p1_r = p2_r * t_r - p2_i * t_i + coeffs[1]
    p1_i = p2_r * t_i + p2_i * t_r
    p_r = p1_r * t_r - p1_i * t_i + 1.0
    p_i = p1_r * t_i + p1_i * t_r

    s_r = u_r * p_r - u_i * p_i   # u · P
    s_i = u_r * p_i + u_i * p_r
    w_r = -s_i * INV_SQRTPI       # (i/√π)(s_r + i s_i)
    w_i = s_r * INV_SQRTPI
    if not derivative:
        return w_r, w_i, None, None, None

    d_r = t_r * p1_r - t_i * p1_i   # t · P1
    d_i = t_r * p1_i + t_i * p1_r
    dw_r = 2.0 * d_i * INV_SQRTPI   # -(i/√π) · 2 (d_r + i d_i)
    dw_i = -2.0 * d_r * INV_SQRTPI

    g_r = 2.0 * p2_r - p1_r         # G
    g_i = 2.0 * p2_i - p1_i
    e_r = t_r * g_r - t_i * g_i     # t · G
    e_i = t_r * g_i + t_i * g_r
    dzw_r = (u_r * e_i + u_i * e_r) * INV_SQRTPI   # Re(-(i/√π) u t G)
    return w_r, w_i, dw_r, dw_i, dzw_r


# Global table instance (lazy initialization)
_faddeeva_table = None


def get_faddeeva_table():
    """Get or create the global Faddeeva lookup table."""
    global _faddeeva_table
    if _faddeeva_table is None:
        _faddeeva_table = FaddeevaTable()
    return _faddeeva_table


# ============================================================
# Voigt Profile Functions
# ============================================================

def voigt_profile_numpy(energy, center, sigma, gamma):
    """
    Compute Voigt profile using NumPy with table lookup.

    Args:
        energy: Energy axis (n_energy,)
        center: Peak center
        sigma: Gaussian width
        gamma: Lorentzian width

    Returns:
        V: Voigt profile
    """
    table = get_faddeeva_table()

    x = (energy - center) / (sigma * SQRT2)
    y = gamma / (sigma * SQRT2)

    w = table.lookup_numpy(x, y)
    V = np.real(w) / (sigma * SQRT2PI)

    return V


def voigt_profile_mlx(energy, center, sigma, gamma):
    """
    Compute Voigt profile using MLX with table lookup.

    Args:
        energy: Energy axis (MLX array or NumPy)
        center: Peak center (scalar)
        sigma: Gaussian width (scalar)
        gamma: Lorentzian width (scalar)

    Returns:
        V: Voigt profile (MLX array)
    """
    if not HAS_MLX:
        raise ImportError("MLX not available")

    table = get_faddeeva_table()

    if not isinstance(energy, mx.array):
        energy = mx.array(energy.astype(np.float32))

    center = float(center)
    sigma = float(sigma)
    gamma = float(gamma)

    x = (energy - center) / (sigma * SQRT2)
    y = gamma / (sigma * SQRT2)

    w = table.lookup_mlx(x, y)
    V = mx.real(w) / (sigma * SQRT2PI)

    return V


def voigt_basis_mlx(energy, centers, sigmas, gamma):
    """
    Compute Voigt basis matrix for multiple peaks using MLX.

    Args:
        energy: Energy axis (n_energy,)
        centers: Peak centers (n_comp,)
        sigmas: Gaussian widths (n_comp,)
        gamma: Lorentzian width (scalar, shared)

    Returns:
        Phi: Basis matrix (n_energy, n_comp)
    """
    if not HAS_MLX:
        raise ImportError("MLX not available")

    if not isinstance(energy, mx.array):
        energy = mx.array(energy.astype(np.float32))

    n_comp = len(centers)
    cols = []

    for j in range(n_comp):
        V_j = voigt_profile_mlx(energy, centers[j], sigmas[j], gamma)
        cols.append(V_j)

    Phi = mx.stack(cols, axis=1)
    return Phi


def voigt_with_jacobian_mlx(energy, center, sigma, gamma):
    """
    Compute Voigt profile and analytical Jacobians using MLX.

    One peak with scalar parameters; a thin wrapper over
    :func:`voigt_exact_jacobian_perspectrum_mlx`, which holds the formulas
    and the accuracy statement. (Until the table was extended this function
    took central differences with a fixed 0.001 eV step on a table that
    covered ``0.707 <= sigma/gamma <= 70.7`` only.)

    Args:
        energy: Energy axis (MLX array)
        center: Peak center (scalar)
        sigma: Gaussian width (scalar, > 0)
        gamma: Lorentzian width (scalar, >= 0)

    Returns:
        V: Voigt profile (n_energy,)
        dV_dc: Derivative w.r.t. center (n_energy,)
        dV_dsigma: Derivative w.r.t. sigma (n_energy,)
        dV_dgamma: Derivative w.r.t. gamma (n_energy,)
    """
    if not HAS_MLX:
        raise ImportError("MLX not available")

    V, dV_dc, dV_dsigma, dV_dgamma = voigt_exact_jacobian_perspectrum_mlx(
        energy,
        np.array([float(center)], dtype=np.float32),
        np.array([float(sigma)], dtype=np.float32),
        float(gamma),
    )
    return V[0], dV_dc[0], dV_dsigma[0], dV_dgamma[0]


def voigt_basis_batch_mlx_vectorized(energy, centers, sigmas, gamma):
    """
    Compute Voigt basis for batch of spectra with per-spectrum centers.

    Fully vectorized - no component loops (optimized for GPU).

    Args:
        energy: Energy axis (n_energy,) - MLX or numpy array
        centers: Peak centers (n_comp, n_spectra) - per-spectrum centers
        sigmas: Gaussian widths (n_comp,) - shared across spectra
        gamma: Lorentzian width (scalar)

    Returns:
        Phi: Basis matrix (n_energy, n_comp, n_spectra)
    """
    if not HAS_MLX:
        raise ImportError("MLX not available")

    table = get_faddeeva_table()
    table._ensure_mlx()

    if not isinstance(energy, mx.array):
        energy = mx.array(np.asarray(energy, dtype=np.float32))

    centers = np.asarray(centers, dtype=np.float32)
    sigmas = np.asarray(sigmas, dtype=np.float32)

    n_comp, n_spectra = centers.shape
    n_energy = energy.shape[0]

    # Compute x and y values
    # x[e, j, k] = (energy[e] - centers[j, k]) / (sigmas[j] * sqrt(2))
    # y[j] = gamma / (sigmas[j] * sqrt(2))

    energy_np = np.array(energy)
    E = energy_np[:, np.newaxis, np.newaxis]  # (n_energy, 1, 1)
    C = centers[np.newaxis, :, :]  # (1, n_comp, n_spectra)
    S = sigmas[np.newaxis, :, np.newaxis]  # (1, n_comp, 1)

    x = (E - C) / (S * SQRT2)  # (n_energy, n_comp, n_spectra)
    y = gamma / (sigmas * SQRT2)  # (n_comp,)

    # Convert x to MLX
    x_mx = mx.array(x.astype(np.float32))

    # Batched Faddeeva lookup
    w_real = table.lookup_mlx_batched(x_mx, y)

    # Voigt profile: V = Re(w) / (sigma * sqrt(2*pi))
    # sigma is per-component, broadcast: (1, n_comp, 1)
    S_mx = mx.array(S.astype(np.float32))
    Phi = w_real / (S_mx * SQRT2PI)

    return Phi


def voigt_basis_with_gradient_mlx(energy, centers, sigmas, gamma, eps=0.01):
    """
    Compute Voigt basis AND center gradients in one pass (for Gauss-Newton).

    Computes Phi, Phi+, Phi- for each component simultaneously,
    avoiding redundant Faddeeva lookups.

    Args:
        energy: Energy axis (n_energy,) - MLX or numpy array
        centers: Peak centers (n_comp, n_spectra)
        sigmas: Gaussian widths (n_comp,) - shared
        gamma: Lorentzian width (scalar)
        eps: Finite difference step (default 0.01 eV)

    Returns:
        Phi: Basis matrix (n_energy, n_comp, n_spectra)
        dPhi_dc: Center gradient (n_energy, n_comp, n_spectra)
    """
    if not HAS_MLX:
        raise ImportError("MLX not available")

    table = get_faddeeva_table()
    table._ensure_mlx()

    if not isinstance(energy, mx.array):
        energy = mx.array(np.asarray(energy, dtype=np.float32))

    centers = np.asarray(centers, dtype=np.float32)
    sigmas = np.asarray(sigmas, dtype=np.float32)

    n_comp, n_spectra = centers.shape
    n_energy = energy.shape[0]

    energy_np = np.array(energy)
    E = energy_np[:, np.newaxis, np.newaxis]  # (n_energy, 1, 1)
    S = sigmas[np.newaxis, :, np.newaxis]  # (1, n_comp, 1)

    # Compute y values (same for all shifts)
    y = gamma / (sigmas * SQRT2)  # (n_comp,)

    # Compute x for center, center+eps, center-eps
    # Shape: (n_energy, n_comp, n_spectra)
    C0 = centers[np.newaxis, :, :]
    C_plus = (centers + eps)[np.newaxis, :, :]
    C_minus = (centers - eps)[np.newaxis, :, :]

    x0 = (E - C0) / (S * SQRT2)
    x_plus = (E - C_plus) / (S * SQRT2)
    x_minus = (E - C_minus) / (S * SQRT2)

    # Stack for batched lookup: (n_energy, n_comp, 3 * n_spectra)
    # This allows computing all three variants in one lookup call
    x_combined = np.concatenate([x0, x_plus, x_minus], axis=2)
    x_combined_mx = mx.array(x_combined.astype(np.float32))

    # Batched Faddeeva lookup
    w_real_combined = table.lookup_mlx_batched(x_combined_mx, y)

    # Split results
    w0 = w_real_combined[:, :, :n_spectra]
    w_plus = w_real_combined[:, :, n_spectra:2*n_spectra]
    w_minus = w_real_combined[:, :, 2*n_spectra:]

    # Voigt profiles
    S_mx = mx.array(S.astype(np.float32))
    Phi = w0 / (S_mx * SQRT2PI)
    Phi_plus = w_plus / (S_mx * SQRT2PI)
    Phi_minus = w_minus / (S_mx * SQRT2PI)

    # Gradient via central difference
    dPhi_dc = (Phi_plus - Phi_minus) / (2 * eps)

    return Phi, dPhi_dc


def voigt_basis_and_jacobians_mlx(energy, centers, sigmas, gamma):
    """
    Compute Voigt basis and Jacobians for all components.

    Args:
        energy: Energy axis (n_energy,)
        centers: Peak centers (n_comp,)
        sigmas: Gaussian widths (n_comp,)
        gamma: Lorentzian width (scalar)

    Returns:
        Phi: Basis matrix (n_energy, n_comp)
        J_c: Center Jacobians (n_energy, n_comp)
        J_s: Sigma Jacobians (n_energy, n_comp)
        J_g: Gamma Jacobians (n_energy, n_comp)
    """
    if not HAS_MLX:
        raise ImportError("MLX not available")

    if not isinstance(energy, mx.array):
        energy = mx.array(energy.astype(np.float32))

    n_comp = len(centers)

    Phi_cols = []
    Jc_cols = []
    Js_cols = []
    Jg_cols = []

    for j in range(n_comp):
        V, dV_dc, dV_ds, dV_dg = voigt_with_jacobian_mlx(
            energy, centers[j], sigmas[j], gamma
        )
        Phi_cols.append(V)
        Jc_cols.append(dV_dc)
        Js_cols.append(dV_ds)
        Jg_cols.append(dV_dg)

    Phi = mx.stack(Phi_cols, axis=1)
    J_c = mx.stack(Jc_cols, axis=1)
    J_s = mx.stack(Js_cols, axis=1)
    J_g = mx.stack(Jg_cols, axis=1)

    return Phi, J_c, J_s, J_g


def voigt_exact_jacobian_perspectrum_mlx(energy, centers_b, sigmas_b, gamma):
    """Exact Voigt + analytic Jacobians for a single peak with per-spectrum params.

    Fully vectorized over (batch, energy). Unlike
    :func:`voigt_basis_and_jacobians_mlx` (which takes scalar center/sigma and
    loops over components), this evaluates one component at the *per-spectrum*
    absolute parameters ``(centers_b[s], sigmas_b[s])`` — exactly what an
    exact-Jacobian Gauss-Newton step needs after the centre/width have moved
    off the dictionary grid.

    With ``z = ((E - c) + iγ) / (σ √2)``:

        V       = Re(w) / (σ √(2π))
        ∂V/∂c   = -Re(dw/dz) / (σ √2) · 1/(σ √(2π))
        ∂V/∂σ   = -Re(d(zw)/dz) / σ · 1/(σ √(2π))
        ∂V/∂γ   = -Im(dw/dz) / (σ √2) · 1/(σ √(2π))

    ``Re w``, ``dw/dz`` and ``Re d(zw)/dz`` are each interpolated from their
    own table (built in float64), and outside the tables — ``|E - c| > 21 σ``
    or ``γ > 23 σ`` — each comes from its own asymptotic series. They are not
    derived from ``w`` at run time: ``dw/dz = -2zw + 2i/√π`` and
    ``d(zw)/dz = w + z dw/dz`` cancel their leading terms, which float32
    cannot afford away from the peak.

    Validity and accuracy. ``σ > 0`` and ``γ >= 0``. Per spectrum: a
    negative γ is evaluated at γ = 0, and a σ that is not positive and
    finite, or a γ that is not finite, gives NaN for that spectrum only.
    Against ``scipy.special.wofz`` over ``0.02 <= σ <= 2`` eV,
    ``0 <= γ <= 3`` eV and a ±40 eV window, each output is within 4e-4 of
    its own largest value — the bilinear interpolation at ``dx = 0.02`` sets
    this — and outside the tables within 2e-5 of the local size of the
    quantity. Everything is float32: ``E - c`` is formed in float32, so at
    an absolute energy of 1000 eV the centre is resolved to about 6e-5 eV.

    Args:
        energy: Energy axis (n_energy,) — MLX or numpy.
        centers_b: Per-spectrum centres (batch,) — MLX or numpy.
        sigmas_b: Per-spectrum Gaussian widths (batch,) — MLX or numpy.
        gamma: Lorentzian width (scalar, shared).

    Returns:
        Phi, Jc, Js, Jg — each (batch, n_energy) MLX float32:
        Phi = V, Jc = ∂V/∂center, Js = ∂V/∂sigma, Jg = ∂V/∂gamma.
    """
    if not HAS_MLX:
        raise ImportError("MLX not available")

    table = get_faddeeva_table()
    table._ensure_mlx()

    if not isinstance(energy, mx.array):
        energy = mx.array(np.asarray(energy, dtype=np.float32))
    if not isinstance(centers_b, mx.array):
        centers_b = mx.array(np.asarray(centers_b, dtype=np.float32))
    if not isinstance(sigmas_b, mx.array):
        sigmas_b = mx.array(np.asarray(sigmas_b, dtype=np.float32))

    # gamma may be a scalar (shared Lorentzian width) or a per-spectrum
    # (batch,) array/MLX (used by the δγ-refinement Newton path). In the
    # per-spectrum case it must broadcast against sigmas_b along the batch axis.
    if isinstance(gamma, mx.array):
        gamma_arr = gamma
    elif np.isscalar(gamma) or (hasattr(gamma, "ndim") and np.ndim(gamma) == 0):
        gamma_arr = float(gamma)
    else:
        gamma_arr = mx.array(np.asarray(gamma, dtype=np.float32))
    nx = table.nx
    dx = float(table.dx)
    x_min = float(table.x_min)
    wr_tab = table._w_real_mlx          # (ny, nx)
    dwr_tab, dwi_tab, dzw_tab = table._ensure_deriv_mlx()

    s = sigmas_b[:, None]               # (batch, 1)
    c = centers_b[:, None]
    xval = (energy[None, :] - c) / (s * SQRT2)   # (batch, n_E)
    yval = gamma_arr / (sigmas_b * SQRT2)         # (batch,) — scalar γ broadcasts

    # x bilinear indices/weights (per element)
    ix = (xval - x_min) / dx
    ix0 = mx.clip(mx.floor(ix).astype(mx.int32), 0, nx - 2)
    fx = mx.clip(ix - ix0.astype(mx.float32), 0.0, 1.0)

    # y bilinear indices/weights (per spectrum) computed on CPU
    # A batch is not refused for one spectrum: a spectrum whose σ is not a
    # positive finite number, or whose γ is not finite, comes back as NaN,
    # and a negative γ is evaluated at γ = 0 (a fit that lets γ move can step
    # just below zero).
    yv = np.asarray(yval).astype(np.float64)
    sig_np = np.asarray(sigmas_b).astype(np.float64)
    invalid = ~np.isfinite(yv) | ~np.isfinite(sig_np) | ~(sig_np > 0.0)
    yv = np.where(invalid, 0.0, np.maximum(yv, 0.0))
    yval = mx.array(yv.astype(np.float32))
    iy, fy = table.y_index(yv)
    row0 = mx.array((iy * nx).astype(np.int32))[:, None]   # offset of row iy0
    fy_mx = mx.array(fy.astype(np.float32))[:, None]   # (batch, 1)

    omfx = 1.0 - fx
    w00 = omfx * (1.0 - fy_mx)
    w01 = fx * (1.0 - fy_mx)
    w10 = omfx * fy_mx
    w11 = fx * fy_mx

    # Positions of the four corners in the flattened (ny * nx) tables
    i00 = row0 + ix0
    i01 = i00 + 1
    i10 = i00 + nx
    i11 = i10 + 1

    def interpolate(tab):
        flat = mx.reshape(tab, (-1,))
        return (w00 * mx.take(flat, i00) + w01 * mx.take(flat, i01)
                + w10 * mx.take(flat, i10) + w11 * mx.take(flat, i11))

    wr = interpolate(wr_tab)
    re_dwdz = interpolate(dwr_tab)      # Re dw/dz
    im_dwdz = interpolate(dwi_tab)      # Im dw/dz
    re_dzw = interpolate(dzw_tab)       # Re d(zw)/dz

    # Outside the table (|z| > 15) there is nothing to interpolate: w and its
    # derivatives come from the asymptotic series. Whether any point is out
    # there is decided on the CPU from the ends of the energy axis.
    yb = yval[:, None]
    e_np = np.asarray(energy)
    x_np = np.asarray(xval[:, [int(e_np.argmin()), int(e_np.argmax())]])
    if (x_np.min() < table.x_min or x_np.max() > table.x_max
            or yv.max() > table.y_max):
        outside = table.outside(xval, yb)
        a_r, _, ad_r, ad_i, a_dzw = _asymptotic_w_mlx(xval, yb)
        wr = mx.where(outside, a_r, wr)
        re_dwdz = mx.where(outside, ad_r, re_dwdz)
        im_dwdz = mx.where(outside, ad_i, im_dwdz)
        re_dzw = mx.where(outside, a_dzw, re_dzw)

    inv = 1.0 / (s * SQRT2PI)
    if invalid.any():
        inv = mx.where(mx.array(invalid)[:, None], float("nan"), inv)
    Phi = wr * inv

    # ∂V/∂c = Re(dw/dz · dz/dc) / (σ√2π), dz/dc = -1/(σ√2)
    Jc = re_dwdz * (-1.0 / (s * SQRT2)) * inv

    # ∂V/∂σ = Re(dw/dz · dz/dσ)/(σ√2π) - V/σ, dz/dσ = -z/σ = -(xval + i yb)/σ
    #       = -Re(d(zw)/dz) / σ · 1/(σ√2π)
    Js = -re_dzw * inv / s

    # ∂V/∂γ = Re(dw/dz · dz/dγ)/(σ√2π), dz/dγ = i/(σ√2)
    #       = Re((re_dwdz + i·im_dwdz) · i/(σ√2)) · inv = -im_dwdz/(σ√2) · inv
    Jg = (-im_dwdz / (s * SQRT2)) * inv

    return Phi, Jc, Js, Jg


# ============================================================
# Validation
# ============================================================

def validate_against_scipy():
    """Validate table-based implementation against scipy.special.wofz."""
    import time

    import scipy.special as sps

    print("=" * 60)
    print("Validating Faddeeva Table Lookup")
    print("=" * 60)

    # Initialize table
    t0 = time.perf_counter()
    table = get_faddeeva_table()
    print(f"\nTable initialization: {time.perf_counter() - t0:.3f}s")
    print(f"Table size: {table.nx} x {table.ny} = {table.nx * table.ny} points")
    print(f"Memory: {table.w_real.nbytes * 2 / 1e6:.1f} MB")

    # Test Voigt profile
    print("\nVoigt Profile Accuracy:")
    print("-" * 50)

    energy = np.linspace(95, 110, 151).astype(np.float32)

    test_cases = [
        (100.0, 0.8, 0.25),   # Typical
        (100.0, 0.5, 0.1),    # Small gamma
        (100.0, 1.2, 0.4),    # Large sigma
        (100.0, 0.6, 0.5),    # Large gamma
    ]

    for center, sigma, gamma in test_cases:
        # SciPy reference
        z = ((energy - center) + 1j * gamma) / (sigma * SQRT2)
        V_scipy = np.real(sps.wofz(z)) / (sigma * SQRT2PI)

        # Table lookup
        V_table = voigt_profile_numpy(energy, center, sigma, gamma)

        max_err = np.max(np.abs(V_table - V_scipy) / (np.abs(V_scipy) + 1e-10))
        mean_err = np.mean(np.abs(V_table - V_scipy) / (np.abs(V_scipy) + 1e-10))

        print(f"σ={sigma}, γ={gamma}: max_err={max_err:.2e}, mean_err={mean_err:.2e}")

    # Test MLX
    if HAS_MLX:
        print("\nMLX Voigt Profile:")
        print("-" * 50)

        energy_mlx = mx.array(energy)

        for center, sigma, gamma in test_cases:
            z = ((energy - center) + 1j * gamma) / (sigma * SQRT2)
            V_scipy = np.real(sps.wofz(z)) / (sigma * SQRT2PI)

            V_mlx = voigt_profile_mlx(energy_mlx, center, sigma, gamma)
            mx.eval(V_mlx)
            V_mlx_np = np.array(V_mlx)

            max_err = np.max(np.abs(V_mlx_np - V_scipy) / (np.abs(V_scipy) + 1e-10))
            print(f"σ={sigma}, γ={gamma}: max_err={max_err:.2e}")

        # Test Jacobians
        print("\nMLX Jacobian Validation:")
        print("-" * 50)

        center, sigma, gamma = 100.0, 0.8, 0.25
        V, dV_dc, dV_dsigma, dV_dgamma = voigt_with_jacobian_mlx(
            energy_mlx, center, sigma, gamma
        )
        mx.eval(V, dV_dc, dV_dsigma, dV_dgamma)

        # Numerical reference
        eps = 1e-5
        z = ((energy - center) + 1j * gamma) / (sigma * SQRT2)
        V_scipy = np.real(sps.wofz(z)) / (sigma * SQRT2PI)

        z_c_plus = ((energy - center - eps) + 1j * gamma) / (sigma * SQRT2)
        z_c_minus = ((energy - center + eps) + 1j * gamma) / (sigma * SQRT2)
        dV_dc_ref = (np.real(sps.wofz(z_c_plus)) - np.real(sps.wofz(z_c_minus))) / (2 * eps * sigma * SQRT2PI)

        dV_dc_np = np.array(dV_dc)
        err_c = np.max(np.abs(dV_dc_np - dV_dc_ref) / (np.abs(dV_dc_ref) + 1e-10))
        print(f"dV/dc: max_rel_err = {err_c:.2e}")

        # Performance benchmark
        print("\nPerformance Benchmark:")
        print("-" * 50)

        n_spectra = 10000
        energy_batch = mx.array(np.tile(energy[:, np.newaxis], (1, n_spectra)).astype(np.float32))

        # Warm up
        for _ in range(3):
            V = voigt_profile_mlx(energy_mlx, center, sigma, gamma)
            mx.eval(V)

        # Benchmark single spectrum
        n_iter = 100
        t0 = time.perf_counter()
        for _ in range(n_iter):
            V = voigt_profile_mlx(energy_mlx, center, sigma, gamma)
            mx.eval(V)
        elapsed = time.perf_counter() - t0

        print(f"Single spectrum: {elapsed/n_iter*1e6:.1f} μs/spectrum")
        print(f"Throughput: {n_iter/elapsed:.0f} spectra/s")

    else:
        print("\nMLX not available")

    print("\n✓ Validation complete")


if __name__ == "__main__":
    validate_against_scipy()
