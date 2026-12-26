"""The MLX Faddeeva lookups against ``scipy.special.wofz``, inside the table
and outside it.

The table covers ``|x| <= 15`` and ``0 <= y <= ~16`` with
``x = (E - c)/(σ√2)`` and ``y = γ/(σ√2)``. Outside it the MLX code used to
return the value at the edge; it now switches to the asymptotic series. The
grid of the table needs no MLX and is tested everywhere; the lookups run only
where MLX can execute.
"""

import numpy as np
import pytest
from scipy.special import wofz

from toyomacro.voigtfit import faddeeva_mlx as F

needs_mlx = pytest.mark.skipif(not F.HAS_MLX, reason="MLX unavailable")

SQRT2 = np.sqrt(2.0)
SQRT2PI = np.sqrt(2.0 * np.pi)

# (sigma, gamma) in eV. y = gamma/(sigma*sqrt(2)) runs from 0 to 106: below
# the first positive row, inside the original rows [0.01, 1], in the rows
# added above them, and beyond the table.
SHAPES = [
    (0.8, 0.0), (0.8, 1e-4), (0.8, 0.05), (0.3, 0.1), (0.3, 0.3),
    (0.2, 0.4), (0.1, 0.3), (0.1, 0.5), (0.05, 1.0), (0.02, 0.3), (0.02, 3.0),
]


def reference(energy, center, sigma, gamma):
    """V and its three derivatives from wofz, float64."""
    z = ((energy - center) + 1j * gamma) / (sigma * SQRT2)
    w = wofz(z)
    dw = -2.0 * z * w + 2j / np.sqrt(np.pi)
    inv = 1.0 / (sigma * SQRT2PI)
    v = w.real * inv
    jc = (dw * (-1.0 / (sigma * SQRT2))).real * inv
    js = (dw * (-z / sigma)).real * inv - v / sigma
    jg = (dw * (1j / (sigma * SQRT2))).real * inv
    return v, jc, js, jg


def reference_series(energy, center, sigma, gamma):
    """The same four far from the peak, where the float64 identity above has
    itself cancelled: leading terms of the expansion in 1/z."""
    z = ((energy - center) + 1j * gamma) / (sigma * SQRT2)
    coeffs = [1.0, 0.5, 0.75, 1.875, 6.5625, 29.53125]
    w = 1j / np.sqrt(np.pi) * sum(a * z ** -(2 * k + 1) for k, a in enumerate(coeffs))
    dw = -1j / np.sqrt(np.pi) * sum(
        (2 * k + 1) * a * z ** -(2 * k + 2) for k, a in enumerate(coeffs))
    dzw = -1j / np.sqrt(np.pi) * sum(
        2 * k * a * z ** -(2 * k + 1) for k, a in enumerate(coeffs))
    inv = 1.0 / (sigma * SQRT2PI)
    values = (w.real * inv, (dw * (-1.0 / (sigma * SQRT2))).real * inv,
              -dzw.real * inv / sigma, (dw * (1j / (sigma * SQRT2))).real * inv)
    # The size of the complex quantity each one is the real part of: a real
    # part goes through zero (dV/dsigma changes sign in a Lorentzian tail),
    # so the error is measured against this instead.
    scales = (np.abs(w) * inv, np.abs(dw) * inv / (sigma * SQRT2),
              np.abs(dzw) * inv / sigma, np.abs(dw) * inv / (sigma * SQRT2))
    return values, scales


class TestTableGrid:
    """No MLX needed."""

    def test_the_original_rows_are_kept(self):
        table = F.get_faddeeva_table()
        core = np.geomspace(0.01, 1.0, 100)
        positions = np.searchsorted(table.y_grid, core * (1 - 1e-12))
        np.testing.assert_allclose(table.y_grid[positions], core, rtol=1e-12)

    def test_the_rows_start_at_zero_and_reach_past_the_x_range(self):
        table = F.get_faddeeva_table()
        assert table.y_grid[0] == 0.0
        assert table.y_min == 0.0
        assert np.all(np.diff(table.y_grid) > 0)
        # every point outside the table then has |z| > 15, where the series holds
        assert table.y_max >= max(abs(table.x_min), abs(table.x_max))

    def test_y_extent_must_reach_the_x_range(self):
        with pytest.raises(ValueError, match="y_extent"):
            F.FaddeevaTable(x_points=31, y_points=5, y_extent=(1e-3, 10.0))

    def test_y_index_is_linear_in_the_first_interval_and_log_above(self):
        table = F.get_faddeeva_table()
        y1, y2, y3 = table.y_grid[1:4]
        iy, fy = table.y_index(np.array([0.0, 0.25 * y1, y1, np.sqrt(y2 * y3), 1e9]))
        assert list(iy[:4]) == [0, 0, 1, 2]
        np.testing.assert_allclose(fy[:4], [0.0, 0.25, 0.0, 0.5], atol=1e-9)
        assert iy[4] == table.ny - 2 and fy[4] == 1.0

    @pytest.mark.parametrize("y", [0.0, 5e-4, 0.3, 4.0, 40.0])
    def test_lookup_numpy(self, y):
        """Interpolated inside the table, wofz outside it."""
        table = F.get_faddeeva_table()
        x = np.linspace(-40, 40, 4001)
        w = table.lookup_numpy(x, y)
        ref = wofz(x + 1j * y)
        assert np.abs(w - ref).max() < 2e-4


@needs_mlx
class TestLookup:
    """Re w and Im w themselves."""

    @pytest.mark.parametrize("y", [0.0, 1e-5, 5e-4, 1e-3, 0.01, 0.1, 0.5, 1.0,
                                   1.5, 5.0, 15.9, 16.5, 40.0, 300.0])
    def test_real_and_imaginary_parts(self, y):
        import mlx.core as mx

        table = F.get_faddeeva_table()
        x = np.linspace(-60, 60, 24001).astype(np.float32)
        w_r, w_i = table.lookup_mlx_parts(mx.array(x), y)
        ref = wofz(x.astype(np.float64) + 1j * y)
        # The bound is the bilinear interpolation error at dx = 0.02.
        assert np.abs(np.array(w_r) - ref.real).max() < 1.5e-4
        assert np.abs(np.array(w_i) - ref.imag).max() < 1.5e-4

    @pytest.mark.parametrize("y", [1e-3, 0.1, 1.0, 5.0, 40.0])
    def test_outside_the_table_the_error_is_relative(self, y):
        """Beyond |x| = 15 the edge value used to be returned; at x = 60 that
        was 16 times too large."""
        import mlx.core as mx

        table = F.get_faddeeva_table()
        x = np.concatenate([np.linspace(-60, -15.01, 500),
                            np.linspace(15.01, 60, 500)]).astype(np.float32)
        w_r, w_i = table.lookup_mlx_parts(mx.array(x), y)
        ref = wofz(x.astype(np.float64) + 1j * y)
        np.testing.assert_allclose(np.array(w_r), ref.real, rtol=2e-6)
        np.testing.assert_allclose(np.array(w_i), ref.imag, rtol=2e-6)

    def test_lookup_mlx_imaginary_part(self):
        """One corner of the imaginary part used to be read from the real
        table: the error reached 0.56 at y = 0.1."""
        import mlx.core as mx

        table = F.get_faddeeva_table()
        x = np.linspace(-5, 5, 100001).astype(np.float32)
        for y in (0.1, 0.5, 0.9):
            w = table.lookup_mlx(mx.array(x), y)
            ref = wofz(x.astype(np.float64) + 1j * y)
            assert np.abs(np.array(mx.imag(w)) - ref.imag).max() < 1.5e-4
            assert np.abs(np.array(mx.real(w)) - ref.real).max() < 1.5e-4

    def test_the_series_is_skipped_when_no_point_needs_it(self):
        import mlx.core as mx

        table = F.get_faddeeva_table()
        assert not table.beyond_x(mx.array([-15.0, 0.0, 15.0]))
        assert table.beyond_x(mx.array([0.0, 15.01]))
        assert table.beyond_x(mx.array([0.0, float("nan")]))
        x = mx.array(np.linspace(-20, 20, 401).astype(np.float32))
        told, _ = table.lookup_mlx_parts(x, 0.2, beyond_x=True)
        found, _ = table.lookup_mlx_parts(x, 0.2)
        assert np.array_equal(np.array(told), np.array(found))

    def test_negative_y_is_refused(self):
        import mlx.core as mx

        with pytest.raises(ValueError, match=">= 0"):
            F.get_faddeeva_table().lookup_mlx_parts(mx.array([0.0]), -0.1)


@needs_mlx
class TestAsymptoticSeries:
    """The series against wofz, in float64-safe quantities."""

    def test_four_terms_give_w_beyond_the_table(self):
        import mlx.core as mx

        z = 15.0 * np.exp(1j * np.linspace(0.0, np.pi, 181))
        x = mx.array(z.real.astype(np.float32))
        y = mx.array(np.abs(z.imag).astype(np.float32))
        w_r, w_i = (np.array(a) for a in F._asymptotic_w_mlx(
            x, y, derivative=False, n_terms=4)[:2])
        w = wofz(np.array(x).astype(np.float64) + 1j * np.array(y).astype(np.float64))
        assert np.abs(w_r - w.real).max() < 2e-6 * np.abs(w).max()
        assert np.abs(w_i - w.imag).max() < 2e-6 * np.abs(w).max()

    @pytest.mark.parametrize("n_terms, radius, rtol", [(7, 6.0, 2e-6), (7, 15.0, 2e-6)])
    def test_w_and_dw(self, n_terms, radius, rtol):
        import mlx.core as mx

        angles = np.linspace(0.0, np.pi, 181)
        for r in (radius, 2 * radius, 10 * radius):
            z = r * np.exp(1j * angles)
            x = mx.array(z.real.astype(np.float32))
            y = mx.array(np.abs(z.imag).astype(np.float32))
            w_r, w_i, dw_r, dw_i, dzw_r = (
                np.array(a) for a in F._asymptotic_w_mlx(x, y, n_terms=n_terms))
            zz = np.array(x).astype(np.float64) + 1j * np.array(y).astype(np.float64)
            w = wofz(zz)
            scale = np.abs(w)
            assert np.abs(w_r - w.real).max() < rtol * scale.max()
            assert np.abs(w_i - w.imag).max() < rtol * scale.max()
            # derivatives: the series written out in float64
            k = np.arange(6)
            a = np.array([1.0, 0.5, 0.75, 1.875, 6.5625, 29.53125])
            dw = -1j / np.sqrt(np.pi) * ((2 * k + 1) * a * zz[:, None] ** -(2 * k + 2)).sum(1)
            dzw = -1j / np.sqrt(np.pi) * (2 * k * a * zz[:, None] ** -(2.0 * k + 1)).sum(1)
            assert np.abs(dw_r - dw.real).max() < 5e-6 * np.abs(dw).max()
            assert np.abs(dw_i - dw.imag).max() < 5e-6 * np.abs(dw).max()
            assert np.abs(dzw_r - dzw.real).max() < 5e-6 * np.abs(dzw).max()


@needs_mlx
class TestProfileAndJacobians:
    """`voigt_exact_jacobian_perspectrum_mlx` over a window of ±40 eV, so that
    every shape leaves the x range of the table."""

    ENERGY = np.linspace(-40.0, 40.0, 8001)

    @pytest.mark.parametrize("sigma, gamma", SHAPES)
    def test_against_wofz(self, sigma, gamma):
        out = [np.array(a)[0] for a in F.voigt_exact_jacobian_perspectrum_mlx(
            self.ENERGY, np.array([0.0]), np.array([sigma]), gamma)]
        ref = reference(self.ENERGY, 0.0, sigma, gamma)
        # Each quantity against its own largest value. The profile and the
        # derivatives are interpolated from tables with dx = 0.02; the worst
        # case of this list is about 3e-4.
        for name, got, want in zip(("V", "dV/dc", "dV/dsigma", "dV/dgamma"), out, ref):
            if np.abs(want).max() == 0.0:
                assert np.abs(got).max() == 0.0, name
                continue
            err = np.abs(got - want).max() / np.abs(want).max()
            assert err < 2e-3, (name, err)

    @pytest.mark.parametrize("sigma, gamma", [s for s in SHAPES if s[1] > 0])
    def test_the_tail_is_right_in_relative_terms(self, sigma, gamma):
        """Outside the table (|E - c| > 21.3 sigma) the old code returned
        dV/dsigma four orders of magnitude too large. The reference is the
        expansion in 1/z, because wofz-plus-identity cancels there even in
        float64. (For gamma = 0 the profile is below 1e-97 out there.)"""
        energy = self.ENERGY[np.abs(self.ENERGY) > 21.3 * sigma]
        out = [np.array(a)[0] for a in F.voigt_exact_jacobian_perspectrum_mlx(
            energy, np.array([0.0]), np.array([sigma]), gamma)]
        ref, scales = reference_series(energy, 0.0, sigma, gamma)
        names = ("V", "dV/dc", "dV/dsigma", "dV/dgamma")
        for name, got, want, scale in zip(names, out, ref, scales):
            assert (np.abs(got - want) / scale).max() < 2e-5, name

    def test_the_cases_of_the_report(self):
        """sigma = gamma = 0.3 eV, 8 and 10 eV from the centre: dV/dsigma was
        0.25 and 1.2 where the value is 4.2e-5 and 1.7e-5."""
        for offset, js_true, jg_true in ((8.0, 4.24e-5, 4.97e-3), (10.0, 1.73e-5, 3.18e-3)):
            _, _, js, jg = (float(np.array(a)[0, 0]) for a in
                            F.voigt_exact_jacobian_perspectrum_mlx(
                                np.array([100.0 + offset]), np.array([100.0]),
                                np.array([0.3]), 0.3))
            assert js == pytest.approx(js_true, rel=5e-3)
            assert jg == pytest.approx(jg_true, rel=5e-3)

    def test_per_spectrum_gamma_and_unsorted_energy(self):
        energy = np.array([30.0, -0.2, 0.0, 12.0, -35.0, 0.4])
        centers = np.array([0.0, 0.1, -0.3])
        sigmas = np.array([0.3, 0.05, 0.9])
        gammas = np.array([0.3, 0.5, 0.0])
        out = [np.array(a) for a in F.voigt_exact_jacobian_perspectrum_mlx(
            energy, centers, sigmas, gammas)]
        for b in range(3):
            ref = reference(energy, centers[b], sigmas[b], gammas[b])
            np.testing.assert_allclose(out[0][b], ref[0], rtol=1e-3, atol=1e-30)

    def test_one_bad_spectrum_does_not_stop_the_batch(self):
        """NaN for the spectra whose parameters are not usable, the others
        untouched; a negative gamma is evaluated at gamma = 0."""
        energy = np.linspace(-5.0, 5.0, 201)
        centers = np.zeros(6)
        sigmas = np.array([0.3, np.nan, 0.0, -0.2, 0.3, 0.3])
        gammas = np.array([0.1, 0.1, 0.1, 0.1, np.nan, -0.05])
        out = [np.array(a) for a in F.voigt_exact_jacobian_perspectrum_mlx(
            energy, centers, sigmas, gammas)]
        good = reference(energy, 0.0, 0.3, 0.1)
        at_zero = reference(energy, 0.0, 0.3, 0.0)
        for got, want, want0 in zip(out, good, at_zero):
            assert np.abs(got[0] - want).max() < 2e-3 * np.abs(want).max()
            assert np.isnan(got[1:5]).all()
            assert np.abs(got[5] - want0).max() < 2e-3 * np.abs(want0).max()

    @pytest.mark.parametrize("sigma, gamma", [(0.8, 0.25), (0.2, 0.4), (0.05, 1.0)])
    def test_voigt_with_jacobian_mlx_is_the_analytic_form(self, sigma, gamma):
        """It used to take central differences with a 0.001 eV step."""
        import mlx.core as mx

        energy = np.linspace(-20, 20, 2001)
        out = [np.array(a) for a in F.voigt_with_jacobian_mlx(
            mx.array(energy.astype(np.float32)), 0.0, sigma, gamma)]
        ref = reference(energy, 0.0, sigma, gamma)
        for got, want in zip(out, ref):
            assert got.shape == energy.shape
            assert np.abs(got - want).max() < 2e-3 * np.abs(want).max()


@needs_mlx
class TestProfilesThroughEveryEntryPoint:
    """The other callers of the table: the same profile from each of them."""

    ENERGY = np.linspace(-30.0, 30.0, 3001).astype(np.float32)

    @pytest.mark.parametrize("sigma, gamma", SHAPES)
    def test_voigt_profile_mlx_and_the_generator(self, sigma, gamma):
        import mlx.core as mx

        from toyomacro.voigtfit.spectra_generator_mlx import SpectraGeneratorMLX

        want = reference(self.ENERGY.astype(np.float64), 0.1, sigma, gamma)[0]
        a = np.array(F.voigt_profile_mlx(self.ENERGY, 0.1, sigma, gamma))
        b = np.array(SpectraGeneratorMLX().voigt_profile_batch(
            mx.array(self.ENERGY), 0.1, sigma, gamma))
        assert np.abs(a - want).max() < 2e-4 * want.max()
        assert np.abs(b - want).max() < 2e-4 * want.max()

    @pytest.mark.parametrize("n_spectra", [1, 2, 7])
    def test_batched_basis_with_more_than_one_spectrum(self, n_spectra):
        """With an even number of spectra the basis came out with the spectra
        mixed up (MLX 0.31.2): the lookup wrote through ``.at[...].add``.
        Odd numbers were right, so 2 is the case that pins it."""
        rng = np.random.default_rng(0)
        centers = rng.uniform(-1, 1, (3, n_spectra)).astype(np.float32)
        sigmas = np.array([0.1, 0.6, 0.9], dtype=np.float32)
        gamma = 0.3
        phi = np.array(F.voigt_basis_batch_mlx_vectorized(self.ENERGY, centers, sigmas, gamma))
        e = self.ENERGY.astype(np.float64)[:, None, None]
        z = ((e - centers[None]) + 1j * gamma) / (sigmas[None, :, None] * SQRT2)
        want = wofz(z).real / (sigmas[None, :, None] * SQRT2PI)
        assert phi.shape == want.shape
        assert np.abs(phi - want).max() < 2e-4 * want.max()

        phi2, dphi = F.voigt_basis_with_gradient_mlx(self.ENERGY, centers, sigmas, gamma)
        assert np.abs(np.array(phi2) - want).max() < 2e-4 * want.max()
        dw = -2.0 * z * wofz(z) + 2j / np.sqrt(np.pi)
        want_d = (dw * (-1.0 / (sigmas[None, :, None] * SQRT2))).real / (
            sigmas[None, :, None] * SQRT2PI)
        # central difference with a 0.01 eV step on a float32 profile
        assert np.abs(np.array(dphi) - want_d).max() < 3e-2 * np.abs(want_d).max()

    def test_two_dimensional_input_of_the_batched_lookup(self):
        import mlx.core as mx

        table = F.get_faddeeva_table()
        x = np.linspace(-20, 20, 801).astype(np.float32)[:, None] * np.ones((1, 2), np.float32)
        y = np.array([0.2, 3.0], dtype=np.float32)
        w = np.array(table.lookup_mlx_batched(mx.array(x), y))
        assert w.shape == (801, 2)
        for j in range(2):
            ref = wofz(x[:, j].astype(np.float64) + 1j * float(y[j])).real
            assert np.abs(w[:, j] - ref).max() < 1.5e-4


@needs_mlx
class TestStage2Areas:
    """The MLX Stage 2 refiner on a noise-free two-peak spectrum (areas 1000
    and 600, 2 eV apart): the fitted areas over the true ones."""

    @pytest.mark.parametrize("sigma, gamma, half_window", [
        (0.6, 0.25, 7.5),    # inside the original table
        (0.2, 0.1, 15.0),    # leaves it in x
        (0.2, 0.4, 5.0),     # left it in y: areas were 0.878 and 0.908
        (0.1, 0.3, 5.0),     # areas were 0.710 and 0.730
    ])
    def test_areas_are_recovered(self, sigma, gamma, half_window):
        from toyomacro.voigtfit.stage2_mlx import Stage2MLXConfig, Stage2MLXRefiner

        energy = np.linspace(100 - half_window, 102 + half_window, 601)
        shifts = np.linspace(-0.2, 0.2, 4)
        spectra = np.stack([
            1000 * reference(energy, 100 + d, sigma, gamma)[0]
            + 600 * reference(energy, 102 + d, sigma, gamma)[0] for d in shifts], axis=1)
        result = Stage2MLXRefiner(Stage2MLXConfig(mode="light", max_iter=30)).refine_batch(
            spectra, energy, np.array([100.0, 102.0]), np.array([sigma, sigma]),
            np.array([gamma, gamma]), np.arange(4))
        np.testing.assert_allclose(result.amplitudes[0], 1000.0, rtol=5e-3)
        np.testing.assert_allclose(result.amplitudes[1], 600.0, rtol=5e-3)
        np.testing.assert_allclose(result.centers[0], 100 + shifts, atol=5e-3)


@needs_mlx
class TestSolverKeepsTheBatch:
    """`newton_exact=True` in the multipeak solver hands the analytic kernel
    whatever the iteration produced. One unusable spectrum must not stop the
    other spectra of the batch."""

    @staticmethod
    def _problem(n, gamma, gamma_jitter, seed):
        from toyomacro.voigtfit.dictionary_solver import build_dictionary

        sigma, c0, c1 = 0.6, 285.0, 289.2
        energy = np.linspace(c0 - 6, c1 + 6, 160, dtype=np.float32)
        rng = np.random.default_rng(seed)
        spectra = np.zeros((n, 160))
        for c in (c0, c1):
            shift = rng.uniform(-0.15, 0.15, n)
            g = np.maximum(gamma + rng.uniform(-gamma_jitter, gamma_jitter, n), 0.0)
            for i in range(n):
                spectra[i] += 1000.0 * reference(
                    energy.astype(np.float64), c + shift[i], sigma, g[i])[0]
        dicts = [build_dictionary(energy, np.array([c]), np.array([sigma]), gamma,
                                  dE_range=(-0.6, 0.6), dE_step=0.04,
                                  dsigma_range=(-0.3, 0.3), dsigma_step=0.03)
                 for c in (c0, c1)]
        return spectra.astype(np.float32), dicts

    def test_a_nan_spectrum(self):
        from toyomacro.voigtfit.multipeak_solver import solve_alternating_projection

        spectra, dicts = self._problem(64, 0.1, 0.0, seed=1)
        spectra[7] = np.nan
        result = solve_alternating_projection(
            spectra, dicts, apply_newton=True, newton_exact=True)
        finite = np.isfinite(result.amplitudes).all(axis=1)
        assert finite.sum() == 63 and not finite[7]

    def test_gamma_stepping_below_zero(self):
        from toyomacro.voigtfit.multipeak_solver import solve_alternating_projection

        spectra, dicts = self._problem(256, 0.03, 0.03, seed=2)
        result = solve_alternating_projection(
            spectra, dicts, apply_newton=True, newton_exact=True,
            fit_gamma=True, newton_iter=5)
        assert np.isfinite(result.amplitudes).all()
        np.testing.assert_allclose(result.amplitudes, 1000.0, rtol=0.05)
