from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

pytest.importorskip("pylevin", reason="tests require pylevin")
pytest.importorskip("scipy", reason="tests require scipy")

from scipy.special import spherical_jn

import glass
import glass.spectra

if TYPE_CHECKING:
    from glass._types import FloatArray


class FlatLCDM:
    """Flat LCDM cosmology with distances in Mpc."""

    hubble_distance = 299792.458 / 70.0
    Omega_m0 = 0.3

    def H_over_H0(self, z: FloatArray) -> FloatArray:  # noqa: N802
        """Dimensionless Hubble function."""
        return np.sqrt(self.Omega_m0 * (1 + z) ** 3 + 1 - self.Omega_m0)

    _zg = np.linspace(0.0, 3.0, 6001)

    def _dc(self) -> FloatArray:
        f = 1 / self.H_over_H0(self._zg)
        dc = np.r_[0.0, np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(self._zg))]
        return self.hubble_distance * dc

    def comoving_distance(self, z: FloatArray) -> FloatArray:
        """Comoving distance in Mpc."""
        return np.interp(z, self._zg, self._dc())

    def inv_comoving_distance(self, x: FloatArray) -> FloatArray:
        """Redshift of comoving distance in Mpc."""
        return np.interp(x, self._dc(), self._zg)


def pk(z: FloatArray, k: FloatArray) -> FloatArray:
    """Smooth power spectrum, growing with redshift like D(z)^2 ~ 1/(1+z)^2."""
    return (2e4 * k / (1 + (k / 0.02) ** 2) ** 1.4) / (1 + z[:, None]) ** 2


def test_nonlimber_cls() -> None:
    cosmo = FlatLCDM()
    ws = glass.linear_windows(np.asarray([0.0, 0.2, 0.4, 0.6]))
    lmax = 40

    # q = 100: the default k-support cut is tuned for ~200 Mpc shells and
    # leaves ~1% on the l = 2 cross of these ~1000 Mpc wide shells
    cls = glass.spectra.nonlimber_cls(pk, cosmo, ws, lmax, nthread=1, q=100.0)

    # GLASS order: (0, 0), (1, 1), (1, 0)
    assert len(cls) == 3
    for cl in cls:
        assert cl.shape == (lmax + 1,)
        assert cl[0] == 0.0
    assert np.all(cls[0][1:] > 0)
    assert np.all(cls[1][1:] > 0)
    assert np.all(cls[2][1:] ** 2 < cls[0][1:] * cls[1][1:])

    # brute-force non-Limber at a few low l, where Limber is far off
    k = np.geomspace(1e-4, 1.0, 4000)
    for ell in [2, 5, 12]:
        inner = []
        for w in ws:
            z = np.linspace(w.za[0], w.za[-1], 2000)
            chi = cosmo.comoving_distance(z)
            kern = np.interp(z, w.za, w.wa) * cosmo.H_over_H0(z) / cosmo.hubble_distance
            kern /= np.trapezoid(kern, chi)
            f = kern[:, None] * np.sqrt(pk(z, k)) * spherical_jn(ell, k * chi[:, None])
            inner.append(np.trapezoid(f, chi, axis=0))
        for cl, (a, b) in zip(cls, [(0, 0), (1, 1), (1, 0)], strict=True):
            expect = 2 / np.pi * np.trapezoid(k**2 * inner[a] * inner[b], k)
            np.testing.assert_allclose(cl[ell], expect, rtol=3e-3)


def assert_close_spectra(
    cls: list[FloatArray], ref: list[FloatArray], tol: float
) -> None:
    """|cls - ref| <= tol sqrt(ref_aa ref_bb) for every pair in GLASS order."""
    n = int((np.sqrt(8 * len(ref) + 1) - 1) / 2)
    pairs = [(i, j) for i in range(n) for j in range(i, -1, -1)]
    auto = {i: ref[pairs.index((i, i))][1:] for i in range(n)}
    for cl, cr, (i, j) in zip(cls, ref, pairs, strict=True):
        assert np.all(np.abs(cl[1:] - cr[1:]) <= tol * np.sqrt(auto[i] * auto[j])), (
            i,
            j,
        )


def test_nonlimber_plan(tmp_path) -> None:
    cosmo = FlatLCDM()
    zgrid = glass.distance_grid(cosmo, 0.0, 0.25, dx=200.0)
    ws = glass.linear_windows(zgrid)
    lmax = 40
    # a coarse wavenumber grid for speed: plan and direct use the same one
    kw = {"nthread": 1, "density": 80}

    plan = glass.spectra.nonlimber_plan(pk, cosmo, lmax, len(ws) + 1, **kw)
    assert len(plan.rules) == len(ws) + 1

    direct = glass.spectra.nonlimber_cls(pk, cosmo, ws, lmax, **kw)
    planned = glass.spectra.nonlimber_cls(pk, cosmo, ws, lmax, plan=plan)
    assert len(planned) == len(direct)
    assert_close_spectra(planned, direct, 1e-3)

    # the plan is cosmology-independent: a different P(k) still agrees
    def pk2(z: FloatArray, k: FloatArray) -> FloatArray:
        return 1.5 * pk(z, k) * (1 + 0.3 * np.sin(np.log(k))) / (1 + z[:, None])

    direct = glass.spectra.nonlimber_cls(pk2, cosmo, ws, lmax, **kw)
    planned = glass.spectra.nonlimber_cls(pk2, cosmo, ws, lmax, plan=plan)
    assert_close_spectra(planned, direct, 1e-3)

    # save and load
    plan.save(tmp_path / "plan.npz")
    loaded = glass.spectra.NonLimberPlan.load(tmp_path / "plan.npz")
    again = glass.spectra.nonlimber_cls(pk, cosmo, ws, lmax, plan=loaded)
    for cp, ca in zip(
        glass.spectra.nonlimber_cls(pk, cosmo, ws, lmax, plan=plan), again, strict=True
    ):
        np.testing.assert_array_equal(cp, ca)

    # shells off the grid of the plan
    with pytest.raises(ValueError, match="not on the comoving grid"):
        glass.spectra.nonlimber_cls(
            pk, cosmo, glass.linear_windows(zgrid * 1.01), lmax, plan=plan
        )
    with pytest.raises(ValueError, match="lmax"):
        glass.spectra.nonlimber_cls(pk, cosmo, ws, lmax + 1, plan=plan)
