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

    def comoving_distance(self, z: FloatArray) -> FloatArray:
        """Comoving distance in Mpc."""
        zg = np.linspace(0.0, np.max(z), 2001)
        f = 1 / self.H_over_H0(zg)
        dc = np.r_[0.0, np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(zg))]
        return self.hubble_distance * np.interp(z, zg, dc)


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
