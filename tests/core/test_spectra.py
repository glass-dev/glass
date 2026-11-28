from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

pytest.importorskip("pylevin", reason="tests require pylevin")
pytest.importorskip("scipy", reason="tests require scipy")

from scipy.interpolate import RegularGridInterpolator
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
    cls: list[FloatArray],
    ref: list[FloatArray],
    tol: float | FloatArray,
    lmin: int = 1,
) -> None:
    """|cls - ref| <= tol sqrt(ref_aa ref_bb) for every pair in GLASS order."""
    n = int((np.sqrt(8 * len(ref) + 1) - 1) / 2)
    pairs = [(i, j) for i in range(n) for j in range(i, -1, -1)]
    auto = {i: ref[pairs.index((i, i))][lmin:] for i in range(n)}
    tol = np.broadcast_to(tol, ref[0].shape)[lmin:]
    for cl, cr, (i, j) in zip(cls, ref, pairs, strict=True):
        err = np.abs(cl[lmin:] - cr[lmin:])
        assert np.all(err <= tol * np.sqrt(auto[i] * auto[j])), (i, j)


def test_nonlimber_plan(tmp_path) -> None:
    cosmo = FlatLCDM()
    zgrid = glass.distance_grid(cosmo, 0.0, 0.25, dx=200.0)
    ws = glass.linear_windows(zgrid)
    lmax = 40
    # a coarse wavenumber grid for speed: plan and direct use the same one
    kw = {"nthread": 1, "density": 80}

    plan = glass.spectra.nonlimber_plan(pk, cosmo, lmax, len(ws) + 1, **kw)
    assert plan.nshells == len(ws) + 1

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


def test_nonlimber_cls_camb() -> None:
    """Compare with the non-Limber number counts of CAMB at high accuracy."""
    camb = pytest.importorskip("camb", reason="test requires camb")
    from camb.sources import SplinedSourceWindow

    pars = camb.set_params(
        H0=67.5,
        ombh2=0.022,
        omch2=0.122,
        mnu=0.0,
        num_massive_neutrinos=0,
        As=2.1e-9,
        ns=0.965,
        WantCls=False,
    )
    pars.Want_CMB = False
    pars.NonLinear = camb.model.NonLinear_none
    bg = camb.get_background(pars)

    class CambCosmology:
        hubble_distance = 299792.458 / pars.H0

        def H_over_H0(self, z: FloatArray) -> FloatArray:  # noqa: N802
            return np.asarray(bg.hubble_parameter(z)) / pars.H0

        def comoving_distance(self, z: FloatArray) -> FloatArray:
            return np.asarray(bg.comoving_radial_distance(z))

        def inv_comoving_distance(self, x: FloatArray) -> FloatArray:
            return np.asarray(bg.redshift_at_comoving_radial_distance(x))

    cosmo = CambCosmology()
    ws = glass.linear_windows(glass.distance_grid(cosmo, 0.0, 0.3, dx=200.0))
    lmax = 100

    # CAMB's density source is synchronous gauge CDM transformed to
    # Newtonian gauge, d_N = d_c + 3 (aH/k)^2 v_N, which changes l = 2 by
    # 1%: apply the same transformation to P(k) through the transfers
    zmax = ws[-1].za[-1] + 0.1
    p = camb.get_matter_power_interpolator(
        pars,
        nonlinear=False,
        hubble_units=False,
        k_hunit=False,
        kmax=100.0,
        zmax=zmax,
        var1="delta_cdm",
        var2="delta_cdm",
        extrap_kmax=True,
    )
    zs = np.linspace(zmax, 0.0, 40)
    tp = pars.copy()
    tp.set_matter_power(redshifts=list(zs), kmax=10.0)
    tr = camb.get_results(tp).get_matter_transfer_data()
    dc = tr.transfer_data[camb.model.Transfer_cdm - 1]
    vn = tr.transfer_data[camb.model.Transfer_Newt_vel_cdm - 1]
    ah = np.asarray(bg.hubble_parameter(zs)) / (1 + zs) / 299792.458
    ratio = 1 + 3 * ah**2 * vn / (tr.q[:, None] ** 2 * dc)
    gauge = RegularGridInterpolator((np.log(tr.q), zs[::-1]), ratio[:, ::-1])

    def pk_newtonian(z: FloatArray, k: FloatArray) -> FloatArray:
        lk = np.clip(np.log(k), np.log(tr.q[0]), np.log(tr.q[-1]))
        lk_, z_ = np.meshgrid(lk, z)
        return p.P(z, k, grid=True) * gauge((lk_, z_)) ** 2

    cls = glass.spectra.nonlimber_cls(pk_newtonian, cosmo, ws, lmax)

    # number counts of the density term only, without Limber
    pars.WantCls = True
    pars.set_accuracy(AccuracyBoost=3, lSampleBoost=50, lAccuracyBoost=3)
    pars.set_for_lmax(lmax, lens_potential_accuracy=0)
    pars.SourceTerms.limber_windows = False
    pars.SourceTerms.counts_density = True
    for term in (
        "redshift",
        "lensing",
        "velocity",
        "radial",
        "timedelay",
        "ISW",
        "potential",
        "evolve",
    ):
        setattr(pars.SourceTerms, f"counts_{term}", False)
    pars.SourceWindows = [
        SplinedSourceWindow(
            z=np.maximum(w.za, 1e-5),
            W=w.wa / np.trapezoid(w.wa, w.za),
            source_type="counts",
        )
        for w in ws
    ]
    cd = camb.get_results(pars).get_source_cls_dict(raw_cl=True, lmax=lmax)
    n = len(ws)
    ref = [cd[f"W{i + 1}xW{j + 1}"] for i in range(n) for j in range(i, -1, -1)]

    assert_close_spectra(cls, ref, 2e-3, lmin=2)
