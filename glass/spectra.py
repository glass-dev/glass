"""
Spectra
=======

.. currentmodule:: glass.spectra

Angular power spectra of GLASS matter shells without the Limber
approximation, using the Levin method for the Bessel integrals as
implemented by `pylevin <https://github.com/rreischke/levin_bessel>`_.

This module requires the optional ``pylevin`` and ``scipy`` packages
and is not imported by ``import glass``.

.. autofunction:: nonlimber_cls

"""  # noqa: D400

from __future__ import annotations

__lazy_modules__ = [
    "pylevin",
    "scipy.interpolate",
]

import functools
import os
from typing import TYPE_CHECKING

import numpy as np
import pylevin
from scipy.interpolate import CubicSpline

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    from glass.cosmology import Cosmology
    from glass.shells import RadialWindow


def _levin(  # noqa: PLR0913
    ks: NDArray[np.float64],
    ncol: int = 8,
    *,
    window: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    pk: Callable[..., NDArray[np.float64]],
    ell: int,
    nthread: int,
) -> NDArray[np.float64]:
    """
    Compute the inner integral I(ell, k) of one shell at the given k.

    A new pylevin instance is created per call, since instances cache
    their solution.
    """
    za, chi, kernel = window
    f = np.sqrt(pk(za, ks)) * kernel[:, None]
    lp = pylevin.pylevin(0, chi, f, True, True, nthread, True)  # noqa: FBT003
    # n_col, n_bisec, rel_acc, super_accurate (False aborts), verbose,
    # tol_abs (>0 stops early)
    lp.set_levin(ncol, 32, 1e-4, True, False, 0.0)  # noqa: FBT003
    out = np.zeros(len(ks))
    lp.levin_integrate_bessel_single(
        np.full(len(ks), chi[0]),
        np.full(len(ks), chi[-1]),
        ks,
        np.full(len(ks), int(ell)),
        out,
    )
    return out


def _robust(
    call: Callable[..., NDArray[np.float64]],
    ks: NDArray[np.float64],
    tol: float = 1e-4,
) -> NDArray[np.float64]:
    """
    Compute I(ell, k) robustly against rare pylevin glitches.

    pylevin returns garbage at rare isolated k (deterministic, any size,
    up to several per cent of the amplitude, and flipped by 1e-16 input
    changes). Each n_col has its own glitches, and I(k) is not smooth on
    the k grid at high l, so neighbour tests cannot find them. Compute
    every k at n_col 8 and 6; where they disagree by more than *tol*
    times the 98th percentile amplitude, also compute n_col 10 and take
    the median of the three. pylevin pairs n_col (9 == 10, 11 == 12), so
    alternates must be even steps apart.
    """
    if not len(ks):
        return np.zeros(0)
    i8, i6 = call(ks, 8), call(ks, 6)
    j = np.nonzero(np.abs(i8 - i6) > tol * np.quantile(np.abs(i8), 0.98))[0]
    if len(j):
        i8[j] = np.median(np.stack([i8[j], i6[j], call(ks[j], 10)]), axis=0)
    return i8


def nonlimber_cls(  # noqa: PLR0913
    pk: Callable[..., NDArray[np.float64]],
    cosmo: Cosmology,
    ws: Sequence[RadialWindow],
    lmax: int,
    *,
    nthread: int | None = None,
    density: float = 217,
    q: float = 30.0,
    robust: bool = True,
) -> list[NDArray[np.float64]]:
    r"""
    Compute the angular power spectra of matter shells without Limber.

    For each shell :math:`a` with kernel :math:`K_a(\chi)`, normalised
    to unit integral in comoving distance, the inner integral

    .. math::

        I_a(\ell, k) = \int \! d\chi \, K_a(\chi) \sqrt{P(k, z)}
                       \, j_\ell(k \chi)

    is computed with the Levin method, and the angular power spectra
    are

    .. math::

        C_{ab}(\ell) = \frac{2}{\pi} \int \! dk \, k^2 \,
                       I_a(\ell, k) \, I_b(\ell, k) \;.

    The non-Limber integrals are computed at every :math:`\ell < 20`,
    at every second value of the combined grid of :math:`\ell \in [20,
    29]` and 75 log-spaced values up to *lmax*, and at *lmax*. In
    between, the smooth relative correction :math:`(C - C^{\rm L}) /
    \sqrt{C^{\rm L}_{aa} C^{\rm L}_{bb}}` is splined in :math:`\log\ell`
    on top of the Limber spectra :math:`C^{\rm L}`, which are computed
    at every :math:`\ell`.

    Parameters
    ----------
    pk
        The matter power spectrum as a function ``pk(z, k)`` of 1-D
        arrays of redshift and wavenumber, returning an array of shape
        ``(z.size, k.size)``, e.g. the ``P`` method of a CAMB matter
        power interpolator. Wavenumbers are in units of the inverse of
        the distance units of *cosmo*.
    cosmo
        Cosmology for comoving distances and the Hubble function. The
        integration grid in wavenumber, from 1e-4 to 100, assumes
        distances in Mpc.
    ws
        Radial windows of the matter shells. The power spectrum *pk*
        must reach the redshift of the last shell.
    lmax
        Maximum angular mode number.
    nthread
        Number of threads for pylevin. Defaults to the
        ``SLURM_CPUS_PER_TASK`` environment variable if set, or the
        number of CPUs otherwise.
    density
        Number of wavenumber grid points per e-fold.
    q
        The k-support of shell :math:`a` is cut to
        :math:`[0.3 \, \nu / \chi_{\max}, \max(3 \nu / \chi_{\min},
        q / \Delta\chi)]` with :math:`\nu = \ell + 1/2`.
    robust
        Guard against rare isolated pylevin errors by solving each
        wavenumber twice and taking a median of three where the two
        disagree. This doubles the cost. The errors reach a few per cent
        of single shell spectra, but in tests sums over many shells, such
        as lensing spectra, changed by less than 1e-4 without it.

    Returns
    -------
        The angular power spectra for :math:`\ell = 0, \ldots, l_{\max}`
        in GLASS order (for i in 0..n-1, for j in i..0), with
        :math:`C(\ell = 0) = 0`.

    """
    nthread = int(
        nthread or os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1
    )
    dh = cosmo.hubble_distance

    shells = []
    for w in ws:
        za = np.linspace(w.za[0], w.za[-1], 400)
        kernel = np.interp(za, w.za, w.wa) * cosmo.H_over_H0(za) / dh
        chi = cosmo.comoving_distance(za)
        kernel /= np.trapezoid(kernel, chi)
        # drop zero endpoints (log spline in pylevin)
        shells.append((za[1:-1], chi[1:-1], kernel[1:-1]))
    n = len(shells)

    # non-Limber at sparse l on a shared log k grid; shell a only on k in
    # [0.3 nu/chi_hi, max(3 nu/chi_lo, q/dchi)]
    ell_all = np.unique(
        np.r_[np.arange(2, 30), np.geomspace(30, lmax, 75).astype(int)],
    )
    ell = np.union1d(np.r_[np.arange(1, 20), ell_all[::2]], [lmax])
    k = np.geomspace(1e-4, 100.0, int(density * np.log(1e6)) + 1)
    inner = np.zeros((n, len(ell), len(k)))
    for a, (za, chi, kernel) in enumerate(shells):
        for i, el in enumerate(ell):
            m = (k >= 0.3 * (el + 0.5) / chi[-1]) & (
                k <= max(3 * (el + 0.5) / chi[0], q / (chi[-1] - chi[0]))
            )

            call = functools.partial(
                _levin,
                window=(za, chi, kernel),
                pk=pk,
                ell=el,
                nthread=nthread,
            )
            inner[a, i, m] = _robust(call, k[m]) if robust else call(k[m])
    cl = np.empty((n, n, len(ell)))
    for i in range(len(ell)):  # per l keeps the (n, n, nk) temporary small
        cl[..., i] = (
            2
            / np.pi
            * np.trapezoid(inner[:, None, i] * inner[None, :, i] * k**2, k, axis=-1)
        )

    # Limber at every l = 1..lmax
    zf = np.linspace(1e-4, ws[-1].za[-1], 6000)
    chif = cosmo.comoving_distance(zf)
    kf = (
        np.array([np.interp(zf, w.za, w.wa, left=0, right=0) for w in ws])
        * cosmo.H_over_H0(zf)
        / dh
    )
    kf /= np.trapezoid(kf, chif, axis=1)[:, None]
    lf = np.arange(1, lmax + 1)
    pf = np.array([pk(zf[i : i + 1], (lf + 0.5) / chif[i])[0] for i in range(len(zf))])
    limber = (
        (kf[:, None] * kf[None, :] * (np.gradient(chif) / chif**2)).reshape(n * n, -1)
        @ pf
    ).reshape(n, n, -1)

    d = np.arange(n)
    nrm = np.sqrt(limber[d, d][:, None] * limber[d, d][None, :])
    s = ell - 1  # index of the computed l in lf
    full = limber + nrm * CubicSpline(
        np.log(ell),
        (cl - limber[..., s]) / nrm[..., s],
        axis=-1,
    )(np.log(lf))
    full[..., s] = cl  # exact at the computed l
    return [np.r_[0.0, full[i, j]] for i in range(n) for j in range(i, -1, -1)]
