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
.. autofunction:: nonlimber_plan
.. autoclass:: NonLimberPlan
   :members: save, load

"""  # noqa: D400

from __future__ import annotations

__lazy_modules__ = [
    "pylevin",
    "scipy.interpolate",
]

import dataclasses
import functools
import os
from typing import TYPE_CHECKING

import numpy as np
import pylevin
from scipy import sparse
from scipy.interpolate import CubicSpline

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from numpy.typing import NDArray

    from glass.cosmology import Cosmology, CosmologyWithInverseComovingDistance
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


def _ell_grid(lmax: int) -> NDArray[np.int_]:
    """Multipoles at which the non-Limber integrals are computed."""
    ell_all = np.unique(
        np.r_[np.arange(2, 30), np.geomspace(30, lmax, 75).astype(int)],
    )
    return np.union1d(np.r_[np.arange(1, 20), ell_all[::2]], [lmax])


def _k_grid(density: float) -> NDArray[np.float64]:
    """Shared log wavenumber grid from 1e-4 to 100."""
    return np.geomspace(1e-4, 100.0, int(density * np.log(1e6)) + 1)


def _k_mask(
    k: NDArray[np.float64],
    ell: int,
    lo: float,
    hi: float,
    q: float,
) -> NDArray[np.bool_]:
    """K-support [0.3 nu/hi, max(3 nu/lo, q/(hi - lo))] of a shell on [lo, hi]."""
    nu = ell + 0.5
    kmax = 3 * nu / lo if lo > 0 else np.inf
    return (k >= 0.3 * nu / hi) & (k <= max(kmax, q / (hi - lo)))


def _knots(
    a: int,
    dx: float,
    nknot: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Knots of the two halves of shell *a* on [a dx, (a + 2) dx]."""
    left = np.linspace(a * dx, (a + 1) * dx, nknot)
    right = np.linspace((a + 1) * dx, (a + 2) * dx, nknot)
    return left, right


def _basis(
    x: NDArray[np.float64],
    left: NDArray[np.float64],
    right: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Evaluate the piecewise cubic basis of a shell at *x*.

    Not-a-knot cubic splines on the two halves of the shell, joined
    continuously at the kink of the triangular window. Column *j* is
    the spline of unit value at the *j*-th of the ``2 nknot - 1`` knots.
    """
    n = len(left)
    basis = np.zeros((len(x), 2 * n - 1))
    lm = x <= left[-1]
    basis[lm, :n] = CubicSpline(left, np.eye(n))(x[lm])
    basis[~lm, n - 1 :] = CubicSpline(right, np.eye(n))(x[~lm])
    return basis


def _rule(  # noqa: PLR0913
    chi: NDArray[np.float64],
    f: NDArray[np.float64],
    ks: NDArray[np.float64],
    ell: int,
    knots: tuple[NDArray[np.float64], NDArray[np.float64]],
    *,
    ncol: int,
    nthread: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Compute pylevin quadrature rules for the integrals of *f* at *ks*.

    The first call determines the subintervals, the second stores the
    rules. Returns the rules combined with the basis of the *knots* into
    a matrix from integrand values at the knots to integrals, and the
    integrals of *f*.
    """
    lp = pylevin.pylevin(0, chi, f, True, True, nthread, True)  # noqa: FBT003
    lp.set_levin(ncol, 32, 1e-4, True, False, 0.0)  # noqa: FBT003
    out = np.zeros(len(ks))
    args = (
        np.full(len(ks), chi[0]),
        np.full(len(ks), chi[-1]),
        ks,
        np.full(len(ks), int(ell)),
        out,
    )
    lp.levin_integrate_bessel_single(*args)
    lp.levin_integrate_bessel_single(*args)
    x, w, offsets = lp.get_quadrature()
    row = np.repeat(np.arange(len(ks)), np.diff(offsets))
    rule = sparse.csr_matrix((w, (row, np.arange(len(x)))), shape=(len(ks), len(x)))
    return np.asarray(rule @ _basis(np.asarray(x), *knots)), out


@dataclasses.dataclass(frozen=True)
class NonLimberPlan:
    """
    Precomputed quadrature of :func:`nonlimber_cls`.

    Created by :func:`nonlimber_plan`. For shell *a* and the *i*-th
    computed multipole, ``rules[a][i]`` is a tuple ``(start, stop, w)``:
    the inner integrals at the wavenumbers ``k[start:stop]`` of the grid
    are ``w @ g``, with ``g`` the integrand at the knots of the shell.
    """

    dx: float
    lmax: int
    nknot: int
    density: float
    q: float
    rules: list[list[tuple[int, int, NDArray[np.float64]]]]

    def save(self, path: str) -> None:
        """Save the plan to a ``.npz`` file."""
        arrays = {
            f"{a}_{i}": w
            for a, rules in enumerate(self.rules)
            for i, (_, _, w) in enumerate(rules)
        }
        starts = np.array([[r[0] for r in rules] for rules in self.rules])
        np.savez(
            path,
            meta=np.array([self.dx, self.lmax, self.nknot, self.density, self.q]),
            starts=starts,
            **arrays,
        )

    @classmethod
    def load(cls, path: str) -> NonLimberPlan:
        """Load a plan saved with :meth:`save`."""
        with np.load(path) as f:
            dx, lmax, nknot, density, q = f["meta"]
            rules = []
            for a, starts in enumerate(f["starts"]):
                rules_a = []
                for i, start in enumerate(starts):
                    w = f[f"{a}_{i}"]
                    rules_a.append((int(start), int(start) + len(w), w))
                rules.append(rules_a)
        return cls(float(dx), int(lmax), int(nknot), float(density), float(q), rules)


def nonlimber_plan(  # noqa: PLR0913
    pk: Callable[..., NDArray[np.float64]],
    cosmo: CosmologyWithInverseComovingDistance,
    lmax: int,
    nshells: int,
    *,
    dx: float = 200.0,
    nknot: int = 16,
    nthread: int | None = None,
    density: float = 217,
    q: float = 30.0,
    robust: bool = True,
    tol: float = 1e-4,
) -> NonLimberPlan:
    r"""
    Precompute the quadrature of :func:`nonlimber_cls` for many cosmologies.

    With :func:`glass.distance_grid` and :func:`glass.linear_windows`,
    shell :math:`a` spans :math:`[a \, \Delta x, (a + 2) \, \Delta x]` in
    comoving distance in every cosmology, with the kink of its window at
    :math:`(a + 1) \, \Delta x`, since every edge of the grid is a
    multiple of :math:`\Delta x`. The adaptive quadrature rules of
    pylevin for the inner integrals of each shell are therefore
    computed once, for a representative integrand: a triangular window
    times :math:`\sqrt{P(k, z)}` of the reference cosmology. They are
    combined with a piecewise cubic spline in comoving distance, with
    *nknot* knots on each half of the shell, into one matrix per shell
    and multipole. With the plan, :func:`nonlimber_cls` only evaluates
    the integrand at the knots, which is hundreds of times faster than
    solving the integrals.

    This requires pylevin 2.0 or later, which exports quadrature rules.

    Parameters
    ----------
    pk
        Matter power spectrum of the reference cosmology, as for
        :func:`nonlimber_cls`. It must reach the redshift of comoving
        distance :math:`(n + 1) \, \Delta x` for *n* shells.
    cosmo
        Reference cosmology, with inverse comoving distance.
    lmax
        Maximum angular mode number.
    nshells
        Number of shells to plan for: the largest number of shells of
        the cosmologies the plan will be used for.
    dx
        Comoving distance spacing of the shell grid, as given to
        :func:`glass.distance_grid`.
    nknot
        Number of spline knots on each half of a shell.
    nthread
        Number of threads for pylevin, as for :func:`nonlimber_cls`.
    density, q
        Wavenumber grid density and k-support cut, as for
        :func:`nonlimber_cls`.
    robust
        Guard the rules against rare isolated pylevin errors, which a
        plan would repeat for every cosmology. The rules are computed
        with ``n_col`` 8 and 6; where their integrals disagree by more
        than *tol* times the 98th percentile amplitude, they are also
        computed with ``n_col`` 10, and the rule with the median integral
        is kept.
    tol
        Tolerance of the robust check.

    Returns
    -------
        The plan for :func:`nonlimber_cls`.

    """
    if not hasattr(pylevin.pylevin, "get_quadrature"):
        msg = "nonlimber_plan requires pylevin 2.0 or later"
        raise ImportError(msg)
    nthread = int(
        nthread or os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1
    )
    ell, k = _ell_grid(lmax), _k_grid(density)
    rules = []
    for a in range(nshells):
        lo, mid, hi = a * dx, (a + 1) * dx, (a + 2) * dx
        chi = np.linspace(lo, hi, 400)[1:-1]
        sqrtp = np.sqrt(pk(cosmo.inv_comoving_distance(chi), k))
        tri = (1 - np.abs(chi - mid) / dx)[:, None]
        knots = _knots(a, dx, nknot)
        rules_a = []
        for el in ell:
            idx = np.nonzero(_k_mask(k, el, lo, hi, q))[0]
            start, stop = int(idx[0]), int(idx[-1]) + 1
            ks, f = k[start:stop], tri * sqrtp[:, start:stop]
            w, i8 = _rule(chi, f, ks, el, knots, ncol=8, nthread=nthread)
            if robust:
                w6, i6 = _rule(chi, f, ks, el, knots, ncol=6, nthread=nthread)
                j = np.nonzero(np.abs(i8 - i6) > tol * np.quantile(np.abs(i8), 0.98))[0]
                if len(j):
                    w10, i10 = _rule(
                        chi, f[:, j], ks[j], el, knots, ncol=10, nthread=nthread
                    )
                    vals = np.stack([i8[j], i6[j], i10])
                    med = np.argsort(vals, axis=0)[1]
                    w[j] = np.choose(med[:, None], [w[j], w6[j], w10])
            rules_a.append((start, stop, w))
        rules.append(rules_a)
    return NonLimberPlan(
        float(dx), int(lmax), int(nknot), float(density), float(q), rules
    )


def _planned_inner(
    plan: NonLimberPlan,
    pk: Callable[..., NDArray[np.float64]],
    cosmo: CosmologyWithInverseComovingDistance,
    ws: Sequence[RadialWindow],
    k: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Inner integrals I_a(ell, k) of all shells from a plan."""
    if len(ws) > len(plan.rules):
        msg = f"plan has {len(plan.rules)} shells, but there are {len(ws)}"
        raise ValueError(msg)
    dh = cosmo.hubble_distance
    inner = np.zeros((len(ws), len(plan.rules[0]), len(k)))
    for a, w in enumerate(ws):
        z_edges = np.array([w.za[0], w.za[np.argmax(w.wa)], w.za[-1]])
        if not np.allclose(
            cosmo.comoving_distance(z_edges),
            plan.dx * (a + np.arange(3)),
            rtol=1e-6,
            atol=1e-6 * plan.dx,
        ):
            msg = (
                f"shell {a} is not on the comoving grid of the plan with "
                f"spacing {plan.dx}; use glass.distance_grid with dx={plan.dx}"
                " and glass.linear_windows"
            )
            raise ValueError(msg)
        left, right = _knots(a, plan.dx, plan.nknot)
        z = cosmo.inv_comoving_distance(np.r_[left, right[1:]])
        # unit normalisation in comoving distance, on the same grid as without plan
        za = np.linspace(w.za[0], w.za[-1], 400)
        norm = np.trapezoid(
            np.interp(za, w.za, w.wa) * cosmo.H_over_H0(za) / dh,
            cosmo.comoving_distance(za),
        )
        kernel = np.interp(z, w.za, w.wa) * cosmo.H_over_H0(z) / dh / norm
        g = kernel[:, None] * np.sqrt(pk(z, k))
        for i, (start, stop, wm) in enumerate(plan.rules[a]):
            inner[a, i, start:stop] = np.einsum("kj,jk->k", wm, g[:, start:stop])
    return inner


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
    plan: NonLimberPlan | None = None,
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
    plan
        Precomputed quadrature from :func:`nonlimber_plan`. The shells
        must then lie on its comoving grid, and *lmax*, *density* and *q*
        are taken from the plan; *nthread* and *robust* are not used.
        The cosmology needs the inverse comoving distance.

    Returns
    -------
        The angular power spectra for :math:`\ell = 0, \ldots, l_{\max}`
        in GLASS order (for i in 0..n-1, for j in i..0), with
        :math:`C(\ell = 0) = 0`.

    """
    dh = cosmo.hubble_distance
    n = len(ws)
    if plan is not None:
        if lmax != plan.lmax:
            msg = f"plan is for lmax={plan.lmax}, not {lmax}"
            raise ValueError(msg)
        density, q = plan.density, plan.q

    # non-Limber at sparse l on a shared log k grid; shell a only on k in
    # [0.3 nu/chi_hi, max(3 nu/chi_lo, q/dchi)]
    ell, k = _ell_grid(lmax), _k_grid(density)
    if plan is not None:
        inner = _planned_inner(plan, pk, cosmo, ws, k)
    else:
        nthread = int(
            nthread or os.environ.get("SLURM_CPUS_PER_TASK") or os.cpu_count() or 1
        )
        inner = np.zeros((n, len(ell), len(k)))
        for a, w in enumerate(ws):
            za = np.linspace(w.za[0], w.za[-1], 400)
            kernel = np.interp(za, w.za, w.wa) * cosmo.H_over_H0(za) / dh
            chi = cosmo.comoving_distance(za)
            kernel /= np.trapezoid(kernel, chi)
            # drop zero endpoints (log spline in pylevin)
            za, chi, kernel = za[1:-1], chi[1:-1], kernel[1:-1]
            for i, el in enumerate(ell):
                m = _k_mask(k, el, chi[0], chi[-1], q)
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
