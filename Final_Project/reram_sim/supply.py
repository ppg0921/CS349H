"""Shared read-supply voltage drop.

first_order  (proposal Eq. 3): estimate each active array's current at the
             nominal rail, then delta_v = R @ i_nominal.
exact_linear: when each array's load is linear in its rail voltage (driver
             output proportional to the local rail, ohmic cells, columns at a
             fixed reference), array j draws g_eff[j] * v[j]. The exact rail
             then solves (I + R diag(g_eff)) v = v_nom * 1 with no iteration.
             i_nominal = g_eff * v_nom links the two.

All functions broadcast over leading batch dimensions (e.g. one row per input
image); the last axis indexes the arrays in R. Idle arrays carry zero current.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class RailResult:
    v_local: np.ndarray  # (..., n) local rail voltage at each array
    delta_v: np.ndarray  # (..., n) v_nom - v_local
    warn: np.ndarray  # (..., n) bool: drop beyond the first-order comfort zone
    invalid: np.ndarray  # (..., n) bool: rail outside the valid operating range
    v_nom: float

    @property
    def alpha(self) -> np.ndarray:
        """DAC-swing scale factor v_local / v_nom."""
        return self.v_local / self.v_nom


def _flags(v_local, v_nom, active, warn_frac, invalid_frac):
    frac = (v_nom - v_local) / v_nom
    warn = active & (frac > warn_frac)
    invalid = active & ((v_local <= 0) | (frac > invalid_frac))
    return warn, invalid


def first_order(
    R: np.ndarray,
    i_nominal: np.ndarray,
    v_nom: float,
    warn_frac: float = 0.05,
    invalid_frac: float = 0.5,
) -> RailResult:
    i_nominal = np.asarray(i_nominal, dtype=float)
    delta = i_nominal @ R.T
    v = v_nom - delta
    warn, invalid = _flags(v, v_nom, i_nominal != 0, warn_frac, invalid_frac)
    return RailResult(v, delta, warn, invalid, v_nom)


def exact_linear(
    R: np.ndarray,
    g_eff: np.ndarray,
    v_nom: float,
    warn_frac: float = 0.05,
    invalid_frac: float = 0.5,
) -> RailResult:
    g_eff = np.asarray(g_eff, dtype=float)
    n = R.shape[0]
    A = np.eye(n) + R * g_eff[..., None, :]  # R @ diag(g) for each batch row
    rhs = np.full(g_eff.shape, v_nom)
    v = np.linalg.solve(A, rhs[..., None])[..., 0]
    warn, invalid = _flags(v, v_nom, g_eff != 0, warn_frac, invalid_frac)
    return RailResult(v, v_nom - v, warn, invalid, v_nom)


def rail(
    R: np.ndarray,
    i_nominal: np.ndarray,
    v_nom: float,
    mode: str = "first_order",
    **flag_kwargs,
) -> RailResult:
    """Dispatch on mode; both modes take currents estimated at the nominal rail."""
    if mode == "first_order":
        return first_order(R, i_nominal, v_nom, **flag_kwargs)
    if mode == "exact":
        return exact_linear(R, np.asarray(i_nominal) / v_nom, v_nom, **flag_kwargs)
    raise ValueError(f"unknown rail mode {mode!r}")
