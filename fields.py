"""Analytic field definitions evaluated from GLOBAL coordinates (no global grid is allocated)."""
from dataclasses import dataclass
import math
import numpy as np
from config import dx_for


@dataclass(frozen=True)
class Domain:
    global_n: int
    dims: tuple
    coords: tuple
    ny: int          # owned interior rows
    nx: int          # owned interior cols
    row0: int        # global index (1-based) of first owned row
    col0: int
    dx: float

    @property
    def padded_shape(self):
        return (self.ny + 2, self.nx + 2)


def make_domain(global_n: int, dims, coords) -> Domain:
    assert global_n % dims[0] == 0 and global_n % dims[1] == 0
    ny, nx = global_n // dims[0], global_n // dims[1]
    return Domain(global_n, tuple(dims), tuple(coords), ny, nx,
                  coords[0] * ny + 1, coords[1] * nx + 1, dx_for(global_n))


def kappa_fn(x, y):
    """Heterogeneous diffusivity, strictly positive: range [0.5, 1.5]."""
    return 1.0 + 0.5 * np.sin(2 * math.pi * x) * np.sin(2 * math.pi * y)


def source_fn(x, y):
    return 500.0 * np.exp(-((x - 0.7) ** 2 + (y - 0.3) ** 2) / (2 * 0.05 ** 2))


def u0_fn(x, y):
    return np.exp(-((x - 0.35) ** 2 + (y - 0.6) ** 2) / (2 * 0.08 ** 2))


def padded_axes(start_idx: int, n: int, dx: float, global_n: int):
    gi = np.arange(start_idx - 1, start_idx + n + 1)
    inside = (gi >= 1) & (gi <= global_n)
    return gi * dx, inside


def initialize_fields(dom: Domain):
    """Return rank-local padded float64 arrays (u, kappa, S) of shape (ny+2, nx+2).

    Ghost cells outside the global domain are the Dirichlet boundary (u = 0, S = 0);
    kappa is evaluated analytically in ghosts too, so kappa never needs a halo exchange.
    Interior ghost cells of u are left to the halo exchange (initialised analytically
    here only so that validation can compare against them)."""
    y, iy = padded_axes(dom.row0, dom.ny, dom.dx, dom.global_n)
    x, ix = padded_axes(dom.col0, dom.nx, dom.dx, dom.global_n)
    Y, X = y[:, None], x[None, :]
    inside = iy[:, None] & ix[None, :]
    kappa = np.ascontiguousarray(kappa_fn(X, Y), dtype=np.float64)
    S = np.where(inside, source_fn(X, Y), 0.0)
    u_full = np.where(inside, u0_fn(X, Y), 0.0)
    u = np.zeros_like(u_full)
    u[1:-1, 1:-1] = u_full[1:-1, 1:-1]       # owned cells only; ghosts filled by exchange / Dirichlet
    return u, kappa, np.ascontiguousarray(S), u_full   # u_full: analytic padded field (validation)
