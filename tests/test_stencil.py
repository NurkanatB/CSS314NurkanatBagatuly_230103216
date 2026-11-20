import numpy as np
import config as C
from fields import make_domain, initialize_fields, kappa_fn
from stencil_cpu import stencil_region, serial_reference


def naive_step(u, kappa, S, dt, dx, lam):
    un = np.zeros_like(u)
    for i in range(1, u.shape[0] - 1):
        for j in range(1, u.shape[1] - 1):
            f = lambda a, b: 0.5 * (kappa[a] + kappa[b])
            flux = (f((i, j), (i, j + 1)) * (u[i, j + 1] - u[i, j]) - f((i, j), (i, j - 1)) * (u[i, j] - u[i, j - 1])
                    + f((i, j), (i - 1, j)) * (u[i - 1, j] - u[i, j]) - f((i, j), (i + 1, j)) * (u[i, j] - u[i + 1, j]))
            un[i, j] = u[i, j] + dt / dx ** 2 * flux + dt * (S[i, j] - lam * u[i, j])
    return un


def test_numba_stencil_matches_naive_python():
    dom = make_domain(16, (1, 1), (0, 0))
    u, kappa, S, _ = initialize_fields(dom)
    dt = C.dt_for(16)
    un = np.zeros_like(u)
    stencil_region(u, un, kappa, S, 1, 17, 1, 17, dt / dom.dx ** 2, dt, C.LAMBDA_DAMP)
    ref = naive_step(u, kappa, S, dt, dom.dx, C.LAMBDA_DAMP)
    assert np.max(np.abs(un[1:-1, 1:-1] - ref[1:-1, 1:-1])) < 1e-13


def test_kappa_positive_and_bounded():
    x = np.linspace(0, 1, 1001)
    k = kappa_fn(x[None, :], x[:, None])
    assert k.min() >= 0.5 - 1e-12 and k.max() <= C.KAPPA_MAX + 1e-12


def test_dt_satisfies_cfl():
    for n in (16, 512):
        assert C.dt_for(n) < C.dt_max_for(n)
    assert abs(C.dx_for(512) - 1 / 513) < 1e-18


def test_stable_and_finite_without_source_decays():
    # no source, no damping: pure diffusion with Dirichlet walls must not gain energy
    dom = make_domain(24, (1, 1), (0, 0))
    u, kappa, S, _ = initialize_fields(dom)
    S[:] = 0
    un = np.zeros_like(u)
    dt, e0 = C.dt_for(24), np.sum(u * u)
    for _ in range(200):
        stencil_region(u, un, kappa, S, 1, 25, 1, 25, dt / dom.dx ** 2, dt, 0.0)
        u, un = un, u
    assert np.all(np.isfinite(u)) and np.sum(u * u) <= e0 + 1e-12


def test_serial_reference_runs():
    r = serial_reference(16, 5, C.dt_for(16), C.LAMBDA_DAMP)
    assert r.shape == (16, 16) and np.all(np.isfinite(r))
