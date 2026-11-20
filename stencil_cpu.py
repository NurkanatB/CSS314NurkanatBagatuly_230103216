"""CPU (NumPy + Numba JIT) heterogeneous-diffusion stencil and CPU-compatibility solver."""
import numpy as np
from numba import njit
from fields import initialize_fields
from halo_exchange import HaloExchanger, pack_halos_cpu, unpack_halos_cpu


@njit(cache=False)
def stencil_region(u, un, kappa, S, r0, r1, c0, c1, coef, dt, lam):
    """un[i,j] = u + dt/dx^2 * div(kappa grad u) + dt*(S - lam*u) on rows [r0,r1) x cols [c0,c1).
    Face diffusivity = arithmetic mean of the two adjacent cells (conservative form)."""
    for i in range(r0, r1):
        for j in range(c0, c1):
            uc = u[i, j]
            kc = kappa[i, j]
            ke = 0.5 * (kc + kappa[i, j + 1])
            kw = 0.5 * (kc + kappa[i, j - 1])
            kn = 0.5 * (kc + kappa[i - 1, j])
            ks = 0.5 * (kc + kappa[i + 1, j])
            flux = (ke * (u[i, j + 1] - uc) - kw * (uc - u[i, j - 1])
                    + kn * (u[i - 1, j] - uc) - ks * (uc - u[i + 1, j]))
            un[i, j] = uc + coef * flux + dt * (S[i, j] - lam * uc)


def energy_local(u_interior, dx):
    return float(np.sum(u_interior * u_interior) * dx * dx)


class CPUSolver:
    """Same pipeline structure as the GPU solver; used in CPU Compatibility Mode and as reference."""
    name = "cpu"

    def __init__(self, dom, cart_comm, neighbors, dt, lam):
        self.dom, self.dt, self.lam = dom, dt, lam
        self.coef = dt / (dom.dx * dom.dx)
        self.ex = HaloExchanger(cart_comm, neighbors, dom.ny, dom.nx, np.zeros)
        self.kappa = self.S = None
        self.reset()

    def reset(self):
        u, kappa, S, self.u_analytic = initialize_fields(self.dom)
        self.u, self.un, self.kappa, self.S = u, np.zeros_like(u), kappa, S

    # -- helpers ---------------------------------------------------------
    def _exchange_blocking(self):
        pack_halos_cpu(self.u, self.ex, self.dom.ny, self.dom.nx)
        self.ex.post_recvs(); self.ex.post_sends(); self.ex.wait()
        unpack_halos_cpu(self.u, self.ex, self.dom.ny, self.dom.nx)

    def exchange_only(self):
        self._exchange_blocking()

    def _swap(self):
        self.u, self.un = self.un, self.u

    # -- steps -----------------------------------------------------------
    def step_serialized(self):
        d = self.dom
        self._exchange_blocking()
        stencil_region(self.u, self.un, self.kappa, self.S, 1, d.ny + 1, 1, d.nx + 1,
                       self.coef, self.dt, self.lam)
        self._swap()

    def step_overlapped(self):
        d, ny, nx = self.dom, self.dom.ny, self.dom.nx
        args = (self.u, self.un, self.kappa, self.S)
        c = (self.coef, self.dt, self.lam)
        pack_halos_cpu(self.u, self.ex, ny, nx)
        self.ex.post_recvs(); self.ex.post_sends()
        stencil_region(*args, 2, ny, 2, nx, *c)              # deep interior [2..ny-1]^2 (0-based padded idx)
        self.ex.wait()
        unpack_halos_cpu(self.u, self.ex, ny, nx)
        stencil_region(*args, 1, 2, 1, nx + 1, *c)           # top strip
        stencil_region(*args, ny, ny + 1, 1, nx + 1, *c)     # bottom strip
        stencil_region(*args, 2, ny, 1, 2, *c)               # left strip
        stencil_region(*args, 2, ny, nx, nx + 1, *c)         # right strip
        self._swap()

    # -- data access -----------------------------------------------------
    def interior(self):
        return self.u[1:-1, 1:-1].copy()

    def energy(self):
        return energy_local(self.u[1:-1, 1:-1], self.dom.dx)

    def ghost_view(self):
        return self.u

    def sync(self):
        pass

    def kappa_max_local(self):
        return float(self.kappa[1:-1, 1:-1].max())


def serial_reference(global_n, steps, dt, lam):
    """Independent single-process reference on the full global grid (validation only;
    it never communicates and is NOT used by the distributed solver)."""
    from mpi4py import MPI
    from fields import make_domain
    dom = make_domain(global_n, (1, 1), (0, 0))
    u, kappa, S, _ = initialize_fields(dom)
    un = np.zeros_like(u)
    coef = dt / (dom.dx * dom.dx)
    for _ in range(steps):
        stencil_region(u, un, kappa, S, 1, dom.ny + 1, 1, dom.nx + 1, coef, dt, lam)
        u, un = un, u
    return u[1:-1, 1:-1].copy()
