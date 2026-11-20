"""TASKS 2-3: GPU halo pack/unpack kernels, shared-memory tiled stencil, dual-stream pipeline.

Requires a real NVIDIA GPU (or NUMBA_ENABLE_CUDASIM=1 for functional-only testing; the simulator
gives NO timings and NO PTX)."""
import numpy as np
from numba import cuda, float64
from config import TILE_DIM, SHARED_DIM
from fields import initialize_fields
from halo_exchange import HaloExchanger

_TILE_ELEMS = SHARED_DIM * SHARED_DIM      # 324 elements loaded by 256 threads


@cuda.jit
def pack_halos_kernel(u, top, bottom, left, right, ny, nx):
    """Gather owned boundary strips into contiguous 1-D buffers (columns are strided in u)."""
    t = cuda.grid(1)
    if t < nx:
        top[t] = u[1, 1 + t]
        bottom[t] = u[ny, 1 + t]
    if t < ny:
        left[t] = u[1 + t, 1]
        right[t] = u[1 + t, nx]


@cuda.jit
def unpack_halos_kernel(u, rtop, rbottom, rleft, rright, ny, nx):
    """Scatter received 1-D buffers into ghost indices 0 and ny+1 / nx+1 (= 257 for 256x256)."""
    t = cuda.grid(1)
    if t < nx:
        u[0, 1 + t] = rtop[t]
        u[ny + 1, 1 + t] = rbottom[t]
    if t < ny:
        u[1 + t, 0] = rleft[t]
        u[1 + t, nx + 1] = rright[t]


@cuda.jit
def tiled_stencil_kernel(u, un, kappa, S, r0, c0, nr, nc, coef, dt, lam):
    """16x16 thread block updates cells [r0, r0+nr) x [c0, c0+nc); u is staged in an 18x18 shared tile
    (16x16 + one-cell halo). All 256 threads take part in the load and in syncthreads."""
    tile = cuda.shared.array(shape=(SHARED_DIM, SHARED_DIM), dtype=float64)
    tx = cuda.threadIdx.x
    ty = cuda.threadIdx.y
    bi = r0 + cuda.blockIdx.y * TILE_DIM        # block origin (padded row index)
    bj = c0 + cuda.blockIdx.x * TILE_DIM
    lin = ty * TILE_DIM + tx
    while lin < _TILE_ELEMS:
        tr = lin // SHARED_DIM
        tc = lin % SHARED_DIM
        gr = bi - 1 + tr
        gc = bj - 1 + tc
        if gr >= 0 and gr < u.shape[0] and gc >= 0 and gc < u.shape[1]:
            tile[tr, tc] = u[gr, gc]
        else:
            tile[tr, tc] = 0.0
        lin += TILE_DIM * TILE_DIM
    cuda.syncthreads()                           # RAW barrier: tile fully written before any read
    i = bi + ty
    j = bj + tx
    if i < r0 + nr and j < c0 + nc:
        uc = tile[ty + 1, tx + 1]
        kc = kappa[i, j]
        ke = 0.5 * (kc + kappa[i, j + 1])
        kw = 0.5 * (kc + kappa[i, j - 1])
        kn = 0.5 * (kc + kappa[i - 1, j])
        ks = 0.5 * (kc + kappa[i + 1, j])
        flux = (ke * (tile[ty + 1, tx + 2] - uc) - kw * (uc - tile[ty + 1, tx])
                + kn * (tile[ty, tx + 1] - uc) - ks * (uc - tile[ty + 2, tx + 1]))
        un[i, j] = uc + coef * flux + dt * (S[i, j] - lam * uc)


def initialize_fields_gpu(dom):
    u, kappa, S, u_analytic = initialize_fields(dom)
    return cuda.to_device(u), cuda.to_device(kappa), cuda.to_device(S), u_analytic


class GPUSolver:
    name = "gpu"

    def __init__(self, dom, cart_comm, neighbors, dt, lam):
        self.dom, self.dt, self.lam = dom, dt, lam
        self.coef = dt / (dom.dx * dom.dx)
        ny, nx = dom.ny, dom.nx
        self.stream_interior = cuda.stream()
        self.stream_boundary = cuda.stream()
        self.ex = HaloExchanger(cart_comm, neighbors, ny, nx, cuda.pinned_array)   # pinned host buffers
        mk = lambda n: cuda.device_array(n, dtype=np.float64)
        self.d_send = dict(top=mk(nx), bottom=mk(nx), left=mk(ny), right=mk(ny))
        self.d_recv = dict(top=mk(nx), bottom=mk(nx), left=mk(ny), right=mk(ny))
        self.pack_blocks = ((max(ny, nx) + 255) // 256, 256)
        self.reset()

    def reset(self):
        self.d_u, self.d_kappa, self.d_S, self.u_analytic = initialize_fields_gpu(self.dom)
        self.d_un = cuda.device_array_like(self.d_u)
        self.d_un.copy_to_device(np.zeros(self.dom.padded_shape))
        cuda.synchronize()

    # -- kernel launch helpers --------------------------------------------
    def _stencil(self, r0, c0, nr, nc, stream):
        if nr <= 0 or nc <= 0:
            return
        grid = ((nc + TILE_DIM - 1) // TILE_DIM, (nr + TILE_DIM - 1) // TILE_DIM)
        tiled_stencil_kernel[grid, (TILE_DIM, TILE_DIM), stream](
            self.d_u, self.d_un, self.d_kappa, self.d_S, r0, c0, nr, nc, self.coef, self.dt, self.lam)

    def _pack_and_d2h(self, s):
        ny, nx, e, d = self.dom.ny, self.dom.nx, self.ex, self.d_send
        g, b = self.pack_blocks
        pack_halos_kernel[g, b, s](self.d_u, d["top"], d["bottom"], d["left"], d["right"], ny, nx)
        d["top"].copy_to_host(e.send_top, stream=s)
        d["bottom"].copy_to_host(e.send_bottom, stream=s)
        d["left"].copy_to_host(e.send_left, stream=s)
        d["right"].copy_to_host(e.send_right, stream=s)

    def _h2d_and_unpack(self, s):
        ny, nx, e, d = self.dom.ny, self.dom.nx, self.ex, self.d_recv
        d["top"].copy_to_device(e.recv_top, stream=s)
        d["bottom"].copy_to_device(e.recv_bottom, stream=s)
        d["left"].copy_to_device(e.recv_left, stream=s)
        d["right"].copy_to_device(e.recv_right, stream=s)
        g, b = self.pack_blocks
        unpack_halos_kernel[g, b, s](self.d_u, d["top"], d["bottom"], d["left"], d["right"], ny, nx)

    def _swap(self):
        self.d_u, self.d_un = self.d_un, self.d_u

    def exchange_only(self):
        s = self.stream_boundary
        self._pack_and_d2h(s); s.synchronize()
        self.ex.post_recvs(); self.ex.post_sends(); self.ex.wait()
        self._h2d_and_unpack(s); s.synchronize()

    # -- steps -----------------------------------------------------------
    def step_serialized(self):
        ny, nx, s = self.dom.ny, self.dom.nx, self.stream_boundary
        self.exchange_only()                              # pack -> D2H -> MPI -> H2D -> unpack, all finished
        self._stencil(1, 1, ny, nx, s)                    # then the whole domain
        s.synchronize()
        self._swap()

    def step_overlapped(self):
        ny, nx = self.dom.ny, self.dom.nx
        si, sb = self.stream_interior, self.stream_boundary
        self.ex.post_recvs()                              # 1. non-blocking receives first
        self._stencil(2, 2, ny - 2, nx - 2, si)           # 2. deep interior [2..ny-1]^2 on stream_interior (async)
        self._pack_and_d2h(sb); sb.synchronize()          # 3. pack + D2H on stream_boundary
        self.ex.post_sends()                              # 4. non-blocking sends from pinned buffers
        self.ex.wait()                                    # 5. Waitall (interior kernel still running on GPU)
        self._h2d_and_unpack(sb)                          # 6. H2D + unpack ghosts
        self._stencil(1, 1, 1, nx, sb)                    # 7. four outer border strips
        self._stencil(ny, 1, 1, nx, sb)
        self._stencil(2, 1, ny - 2, 1, sb)
        self._stencil(2, nx, ny - 2, 1, sb)
        sb.synchronize(); si.synchronize()                # 8. join both streams before the buffer swap
        self._swap()

    # -- data access -----------------------------------------------------
    def interior(self):
        return self.d_u.copy_to_host()[1:-1, 1:-1].copy()

    def energy(self):
        v = self.interior()
        return float(np.sum(v * v) * self.dom.dx * self.dom.dx)

    def ghost_view(self):
        return self.d_u.copy_to_host()

    def sync(self):
        cuda.synchronize()

    def kappa_max_local(self):
        return float(self.d_kappa.copy_to_host()[1:-1, 1:-1].max())
