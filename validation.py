"""Numerical validation helpers."""
import json, math
import numpy as np
from mpi4py import MPI


def check_halo_exchange(solver, dom):
    """After one exchange, every ghost row/col must equal the ANALYTIC initial field at the neighbour's
    global coordinates (zero outside the global domain). Returns max abs error over the 4 ghost strips."""
    solver.reset()
    solver.exchange_only()
    got = solver.ghost_view()
    exp = solver.u_analytic
    ny, nx = dom.ny, dom.nx
    errs = [np.abs(got[0, 1:nx + 1] - exp[0, 1:nx + 1]).max(),
            np.abs(got[ny + 1, 1:nx + 1] - exp[ny + 1, 1:nx + 1]).max(),
            np.abs(got[1:ny + 1, 0] - exp[1:ny + 1, 0]).max(),
            np.abs(got[1:ny + 1, nx + 1] - exp[1:ny + 1, nx + 1]).max()]
    return float(max(errs))


def global_max(cart_comm, value):
    return float(cart_comm.allreduce(float(value), op=MPI.MAX))


def local_max_diff(a, b):
    return float(np.max(np.abs(a - b)))


def finite_everywhere(cart_comm, arr):
    return bool(cart_comm.allreduce(int(np.all(np.isfinite(arr))), op=MPI.MIN))


def reference_slice(ref_global, dom):
    r, c = dom.row0 - 1, dom.col0 - 1
    return ref_global[r:r + dom.ny, c:c + dom.nx]


def courant_ok(dt, dt_max):
    return dt < dt_max


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if (math.isnan(o) or math.isinf(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o
