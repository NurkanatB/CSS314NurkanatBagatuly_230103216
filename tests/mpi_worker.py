"""Worker launched by mpirun from the tests. Prints one 'RESULT {json}' line on rank 0."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from mpi4py import MPI
import config as C
from mpi_context import init_hybrid_context
from stencil_cpu import CPUSolver, serial_reference
from validation import check_halo_exchange, global_max, local_max_diff, reference_slice

which = sys.argv[1]            # cpu | gpu_sim
n, steps = int(sys.argv[2]), int(sys.argv[3])
ctx = init_hybrid_context("pytest", strict=(MPI.COMM_WORLD.Get_size() == 4), global_n=n, requested_mode="cpu")
dom, cart = ctx.domain, ctx.cart_comm
dt, lam = C.dt_for(n), C.LAMBDA_DAMP
if which == "gpu_sim":
    from stencil_cuda import GPUSolver
    solver = GPUSolver(dom, cart, ctx.neighbors, dt, lam)
else:
    solver = CPUSolver(dom, cart, ctx.neighbors, dt, lam)
halo = global_max(cart, check_halo_exchange(solver, dom))
res = {}
for fn in ("step_serialized", "step_overlapped"):
    solver.reset()
    for _ in range(steps):
        getattr(solver, fn)()
    res[fn] = solver.interior()
ref = reference_slice(serial_reference(n, steps, dt, lam), dom)
out = dict(halo=halo, parity=global_max(cart, local_max_diff(res["step_serialized"], res["step_overlapped"])),
           ref_diff=global_max(cart, max(local_max_diff(res[k], ref) for k in res)),
           ranks=cart.Get_size(), aligned=ctx.shm_alignment_ok, shm_bytes=int(ctx.shm_view.nbytes),
           shm_slots=int(ctx.shm_view.size), sizes_ok=bool(solver.interior().shape == (dom.ny, dom.nx)))
ctx.close()
if MPI.COMM_WORLD.Get_rank() == 0:
    print("RESULT " + json.dumps(out))
