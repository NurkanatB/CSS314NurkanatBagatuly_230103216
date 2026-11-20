"""TASK 1: Cartesian communicator, neighbours, GPU binding, node-shared window, INSTANCE_SEED."""
import hashlib
from dataclasses import dataclass, field
import numpy as np
from mpi4py import MPI
from config import GLOBAL_N, SHM_SLOTS
from fields import make_domain
import hardware_detection as hw


@dataclass
class HybridContext:
    comm: object
    cart_comm: object
    node_comm: object
    win: object
    shm_view: np.ndarray
    neighbors: dict
    domain: object
    env: dict
    mode: str
    instance_seed: int
    shm_alignment_ok: bool
    shared_gpu_access: object = None
    seed_inputs: dict = field(default_factory=dict)

    @property
    def rank(self):
        return self.cart_comm.Get_rank()

    def close(self):
        """Release MPI resources in the right order (window before its communicator)."""
        if self.win is not None:
            self.win.Free(); self.win = None
        for name in ("node_comm", "cart_comm"):
            c = getattr(self, name)
            if c is not None and c != MPI.COMM_NULL:
                c.Free()
            setattr(self, name, None)


def compute_instance_seed(github_user, cpu_signature, gpu_uuid) -> int:
    """Deterministic 64-bit seed from GitHub handle + CPU signature + GPU UUID."""
    blob = f"{github_user.strip()}::{cpu_signature}::{gpu_uuid or 'NO_GPU'}".encode()
    return int.from_bytes(hashlib.sha256(blob).digest()[:8], "little")


def init_hybrid_context(github_user, strict=True, global_n=GLOBAL_N, requested_mode="auto"):
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    if strict and size != 4:
        raise RuntimeError(f"Full benchmark requires exactly 4 MPI ranks (2x2 grid), got {size}. "
                           "Run: mpirun -np 4 python main.py ...")
    dims = [2, 2] if size == 4 else MPI.Compute_dims(size, 2)
    cart_comm = comm.Create_cart(dims, periods=[False, False], reorder=False)
    coords = cart_comm.Get_coords(cart_comm.Get_rank())
    up, down = cart_comm.Shift(0, 1)       # (source, dest) along rows
    left, right = cart_comm.Shift(1, 1)
    neighbors = dict(up=up, down=down, left=left, right=right)

    # environment (rank 0 inspects, everyone gets the same answer)
    env = comm.bcast(hw.detect_environment() if comm.Get_rank() == 0 else None, root=0)
    mode = hw.select_mode(requested_mode, env)
    shared_gpu = None
    if mode == "FULL_GPU":
        from numba import cuda
        cuda.select_device(0)
        shared_gpu = hw.check_shared_gpu_access(comm)

    # node-shared memory window: 64 uint64 slots, 64-byte aligned
    node_comm = comm.Split_type(MPI.COMM_TYPE_SHARED)
    nbytes = (SHM_SLOTS * 8 + 64) if node_comm.Get_rank() == 0 else 0
    win = MPI.Win.Allocate_shared(nbytes, 8, comm=node_comm)
    buf, _ = win.Shared_query(0)
    raw = np.frombuffer(buf, dtype=np.uint8)
    off = (-raw.ctypes.data) % 64
    shm_view = raw[off:off + SHM_SLOTS * 8].view(np.uint64)
    aligned = (shm_view.ctypes.data % 64 == 0) and len(set(node_comm.allgather(off))) == 1
    if node_comm.Get_rank() == 0:
        shm_view[:] = 0
    node_comm.Barrier()

    cpu_sig = f"{env['cpu_model']}|cores={env['cpu_cores']}|line={env['cpu_cache_line_bytes']}"
    seed = compute_instance_seed(github_user, cpu_sig, env["gpu_uuid"])
    return HybridContext(comm, cart_comm, node_comm, win, shm_view, neighbors,
                         make_domain(global_n, dims, coords), env, mode, seed, bool(aligned),
                         shared_gpu, dict(cpu_signature=cpu_sig, gpu_uuid=env["gpu_uuid"]))
