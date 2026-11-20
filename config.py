"""Central constants for the hybrid MPI-CUDA stencil + cache-coherency lab."""
import math

TILE_DIM = 16
SHARED_DIM = TILE_DIM + 2          # 18x18 shared-memory tile
GLOBAL_N = 512                     # global interior cells per dimension
STENCIL_STEPS = 300
ENERGY_STEPS = (0, 100, 200, 300)
SHM_ITERS = 40_000_000
SHM_SLOTS = 64                     # uint64 slots in the MPI-3 shared window
STRIDES = (1, 8, 16)               # 8 B, 64 B, 128 B spacing
LAMBDA_DAMP = 0.15                 # linear damping  -lambda*u
KAPPA_MAX = 1.5                    # analytic bound of kappa(x,y) = 1 + 0.5 sin(2 pi x) sin(2 pi y)
DT_SAFETY = 0.8                    # dt = DT_SAFETY * dt_max
PARITY_TOL = 1e-12                 # serialized vs overlapped
REFERENCE_TOL = 1e-10              # distributed vs serial CPU reference (FMA may differ on GPU)
PLACEHOLDER_USER = "REPLACE_WITH_YOUR_GITHUB_USERNAME"

# Message tags (direction the data travels from the sender's point of view)
TAG_TO_UP, TAG_TO_DOWN, TAG_TO_LEFT, TAG_TO_RIGHT = 10, 11, 12, 13


def dx_for(global_n: int = GLOBAL_N) -> float:
    """Grid spacing: global_n interior cells + 2 Dirichlet boundary nodes on [0,1]."""
    return 1.0 / (global_n + 1)


def dt_max_for(global_n: int = GLOBAL_N, kappa_max: float = KAPPA_MAX) -> float:
    dx = dx_for(global_n)
    return dx * dx / (4.0 * kappa_max)


def dt_for(global_n: int = GLOBAL_N) -> float:
    return DT_SAFETY * dt_max_for(global_n)
