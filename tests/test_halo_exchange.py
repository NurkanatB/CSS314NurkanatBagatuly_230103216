import numpy as np
from halo_exchange import pack_halos_cpu, unpack_halos_cpu, HaloExchanger
from mpi4py import MPI


def test_pack_unpack_roundtrip_single_rank():
    ny, nx = 6, 5
    u = np.arange((ny + 2) * (nx + 2), dtype=np.float64).reshape(ny + 2, nx + 2)
    nb = dict(up=MPI.PROC_NULL, down=MPI.PROC_NULL, left=MPI.PROC_NULL, right=MPI.PROC_NULL)
    ex = HaloExchanger(MPI.COMM_WORLD, nb, ny, nx, np.zeros)
    pack_halos_cpu(u, ex, ny, nx)
    assert np.array_equal(ex.send_left, u[1:ny + 1, 1]) and np.array_equal(ex.send_right, u[1:ny + 1, nx])
    assert np.array_equal(ex.send_top, u[1, 1:nx + 1]) and np.array_equal(ex.send_bottom, u[ny, 1:nx + 1])
    assert ex.send_left.flags["C_CONTIGUOUS"]
    ex.post_recvs(); ex.post_sends(); ex.wait()
    unpack_halos_cpu(u, ex, ny, nx)                         # no neighbours -> Dirichlet zeros in ghosts
    assert np.all(u[0, 1:nx + 1] == 0) and np.all(u[1:ny + 1, nx + 1] == 0)
