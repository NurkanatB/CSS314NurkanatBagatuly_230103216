import pytest
from conftest import mpirun


def test_four_rank_cpu_halo_parity_and_reference():
    r = mpirun(4, ["cpu", 64, 12])
    assert r["ranks"] == 4 and r["aligned"] and r["shm_slots"] == 64
    assert r["halo"] == 0.0 and r["parity"] < 1e-12 and r["ref_diff"] < 1e-10


def test_single_rank_cpu():
    r = mpirun(1, ["cpu", 32, 8])
    assert r["ranks"] == 1 and r["halo"] == 0.0 and r["ref_diff"] < 1e-10


def test_cuda_kernels_under_numba_simulator_four_ranks():
    """FUNCTIONAL check of the GPU kernel logic via the Numba CUDA simulator. No GPU timings or PTX."""
    r = mpirun(4, ["gpu_sim", 32, 4], env_extra={"NUMBA_ENABLE_CUDASIM": "1"})
    assert r["halo"] == 0.0 and r["parity"] < 1e-12 and r["ref_diff"] < 1e-10
