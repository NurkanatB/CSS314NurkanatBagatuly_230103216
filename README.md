# Hybrid MPI-CUDA Distributed Stencil & Cross-Tier Cache-Line Coherency (Python)

Solo systems-engineering lab (instructor: Sufyan bin Uzayr). A 4-rank hybrid solver: a 2x2 Cartesian MPI + CUDA 2-D heterogeneous-diffusion stencil, plus a node-local MPI-3 shared-memory false-sharing benchmark, with PTX and LLVM IR audits and a JSON telemetry manifest.

> **Honest status of this repository snapshot.** It was developed and executed in a sandbox with **1 vCPU and no NVIDIA GPU**, so the committed results are from **CPU_COMPATIBILITY mode**. All GPU code (`stencil_cuda.py`) is written and its *logic* was verified with the Numba CUDA simulator (functional only), but **no real-GPU execution, GPU timing, PTX count or GPU UUID exists yet** - these are `NOT_EXECUTED` in the manifest. The cache benchmark ran on 1 core, so false sharing could not manifest. Re-run on a T4 (Colab) / multi-core host before submitting, with your real GitHub handle.

## Architecture
| Tier | Mechanism | Files |
|---|---|---|
| 1 MPI grid | non-periodic 2x2 `Create_cart`, `Shift` neighbours, `COMM_TYPE_SHARED` node comm, 64-slot `uint64` `Win.Allocate_shared` (64 B aligned, verified) | `mpi_context.py` |
| 2 Halo + tile kernels | `pack_halos_kernel`/`unpack_halos_kernel` (1-D buffers, ghosts 0 and 257), 16x16 block with 18x18 `cuda.shared.array` tile + `syncthreads` | `stencil_cuda.py` |
| 3 Dual stream | `stream_interior` (deep interior [2..255]^2) overlaps pinned D2H, `Isend/Irecv`, H2D on `stream_boundary`; then 4 border strips; serialized mode for comparison | `stencil_cuda.py`, `halo_exchange.py` |
| 4 Shared window | `host_shm_accumulate` (`@njit(nogil=True)`, 40 M RMW/rank, stride 1/8/16) | `cache_coherency.py` |
| Audits | PTX via `inspect_asm()`; LLVM IR via `inspect_llvm()` | `assembly_audit.py` |

CPU Compatibility Mode (`stencil_cpu.py`) runs the *same* pipeline structure (pack, post Irecv/Isend, deep interior, wait, unpack, border strips) with NumPy/Numba, preserving the mathematics.

## Numerical scheme
Unit square, Dirichlet `u = 0` on the boundary, 512x512 interior nodes, `dx = 1/513`. Cell (i,j) update (conservative, explicit Euler):

`u' = u + dt/dx^2 * [ k_e (u_E-u) - k_w (u-u_W) + k_n (u_N-u) - k_s (u-u_S) ] + dt (S - lambda u)`

face coefficient `k_f` = arithmetic mean of the two adjacent cell values of `kappa(x,y) = 1 + 0.5 sin(2 pi x) sin(2 pi y)` (range [0.5, 1.5], positive, `kappa_max = 1.5`), `lambda = 0.15`, `S` = Gaussian source (amplitude 500 at (0.7, 0.3)), initial `u0` = Gaussian at (0.35, 0.6). Stability: `dt_max = dx^2/(4 kappa_max) = 6.333e-7`; `dt = 0.8 dt_max`. Fields are evaluated from **global coordinates** per rank (kappa also in ghost cells, so it is never exchanged); no global field array is allocated or gathered in the distributed solver. A separate serial reference (each rank independently, no communication) is used only for validation. Global energy `E = dx^2 sum u^2` via `cart_comm.allreduce`.

Cache benchmark: loads/stores of `shm_view[idx]` are kept in memory every iteration with an empty inline-asm *memory clobber* intrinsic (`compiler_barrier`), because Numba has no `volatile`. The LLVM audit compares it with a control kernel without the barrier (there LLVM hoists the load before the loop and the store after it).

## Project structure
`main.py` entry - `hybrid_mpi_cuda_cache.py` orchestrator + public API re-exports - `config.py` - `hardware_detection.py` - `fields.py` - `stencil_cpu.py` - `stencil_cuda.py` - `mpi_context.py` - `halo_exchange.py` - `cache_coherency.py` - `assembly_audit.py` - `validation.py` - `manifest.py` - `generate_analytical_answers.py` - `tests/` - `results/{benchmark_results,audit_results}.json`, `results/execution_log.txt` - `hybrid_lab_manifest.json` - `ANALYTICAL_ANSWERS.md`.
(The handout asks you to push `hybrid_mpi_cuda_cache.py` + a notebook + the manifest; this project is multi-module, so for the notebook either copy the modules next to it and `%run`/`import`, or ask for a single-file flattening.)

## Running
Linux / WSL2 (recommended; native Windows has no supported OpenMPI + Numba-CUDA combination - use WSL2 Ubuntu with the NVIDIA WSL driver, Windows MS-MPI works for CPU mode only and is untested here):
```bash
sudo apt install openmpi-bin libopenmpi-dev          # Linux/WSL2
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
mpirun -np 4 python main.py --github-user YOUR_HANDLE                 # auto: GPU if a real CUDA device exists
mpirun -np 4 python main.py --github-user YOUR_HANDLE --mode gpu      # force GPU (error if unavailable)
mpirun -np 4 python main.py --github-user YOUR_HANDLE --mode cpu      # CPU compatibility mode
python generate_analytical_answers.py                                  # refresh ANALYTICAL_ANSWERS.md
```
Add `--allow-run-as-root --oversubscribe` to `mpirun` in Colab/containers or on hosts with < 4 cores. Windows PowerShell (CPU mode with MS-MPI): `python -m venv .venv; .venv\Scripts\activate; pip install -r requirements.txt; mpiexec -n 4 python main.py --github-user YOUR_HANDLE --mode cpu`.

**PyCharm:** Settings > Project > Python Interpreter > Add > Virtualenv (new `.venv`), then open a terminal in the project and `pip install -r requirements.txt`. Create *Run/Debug Configuration > Python*: script `main.py`, parameters `--github-user YOUR_HANDLE`. PyCharm cannot launch several MPI ranks from a plain Python configuration, so either run the `mpirun` command above in the PyCharm terminal, or create a *Shell Script* configuration with that command (WSL2: use a WSL interpreter). Results appear in `results/` and `hybrid_lab_manifest.json`.

## Testing
`python -m pytest -q tests` - 15 tests: numba stencil vs naive Python, CFL, energy stability, pack/unpack, 1- and 4-rank halo/parity/reference checks (skipped if `mpirun` is missing), CUDA kernels under the Numba CUDA simulator (functional only), seed determinism, LLVM audit counts, manifest schema.

## Results of the committed run (CPU_COMPATIBILITY, 1 vCPU, 4 ranks time-sliced)
| quantity | value |
|---|---|
| mode | CPU_COMPATIBILITY (Intel(R) Xeon(R) Processor @ 2.10GHz, 1 logical core, line 64 B) |
| serialized / overlapped, 300 steps | 455.1 ms / 506.4 ms (ratio 0.899; no overlap benefit shown) |
| max_diff serialized vs overlapped | 0.0e+00 (tol 1e-12) |
| max diff vs serial reference | 0.0e+00 |
| halo error | 0.0e+00 |
| dt / dt_max | 5.0665e-07 / 6.3331e-07 (0.80) |
| energy @0/100/200/300 | 2.010619298e-02 / 1.985406420e-02 / 1.961799578e-02 / 1.939741820e-02 |
| stride 1 / 8 / 16 latency | 344.3 / 351.5 / 356.4 ms (no false-sharing effect: single core) |
| slowdown s1/s8 ; s8/s16 | 0.980 ; 0.986 |
| PTX audit | NOT_EXECUTED |
| LLVM audit (barrier kernel) | load i64 = 1, store i64 = 1, memory barrier = 1 |
| validation | PASS_CPU_COMPATIBILITY_GPU_TESTS_NOT_EXECUTED |

## Limitations
* No real GPU run: GPU timings, PTX counts (`st.shared.f64`, `ld.shared.f64`, `bar.sync`), GPU UUID and shared-GPU access are `NOT_EXECUTED`; `submittable` is `false` in the manifest until run on a GPU with a real handle.
* The simulator verifies kernel logic only; CPU-vs-GPU differences on hardware may reach ~1e-16 relative because of FMA contraction (reference tolerance 1e-10; the serialized-vs-overlapped check uses the lab's 1e-12 and should be bit-identical because both modes execute the same kernel arithmetic).
* Only `u` is staged in the shared tile; `kappa` is read from global memory (read-only, cached).
* Overlap is only claimed if `gpu_serialized_ms / gpu_overlapped_ms > 1` in a real run.
* Cache-benchmark results need >= 4 physical cores; hyper-threads/VMs can blur the effect.
