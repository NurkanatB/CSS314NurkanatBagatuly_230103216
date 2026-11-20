# Hybrid MPI-CUDA Distributed Stencil & Cross-Tier Cache-Line Coherency

## Project Overview

Solo systems-engineering lab (instructor: Sufyan bin Uzayr). A 4-rank hybrid solver: a 2x2 Cartesian MPI + CUDA 2-D heterogeneous-diffusion stencil, plus a node-local MPI-3 shared-memory false-sharing benchmark, with PTX and LLVM IR audits and a JSON telemetry manifest.

## Honest Status of This Repository

This repository snapshot was developed and executed in an environment with 1 vCPU and no NVIDIA GPU. Therefore, the committed results are from CPU_COMPATIBILITY mode.

All GPU code (`stencil_cuda.py`) is implemented and its logic was verified using the Numba CUDA simulator. However, real GPU execution, GPU timing, PTX count, and GPU UUID have not yet been obtained. These are marked as NOT_EXECUTED in the manifest.

The cache benchmark ran on one core, so false sharing could not manifest. A real multi-core and GPU execution is recommended before final submission.

## Architecture

| Tier | Mechanism | Files |
|---|---|---|
| 1 MPI grid | Non-periodic 2x2 Create_cart, Shift neighbours, shared-memory communicator | mpi_context.py |
| 2 Halo + tile kernels | Pack/unpack kernels, 16x16 CUDA blocks, shared-memory tile | stencil_cuda.py |
| 3 Dual stream | Interior computation overlaps communication and boundary processing | stencil_cuda.py, halo_exchange.py |
| 4 Shared window | MPI shared-memory accumulation and cache-line benchmark | cache_coherency.py |
| Audits | PTX inspection and LLVM IR inspection | assembly_audit.py |

CPU Compatibility Mode (`stencil_cpu.py`) runs the same pipeline structure using NumPy and Numba.

## Numerical Scheme

- Unit square domain.
- Dirichlet boundary condition: u = 0.
- 512x512 interior nodes.
- Heterogeneous diffusion coefficient:

`kappa(x,y) = 1 + 0.5 sin(2 pi x) sin(2 pi y)`

- Reaction coefficient: lambda = 0.15.
- Gaussian source amplitude: 500.
- Initial Gaussian field centered at (0.35, 0.6).

The solver uses an explicit Euler scheme with a conservative heterogeneous diffusion discretization.

## Project Structure

- `main.py` - entry point
- `hybrid_mpi_cuda_cache.py` - orchestrator and public API
- `config.py` - configuration
- `hardware_detection.py` - hardware detection
- `fields.py` - field generation
- `stencil_cpu.py` - CPU implementation
- `stencil_cuda.py` - CUDA implementation
- `mpi_context.py` - MPI context
- `halo_exchange.py` - halo exchange
- `cache_coherency.py` - cache coherency benchmark
- `assembly_audit.py` - assembly inspection
- `validation.py` - validation
- `manifest.py` - manifest generation
- `generate_analytical_answers.py` - analytical answer generation
- `tests/` - automated tests
- `results/` - benchmark and audit results
- `hybrid_lab_manifest.json` - experiment manifest
- `ANALYTICAL_ANSWERS.md` - analytical answers

## Running

Linux / WSL2 is recommended.

Install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run four MPI ranks:

```bash
mpirun -np 4 python main.py --github-user YOUR_HANDLE
```

CPU compatibility mode:

```bash
mpirun -np 4 python main.py --github-user YOUR_HANDLE --mode cpu
```

GPU mode:

```bash
mpirun -np 4 python main.py --github-user YOUR_HANDLE --mode gpu
```

Generate analytical answers:

```bash
python generate_analytical_answers.py
```

## Testing

Run:

```bash
python -m pytest -q tests
```

The tests cover stencil calculations, CFL stability, energy stability, halo exchange, MPI parity, CUDA simulator functionality, deterministic seeds, LLVM audits, and manifest validation.

## Committed Results

The committed run was performed in CPU_COMPATIBILITY mode with one logical CPU core.

| Quantity | Value |
|---|---|
| Mode | CPU_COMPATIBILITY |
| Serialized / overlapped, 300 steps | 455.1 ms / 506.4 ms |
| Maximum difference | 0.0e+00 |
| Halo error | 0.0e+00 |
| PTX audit | NOT_EXECUTED |
| LLVM audit | PASS |
| Validation | PASS_CPU_COMPATIBILITY_GPU_TESTS_NOT_EXECUTED |

## Additional Practicum: Memory Hierarchy, Contention and Scaling

The repository also contains findings from a memory hierarchy and scaling practicum.

### Hardware

- CPU: AMD Ryzen 5 4600H
- 6 physical cores / 12 threads
- 32 KB L1D and 512 KB L2 per core
- 8 MB shared L3 cache
- 64-byte cache lines
- 8 GB DDR4-3200 memory module

### Bottleneck Findings

Strided reads cost approximately 1.9–2.9 ns per element at strides 1–4 and 4.7–7.1 ns at strides greater than or equal to 8.

The interchanged i-k-j loop was approximately 6.5 times faster than i-j-k (0.061 s versus 0.397 s).

For false sharing, unpadded counters took 1.62 seconds at P = 4 versus 0.92 seconds at P = 1. Padded counters remained approximately flat at 0.91 seconds, while privatized counters were fastest at 0.19 seconds.

The stencil is memory-bandwidth bound. Strong-scaling speedup plateaus around 1.63x at P = 4, while weak-scaling throughput reaches approximately 1.59x at P = 6.

The arithmetic intensity of 0.31 FLOP/byte is significantly below the estimated ridge point of 11.25 FLOP/byte.

## Limitations

- No real GPU execution has been performed.
- GPU timings and PTX audit counts remain NOT_EXECUTED.
- The CUDA simulator verifies functionality but does not provide real GPU performance measurements.
- Cache benchmark results require a multi-core environment for meaningful false-sharing measurements.
- Performance results depend on the hardware and execution environment.

## Conclusion

This project demonstrates hybrid MPI-CUDA programming, distributed stencil computation, halo exchange, shared-memory communication, cache-line coherency analysis, and low-level assembly auditing.

Further GPU and multi-core experiments are required to validate hardware-specific performance claims.
