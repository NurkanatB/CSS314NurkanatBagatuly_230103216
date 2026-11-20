# Analytical & Forensic Engineering Responses

> **Execution mode: CPU_COMPATIBILITY.** No usable NVIDIA GPU was present. GPU timings, PTX counts and the GPU UUID are NOT_EXECUTED (never fabricated). GPU-related answers give theory and mark the experimental result as *pending*; re-run `mpirun -np 4 python main.py --github-user <you> --mode gpu` on a T4 and regenerate.

Source telemetry: `hybrid_lab_manifest.json` (timestamp 2026-11-20T10:09:18.562566+00:00, mode CPU_COMPATIBILITY,
INSTANCE_SEED 0xda25f2ecb0f7e3fd).

## Q1 - GPU coalescing vs CPU cache-line granularity

Local interior 256x256, padded row stride = 258 x 8 B = **2064 B**. A halo column holds 256 doubles = **2048 B** of useful data.

* **Host CPU (64 B line = 8 doubles):** reading column `u[1:257, 1]` touches 256 different lines (stride 2064 B > 64 B): 256 x 64 B = **16384 B** moved for 2048 B used (**8x**, 12.5 % efficiency). A contiguous row of 256 doubles needs only 32 lines.
* **GPU L2 (32 B sectors, 4 per 128 B L1 line):** a warp reading the strided column issues one sector per lane, 256 sectors = **8192 B** for 2048 B used (**4x**, 25 % efficiency); if whole 128 B L1 lines were filled it would be 32768 B (16x). The contiguous row/packed buffer needs 64 sectors (16 L1 lines): 100 % efficiency.
* **Effect of `pack_halos_kernel`:** the strided gather happens once on-device (one strided pass over 256 sectors, absorbed by L2/DRAM bandwidth that is ~an order of magnitude above PCIe). What crosses PCIe is a single contiguous 2048 B buffer per side instead of 256 isolated 8 B elements. Per step and rank the traffic is 8192 B D2H plus 8192 B H2D (4 buffers each way). Upper bound of sector traffic avoided per strided column if the column were moved sector-granularly: 6144 B (75 % of the sector traffic); for both strided columns 12288 B per step. This is an analytical model from the implemented dimensions, not a measured PCIe counter.

## Q2 - Shared-memory tile synchronisation and PTX audit

PTX audit status: **NOT_EXECUTED**. Counts from `tiled_stencil_kernel.inspect_asm()` (whole-token matches):

| instruction | count |
|---|---|
| st.shared.f64 | NOT_EXECUTED (pending GPU run) |
| ld.shared.f64 | NOT_EXECUTED (pending GPU run) |
| bar.sync | NOT_EXECUTED (pending GPU run) |

No PTX exists without a compiled GPU kernel; reporting zero would be fabrication, so the counts are pending. Static expectation for the source: the 324-element tile load loop contains one shared store, the update reads five tile cells (centre + 4 neighbours) and there is one `cuda.syncthreads()` -> one `bar.sync 0`. The compiler may unroll the tile-load loop or merge accesses, so static counts need not equal the source-level counts.

**Hazard without `cuda.syncthreads()`:** a 16x16 block is 8 warps of 32 threads. The 18x18 tile (324 elements) is filled cooperatively by all 256 threads (each thread loads 1-2 elements) and each thread then reads neighbours (`tile[ty+1][tx]`, `tile[ty+1][tx+2]`, `tile[ty][tx+1]`, `tile[ty+2][tx+1]`) written by *other* warps, in particular the halo ring and the rows owned by neighbouring warps. Warps are scheduled independently, so a fast warp can read a neighbour element before the slow warp has stored it: a **Read-After-Write** race returning stale/uninitialised shared memory, i.e. non-deterministic wrong results. The barrier also protects the tile against a Write-After-Read overwrite if the block were to reuse it.

## Q3 - Dual-stream compute/communication overlap on shared GPU silicon

Measured: `gpu_serialized_ms` = **NOT_EXECUTED**, `gpu_overlapped_ms` = **NOT_EXECUTED**.
(GPU result pending.) The CPU-compatibility pipeline (same structure, no streams) measured serialized = 299.833 ms and overlapped = 278.536 ms for 300 steps, ratio serialized/overlapped = 1.076. Overlap was **not demonstrated** here: with 12 core(s) the ranks and the MPI progress compete for the same CPU and a value below 1 simply means extra bookkeeping cost.

Do not read any overlap benefit into these numbers unless the ratio exceeds 1 on repeated runs.

*Four processes on one GPU:* without CUDA MPS each process owns its own context and the GPU time-slices between contexts; kernels from different ranks do not run concurrently, and the copy engines / the single PCIe link are shared, so the four ranks' D2H/H2D halo copies queue behind one another and behind other ranks' kernels. The pipeline's overlap (interior kernel vs boundary copies) therefore competes with the other three ranks for the same SMs and DMA queues. *Four dedicated GPUs with GPUDirect RDMA:* every rank has its own SMs, copy engines and PCIe link, and the NIC reads/writes GPU memory directly, removing the host staging buffers and the D2H/H2D pair; the only serialised resource is the network.

## Q4 - MPI-3 shared-memory MESI RFO ping-pong

8 B / 64 B / 128 B spacing, 40,000,000 read-modify-write updates per rank, best of 3 repetitions (slowest rank):

| stride | spacing | latency (ms) | ns/update |
|---|---|---|---|
| 1 | 8 B | 546.46 | 13.662 |
| 8 | 64 B | 30.81 | 0.770 |
| 16 | 128 B | 33.50 | 0.837 |

False-sharing slowdown ratio (stride 1 / stride 8) = **17.735x**.

LLVM audit (kernel with compiler barrier): load i64 = 1, store i64 = 1, memory-clobber barrier = 1, phi = 1. The load/store sit inside the loop body (see `results/audit_results.json` excerpt); the control kernel without the barrier has load/store counts 1/1 and 0 phi nodes, i.e. LLVM may keep the slot in a register / collapse the loop (static counts only show presence, the excerpt shows placement). Counts depend on LLVM version, CPU target and optimisation level.

**MESI trace (stride 1, ranks 0 and 1 on cores A and B, same 64 B line):** initially the line is `I` in both cores (or `E` in A after A's first load). (1) A stores to `shm_view[0]`: it needs ownership -> RFO; B's copy (if any) goes `I`, A's line becomes `M`. (2) B stores to `shm_view[1]`: B misses, issues RFO; A must write back / forward the dirty line and drop to `I`; B's copy becomes `M`. (3) A stores again: A misses, RFO, B `M`->`I`, A `I`->`M`. This repeats on every update: each store is a coherence miss with a cache-to-cache transfer (tens of ns) instead of an L1 hit (~1 ns). A transient `S` appears only if a core *reads* while the other holds `M` (read of a neighbour counter); a pure store stream alternates `M`/`I`. With padding to 64 B each core keeps its own line in `M` and no traffic occurs.

## Q5 - 128-byte spatial prefetcher pairing and padding trade-offs

stride 8 (64 B padding) = **30.81 ms**, stride 16 (128 B padding) = **33.50 ms**; ratio s8/s16 = **0.920**, i.e. 128 B padding is -8.7 % faster than 64 B padding in this run (negative = slower). Differences of this size are within the repetition spread (31, 40, 78 ms for s8; 33, 72, 71 ms for s16), so on this host no pairing effect is established.

*Theory:* the adjacent-cache-line ("spatial") prefetcher on many Intel cores fetches the buddy of a missed 64 B line so that even/odd lines form a 128 B aligned pair. At 64 B padding, rank *k*'s slot and rank *k+1*'s slot sit in different lines but possibly in the same 128 B pair; a prefetch (and, depending on the microarchitecture, an RFO for the buddy) can pull the neighbour's line into shared state and trigger residual invalidation traffic. 128 B padding puts every rank in its own pair. The cost of padding is capacity: each counter occupies a full line (or pair), so a padded array of N counters uses 8-16x more cache and TLB footprint than a dense one, raising L1/L2 miss rates when many counters are live. For 4 counters (512 B) this cost is negligible, so only the first effect could appear here.

## Q6 - CFL stability and distributed energy dissipation

* dx = 1/513 = 1.949318e-03, kappa_max = 1.5 (analytic bound of kappa = 1 + 0.5 sin(2 pi x) sin(2 pi y); sampled maximum on the grid = 1.499995).
* dt_max = dx^2 / (4 kappa_max) = 6.333066e-07 (manifest: 6.333066e-07).
* dt = 5.066453e-07 = 0.80 dt_max  ->  Courant/CFL condition **satisfied**. (The damping term only adds stability; faces use the arithmetic mean of two kappa values <= kappa_max, so the 5-point explicit update is a convex combination of neighbours.)

Global energy E = dx^2 * sum(u^2) via `cart_comm.allreduce` (serialized run; the overlapped run is identical to printed precision):

| step | E |
|---|---|
| 0 | 2.010619297610e-02 |
| 100 | 1.985406419971e-02 |
| 200 | 1.961799578176e-02 |
| 300 | 1.939741819745e-02 |

E falls monotonically by 3.53 % over 300 steps. That is the expected behaviour for *this* model: Dirichlet (u = 0) walls and diffusion dissipate energy, the linear damping term -0.15u removes it at rate ~2*lambda*E (about 0.005 % of E over the run, the rest of the drop is diffusion), and the localised source S (a Gaussian bump far from the initial pulse, amplitude 500) injects only a small amount over t = 1.52e-04. Energy is therefore **not conserved** (the lab's "conservation" check is a reporting check); the decline is smooth, with no growth that would signal instability. All four ranks and the serial reference agree to 0.0e+00 (serialized vs overlapped) and 0.0e+00 (vs serial reference).
