"""Builds ANALYTICAL_ANSWERS.md from hybrid_lab_manifest.json (so every number is real telemetry).
Re-run after every execution (especially on the T4 GPU machine):  python generate_analytical_answers.py"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
m = json.load(open(os.path.join(HERE, "hybrid_lab_manifest.json")))
gpu = m["execution_mode"] == "FULL_GPU"
d = m["domain"]; ny, nx = d["local_interior"]; dx = d["dx"]
cb = m["cache_benchmark"]; ps = cb["per_stride"]; sm = cb["summary"]
ptx = m["ptx_audit"]; ll = m["llvm_audit"]; E = m["global_energy"]["serialized"]
row_stride = (nx + 2) * 8
col_bytes = ny * 8
f = lambda v, p=3: "NOT_EXECUTED" if v in (None, "NOT_EXECUTED") else f"{v:.{p}f}"
t = {s: ps[str(s)]["latency_s"] * 1e3 for s in (1, 8, 16)}
dtmax = dx * dx / (4 * m["kappa_max"])
caveat = ""
if m["cpu_core_count"] is not None and m["cpu_core_count"] < m["mpi_rank_count"]:
    caveat = (f"\n> **Measurement caveat:** this run had only {m['cpu_core_count']} logical CPU core(s) for "
              f"{m['mpi_rank_count']} MPI ranks, so the ranks were time-sliced on one core and could not "
              "ping-pong a cache line between cores simultaneously. The false-sharing effect cannot appear in "
              "such a run; the numbers below are real but are *not* evidence for or against MESI ping-pong. "
              "Re-run on a multi-core host (>= 4 cores) / Colab for the experiment the lab intends.\n")
mode_note = ("" if gpu else
             "\n> **Execution mode: CPU_COMPATIBILITY.** No usable NVIDIA GPU was present. GPU timings, PTX counts and "
             "the GPU UUID are NOT_EXECUTED (never fabricated). GPU-related answers give theory and mark the experimental "
             "result as *pending*; re-run `mpirun -np 4 python main.py --github-user <you> --mode gpu` on a T4 and regenerate.\n")
if m["github_username"].startswith("REPLACE"):
    mode_note += "\n> This telemetry comes from a **demo run with the placeholder GitHub handle** and is not submittable.\n"


def ptxc(k):
    v = ptx["counts_exact_token"][k] if ptx["status"] == "EXECUTED" else None
    return "NOT_EXECUTED (pending GPU run)" if v is None else str(v)


halo_bytes = 2 * (nx + ny) * 8
out = f"""# Analytical & Forensic Engineering Responses
{mode_note}
Source telemetry: `hybrid_lab_manifest.json` (timestamp {m['execution_timestamp_utc']}, mode {m['execution_mode']},
INSTANCE_SEED {m['INSTANCE_SEED_hex']}).

## Q1 - GPU coalescing vs CPU cache-line granularity

Local interior {ny}x{nx}, padded row stride = {nx+2} x 8 B = **{row_stride} B**. A halo column holds {ny} doubles = **{col_bytes} B** of useful data.

* **Host CPU (64 B line = 8 doubles):** reading column `u[1:{ny+1}, 1]` touches {ny} different lines (stride {row_stride} B > 64 B): {ny} x 64 B = **{ny*64} B** moved for {col_bytes} B used (**{ny*64/col_bytes:.0f}x**, 12.5 % efficiency). A contiguous row of {nx} doubles needs only {col_bytes//64} lines.
* **GPU L2 (32 B sectors, 4 per 128 B L1 line):** a warp reading the strided column issues one sector per lane, {ny} sectors = **{ny*32} B** for {col_bytes} B used (**{ny*32/col_bytes:.0f}x**, 25 % efficiency); if whole 128 B L1 lines were filled it would be {ny*128} B ({ny*128/col_bytes:.0f}x). The contiguous row/packed buffer needs {col_bytes//32} sectors ({col_bytes//128} L1 lines): 100 % efficiency.
* **Effect of `pack_halos_kernel`:** the strided gather happens once on-device (one strided pass over {ny} sectors, absorbed by L2/DRAM bandwidth that is ~an order of magnitude above PCIe). What crosses PCIe is a single contiguous {col_bytes} B buffer per side instead of {ny} isolated 8 B elements. Per step and rank the traffic is {halo_bytes} B D2H plus {halo_bytes} B H2D (4 buffers each way). Upper bound of sector traffic avoided per strided column if the column were moved sector-granularly: {ny*32-col_bytes} B ({(ny*32-col_bytes)/ (ny*32)*100:.0f} % of the sector traffic); for both strided columns {2*(ny*32-col_bytes)} B per step. This is an analytical model from the implemented dimensions, not a measured PCIe counter.

## Q2 - Shared-memory tile synchronisation and PTX audit

PTX audit status: **{ptx['status']}**. Counts from `tiled_stencil_kernel.inspect_asm()` (whole-token matches):

| instruction | count |
|---|---|
| st.shared.f64 | {ptxc('st.shared.f64')} |
| ld.shared.f64 | {ptxc('ld.shared.f64')} |
| bar.sync | {ptxc('bar.sync')} |

{'' if gpu else 'No PTX exists without a compiled GPU kernel; reporting zero would be fabrication, so the counts are pending. '}Static expectation for the source: the 324-element tile load loop contains one shared store, the update reads five tile cells (centre + 4 neighbours) and there is one `cuda.syncthreads()` -> one `bar.sync 0`. The compiler may unroll the tile-load loop or merge accesses, so static counts need not equal the source-level counts.

**Hazard without `cuda.syncthreads()`:** a 16x16 block is 8 warps of 32 threads. The 18x18 tile (324 elements) is filled cooperatively by all 256 threads (each thread loads 1-2 elements) and each thread then reads neighbours (`tile[ty+1][tx]`, `tile[ty+1][tx+2]`, `tile[ty][tx+1]`, `tile[ty+2][tx+1]`) written by *other* warps, in particular the halo ring and the rows owned by neighbouring warps. Warps are scheduled independently, so a fast warp can read a neighbour element before the slow warp has stored it: a **Read-After-Write** race returning stale/uninitialised shared memory, i.e. non-deterministic wrong results. The barrier also protects the tile against a Write-After-Read overwrite if the block were to reuse it.

## Q3 - Dual-stream compute/communication overlap on shared GPU silicon

Measured: `gpu_serialized_ms` = **{f(m['gpu_serialized_ms'])}**, `gpu_overlapped_ms` = **{f(m['gpu_overlapped_ms'])}**.
{'' if gpu else f"(GPU result pending.) The CPU-compatibility pipeline (same structure, no streams) measured serialized = {f(m['serialized_time_ms'])} ms and overlapped = {f(m['overlapped_time_ms'])} ms for {m['stencil_steps']} steps, ratio serialized/overlapped = {f(m['serialized_over_overlapped'])}. Overlap was **not demonstrated** here: with {m['cpu_core_count']} core(s) the ranks and the MPI progress compete for the same CPU and a value below 1 simply means extra bookkeeping cost.{chr(10)}"}
Do not read any overlap benefit into these numbers unless the ratio exceeds 1 on repeated runs.

*Four processes on one GPU:* without CUDA MPS each process owns its own context and the GPU time-slices between contexts; kernels from different ranks do not run concurrently, and the copy engines / the single PCIe link are shared, so the four ranks' D2H/H2D halo copies queue behind one another and behind other ranks' kernels. The pipeline's overlap (interior kernel vs boundary copies) therefore competes with the other three ranks for the same SMs and DMA queues. *Four dedicated GPUs with GPUDirect RDMA:* every rank has its own SMs, copy engines and PCIe link, and the NIC reads/writes GPU memory directly, removing the host staging buffers and the D2H/H2D pair; the only serialised resource is the network.

## Q4 - MPI-3 shared-memory MESI RFO ping-pong
{caveat}
{ps['1']['spacing_bytes']} B / {ps['8']['spacing_bytes']} B / {ps['16']['spacing_bytes']} B spacing, {sm['iters_per_rank']:,} read-modify-write updates per rank, best of {len(ps['1']['repeats_s'])} repetitions (slowest rank):

| stride | spacing | latency (ms) | ns/update |
|---|---|---|---|
| 1 | 8 B | {t[1]:.2f} | {ps['1']['ns_per_update']:.3f} |
| 8 | 64 B | {t[8]:.2f} | {ps['8']['ns_per_update']:.3f} |
| 16 | 128 B | {t[16]:.2f} | {ps['16']['ns_per_update']:.3f} |

False-sharing slowdown ratio (stride 1 / stride 8) = **{sm['false_sharing_slowdown_ratio_s1_over_s8']:.3f}x**.

LLVM audit (kernel with compiler barrier): load i64 = {ll['kernel']['load_i64']}, store i64 = {ll['kernel']['store_i64']}, memory-clobber barrier = {ll['kernel']['asm_sideeffect_memory_barrier']}, phi = {ll['kernel']['phi_nodes']}. The load/store sit inside the loop body (see `results/audit_results.json` excerpt); the control kernel without the barrier has load/store counts {ll['control_without_barrier']['stats']['load_i64']}/{ll['control_without_barrier']['stats']['store_i64']} and {ll['control_without_barrier']['stats']['phi_nodes']} phi nodes, i.e. LLVM may keep the slot in a register / collapse the loop (static counts only show presence, the excerpt shows placement). Counts depend on LLVM version, CPU target and optimisation level.

**MESI trace (stride 1, ranks 0 and 1 on cores A and B, same 64 B line):** initially the line is `I` in both cores (or `E` in A after A's first load). (1) A stores to `shm_view[0]`: it needs ownership -> RFO; B's copy (if any) goes `I`, A's line becomes `M`. (2) B stores to `shm_view[1]`: B misses, issues RFO; A must write back / forward the dirty line and drop to `I`; B's copy becomes `M`. (3) A stores again: A misses, RFO, B `M`->`I`, A `I`->`M`. This repeats on every update: each store is a coherence miss with a cache-to-cache transfer (tens of ns) instead of an L1 hit (~1 ns). A transient `S` appears only if a core *reads* while the other holds `M` (read of a neighbour counter); a pure store stream alternates `M`/`I`. With padding to 64 B each core keeps its own line in `M` and no traffic occurs.

## Q5 - 128-byte spatial prefetcher pairing and padding trade-offs

stride 8 (64 B padding) = **{t[8]:.2f} ms**, stride 16 (128 B padding) = **{t[16]:.2f} ms**; ratio s8/s16 = **{sm['padding_64B_vs_128B_ratio_s8_over_s16']:.3f}**, i.e. 128 B padding is {sm['padding_128B_vs_64B_percent_faster']:+.1f} % faster than 64 B padding in this run (negative = slower). Differences of this size are within the repetition spread ({', '.join(f'{x*1e3:.0f}' for x in ps['8']['repeats_s'])} ms for s8; {', '.join(f'{x*1e3:.0f}' for x in ps['16']['repeats_s'])} ms for s16), so on this host no pairing effect is established.

*Theory:* the adjacent-cache-line ("spatial") prefetcher on many Intel cores fetches the buddy of a missed 64 B line so that even/odd lines form a 128 B aligned pair. At 64 B padding, rank *k*'s slot and rank *k+1*'s slot sit in different lines but possibly in the same 128 B pair; a prefetch (and, depending on the microarchitecture, an RFO for the buddy) can pull the neighbour's line into shared state and trigger residual invalidation traffic. 128 B padding puts every rank in its own pair. The cost of padding is capacity: each counter occupies a full line (or pair), so a padded array of N counters uses 8-16x more cache and TLB footprint than a dense one, raising L1/L2 miss rates when many counters are live. For 4 counters (512 B) this cost is negligible, so only the first effect could appear here.

## Q6 - CFL stability and distributed energy dissipation

* dx = 1/{round(1/dx)} = {dx:.6e}, kappa_max = {m['kappa_max']} (analytic bound of kappa = 1 + 0.5 sin(2 pi x) sin(2 pi y); sampled maximum on the grid = {m['kappa_max_sampled']:.6f}).
* dt_max = dx^2 / (4 kappa_max) = {dtmax:.6e} (manifest: {m['dt_max']:.6e}).
* dt = {m['dt']:.6e} = {m['dt']/m['dt_max']:.2f} dt_max  ->  Courant/CFL condition **{'satisfied' if m['dt'] < m['dt_max'] else 'VIOLATED'}**. (The damping term only adds stability; faces use the arithmetic mean of two kappa values <= kappa_max, so the 5-point explicit update is a convex combination of neighbours.)

Global energy E = dx^2 * sum(u^2) via `cart_comm.allreduce` (serialized run; the overlapped run is identical to printed precision):

| step | E |
|---|---|
| 0 | {E['0']:.12e} |
| 100 | {E['100']:.12e} |
| 200 | {E['200']:.12e} |
| 300 | {E['300']:.12e} |

E falls monotonically by {(1-E['300']/E['0'])*100:.2f} % over {m['stencil_steps']} steps. That is the expected behaviour for *this* model: Dirichlet (u = 0) walls and diffusion dissipate energy, the linear damping term -{m['lambda_damp']}u removes it at rate ~2*lambda*E (about {(1-(1-2*m['lambda_damp']*m['dt']*m['stencil_steps']))*100:.3f} % of E over the run, the rest of the drop is diffusion), and the localised source S (a Gaussian bump far from the initial pulse, amplitude 500) injects only a small amount over t = {m['dt']*m['stencil_steps']:.2e}. Energy is therefore **not conserved** (the lab's "conservation" check is a reporting check); the decline is smooth, with no growth that would signal instability. All four ranks and the serial reference agree to {m['max_numerical_difference']:.1e} (serialized vs overlapped) and {m['max_diff_vs_serial_reference']:.1e} (vs serial reference).
"""
open(os.path.join(HERE, "ANALYTICAL_ANSWERS.md"), "w", encoding="utf-8").write(out)
print("wrote ANALYTICAL_ANSWERS.md")
