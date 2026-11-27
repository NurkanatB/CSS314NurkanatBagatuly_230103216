# SECTION 0: LOCAL OPENMP ENVIRONMENT & DETERMINISTIC SEED HARNESS
import os
os.environ["NUMBA_THREADING_LAYER"] = "omp"  # must be set before importing numba
import time, hashlib, json, math
import numpy as np
import numba as nb
from numba import njit, prange, set_num_threads, get_num_threads, get_thread_id

STUDENT_NAME = "Nurkanat Bagdatuly"
STUDENT_ID = 230103216
assert isinstance(STUDENT_ID, int) and STUDENT_ID > 0, "Set a valid numeric STUDENT_ID!"
assert (os.cpu_count() or 1) >= 4, "Local multi-core CPU (>=4 logical cores) required; no Colab!"


@njit(parallel=True)
def _omp_probe():
    acc = 0
    for i in prange(64):
        acc += get_thread_id() + 1
    return acc


_ = _omp_probe()
assert nb.threading_layer() == "omp", f"Expected 'omp' layer, got {nb.threading_layer()}"

rng = np.random.default_rng(STUDENT_ID)

# Student-specific OpenMP parameters
N_T1 = 4_000_000 + (STUDENT_ID % 991) * 1024
BINS_T1 = 48 + (STUDENT_ID % 17)
ITERS_T2 = 35_000_000 + (STUDENT_ID % 503) * 10_000
PAD_STRIDE = 8 + (STUDENT_ID % 5) * 8
ROWS_T3 = 12_000 + (STUDENT_ID % 257) * 16
SKEW_MOD = 37 + (STUDENT_ID % 19)
GRID_H = 384 + (STUDENT_ID % 4) * 32
GRID_W = 512 + (STUDENT_ID % 5) * 32
OMEGA_SOR = np.float64(1.72 + (STUDENT_ID % 11) * 0.015)

data_t1 = rng.integers(0, BINS_T1, size=N_T1, dtype=np.int32)
weights_t1 = rng.uniform(0.25, 2.50, size=N_T1).astype(np.float64)

print(f"Backend: {nb.threading_layer()} | Logical Cores: {os.cpu_count()} | Student: {STUDENT_ID}")


# ============================================================
# TASK 1: Race-condition forensics & thread-private histogram
# ============================================================
# TASK 1 STARTER: UNSAFE CONCURRENT ACCUMULATION (given in the spec)
@njit(parallel=True)
def buggy_hist_omp(indices, weights, num_bins):
    hist = np.zeros(num_bins, dtype=np.int64)
    w_sums = np.zeros(num_bins, dtype=np.float64)
    for i in prange(indices.shape[0]):
        b = indices[i]
        hist[b] += 1            # Data race across OpenMP threads
        w_sums[b] += weights[i]  # Non-associative floating-point race
    return hist, w_sums


# TODO 1.1: run buggy_hist_omp 10 times at 8 threads, record lost counts and max discrepancy
set_num_threads(1)
ref_hist_t1, ref_wsums_t1 = buggy_hist_omp(data_t1, weights_t1, BINS_T1)

set_num_threads(8)
_ = buggy_hist_omp(data_t1, weights_t1, BINS_T1)  # warm-up

lost_counts_runs = []
max_hist_discrepancy_runs = []
max_w_discrepancy_runs = []

for _ in range(10):
    h_bug, w_bug = buggy_hist_omp(data_t1, weights_t1, BINS_T1)
    lost_counts_runs.append(int(N_T1 - np.sum(h_bug)))
    max_hist_discrepancy_runs.append(int(np.max(np.abs(h_bug - ref_hist_t1))))
    max_w_discrepancy_runs.append(float(np.max(np.abs(w_bug - ref_wsums_t1))))

print(
    f"[Task 1.1] 8 threads (10 runs): lost_counts min/max = "
    f"{min(lost_counts_runs)}/{max(lost_counts_runs)}, "
    f"max_hist_disc = {max(max_hist_discrepancy_runs)}, "
    f"max_w_disc = {max(max_w_discrepancy_runs):.6e}"
)


# TODO 1.2: implement safe_hist_omp (thread-private buffers + worker_hits + deterministic reduction)
@njit(parallel=True)
def safe_hist_omp(indices, weights, num_bins):
    max_threads = get_num_threads()
    priv_hist = np.zeros((max_threads, num_bins), dtype=np.int64)
    priv_wsums = np.zeros((max_threads, num_bins), dtype=np.float64)
    worker_hits = np.zeros(max_threads, dtype=np.int64)

    for t in prange(max_threads):
        tid = get_thread_id()
        local_hits = np.int64(0)
        n = indices.shape[0]
        start = (n * tid) // max_threads
        end = (n * (tid + 1)) // max_threads
        for i in range(start, end):
            b = indices[i]
            priv_hist[tid, b] += 1
            priv_wsums[tid, b] += weights[i]
            local_hits += 1
        worker_hits[tid] = local_hits

    hist = np.zeros(num_bins, dtype=np.int64)
    w_sums = np.zeros(num_bins, dtype=np.float64)
    for b in range(num_bins):
        h_acc = np.int64(0)
        w_acc = 0.0
        for t in range(max_threads):
            h_acc += priv_hist[t, b]
            w_acc += priv_wsums[t, b]
        hist[b] = h_acc
        w_sums[b] = w_acc

    return hist, w_sums, worker_hits


set_num_threads(1)
base_hist_t1, base_wsums_t1, base_hits_t1 = safe_hist_omp(data_t1, weights_t1, BINS_T1)
assert int(np.sum(base_hist_t1)) == N_T1

for tc in (1, 2, 4, 8):
    if tc <= (os.cpu_count() or 1):
        set_num_threads(tc)
        h_tc, w_tc, hits_tc = safe_hist_omp(data_t1, weights_t1, BINS_T1)
        assert np.array_equal(h_tc, base_hist_t1), f"hist mismatch at {tc} threads"
        assert int(np.sum(hits_tc)) == N_T1
        w_diff = float(np.max(np.abs(w_tc - base_wsums_t1)))
        assert np.allclose(w_tc, base_wsums_t1, rtol=1e-12, atol=1e-12), (
            f"w_sums diff too large at {tc} threads: {w_diff:.3e}"
        )
        print(
            f"[Task 1.2] threads={tc}: active_workers={np.count_nonzero(hits_tc)}, "
            f"max_w_diff_vs_1t={w_diff:.3e}"
        )


# TODO 1.3: write DIAGNOSIS_T1 (4-6 sentences)
DIAGNOSIS_T1 = (
    "In buggy_hist_omp, concurrent updates to hist[b] and w_sums[b] lack synchronization, so read-modify-write "
    "operations interleave across threads depending on runtime execution timing and overwrite updates. "
    "Floating-point addition in IEEE-754 is also non-associative because rounding occurs after each addition step. "
    "Even with atomic integer increments or per-thread buffers, changing the thread count alters how partial sums "
    "are grouped and accumulated, which can shift rounding by a few ULPs. Using thread-private buffers and reducing "
    "in a fixed index order eliminates data races and keeps results numerically consistent across thread counts."
)

# TODO: must define hist_t1, wsums_t1 (results of safe_hist_omp) for the final checksum
set_num_threads(8 if (os.cpu_count() or 1) >= 8 else os.cpu_count())
hist_t1, wsums_t1, worker_hits_t1 = safe_hist_omp(data_t1, weights_t1, BINS_T1)


# ============================================================
# TASK 2: Cache-line false sharing
# ============================================================
# TASK 2 BASELINE (given in the spec)
@njit(parallel=True)
def unpadded_state_omp(iters, seed_val):
    n_threads = get_num_threads()
    state = np.zeros(n_threads, dtype=np.int64)
    for t in prange(n_threads):
        tid = get_thread_id()
        x = np.int64(seed_val + tid * 1315423911)
        for step in range(iters):
            x = (x * np.int64(6364136223846793005) + np.int64(1442695040888963407)) & np.int64(0x7FFFFFFFFFFFFFFF)
            state[tid] ^= (x >> 17)  # Writes directly to shared cache line on every iteration!
    return state


# TODO 2.1: benchmark unpadded_state_omp at 1, 2, 4, 8 threads (after one warm-up)
set_num_threads(1)
_ = unpadded_state_omp(100_000, STUDENT_ID)  # warm-up

unpadded_times = {}
for tc in (1, 2, 4, 8):
    if tc <= (os.cpu_count() or 1):
        set_num_threads(tc)
        t0 = time.perf_counter()
        _ = unpadded_state_omp(ITERS_T2, STUDENT_ID)
        dt = time.perf_counter() - t0
        unpadded_times[tc] = dt
        print(f"[Task 2.1] unpadded_state_omp @ {tc} threads: {dt:.4f} s")


# TODO 2.2: implement padded_state_omp (shape (n_threads, PAD_STRIDE), store stays inside the loop)
@njit(parallel=True)
def padded_state_omp(iters, seed_val, pad_stride):
    n_threads = get_num_threads()
    padded = np.zeros((n_threads, pad_stride), dtype=np.int64)
    for t in prange(n_threads):
        tid = get_thread_id()
        x = np.int64(seed_val + tid * 1315423911)
        for step in range(iters):
            x = (x * np.int64(6364136223846793005) + np.int64(1442695040888963407)) & np.int64(0x7FFFFFFFFFFFFFFF)
            padded[tid, 0] ^= (x >> 17)
    return padded


# TODO 2.3: assert equality across thread counts, record 8-thread speedup, write DIAGNOSIS_T2
set_num_threads(1)
_ = padded_state_omp(100_000, STUDENT_ID, PAD_STRIDE)  # warm-up

padded_times = {}
for tc in (1, 2, 4, 8):
    if tc <= (os.cpu_count() or 1):
        set_num_threads(tc)
        u_res = unpadded_state_omp(ITERS_T2, STUDENT_ID)
        t0 = time.perf_counter()
        p_res = padded_state_omp(ITERS_T2, STUDENT_ID, PAD_STRIDE)
        dt = time.perf_counter() - t0
        padded_times[tc] = dt
        assert np.array_equal(u_res, p_res[:, 0]), f"Mismatch between unpadded and padded at {tc} threads"
        ratio_tc = unpadded_times[tc] / dt
        print(f"[Task 2.3] padded_state_omp @ {tc} threads: {dt:.4f} s (unpadded/padded = {ratio_tc:.2f}x)")

speedup_8t_t2 = unpadded_times[8] / padded_times[8] if 8 in padded_times else 1.0
print(f"[Task 2.3] 8-thread unpadded/padded ratio: {speedup_8t_t2:.2f}x")

DIAGNOSIS_T2 = (
    "In unpadded_state_omp, adjacent int64 slots belonging to different threads can share a 64-byte cache line. "
    "Under MESI cache coherence, when multiple cores write to the same cache line, ownership transitions and "
    "invalidations across cores can stall memory stores. Whether contention is severe or mild depends on the "
    "CPU cache hierarchy, core placement, and how the compiler emits stores inside the loop. Placing each thread's "
    "active element at padded[tid, 0] with stride PAD_STRIDE separates consecutive threads' slots across cache lines "
    "while keeping exact bitwise equivalence with unpadded_state_omp."
)

# TODO: must define state_t2 for the final checksum
set_num_threads(8 if (os.cpu_count() or 1) >= 8 else os.cpu_count())
state_t2 = padded_state_omp(ITERS_T2, STUDENT_ID, PAD_STRIDE)[:, 0]


# ============================================================
# TASK 3: Irregular workload skew & dynamic scheduling
# ============================================================
# TODO 3.0: work_units[r] = 40 + ((r * 7919 + STUDENT_ID) % SKEW_MOD) ** 2
r_idx = np.arange(ROWS_T3, dtype=np.int64)
work_units = (40 + ((r_idx * 7919 + STUDENT_ID) % SKEW_MOD) ** 2).astype(np.int64)


@njit
def _eval_row(r, steps):
    acc = 0.0
    x = 0.1 * (r + 1)
    for k in range(steps):
        x = x + 0.013 * (k + 1)
        acc += math.sin(x) * math.cos(x) + math.sqrt(abs(x) + 1.0)
    return acc


# TODO 3.1: static_skew_omp (+ wall-clock and Load Imbalance Ratio at 8 threads)
@njit(parallel=True)
def static_skew_omp(work_arr, pad_stride):
    n_rows = work_arr.shape[0]
    n_threads = get_num_threads()
    out = np.zeros(n_rows, dtype=np.float64)
    thread_ops_pad = np.zeros((n_threads, pad_stride), dtype=np.int64)

    for r in prange(n_rows):
        tid = get_thread_id()
        steps = work_arr[r]
        out[r] = _eval_row(r, steps)
        thread_ops_pad[tid, 0] += steps

    ops = np.zeros(n_threads, dtype=np.int64)
    for t in range(n_threads):
        ops[t] = thread_ops_pad[t, 0]
    return out, ops


# TODO 3.2: balanced_skew_omp (stride-interleaved chunks of 16 rows without shared atomic cursor)
@njit(parallel=True)
def balanced_skew_omp(work_arr, pad_stride, chunk_size=16):
    n_rows = work_arr.shape[0]
    n_threads = get_num_threads()
    out = np.zeros(n_rows, dtype=np.float64)
    thread_ops_pad = np.zeros((n_threads, pad_stride), dtype=np.int64)

    # Interleave chunk starting offsets across threads with stride = n_threads * chunk_size
    stride = n_threads * chunk_size
    if stride <= 0:
        stride = chunk_size

    for t in prange(n_threads):
        tid = get_thread_id()
        local_ops = np.int64(0)
        start = tid * chunk_size
        while start < n_rows:
            end = start + chunk_size
            if end > n_rows:
                end = n_rows
            for r in range(start, end):
                steps = work_arr[r]
                out[r] = _eval_row(r, steps)
                local_ops += steps
            start += stride
        thread_ops_pad[tid, 0] = local_ops

    ops = np.zeros(n_threads, dtype=np.int64)
    for t in range(n_threads):
        ops[t] = thread_ops_pad[t, 0]
    return out, ops


# TODO 3.3: validate max|out_static - out_balanced| < 1e-11, ratio < 1.15, write DIAGNOSIS_T3
set_num_threads(8 if (os.cpu_count() or 1) >= 8 else os.cpu_count())
_ = static_skew_omp(work_units[:256], PAD_STRIDE)
_ = balanced_skew_omp(work_units[:256], PAD_STRIDE, 16)

t0 = time.perf_counter()
out_static, ops_static = static_skew_omp(work_units, PAD_STRIDE)
t_static = time.perf_counter() - t0

t0 = time.perf_counter()
out_balanced, ops_balanced = balanced_skew_omp(work_units, PAD_STRIDE, 16)
t_balanced = time.perf_counter() - t0

active_static = ops_static[ops_static > 0]
active_balanced = ops_balanced[ops_balanced > 0]
lir_static = float(np.max(active_static) / np.min(active_static))
lir_balanced = float(np.max(active_balanced) / np.min(active_balanced))
max_diff_t3 = float(np.max(np.abs(out_static - out_balanced)))

print(
    f"[Task 3.3] static: {t_static:.4f}s, LIR={lir_static:.4f}x | "
    f"balanced: {t_balanced:.4f}s, LIR={lir_balanced:.4f}x | "
    f"max_diff={max_diff_t3:.3e}"
)
assert max_diff_t3 < 1e-11, f"Expected max diff < 1e-11, got {max_diff_t3}"
assert lir_balanced < 1.15, f"Expected LIR < 1.15, got {lir_balanced}"

DIAGNOSIS_T3 = (
    "Row costs follow work_units[r] = 40 + ((r * 7919 + STUDENT_ID) % SKEW_MOD) ** 2, producing uneven inner-loop "
    "trip counts across rows. For STUDENT_ID = 230103216, SKEW_MOD = 48, so the skew pattern repeats periodically "
    "across row indices and the measured static Load Imbalance Ratio reflects how evenly or unevenly contiguous blocks "
    "align with that period. In balanced_skew_omp, threads step through 16-row chunks with a stride of "
    "n_threads * 16 without a shared atomic cursor, interleaving chunks across threads to keep workload balanced "
    "while preserving exact numerical agreement with static_skew_omp."
)

# TODO: must define out_t3 for the final checksum
out_t3 = out_balanced


# ============================================================
# TASK 4: Red-Black SOR PDE solver
# ============================================================
# TODO 4.0: build the grid with Dirichlet boundaries (see spec, section 7)
def build_initial_grid_np(h, w):
    u = np.zeros((h, w), dtype=np.float64)
    u[0, :] = 100.0
    u[-1, :] = -50.0
    u[:, 0] = 25.0 * np.sin(np.linspace(0.0, np.pi, h))
    u[:, -1] = 75.0 * np.cos(np.linspace(0.0, np.pi / 2.0, h))
    return u


# TODO 4.1: sor_red_black_step (red sweep, then black sweep, padded per-thread max_delta)
@njit(parallel=True)
def _sor_color_sweep(u, omega, parity, pad_stride, thread_max):
    h, w = u.shape
    n_threads = get_num_threads()
    for t in range(n_threads):
        thread_max[t, 0] = 0.0

    for r in prange(1, h - 1):
        tid = get_thread_id()
        local_max = 0.0
        start_c = 1 + ((parity - (r & 1)) & 1)
        for c in range(start_c, w - 1, 2):
            old_val = u[r, c]
            nbr_avg = 0.25 * (u[r - 1, c] + u[r + 1, c] + u[r, c - 1] + u[r, c + 1])
            new_val = (1.0 - omega) * old_val + omega * nbr_avg
            u[r, c] = new_val
            diff = abs(new_val - old_val)
            if diff > local_max:
                local_max = diff
        if local_max > thread_max[tid, 0]:
            thread_max[tid, 0] = local_max


@njit
def sor_red_black_step(u, omega, pad_stride, thread_max):
    _sor_color_sweep(u, omega, 0, pad_stride, thread_max)  # Red sweep + implicit barrier
    red_max = np.max(thread_max[:, 0])
    _sor_color_sweep(u, omega, 1, pad_stride, thread_max)  # Black sweep + implicit barrier
    black_max = np.max(thread_max[:, 0])
    return red_max if red_max > black_max else black_max


# TODO 4.2: solve_pde_omp: 600 sweeps, compare with 1-thread run (< 1e-9), speedups at 1/2/4/8 threads
@njit
def solve_pde_omp(u_init, omega, sweeps, pad_stride):
    u = u_init.copy()
    n_threads = get_num_threads()
    thread_max = np.zeros((n_threads, pad_stride), dtype=np.float64)
    final_delta = 0.0
    for _ in range(sweeps):
        final_delta = sor_red_black_step(u, omega, pad_stride, thread_max)
    return u, final_delta


base_grid_t4 = build_initial_grid_np(GRID_H, GRID_W)

set_num_threads(1)
_ = solve_pde_omp(base_grid_t4, OMEGA_SOR, 5, PAD_STRIDE)  # warm-up

t0 = time.perf_counter()
grid_1t, delta_1t = solve_pde_omp(base_grid_t4, OMEGA_SOR, 600, PAD_STRIDE)
t_pde_1t = time.perf_counter() - t0
print(f"[Task 4.2] threads=1: time={t_pde_1t:.4f}s, final_max_delta={delta_1t:.3e}, speedup=1.00x")

for tc in (2, 4, 8):
    if tc <= (os.cpu_count() or 1):
        set_num_threads(tc)
        t0 = time.perf_counter()
        grid_tc, delta_tc = solve_pde_omp(base_grid_t4, OMEGA_SOR, 600, PAD_STRIDE)
        dt = time.perf_counter() - t0
        max_abs_diff = float(np.max(np.abs(grid_tc - grid_1t)))
        speedup = t_pde_1t / dt
        print(
            f"[Task 4.2] threads={tc}: time={dt:.4f}s, speedup={speedup:.2f}x, "
            f"max_abs_diff_vs_1t={max_abs_diff:.3e}"
        )
        assert max_abs_diff < 1e-9, f"Expected max_abs_diff < 1e-9 at {tc} threads, got {max_abs_diff}"

# TODO: must define grid_t4 for the final checksum
set_num_threads(8 if (os.cpu_count() or 1) >= 8 else os.cpu_count())
grid_t4, _ = solve_pde_omp(base_grid_t4, OMEGA_SOR, 600, PAD_STRIDE)


# ============================================================
# FINAL SECTION: DETERMINISTIC VERIFICATION & TELEMETRY BUNDLE
# ============================================================
set_num_threads(8 if (os.cpu_count() or 1) >= 8 else os.cpu_count())

for idx, diag in enumerate([DIAGNOSIS_T1, DIAGNOSIS_T2, DIAGNOSIS_T3], start=1):
    assert isinstance(diag, str) and len(diag.strip()) >= 80, f"Complete DIAGNOSIS_T{idx}!"

checksum_blob = (
    f"{STUDENT_ID}|"
    f"{int(np.sum(hist_t1))}|{float(np.sum(wsums_t1)):.4f}|"
    f"{int(np.bitwise_xor.reduce(state_t2))}|"
    f"{float(np.sum(out_t3)):.6f}|"
    f"{float(np.sum(grid_t4)):.6f}"
)
lab_digest = hashlib.sha256(checksum_blob.encode()).hexdigest()[:20].upper()

bundle = {
    "instructor": "Instructor - Sufyan bin Uzayr",
    "student_name": STUDENT_NAME,
    "student_id": STUDENT_ID,
    "omp_layer": nb.threading_layer(),
    "cpu_cores": os.cpu_count(),
    "verification_digest": lab_digest,
}
print("=== OPENMP PYTHON LAB VERIFICATION BUNDLE ===")
print(json.dumps(bundle, indent=2))