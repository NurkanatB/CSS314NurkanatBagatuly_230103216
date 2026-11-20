"""TASK 4: false-sharing sweep on an MPI-3 shared-memory window."""
import time
import numpy as np
from numba import njit, types
from numba.extending import intrinsic
from llvmlite import ir
from config import SHM_ITERS, STRIDES


@intrinsic
def compiler_barrier(typingctx):
    """Empty inline asm with a "memory" clobber: LLVM must assume memory changed, so the
    load/store of shm_view[idx] cannot be hoisted into a register (no hardware fence emitted)."""
    sig = types.void()

    def codegen(context, builder, signature, args):
        builder.asm(ir.FunctionType(ir.VoidType(), []), "", "~{memory}", [], True)
        return context.get_dummy_value()
    return sig, codegen


@njit(nogil=True)
def host_shm_accumulate(shm_view, idx, iters):
    """iters in-place read-modify-write updates on shm_view[idx], kept in memory every iteration."""
    one = np.uint64(1)
    for _ in range(iters):
        shm_view[idx] += one
        compiler_barrier()


@njit(nogil=True)
def host_shm_accumulate_naive(shm_view, idx, iters):
    """Control kernel WITHOUT the barrier (used only by the LLVM audit to show hoisting)."""
    one = np.uint64(1)
    for _ in range(iters):
        shm_view[idx] += one


def benchmark_shm_strides(ctx, iters=SHM_ITERS, repeats=3):
    nc, view = ctx.node_comm, ctx.shm_view
    slot_rank = nc.Get_rank()
    host_shm_accumulate(view, slot_rank, 1000)           # JIT warm-up (own slot only)
    nc.Barrier()                                          # nobody may still be warming up when slots are reset
    results = {}
    for stride in STRIDES:
        idx = slot_rank * stride
        reps, ok = [], True
        for _ in range(repeats):
            view[idx] = 0                                 # each rank resets only its own slot
            nc.Barrier()
            t0 = time.perf_counter()
            host_shm_accumulate(view, idx, iters)
            t1 = time.perf_counter()
            nc.Barrier()
            per_rank = nc.allgather(t1 - t0)
            reps.append(max(per_rank))                    # slowest rank bounds the sweep
            ok &= int(view[idx]) == iters
            nc.Barrier()
        best = min(reps)
        results[stride] = dict(stride=stride, spacing_bytes=stride * 8, repeats_s=reps,
                               latency_s=best, ns_per_update=best / iters * 1e9,
                               per_rank_last_s=per_rank, value_check_pass=bool(nc.allreduce(int(ok), op=__import__("mpi4py").MPI.MIN)))
    t1_, t8, t16 = (results[s]["latency_s"] for s in STRIDES)
    summary = dict(iters_per_rank=iters, ranks_on_node=nc.Get_size(),
                   false_sharing_slowdown_ratio_s1_over_s8=t1_ / t8,
                   padding_64B_vs_128B_ratio_s8_over_s16=t8 / t16,
                   padding_128B_vs_64B_percent_faster=(t8 - t16) / t8 * 100.0)
    return dict(per_stride=results, summary=summary)
