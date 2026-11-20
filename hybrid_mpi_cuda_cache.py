"""Hybrid MPI-CUDA distributed stencil + cross-tier cache-line coherency lab (orchestrator).

Run:  mpirun -np 4 python main.py --github-user <handle>
This module also re-exports the public API named in the lab handout."""
import argparse, json, os, sys, time
import numpy as np
from mpi4py import MPI

import config as C
from mpi_context import init_hybrid_context
from fields import initialize_fields
from stencil_cpu import CPUSolver, serial_reference, stencil_region
from cache_coherency import (host_shm_accumulate, host_shm_accumulate_naive, benchmark_shm_strides)
from assembly_audit import audit_ptx, audit_llvm
from validation import (check_halo_exchange, global_max, local_max_diff, finite_everywhere,
                        reference_slice, courant_ok, jsonable)
from manifest import build_manifest, write_manifest, validate_manifest

try:  # GPU kernels are defined lazily by Numba; importing is safe without a GPU
    from stencil_cuda import (pack_halos_kernel, unpack_halos_kernel, tiled_stencil_kernel, GPUSolver)
except Exception:  # pragma: no cover
    GPUSolver = None

HERE = os.path.dirname(os.path.abspath(__file__))


class Log:
    def __init__(self, rank):
        self.rank, self.lines = rank, []

    def __call__(self, msg=""):
        if self.rank == 0:
            print(msg, flush=True)
            self.lines.append(str(msg))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--github-user", default=os.environ.get("GITHUB_USERNAME", C.PLACEHOLDER_USER))
    p.add_argument("--mode", choices=["auto", "gpu", "cpu"], default="auto")
    p.add_argument("--steps", type=int, default=C.STENCIL_STEPS)
    p.add_argument("--global-n", type=int, default=C.GLOBAL_N)
    p.add_argument("--shm-iters", type=int, default=C.SHM_ITERS)
    p.add_argument("--shm-repeats", type=int, default=3)
    p.add_argument("--outdir", default=HERE)
    p.add_argument("--allow-placeholder", action="store_true",
                   help="allow the placeholder GitHub name (demo run; manifest is marked NOT submittable)")
    p.add_argument("--allow-any-ranks", action="store_true", help="development only: skip the 4-rank assertion")
    p.add_argument("--no-reference", action="store_true", help="skip the serial CPU reference comparison")
    return p.parse_args(argv)


def _timed_run(solver, fn_name, steps, cart, energy_steps, log, label):
    step = getattr(solver, fn_name)
    solver.reset(); solver.sync()
    for _ in range(2):                         # warm-up: JIT compile / CUDA context / MPI paths
        step()
    solver.sync(); solver.reset(); solver.sync()
    energies = {0: cart.allreduce(solver.energy(), op=MPI.SUM)}
    log(f"[{label}] global energy step 0   = {energies[0]:.12e}")
    total = 0.0
    cart.Barrier()
    for s in range(1, steps + 1):
        t0 = time.perf_counter()
        step(); solver.sync()
        total += time.perf_counter() - t0
        if s in energy_steps:
            energies[s] = cart.allreduce(solver.energy(), op=MPI.SUM)
            log(f"[{label}] global energy step {s:<3d} = {energies[s]:.12e}")
    cart.Barrier()
    ms = cart.allreduce(total, op=MPI.MAX) * 1e3
    log(f"[{label}] {steps} steps: {ms:.3f} ms (slowest rank)")
    return ms, energies, solver.interior()


def main(argv=None):
    args = parse_args(argv)
    user = args.github_user.strip()
    if (user == C.PLACEHOLDER_USER or not user) and not args.allow_placeholder:
        sys.exit("Set your GitHub handle: --github-user <handle> (or env GITHUB_USERNAME). "
                 "Use --allow-placeholder for a demo run.")
    rank0 = MPI.COMM_WORLD.Get_rank() == 0
    log = Log(MPI.COMM_WORLD.Get_rank())
    ctx = init_hybrid_context(user, strict=not args.allow_any_ranks, global_n=args.global_n,
                              requested_mode=args.mode)
    try:
        return _run(args, ctx, log, user)
    finally:
        ctx.close()


def _run(args, ctx, log, user):
    cart, dom, env, mode = ctx.cart_comm, ctx.domain, ctx.env, ctx.mode
    n, steps = args.global_n, args.steps
    dt, dt_max, lam = C.dt_for(n), C.dt_max_for(n), C.LAMBDA_DAMP
    log("=" * 78)
    log(f"Hybrid MPI-CUDA & cache-line lab | mode={mode} | ranks={cart.Get_size()} | user={args.github_user}")
    log(f"OS={env['os']} | Python {env['python_version']} | numpy {env['numpy_version']} | numba {env['numba_version']}")
    log(f"CPU={env['cpu_model']} | logical cores={env['cpu_cores']} | line={env['cpu_cache_line_bytes']} B ({env['cpu_cache_line_source']})")
    log(f"MPI={env['mpi_implementation']}")
    log(f"GPU={env['gpu_name']} | UUID={env['gpu_uuid']} | CC={env['gpu_compute_capability']} | CUDA usable={env['cuda_available']}"
        + ("  [Numba CUDA SIMULATOR active: no timings/PTX]" if env["cuda_simulator"] else ""))
    log(f"INSTANCE_SEED=0x{ctx.instance_seed:016x} | shm window 64B-aligned={ctx.shm_alignment_ok} | "
        f"4 ranks share GPU0={ctx.shared_gpu_access if ctx.shared_gpu_access is not None else 'NOT_EXECUTED'}")
    log(f"domain {n}x{n}, local {dom.ny}x{dom.nx} (padded {dom.ny+2}x{dom.nx+2}), dx=1/{n+1}={dom.dx:.6e}")
    log(f"kappa_max={C.KAPPA_MAX}  dt_max=dx^2/(4 kappa_max)={dt_max:.6e}  dt={dt:.6e}  (dt/dt_max={dt/dt_max:.2f})")
    log("=" * 78)

    if mode == "FULL_GPU":
        solver = GPUSolver(dom, cart, ctx.neighbors, dt, lam)
    else:
        solver = CPUSolver(dom, cart, ctx.neighbors, dt, lam)

    # --- halo validation ---------------------------------------------------
    halo_err = global_max(cart, check_halo_exchange(solver, dom))
    log(f"halo exchange max |ghost - analytic neighbour value| = {halo_err:.3e}")

    # --- serialized vs overlapped -----------------------------------------
    ms_ser, e_ser, fin_ser = _timed_run(solver, "step_serialized", steps, cart, C.ENERGY_STEPS, log, "serialized")
    ms_ovl, e_ovl, fin_ovl = _timed_run(solver, "step_overlapped", steps, cart, C.ENERGY_STEPS, log, "overlapped")
    max_diff = global_max(cart, local_max_diff(fin_ser, fin_ovl))
    log(f"cross-mode parity: max_diff(serialized, overlapped) over all ranks = {max_diff:.3e} (tol {C.PARITY_TOL:g})")
    log(f"speed ratio serialized/overlapped = {ms_ser / ms_ovl:.3f}  (measured; >1 would mean overlap helped)")

    ref_diff = None
    if not args.no_reference:
        ref = serial_reference(n, steps, dt, lam)
        rs = reference_slice(ref, dom)
        ref_diff = global_max(cart, max(local_max_diff(fin_ser, rs), local_max_diff(fin_ovl, rs)))
        log(f"distributed vs serial CPU reference: max diff = {ref_diff:.3e} (tol {C.REFERENCE_TOL:g})")
    finite = finite_everywhere(cart, fin_ser) and finite_everywhere(cart, fin_ovl)
    kappa_sampled = global_max(cart, solver.kappa_max_local())

    # --- audits --------------------------------------------------------------
    ptx = audit_ptx(tiled_stencil_kernel) if mode == "FULL_GPU" else audit_ptx(None)
    log(f"PTX audit: {ptx['status']}  counts={ptx['counts']}")

    # --- cache benchmark -----------------------------------------------------
    bench = benchmark_shm_strides(ctx, iters=args.shm_iters, repeats=args.shm_repeats)
    llvm = audit_llvm(host_shm_accumulate, host_shm_accumulate_naive)
    log(f"LLVM audit: {llvm['kernel']}")
    for s in C.STRIDES:
        r = bench["per_stride"][s]
        log(f"stride={s:<2d} ({r['spacing_bytes']:>3d} B): {r['latency_s']*1e3:10.2f} ms  ({r['ns_per_update']:.3f} ns/update) "
            f"reps={['%.3f' % x for x in r['repeats_s']]} value_check={r['value_check_pass']}")
    sm = bench["summary"]
    log(f"false-sharing slowdown (s1/s8) = {sm['false_sharing_slowdown_ratio_s1_over_s8']:.3f}x | "
        f"s8/s16 = {sm['padding_64B_vs_128B_ratio_s8_over_s16']:.3f}x | node ranks={sm['ranks_on_node']} "
        f"on {env['cpu_cores']} logical core(s)")

    # --- verdicts ---------------------------------------------------------------
    gpu = mode == "FULL_GPU"
    vs = dict(
        halo_exchange="PASS" if halo_err == 0.0 else "FAIL",
        serialized_vs_overlapped_parity="PASS" if max_diff < C.PARITY_TOL else "FAIL",
        reference_comparison=("NOT_EXECUTED" if ref_diff is None else ("PASS" if ref_diff < C.REFERENCE_TOL else "FAIL")),
        cfl_condition="PASS" if courant_ok(dt, dt_max) else "FAIL",
        finite_fields="PASS" if finite else "FAIL",
        shm_window_alignment_64B="PASS" if ctx.shm_alignment_ok else "FAIL",
        cache_benchmark_value_check="PASS" if all(r["value_check_pass"] for r in bench["per_stride"].values()) else "FAIL",
        gpu_kernels="EXECUTED" if gpu else "NOT_EXECUTED",
        ptx_audit=ptx["status"],
        llvm_audit=llvm["status"],
        four_ranks_share_gpu0=("NOT_EXECUTED" if ctx.shared_gpu_access is None else ("PASS" if ctx.shared_gpu_access else "FAIL")),
    )
    failed = [k for k, v in vs.items() if v == "FAIL"]
    placeholder = user == C.PLACEHOLDER_USER
    vs["overall"] = ("FAIL: " + ",".join(failed)) if failed else (
        "PASS" if gpu else "PASS_CPU_COMPATIBILITY_GPU_TESTS_NOT_EXECUTED")
    vs["submittable"] = (not placeholder) and gpu and not failed
    if placeholder:
        vs["note"] = "DEMO RUN with placeholder GitHub handle: not valid for submission"
    log(f"validation: {vs}")

    manifest = build_manifest(
        github_username=user if not placeholder else "REPLACE_WITH_YOUR_GITHUB_USERNAME",
        operating_system=env["os"], python_version=env["python_version"], cpu_model=env["cpu_model"],
        cpu_core_count=env["cpu_cores"], cpu_cache_line_bytes=env["cpu_cache_line_bytes"],
        cpu_cache_line_source=env["cpu_cache_line_source"], mpi_implementation=env["mpi_implementation"],
        mpi_rank_count=cart.Get_size(), gpu_name=env["gpu_name"], gpu_uuid=env["gpu_uuid"],
        gpu_memory_total_mib=env["gpu_memory_total_mib"], gpu_memory_free_mib=env["gpu_memory_free_mib"],
        cuda_compute_capability=env["gpu_compute_capability"],
        four_ranks_share_gpu0=("NOT_EXECUTED" if ctx.shared_gpu_access is None else ctx.shared_gpu_access),
        execution_mode=mode, INSTANCE_SEED=ctx.instance_seed, INSTANCE_SEED_hex=f"0x{ctx.instance_seed:016x}",
        seed_inputs=ctx.seed_inputs,
        domain=dict(global_interior=[n, n], local_interior=[dom.ny, dom.nx], local_padded=[dom.ny + 2, dom.nx + 2],
                    process_grid=list(dom.dims), dx=dom.dx, boundary="Dirichlet u=0 on the unit-square boundary"),
        stencil_steps=steps, kappa_max=C.KAPPA_MAX, kappa_max_sampled=kappa_sampled, lambda_damp=lam,
        dt=dt, dt_max=dt_max, dt_over_dt_max=dt / dt_max,
        serialized_time_ms=ms_ser, overlapped_time_ms=ms_ovl,
        gpu_serialized_ms=ms_ser if gpu else "NOT_EXECUTED", gpu_overlapped_ms=ms_ovl if gpu else "NOT_EXECUTED",
        cpu_serialized_ms=None if gpu else ms_ser, cpu_overlapped_ms=None if gpu else ms_ovl,
        serialized_over_overlapped=ms_ser / ms_ovl,
        max_numerical_difference=max_diff, max_diff_vs_serial_reference=ref_diff, halo_max_error=halo_err,
        global_energy=dict(serialized={str(k): v for k, v in e_ser.items()},
                           overlapped={str(k): v for k, v in e_ovl.items()},
                           definition="E = dx^2 * sum(u^2), cart_comm.allreduce(SUM)"),
        cache_benchmark=bench, ptx_audit=ptx, llvm_audit=llvm, validation_status=vs)

    if MPI.COMM_WORLD.Get_rank() == 0:
        out = args.outdir
        os.makedirs(os.path.join(out, "results"), exist_ok=True)
        mpath = os.path.join(out, "hybrid_lab_manifest.json")
        write_manifest(manifest, mpath)
        probs = validate_manifest(mpath)
        log(f"manifest written: {mpath} | schema problems: {probs or 'none'}")
        with open(os.path.join(out, "results", "benchmark_results.json"), "w") as f:
            json.dump(jsonable(dict(mode=mode, timings_ms=dict(serialized=ms_ser, overlapped=ms_ovl),
                                    energies=manifest["global_energy"], max_diff=max_diff,
                                    ref_diff=ref_diff, cache_benchmark=bench)), f, indent=2, allow_nan=False)
        with open(os.path.join(out, "results", "audit_results.json"), "w") as f:
            json.dump(jsonable(dict(ptx_audit=ptx, llvm_audit=llvm)), f, indent=2, allow_nan=False)
        with open(os.path.join(out, "results", "execution_log.txt"), "w") as f:
            f.write("\n".join(log.lines) + "\n")
    return 1 if failed else 0
