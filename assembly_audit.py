"""PTX (GPU) and LLVM IR (CPU) forensic audits. Counts come from the real compiler output."""
import re

PTX_PATTERNS = ["st.shared", "ld.shared", "bar.sync", "st.shared.f64", "ld.shared.f64"]


def audit_ptx(kernel):
    """kernel must already have been launched (specialised). Returns dict; NOT_EXECUTED if no real GPU."""
    from hardware_detection import cuda_runtime_available
    if not cuda_runtime_available():
        return dict(status="NOT_EXECUTED", reason="no real CUDA device (PTX only exists for a compiled GPU kernel)",
                    counts={k: None for k in PTX_PATTERNS})
    asm = kernel.inspect_asm()
    ptx = "\n".join(asm.values()) if isinstance(asm, dict) else str(asm)
    counts = {p: len(re.findall(re.escape(p), ptx)) for p in PTX_PATTERNS}
    counts_exact = {p: len(re.findall(r"(?<![\w.])" + re.escape(p) + r"(?![\w])", ptx)) for p in PTX_PATTERNS}
    lines = [l.strip() for l in ptx.splitlines() if any(p in l for p in PTX_PATTERNS)]
    return dict(status="EXECUTED", counts=counts, counts_exact_token=counts_exact,
                note="counts = substring occurrences (st.shared also matches st.shared.f64); "
                     "counts_exact_token = whole-token matches",
                excerpt=lines[:60], ptx_total_lines=len(ptx.splitlines()))


def _ir_stats(ir):
    return dict(
        load_i64=len(re.findall(r"=\s*load\s+i64", ir)),
        store_i64=len(re.findall(r"\bstore\s+i64", ir)),
        asm_sideeffect_memory_barrier=len(re.findall(r"asm sideeffect.*~\{memory\}", ir)),
        atomic_or_volatile=len(re.findall(r"\b(atomic|volatile)\b", ir)),
        add_i64=len(re.findall(r"=\s*add\s+(?:nuw\s+|nsw\s+)*i64", ir)),
        vector_ops=len(re.findall(r"<\d+ x i64>", ir)),
        phi_nodes=len(re.findall(r"=\s*phi\s", ir)),
    )


def audit_llvm(dispatcher, naive_dispatcher=None):
    import numpy as np
    for d in (dispatcher, naive_dispatcher):          # make sure both kernels are compiled (1 trivial call)
        if d is not None and not d.signatures:
            d(np.zeros(2, dtype=np.uint64), 0, 1)
    sig = next(iter(dispatcher.signatures))
    ir = dispatcher.inspect_llvm(sig)
    # restrict to the function body of the user kernel
    m = re.search(r"define[^\n]*host_shm_accumulate[^\n]*\{.*?\n\}\n", ir, re.S)
    body = m.group(0) if m else ir
    res = dict(status="EXECUTED", kernel=_ir_stats(body),
               excerpt=[l.strip() for l in body.splitlines()
                        if re.search(r"load i64|store i64|asm sideeffect|br i1|phi ", l)][:40])
    if naive_dispatcher is not None and naive_dispatcher.signatures:
        nir = naive_dispatcher.inspect_llvm(next(iter(naive_dispatcher.signatures)))
        nm = re.search(r"define[^\n]*host_shm_accumulate_naive[^\n]*\{.*?\n\}\n", nir, re.S)
        nb = nm.group(0) if nm else nir
        res["control_without_barrier"] = dict(
            stats=_ir_stats(nb),
            excerpt=[l.strip() for l in nb.splitlines()
                     if re.search(r"load i64|store i64|asm sideeffect|br i1|phi ", l)][:40])
    res["interpretation"] = ("barrier kernel: a load and a store of the shared slot are expected INSIDE the loop; "
                             "the control kernel shows whether LLVM hoisted the slot into a register. "
                             "Counts depend on LLVM version, target CPU and optimisation level.")
    return res
