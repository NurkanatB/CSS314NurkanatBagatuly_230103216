"""Hardware / software environment inspection. Nothing here is fabricated: unavailable -> None."""
import os, platform, re, shutil, subprocess, sys


def _run(cmd):
    try:
        return subprocess.check_output(cmd, encoding="utf-8", stderr=subprocess.DEVNULL, timeout=20)
    except Exception:
        return None


def cpu_model():
    out = _run(["lscpu"])
    if out:
        m = re.search(r"^Model name:\s*(.+)$", out, re.M)
        if m:
            return m.group(1).strip()
    if os.path.exists("/proc/cpuinfo"):
        for line in open("/proc/cpuinfo", encoding="utf-8", errors="ignore"):
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    out = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
    return out.strip() if out else (platform.processor() or None)


def cpu_line_size():
    """Returns (bytes, source)."""
    p = "/sys/devices/system/cpu/cpu0/cache/index0/coherency_line_size"
    if os.path.exists(p):
        return int(open(p).read().strip()), "sysfs"
    out = _run(["getconf", "LEVEL1_DCACHE_LINESIZE"])
    if out and out.strip().isdigit() and int(out) > 0:
        return int(out), "getconf"
    out = _run(["sysctl", "-n", "hw.cachelinesize"])
    if out and out.strip().isdigit():
        return int(out), "sysctl"
    return 64, "assumed"


def gpu_info():
    """Query nvidia-smi; returns dict of real values or None-valued dict."""
    info = dict(name=None, uuid=None, compute_capability=None, memory_total_mib=None, memory_free_mib=None)
    if not shutil.which("nvidia-smi"):
        return info
    out = _run(["nvidia-smi", "--query-gpu=name,uuid,compute_cap,memory.total,memory.free",
                "--format=csv,noheader,nounits"])
    if out:
        f = [x.strip() for x in out.strip().splitlines()[0].split(",")]
        if len(f) >= 5:
            info.update(name=f[0], uuid=f[1], compute_capability=f[2],
                        memory_total_mib=float(f[3]), memory_free_mib=float(f[4]))
    return info


def cuda_runtime_available():
    """True only for a REAL CUDA device (the Numba CUDA simulator does not count)."""
    try:
        from numba import config, cuda
        if config.ENABLE_CUDASIM:
            return False
        return bool(cuda.is_available())
    except Exception:
        return False


def cuda_simulator_enabled():
    try:
        from numba import config
        return bool(config.ENABLE_CUDASIM)
    except Exception:
        return False


def mpi_implementation():
    from mpi4py import MPI
    lib = MPI.Get_library_version().replace(chr(0), '').strip().splitlines()[0]
    return lib


def detect_environment():
    import numpy
    try:
        import numba
        numba_v = numba.__version__
    except Exception:
        numba_v = None
    from mpi4py import MPI
    line, src = cpu_line_size()
    gpu = gpu_info()
    cuda_ok = cuda_runtime_available()
    if cuda_ok:
        try:
            from numba import cuda
            gpu["compute_capability"] = gpu["compute_capability"] or "%d.%d" % cuda.get_current_device().compute_capability
            if not gpu["name"]:
                nm = cuda.get_current_device().name
                gpu["name"] = nm.decode() if isinstance(nm, bytes) else nm
        except Exception:
            pass
    return dict(
        os=f"{platform.system()} {platform.release()} ({platform.platform()})",
        python_version=sys.version.split()[0],
        cpu_model=cpu_model(),
        cpu_cores=os.cpu_count(),
        cpu_cache_line_bytes=line, cpu_cache_line_source=src,
        mpi_implementation=mpi_implementation(),
        mpi4py_version=getattr(__import__("mpi4py"), "__version__", None),
        numpy_version=numpy.__version__, numba_version=numba_v,
        cuda_available=cuda_ok, cuda_simulator=cuda_simulator_enabled(),
        gpu_name=gpu["name"], gpu_uuid=gpu["uuid"],
        gpu_compute_capability=gpu["compute_capability"],
        gpu_memory_total_mib=gpu["memory_total_mib"], gpu_memory_free_mib=gpu["memory_free_mib"],
    )


def select_mode(requested, env):
    """requested in {auto, gpu, cpu}. Returns 'FULL_GPU' or 'CPU_COMPATIBILITY'."""
    if requested == "cpu":
        return "CPU_COMPATIBILITY"
    if requested == "gpu":
        if not env["cuda_available"]:
            raise RuntimeError("--mode gpu requested but no real CUDA device is available "
                               "(missing NVIDIA driver/GPU, or Numba CUDA simulator active).")
        return "FULL_GPU"
    return "FULL_GPU" if env["cuda_available"] else "CPU_COMPATIBILITY"


def check_shared_gpu_access(comm):
    """Do all ranks manage to use GPU 0 simultaneously? Returns True/False/None(not executed)."""
    if not cuda_runtime_available():
        return None
    import numpy as np
    from numba import cuda
    try:
        cuda.select_device(0)
        d = cuda.to_device(np.full(8, comm.Get_rank(), dtype=np.float64))
        ok = bool(np.all(d.copy_to_host() == comm.Get_rank()))
    except Exception:
        ok = False
    return bool(comm.allreduce(int(ok), op=__import__("mpi4py").MPI.MIN))
