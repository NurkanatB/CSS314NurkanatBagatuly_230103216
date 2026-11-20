"""Manifest assembly, writing and validation."""
import json, datetime
from validation import jsonable

REQUIRED_KEYS = [
    "github_username", "execution_timestamp_utc", "operating_system", "python_version", "cpu_model",
    "cpu_core_count", "cpu_cache_line_bytes", "mpi_implementation", "mpi_rank_count", "gpu_name", "gpu_uuid",
    "cuda_compute_capability", "execution_mode", "INSTANCE_SEED", "domain", "stencil_steps", "kappa_max", "dt",
    "dt_max", "serialized_time_ms", "overlapped_time_ms", "gpu_serialized_ms", "gpu_overlapped_ms",
    "max_numerical_difference", "global_energy", "cache_benchmark", "ptx_audit", "llvm_audit", "validation_status",
]


def build_manifest(**kw):
    kw["execution_timestamp_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    return jsonable(kw)


def write_manifest(m, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=2, sort_keys=False, allow_nan=False)


def validate_manifest(path):
    """Returns list of problems (empty == valid)."""
    problems = []
    with open(path, encoding="utf-8") as f:
        m = json.load(f)            # raises on invalid JSON
    for k in REQUIRED_KEYS:
        if k not in m:
            problems.append(f"missing key: {k}")
    return problems
