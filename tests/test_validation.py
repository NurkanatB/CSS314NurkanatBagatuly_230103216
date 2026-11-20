import json, os, subprocess, sys, numpy as np
from conftest import ROOT
from validation import jsonable, courant_ok, local_max_diff
from manifest import validate_manifest, build_manifest, write_manifest, REQUIRED_KEYS
from assembly_audit import audit_ptx, audit_llvm
from cache_coherency import host_shm_accumulate, host_shm_accumulate_naive
from mpi_context import compute_instance_seed


def test_jsonable_removes_nan():
    assert jsonable({"a": float("nan"), "b": np.float64(2)}) == {"a": None, "b": 2.0}


def test_seed_is_deterministic_64bit_and_sensitive():
    s = compute_instance_seed("alice", "cpu", "GPU-1")
    assert s == compute_instance_seed("alice", "cpu", "GPU-1") and 0 <= s < 2 ** 64
    assert s != compute_instance_seed("bob", "cpu", "GPU-1")


def test_llvm_audit_reports_real_counts():
    a = np.zeros(64, dtype=np.uint64)
    host_shm_accumulate(a, 1, 10); host_shm_accumulate_naive(a, 1, 10)
    r = audit_llvm(host_shm_accumulate, host_shm_accumulate_naive)
    assert a[1] == 20
    assert r["kernel"]["load_i64"] >= 1 and r["kernel"]["store_i64"] >= 1
    assert r["kernel"]["asm_sideeffect_memory_barrier"] == 1


def test_ptx_audit_not_executed_without_gpu():
    from hardware_detection import cuda_runtime_available
    if cuda_runtime_available():
        return
    r = audit_ptx(None)
    assert r["status"] == "NOT_EXECUTED" and all(v is None for v in r["counts"].values())


def test_manifest_roundtrip(tmp_path):
    m = build_manifest(**{k: None for k in REQUIRED_KEYS if k != "execution_timestamp_utc"})
    p = tmp_path / "m.json"
    write_manifest(m, str(p))
    assert validate_manifest(str(p)) == []


def test_generated_manifest_if_present():
    p = os.path.join(ROOT, "hybrid_lab_manifest.json")
    if os.path.exists(p):
        assert validate_manifest(p) == []
        m = json.load(open(p))
        assert m["max_numerical_difference"] < 1e-12 and m["dt"] < m["dt_max"]
