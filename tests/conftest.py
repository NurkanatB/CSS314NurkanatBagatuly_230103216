import os, sys, shutil, subprocess, json
import pytest
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)


def mpirun(np_, args, env_extra=None, timeout=900):
    """Run tests/mpi_worker.py under mpirun; returns parsed RESULT dict or skips if MPI is missing."""
    exe = shutil.which("mpirun") or shutil.which("mpiexec")
    if exe is None:
        pytest.skip("mpirun not installed")
    env = dict(os.environ, OMPI_ALLOW_RUN_AS_ROOT="1", OMPI_ALLOW_RUN_AS_ROOT_CONFIRM="1", **(env_extra or {}))
    cmd = [exe, "--oversubscribe", "-np", str(np_), sys.executable,
           os.path.join(ROOT, "tests", "mpi_worker.py")] + [str(a) for a in args]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
    assert p.returncode == 0, p.stdout + p.stderr
    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
    assert line, p.stdout + p.stderr
    payload = line[0][7:]
    return json.loads(payload[:payload.rindex("}") + 1])   # mpirun may append terminal escape codes
