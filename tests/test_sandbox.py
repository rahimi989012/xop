import shutil
import sys
import tempfile
from importlib.util import find_spec
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from myagent.sandbox import DockerSandbox, ResourceLimitedExecutor, get_sandbox


def _rlimit_supported():
    return find_spec("resource") is not None


def test_resource_limited_runs_normal_commands():
    if not _rlimit_supported():
        print("skipped: resource module unavailable on this platform")
        return
    tmp = Path(tempfile.mkdtemp())
    try:
        ex = ResourceLimitedExecutor(cpu_seconds=5, memory_mb=256)
        result = ex.run("echo hello", cwd=str(tmp))
        assert result["exit_code"] == 0
        assert result["stdout"].strip() == "hello"
        assert result["sandbox"] == "resource_limits"
    finally:
        shutil.rmtree(tmp)


def test_resource_limited_enforces_memory_cap():
    if not _rlimit_supported():
        print("skipped: resource module unavailable on this platform")
        return
    tmp = Path(tempfile.mkdtemp())
    try:
        ex = ResourceLimitedExecutor(cpu_seconds=5, memory_mb=64)
        result = ex.run("python3 -c \"x = [0] * (10**9)\"", cwd=str(tmp))
        assert result["exit_code"] != 0
        assert "MemoryError" in result["stderr"]
    finally:
        shutil.rmtree(tmp)


def test_docker_detection_does_not_crash_when_absent():
    docker = DockerSandbox()
    assert docker.available() in (True, False)


def test_get_sandbox_falls_back_without_docker():
    sandbox = get_sandbox(prefer_docker=True)
    if not DockerSandbox().available():
        assert isinstance(sandbox, ResourceLimitedExecutor)
    sandbox2 = get_sandbox(prefer_docker=False)
    assert isinstance(sandbox2, ResourceLimitedExecutor)


if __name__ == "__main__":
    test_resource_limited_runs_normal_commands()
    test_resource_limited_enforces_memory_cap()
    test_docker_detection_does_not_crash_when_absent()
    test_get_sandbox_falls_back_without_docker()
    print("all tests passed")
