import shlex
import subprocess
import time

try:
    import resource
except ImportError:
    resource = None


class SandboxExecutor:
    def available(self):
        raise NotImplementedError

    def run(self, command, cwd, timeout=30):
        raise NotImplementedError


class ResourceLimitedExecutor(SandboxExecutor):
    def __init__(self, cpu_seconds=10, memory_mb=512):
        self.cpu_seconds = cpu_seconds
        self.memory_mb = memory_mb

    def available(self):
        return resource is not None

    def _limits(self):
        resource.setrlimit(resource.RLIMIT_CPU, (self.cpu_seconds, self.cpu_seconds))
        resource.setrlimit(resource.RLIMIT_AS, (self.memory_mb * 1024 * 1024, self.memory_mb * 1024 * 1024))

    def run(self, command, cwd, timeout=30):
        start = time.time()
        try:
            proc = subprocess.run(
                shlex.split(command), cwd=cwd, capture_output=True, text=True,
                timeout=timeout, preexec_fn=self._limits,
            )
            return {
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "exit_code": proc.returncode,
                "duration": time.time() - start,
                "sandbox": "resource_limits",
            }
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "duration": timeout, "sandbox": "resource_limits"}
        except FileNotFoundError as e:
            return {"status": "error", "error": str(e), "sandbox": "resource_limits"}


class DockerSandbox(SandboxExecutor):
    def __init__(self, image="python:3.11-slim", memory="512m", cpus="1", network=False):
        self.image = image
        self.memory = memory
        self.cpus = cpus
        self.network = network

    def available(self):
        try:
            proc = subprocess.run(["docker", "version"], capture_output=True, timeout=5)
            return proc.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return False

    def run(self, command, cwd, timeout=30):
        start = time.time()
        docker_cmd = [
            "docker", "run", "--rm",
            "--memory", self.memory,
            "--cpus", self.cpus,
            "--pids-limit", "128",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "-v", f"{cwd}:/workspace",
            "-w", "/workspace",
        ]
        if not self.network:
            docker_cmd += ["--network", "none"]
        docker_cmd += [self.image, "sh", "-c", command]
        try:
            proc = subprocess.run(docker_cmd, capture_output=True, text=True, timeout=timeout)
            return {
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "exit_code": proc.returncode,
                "duration": time.time() - start,
                "sandbox": "docker",
            }
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "duration": timeout, "sandbox": "docker"}


def get_sandbox(prefer_docker=True):
    if prefer_docker:
        docker = DockerSandbox()
        if docker.available():
            return docker
    return ResourceLimitedExecutor()
