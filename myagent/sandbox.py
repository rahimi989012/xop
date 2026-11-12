import ctypes
import os
import shlex
import shutil
import subprocess
import sys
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


class WindowsJobObjectExecutor(ResourceLimitedExecutor):
    def __init__(self, cpu_seconds=10, memory_mb=512):
        self.cpu_seconds = cpu_seconds
        self.memory_mb = memory_mb

    def available(self):
        return sys.platform == "win32" and hasattr(ctypes, "windll")

    def run(self, command, cwd, timeout=30):
        start = time.time()
        kernel32 = ctypes.windll.kernel32

        job = kernel32.CreateJobObjectW(None, None)
        if not job:
            return {"status": "error", "error": "could not create job object", "sandbox": "windows_job_object"}

        class IO_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("ReadOperationCount", ctypes.c_uint64),
                ("WriteOperationCount", ctypes.c_uint64),
                ("OtherOperationCount", ctypes.c_uint64),
                ("ReadTransferCount", ctypes.c_uint64),
                ("WriteTransferCount", ctypes.c_uint64),
                ("OtherTransferCount", ctypes.c_uint64),
            ]

        class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", ctypes.c_uint32),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", ctypes.c_uint32),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", ctypes.c_uint32),
                ("SchedulingClass", ctypes.c_uint32),
            ]

        class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
        JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
        JOB_OBJECT_LIMIT_PROCESS_TIME = 0x00000002

        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        mem_bytes = self.memory_mb * 1024 * 1024
        info.BasicLimitInformation.LimitFlags = (
            JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_JOB_MEMORY | JOB_OBJECT_LIMIT_PROCESS_TIME
        )
        info.ProcessMemoryLimit = mem_bytes
        info.JobMemoryLimit = mem_bytes
        info.BasicLimitInformation.PerProcessUserTimeLimit = self.cpu_seconds * 10_000_000

        JobObjectExtendedLimitInformation = 9
        kernel32.SetInformationJobObject(
            job,
            JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )

        try:
            CREATE_SUSPENDED = 0x00000004
            proc = subprocess.Popen(
                command,
                cwd=cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                shell=True,
                creationflags=CREATE_SUSPENDED,
            )

            kernel32.AssignProcessToJobObject(job, int(proc._handle))
            kernel32.ResumeThread(int(proc._handle))

            try:
                stdout, stderr = proc.communicate(timeout=timeout)
                return {
                    "stdout": stdout,
                    "stderr": stderr,
                    "exit_code": proc.returncode,
                    "duration": time.time() - start,
                    "sandbox": "windows_job_object",
                }
            except subprocess.TimeoutExpired:
                proc.kill()
                return {"status": "timeout", "duration": timeout, "sandbox": "windows_job_object"}
        except Exception as e:
            return {"status": "error", "error": str(e), "sandbox": "windows_job_object"}
        finally:
            kernel32.CloseHandle(job)


class WslSandbox(SandboxExecutor):
    def __init__(self, distro=None):
        self.distro = distro

    def available(self):
        if sys.platform != "win32":
            return False
        wsl = shutil.which("wsl") or shutil.which("wsl.exe")
        if not wsl:
            return False
        try:
            res = subprocess.run([wsl, "--status"], capture_output=True, timeout=5)
            return res.returncode == 0
        except Exception:
            return False

    def run(self, command, cwd, timeout=30):
        start = time.time()
        wsl_path_cmd = ["wsl", "wslpath", "-a", cwd.replace("\\", "/")]
        try:
            wsl_cwd = subprocess.check_output(wsl_path_cmd, text=True).strip()
        except Exception:
            wsl_cwd = "/mnt/c"

        cmd = ["wsl"]
        if self.distro:
            cmd.extend(["-d", self.distro])
        cmd.extend(["--cd", wsl_cwd, "sh", "-c", command])

        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            return {
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "exit_code": proc.returncode,
                "duration": time.time() - start,
                "sandbox": "wsl",
            }
        except subprocess.TimeoutExpired:
            return {"status": "timeout", "duration": timeout, "sandbox": "wsl"}
        except Exception as e:
            return {"status": "error", "error": str(e), "sandbox": "wsl"}


class MicroVmSandbox(SandboxExecutor):
    def __init__(self, backend="auto", memory_mb=512, cpus=1):
        self.backend = backend
        self.memory_mb = memory_mb
        self.cpus = cpus

    def available(self):
        if shutil.which("runsc"):
            return True
        if shutil.which("firecracker"):
            return True
        if shutil.which("qemu-system-x86_64"):
            return True
        return False

    def run(self, command, cwd, timeout=30):
        start = time.time()
        runsc = shutil.which("runsc")
        if runsc:
            cmd = [runsc, "--network=none", "do", "sh", "-c", command]
            try:
                proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
                return {
                    "stdout": proc.stdout,
                    "stderr": proc.stderr,
                    "exit_code": proc.returncode,
                    "duration": time.time() - start,
                    "sandbox": "microvm_runsc",
                }
            except subprocess.TimeoutExpired:
                return {"status": "timeout", "duration": timeout, "sandbox": "microvm_runsc"}
            except Exception as e:
                return {"status": "error", "error": str(e), "sandbox": "microvm_runsc"}

        return {"status": "error", "error": "microvm hypervisor not configured", "sandbox": "microvm"}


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

    win_job = WindowsJobObjectExecutor()
    if win_job.available():
        return win_job

    res_limit = ResourceLimitedExecutor()
    if res_limit.available():
        return res_limit

    wsl = WslSandbox()
    if wsl.available():
        return wsl

    return res_limit
