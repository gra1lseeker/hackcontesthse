from __future__ import annotations

import ctypes
import errno
import math
import os
import shutil
import signal
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from .models import Limits, Program


MAX_BYTES = 256 * 1024
MAX_INPUT_BYTES = 4 * 1024 * 1024
_BLOCKED = (
    "socket", "socketpair", "socketcall", "io_uring_setup", "io_uring_enter",
    "io_uring_register", "bpf", "keyctl", "add_key", "request_key", "ptrace",
    "process_vm_readv", "process_vm_writev", "perf_event_open", "unshare", "setns",
    "userfaultfd",
)


class SandboxError(RuntimeError):
    pass


class BuildError(RuntimeError):
    pass


class BudgetExpired(RuntimeError):
    pass


@dataclass(frozen=True)
class Execution:
    status: str
    stdout: str
    stderr: str
    elapsed_ms: float
    returncode: int | None


def seccomp_filter(path: Path, *, compiler: bool) -> None:
    try:
        lib = ctypes.CDLL("libseccomp.so.2")
    except OSError as error:
        raise SandboxError("libseccomp.so.2 is required") from error
    lib.seccomp_init.argtypes = (ctypes.c_uint32,)
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = (ctypes.c_char_p,)
    lib.seccomp_rule_add.argtypes = (
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint,
    )
    lib.seccomp_export_bpf.argtypes = (ctypes.c_void_p, ctypes.c_int)
    lib.seccomp_release.argtypes = (ctypes.c_void_p,)
    context = lib.seccomp_init(0x7FFF0000)  # SCMP_ACT_ALLOW
    if not context:
        raise SandboxError("could not initialize seccomp")
    try:
        blocked = _BLOCKED if compiler else _BLOCKED + ("fork", "vfork", "clone", "clone3")
        for name in blocked:
            syscall = lib.seccomp_syscall_resolve_name(name.encode())
            if syscall < 0:
                continue
            if lib.seccomp_rule_add(context, 0x00050000 | errno.EPERM, syscall, 0):
                raise SandboxError(f"could not apply seccomp rule for {name}")
        with path.open("wb") as file:
            if lib.seccomp_export_bpf(context, file.fileno()):
                raise SandboxError("could not export seccomp filter")
    finally:
        lib.seccomp_release(context)


class Runner:
    """Runs only inside Bubblewrap. Each invocation mounts one program and its input."""

    def __init__(self, root: Path, testlib: Path | None = None):
        self.root = root
        self.testlib = testlib
        self.deadline: float | None = None
        self.compiled: dict[str, Path] = {}
        self.failed_builds: dict[str, str] = {}
        if not shutil.which("bwrap") or not Path("/usr/bin/prlimit").is_file():
            raise SandboxError("Linux, Bubblewrap and util-linux prlimit are required")
        seccomp_filter(root / "run.bpf", compiler=False)
        seccomp_filter(root / "build.bpf", compiler=True)
        probe = self._execute(["/usr/bin/true"], Limits(1500, 128), "")
        if probe.status != "ok":
            raise SandboxError(f"sandbox preflight failed: {probe.stderr or probe.status}")

    def _execute(
        self, command: list[str], limits: Limits, data: str, *,
        mounts: tuple[tuple[Path, str], ...] = (), build_dir: Path | None = None,
        output_limit: int = MAX_BYTES,
    ) -> Execution:
        if len(data.encode()) > MAX_INPUT_BYTES:
            return Execution("input_limit", "", "", 0, None)
        compiler = build_dir is not None
        with (self.root / ("build.bpf" if compiler else "run.bpf")).open("rb") as bpf, \
                tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr, \
                tempfile.TemporaryFile() as status:
            wrapper = [
                "bwrap", "--unshare-user", "--disable-userns", "--unshare-pid",
                "--unshare-ipc", "--unshare-uts", "--die-with-parent",
                "--clearenv", "--setenv", "PATH", "/usr/bin", "--setenv", "LANG", "C.UTF-8",
                "--ro-bind", "/usr/bin", "/usr/bin",
                "--ro-bind", "/usr/lib", "/usr/lib",
                "--ro-bind-try", "/usr/lib64", "/usr/lib64",
                "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
                "--dev", "/dev", "--size", str(8 * 1024 * 1024), "--tmpfs", "/tmp",
                "--chdir", "/tmp", "--seccomp", str(bpf.fileno()),
                "--json-status-fd", str(status.fileno()),
            ]
            if compiler:
                wrapper += [
                    "--ro-bind", "/usr/include", "/usr/include",
                    "--ro-bind-try", "/usr/libexec", "/usr/libexec",
                    "--bind", str(build_dir), "/build",
                ]
            for source, destination in mounts:
                wrapper += ["--ro-bind", str(source), destination]
            max_file = 8 * 1024 * 1024 if compiler else output_limit
            cpu = math.ceil(limits.time_ms / 1000) + 1
            wrapper += [
                "--", "/usr/bin/prlimit", f"--as={limits.memory_mb * 1024 * 1024}",
                f"--cpu={cpu}:{cpu + 1}", f"--fsize={max_file}", "--core=0", "--nofile=64",
                "--", *command,
            ]
            start = time.monotonic()
            timeout = limits.time_ms / 1000
            budget_limited = False
            if self.deadline is not None:
                remaining = self.deadline - start
                if remaining <= 0:
                    raise BudgetExpired
                budget_limited = remaining < timeout
                timeout = min(remaining, timeout)
            process = subprocess.Popen(
                wrapper, stdin=subprocess.PIPE, stdout=stdout, stderr=stderr,
                start_new_session=True, pass_fds=(bpf.fileno(), status.fileno()),
                env={"PATH": os.defpath, "LANG": "C"},
            )
            expired = False
            try:
                process.communicate(data.encode(), timeout=timeout)
            except subprocess.TimeoutExpired:
                expired = True
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.communicate()
            elapsed = (time.monotonic() - start) * 1000
            stdout.seek(0)
            stderr.seek(0)
            status.seek(0)
            out = stdout.read(output_limit + 1)
            err = stderr.read(8192).decode(errors="replace")
            state = status.read(8192)
        if expired and budget_limited:
            raise BudgetExpired
        returncode = process.returncode
        if b'"child-pid"' not in state:
            raise SandboxError(f"Bubblewrap did not start the program: {err.strip()}")
        if expired or returncode == 128 + signal.SIGXCPU:
            result = "timeout"
        elif len(out) > output_limit or (returncode and len(out) == output_limit) or returncode == 128 + signal.SIGXFSZ:
            result = "output_limit"
        elif returncode:
            result = "error"
        else:
            result = "ok"
        return Execution(result, out[:output_limit].decode(errors="replace"), err, elapsed, returncode)

    def prepare(self, program: Program) -> None:
        if program.id in self.compiled:
            return
        if program.id in self.failed_builds:
            raise BuildError(self.failed_builds[program.id])
        try:
            self.compiled[program.id] = self._prepare(program)
        except BuildError as error:
            self.failed_builds[program.id] = str(error)
            raise

    def _prepare(self, program: Program) -> Path:
        if len(program.code.encode()) > MAX_BYTES:
            raise BuildError("source exceeds runner limit")
        directory = self.root / program.id
        directory.mkdir(exist_ok=True)
        if program.language == "python3":
            import ast

            try:
                ast.parse(program.code)
            except (SyntaxError, ValueError, RecursionError) as error:
                raise BuildError(str(error)) from error
            artifact = directory / "solution.py"
            artifact.write_text(program.code, encoding="utf-8")
            return artifact
        if not Path("/usr/bin/g++").is_file():
            raise BuildError("/usr/bin/g++ is required for C++17")
        (directory / "solution.cpp").write_text(program.code, encoding="utf-8")
        if self.testlib is not None:
            shutil.copyfile(self.testlib, directory / "testlib.h")
        execution = self._execute(
            ["/usr/bin/g++", "-std=gnu++20", "-O2", "-pipe", "/build/solution.cpp",
             "-o", "/build/solution"],
            Limits(12000, 768), "", build_dir=directory,
        )
        if execution.status != "ok":
            fallback = self._execute(
                ["/usr/bin/g++", "-std=gnu++17", "-O2", "-pipe", "/build/solution.cpp",
                 "-o", "/build/solution"],
                Limits(12000, 768), "", build_dir=directory,
            )
            if fallback.status == "ok":
                return directory / "solution"
            raise BuildError(execution.stderr.strip() or execution.status)
        return directory / "solution"

    def run(
        self, program: Program, limits: Limits, data: str = "", args: tuple[str, ...] = (),
        files: dict[str, str] | None = None, *, output_limit: int = MAX_BYTES,
    ) -> Execution:
        self.prepare(program)
        path = self.compiled[program.id]
        sandbox_path = "/program/" + path.name
        command = ["/usr/bin/python3", "-I", "-B", sandbox_path]
        if program.language == "cpp17":
            command = [sandbox_path]
        with tempfile.TemporaryDirectory(dir=self.root) as directory:
            mounts = [(path, sandbox_path)]
            for name, contents in (files or {}).items():
                source = Path(directory) / name
                source.write_text(contents, encoding="utf-8")
                mounts.append((source, f"/cases/{name}"))
            return self._execute([*command, *args], limits, data, mounts=tuple(mounts),
                                 output_limit=output_limit)
