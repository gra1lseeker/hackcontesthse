"""Исполнение программ: сборка, запуск с лимитами, вердикты."""
from __future__ import annotations

import os
import resource
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from .models import Program

ROOT = Path(__file__).resolve().parent.parent
INCLUDE = ROOT / "include"


@dataclass
class Result:
    verdict: str
    out: str
    err: str
    elapsed: float


def _binary_ok(binary: Path) -> bool:
    try:
        head = binary.open("rb").read(4)
    except OSError:
        return False
    if sys.platform.startswith("linux"):
        return head == b"\x7fELF"
    return head in {b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xfe\xed\xfa\xce"}


def build(program: Program, sanitize: bool = False) -> Path:
    path = program.path
    if program.language != "cpp17":
        return path
    binary = path.with_suffix(".san.bin" if sanitize else ".bin")
    if (binary.exists() and binary.stat().st_mtime >= path.stat().st_mtime
            and _binary_ok(binary) and os.access(binary, os.X_OK)):
        return binary
    flags = (["-O1", "-g", "-fsanitize=address,undefined", "-fno-omit-frame-pointer"]
             if sanitize else ["-O2", "-pipe", "-fmax-errors=3"])
    temporary = binary.with_name(binary.name + f".{os.getpid()}.tmp")
    proc = subprocess.run(
        [os.environ.get("RUNNER_CXX", "g++"), "-std=c++17", *flags,
         str(path), "-o", str(temporary)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        try:
            temporary.unlink()
        except OSError:
            pass
        raise RuntimeError(f"не собирается: {path}\n{proc.stderr[:2000]}")
    os.replace(temporary, binary)
    return binary


def _limits(mem_mb: int):
    def apply():
        os.setsid()
        if mem_mb <= 0:
            return
        limit = mem_mb * 1024 * 1024
        for resource_id in (resource.RLIMIT_DATA, resource.RLIMIT_STACK):
            try:
                resource.setrlimit(resource_id, (limit, limit))
            except (ValueError, OSError):
                pass
    return apply


def run(program: Program, data: str, time_s: float, mem_mb: int = 256,
        args: tuple[str, ...] = (), sanitize: bool = False) -> Result:
    override = os.environ.get("RUNNER_MEM_MB")
    if override:
        mem_mb = int(override)
    binary = build(program, sanitize)
    python = os.environ.get("RUNNER_PYTHON") or (
        "/usr/bin/python3" if sys.platform.startswith("linux") and Path("/usr/bin/python3").exists()
        else sys.executable)
    cmd = [python, "-B", str(binary)] if program.language == "python3" else [str(binary)]
    cmd.extend(args)
    started = time.monotonic()
    env = dict(os.environ)
    env["ASAN_OPTIONS"] = "detect_leaks=0:abort_on_error=1"
    env["UBSAN_OPTIONS"] = "halt_on_error=0:print_stacktrace=0"
    env.setdefault("PYTHONINTMAXSTRDIGITS", "0")
    if sys.platform.startswith("linux"):
        env.setdefault("LANG", "C.UTF-8")
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, preexec_fn=_limits(mem_mb), env=env,
    )
    try:
        out, err = proc.communicate(data, timeout=time_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.communicate()
        return Result("TLE", "", "", time.monotonic() - started)
    elapsed = time.monotonic() - started
    if "AddressSanitizer" in err or "runtime error:" in err:
        return Result("UB", out, err[-2000:], elapsed)
    if proc.returncode != 0:
        return Result("RE", out, err[-2000:], elapsed)
    return Result("OK", out, err[-2000:], elapsed)


def same_output(left: str, right: str) -> bool:
    return left.split() == right.split()


def judge(candidate: Result, reference: Result, time_s: float) -> str:
    if candidate.verdict == "TLE" or candidate.elapsed > time_s:
        return "TLE"
    if candidate.verdict == "RE":
        return "RE"
    if not same_output(candidate.out, reference.out):
        return "WA"
    return "PASS"
