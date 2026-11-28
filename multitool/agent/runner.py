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


def build(program: Program) -> Path:
    path = program.path
    if program.language != "cpp17":
        return path
    binary = path.with_suffix(".bin")
    if binary.exists() and binary.stat().st_mtime >= path.stat().st_mtime:
        return binary
    proc = subprocess.run(
        ["g++", "-O2", "-std=c++17", "-Wno-c++11-narrowing", "-I", str(INCLUDE),
         "-o", str(binary), str(path)],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"не собирается: {path}\n{proc.stderr[:2000]}")
    return binary


def _limits(mem_mb: int):
    def apply():
        os.setsid()
        limit = mem_mb * 1024 * 1024
        for resource_id in (resource.RLIMIT_DATA, resource.RLIMIT_STACK):
            try:
                resource.setrlimit(resource_id, (limit, limit))
            except (ValueError, OSError):
                pass
    return apply


def run(program: Program, data: str, time_s: float, mem_mb: int = 256,
        args: tuple[str, ...] = ()) -> Result:
    binary = build(program)
    cmd = [sys.executable, "-B", str(binary)] if program.language == "python3" else [str(binary)]
    cmd.extend(args)
    started = time.monotonic()
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, preexec_fn=_limits(mem_mb),
        env={**os.environ, "PYTHONINTMAXSTRDIGITS": "0"},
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
