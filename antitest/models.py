from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from hashlib import sha256
from typing import Literal


@dataclass(frozen=True)
class Program:
    language: Literal["python3", "cpp17"]
    code: str

    def __post_init__(self):
        if self.language not in ("python3", "cpp17") or not self.code.strip():
            raise ValueError("program: use python3/cpp17 and nonempty source code")

    @property
    def id(self) -> str:
        return sha256(f"{self.language}\0{self.code}".encode()).hexdigest()[:16]


@dataclass(frozen=True)
class Seed:
    input: str
    output: str | None = None
    origin: str = "user"
    official: bool = False


@dataclass(frozen=True)
class Limits:
    time_ms: int = 1500
    memory_mb: int = 256

    def __post_init__(self):
        if not 1 <= self.time_ms <= 60000 or not 16 <= self.memory_mb <= 4096:
            raise ValueError("limits: time_ms 1..60000, memory_mb 16..4096")


@dataclass(frozen=True)
class IntegerDomain:
    """A fixed tuple of bounded integers or n followed by n bounded integers."""

    kind: Literal["int_vector", "int_tuple"]
    minimum: int
    maximum: int
    min_size: int
    max_size: int
    distinct: bool = False

    def __post_init__(self):
        if self.kind not in ("int_vector", "int_tuple"):
            raise ValueError("domain: expected int_vector or int_tuple")
        if self.kind == "int_tuple" and self.min_size != self.max_size:
            raise ValueError("domain: int_tuple requires a fixed size")
        if not 0 <= self.min_size <= self.max_size <= 100000:
            raise ValueError("domain: sizes must be ordered and in 0..100000")
        if not -(2**63) <= self.minimum <= self.maximum < 2**63:
            raise ValueError("domain: ordered signed 64-bit bounds are required")
        if self.distinct and self.max_size > self.maximum - self.minimum + 1:
            raise ValueError("domain: not enough values for distinct inputs")

    def read(self, data: str) -> tuple[int, ...] | None:
        if re.fullmatch(r"[0-9+\- \t\r\n]*", data) is None:
            return None
        try:
            values = tuple(map(int, data.split()))
        except ValueError:
            return None
        if self.kind == "int_vector":
            if not values or values[0] != len(values) - 1:
                return None
            values = values[1:]
        if not self.min_size <= len(values) <= self.max_size:
            return None
        if any(not self.minimum <= value <= self.maximum for value in values):
            return None
        if self.distinct and len(values) != len(set(values)):
            return None
        return values

    def write(self, values: tuple[int, ...]) -> str:
        body = " ".join(map(str, values)) + "\n"
        if self.kind == "int_vector":
            return f"{len(values)}\n{body}"
        return body


@dataclass(frozen=True)
class Task:
    id: str
    statement: str
    source: str
    candidates: tuple[Program, ...] = ()
    references: tuple[Program, ...] = ()
    seeds: tuple[Seed, ...] = ()
    limits: Limits = field(default_factory=Limits)
    domain: IntegerDomain | None = None
    comparison: Literal["tokens", "exact", "checker", "unknown"] = "unknown"
    validator: Program | None = None
    checker: Program | None = None
    generator: Program | None = None
    generator_args: tuple[tuple[str, ...], ...] = ()
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.id.strip() or not self.statement.strip():
            raise ValueError("task: id and statement are required")
        if self.comparison not in ("tokens", "exact", "checker", "unknown"):
            raise ValueError("task: unsupported comparison")
        if self.comparison == "checker" and self.checker is None:
            raise ValueError("task: checker source is required")

    def as_dict(self) -> dict:
        return {"schema_version": 1, **asdict(self)}

    @classmethod
    def from_dict(cls, data: dict) -> Task:
        data = dict(data)
        if data.pop("schema_version", 1) != 1:
            raise ValueError("unsupported schema_version")
        for name in ("validator", "checker", "generator"):
            if data.get(name) is not None:
                data[name] = Program(**data[name])
        for name in ("candidates", "references"):
            data[name] = tuple(Program(**entry) for entry in data.get(name, ()))
        data["seeds"] = tuple(Seed(**entry) for entry in data.get("seeds", ()))
        data["limits"] = Limits(**data.get("limits", {}))
        if data.get("domain") is not None:
            data["domain"] = IntegerDomain(**data["domain"])
        data["generator_args"] = tuple(tuple(args) for args in data.get("generator_args", ()))
        return cls(**data)
