"""Reviewed formats and independent exact answers for two synthetic tasks."""
import re
from dataclasses import dataclass

INTEGER = re.compile(rb"[+-]?[0-9]{1,10}")


def rows_of_integers(data, max_lines):
    rows = data.splitlines()
    if not rows or len(rows) > max_lines:
        return None
    result = []
    for row in rows:
        tokens = row.split()
        if not tokens or len(tokens) > 64 or any(not INTEGER.fullmatch(t) for t in tokens):
            return None
        result.append(tuple(map(int, tokens)))
    return result


def encode(rows):
    return "".join(" ".join(map(str, row)) + "\n" for row in rows).encode()


def graph(n, edges):
    return encode([(n, len(edges)), *edges])


def ranges(values, queries):
    return encode([(len(values), len(queries)), values, *queries])


@dataclass(frozen=True)
class Route:
    family: str = "route"

    def parse(self, data):
        rows = rows_of_integers(data, 436)
        if not rows or len(rows[0]) != 2:
            return None
        (n, m), *edges = rows
        if not 1 <= n <= 30 or m != len(edges) or m > n*(n-1)//2:
            return None
        seen = set()
        for edge in edges:
            if len(edge) != 2:
                return None
            u, v = edge
            key = min(u, v), max(u, v)
            if u == v or min(u, v) < 1 or max(u, v) > n or key in seen:
                return None
            seen.add(key)
        return n, edges

    def accepts(self, data):
        return self.parse(data) is not None

    def oracle(self, data):
        n, edges = self.parse(data)
        # Relax undirected edges synchronously. Round k covers paths of <= k edges.
        dist = [n + 1] * (n + 1)
        dist[1] = 0
        for _ in range(n - 1):
            after = dist.copy()
            for a, b in edges:
                after[b] = min(after[b], dist[a] + 1)
                after[a] = min(after[a], dist[b] + 1)
            if after == dist:
                break
            dist = after
        answer = dist[n] if dist[n] < n else -1
        return f"{answer}\n".encode(), "bounded edge relaxation"

    def targeted(self):
        return {
            "singleton": [graph(1, []), graph(2, []), graph(3, [(1, 2)])],
            "ordering": [graph(2, [(2, 1)]), graph(4, [(1, 2), (3, 2), (4, 3)])],
            "branches": [graph(5, [(1, 2), (2, 5), (1, 3), (3, 4), (4, 5)]),
                         graph(5, [(1, 3), (3, 4), (4, 5), (1, 2), (2, 5)])],
        }

    def random_case(self, rng):
        n = rng.randint(1, 12)
        edges = [(a, b) for a in range(1, n) for b in range(a+1, n+1)]
        rng.shuffle(edges)
        subset = edges[:rng.randrange(len(edges)+1)]
        return graph(n, [(b, a) if rng.getrandbits(1) else (a, b) for a, b in subset])

    def reductions(self, data):
        n, edges = self.parse(data)
        for i in range(len(edges)):
            yield graph(n, edges[:i] + edges[i+1:])
        for drop in range(2, n):
            kept = [(a - (a > drop), b - (b > drop)) for a, b in edges if drop not in (a, b)]
            yield graph(n-1, kept)
        if n > 1:
            yield graph(1, [])


@dataclass(frozen=True)
class RangeSum:
    family: str = "range_sum"

    def parse(self, data):
        rows = rows_of_integers(data, 66)
        if not rows or len(rows) < 3 or len(rows[0]) != 2:
            return None
        (n, q), values, *queries = rows
        if not (1 <= n == len(values) <= 64 and 1 <= q == len(queries) <= 64):
            return None
        if any(abs(x) > 10**9 for x in values):
            return None
        if any(len(p) != 2 or not 1 <= p[0] <= p[1] <= n for p in queries):
            return None
        return values, queries

    def accepts(self, data):
        return self.parse(data) is not None

    def oracle(self, data):
        values, queries = self.parse(data)
        return encode([(sum(values[l-1:r]),) for l, r in queries]), "direct summation of each inclusive interval"

    def targeted(self):
        return {
            "endpoints": [ranges([4, -2], [(1, 1), (1, 2), (2, 2)]),
                          ranges([0, 7, 0], [(2, 2), (1, 2), (2, 2)])],
            "singleton": [ranges([0], [(1, 1)]), ranges([-1], [(1, 1)])],
            "width": [ranges([10**9]*4, [(1, 4)]), ranges([-10**9]*3, [(1, 3)])],
        }

    def random_case(self, rng):
        n = rng.randint(1, 16)
        values = [rng.choice((-10**9, -1, 0, 1, 10**9, rng.randint(-50, 50))) for _ in range(n)]
        pairs = [sorted((rng.randint(1, n), rng.randint(1, n))) for _ in range(rng.randint(1, 10))]
        return ranges(values, pairs)

    def reductions(self, data):
        values, queries = self.parse(data)
        if len(queries) > 1:
            for q in queries:
                yield ranges(values, [q])
            for i in range(len(queries)):
                yield ranges(values, queries[:i] + queries[i+1:])
        for i in range(len(values)):
            # Remove an array position. Shift both endpoints and discard empty intervals.
            short = [(l - (l > i+1), r - (r >= i+1)) for l, r in queries]
            kept = [(l, r) for l, r in short if l <= r]
            if kept:
                yield ranges(values[:i] + values[i+1:], kept)
        for i, value in enumerate(values):
            for x in dict.fromkeys((0, 1 if value > 0 else -1, int(value/2))):
                if abs(x) < abs(value):
                    yield ranges((*values[:i], x, *values[i+1:]), queries)


STRUCTURED = {
    "4bf85ff577fd9903eeb24f7f808a196062438ad7054f20d640c2a241e990ad00": Route(),
    "75da14d6708af94f16181e553e90f7d7239bdd9bd3de009193a3fb791c7c9d06": RangeSum(),
}
