"""Collect public Codeforces contest countertests into JSONL."""
import argparse
import hashlib
import json
import re
import sys
import tempfile
import time
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen

from html_tree import Node, Tree

BASE = "https://codeforces.com"
SUBMISSION = re.compile(r"/contest/(\d+)/submission/(\d+)/?")
INDEX = re.compile(r"[A-Za-z0-9]+")


class FetchError(Exception):
    pass


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(data)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


class Client:
    def __init__(self, cache, refresh):
        self.cache, self.refresh = cache, refresh
        self.next_request = 0.0
        self.session = {}

    def get(self, path):
        if path in self.session:
            return self.session[path]
        key = hashlib.sha256(path.encode()).hexdigest()
        dest = self.cache / key
        if dest.exists() and not self.refresh:
            data = dest.read_bytes()
        else:
            time.sleep(max(0, self.next_request-time.monotonic()))
            self.next_request = time.monotonic()+2.2
            try:
                request = Request(BASE + path, headers={"User-Agent": "CF-Countertest-Dataset/0.1"})
                with urlopen(request, timeout=25) as response:
                    response_url = response.url
                    if urlsplit(response_url).hostname != "codeforces.com":
                        raise FetchError("unexpected redirect")
                    data = response.read(64*1024*1024+1)
                    if len(data) > 64*1024*1024:
                        raise FetchError("response exceeds 64 MiB")
            except (URLError, TimeoutError) as exc:
                raise FetchError(str(exc)) from exc
            if not path.startswith("/api/"):
                dom = Tree(data.decode("utf-8", errors="replace")).root
                if (any(n.attrs.get("id") == "challenge-form" for n in dom.nodes())
                        or urlsplit(response_url).path in ("/enter", "/login")):
                    raise FetchError("page requires authentication or a browser challenge")
            else:
                self.decode_api(data)
            atomic_write(dest, data)
        self.session[path] = data
        return data

    @staticmethod
    def decode_api(data):
        try:
            obj = json.loads(data)
            if obj["status"] == "OK" and isinstance(obj["result"], list):
                return obj["result"]
            raise FetchError(str(obj.get("comment", "unexpected API response")))
        except (ValueError, KeyError, TypeError, AttributeError) as exc:
            raise FetchError("invalid API response") from exc

    def api(self, method, **params):
        return self.decode_api(self.get("/api/" + method + "?" + urlencode({"lang": "en", **params})))


def public_links(html, contest):
    """A link must occur in a row whose hack ID matches; ambiguity is rejected."""
    dom = Tree(html.decode("utf-8", errors="replace")).root
    result = {}
    for row in dom.nodes("tr"):
        marker = row.attrs.get("data-hack-id")
        if not marker:
            first = next((n for n in row.children if isinstance(n, Node) and n.tag == "td"), None)
            marker = first.text().strip() if first else ""
        if not marker.isascii() or not marker.isdecimal():
            continue
        ids = set()
        for anchor in row.nodes("a"):
            url = urlsplit(anchor.attrs.get("href") or "")
            match = SUBMISSION.fullmatch(url.path)
            if (not url.netloc or url.netloc == "codeforces.com") and match and int(match[1]) == contest:
                ids.add(int(match[2]))
        result.setdefault(int(marker), set()).update(ids)
    return result


def submission_source(html, contest, index):
    dom = Tree(html.decode("utf-8", errors="replace")).root
    source = next((n for n in dom.nodes("pre") if n.attrs.get("id") == "program-source-text"), None)
    if source is None:
        return None
    expected = {f"/contest/{contest}/problem/{index}", f"/problemset/problem/{contest}/{index}"}
    if not any(urlsplit(a.attrs.get("href") or "").path.rstrip("/") in expected for a in dom.nodes("a")
               if urlsplit(a.attrs.get("href") or "").netloc in ("", "codeforces.com")):
        return None
    return source.text() or None


def collect(client, contest, limit, enrich, stats):
    hacks = client.api("contest.hacks", contestId=contest)
    selected = {}
    for item in hacks:
        problem = item.get("problem") or {}
        index = problem.get("index")
        if (item.get("verdict") == "HACK_SUCCESSFUL" and type(item.get("id")) is int
                and isinstance(index, str) and INDEX.fullmatch(index)):
            selected.setdefault(item["id"], item)
    selected = sorted(selected.values(), key=lambda item: item["id"], reverse=True)[:limit]
    if not selected:
        return
    links = {}
    if enrich:
        try:
            links = public_links(client.get(f"/contest/{contest}/hacks?locale=en"), contest)
        except FetchError as exc:
            print(f"{contest}: hacks HTML: {exc}", file=sys.stderr)
            stats["enrichment_fetch_errors"] += 1
    for item in selected:
        hack_id = item["id"]
        problem = item["problem"]
        index = problem["index"]
        raw = item.get("test")
        manual = (item.get("judgeProtocol") or {}).get("manual")
        is_manual = manual is True or manual == "true"
        test = raw if is_manual and isinstance(raw, str) and raw else None
        row = dict(schema_version=1, contest_id=contest, hack_id=hack_id, problem_index=index,
                   problem_name=problem.get("name"), problem_url=f"{BASE}/contest/{contest}/problem/{index}",
                   verdict=item["verdict"], created_at=item.get("creationTimeSeconds"),
                   test_input=test, test_raw=raw, test_kind=("manual" if is_manual else
                       "generator" if manual is False or manual == "false" else "unknown"),
                   submission_id=None, source_url=None, source=None, statement_html=None)
        if enrich:
            ids = links.get(hack_id, set())
            if len(ids) == 1:
                sid, = ids
                path = f"/contest/{contest}/submission/{sid}"
                row.update(submission_id=sid, source_url=BASE+path)
                try:
                    row["source"] = submission_source(client.get(path), contest, index)
                except FetchError:
                    stats["enrichment_fetch_errors"] += 1
            try:
                path = f"/contest/{contest}/problem/{index}?locale=en"
                markup = client.get(path).decode("utf-8", errors="replace")
                dom = Tree(markup).root
                statement = next((n for n in dom.nodes()
                                  if "problem-statement" in (n.attrs.get("class") or "").split()), None)
                if statement is not None and statement.children:
                    row["statement_html"] = markup[statement.start:statement.end]
            except FetchError:
                stats["enrichment_fetch_errors"] += 1
        row["has_triplet"] = all(row[k] is not None for k in ("test_input", "source", "statement_html"))
        yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contest", type=int, action="append", default=[], help="repeat for multiple contests")
    p.add_argument("--recent", type=int, default=0, help="include N recent finished public rounds")
    p.add_argument("--per-contest", type=int, default=50)
    p.add_argument("--enrich", action="store_true", help="attempt public statement and exact linked source")
    p.add_argument("--complete-only", action="store_true", help="emit only linked input/source/statement rows")
    p.add_argument("--out", type=Path, default=Path("hacks.jsonl"))
    p.add_argument("--cache", type=Path, default=Path(".cf-cache"))
    p.add_argument("--refresh", action="store_true")
    args = p.parse_args()
    if (not args.contest and not args.recent or args.recent < 0 or args.per_contest < 1
            or any(i < 1 for i in args.contest) or args.complete_only and not args.enrich):
        p.error("provide positive contest IDs or --recent N; --complete-only requires --enrich")
    client = Client(args.cache, args.refresh)
    try:
        contests = client.api("contest.list", gym="false")
    except FetchError as exc:
        print(f"contest.list: {exc}", file=sys.stderr)
        return 2
    finished = {c["id"]: c for c in contests if c.get("phase") == "FINISHED"}
    latest = sorted(finished, key=lambda i: (finished[i].get("startTimeSeconds", 0), i), reverse=True)
    requested = list(dict.fromkeys(args.contest + latest[:args.recent]))
    stats = dict(contests_ok=0, contests_failed=0, successful_hacks=0, manual_inputs=0,
                 linked_sources=0, triplets=0, emitted=0, enrichment_fetch_errors=0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=args.out.parent, delete=False) as stream:
        temp = Path(stream.name)
        try:
            for cid in requested:
                if cid not in finished:
                    stats["contests_failed"] += 1
                    print(f"{cid}: not a finished public contest in contest.list", file=sys.stderr)
                    continue
                try:
                    for row in collect(client, cid, args.per_contest, args.enrich, stats):
                        stats["successful_hacks"] += 1
                        stats["manual_inputs"] += row["test_input"] is not None
                        stats["linked_sources"] += row["source"] is not None
                        stats["triplets"] += row["has_triplet"]
                        if not args.complete_only or row["has_triplet"]:
                            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                            stats["emitted"] += 1
                except FetchError as exc:
                    stats["contests_failed"] += 1
                    print(f"{cid}: {exc}", file=sys.stderr)
                else:
                    stats["contests_ok"] += 1
            stream.close()
            if stats["contests_ok"]:
                temp.replace(args.out)
                atomic_write(args.out.with_suffix(args.out.suffix + ".stats.json"),
                             (json.dumps(stats, indent=2) + "\n").encode())
        finally:
            temp.unlink(missing_ok=True)
    print(json.dumps(stats, ensure_ascii=False))
    return 2 if not stats["contests_ok"] else int(bool(stats["contests_failed"]
                                                     or args.complete_only and not stats["emitted"]))


if __name__ == "__main__":
    raise SystemExit(main())
