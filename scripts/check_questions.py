"""Validate a question file against the pinned repo.

Usage: python scripts/check_questions.py data/questions/flask.jsonl
Exits non-zero if anything is wrong.
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from repoqa.repos import REPOS, read_lines, repo_root  # noqa: E402

SPANS = {"locate": (1, 1), "explain": (1, 2), "cross_file": (2, 4)}
FIELDS = {"qid", "repo", "type", "has_identifier", "split", "question", "gold", "key_points", "author"}


def main(path: str) -> int:
    errors, qs = [], [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    seen = set()
    for q in qs:
        qid = q.get("qid", "?")
        err = lambda m: errors.append(f"{qid}: {m}")  # noqa: E731
        if set(q) != FIELDS:
            err(f"fields differ: missing {FIELDS - set(q)}, extra {set(q) - FIELDS}")
            continue
        if qid in seen:
            err("duplicate qid")
        seen.add(qid)
        if q["repo"] not in REPOS:
            err(f"unknown repo {q['repo']}")
            continue
        if q["type"] not in SPANS:
            err(f"bad type {q['type']}")
            continue
        if q["split"] != "test":
            err("split must be 'test'")
        lo, hi = SPANS[q["type"]]
        if not lo <= len(q["gold"]) <= hi:
            err(f"{q['type']} needs {lo}-{hi} gold spans, has {len(q['gold'])}")
        if q["type"] == "cross_file" and len({g[0] for g in q["gold"]}) < 2:
            err("cross_file spans must be in at least 2 files")
        if not 2 <= len(q["key_points"]) <= 4:
            err(f"needs 2-4 key points, has {len(q['key_points'])}")

        print(f"\n[{qid}] ({q['type']}, identifier={q['has_identifier']}) {q['question']}")
        src = REPOS[q["repo"]]["src"]
        for p, a, b in q["gold"]:
            if not p.startswith(src + "/"):
                err(f"{p} is outside indexed source {src}/")
            f = repo_root(q["repo"]) / p
            if not f.exists():
                err(f"{p} does not exist")
                continue
            lines = read_lines(q["repo"], p)
            if not 1 <= a <= b <= len(lines):
                err(f"{p}:{a}-{b} out of range (file has {len(lines)} lines)")
                continue
            print(f"    {p}:{a}-{b} ({b - a + 1} lines)  | {lines[a - 1].rstrip()}")

    types = Counter(q.get("type") for q in qs)
    ident = sum(bool(q.get("has_identifier")) for q in qs)
    print(f"\n{len(qs)} questions: " + ", ".join(f"{t} {types[t]}" for t in SPANS)
          + f"; with identifiers {ident}, without {len(qs) - ident}")
    for e in errors:
        print("ERROR", e)
    print("OK" if not errors else f"{len(errors)} error(s)")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "data/questions/flask.jsonl"))
