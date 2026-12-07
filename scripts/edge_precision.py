"""Sample call-graph edges for the hand precision check, then report once labelled.

  python scripts/edge_precision.py make      # artifacts/edges/sample.csv (50 edges, seed 0)
  python scripts/edge_precision.py report    # precision overall and by how / repo

Fill the `correct` column with 1 (edge is right) or 0 (wrong). Optional `notes`.
An edge is correct when the caller really calls that callee (same meaning as the
resolution rules: self.m, same-module name, import, or C() -> C / C.__init__).
"""
from __future__ import annotations

import csv
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from repoqa.expand import make_expander  # noqa: E402
from repoqa.pipeline import ART, Index  # noqa: E402
from repoqa.repos import REPOS, read_lines  # noqa: E402

DIR = ART / "edges"
SAMPLE = DIR / "sample.csv"
SAMPLE_MD = DIR / "sample.md"
SEED = 0
N = 50                                  # 25 per repo
FIELDS = ["item", "repo", "how", "src", "dst", "caller", "callee", "snippet_caller",
          "snippet_callee", "correct", "notes"]


def _snippet(repo: str, path: str, start: int, end: int, focus: str | None = None,
             window: int = 10) -> str:
    """Lines start..end, centred on the first line that mentions `focus` when possible."""
    lines = read_lines(repo, path)
    a, b = start, end
    if focus:
        short = focus.rsplit(".", 1)[-1]
        hits = [i for i in range(start, end + 1)
                if short in lines[i - 1] and i - 1 < len(lines)]
        if hits:
            mid = hits[0]
            a = max(start, mid - 2)
            b = min(end, mid + window)
    else:
        b = min(end, start + window)
    return "".join(f"{i}|{lines[i - 1]}" for i in range(a, b + 1)).rstrip()


def _write_md(rows: list[dict]) -> None:
    parts = ["# Edge precision sample (seed 0)",
             "",
             "Mark each edge **correct** (1) or **wrong** (0) in `sample.csv`.",
             "An edge is correct when the caller really invokes that callee under our rules",
             "(`self.m()`, same-module name, import, or `C()` → `C` / `C.__init__`).",
             ""]
    for r in rows:
        parts += [
            f"## {r['item']} · `{r['how']}` · {r['repo']}",
            f"- **{r['src']}** → **{r['dst']}**",
            f"- caller `{r['caller']}` · callee `{r['callee']}`",
            "",
            "```",
            r["snippet_caller"],
            "```",
            "",
            "```",
            r["snippet_callee"],
            "```",
            "",
        ]
    SAMPLE_MD.write_text("\n".join(parts))


def make():
    rng = random.Random(SEED)
    per_repo = N // len(REPOS)
    rows = []
    item = 0
    for repo in REPOS:
        print(f"building graph for {repo}...")
        idx = Index(repo, "ast")
        exp = make_expander(repo, idx.chunks)
        table, edges = exp.table, exp.edges
        print(f"  {len(edges)} edges  {dict(Counter(e.how for e in edges))}")

        by_how = defaultdict(list)
        for e in edges:
            by_how[e.how].append(e)
        # Stratify by how so self / import / same_module all show up.
        kinds = sorted(by_how)
        base, extra = divmod(per_repo, len(kinds)) if kinds else (0, 0)
        quota = {h: base + (i < extra) for i, h in enumerate(kinds)}
        # If a how-bucket is too small, spill the remainder into the others.
        picked = []
        leftover = 0
        for h in kinds:
            pool = list(by_how[h])
            rng.shuffle(pool)
            take = min(quota[h], len(pool))
            picked.extend(pool[:take])
            leftover += quota[h] - take
        if leftover:
            rest = [e for h in kinds for e in by_how[h] if e not in picked]
            rng.shuffle(rest)
            picked.extend(rest[:leftover])
        rng.shuffle(picked)

        for e in picked:
            item += 1
            src, dst = table.symbols[e.src], table.symbols[e.dst]
            rows.append({
                "item": f"E{item:02d}",
                "repo": repo,
                "how": e.how,
                "src": e.src,
                "dst": e.dst,
                "caller": f"{src.path}:{src.start}-{src.end}",
                "callee": f"{dst.path}:{dst.start}-{dst.end}",
                "snippet_caller": _snippet(repo, src.path, src.start, src.end, focus=e.dst),
                "snippet_callee": _snippet(repo, dst.path, dst.start, dst.end),
                "correct": "",
                "notes": "",
            })

    DIR.mkdir(parents=True, exist_ok=True)
    with SAMPLE.open("w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    _write_md(rows)
    how = Counter(r["how"] for r in rows)
    print(f"wrote {SAMPLE} and {SAMPLE_MD}")
    print(f"  {len(rows)} edges, seed {SEED}, by how: {dict(how)}")
    print("Fill `correct` in the CSV with 1 or 0, then: python scripts/edge_precision.py report")


def report():
    if not SAMPLE.exists():
        sys.exit(f"missing {SAMPLE}; run make first")
    with SAMPLE.open() as f:
        rows = list(csv.DictReader(f))
    labelled = [r for r in rows if r["correct"].strip() in {"0", "1"}]
    if len(labelled) < len(rows):
        print(f"warning: {len(rows) - len(labelled)} edges still unlabelled")
    if not labelled:
        sys.exit("no labelled edges yet")
    ok = sum(int(r["correct"]) for r in labelled)
    print(f"precision: {ok}/{len(labelled)} = {ok / len(labelled):.3f}")
    for key in ("how", "repo"):
        print(f"\nby {key}:")
        groups = defaultdict(list)
        for r in labelled:
            groups[r[key]].append(int(r["correct"]))
        for k in sorted(groups):
            g = groups[k]
            print(f"  {k:12} {sum(g)}/{len(g)} = {sum(g) / len(g):.3f}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "make"
    if cmd == "make":
        make()
    elif cmd == "report":
        report()
    else:
        sys.exit(f"usage: {sys.argv[0]} make|report")
