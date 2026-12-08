"""Blind hand-grading sheets, and the agreement / score report once they are filled in.

  python scripts/grading.py make     # artifacts/grading/{shared_saad,shared_manit,saad,manit}.{csv,html} + key.json
  python scripts/grading.py report   # weighted kappa on the shared 30, then scores per setup

Each sheet is shuffled and hides the setup. Read the items in the .html file (question, key points,
answer, and the gold code at the pinned commit); type scores into the .csv. Fill `score` with 0, 1 or 2:
2 = every key point and nothing wrong; 1 = some key points or one minor error; 0 = wrong or missing.
For the shared 30, resolve disagreements together and write the agreed score in `final`.
"""
import csv
import html
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from repoqa.pipeline import ART  # noqa: E402
from repoqa.repos import REPOS, ROOT, read_lines  # noqa: E402
from repoqa.schema import Question, read_jsonl  # noqa: E402
from repoqa.stats import weighted_kappa  # noqa: E402

SETUPS = ["closed-book", "window+hybrid", "ast+hybrid+graph"]
DIR = ART / "grading"
N_SHARED = 30
FIELDS = ["item", "score", "notes", "question"]


def gold_code(q: Question) -> str:
    """The gold spans as numbered source lines, one block per span."""
    out = []
    for path, a, b in q.gold:
        lines = read_lines(q.repo, path)
        body = "".join(f"{n:>5}  {lines[n - 1]}" for n in range(a, b + 1))
        out.append(f"# {path}:{a}-{b}\n{body}")
    return "\n".join(out)


def render_html(name: str, rows: list[dict], qs: dict) -> str:
    e = html.escape
    parts = [f"<!DOCTYPE html><meta charset=utf-8><title>{e(name)}</title><style>"
             "body{font:15px/1.5 system-ui;max-width:960px;margin:2em auto;padding:0 1em}"
             "section{border-top:2px solid #888;padding:1em 0}pre{white-space:pre-wrap;background:#f4f4f4;padding:.8em}"
             "code{font-size:13px}.k{background:#eef6ee;padding:.5em 1em}</style>",
             f"<h1>{e(name)}: {len(rows)} items</h1><p>Score 2 = every key point and nothing wrong; "
             "1 = some key points or one minor error; 0 = wrong or missing. Type scores into "
             f"<b>{e(name)}.csv</b>.</p>"]
    for it in rows:
        q = qs[it["qid"]]
        kp = "".join(f"<li>{e(k)}</li>" for k in q.key_points)
        parts.append(f"<section id={it['item']}><h2>{it['item']}</h2><p><b>Question:</b> {e(q.question)}</p>"
                     f"<div class=k><b>Key points</b><ul>{kp}</ul></div><h3>Answer</h3><pre>{e(it['answer'])}</pre>"
                     f"<details><summary>Gold code</summary><pre><code>{e(gold_code(q))}</code></pre></details></section>")
    return "".join(parts)


def make():
    qs = {q.qid: q for r in REPOS for q in read_jsonl(ROOT / "data" / "questions" / f"{r}.jsonl", Question)}
    items = []
    for s in SETUPS:
        for line in (ART / "answers" / f"{s}.jsonl").read_text().splitlines():
            a = json.loads(line)
            items.append({"qid": a["qid"], "setup": s, "answer": a["text"]})
    if len(items) != 3 * len(qs):
        sys.exit(f"expected {3 * len(qs)} answers, found {len(items)}; run scripts/answer.py first")
    rng = random.Random(0)
    rng.shuffle(items)
    for i, it in enumerate(items):
        it["item"] = f"A{i + 1:03d}"
    shared, rest = items[:N_SHARED], items[N_SHARED:]
    half = len(rest) // 2
    DIR.mkdir(parents=True, exist_ok=True)

    def write(name, rows):
        with (DIR / f"{name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, FIELDS + (["final"] if name.startswith("shared") else []))
            w.writeheader()
            for it in rows:
                w.writerow({"item": it["item"], "score": "", "notes": "", "question": qs[it["qid"]].question})
        (DIR / f"{name}.html").write_text(render_html(name, rows, qs))

    write("shared_saad", shared)
    write("shared_manit", shared)
    write("saad", rest[:half])
    write("manit", rest[half:])
    (DIR / "key.json").write_text(json.dumps({it["item"]: [it["qid"], it["setup"]] for it in items}, indent=1))
    print(f"wrote {DIR}: 30 shared items for both graders, {half} for saad, {len(rest) - half} for manit")


def read(name):
    with (DIR / f"{name}.csv").open() as f:
        return list(csv.DictReader(f))


def report():
    key = json.loads((DIR / "key.json").read_text())
    a, b = read("shared_saad"), read("shared_manit")
    sa = {r["item"]: int(r["score"]) for r in a}
    sb = {r["item"]: int(r["score"]) for r in b}
    items = sorted(sa)
    print(f"quadratic-weighted kappa on {len(items)} shared answers: "
          f"{weighted_kappa([sa[i] for i in items], [sb[i] for i in items]):.3f}")
    final = {r["item"]: int(r["final"] or r["score"]) for r in a}
    for name in ("saad", "manit"):
        final.update({r["item"]: int(r["score"]) for r in read(name)})
    answers = {}
    for s in SETUPS:
        for line in (ART / "answers" / f"{s}.jsonl").read_text().splitlines():
            x = json.loads(line)
            answers[(x["qid"], s)] = x
    by = defaultdict(list)
    for item, (qid, s) in key.items():
        by[s].append((final[item], answers[(qid, s)]))
    print("\n| setup | n | mean score | share 2 | grounded | on target | unfinished |\n| --- | --- | --- | --- | --- | --- | --- |")
    for s in SETUPS:
        rows = by[s]
        n = len(rows)
        print(f"| `{s}` | {n} | {sum(x for x, _ in rows) / n:.2f} | {sum(x == 2 for x, _ in rows) / n:.0%} "
              f"| {sum(a['grounded'] for _, a in rows) / n:.0%} | {sum(a['on_target'] for _, a in rows) / n:.0%} "
              f"| {sum(not a['finished'] for _, a in rows)} |")


if __name__ == "__main__":
    {"make": make, "report": report}[sys.argv[1]]()
