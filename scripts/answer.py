"""Generate LLM answers for the three setups, once each, cached in artifacts/answers/<setup>.jsonl.

Usage:
  python scripts/answer.py --runs artifacts/runs/<commit> --dry-run    # prompt sizes and cost, no API calls
  python scripts/answer.py --runs artifacts/runs/<commit> [--limit 2]  # call the API
Reads ANTHROPIC_API_KEY from the environment or from .env. Answers already cached are never regenerated.
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from repoqa.answer import ask, build_prompt, citations, grounded, on_target  # noqa: E402
from repoqa.metrics import parse_id  # noqa: E402
from repoqa.pipeline import ART, Index  # noqa: E402
from repoqa.repos import REPOS, ROOT  # noqa: E402
from repoqa.schema import Question, RunRecord, read_jsonl  # noqa: E402

SETUPS = ["closed-book", "window+hybrid", "ast+hybrid+graph"]
PRICE_IN, PRICE_OUT = 0.10 / 1e6, 0.50 / 1e6       # Haiku 5.5, prompts under 100k tokens


def load_env():
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--setups", nargs="*", default=SETUPS)
    ap.add_argument("--limit", type=int, help="at most this many new answers per setup")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    qs = [q for r in REPOS for q in read_jsonl(ROOT / "data" / "questions" / f"{r}.jsonl", Question)]
    client = None
    if not args.dry_run:
        load_env()
        import anthropic
        client = anthropic.Anthropic()

    idx = {}
    for setup in args.setups:
        out = ART / "answers" / f"{setup}.jsonl"
        done = {json.loads(l)["qid"] for l in out.read_text().splitlines()} if out.exists() else set()
        runs = None
        if setup != "closed-book":
            runs = {r.qid: r for r in read_jsonl(args.runs / f"{setup}.jsonl", RunRecord)}
        new, in_tok = 0, 0
        for q in qs:
            if q.qid in done or (args.limit is not None and new >= args.limit):
                continue
            chunks, packed = None, []
            if runs is not None:
                key = (q.repo, setup.split("+")[0])
                if key not in idx:
                    idx[key] = Index(*key)
                packed = runs[q.qid].packed
                chunks = [idx[key].by_id[c] for c in packed]
            system, user = build_prompt(q.repo, REPOS[q.repo]["commit"][:7], chunks, q.question)
            if args.dry_run:
                in_tok += (len(system) + len(user)) // 3       # rough: ~3 characters per token
                new += 1
                continue
            a = ask(client, system, user)
            cites = citations(a["text"])
            spans = [parse_id(c) for c in packed]
            rec = {"qid": q.qid, "setup": setup, "runs": str(args.runs), "packed": packed, **a,
                   "citations": cites, "grounded": grounded(cites, spans), "on_target": on_target(cites, q.gold)}
            out.parent.mkdir(parents=True, exist_ok=True)
            with out.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            new += 1
            flag = "" if a["finished"] else f"  UNFINISHED ({a['stop_reason']})"
            print(f"{setup} {q.qid}: {a['input_tokens']} in / {a['output_tokens']} out{flag}", flush=True)
        if args.dry_run:
            print(f"{setup}: {new} answers to generate, ~{in_tok} input tokens, ~${in_tok * PRICE_IN:.3f} input")
    if args.dry_run:
        print(f"Output at most {MAX_OUT} tokens per answer: worst case ${MAX_OUT * PRICE_OUT * 120:.2f} for 120 answers")


MAX_OUT = 16000

if __name__ == "__main__":
    main()
