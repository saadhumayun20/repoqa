"""Run retrieval configs over the test questions, save RunRecords, print metric tables and P1-P3.

Usage: python scripts/evaluate.py [--configs window+bm25 ast+hybrid ...] [--budget 4000]
Graph configs are skipped until repoqa/expand.py exists.
Outputs: artifacts/runs/<commit>/<config>.jsonl and artifacts/tables/retrieval.<commit>[.b<budget>].md
"""
import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from repoqa import metrics  # noqa: E402
from repoqa.pipeline import ART, BUDGET, Config, Index, all_configs, run  # noqa: E402
from repoqa.repos import REPOS, ROOT  # noqa: E402
from repoqa.rerank import RerankCache  # noqa: E402
from repoqa.schema import Question, read_jsonl, write_jsonl  # noqa: E402
from repoqa.stats import holm, paired_bootstrap  # noqa: E402

PRE = [("P1", "ast+hybrid", "window+hybrid", None),
       ("P2", "ast+hybrid+graph", "ast+hybrid", "cross_file"),
       ("P3", "ast+hybrid+rr", "ast+hybrid", None)]


def commit() -> str:
    git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    dirty = git("status", "--porcelain", "--", "repoqa", "scripts")
    return git("rev-parse", "--short", "HEAD") + ("-dirty" if dirty else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*")
    ap.add_argument("--budget", type=int, default=BUDGET)
    args = ap.parse_args()

    has_graph = (ROOT / "repoqa" / "expand.py").exists()
    cfgs = [Config.parse(c) for c in args.configs] if args.configs else all_configs()
    skipped = [c.name for c in cfgs if c.graph and not has_graph]
    cfgs = [c for c in cfgs if not (c.graph and not has_graph)]

    qs = {r: read_jsonl(ROOT / "data" / "questions" / f"{r}.jsonl", Question) for r in REPOS}
    allq = [q for r in REPOS for q in qs[r]]
    tag = commit()
    run_dir = ART / "runs" / (tag if args.budget == BUDGET else f"{tag}.b{args.budget}")
    idx, rr = {}, {}

    results = {}                                   # config -> {qid: RunRecord}
    for cfg in cfgs:
        recs = {}
        for repo in REPOS:
            key = (repo, cfg.chunker)
            if key not in idx:
                idx[key] = Index(repo, cfg.chunker)
                rr[key] = RerankCache(ART / "rerank" / f"{repo}.{cfg.chunker}.json")
            for q in qs[repo]:
                recs[q.qid] = run(q, cfg, idx[key], rr[key], args.budget)
            rr[key].save()
        write_jsonl(run_dir / f"{cfg.name}.jsonl", list(recs.values()))
        results[cfg.name] = recs
        print(f"ran {cfg.name}", flush=True)

    r4k = {c: {q.qid: metrics.recall_at_budget(q, results[c][q.qid]) for q in allq} for c in results}

    def mean(xs):
        xs = list(xs)
        return sum(xs) / len(xs)

    lines = [f"# Retrieval results (commit {tag}, budget {args.budget}, {len(allq)} questions)", "",
             "| config | R@5 | R@10 | R@20 | R@4k | R@4k flask | R@4k django | R@4k cross_file | MRR | tokens |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for c, recs in results.items():
        row = [mean(metrics.recall_at_k(q, recs[q.qid], k) for q in allq) for k in (5, 10, 20)]
        row += [mean(r4k[c][q.qid] for q in allq)]
        row += [mean(r4k[c][q.qid] for q in qs[r]) for r in REPOS]
        row += [mean(r4k[c][q.qid] for q in allq if q.type == "cross_file")]
        row += [metrics.mrr(allq, recs)]
        lines.append(f"| `{c}` | " + " | ".join(f"{x:.3f}" for x in row)
                     + f" | {mean(r.packed_tokens for r in recs.values()):.0f} |")

    lines += ["", "## Pre-registered comparisons (Recall@4k, paired bootstrap within repo, Holm)", "",
              "| | compare | n | diff | 95% CI | p | Holm reject |", "| --- | --- | --- | --- | --- | --- | --- |"]
    pre = []
    for name, a, b, qtype in PRE:
        if a in r4k and b in r4k:
            sub = [q for q in allq if qtype is None or q.type == qtype]
            pre.append((name, a, b, paired_bootstrap([r4k[a][q.qid] for q in sub],
                                                     [r4k[b][q.qid] for q in sub], [q.repo for q in sub])))
    if len(pre) == len(PRE) and args.budget == BUDGET:
        rejects = holm([r["p"] for *_, r in pre])
    else:
        rejects = [None] * len(pre)                 # Holm only over the full family at the fixed budget
    for (name, a, b, r), rej in zip(pre, rejects):
        lines.append(f"| {name} | `{a}` vs `{b}` | {r['n']} | {r['diff']:+.3f} | [{r['lo']:+.3f}, {r['hi']:+.3f}] "
                     f"| {r['p']:.4f} | {'—' if rej is None else ('yes' if rej else 'no')} |")
    if skipped:
        lines += ["", f"Skipped until repoqa/expand.py exists: {', '.join(skipped)}"]

    out = ART / "tables" / (f"retrieval.{tag}.md" if args.budget == BUDGET else f"retrieval.{tag}.b{args.budget}.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
