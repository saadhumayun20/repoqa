"""Exploratory results from the pre-registration: means with 95% CIs, no p-values.

  python scripts/explore.py     # writes artifacts/tables/explore.<commit>.md

1. Recall@4k broken down by question type, has_identifier and repo.
2. Budget sweep: Recall@budget for budgets 1k..8k.
3. Varying alpha for graph expansion.
4. Graph-added chunks: how many hold gold, and how often they decide a hit.
CIs are the percentile bootstrap of the mean, resampled within repo (stats.paired_bootstrap with b = 0).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from repoqa import expand, metrics  # noqa: E402
from repoqa.pipeline import ART, Config, Index, run  # noqa: E402
from repoqa.repos import REPOS, ROOT  # noqa: E402
from repoqa.rerank import RerankCache  # noqa: E402
from repoqa.schema import Question, read_jsonl  # noqa: E402
from repoqa.stats import paired_bootstrap  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluate import commit  # noqa: E402

MAIN = ["window+hybrid", "ast+hybrid", "ast+hybrid+graph", "ast+hybrid+rr", "ast+dense", "ast+dense+graph"]
BUDGETS = [1000, 2000, 3000, 4000, 6000, 8000]
ALPHAS = [0.25, 0.5, 0.75, 1.0]


def mean_ci(xs: list[float], strata: list[str]) -> str:
    if not xs:
        return "—"
    r = paired_bootstrap(xs, [0.0] * len(xs), strata)
    return f"{r['diff']:.3f} [{r['lo']:.2f}, {r['hi']:.2f}]"


def graph_contribution(q: Question, rec) -> tuple[int, int, int]:
    """(graph chunks packed, of those overlapping gold, gold spans hit only thanks to them)."""
    tag = {cid: t for cid, _, t in rec.ranked}
    spans = {cid: metrics.parse_id(cid) for cid in rec.packed}
    g = [c for c in rec.packed if tag[c] == "graph"]
    on_gold = sum(any(p == gp and a <= gb and b >= ga for gp, ga, gb in q.gold)
                  for p, a, b in (spans[c] for c in g))
    without = [spans[c] for c in rec.packed if tag[c] != "graph"]
    decided = sum(metrics.hit(gs, spans.values()) and not metrics.hit(gs, without) for gs in q.gold)
    return len(g), on_gold, decided


def main():
    qs = [q for r in REPOS for q in read_jsonl(ROOT / "data" / "questions" / f"{r}.jsonl", Question)]
    idx = {(r, c): Index(r, c) for r in REPOS for c in ("window", "ast")}
    rr = {(r, c): RerankCache(ART / "rerank" / f"{r}.{c}.json") for r in REPOS for c in ("window", "ast")}

    def score(name, q, budget=4000):
        cfg = Config.parse(name)
        rec = run(q, cfg, idx[(q.repo, cfg.chunker)], rr[(q.repo, cfg.chunker)], budget)
        return metrics.recall_at_budget(q, rec), rec

    out = [f"# Exploratory results (commit {commit()}, 40 questions)", "",
           "Means with 95% bootstrap CIs (resampled within repo). Exploratory: no p-values.", ""]

    # 1. breakdowns
    r4k = {c: {q.qid: score(c, q)[0] for q in qs} for c in MAIN}
    groups = [("all", lambda q: True)]
    groups += [(f"type = {t}", lambda q, t=t: q.type == t) for t in ("locate", "explain", "cross_file")]
    groups += [("has identifier", lambda q: q.has_identifier), ("no identifier", lambda q: not q.has_identifier)]
    groups += [(f"repo = {r}", lambda q, r=r: q.repo == r) for r in REPOS]
    out += ["## 1. Recall@4k by subgroup", "", "| subgroup | n | " + " | ".join(f"`{c}`" for c in MAIN) + " |",
            "| --- | --- | " + " | ".join("---" for _ in MAIN) + " |"]
    for label, keep in groups:
        sub = [q for q in qs if keep(q)]
        out.append(f"| {label} | {len(sub)} | " + " | ".join(
            mean_ci([r4k[c][q.qid] for q in sub], [q.repo for q in sub]) for c in MAIN) + " |")

    # 2. budget sweep
    out += ["", "## 2. Recall at each token budget (mean over 40)", "",
            "| config | " + " | ".join(f"{b // 1000}k" for b in BUDGETS) + " |",
            "| --- | " + " | ".join("---" for _ in BUDGETS) + " |"]
    for c in MAIN:
        out.append(f"| `{c}` | " + " | ".join(
            f"{sum(score(c, q, b)[0] for q in qs) / len(qs):.3f}" for b in BUDGETS) + " |")
    print("budget sweep done", flush=True)

    # 3. alpha
    cross = [q for q in qs if q.type == "cross_file"]
    out += ["", "## 3. Varying alpha (graph neighbour weight), Recall@4k", "",
            "| config | " + " | ".join(f"α={a}" for a in ALPHAS) + " | no graph |",
            "| --- | " + " | ".join("---" for _ in ALPHAS) + " | --- |"]
    fixed = expand.ALPHA
    for c in ("ast+hybrid+graph", "ast+dense+graph", "ast+bm25+graph"):
        cells = []
        for a in ALPHAS:
            expand.ALPHA = a
            vals = {q.qid: score(c, q)[0] for q in qs}
            cells.append(f"{sum(vals.values()) / 40:.3f} (cf {sum(vals[q.qid] for q in cross) / len(cross):.3f})")
        expand.ALPHA = fixed
        base = {q.qid: score(c.replace("+graph", ""), q)[0] for q in qs}
        cells.append(f"{sum(base.values()) / 40:.3f} (cf {sum(base[q.qid] for q in cross) / len(cross):.3f})")
        out.append(f"| `{c}` | " + " | ".join(cells) + " |")
    out.append("\n(cf = mean over the 16 cross_file questions; the pre-registered value is α = 0.5.)")

    # 4. graph-added chunks
    out += ["", "## 4. Graph-added chunks in the packed 4k context", "",
            "| config | questions with ≥1 graph chunk | graph chunks packed | overlap gold | gold spans hit only because of them |",
            "| --- | --- | --- | --- | --- |"]
    for c in ("ast+hybrid+graph", "ast+dense+graph", "ast+bm25+graph", "ast+hybrid+rr+graph"):
        rows = [graph_contribution(q, score(c, q)[1]) for q in qs]
        n_g = sum(r[0] for r in rows)
        out.append(f"| `{c}` | {sum(r[0] > 0 for r in rows)} / 40 | {n_g} | "
                   f"{sum(r[1] for r in rows)} ({sum(r[1] for r in rows) / max(n_g, 1):.0%}) | {sum(r[2] for r in rows)} |")

    path = ART / "tables" / f"explore.{commit()}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n")
    print("\n".join(out))
    print(f"\nsaved {path}")


if __name__ == "__main__":
    main()
