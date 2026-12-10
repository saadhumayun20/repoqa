# Results

Final outputs copied from `artifacts/` (which is not committed). Regenerate with the scripts named below.

| file | what | produced by |
| --- | --- | --- |
| `retrieval.md` | 18 configs: R@5/10/20, Recall@4k, MRR; pre-registered P1–P3 with paired bootstrap and Holm | `scripts/evaluate.py` at d74c10e (retrieval code unchanged since) |
| `explore.md` | exploratory: subgroups, budget 1k–8k, α sweep, graph-chunk contribution | `scripts/explore.py` at b1236fe |
| `grading.md` | weighted kappa on the shared 30, answer scores per setup | `scripts/grading.py report` |
| `grading/*.csv` | blind hand grades (shared 30 graded by both, `final` = agreed score; 45 each) | Saad, Manit |
| `grading/key.json` | item → (question id, setup), hidden from graders until grading was done | `scripts/grading.py make` |
| `answers/*.jsonl` | the 120 `claude-haiku-5-5` answers, generated once, with citation checks | `scripts/answer.py` |
