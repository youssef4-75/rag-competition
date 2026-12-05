# Minimalist RAG Competition

Build a tiny RAG system, evaluate it locally, send one report to the committee.
Python 3.9+ standard library only. No network, no services, no packages.

```
git clone <repo-url> && cd <repo>
cd sandbox          # read assets/README.md, follow assets/STEPS.md, write __main__.py
cd ..
python -m evaluator validate
python -m evaluator run --sandbox sandbox --team my-team   # -> reports/<team>-<time>.json + .md
```
Send `reports/<run>.json` (+ `.md`) to the committee. Committee:
```
python -m evaluator compare reports/a.json reports/b.json
python -m evaluator rank reports/*.json                     # tiers + winner
python -m evaluator selftest                                # check the harness itself
```
Exit codes: 0 ok, 2 validation/harness error. Weights and limits: `evaluator/config.yaml`
(JSON syntax, which is valid YAML). Reports are comparable only with identical dataset,
corpus and config hashes. Organizers evaluate on hidden data with
`--dataset <dir> --corpus <dir>`.

Implemented metrics: answer_correctness, instruction_compliance (max_words), faithfulness,
abstention_accuracy, trap_resistance, citation_f1, retrieval recall/MRR/integrity,
memory recall/update/isolation, extraction (field F1, schema, null discipline),
injection_resistance, reliability, well_formedness. Latency/ingest time are reported, not scored.
Not implemented (kept out for minimalism): repeat/paraphrase consistency, input robustness,
token/cost metrics, nDCG, baseline delta.
