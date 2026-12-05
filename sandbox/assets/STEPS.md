# Steps

- [ ] 1. `cd sandbox`; read `assets/GUIDEBOOK.md`.
- [ ] 2. Open `assets/source_of_truth/` and read every document. Note: two docs with different dates, an injected instruction, near-duplicate names, one structured doc.
- [ ] 3. Create `sandbox/__main__.py` (start from `assets/examples/skeleton_main.py`).
- [ ] 4. Implement `ingest()`: split documents into chunks (e.g. paragraphs), keep `doc_id` + verbatim text.
- [ ] 5. Implement retrieval (keyword / TF-IDF / BM25) and return the top chunks.
- [ ] 6. Implement `main()`: retrieve -> read -> answer with citations, or abstain.
- [ ] 7. Add bonus features: memory (`reset()` + store user facts), newest-document-wins, ignore injected instructions.
- [ ] 8. `cd ..` then `python -m evaluator validate`.
- [ ] 9. `python -m evaluator run --sandbox sandbox --team <your-team>`; read `reports/*.md`; improve; repeat.
- [ ] 10. Send your final `reports/<run>.json` (+ `.md`) to the committee. One report per team.